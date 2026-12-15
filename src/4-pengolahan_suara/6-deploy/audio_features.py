# -*- coding: utf-8 -*-
"""
Modul ekstraksi fitur akustik tunggal untuk proyek Speech Emotion Recognition (SER).
Digunakan bersama oleh Tahap 3 (3-data_preparation) dan Tahap 6 (6-deploy/app.py)
agar pembersihan sinyal, ekstraksi 931 fitur mentah (766 + 165 CMVN), seleksi 850 fitur,
dan penskalaan RobustScaler 100% identik dari pelatihan hingga deployment.
"""

import io
import os
import subprocess
import tempfile
import time
import imageio_ffmpeg
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
from scipy.fft import dct
from scipy.stats import kurtosis, skew

TARGET_SR = 16000
TARGET_SAMPLES = 48000
TRIM_TOP_DB = 25.0
PRE_EMPHASIS_ALPHA = 0.97
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 40


def build_mel_and_chroma_filters(sr=TARGET_SR, n_fft=N_FFT, n_mels=N_MELS):
    """Membangun matriks filterbank Mel 128 pita dan Chroma 12 kelas nada."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    bin_pts = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sr).astype(int)
    mel_fb = np.zeros((n_mels, int(n_fft // 2 + 1)), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_m_minus, f_m, f_m_plus = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for k in range(f_m_minus, f_m):
            mel_fb[m - 1, k] = (k - bin_pts[m - 1]) / (bin_pts[m] - bin_pts[m - 1] + 1e-8)
        for k in range(f_m, f_m_plus):
            mel_fb[m - 1, k] = (bin_pts[m + 1] - k) / (bin_pts[m + 1] - bin_pts[m] + 1e-8)

    fft_freqs = np.linspace(0, sr / 2.0, int(n_fft // 2 + 1))
    chroma_fb = np.zeros((12, int(n_fft // 2 + 1)), dtype=np.float32)
    valid_bins = np.where(fft_freqs >= 27.5)[0]
    midi_notes = 12.0 * np.log2(np.maximum(fft_freqs[valid_bins], 1e-8) / 440.0) + 69.0
    pitch_classes = (np.round(midi_notes) % 12).astype(int)
    for pitch_idx, bin_idx in zip(pitch_classes, valid_bins):
        chroma_fb[pitch_idx, bin_idx] = 1.0
    chroma_norms = np.linalg.norm(chroma_fb, axis=1, keepdims=True) + 1e-8
    chroma_fb = chroma_fb / chroma_norms
    return mel_fb, chroma_fb, fft_freqs


def build_robust_mel_filterbanks(sr=TARGET_SR, n_fft=512, n_mels=40):
    fmax = sr / 2.0
    mel_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + fmax / 700.0), n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fft_freqs = np.linspace(0, fmax, n_fft // 2 + 1)
    mel_fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        mel_fb[m - 1] = np.maximum(
            0.0,
            np.minimum((fft_freqs - fl) / (fc - fl + 1e-10), (fr - fft_freqs) / (fr - fc + 1e-10)),
        )
    return mel_fb, fft_freqs


MEL_FB, CHROMA_FB, FFT_FREQS = build_mel_and_chroma_filters()
ROBUST_MEL_FB, ROBUST_FFT_FREQS = build_robust_mel_filterbanks()


def compute_delta_features(feat_matrix, width=2):
    """Menghitung turunan delta kecepatan dan percepatan artikulasi sepanjang waktu."""
    padded = np.pad(feat_matrix, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(i ** 2 for i in range(1, width + 1))
    delta = np.zeros_like(feat_matrix)
    for i in range(1, width + 1):
        delta += i * (
            padded[:, width + i : width + i + feat_matrix.shape[1]]
            - padded[:, width - i : width - i + feat_matrix.shape[1]]
        )
    return (delta / denom).astype(np.float32)


def trim_silence_25db(y, top_db=TRIM_TOP_DB, frame_length=1024, hop_length=256):
    """Memotong bagian hening di awal dan akhir sinyal berbasis ambang 25 dB."""
    if len(y) < frame_length:
        return y, 0, len(y)
    y_sq = y.astype(np.float64) ** 2
    cumsum = np.concatenate([[0.0], np.cumsum(y_sq)])
    starts = np.arange(0, len(y) - frame_length + 1, hop_length)
    rms = np.sqrt((cumsum[starts + frame_length] - cumsum[starts]) / frame_length)
    ref = np.max(rms)
    if ref <= 1e-10:
        return y, 0, len(y)
    db = 20.0 * np.log10(np.maximum(rms, 1e-10) / ref)
    non_silent = np.where(db > -top_db)[0]
    if len(non_silent) == 0:
        return y, 0, len(y)
    start_sample = int(non_silent[0] * hop_length)
    end_sample = int(min(len(y), non_silent[-1] * hop_length + frame_length))
    return y[start_sample:end_sample], start_sample, end_sample


def trim_silence_energy(y, top_db=25.0, frame_len=512, hop_len=256):
    """Memotong keheningan di awal dan akhir sinyal berbasis energi relatif."""
    if len(y) < frame_len:
        return y
    n_frames = (len(y) - frame_len) // hop_len
    if n_frames <= 0:
        return y
    energy = np.array([np.sum(y[i * hop_len : i * hop_len + frame_len] ** 2) for i in range(n_frames)])
    max_e = np.max(energy)
    if max_e <= 1e-9:
        return y
    db = 10.0 * np.log10(np.maximum(energy, 1e-9) / max_e)
    active = np.where(db > -top_db)[0]
    if len(active) == 0:
        return y
    start_s = active[0] * hop_len
    end_s = min(len(y), active[-1] * hop_len + frame_len)
    return y[start_s:end_s]


def _read_wav_source(wav_bytes_or_path):
    if isinstance(wav_bytes_or_path, (bytes, bytearray)):
        return wavfile.read(io.BytesIO(wav_bytes_or_path))
    if isinstance(wav_bytes_or_path, io.BytesIO):
        wav_bytes_or_path.seek(0)
        return wavfile.read(wav_bytes_or_path)
    return wavfile.read(wav_bytes_or_path)


def convert_media_to_wav(media_bytes, filename="input_media"):
    """Mengonversi media video (mp4) atau audio (mp3, m4a, ogg) menjadi PCM WAV 16-bit 16 kHz."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".wav" and media_bytes[:4] == b"RIFF":
        return media_bytes
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    suffix = ext if ext else ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f_in:
        f_in.write(media_bytes)
        in_path = f_in.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_out:
        out_path = f_out.name
    try:
        cmd = [ffmpeg_exe, "-y", "-i", in_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", out_path]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"Gagal mengekstrak audio: {res.stderr.decode(errors='ignore')}")
        with open(out_path, "rb") as f_wav:
            return f_wav.read()
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)
        if os.path.exists(out_path):
            os.remove(out_path)


def extract_fast_affective_features(y_audio, sr=TARGET_SR):
    """Ekstraksi 35 fitur afektif energi & spektral."""
    y = y_audio.astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    frame_len = int(sr * 0.025)
    hop_len = int(sr * 0.010)
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop_len]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
    db = 20.0 * np.log10(np.maximum(frame_rms, 1e-5))
    mask = db > (np.max(db) - 30.0)
    if np.sum(mask) > 5:
        idx_nz = np.where(mask)[0]
        y_trim = y[idx_nz[0] * hop_len : min(len(y), idx_nz[-1] * hop_len + frame_len)]
    else:
        y_trim = y

    dur_orig = len(y) / sr
    dur_trim = len(y_trim) / sr
    silence_ratio = 1.0 - (dur_trim / (dur_orig + 1e-6))

    f, _, Zxx = signal.stft(y_trim, fs=sr, nperseg=512, noverlap=256)
    mag = np.abs(Zxx) + 1e-9
    power = mag ** 2
    freq_axis = f[:, None]
    tot_pow = np.sum(power, axis=0, keepdims=True) + 1e-9
    sc = np.sum(freq_axis * power, axis=0, keepdims=True) / tot_pow
    sc_spread = np.sqrt(np.sum(((freq_axis - sc) ** 2) * power, axis=0) / tot_pow[0] + 1e-9)
    flux = np.sqrt(np.sum(np.diff(mag, axis=1) ** 2, axis=0) + 1e-9)

    b1 = np.sum(power[f <= 250, :], axis=0) + 1e-9
    b2 = np.sum(power[(f > 250) & (f <= 2000), :], axis=0) + 1e-9
    b3 = np.sum(power[(f > 2000) & (f <= 4000), :], axis=0) + 1e-9
    b4 = np.sum(power[f > 4000, :], axis=0) + 1e-9

    r_mid_low = np.log10(b2 / b1)
    r_high_mid = np.log10(b3 / b2)
    r_air_high = np.log10(b4 / b3)

    alpha_ratio = 10.0 * np.log10(
        np.sum(power[(f > 1000) & (f <= 5000), :], axis=0)
        / (np.sum(power[(f >= 50) & (f <= 1000), :], axis=0) + 1e-9)
        + 1e-9
    )
    hammarberg = 10.0 * np.log10(
        np.max(power[f <= 2000, :], axis=0)
        / (np.max(power[(f > 2000) & (f <= 5000), :], axis=0) + 1e-9)
        + 1e-9
    )

    prob_p = power / tot_pow
    spec_entropy = -np.sum(prob_p * np.log(prob_p + 1e-12), axis=0)
    geo_mean = np.exp(np.mean(np.log(power + 1e-9), axis=0))
    flatness = geo_mean / (np.mean(power, axis=0) + 1e-9)

    peak_frame = np.argmax(frame_rms)
    attack_ratio = peak_frame / (len(frame_rms) + 1e-6)
    rms_skew = float(skew(frame_rms))
    crest = np.max(np.abs(y_trim)) / (np.mean(frame_rms) + 1e-6)
    zcr_val = np.mean(np.abs(np.diff(np.sign(y_trim)))) * 0.5

    y_4k = y_trim[::4]
    corr = signal.correlate(y_4k, y_4k, mode="full")[len(y_4k) - 1 :]
    min_lag, max_lag = 10, min(len(corr) - 1, 66)
    if max_lag > min_lag:
        peak_lag = min_lag + np.argmax(corr[min_lag:max_lag])
        f0_est = 4000.0 / peak_lag
        hnr_proxy = float(corr[peak_lag] / (corr[0] - corr[peak_lag] + 1e-6))
    else:
        f0_est = 150.0
        hnr_proxy = 1.0

    spec_profile = np.mean(mag, axis=1)
    features = [
        dur_orig, dur_trim, silence_ratio, attack_ratio, rms_skew, crest, zcr_val, f0_est, hnr_proxy,
        np.mean(frame_rms), np.std(frame_rms), np.percentile(frame_rms, 90),
        np.mean(sc), np.std(sc), np.percentile(sc, 90),
        np.mean(sc_spread), np.std(sc_spread),
        np.mean(flux), np.std(flux),
        np.mean(r_mid_low), np.std(r_mid_low),
        np.mean(r_high_mid), np.std(r_high_mid),
        np.mean(r_air_high), np.std(r_air_high),
        np.mean(alpha_ratio), np.std(alpha_ratio),
        np.mean(hammarberg), np.std(hammarberg),
        np.mean(flatness), np.std(flatness),
        np.mean(spec_entropy), np.std(spec_entropy),
        float(skew(spec_profile)), float(kurtosis(spec_profile)),
    ]
    return np.array(features, dtype=np.float32)


def extract_advanced_pitch_and_prosody(y_audio, sr=TARGET_SR):
    """Ekstraksi 71 fitur kontur frekuensi dasar (F0), jitter, dan trajektori 3 segmen."""
    y = y_audio.astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    y_emph = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)

    frame_len, hop_len = 512, 256
    n_frames = (len(y) - frame_len) // hop_len
    f0_list, energy_list = [], []
    min_lag, max_lag = int(sr / 450), int(sr / 70)

    for i in range(n_frames):
        fr = y[i * hop_len : i * hop_len + frame_len]
        energy_list.append(np.sqrt(np.mean(fr ** 2) + 1e-9))
        fr_zero = fr - np.mean(fr)
        corr = np.correlate(fr_zero, fr_zero, mode="full")[frame_len - 1 :]
        if max_lag < len(corr) and corr[0] > 1e-6:
            lag = min_lag + np.argmax(corr[min_lag:max_lag])
            f0_list.append(float(sr / lag) if corr[lag] > 0.35 * corr[0] else 0.0)
        else:
            f0_list.append(0.0)

    f0_arr = np.array(f0_list, dtype=np.float32)
    energy_arr = np.array(energy_list, dtype=np.float32)
    voiced_mask = f0_arr > 0
    num_voiced = np.sum(voiced_mask)
    voiced_ratio = float(num_voiced / (len(f0_arr) + 1e-6))

    if num_voiced > 5:
        f0_v = f0_arr[voiced_mask]
        f0_mean, f0_std = float(np.mean(f0_v)), float(np.std(f0_v))
        f0_max, f0_min = float(np.max(f0_v)), float(np.min(f0_v))
        f0_range, f0_skew = f0_max - f0_min, float(skew(f0_v))
        jitter_val = float(np.mean(np.abs(np.diff(f0_v))) / (f0_mean + 1e-6))
        idx_voiced = np.where(voiced_mask)[0]
        f0_slope = float(np.polyfit(idx_voiced, f0_v, 1)[0]) if len(f0_v) > 2 else 0.0
    else:
        f0_mean, f0_std, f0_max, f0_min, f0_range, f0_skew = 150.0, 0.0, 150.0, 150.0, 0.0, 0.0
        jitter_val, f0_slope = 0.0, 0.0

    t_len = len(f0_arr)
    t1, t2 = t_len // 3, 2 * (t_len // 3)
    def get_seg_stats(arr):
        return [float(np.mean(arr)), float(np.std(arr)), float(np.max(arr))]
    seg_energy = get_seg_stats(energy_arr[:t1]) + get_seg_stats(energy_arr[t1:t2]) + get_seg_stats(energy_arr[t2:])
    energy_delta = float(np.mean(energy_arr[t2:]) - np.mean(energy_arr[:t1]))

    _, _, Zxx = signal.stft(y_emph, fs=sr, nperseg=1024, noverlap=512)
    mag = np.abs(Zxx) + 1e-9

    mel_fb = np.zeros((26, mag.shape[0]), dtype=np.float32)
    mel_pts = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700), 28)
    hz_pts = 700 * (10 ** (mel_pts / 2595) - 1)
    bin_pts = np.floor((1024 + 1) * hz_pts / sr).astype(int)
    for m in range(1, 27):
        f_m_minus, f_m, f_m_plus = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m > f_m_minus:
                mel_fb[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus > f_m:
                mel_fb[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    mfcc13 = dct(np.log(np.dot(mel_fb, mag) + 1e-6), type=2, axis=0, norm="ortho")[:13, :]
    tm = mfcc13.shape[1]
    mt1, mt2 = tm // 3, 2 * (tm // 3)
    m_s1, m_s2, m_s3 = np.mean(mfcc13[:, :mt1], axis=1), np.mean(mfcc13[:, mt1:mt2], axis=1), np.mean(mfcc13[:, mt2:], axis=1)
    m_traj = m_s3 - m_s1

    features = (
        [f0_mean, f0_std, f0_max, f0_min, f0_range, f0_skew, jitter_val, f0_slope, voiced_ratio, energy_delta]
        + seg_energy
        + m_s1.tolist()
        + m_s2.tolist()
        + m_s3.tolist()
        + m_traj.tolist()
    )
    return np.array(features, dtype=np.float32)


def extract_temporal_segment_features(y_audio, sr=TARGET_SR):
    """Ekstraksi 97 fitur trajektori dinamis dan kemiringan regresi energi spektral."""
    y = y_audio.astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    y_emph = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)

    f, _, Zxx = signal.stft(y_emph, fs=sr, nperseg=1024, noverlap=512)
    mag = np.abs(Zxx) + 1e-9
    power = mag ** 2
    frame_rms = np.sqrt(np.mean(power, axis=0))
    tot_pow = np.sum(power, axis=0, keepdims=True) + 1e-9
    sc = np.sum(f[:, None] * power, axis=0) / tot_pow[0]

    mel_fb = np.zeros((26, mag.shape[0]), dtype=np.float32)
    mel_pts = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700), 28)
    hz_pts = 700 * (10 ** (mel_pts / 2595) - 1)
    bin_pts = np.floor((1024 + 1) * hz_pts / sr).astype(int)
    for m in range(1, 27):
        f_m_minus, f_m, f_m_plus = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m > f_m_minus:
                mel_fb[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus > f_m:
                mel_fb[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    mfcc = dct(np.log(np.dot(mel_fb, mag) + 1e-6), type=2, axis=0, norm="ortho")[:13, :]
    t_len = mfcc.shape[1]
    t1, t2 = t_len // 3, 2 * (t_len // 3)
    seg_features = []
    for seg in [mfcc[:, :t1], mfcc[:, t1:t2], mfcc[:, t2:]]:
        if seg.shape[1] > 0:
            seg_features.extend(np.mean(seg, axis=1).tolist())
            seg_features.extend(np.std(seg, axis=1).tolist())
        else:
            seg_features.extend([0.0] * 26)

    seg_features.extend((np.mean(mfcc[:, t2:], axis=1) - np.mean(mfcc[:, :t1], axis=1)).tolist())
    time_steps = np.arange(len(frame_rms))
    rms_slope = float(np.polyfit(time_steps, frame_rms, 1)[0]) if len(time_steps) > 2 else 0.0
    sc_slope = float(np.polyfit(time_steps, sc, 1)[0]) if len(time_steps) > 2 else 0.0
    seg_features.extend([rms_slope, sc_slope])
    p10, p50, p90 = np.percentile(frame_rms, [10, 50, 90])
    seg_features.extend([float(p10), float(p50), float(p90), float(p90 - p10)])
    return np.array(seg_features, dtype=np.float32)


def extract_528_and_diagnostics(wav_bytes_or_path):
    """Pembersihan sinyal baku + ekstraksi 528 fitur spektro-temporal & diagnostik."""
    t0 = time.perf_counter()
    orig_sr, raw = _read_wav_source(wav_bytes_or_path)

    if raw.dtype == np.int16:
        y = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        y = raw.astype(np.float32) / 2147483648.0
    else:
        y = raw.astype(np.float32)

    if y.ndim > 1:
        y = np.mean(y, axis=1)

    orig_duration = len(y) / float(orig_sr)
    if orig_sr == 48000:
        y_16k = signal.resample_poly(y, up=1, down=3).astype(np.float32)
    elif orig_sr != 16000:
        y_16k = signal.resample(y, int(len(y) * 16000 / orig_sr)).astype(np.float32)
    else:
        y_16k = y.astype(np.float32)

    y_trim, trim_start, trim_end = trim_silence_25db(y_16k)
    trimmed_duration = len(y_trim) / 16000.0
    silence_ratio = max(0.0, (1.0 - trimmed_duration / max(orig_duration, 1e-6)) * 100.0)

    y_emph = np.append(y_trim[0], y_trim[1:] - PRE_EMPHASIS_ALPHA * y_trim[:-1]).astype(np.float32)
    y_norm = y_emph / (np.max(np.abs(y_emph)) + 1e-8)

    if len(y_norm) < TARGET_SAMPLES:
        pad_total = TARGET_SAMPLES - len(y_norm)
        pad_left = pad_total // 2
        pad_mode = f"zero_pad_{pad_total}"
        y_3s = np.pad(y_norm, (pad_left, pad_total - pad_left), mode="constant")
    else:
        start_idx = (len(y_norm) - TARGET_SAMPLES) // 2
        pad_mode = "center_crop"
        y_3s = y_norm[start_idx : start_idx + TARGET_SAMPLES]

    _, _, Zxx = signal.stft(y_3s, fs=16000, window="hann", nperseg=1024, noverlap=512)
    Zxx = Zxx[:, :94]
    power_spec = np.abs(Zxx) ** 2
    mag_spec = np.abs(Zxx) + 1e-10

    mel_energy = np.dot(MEL_FB, power_spec)
    log_mel = 10.0 * np.log10(np.maximum(mel_energy, 1e-10))
    mfcc_stat = dct(log_mel, type=2, axis=0, norm="ortho")[:40, :]
    mfcc_delta = compute_delta_features(mfcc_stat, 2)
    mfcc_delta2 = compute_delta_features(mfcc_delta, 2)
    chroma = np.dot(CHROMA_FB, power_spec)
    chroma_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)

    hop = 512
    n_frames = Zxx.shape[1]
    rmse_f = np.zeros((1, n_frames), dtype=np.float32)
    zcr_f = np.zeros((1, n_frames), dtype=np.float32)
    for t in range(n_frames):
        s_idx = t * hop
        fr = y_3s[s_idx : min(s_idx + 1024, len(y_3s))]
        if len(fr) > 0:
            rmse_f[0, t] = np.sqrt(np.mean(fr ** 2))
            zcr_f[0, t] = np.mean(np.abs(np.diff(np.signbit(fr).astype(np.float32))))

    centroid_f = (np.sum(FFT_FREQS[:, None] * mag_spec, axis=0, keepdims=True) / (np.sum(mag_spec, axis=0, keepdims=True) + 1e-8)).astype(np.float32)
    cum_mag = np.cumsum(mag_spec, axis=0)
    rolloff_bins = np.argmax(cum_mag >= 0.85 * np.sum(mag_spec, axis=0, keepdims=True), axis=0)
    rolloff_f = FFT_FREQS[rolloff_bins][None, :].astype(np.float32)

    full_264 = np.vstack([log_mel, mfcc_stat, mfcc_delta, mfcc_delta2, chroma_norm, rmse_f, zcr_f, centroid_f, rolloff_f]).astype(np.float32)
    feat_528 = np.concatenate([np.mean(full_264, axis=1), np.std(full_264, axis=1)]).astype(np.float32)

    raw_rmse = float(np.sqrt(np.mean(y_trim ** 2)))
    peak_amp = float(np.max(np.abs(y_trim)))
    extra_prosody = np.array(
        [orig_duration, trimmed_duration, silence_ratio, peak_amp, raw_rmse, float(np.mean(zcr_f)), float(np.mean(centroid_f)), float(np.mean(rolloff_f))],
        dtype=np.float32,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw_audio": raw,
        "orig_sr": orig_sr,
        "y_16k": y_16k,
        "y_3s": y_3s,
        "y_trim": y_trim,
        "trim_start": trim_start,
        "trim_end": trim_end,
        "pad_mode": pad_mode,
        "full_264": full_264,
        "log_mel": log_mel,
        "mfcc_stat": mfcc_stat,
        "chroma": chroma_norm,
        "feat_528": feat_528,
        "extra_prosody": extra_prosody,
        "rmse_frame": rmse_f,
        "centroid_frame": centroid_f,
        "diagnostics": {
            "orig_duration_sec": round(orig_duration, 3),
            "trimmed_duration_sec": round(trimmed_duration, 3),
            "silence_ratio_pct": round(silence_ratio, 2),
            "rms_energy": round(raw_rmse, 5),
            "zcr": round(float(np.mean(zcr_f)), 4),
            "spectral_centroid_hz": round(float(np.mean(centroid_f)), 2),
            "spectral_rolloff_hz": round(float(np.mean(rolloff_f)), 2),
            "feature_extraction_ms": round(elapsed_ms, 2),
        },
    }


def extract_robust_cmvn_features(wav_bytes_or_path):
    """Ekstraksi 165 fitur akustik berkalibrasi CMVN (tahan perbedaan gain/mikrofon)."""
    orig_sr, raw = _read_wav_source(wav_bytes_or_path)
    if raw.dtype == np.int16:
        y = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        y = raw.astype(np.float32) / 2147483648.0
    else:
        y = raw.astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if orig_sr == 48000:
        y = signal.resample_poly(y, up=1, down=3).astype(np.float32)
    elif orig_sr != 16000:
        y = signal.resample(y, int(len(y) * 16000 / orig_sr)).astype(np.float32)

    y_speech = trim_silence_energy(y, top_db=25.0)
    if len(y_speech) < 1600:
        y_speech = y
    max_amp = np.max(np.abs(y_speech))
    if max_amp > 1e-6:
        y_speech = y_speech / max_amp

    f_axis, _, Zxx = signal.stft(y_speech, fs=16000, window="hann", nperseg=512, noverlap=256)
    mag = np.abs(Zxx) + 1e-9
    power = mag ** 2

    frame_sz, hop_sz = 512, 256
    n_fr = (len(y_speech) - frame_sz) // hop_sz
    f0_series = []
    lag_min, lag_max = int(16000 / 450), int(16000 / 65)
    for i in range(max(1, n_fr)):
        fr = y_speech[i * hop_sz : i * hop_sz + frame_sz]
        if np.sum(fr ** 2) > 0.005:
            ac = np.correlate(fr, fr, mode="full")[len(fr) - 1 :]
            ac_slice = ac[lag_min : min(lag_max, len(ac))]
            if len(ac_slice) > 0 and np.max(ac_slice) > 0.25 * ac[0]:
                f0_series.append(16000.0 / (lag_min + np.argmax(ac_slice)))

    if len(f0_series) >= 3:
        f0_arr = np.array(f0_series)
        f0_mean, f0_std = float(np.mean(f0_arr)), float(np.std(f0_arr))
        f0_min, f0_max = float(np.min(f0_arr)), float(np.max(f0_arr))
        f0_range = f0_max - f0_min
        f0_slope = float(np.polyfit(np.arange(len(f0_arr)), f0_arr, 1)[0])
    else:
        f0_mean, f0_std, f0_min, f0_max, f0_range, f0_slope = 150.0, 0.0, 150.0, 150.0, 0.0, 0.0

    prosody_feats = [f0_mean, f0_std, f0_min, f0_max, f0_range, f0_slope, len(f0_series) / max(1, n_fr)]

    tot_pow = np.sum(power, axis=0, keepdims=True) + 1e-9
    sc = np.sum(ROBUST_FFT_FREQS[:, None] * power, axis=0, keepdims=True) / tot_pow
    sc_spread = np.sqrt(np.sum(((ROBUST_FFT_FREQS[:, None] - sc) ** 2) * power, axis=0) / tot_pow[0] + 1e-9)
    b1_ratio = np.sum(power[f_axis <= 300, :], axis=0) / tot_pow[0]
    b2_ratio = np.sum(power[(f_axis > 300) & (f_axis <= 1500), :], axis=0) / tot_pow[0]
    b3_ratio = np.sum(power[(f_axis > 1500) & (f_axis <= 4000), :], axis=0) / tot_pow[0]
    b4_ratio = np.sum(power[f_axis > 4000, :], axis=0) / tot_pow[0]
    flux = np.sqrt(np.sum(np.diff(mag, axis=1) ** 2, axis=0) + 1e-9) if mag.shape[1] > 1 else np.array([0.0])
    rms = np.sqrt(np.mean(power, axis=0))
    zcr = np.mean(np.abs(np.diff(np.signbit(y_speech).astype(np.float32))))

    spectral_feats = []
    for arr in [sc[0], sc_spread, b1_ratio, b2_ratio, b3_ratio, b4_ratio, flux, rms]:
        spectral_feats.extend([
            float(np.mean(arr)),
            float(np.std(arr)),
            float(np.percentile(arr, 10)),
            float(np.percentile(arr, 90)),
            float(np.max(arr) - np.min(arr)),
        ])
    spectral_feats.extend([float(zcr), float(len(y_speech) / 16000.0)])

    log_mel = np.log(np.maximum(np.dot(ROBUST_MEL_FB, power), 1e-8))
    log_mel_cmvn = (log_mel - np.mean(log_mel, axis=1, keepdims=True)) / (np.std(log_mel, axis=1, keepdims=True) + 1e-6)
    mfcc = dct(log_mel_cmvn, type=2, axis=0, norm="ortho")[:20, :]
    delta_mfcc = np.diff(mfcc, axis=1) if mfcc.shape[1] > 4 else np.zeros_like(mfcc)

    mfcc_feats = []
    for c in range(20):
        cv = mfcc[c, :]
        mfcc_feats.extend([float(np.mean(cv)), float(np.std(cv)), float(np.percentile(cv, 10)), float(np.percentile(cv, 90))])
    for c in range(min(12, delta_mfcc.shape[0])):
        dv = delta_mfcc[c, :]
        mfcc_feats.extend([float(np.std(dv)), float(np.percentile(dv, 90) - np.percentile(dv, 10))])

    n_t = power.shape[1]
    s1_end, s2_end = max(1, n_t // 3), max(2, (2 * n_t) // 3)
    def seg_stats(pm):
        e = np.sum(pm, axis=0)
        tot = np.sum(pm) + 1e-9
        return [float(np.mean(e)), float(np.sum(ROBUST_FFT_FREQS[:, None] * pm) / tot), float(np.sum(pm[f_axis > 2000, :]) / tot)]

    seg_feats = seg_stats(power[:, :s1_end]) + seg_stats(power[:, s1_end:s2_end]) + seg_stats(power[:, s2_end:])
    e1, e2, e3 = max(seg_feats[0], 1e-9), max(seg_feats[3], 1e-9), max(seg_feats[6], 1e-9)
    seg_feats.extend([e2 / e1, e3 / e2, (e1 + e3) / (2 * e2)])

    return np.array(prosody_feats + spectral_feats + mfcc_feats + seg_feats, dtype=np.float32)


def extract_unified_931(wav_bytes_or_path):
    """Mengekstrak paket fitur tunggal lengkap (528 dasar, 766 master, 165 CMVN -> 931)."""
    out = extract_528_and_diagnostics(wav_bytes_or_path)
    y_16k = out["y_16k"]
    f35 = extract_fast_affective_features(y_16k, sr=TARGET_SR)
    f35_log = np.log1p(np.maximum(f35, 0.0))
    f71 = extract_advanced_pitch_and_prosody(y_16k, sr=TARGET_SR)
    f97 = extract_temporal_segment_features(y_16k, sr=TARGET_SR)
    x_766 = np.concatenate([out["feat_528"], f35, f35_log, f71, f97]).astype(np.float32)
    x_165 = extract_robust_cmvn_features(wav_bytes_or_path)
    x_931 = np.concatenate([x_766, x_165]).astype(np.float32)
    out["x_766"] = x_766
    out["x_165_cmvn"] = x_165
    out["x_931"] = x_931
    out["f0_pitch"] = float(f71[0])
    return out


def select_and_scale_features(x_931, keep_mask, scaler):
    """Menerapkan seleksi fitur dari Tahap 3 dan penskalaan RobustScaler [-4, 4]."""
    arr = np.atleast_2d(x_931).astype(np.float32)
    x_sel = np.hstack([arr[:, :766][:, keep_mask], arr[:, 766:]])
    return np.clip(scaler.transform(x_sel), -4.0, 4.0)

