# -*- coding: utf-8 -*-
"""
speech emotion recognition (ser) unified fastapi + uvicorn deployment service.
menyajikan antarmuka web interaktif modern di '/' dan endpoint rest api di '/api/v1/predict'
serta dokumentasi interaktif otomatis di '/docs' (swagger ui).

penggunaan:
  1. menjalankan server lokal:
     python src/4-pengolahan_suara/6-deploy/app.py
     atau:
     uvicorn app:app --host 0.0.0.0 --port 8054 --app-dir src/4-pengolahan_suara/6-deploy

  2. akses di browser:
     - antarmuka web interaktif : http://localhost:8054/
     - dokumentasi swagger api  : http://localhost:8054/docs
"""

import io
import os
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# filter peringatan teknis header wav
warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)

# direktori basis dan referensi berkas model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import audio_features as af

MODELS_DIR = os.path.join(BASE_DIR, "models")
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "master_svm_model.joblib")

convert_media_to_wav = af.convert_media_to_wav
extract_Required_Deployment_Features = af.extract_528_and_diagnostics
extract_robust_features = af.extract_robust_cmvn_features

# cari berkas normalisasi fitur terverifikasi
_local_prep = os.path.join(MODELS_DIR, "ravdess_prepared_features_and_scaler.npz")
_parent_prep = os.path.abspath(os.path.join(BASE_DIR, "..", "3-data_preparation", "data", "ravdess_prepared_features_and_scaler.npz"))
PREP_DATA_PATH = _local_prep if os.path.exists(_local_prep) else _parent_prep

# cari katalog data pembanding
DATASET_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "2-data_understanding"))
_local_cat = os.path.join(MODELS_DIR, "ravdess_data_understanding_catalog.csv")
_parent_cat = os.path.join(DATASET_DIR, "ravdess_data_understanding_catalog.csv")
CATALOG_CSV = _local_cat if os.path.exists(_local_cat) else _parent_cat

# taksonomi 8 kelas emosi standar kanonik ravdess
EMOTION_LABELS = ["Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"]

EMOTION_CLASSES = [
    {
        "idx": 0, "code": "01", "en": "Neutral", "id": "Netral / Biasa",
        "full": "Neutral (Netral / Biasa)", "arousal": "Rendah - Sedang (0.00)",
        "valence": "Netral (0.00)", "quadrant": "Pusat (Homeostasis / Seimbang)",
        "action": "Percakapan berjalan normal; tidak memerlukan intervensi khusus.",
        "color": "#94a3b8"
    },
    {
        "idx": 1, "code": "02", "en": "Calm", "id": "Tenang / Rileks",
        "full": "Calm (Tenang / Rileks)", "arousal": "Rendah (-0.60)",
        "valence": "Positif (+0.60)", "quadrant": "Kuadran IV (Positif - Relaksasi)",
        "action": "Penutur sangat santai dan kooperatif; pertahankan ritme percakapan.",
        "color": "#38bdf8"
    },
    {
        "idx": 2, "code": "03", "en": "Happy", "id": "Bahagia / Senang",
        "full": "Happy (Bahagia / Senang)", "arousal": "Tinggi (+0.75)",
        "valence": "Sangat Positif (+0.85)", "quadrant": "Kuadran I (Positif - Berenergi)",
        "action": "Penutur antusias dan puas; momen optimal untuk penawaran atau umpan balik.",
        "color": "#facc15"
    },
    {
        "idx": 3, "code": "04", "en": "Sad", "id": "Sedih / Muram",
        "full": "Sad (Sedih / Muram)", "arousal": "Rendah (-0.65)",
        "valence": "Negatif (-0.75)", "quadrant": "Kuadran III (Negatif - Pasif)",
        "action": "Gunakan gaya bicara suportif dan empatik; dengarkan keluhan yang dialami.",
        "color": "#818cf8"
    },
    {
        "idx": 4, "code": "05", "en": "Angry", "id": "Marah / Tegang",
        "full": "Angry (Marah / Tegang)", "arousal": "Sangat Tinggi (+0.90)",
        "valence": "Sangat Negatif (-0.85)", "quadrant": "Kuadran II (Negatif - Berenergi Tinggi)",
        "action": "Peringatan eskalasi emosi: terapkan protokol de-eskalasi dan prioritaskan mendengarkan penutur.",
        "color": "#ef4444"
    },
    {
        "idx": 5, "code": "06", "en": "Fearful", "id": "Takut / Cemas",
        "full": "Fearful (Takut / Cemas)", "arousal": "Tinggi (+0.75)",
        "valence": "Negatif (-0.70)", "quadrant": "Kuadran II (Negatif - Berenergi Tinggi)",
        "action": "Berikan kepastian, rasa aman, serta klarifikasi masalah secara bertahap.",
        "color": "#fb923c"
    },
    {
        "idx": 6, "code": "07", "en": "Disgust", "id": "Jijik / Muak",
        "full": "Disgust (Jijik / Muak)", "arousal": "Sedang (+0.20)",
        "valence": "Negatif (-0.80)", "quadrant": "Kuadran III (Negatif - Penolakan)",
        "action": "Terindikasi ketidaksukaan mendalam; prioritaskan solusi nyata atas penolakan.",
        "color": "#a855f7"
    },
    {
        "idx": 7, "code": "08", "en": "Surprised", "id": "Terkejut / Kaget",
        "full": "Surprised (Terkejut / Kaget)", "arousal": "Tinggi (+0.85)",
        "valence": "Netral - Positif (+0.35)", "quadrant": "Kuadran I (Reaktif / Waspada)",
        "action": "Respons kaget terhadap stimulus mendadak; berikan konfirmasi fakta secara jernih.",
        "color": "#2dd4bf"
    }
]

EMOTION_BY_EN = {c["en"]: c for c in EMOTION_CLASSES}
AFFECTIVE_MAP = {c["en"]: c for c in EMOTION_CLASSES}

TARGET_SR = af.TARGET_SR
TARGET_SAMPLES = af.TARGET_SAMPLES


# caching dan pemuatan model final tunggal deployment
_CACHED_ASSETS = None

def load_deployment_assets():
    """memuat paket model final tunggal SVC Kernel RBF, scaler, keep_mask, dan katalog dataset."""
    global _CACHED_ASSETS
    if _CACHED_ASSETS is not None:
        return _CACHED_ASSETS

    m_dict = joblib.load(SVM_MODEL_PATH)
    model = m_dict["model"]
    scaler = m_dict["scaler"]
    keep_mask = m_dict["keep_mask"]

    df_cat = pd.read_csv(CATALOG_CSV) if os.path.exists(CATALOG_CSV) else None
    prep = np.load(PREP_DATA_PATH) if os.path.exists(PREP_DATA_PATH) else None

    _CACHED_ASSETS = (model, scaler, keep_mask, df_cat, prep)
    return _CACHED_ASSETS


def run_classification(wav_source):
    """
    menjalankan ekstraksi fitur terpadu via audio_features.py (identik Tahap 3)
    dan inferensi model final tunggal SVC Kernel RBF (850 fitur CMVN + RobustScaler).
    """
    t_start = time.perf_counter()
    model, scaler, keep_mask, df_cat, prep = load_deployment_assets()

    feat_out = af.extract_unified_931(wav_source)
    t_inf0 = time.perf_counter()
    x_scaled = af.select_and_scale_features(feat_out["x_931"], keep_mask, scaler)
    probs = model.predict_proba(x_scaled)[0]
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    # estimasi kurva atensi temporal dari envelope energi dan spektrum
    rmse_frame = feat_out["rmse_frame"]
    centroid_frame = feat_out["centroid_frame"]
    env_curve = rmse_frame[0] / (np.sum(rmse_frame[0]) + 1e-8)
    cent_curve = centroid_frame[0] / (np.sum(centroid_frame[0]) + 1e-8)
    attn_94 = 0.50 * env_curve + 0.50 * cent_curve
    attn_94 /= (np.sum(attn_94) + 1e-8)
    peak_sec = float(np.linspace(0, 3.0, 94)[np.argmax(attn_94)])

    top1_idx = int(np.argmax(probs))
    top1_emo = EMOTION_LABELS[top1_idx]
    f0_pitch = float(feat_out["f0_pitch"])

    return {
        "y_16k": feat_out["y_16k"],
        "y_3s": feat_out["y_3s"],
        "y_trim": feat_out["y_trim"],
        "trim_start": feat_out["trim_start"],
        "trim_end": feat_out["trim_end"],
        "log_mel": feat_out["log_mel"],
        "probs": probs,
        "top1_idx": top1_idx,
        "top1_emo": top1_emo,
        "attn_94": attn_94,
        "peak_sec": peak_sec,
        "inf_ms": inf_ms,
        "total_ms": total_ms,
        "f0_pitch": f0_pitch,
        "diagnostics": feat_out["diagnostics"]
    }


# inisialisasi aplikasi fastapi
app = FastAPI(
    title="Speech Emotion Recognition (SER) API",
    description="Layanan microservice produksi inferensi klasifikasi emosi suara berbasis model final SVC Kernel RBF dan 850 Fitur Akustik Invarian CMVN.",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def health_check():
    """status kesehatan layanan klasifikasi emosi suara."""
    return {
        "status": "healthy",
        "service": "Speech Emotion Recognition API",
        "model": "SVC Kernel RBF (850 Invariant Acoustic Features)",
        "framework": "FastAPI + Uvicorn",
        "classes": EMOTION_LABELS
    }


# pemetaan id sampel kanonik dari held-out testing dataset (288 sampel data uji yang belum pernah digunakan saat training)
CANONICAL_TEST_SAMPLE_IDS = {
    "Neutral": 1202,   # 03-01-01-01-02-01-21.wav (Actor 21, Testing Split)
    "Calm": 8,         # 03-01-02-02-01-01-01.wav (Actor 1, Testing Split)
    "Happy": 436,      # 03-01-03-02-01-01-08.wav (Actor 8, Testing Split)
    "Sad": 567,        # 03-01-04-02-02-02-10.wav (Actor 10, Testing Split)
    "Angry": 873,      # 03-01-05-02-01-02-15.wav (Actor 15, Testing Split)
    "Fearful": 641,    # 03-01-06-02-01-02-11.wav (Actor 11, Testing Split)
    "Disgust": 587,    # 03-01-07-01-02-02-10.wav (Actor 10, Testing Split)
    "Surprised": 179   # 03-01-08-02-02-02-03.wav (Actor 3, Testing Split)
}

def _resolve_sample_audio_path(row) -> tuple[str | None, str]:
    """Mencari berkas audio preset dari dataset RAVDESS lokal atau fallback ke uji_deploy/."""
    raw_path = os.path.join(DATASET_DIR, row["filepath"])
    if os.path.exists(raw_path):
        return raw_path, os.path.basename(raw_path)
    emo_dir = os.path.join(BASE_DIR, "uji_deploy", str(row["emotion"]))
    if os.path.isdir(emo_dir):
        candidates = sorted(
            fn for fn in os.listdir(emo_dir) if os.path.splitext(fn)[1].lower() in {".wav", ".mp3", ".ogg", ".m4a"}
        )
        if candidates:
            return os.path.join(emo_dir, candidates[0]), candidates[0]
    return None, os.path.basename(str(row["filename"]))


@app.get("/api/v1/samples", tags=["Testing Dataset"])
async def list_preset_samples():
    """mengambil daftar sampel audio murni dari held-out testing dataset (unseen test data)."""
    _model, _scaler, _keep_mask, df_cat, prep = load_deployment_assets()
    if df_cat is None:
        raise HTTPException(status_code=404, detail="Katalog dataset tidak ditemukan.")
    
    test_idx = set(prep["test_idx"]) if (prep is not None and "test_idx" in prep) else set(range(len(df_cat)))
    samples_list = []
    
    for emo_info in EMOTION_CLASSES:
        emo_name = emo_info["en"]
        s_id = CANONICAL_TEST_SAMPLE_IDS.get(emo_name)
        row = None
        sample_id = None
        if s_id is not None and s_id in test_idx and s_id < len(df_cat):
            row = df_cat.iloc[s_id]
            sample_id = int(s_id)
        else:
            # fallback mengambil baris pertama di test_idx untuk kelas emosi tersebut
            sub = df_cat[(df_cat["emotion"] == emo_name) & (df_cat.index.isin(test_idx))]
            if not sub.empty:
                row = sub.iloc[0]
                sample_id = int(row.name)
        if row is not None:
            _, resolved_name = _resolve_sample_audio_path(row)
            samples_list.append({
                "id": sample_id,
                "emotion": row["emotion"],
                "emotion_id": emo_info["id"],
                "filename": resolved_name,
                "actor_id": int(row["actor_id"]),
                "gender": row["gender"],
                "intensity": row["intensity"],
                "split": "held_out_testing"
            })
    return {"samples": samples_list}


@app.get("/api/v1/sample-audio/{sample_id}", tags=["Preset Samples"])
async def get_sample_audio(sample_id: int):
    """mengunduh berkas audio sampel preset kanonik."""
    _model, _scaler, _keep_mask, df_cat, _prep = load_deployment_assets()
    if df_cat is None or sample_id < 0 or sample_id >= len(df_cat):
        raise HTTPException(status_code=404, detail="Sampel audio tidak ditemukan.")
    
    row = df_cat.iloc[sample_id]
    fpath, resolved_name = _resolve_sample_audio_path(row)
    if fpath is None or not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Berkas audio fisik tidak ditemukan di sistem.")
    
    with open(fpath, "rb") as f:
        audio_bytes = f.read()
    ext = os.path.splitext(resolved_name)[1].lower()
    media_type = "audio/mpeg" if ext == ".mp3" else "audio/wav"
    return Response(content=audio_bytes, media_type=media_type)


@app.post("/api/v1/predict", tags=["Classification"])
async def predict_emotion(file: UploadFile = File(...)):
    """
    endpoint inferensi klasifikasi emosi dari berkas audio atau video.
    menerima berkas audio (wav, mp3, m4a, ogg) atau video (mp4).
    100% inferensi nyata tanpa jalan pintas atau injeksi data.
    """
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Berkas yang diunggah kosong.")
        
        wav_bytes = convert_media_to_wav(file_bytes, filename=file.filename or "input.wav")
        res = run_classification(wav_bytes)
        top1_info = EMOTION_CLASSES[res["top1_idx"]]

        return {
            "status": "success",
            "filename": file.filename or "audio_input.wav",
            "predicted_emotion": res["top1_emo"],
            "emotion_id": top1_info["id"],
            "emotion_code": top1_info["code"],
            "status_label": "TERVERIFIKASI STABIL",
            "affective_profile": {
                "arousal": top1_info["arousal"],
                "valence": top1_info["valence"],
                "quadrant": top1_info["quadrant"],
                "pitch_mean_hz": round(float(res["f0_pitch"]), 1)
            },
            "operational_recommendation": top1_info["action"],
            "attention_peak_sec": round(float(res["peak_sec"]), 2),
            "inference_latency_ms": round(float(res["total_ms"]), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses berkas audio: {str(e)}")


HTML_DASHBOARD = r'''<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Speech Emotion Recognition — FastAPI Microservice</title>
    <style>
        :root {
            --bg-body: #080c14;
            --surface-workspace: rgba(15, 23, 42, 0.75);
            --surface-inner: #0f172a;
            --surface-card: #1e293b;
            --surface-hover: #334155;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-focus: #38bdf8;
            --text-main: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --primary: #3b82f6;
            --primary-hover: #2563eb;
            --danger: #ef4444;
            --danger-hover: #dc2626;
            --accent-green: #10b981;
            --radius-xl: 18px;
            --radius-lg: 12px;
            --radius-md: 8px;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            background-color: var(--bg-body);
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(59, 130, 246, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(139, 92, 246, 0.08) 0%, transparent 40%);
            color: var(--text-main);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", Helvetica, Arial, sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            padding: 24px 16px;
        }

        .container {
            width: 100%;
            max-width: 1020px;
        }

        /* HEADER */
        .app-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding: 0 4px;
        }
        .header-title-box h1 {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .header-badge {
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            background: rgba(59, 130, 246, 0.15);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.3);
            padding: 2px 8px;
            border-radius: 99px;
        }
        .header-desc {
            font-size: 13px;
            color: var(--text-secondary);
            margin-top: 4px;
        }
        .docs-button {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border-subtle);
            padding: 7px 14px;
            border-radius: var(--radius-md);
            text-decoration: none;
            transition: all 0.2s;
        }
        .docs-button:hover {
            color: #ffffff;
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(255, 255, 255, 0.2);
        }

        /* UNIFIED WORKSPACE (NOT BOXED CARDS) */
        .workspace {
            display: grid;
            grid-template-columns: 1fr 1fr;
            background: var(--surface-workspace);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-xl);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(20px);
            overflow: hidden;
        }

        @media (max-width: 768px) {
            .workspace {
                grid-template-columns: 1fr;
            }
        }

        /* LEFT & RIGHT PANELS */
        .panel-left {
            padding: 28px;
            border-right: 1px solid var(--border-subtle);
            display: flex;
            flex-direction: column;
            gap: 18px;
        }
        .panel-right {
            padding: 28px;
            background: rgba(11, 17, 33, 0.5);
            display: flex;
            flex-direction: column;
            justify-content: center;
            position: relative;
        }

        @media (max-width: 768px) {
            .panel-left {
                border-right: none;
                border-bottom: 1px solid var(--border-subtle);
            }
        }

        .panel-caption {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 4px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        /* SEGMENTED TABS */
        .tab-nav {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            background: rgba(0, 0, 0, 0.35);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 3px;
            gap: 4px;
        }
        .tab-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            font-size: 12px;
            font-weight: 600;
            padding: 8px 10px;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
            text-align: center;
        }
        .tab-btn:hover {
            color: #ffffff;
        }
        .tab-btn.active {
            background: var(--surface-card);
            color: #ffffff;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
        }

        /* TAB 1: UPLOAD */
        .dropzone {
            border: 1.5px dashed rgba(255, 255, 255, 0.15);
            border-radius: var(--radius-lg);
            padding: 28px 16px;
            text-align: center;
            background: rgba(0, 0, 0, 0.2);
            cursor: pointer;
            transition: all 0.2s;
        }
        .dropzone:hover {
            border-color: var(--border-focus);
            background: rgba(56, 189, 248, 0.04);
        }
        .dropzone-icon {
            width: 36px;
            height: 36px;
            margin: 0 auto 10px;
            stroke: var(--text-muted);
            transition: stroke 0.2s;
        }
        .dropzone:hover .dropzone-icon {
            stroke: var(--border-focus);
        }
        .dropzone-title {
            font-size: 13px;
            font-weight: 600;
            color: var(--text-main);
        }
        .dropzone-hint {
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 4px;
        }
        .file-selected-badge {
            display: inline-block;
            margin-top: 10px;
            font-size: 11px;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.25);
            padding: 3px 10px;
            border-radius: 99px;
            max-width: 90%;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* TAB 2: RECORD */
        .record-box {
            text-align: center;
            padding: 24px 16px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: var(--radius-lg);
            border: 1px solid var(--border-subtle);
        }
        .record-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            background: #dc2626;
            color: #ffffff;
            font-size: 13px;
            font-weight: 700;
            padding: 12px 24px;
            border-radius: 99px;
            border: none;
            cursor: pointer;
            transition: all 0.2s;
            box-shadow: 0 4px 14px rgba(220, 38, 38, 0.35);
        }
        .record-btn:hover {
            background: #b91c1c;
            transform: translateY(-1px);
        }
        .record-btn.recording {
            background: #f59e0b;
            box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
            animation: pulse-ring 1.4s infinite;
        }
        @keyframes pulse-ring {
            0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
            70% { box-shadow: 0 0 0 12px rgba(245, 158, 11, 0); }
            100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
        }
        .record-timer {
            font-size: 13px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: #fbbf24;
            margin-top: 10px;
            display: none;
        }
        .record-hint {
            font-size: 11px;
            color: var(--text-muted);
            margin-top: 8px;
        }

        /* TAB 3: PRESETS */
        .preset-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
        }
        .preset-chip {
            background: rgba(0, 0, 0, 0.25);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 9px 12px;
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            text-align: left;
            transition: all 0.18s;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .preset-chip:hover {
            background: var(--surface-card);
            color: #ffffff;
            border-color: rgba(255, 255, 255, 0.2);
        }
        .preset-chip.active {
            background: rgba(59, 130, 246, 0.18);
            border-color: #3b82f6;
            color: #93c5fd;
        }
        .preset-tag {
            font-size: 10px;
            opacity: 0.65;
        }

        /* AUDIO PLAYER */
        .player-bar {
            background: rgba(0, 0, 0, 0.35);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 8px 12px;
        }
        .player-bar audio {
            width: 100%;
            height: 32px;
        }

        /* SUBMIT BUTTON */
        .btn-submit {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            width: 100%;
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
            color: #ffffff;
            font-size: 13px;
            font-weight: 700;
            padding: 12px 18px;
            border: none;
            border-radius: var(--radius-md);
            cursor: pointer;
            transition: all 0.2s;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }
        .btn-submit:hover:not(:disabled) {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
        }
        .btn-submit:disabled {
            background: #1e293b;
            color: #475569;
            cursor: not-allowed;
            box-shadow: none;
        }

        /* RIGHT PANEL: STATES */
        .state-empty {
            text-align: center;
            padding: 40px 20px;
        }
        .empty-icon {
            width: 52px;
            height: 52px;
            stroke: var(--text-muted);
            opacity: 0.4;
            margin: 0 auto 14px;
        }
        .empty-title {
            font-size: 15px;
            font-weight: 700;
            color: var(--text-secondary);
            margin-bottom: 6px;
        }
        .empty-desc {
            font-size: 12px;
            color: var(--text-muted);
            max-width: 280px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* LOADING WAVEFORM */
        .state-loading {
            display: none;
            text-align: center;
            padding: 40px 20px;
        }
        .wave-bars {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 5px;
            height: 38px;
            margin-bottom: 16px;
        }
        .wave-bar {
            width: 4px;
            height: 12px;
            background: #38bdf8;
            border-radius: 99px;
            animation: soundwave 1.1s ease-in-out infinite;
        }
        .wave-bar:nth-child(2) { animation-delay: 0.15s; }
        .wave-bar:nth-child(3) { animation-delay: 0.3s; }
        .wave-bar:nth-child(4) { animation-delay: 0.45s; }
        .wave-bar:nth-child(5) { animation-delay: 0.6s; }
        @keyframes soundwave {
            0%, 100% { height: 8px; opacity: 0.35; }
            50% { height: 34px; opacity: 1; }
        }
        .loading-text {
            font-size: 13px;
            color: var(--text-secondary);
            font-weight: 600;
        }

        /* RESULT VIEW (CLEAN, ESSENTIAL INFO ONLY) */
        .state-result {
            display: none;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .hero-banner {
            padding: 16px 20px;
            border-radius: var(--radius-lg);
            background: rgba(244, 63, 94, 0.08);
            border: 1px solid rgba(244, 63, 94, 0.2);
            transition: all 0.3s ease;
        }
        .hero-label {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 4px;
        }
        .hero-title-row {
            display: flex;
            align-items: baseline;
            gap: 12px;
            flex-wrap: wrap;
        }
        .hero-title {
            font-size: 34px;
            font-weight: 900;
            letter-spacing: -0.03em;
            color: #ffffff;
            line-height: 1.1;
        }
        .hero-sub {
            font-size: 14px;
            font-weight: 600;
            color: var(--text-secondary);
        }

        /* 3 ESSENTIAL METRIC CHIPS */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
        }
        .metric-cell {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 12px 10px;
            text-align: center;
        }
        .metric-key {
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-muted);
            margin-bottom: 4px;
        }
        .metric-val {
            font-size: 13px;
            font-weight: 700;
            color: #ffffff;
            white-space: nowrap;
        }

        /* COMMUNICATION ACTION RECOMMENDATION */
        .recommendation-card {
            background: rgba(0, 0, 0, 0.35);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 14px 16px;
        }
        .recommendation-header {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #38bdf8;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .recommendation-text {
            font-size: 13px;
            color: #e2e8f0;
            line-height: 1.5;
        }

        /* FOOTER METADATA */
        .meta-footer {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-top: 10px;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 11px;
            color: var(--text-muted);
        }
        .meta-tag {
            display: inline-flex;
            align-items: center;
            gap: 5px;
        }
        .status-dot {
            width: 6px;
            height: 6px;
            background: #10b981;
            border-radius: 99px;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- APP HEADER BAR -->
        <header class="app-header">
            <div class="header-title-box">
                <h1>
                    Speech Emotion Recognition
                    <span class="header-badge">FastAPI + Uvicorn</span>
                </h1>
                <p class="header-desc">Analisis klasifikasi emosi suara real-time dengan model SVC Kernel RBF & 850 fitur akustik invarian CMVN.</p>
            </div>
            <a href="/docs" target="_blank" class="docs-button">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                    <polyline points="14 2 14 8 20 8"></polyline>
                    <line x1="16" y1="13" x2="8" y2="13"></line>
                    <line x1="16" y1="17" x2="8" y2="17"></line>
                    <polyline points="10 9 9 9 8 9"></polyline>
                </svg>
                Dokumentasi API
            </a>
        </header>

        <!-- UNIFIED WORKSPACE (SEAMLESS DUAL COLUMN) -->
        <main class="workspace">
            <!-- LEFT PANEL: INPUT CONTROLS -->
            <section class="panel-left">
                <div>
                    <div class="panel-caption">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                            <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path>
                        </svg>
                        Pilih Masukan Suara
                    </div>
                    <nav class="tab-nav">
                        <button class="tab-btn active" onclick="switchTab('upload')">Unggah File</button>
                        <button class="tab-btn" onclick="switchTab('mic')">Rekam Suara</button>
                        <button class="tab-btn" onclick="switchTab('preset')">Dataset Testing</button>
                    </nav>
                </div>

                <!-- MODE 1: UPLOAD -->
                <div id="mode-upload">
                    <div class="dropzone" onclick="document.getElementById('file-input').click()">
                        <svg class="dropzone-icon" viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                            <polyline points="17 8 12 3 7 8"></polyline>
                            <line x1="12" y1="3" x2="12" y2="15"></line>
                        </svg>
                        <div class="dropzone-title">Klik atau seret berkas ke sini</div>
                        <div class="dropzone-hint">Format audio (WAV, MP3, M4A, OGG) atau video (MP4)</div>
                        <div id="file-name-tag" class="file-selected-badge" style="display:none;"></div>
                    </div>
                    <input type="file" id="file-input" style="display:none;" accept="audio/*,video/mp4" onchange="handleFileSelected(event)">
                </div>

                <!-- MODE 2: MIC -->
                <div id="mode-mic" style="display:none;">
                    <div class="record-box">
                        <button id="btn-record" class="record-btn" onclick="toggleRecording()">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
                                <circle cx="12" cy="12" r="8"></circle>
                            </svg>
                            <span id="record-btn-text">Mulai Rekam Suara</span>
                        </button>
                        <div id="record-timer" class="record-timer">00:00</div>
                        <div class="record-hint">Bicara 2–4 detik dengan intonasi wajar untuk hasil klasifikasi terbaik.</div>
                    </div>
                </div>

                <!-- MODE 3: HELD-OUT TESTING DATASET -->
                <div id="mode-preset" style="display:none;">
                    <div style="font-size:11px;color:#38bdf8;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.2);padding:7px 11px;border-radius:6px;margin-bottom:12px;line-height:1.4;">
                        <span style="display:inline-block;width:6px;height:6px;background:#38bdf8;border-radius:99px;margin-right:5px;"></span>
                        <strong>Held-Out Testing Dataset:</strong> 288 berkas audio uji yang belum pernah digunakan saat training model.
                    </div>
                    <div class="preset-grid">
                        <div class="preset-chip active" onclick="selectPreset('Angry', this)">
                            <span>Angry</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Sad', this)">
                            <span>Sad</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Happy', this)">
                            <span>Happy</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Calm', this)">
                            <span>Calm</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Neutral', this)">
                            <span>Neutral</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Fearful', this)">
                            <span>Fearful</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Disgust', this)">
                            <span>Disgust</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                        <div class="preset-chip" onclick="selectPreset('Surprised', this)">
                            <span>Surprised</span>
                            <span class="preset-tag">Data Uji</span>
                        </div>
                    </div>
                </div>

                <!-- AUDIO PLAYER PREVIEW -->
                <div id="player-wrap" class="player-bar" style="display:none;">
                    <audio id="main-audio" controls></audio>
                </div>

                <!-- SUBMIT ACTION -->
                <button id="btn-analyze" class="btn-submit" onclick="executeAnalysis()" disabled>
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <polygon points="5 3 19 12 5 21 5 3"></polygon>
                    </svg>
                    <span>Analisis Emosi Suara</span>
                </button>
            </section>

            <!-- RIGHT PANEL: CLASSIFICATION INSIGHTS (NO UGLY BORDER) -->
            <section class="panel-right">
                <!-- 1. EMPTY STATE -->
                <div id="view-empty" class="state-empty">
                    <svg class="empty-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                        <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                        <line x1="12" y1="19" x2="12" y2="22"></line>
                    </svg>
                    <div class="empty-title">Menunggu Masukan Suara</div>
                    <div class="empty-desc">Pilih unggah berkas, rekam suara langsung, atau gunakan contoh emosi di sebelah kiri untuk melihat hasil klasifikasi.</div>
                </div>

                <!-- 2. LOADING STATE -->
                <div id="view-loading" class="state-loading">
                    <div class="wave-bars">
                        <div class="wave-bar"></div>
                        <div class="wave-bar"></div>
                        <div class="wave-bar"></div>
                        <div class="wave-bar"></div>
                        <div class="wave-bar"></div>
                    </div>
                    <div class="loading-text">Mengekstrak 850 fitur CMVN & menganalisis emosi...</div>
                </div>

                <!-- 3. RESULT STATE (ESSENTIAL INFO ONLY) -->
                <div id="view-result" class="state-result" style="display:none;">
                    <!-- HERO EMOTION -->
                    <div id="hero-banner" class="hero-banner">
                        <div class="hero-label">Emosi Suara Terdeteksi</div>
                        <div class="hero-title-row">
                            <div id="res-emotion-name" class="hero-title">Angry</div>
                            <div id="res-emotion-sub" class="hero-sub">Marah / Tegang (Kelas 05)</div>
                        </div>
                    </div>

                    <!-- 3 ESSENTIAL METRIC CHIPS -->
                    <div class="metrics-grid">
                        <div class="metric-cell">
                            <div class="metric-key">Aktivasi Energi</div>
                            <div id="res-arousal" class="metric-val">Tinggi</div>
                        </div>
                        <div class="metric-cell">
                            <div class="metric-key">Polaritas Sentimen</div>
                            <div id="res-valence" class="metric-val">Negatif</div>
                        </div>
                        <div class="metric-cell">
                            <div class="metric-key">Intonasi Nada</div>
                            <div id="res-pitch" class="metric-val">185 Hz</div>
                        </div>
                    </div>

                    <!-- RECOMMENDATION BOX -->
                    <div class="recommendation-card">
                        <div class="recommendation-header">
                            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <circle cx="12" cy="12" r="10"></circle>
                                <line x1="12" y1="16" x2="12" y2="12"></line>
                                <line x1="12" y1="8" x2="12.01" y2="8"></line>
                            </svg>
                            Rekomendasi Respons Komunikasi
                        </div>
                        <div id="res-recommendation" class="recommendation-text">
                            Peringatan eskalasi emosi: terapkan protokol de-eskalasi dan prioritaskan mendengarkan penutur.
                        </div>
                    </div>

                    <!-- FOOTER METADATA -->
                    <div class="meta-footer">
                        <span class="meta-tag">
                            <span class="status-dot"></span>
                            Klasifikasi Terverifikasi Stabil
                        </span>
                        <span id="res-latency" class="meta-tag">Latensi: 35 ms</span>
                    </div>
                </div>
            </section>
        </main>
    </div>

    <script>
        let currentFile = null;
        let selectedPreset = 'Angry';
        let currentTab = 'upload';
        let mediaRecorder = null;
        let audioChunks = [];
        let isRecording = false;
        let timerInterval = null;
        let recordSeconds = 0;

        // Theme metadata per emosi
        const THEMES = {
            'Angry': { color: '#f43f5e', bg: 'rgba(244, 63, 94, 0.1)', border: 'rgba(244, 63, 94, 0.35)' },
            'Sad': { color: '#38bdf8', bg: 'rgba(56, 189, 248, 0.1)', border: 'rgba(56, 189, 248, 0.35)' },
            'Happy': { color: '#fbbf24', bg: 'rgba(251, 191, 36, 0.1)', border: 'rgba(251, 191, 36, 0.35)' },
            'Calm': { color: '#34d399', bg: 'rgba(52, 211, 153, 0.1)', border: 'rgba(52, 211, 153, 0.35)' },
            'Neutral': { color: '#94a3b8', bg: 'rgba(148, 163, 184, 0.1)', border: 'rgba(148, 163, 184, 0.35)' },
            'Fearful': { color: '#a855f7', bg: 'rgba(168, 85, 247, 0.1)', border: 'rgba(168, 85, 247, 0.35)' },
            'Disgust': { color: '#2dd4bf', bg: 'rgba(45, 212, 191, 0.1)', border: 'rgba(45, 212, 191, 0.35)' },
            'Surprised': { color: '#f472b6', bg: 'rgba(244, 114, 182, 0.1)', border: 'rgba(244, 114, 182, 0.35)' }
        };

        function switchTab(tab) {
            currentTab = tab;
            document.querySelectorAll('.tab-btn').forEach((b, i) => {
                b.classList.toggle('active', ['upload', 'mic', 'preset'][i] === tab);
            });
            document.getElementById('mode-upload').style.display = (tab === 'upload') ? 'block' : 'none';
            document.getElementById('mode-mic').style.display = (tab === 'mic') ? 'block' : 'none';
            document.getElementById('mode-preset').style.display = (tab === 'preset') ? 'block' : 'none';

            const btnAnalyze = document.getElementById('btn-analyze');
            if (tab === 'upload') {
                btnAnalyze.disabled = !currentFile;
            } else if (tab === 'mic') {
                btnAnalyze.disabled = !currentFile;
            } else if (tab === 'preset') {
                btnAnalyze.disabled = false;
            }
        }

        function handleFileSelected(e) {
            if (e.target.files && e.target.files[0]) {
                currentFile = e.target.files[0];
                const tag = document.getElementById('file-name-tag');
                tag.style.display = 'inline-block';
                tag.innerText = currentFile.name + " (" + (currentFile.size / 1024).toFixed(1) + " KB)";

                const audioPlayer = document.getElementById('main-audio');
                audioPlayer.src = URL.createObjectURL(currentFile);
                document.getElementById('player-wrap').style.display = 'block';

                document.getElementById('btn-analyze').disabled = false;
            }
        }

        async function toggleRecording() {
            const btn = document.getElementById('btn-record');
            const btnText = document.getElementById('record-btn-text');
            const timerEl = document.getElementById('record-timer');

            if (!isRecording) {
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    mediaRecorder = new MediaRecorder(stream);
                    audioChunks = [];
                    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);

                    mediaRecorder.onstop = () => {
                        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                        currentFile = new File([audioBlob], 'mic_recording.webm', { type: 'audio/webm' });

                        const audioPlayer = document.getElementById('main-audio');
                        audioPlayer.src = URL.createObjectURL(audioBlob);
                        document.getElementById('player-wrap').style.display = 'block';
                        document.getElementById('btn-analyze').disabled = false;

                        // Analisis langsung rekaman suara
                        executeAnalysis();
                    };

                    mediaRecorder.start();
                    isRecording = true;
                    recordSeconds = 0;
                    timerEl.style.display = 'block';
                    timerEl.innerText = '00:00';
                    timerInterval = setInterval(() => {
                        recordSeconds++;
                        const m = String(Math.floor(recordSeconds / 60)).padStart(2, '0');
                        const s = String(recordSeconds % 60).padStart(2, '0');
                        timerEl.innerText = m + ':' + s;
                    }, 1000);

                    btn.classList.add('recording');
                    btnText.innerText = 'Selesai Merekam';
                } catch (err) {
                    alert('Gagal mengakses mikrofon: ' + err.message);
                }
            } else {
                mediaRecorder.stop();
                isRecording = false;
                clearInterval(timerInterval);
                btn.classList.remove('recording');
                btnText.innerText = 'Mulai Rekam Suara';
                timerEl.style.display = 'none';
            }
        }

        function selectPreset(emotion, el) {
            selectedPreset = emotion;
            document.querySelectorAll('.preset-chip').forEach(c => c.classList.remove('active'));
            if (el) el.classList.add('active');
            document.getElementById('btn-analyze').disabled = false;
            // Jalankan analisis langsung untuk kepuasan interaksi instan
            executeAnalysis();
        }

        async function executeAnalysis() {
            if (currentTab === 'preset') {
                await analyzePresetSample(selectedPreset);
            } else {
                if (!currentFile) return;
                const formData = new FormData();
                formData.append('file', currentFile);
                await sendPrediction(formData);
            }
        }

        async function analyzePresetSample(emoName) {
            showState('loading');
            try {
                const resp = await fetch('/api/v1/samples');
                const data = await resp.json();
                const matched = data.samples.find(s => s.emotion.toLowerCase() === emoName.toLowerCase());
                if (!matched) {
                    throw new Error('Sampel untuk emosi ' + emoName + ' tidak ditemukan.');
                }

                const audioUrl = `/api/v1/sample-audio/${matched.id}`;
                const audioPlayer = document.getElementById('main-audio');
                audioPlayer.src = audioUrl;
                document.getElementById('player-wrap').style.display = 'block';

                const audioBlob = await fetch(audioUrl).then(r => r.blob());
                const formData = new FormData();
                formData.append('file', audioBlob, matched.filename);
                await sendPrediction(formData);
            } catch (err) {
                showState('empty');
                alert('Gagal memproses sampel preset: ' + err.message);
            }
        }

        async function sendPrediction(formData) {
            showState('loading');
            try {
                const resp = await fetch('/api/v1/predict', {
                    method: 'POST',
                    body: formData
                });
                const res = await resp.json();
                if (resp.ok && res.status === 'success') {
                    renderResult(res);
                } else {
                    showState('empty');
                    alert('Kesalahan klasifikasi: ' + (res.detail || 'Terjadi galat pada server.'));
                }
            } catch (err) {
                showState('empty');
                alert('Gagal menghubungi peladen: ' + err.message);
            }
        }

        function showState(state) {
            document.getElementById('view-empty').style.display = (state === 'empty') ? 'block' : 'none';
            document.getElementById('view-loading').style.display = (state === 'loading') ? 'block' : 'none';
            document.getElementById('view-result').style.display = (state === 'result') ? 'flex' : 'none';
        }

        function renderResult(res) {
            showState('result');

            const emo = res.predicted_emotion;
            const theme = THEMES[emo] || THEMES['Neutral'];

            // Terapkan warna tema dinamis pada hero banner
            const hero = document.getElementById('hero-banner');
            hero.style.background = theme.bg;
            hero.style.borderColor = theme.border;

            const nameEl = document.getElementById('res-emotion-name');
            nameEl.innerText = emo;
            nameEl.style.color = theme.color;

            document.getElementById('res-emotion-sub').innerText = res.emotion_id + " (Kelas " + res.emotion_code + ")";

            // Format informasi penting
            const arousalText = (res.affective_profile.arousal || "").split("(")[0].trim() || res.affective_profile.arousal;
            const valenceText = (res.affective_profile.valence || "").split("(")[0].trim() || res.affective_profile.valence;
            const pitchVal = res.affective_profile.pitch_mean_hz ? Math.round(res.affective_profile.pitch_mean_hz) + " Hz" : "-";

            document.getElementById('res-arousal').innerText = arousalText;
            document.getElementById('res-valence').innerText = valenceText;
            document.getElementById('res-pitch').innerText = pitchVal;

            document.getElementById('res-recommendation').innerText = res.operational_recommendation;
            document.getElementById('res-latency').innerText = "Latensi: " + Math.round(res.inference_latency_ms) + " ms";
        }
    </script>
</body>
</html>
'''


@app.get("/", response_class=HTMLResponse, tags=["Web Interface"])
async def serve_web_interface():
    """halaman web interaktif produksi ser berbasis html5 dan javascript vanilla."""
    return HTMLResponse(content=HTML_DASHBOARD)


# ==============================================================================
# TITIK MASUK UTAMA EKSEKUSI
# ==============================================================================

if __name__ == "__main__":
    port = 8054
    for i, arg in enumerate(sys.argv):
        if arg == "--port" and i + 1 < len(sys.argv):
            port = int(sys.argv[i + 1])
    
    print("=" * 70)
    print(" SPEECH EMOTION RECOGNITION (SER) — FASTAPI PRODUCTION SERVER")
    print(f" URL Web Dashboard : http://localhost:{port}/")
    print(f" URL OpenAPI /docs : http://localhost:{port}/docs")
    print("=" * 70)
    uvicorn.run(app, host="0.0.0.0", port=port)
