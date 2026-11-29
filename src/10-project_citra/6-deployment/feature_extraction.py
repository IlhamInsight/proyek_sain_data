import os
from pathlib import Path

import numpy as np
import pywt
from PIL import Image, ImageOps, ImageStat
from scipy import ndimage, signal

# Pastikan cache bobot pretrained berada secara lokal di dalam folder proyek agar bekerja 100% offline
_DEFAULT_TORCH_CACHE = Path(__file__).resolve().parent / ".torch_cache"
if not _DEFAULT_TORCH_CACHE.exists():
    _ALT_CACHE = Path(__file__).resolve().parents[1] / ".torch_cache"
    if _ALT_CACHE.exists():
        _DEFAULT_TORCH_CACHE = _ALT_CACHE
os.environ.setdefault("TORCH_HOME", str(_DEFAULT_TORCH_CACHE))

import torch
import torch.nn as nn
from torchvision import models, transforms


# 79 fitur visual klasik & struktural (dapat diinterpretasi secara fisik)
CLASSICAL_FEATURE_COLUMNS = [
    # 1. Keragaman warna klasik (standar deviasi RGB/HSV & warna oponen)
    "std_red",
    "std_green",
    "std_blue",
    "std_overall",
    "hue_std",
    "sat_mean",
    "sat_std",
    "val_std",
    "rg_std",
    "yb_std",
    # 2. Deteksi gumpalan/pulau alas kaki zona lantai (Morphological Top-Hat)
    "bot_sal_mean",
    "bot_sal_std",
    "bot_vs_mid_sal",
    "n_islands",
    "bot_islands",
    "largest_island_ratio",
    "island_nn_mean",
    "island_nn_std",
    "fl_bbox_area",
    "fl_packing",
    "fl_dist_mean",
    "fl_dist_p75",
    "fl_spread_x",
    "fl_spread_y",
    "fl_elongation",
    # 3. Orientasi terurut & Radon zona lantai (invarian sudut perspektif diagonal)
    "dom1_share",
    "dom2_share",
    "dom3_share",
    "orient_entropy",
    "orient_gini",
    "fl_orient_ent",
    "fl_orient_gini",
    "fl_dom2_share",
    "fl_radon_cv_max",
    "fl_radon_aniso",
    "fl_radon_peak",
    "fl_radon_gini_max",
    # 4. Sebaran tepi spasial multi-grid & geometri foreground global
    "spatial_edge_entropy",
    "ed_cv",
    "ed_gini",
    "fine_entropy",
    "fine_cv",
    "fine_gini",
    "fg_ratio",
    "fg_spread_x",
    "fg_spread_y",
    "fg_spread_diag",
    "fg_dist_mean",
    "fg_dist_p75",
    # 5. Simetri spasial & rasio pusat/tepi
    "lr_edge_sym",
    "tb_edge_sym",
    "tb_gray_corr",
    "center_border_ratio",
    "inner_outer_ratio",
    # 6. Spektrum Frekuensi 2D FFT (Radial & Angular)
    "fft_ang_entropy",
    "fft_ang_gini",
    "fft_ang_top2",
    "fft_band_0",
    "fft_band_1",
    "fft_band_2",
    "fft_band_3",
    "fft_band_4",
    "fft_band_5",
    # 7. LCN + 2D Directional Gabor Consistency & Dekomposisi Wavelet 2D (db2)
    "gab_ent_S1",
    "gab_top2_S1",
    "gab_nh_sim_S1",
    "gab_nv_sim_S1",
    "gab_sp_gini_S1",
    "gab_ent_S2",
    "gab_top2_S2",
    "gab_nh_sim_S2",
    "gab_nv_sim_S2",
    "gab_sp_gini_S2",
    "dwt_ener_L1",
    "dwt_aniso_L1",
    "dwt_ener_L2",
    "dwt_aniso_L2",
    "dwt_ener_L3",
    "dwt_aniso_L3",
]

DEEP_MNV3_COLUMNS = [f"mnv3_full_{i}" for i in range(576)] + [f"mnv3_floor_{i}" for i in range(576)]
DEEP_EFFB0_COLUMNS = [f"effb0_full_{i}" for i in range(1280)] + [f"effb0_floor_{i}" for i in range(1280)]

# Total 3.791 fitur hibrida: 79 Fitur Klasik + 1.152 MobileNetV3-Small + 2.560 EfficientNet-B0
FEATURE_COLUMNS = CLASSICAL_FEATURE_COLUMNS + DEEP_MNV3_COLUMNS + DEEP_EFFB0_COLUMNS


def _gini(arr: np.ndarray) -> float:
    a = np.sort(np.abs(arr.ravel()))
    n = len(a)
    if n == 0 or a.sum() < 1e-12:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((np.sum((2 * idx - n - 1) * a)) / (n * np.sum(a)))


def _make_gabor_bank() -> list[tuple[float, int, np.ndarray]]:
    bank = []
    for sigma, lambd in [(2.5, 5.0), (5.5, 11.0)]:
        rad = int(2.5 * sigma)
        y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
        for k in range(6):
            theta = k * np.pi / 6.0
            xr = x * np.cos(theta) + y * np.sin(theta)
            yr = -x * np.sin(theta) + y * np.cos(theta)
            env = np.exp(-(xr ** 2 + 0.35 * yr ** 2) / (2 * sigma ** 2))
            real = env * np.cos(2 * np.pi * xr / lambd)
            real -= real.mean()
            real /= np.linalg.norm(real) + 1e-8
            imag = env * np.sin(2 * np.pi * xr / lambd)
            imag -= imag.mean()
            imag /= np.linalg.norm(imag) + 1e-8
            bank.append((sigma, k, real + 1j * imag))
    return bank


GABOR_COMPLEX = _make_gabor_bank()

_DEEP_EXTRACTORS = None
_DEEP_PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _get_deep_extractors():
    """Memuat frozen pretrained MobileNetV3-Small & EfficientNet-B0 secara lazy (0 parameter dilatih ulang)."""
    global _DEEP_EXTRACTORS
    if _DEEP_EXTRACTORS is None:
        mnv3 = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        mnv3_feat = nn.Sequential(mnv3.features, mnv3.avgpool, nn.Flatten()).eval()
        for p in mnv3_feat.parameters():
            p.requires_grad_(False)

        eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        eff_feat = nn.Sequential(eff.features, eff.avgpool, nn.Flatten()).eval()
        for p in eff_feat.parameters():
            p.requires_grad_(False)

        _DEEP_EXTRACTORS = (mnv3_feat, eff_feat)
    return _DEEP_EXTRACTORS


@torch.no_grad()
def _extract_deep_embedding_single(image_oriented: Image.Image) -> np.ndarray:
    """Mengekstrak embedding semantik multi-view (Full View + Lower 72% Floor/Rack View) yang dinormalisasi L2."""
    mnv3_feat, eff_feat = _get_deep_extractors()
    w, h = image_oriented.size
    lower_crop = image_oriented.crop((0, int(h * 0.28), w, h))
    batch = torch.stack([_DEEP_PREPROCESS(image_oriented), _DEEP_PREPROCESS(lower_crop)])

    e_mn = mnv3_feat(batch).numpy()
    e_ef = eff_feat(batch).numpy()

    e_mn = e_mn / (np.linalg.norm(e_mn, axis=1, keepdims=True) + 1e-8)
    e_ef = e_ef / (np.linalg.norm(e_ef, axis=1, keepdims=True) + 1e-8)
    return np.concatenate([e_mn[0], e_mn[1], e_ef[0], e_ef[1]]).astype(np.float32)


def extract_classical_only(image_oriented: Image.Image) -> dict[str, float | int]:
    """Mengekstrak 79 fitur klasik + metadata dimensi & warna rata-rata."""
    w_orig, h_orig = image_oriented.size
    resized = image_oriented.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32)
    hsv_img = resized.convert("HSV")
    hsv = np.asarray(hsv_img, dtype=np.float32)

    rgb_stats = ImageStat.Stat(resized)
    r_m, g_m, b_m = rgb_stats.mean
    r_s, g_s, b_s = rgb_stats.stddev
    hsv_stats = ImageStat.Stat(hsv_img)
    h_m, s_m, v_m = hsv_stats.mean
    h_s, s_s, v_s = hsv_stats.stddev
    rg_std = float((rgb[:, :, 0] - rgb[:, :, 1]).std())
    yb_std = float((0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]).std())

    gray_raw = np.asarray(resized.convert("L"), dtype=np.float32)
    p2, p98 = np.percentile(gray_raw, [2, 98])
    gray_cs = np.clip((gray_raw - p2) / (p98 - p2 + 1e-6), 0.0, 1.0)
    gray_med = ndimage.median_filter(gray_cs, size=3)
    gray_norm = (gray_raw - gray_raw.mean()) / (gray_raw.std() + 1e-6)

    floor_med = gray_med[94:, :]
    floor_sat = hsv[94:, :, 1] / 255.0
    bg_close = ndimage.grey_closing(floor_med, size=(23, 23))
    bg_open = ndimage.grey_opening(floor_med, size=(23, 23))
    black_tophat = np.maximum(0.0, bg_close - floor_med)
    white_tophat = np.maximum(0.0, floor_med - bg_open)
    shoe_salience = (
        0.60 * black_tophat
        + 0.25 * white_tophat
        + 0.15 * np.maximum(0.0, floor_sat - np.median(floor_sat))
    )
    shoe_salience = ndimage.gaussian_filter(shoe_salience, sigma=1.5)

    bot_sal = shoe_salience[-54:, :]
    mid_sal = shoe_salience[:-54, :]
    bot_sal_mean = float(bot_sal.mean())
    bot_sal_std = float(bot_sal.std())
    bot_vs_mid_sal = float((bot_sal_mean + 0.005) / (float(mid_sal.mean()) + 0.005))

    sal_th = max(0.08, float(np.mean(shoe_salience) + 0.9 * np.std(shoe_salience)))
    shoe_mask = shoe_salience > sal_th
    shoe_mask = ndimage.binary_opening(shoe_mask, structure=np.ones((3, 3)))
    shoe_mask = ndimage.binary_closing(shoe_mask, structure=np.ones((5, 5)))

    labeled, n_raw = ndimage.label(shoe_mask)
    valid_blobs, centroids = [], []
    for bid in range(1, n_raw + 1):
        by, bx = np.where(labeled == bid)
        if len(by) >= 20:
            valid_blobs.append(len(by))
            centroids.append((float(by.mean()), float(bx.mean())))

    n_islands = len(valid_blobs)
    tot_shoe_px = float(sum(valid_blobs))
    largest_island_ratio = float(max(valid_blobs) / (tot_shoe_px + 1e-6)) if n_islands > 0 else 1.0

    if len(centroids) >= 2:
        pts = np.array(centroids)
        dmat = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(dmat, 1e9)
        nn_dists = dmat.min(axis=1) / 224.0
        island_nn_mean = float(nn_dists.mean())
        island_nn_std = float(nn_dists.std())
    else:
        island_nn_mean, island_nn_std = 0.0, 0.0

    if shoe_mask.sum() > 25:
        ys_s, xs_s = np.where(shoe_mask)
        H_fl, W_fl = shoe_mask.shape
        box_h = ys_s.max() - ys_s.min() + 1
        box_w = xs_s.max() - xs_s.min() + 1
        fl_bbox_area = float(box_h * box_w) / float(H_fl * W_fl)
        fl_packing = float(shoe_mask.sum() / (box_h * box_w + 1e-6))
        fl_cy, fl_cx = ys_s.mean(), xs_s.mean()
        fl_dists = np.sqrt(((ys_s - fl_cy) / H_fl) ** 2 + ((xs_s - fl_cx) / W_fl) ** 2)
        fl_dist_mean = float(fl_dists.mean())
        fl_dist_p75 = float(np.percentile(fl_dists, 75))
        fl_spread_x = float(np.std(xs_s) / W_fl)
        fl_spread_y = float(np.std(ys_s) / H_fl)
        cov_s = np.cov(np.vstack([xs_s, ys_s]))
        ev_s = np.linalg.eigvalsh(cov_s)
        fl_elongation = float((ev_s[1] - ev_s[0]) / (ev_s[1] + ev_s[0] + 1e-8))
    else:
        fl_bbox_area, fl_packing, fl_dist_mean, fl_dist_p75 = 0.0, 1.0, 0.0, 0.0
        fl_spread_x, fl_spread_y, fl_elongation = 0.0, 0.0, 0.0

    _, bot_islands = ndimage.label(shoe_mask[-50:, :])

    gx = ndimage.sobel(gray_med, axis=1)
    gy = ndimage.sobel(gray_med, axis=0)
    mag = np.hypot(gx, gy)
    theta = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)

    bins = np.floor(theta / 10.0).astype(np.int32) % 18
    hist_18 = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=18).astype(np.float32)
    hist_18 /= hist_18.sum() + 1e-8
    hist_sorted = np.sort(hist_18)[::-1]
    dom1_share = float(hist_sorted[0])
    dom2_share = float(hist_sorted[:2].sum())
    dom3_share = float(hist_sorted[:3].sum())
    orient_entropy = float(-np.sum(hist_18 * np.log2(hist_18 + 1e-12)))
    orient_gini = _gini(hist_18)

    mag_fl = mag[94:, :] * (shoe_salience + 0.02)
    theta_fl = theta[94:, :]
    bins_fl = np.floor(theta_fl / 10.0).astype(np.int32) % 18
    hist_fl = np.bincount(bins_fl.ravel(), weights=mag_fl.ravel(), minlength=18).astype(np.float32)
    hist_fl /= hist_fl.sum() + 1e-8
    hist_fl_sorted = np.sort(hist_fl)[::-1]
    fl_orient_ent = float(-np.sum(hist_fl * np.log2(hist_fl + 1e-12)))
    fl_orient_gini = _gini(hist_fl)
    fl_dom2_share = float(hist_fl_sorted[:2].sum())

    comb_fl = ndimage.zoom(mag[94:, :] * (shoe_salience + 0.05), (64.0 / 130.0, 64.0 / 224.0), order=1)
    radon_cvs, radon_maxs, radon_ginis = [], [], []
    for ang in range(0, 180, 10):
        rot = ndimage.rotate(comb_fl, ang, reshape=False, order=1)[10:54, 10:54]
        p = np.mean(rot, axis=1)
        radon_cvs.append(float(p.std() / (p.mean() + 1e-8)))
        radon_maxs.append(float(p.max() / (p.mean() + 1e-8)))
        radon_ginis.append(_gini(p))
    fl_radon_cv_max = max(radon_cvs)
    fl_radon_aniso = max(radon_cvs) - min(radon_cvs)
    fl_radon_peak = max(radon_maxs)
    fl_radon_gini_max = max(radon_ginis)

    blk_eds = np.array([
        float(mag[r * 56 : (r + 1) * 56, c * 56 : (c + 1) * 56].mean())
        for r in range(4)
        for c in range(4)
    ])
    ed_prob = blk_eds / (blk_eds.sum() + 1e-8)
    spatial_edge_entropy = float(-np.sum(ed_prob * np.log2(ed_prob + 1e-12)))
    ed_cv = float(blk_eds.std() / (blk_eds.mean() + 1e-8))
    ed_gini = _gini(blk_eds)

    fine_eds = np.array([
        float(mag[r * 28 : (r + 1) * 28, c * 28 : (c + 1) * 28].mean())
        for r in range(8)
        for c in range(8)
    ])
    fine_prob = fine_eds / (fine_eds.sum() + 1e-8)
    fine_entropy = float(-np.sum(fine_prob * np.log2(fine_prob + 1e-12)))
    fine_cv = float(fine_eds.std() / (fine_eds.mean() + 1e-8))
    fine_gini = _gini(fine_eds)

    thresh_g = np.mean(mag) + np.std(mag)
    fg_g = mag > thresh_g
    fg_ratio = float(np.mean(fg_g))
    if fg_g.sum() > 20:
        ys, xs = np.where(fg_g)
        fg_spread_x = float(np.std(xs) / 224.0)
        fg_spread_y = float(np.std(ys) / 224.0)
        fg_spread_diag = float(np.hypot(fg_spread_x, fg_spread_y))
        dists_g = np.sqrt((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2) / 224.0
        fg_dist_mean = float(dists_g.mean())
        fg_dist_p75 = float(np.percentile(dists_g, 75))
    else:
        fg_spread_x, fg_spread_y, fg_spread_diag, fg_dist_mean, fg_dist_p75 = 0.0, 0.0, 0.0, 0.0, 0.0

    mag_norm = mag / (mag.mean() + 1e-8)
    lr_edge_sym = float(np.mean(np.abs(mag_norm - np.fliplr(mag_norm))))
    tb_edge_sym = float(np.mean(np.abs(mag_norm - np.flipud(mag_norm))))
    tb_gray_corr = float(np.corrcoef(gray_norm.ravel(), np.flipud(gray_norm).ravel())[0, 1])
    center_mag = mag[56:168, 56:168].mean()
    border_mag = (mag.sum() - mag[56:168, 56:168].sum()) / (224 * 224 - 112 * 112)
    center_border_ratio = float(center_mag / (border_mag + 1e-8))
    yy, xx = np.ogrid[:224, :224]
    dist_c = np.sqrt((yy - 112) ** 2 + (xx - 112) ** 2)
    inner_outer_ratio = float(mag[dist_c <= 62].mean() / (mag[(dist_c > 62) & (dist_c <= 112)].mean() + 1e-8))

    fft_pow = np.abs(np.fft.fftshift(np.fft.fft2(gray_norm))) ** 2
    tot_ac = float(fft_pow[dist_c > 2].sum() + 1e-8)
    bands = [(2, 8), (8, 16), (16, 32), (32, 56), (56, 84), (84, 112)]
    fft_bands = [float(fft_pow[(dist_c > r1) & (dist_c <= r2)].sum() / tot_ac) for r1, r2 in bands]
    ang_f = np.mod(np.degrees(np.arctan2(yy - 112, xx - 112)), 180.0)
    ang_mask = (dist_c > 5) & (dist_c <= 70)
    fft_ang_hist = np.bincount(
        np.floor(ang_f[ang_mask] / 10.0).astype(int) % 18,
        weights=fft_pow[ang_mask],
        minlength=18,
    ).astype(np.float32)
    fft_ang_hist /= fft_ang_hist.sum() + 1e-8
    fft_ang_entropy = float(-np.sum(fft_ang_hist * np.log2(fft_ang_hist + 1e-12)))
    fft_ang_gini = _gini(fft_ang_hist)
    fft_ang_top2 = float(np.sort(fft_ang_hist)[-2:].sum())

    img_160 = image_oriented.resize((160, 160), Image.Resampling.BILINEAR)
    g160 = np.asarray(img_160.convert("L"), dtype=np.float32) / 255.0
    lm = ndimage.gaussian_filter(g160, sigma=8.0)
    lcn = (g160 - lm) / np.maximum(np.sqrt(ndimage.gaussian_filter((g160 - lm) ** 2, sigma=8.0) + 1e-4), 0.03)
    lcn_fl = lcn[48:, :]

    gabor_feats = {}
    for s_idx, sigma in enumerate([2.5, 5.5], start=1):
        U1 = np.stack(
            [np.abs(signal.fftconvolve(lcn_fl, kern, mode="same")) for sv, _, kern in GABOR_COMPLEX if sv == sigma],
            axis=0,
        )
        oe = U1.mean(axis=(1, 2))
        oe /= oe.sum() + 1e-8
        gabor_feats[f"gab_ent_S{s_idx}"] = round(float(-np.sum(oe * np.log2(oe + 1e-12))), 6)
        gabor_feats[f"gab_top2_S{s_idx}"] = round(float(np.sort(oe)[-2:].sum()), 6)

        U1_p = U1[:, :112, :160].reshape(6, 7, 16, 10, 16).mean(axis=(2, 4))
        ptot = U1_p.sum(axis=0) + 1e-8
        act = ptot > np.median(ptot)
        unorm = U1_p / (np.linalg.norm(U1_p, axis=0, keepdims=True) + 1e-8)
        hsim = np.sum(unorm[:, :, :-1] * unorm[:, :, 1:], axis=0)
        vsim = np.sum(unorm[:, :-1, :] * unorm[:, 1:, :], axis=0)
        act_h = act[:, :-1] & act[:, 1:]
        act_v = act[:-1, :] & act[1:, :]
        gabor_feats[f"gab_nh_sim_S{s_idx}"] = round(float(hsim[act_h].mean()) if act_h.any() else 0.5, 6)
        gabor_feats[f"gab_nv_sim_S{s_idx}"] = round(float(vsim[act_v].mean()) if act_v.any() else 0.5, 6)
        gabor_feats[f"gab_sp_gini_S{s_idx}"] = round(_gini(ptot), 6)

    coeffs = pywt.wavedec2(lcn_fl, wavelet="db2", level=3)
    for l_idx, (cH, cV, cD) in enumerate(coeffs[1:], start=1):
        eH, eV, eD = float(np.mean(cH ** 2)), float(np.mean(cV ** 2)), float(np.mean(cD ** 2))
        gabor_feats[f"dwt_ener_L{l_idx}"] = round(float(np.log1p(eH + eV + eD)), 6)
        gabor_feats[f"dwt_aniso_L{l_idx}"] = round(float(abs(eH - eV) / (eH + eV + 1e-8)), 6)

    features: dict[str, float | int] = {
        "width": w_orig,
        "height": h_orig,
        "aspect_ratio": round(w_orig / (h_orig + 1e-6), 4),
        "mean_red": round(float(r_m), 4),
        "std_red": round(float(r_s), 4),
        "mean_green": round(float(g_m), 4),
        "std_green": round(float(g_s), 4),
        "mean_blue": round(float(b_m), 4),
        "std_blue": round(float(b_s), 4),
        "mean_overall": round(float((r_m + g_m + b_m) / 3.0), 4),
        "std_overall": round(float((r_s + g_s + b_s) / 3.0), 4),
        "mean_hue": round(float(h_m), 4),
        "hue_std": round(float(h_s), 4),
        "sat_mean": round(float(s_m), 4),
        "sat_std": round(float(s_s), 4),
        "mean_val": round(float(v_m), 4),
        "val_std": round(float(v_s), 4),
        "rg_std": round(rg_std, 4),
        "yb_std": round(yb_std, 4),
        "bot_sal_mean": round(bot_sal_mean, 6),
        "bot_sal_std": round(bot_sal_std, 6),
        "bot_vs_mid_sal": round(bot_vs_mid_sal, 6),
        "n_islands": int(n_islands),
        "bot_islands": int(bot_islands),
        "largest_island_ratio": round(largest_island_ratio, 6),
        "island_nn_mean": round(island_nn_mean, 6),
        "island_nn_std": round(island_nn_std, 6),
        "fl_bbox_area": round(fl_bbox_area, 6),
        "fl_packing": round(fl_packing, 6),
        "fl_dist_mean": round(fl_dist_mean, 6),
        "fl_dist_p75": round(fl_dist_p75, 6),
        "fl_spread_x": round(fl_spread_x, 6),
        "fl_spread_y": round(fl_spread_y, 6),
        "fl_elongation": round(fl_elongation, 6),
        "dom1_share": round(dom1_share, 6),
        "dom2_share": round(dom2_share, 6),
        "dom3_share": round(dom3_share, 6),
        "orient_entropy": round(orient_entropy, 6),
        "orient_gini": round(orient_gini, 6),
        "fl_orient_ent": round(fl_orient_ent, 6),
        "fl_orient_gini": round(fl_orient_gini, 6),
        "fl_dom2_share": round(fl_dom2_share, 6),
        "fl_radon_cv_max": round(fl_radon_cv_max, 6),
        "fl_radon_aniso": round(fl_radon_aniso, 6),
        "fl_radon_peak": round(fl_radon_peak, 6),
        "fl_radon_gini_max": round(fl_radon_gini_max, 6),
        "spatial_edge_entropy": round(spatial_edge_entropy, 6),
        "ed_cv": round(ed_cv, 6),
        "ed_gini": round(ed_gini, 6),
        "fine_entropy": round(fine_entropy, 6),
        "fine_cv": round(fine_cv, 6),
        "fine_gini": round(fine_gini, 6),
        "fg_ratio": round(fg_ratio, 6),
        "fg_spread_x": round(fg_spread_x, 6),
        "fg_spread_y": round(fg_spread_y, 6),
        "fg_spread_diag": round(fg_spread_diag, 6),
        "fg_dist_mean": round(fg_dist_mean, 6),
        "fg_dist_p75": round(fg_dist_p75, 6),
        "lr_edge_sym": round(lr_edge_sym, 6),
        "tb_edge_sym": round(tb_edge_sym, 6),
        "tb_gray_corr": round(0.0 if np.isnan(tb_gray_corr) else tb_gray_corr, 6),
        "center_border_ratio": round(center_border_ratio, 6),
        "inner_outer_ratio": round(inner_outer_ratio, 6),
        "fft_ang_entropy": round(fft_ang_entropy, 6),
        "fft_ang_gini": round(fft_ang_gini, 6),
        "fft_ang_top2": round(fft_ang_top2, 6),
        **gabor_feats,
    }
    for idx, bval in enumerate(fft_bands):
        features[f"fft_band_{idx}"] = round(bval, 6)
    return features


def extract_image_features(image: Image.Image) -> dict[str, float | int]:
    """
    Mengekstrak representasi hibrida 3.791 fitur:
    79 Fitur Klasik Invarian + 1.152 Frozen MobileNetV3-Small + 2.560 Frozen EfficientNet-B0.
    """
    image_oriented = ImageOps.exif_transpose(image).convert("RGB")
    features = extract_classical_only(image_oriented)
    deep_vec = _extract_deep_embedding_single(image_oriented)

    deep_names = DEEP_MNV3_COLUMNS + DEEP_EFFB0_COLUMNS
    for col_name, val in zip(deep_names, deep_vec):
        features[col_name] = float(val)
    return features
