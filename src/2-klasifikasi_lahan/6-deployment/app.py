import io
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

CURRENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = CURRENT_DIR / "model_lightgbm_sawah.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = CURRENT_DIR.parent / "4-modeling" / "model_lightgbm_sawah.pkl"

FEATURE_COLUMNS = [
    "B02_Blue",
    "B03_Green",
    "B04_Red",
    "B08_NIR",
    "NDVI",
    "NDWI",
    "EVI",
    "SAVI",
    "Ratio_NIR_Red",
    "Ratio_Green_Red",
    "NDBI_Proxy",
]
CLASS_NAMES = ["Bukan Sawah (Pemukiman / Non-Pertanian)", "Sawah"]

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

app = FastAPI(
    title="Sentinel-2A Rice Field Classifier API",
    description="API Klasifikasi Lahan Sawah vs Bukan Sawah Berbasis Citra Satelit Sentinel-2A & LightGBM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SpectralBandInput(BaseModel):
    B02_Blue: float = Field(..., description="Reflektansi Band 2 Biru (BOA x10000)", example=540.96)
    B03_Green: float = Field(..., description="Reflektansi Band 3 Hijau (BOA x10000)", example=765.71)
    B04_Red: float = Field(..., description="Reflektansi Band 4 Merah (BOA x10000)", example=689.25)
    B08_NIR: float = Field(..., description="Reflektansi Band 8 Near-Infrared (BOA x10000)", example=2465.83)


def compute_spectral_features(blue: float, green: float, red: float, nir: float) -> dict[str, float]:
    """Menghitung 11 fitur spektral identik dengan tahap 3-data_preparation."""
    ndvi = (nir - red) / (nir + red + 1e-8)
    ndwi = (green - nir) / (green + nir + 1e-8)

    b_norm, r_norm, nir_norm = blue / 10000.0, red / 10000.0, nir / 10000.0
    evi_denom = nir_norm + 6.0 * r_norm - 7.5 * b_norm + 1.0
    evi = (2.5 * (nir_norm - r_norm) / evi_denom) if evi_denom != 0 else 0.0

    savi_denom = nir + red + (0.5 * 10000.0)
    savi = (1.5 * (nir - red) / savi_denom) if savi_denom != 0 else 0.0

    ratio_nir_red = nir / (red + 1e-6)
    ratio_green_red = green / (red + 1e-6)
    ndbi_proxy = (red - nir) / (red + nir + 1e-6)

    return {
        "B02_Blue": float(blue),
        "B03_Green": float(green),
        "B04_Red": float(red),
        "B08_NIR": float(nir),
        "NDVI": float(ndvi),
        "NDWI": float(ndwi),
        "EVI": float(evi),
        "SAVI": float(savi),
        "Ratio_NIR_Red": float(ratio_nir_red),
        "Ratio_Green_Red": float(ratio_green_red),
        "NDBI_Proxy": float(ndbi_proxy),
    }


def predict_from_bands(blue: float, green: float, red: float, nir: float) -> dict:
    if model is None:
        raise RuntimeError("Model LightGBM belum dimuat di server.")

    t0 = time.perf_counter()
    feats = compute_spectral_features(blue, green, red, nir)
    X_df = pd.DataFrame([[feats[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

    probs = model.predict_proba(X_df)[0]
    classes = list(model.classes_)
    prob_bukan = float(probs[classes.index(0)])
    prob_sawah = float(probs[classes.index(1)])
    pred_label = 1 if prob_sawah >= 0.5 else 0
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "success",
        "predicted_label": pred_label,
        "predicted_class": CLASS_NAMES[pred_label],
        "confidence": round(max(prob_bukan, prob_sawah), 4),
        "class_probabilities": {
            CLASS_NAMES[0]: round(prob_bukan, 4),
            CLASS_NAMES[1]: round(prob_sawah, 4),
        },
        "spectral_indices": {
            "NDVI": round(feats["NDVI"], 4),
            "NDWI": round(feats["NDWI"], 4),
            "EVI": round(feats["EVI"], 4),
            "SAVI": round(feats["SAVI"], 4),
            "Ratio_NIR_Red": round(feats["Ratio_NIR_Red"], 4),
            "NDBI_Proxy": round(feats["NDBI_Proxy"], 4),
        },
        "inference_latency_ms": round(latency_ms, 2),
    }


def _rgb_to_spectral_proxy(r_arr: np.ndarray, g_arr: np.ndarray, b_arr: np.ndarray) -> tuple[float, float, float, float]:
    """Konversi piksel visual RGB (0..255 atau 0..max) menjadi pendekatan skala BOA 4-band."""
    valid = np.isfinite(r_arr) & np.isfinite(g_arr) & np.isfinite(b_arr) & ((r_arr + g_arr + b_arr) > 0)
    if not np.any(valid):
        raise ValueError("Berkas citra tidak memiliki piksel valid.")
    r_val = float(r_arr[valid].mean())
    g_val = float(g_arr[valid].mean())
    b_val = float(b_arr[valid].mean())

    max_ch = max(float(r_arr[valid].max()), float(g_arr[valid].max()), float(b_arr[valid].max()), 1.0)
    scale = 255.0 if max_ch <= 255.0 else max_ch
    r_n, g_n, b_n = r_val / scale, g_val / scale, b_val / scale

    b02 = max(50.0, b_n * 2500.0)
    b03 = max(50.0, g_n * 2500.0)
    b04 = max(50.0, r_n * 2500.0)
    exg = (2.0 * g_n - r_n - b_n) / (r_n + g_n + b_n + 1e-6)
    vari = (g_n - r_n) / (g_n + r_n - b_n + 1e-6)
    b08 = float(np.clip(b04 * (1.10 + 3.2 * exg + 0.9 * vari), 250.0, 5000.0))
    return b02, b03, b04, b08


def extract_bands_from_image_bytes(
    raw_bytes: bytes, filename: str = "upload.tif"
) -> tuple[float, float, float, float, tuple[int, ...], str, str]:
    """Ekstraksi 4 band dari GeoTIFF (.tif/.tiff) maupun citra visual (.jpg, .png, .webp, .bmp)."""
    ext = Path(filename or "").suffix.lower()
    if ext in {".tif", ".tiff", ""}:
        try:
            with rasterio.MemoryFile(raw_bytes) as mem:
                with mem.open() as src:
                    if src.count >= 4 and (src.dtypes[0] != "uint8" or ext in {".tif", ".tiff"}):
                        arr = src.read([1, 2, 3, 4]).astype(np.float32)
                        nodata = src.nodata if src.nodata is not None else -32768.0
                        if src.dtypes[0] == "uint8" and float(arr.max()) <= 255.0:
                            b2, b3, b4, b8 = _rgb_to_spectral_proxy(arr[0], arr[1], arr[2])
                            return (
                                b2, b3, b4, b8, arr.shape,
                                "rgb_visual_proxy",
                                "GeoTIFF RGBA 8-bit diproses memakai proxy spektral RGB.",
                            )
                        means = []
                        for idx in range(4):
                            band = arr[idx]
                            valid = (band != nodata) & (band >= 0) & np.isfinite(band)
                            if not np.any(valid):
                                raise ValueError(f"Band ke-{idx + 1} tidak memiliki piksel valid.")
                            means.append(float(band[valid].mean()))
                        return (
                            means[0], means[1], means[2], means[3], arr.shape,
                            "sentinel2_4band_geotiff",
                            "Band spektral fisik Sentinel-2A 4-band (B02, B03, B04, B08).",
                        )
                    if src.count >= 3:
                        arr = src.read([1, 2, 3]).astype(np.float32)
                        b2, b3, b4, b8 = _rgb_to_spectral_proxy(arr[0], arr[1], arr[2])
                        return (
                            b2, b3, b4, b8, arr.shape,
                            "rgb_visual_proxy",
                            f"GeoTIFF {src.count}-band tanpa NIR fisik diproses memakai proxy spektral RGB.",
                        )
                    raise ValueError(f"Berkas GeoTIFF hanya memiliki {src.count} band (minimal 3 band RGB atau 4 band Sentinel-2).")
        except Exception as tif_exc:
            if ext in {".tif", ".tiff"}:
                raise ValueError(str(tif_exc)) from tif_exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            b2, b3, b4, b8 = _rgb_to_spectral_proxy(arr[:, :, 0], arr[:, :, 1], arr[:, :, 2])
            return (
                b2, b3, b4, b8, (3, arr.shape[0], arr.shape[1]),
                "rgb_visual_proxy",
                f"Citra visual ({ext or img.format}) diproses memakai proxy spektral RGB (tanpa band inframerah fisik B08).",
            )
    except Exception as img_exc:
        raise ValueError(f"Format berkas tidak dikenali atau rusak: {img_exc}") from img_exc


def extract_bands_from_tif_bytes(raw_bytes: bytes) -> tuple[float, float, float, float, tuple[int, ...]]:
    b2, b3, b4, b8, shape, _, _ = extract_bands_from_image_bytes(raw_bytes, "sample.tif")
    return b2, b3, b4, b8, shape


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Klasifikasi Lahan Sawah vs Bukan Sawah (Sentinel-2A)</title>
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; padding: 2rem; margin: 0; }
            .card { max-width: 760px; margin: 0 auto; background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 2rem; }
            h1 { color: #38bdf8; margin-top: 0; font-size: 1.5rem; }
            p { color: #94a3b8; line-height: 1.5; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin: 1.25rem 0; }
            label { display: block; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 0.35rem; }
            input[type="number"] { width: 100%; box-sizing: border-box; padding: 0.6rem 0.75rem; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; }
            .actions { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 0.75rem; }
            .btn { background: #0284c7; color: #fff; border: none; padding: 0.75rem 1.25rem; border-radius: 8px; font-weight: 600; cursor: pointer; }
            .btn:hover { background: #0369a1; }
            .btn-sec { background: #334155; }
            .btn-sec:hover { background: #475569; }
            .tifbox { margin-top: 1.5rem; padding: 1rem; border: 1px dashed #475569; border-radius: 10px; }
            #output { margin-top: 1.5rem; padding: 1.25rem; border-radius: 10px; background: #0f172a; border: 1px solid #334155; display: none; }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>Klasifikasi Lahan Sawah vs Bukan Sawah (Sentinel-2A)</h1>
            <p>Analisis reflektansi pita spektral <strong>B02, B03, B04, B08</strong> maupun patch <strong>GeoTIFF (.tif)</strong> menggunakan model <strong>LightGBM Classifier</strong>.</p>
            <div class="actions">
                <button class="btn btn-sec" onclick="setPreset('sawah')">Sampel Uji: Sawah_08</button>
                <button class="btn btn-sec" onclick="setPreset('bukan')">Sampel Uji: Bukan_Sawah_15</button>
            </div>
            <div class="grid">
                <div><label>B02 Blue</label><input id="b2" type="number" step="0.01" value="540.96"></div>
                <div><label>B03 Green</label><input id="b3" type="number" step="0.01" value="765.71"></div>
                <div><label>B04 Red</label><input id="b4" type="number" step="0.01" value="689.25"></div>
                <div><label>B08 NIR</label><input id="b8" type="number" step="0.01" value="2465.83"></div>
            </div>
            <button class="btn" onclick="predictBands()">Klasifikasikan Dari Nilai Band</button>

            <div class="tifbox">
                <label>Atau Unggah Citra Lahan (.tif GeoTIFF 4-Band, .jpg, .png, .webp, .bmp)</label>
                <div class="actions">
                    <input id="tifInput" type="file" accept=".tif,.tiff,.jpg,.jpeg,.png,.webp,.bmp">
                    <button class="btn" onclick="predictTif()">Klasifikasikan Berkas Citra</button>
                </div>
                <img id="previewImg" alt="Preview citra" style="display:none;max-width:260px;max-height:160px;margin-top:0.9rem;border-radius:8px;border:1px solid #475569;">
            </div>
            <div id="output"></div>
        </div>
        <script>
            tifInput.addEventListener('change', () => {
                const file = tifInput.files[0];
                if (file && /^image\/(jpeg|png|webp|bmp)/i.test(file.type)) {
                    previewImg.src = URL.createObjectURL(file);
                    previewImg.style.display = 'block';
                } else {
                    previewImg.style.display = 'none';
                }
            });
            function setPreset(kind) {
                if (kind === 'sawah') {
                    b2.value = 540.96; b3.value = 765.71; b4.value = 689.25; b8.value = 2465.83;
                } else {
                    b2.value = 847.33; b3.value = 982.00; b4.value = 1247.83; b8.value = 1825.50;
                }
            }
            function renderResult(data) {
                output.style.display = 'block';
                const col = data.predicted_label === 1 ? '#4ade80' : '#f59e0b';
                const modeNote = data.band_source_note ? `<p style="font-size:0.85rem;color:#93c5fd;"><strong>Sumber Fitur:</strong> ${data.band_source_note}</p>` : '';
                output.innerHTML = `
                    <h3 style="color:${col};margin-top:0;">Hasil Klasifikasi: ${data.predicted_class}</h3>
                    <p><strong>Keyakinan:</strong> ${(data.confidence * 100).toFixed(2)}% | <strong>NDVI:</strong> ${data.spectral_indices.NDVI} | <strong>SAVI:</strong> ${data.spectral_indices.SAVI} | <strong>EVI:</strong> ${data.spectral_indices.EVI}</p>
                    ${modeNote}
                    <p><strong>Latensi Inferensi:</strong> ${data.inference_latency_ms} ms</p>
                `;
            }
            async function predictBands() {
                const res = await fetch('/api/v1/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        B02_Blue: parseFloat(b2.value),
                        B03_Green: parseFloat(b3.value),
                        B04_Red: parseFloat(b4.value),
                        B08_NIR: parseFloat(b8.value)
                    })
                });
                const data = await res.json();
                if (res.ok) renderResult(data);
                else { output.style.display = 'block'; output.innerHTML = data.detail; }
            }
            async function predictTif() {
                const file = tifInput.files[0];
                if (!file) { output.style.display = 'block'; output.innerHTML = 'Silakan pilih berkas .tif/.jpg/.png terlebih dahulu.'; return; }
                const fd = new FormData();
                fd.append('file', file);
                const res = await fetch('/api/v1/predict-image', { method: 'POST', body: fd });
                const data = await res.json();
                if (res.ok) renderResult(data);
                else { output.style.display = 'block'; output.innerHTML = data.detail; }
            }
        </script>
    </body>
    </html>
    """


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "service": "sentinel2-sawah-classifier",
        "model_loaded": model is not None,
        "features": len(FEATURE_COLUMNS),
        "timestamp": time.time(),
    }


@app.post("/api/v1/predict")
def predict_json(payload: SpectralBandInput):
    try:
        return predict_from_bands(
            payload.B02_Blue, payload.B03_Green, payload.B04_Red, payload.B08_NIR
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _handle_image_upload(file: UploadFile) -> dict:
    raw_bytes = await file.read()
    try:
        b2, b3, b4, b8, shape, input_mode, note = extract_bands_from_image_bytes(
            raw_bytes, file.filename or "upload.tif"
        )
        res = predict_from_bands(b2, b3, b4, b8)
        res["filename"] = file.filename
        res["raster_shape"] = list(shape)
        res["input_mode"] = input_mode
        res["band_source_note"] = note
        res["band_means"] = {
            "B02_Blue": round(b2, 2),
            "B03_Green": round(b3, 2),
            "B04_Red": round(b4, 2),
            "B08_NIR": round(b8, 2),
        }
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal memproses berkas citra: {exc}") from exc


@app.post("/api/v1/predict-image")
async def predict_image(file: UploadFile = File(...)):
    return await _handle_image_upload(file)


@app.post("/api/v1/predict-tif")
async def predict_geotiff(file: UploadFile = File(...)):
    return await _handle_image_upload(file)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8018, reload=True)

