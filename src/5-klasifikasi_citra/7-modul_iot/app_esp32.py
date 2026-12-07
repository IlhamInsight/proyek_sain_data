"""
Web App FastAPI Integrasi ESP32-CAM ('ShoeSense-CAM' / 'Rapiin') untuk Klasifikasi Kerapian Alas Kaki.
Sesuai PANDUAN_KELAS_ESP32.pdf (Prompt 1) dan konsep desain di DESAIN/ — TANPA mengubah firmware ESP32-CAM.

Menyediakan:
- GET /                         : Dashboard Web App Rapiin responsif Desktop & Mobile (ESP32-CAM, Kamera Laptop, Unggah Foto).
- POST /api/v1/esp32/discover   : Cari Otomatis ESP32 via UDP port 4210 ("SHOESENSE_DISCOVER") + cek AP & mDNS.
- GET /api/v1/esp32/status      : Cek status kamera (/status) lewat backend Python.
- POST /api/v1/esp32/led        : Kontrol LED indikator (/led?state=on|off).
- POST /api/v1/esp32/capture-predict : Ambil foto (/capture) lewat backend bebas CORS, jalankan model, dan atur LED otomatis.
- POST /api/v1/predict          : Klasifikasi unggahan gambar langsung (delegasi dari 6-deployment/app.py).
- POST /api/v1/sample-predict/{kind} : Uji sampel nyata Kelompok 2 ('rapi' | 'tidak-rapi') jika dataset lokal tersedia.
"""

import argparse
import base64
import io
import os
import pathlib
import sys
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent
DEPLOY_DIR = PROJECT_DIR / "6-deployment"

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from app import (  # noqa: E402
    feature_cols,
    has_sample_images,
    model,
    predict_image as base_predict_image,
    predict_pil_image,
    predict_sample_image,
    scaler,
)
from esp32_bridge import (  # noqa: E402
    DEFAULT_ESP32_URL,
    capture_esp32_jpeg,
    discover_esp32,
    get_esp32_status,
    normalize_esp32_url,
    set_esp32_led,
)
from ui_rapiin import render_rapiin_page  # noqa: E402

app = FastAPI(
    title="Rapiin — ShoeSense-CAM IoT",
    description="Web App Desktop & Mobile terintegrasi ESP32-CAM (ShoeSense-CAM) tanpa flash ulang ESP32.",
    version="2.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Esp32CaptureRequest(BaseModel):
    esp32_url: str = Field(DEFAULT_ESP32_URL, description="Alamat URL ESP32-CAM")
    auto_led: bool = Field(True, description="Otomatis nyalakan LED jika Tidak Rapi, matikan jika Rapi")


class Esp32LedRequest(BaseModel):
    esp32_url: str = Field(DEFAULT_ESP32_URL, description="Alamat URL ESP32-CAM")
    state: str = Field(..., description="'on' atau 'off'")


@app.get("/health")
def health_check():
    ready = model is not None and scaler is not None
    return {
        "status": "healthy" if ready else "unavailable",
        "service": "footwear-iot-esp32-app",
        "model_loaded": ready,
        "feature_count": len(feature_cols) if feature_cols is not None else 0,
        "default_esp32_url": DEFAULT_ESP32_URL,
        "timestamp": time.time(),
    }


@app.post("/api/v1/esp32/discover")
def api_esp32_discover():
    return discover_esp32(timeout=1.5)


@app.get("/api/v1/esp32/status")
def api_esp32_status(esp32_url: str = DEFAULT_ESP32_URL):
    try:
        return {"reachable": True, "status": get_esp32_status(esp32_url)}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal menghubungi {normalize_esp32_url(esp32_url)}/status: {exc}",
        ) from exc


@app.post("/api/v1/esp32/led")
def api_esp32_led(payload: Esp32LedRequest):
    state_norm = payload.state.strip().lower()
    if state_norm not in {"on", "off"}:
        raise HTTPException(status_code=400, detail="Parameter 'state' harus 'on' atau 'off'.")
    return set_esp32_led(payload.esp32_url, state_on=(state_norm == "on"))


@app.post("/api/v1/esp32/capture-predict")
def api_esp32_capture_predict(payload: Esp32CaptureRequest):
    """Mengambil JPEG dari {ESP32_URL}/capture lewat backend Python, prediksi, dan kirim sinyal LED."""
    t0 = time.perf_counter()
    esp_url = normalize_esp32_url(payload.esp32_url)
    try:
        jpg_bytes = capture_esp32_jpeg(esp_url, timeout=12.0)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal mengambil foto dari {esp_url}/capture: {exc}",
        ) from exc

    try:
        with Image.open(io.BytesIO(jpg_bytes)) as img:
            img.load()
            result = predict_pil_image(img)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memprediksi foto ESP32: {exc}") from exc

    is_berantakan = int(result["label"]) == 0
    led_feedback = (
        set_esp32_led(esp_url, state_on=is_berantakan)
        if payload.auto_led
        else {"ok": False, "skipped": True, "led_state": "unchanged"}
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    preview_b64 = base64.b64encode(jpg_bytes).decode("ascii")

    return {
        "status": "success",
        "esp32_url": esp_url,
        "image_size": result["image_size"],
        "image_bytes": len(jpg_bytes),
        "image_data_uri": f"data:image/jpeg;base64,{preview_b64}",
        "predicted_class": result["predicted_class"],
        "label": result["label"],
        "confidence": round(result["confidence"], 4),
        "class_probabilities": {
            "Rapi (Tidy)": round(result["prob_rapi"], 4),
            "Tidak Rapi (Berantakan)": round(result["prob_berantakan"], 4),
        },
        "led_action": led_feedback,
        "inference_latency_ms": round(latency_ms, 2),
    }


@app.post("/api/v1/predict")
async def api_predict_upload(file: UploadFile = File(...)):
    return await base_predict_image(file)


@app.post("/api/v1/sample-predict/{kind}")
def api_sample_predict(kind: str):
    return predict_sample_image(kind)


@app.get("/", response_class=HTMLResponse)
def web_home():
    return render_rapiin_page(mode="iot", has_samples=has_sample_images())


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Jalankan Web App Rapiin (ShoeSense-CAM IoT)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("IOT_WEB_PORT", "8020")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
