"""
Web App FastAPI Integrasi ESP32-CAM ('ShoeSense-CAM') untuk Klasifikasi Kerapian Alas Kaki.
Sesuai PANDUAN_KELAS_ESP32.pdf (Prompt 1) — TANPA mengubah firmware ESP32-CAM.

Menyediakan:
- GET /                         : Dashboard Web App kontrol & prediksi ESP32-CAM + upload uji lokal.
- POST /api/v1/esp32/discover   : Cari Otomatis ESP32 via UDP port 4210 ("SHOESENSE_DISCOVER") + cek AP & mDNS.
- GET /api/v1/esp32/status      : Cek status kamera (/status) lewat backend Python.
- POST /api/v1/esp32/led        : Kontrol LED indikator (/led?state=on|off).
- POST /api/v1/esp32/capture-predict : Ambil foto (/capture) lewat backend bebas CORS, jalankan model, dan atur LED otomatis.
- POST /api/v1/predict          : Klasifikasi unggahan gambar langsung (delegasi dari 6-deployment/app.py).
"""

import argparse
import base64
import io
import os
import pathlib
import sys
import time
from typing import Optional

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
    model,
    predict_image as base_predict_image,
    predict_pil_image,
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

app = FastAPI(
    title="ShoeSense-CAM IoT — Klasifikasi Kerapian Alas Kaki",
    description="Web App & REST API terintegrasi ESP32-CAM (ShoeSense-CAM) tanpa flash ulang ESP32.",
    version="2.1.0",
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
        jpg_bytes = capture_esp32_jpeg(esp_url, timeout=6.0)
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


HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ShoeSense-CAM IoT — Klasifikasi Kerapian Sandal &amp; Sepatu</title>
    <style>
        * { box-sizing: border-box; }
        html, body {
            height: 100%;
            margin: 0;
            padding: 0;
            background:
                radial-gradient(circle at 88% 8%, rgba(56, 189, 248, 0.12), transparent 36%),
                radial-gradient(circle at 10% 92%, rgba(16, 185, 129, 0.08), transparent 34%),
                #060b16;
            color: #e2e8f0;
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            overflow: hidden;
        }
        .app-shell {
            max-width: 980px;
            height: 100dvh;
            margin: 0 auto;
            padding: 14px 24px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .topbar {
            background: rgba(15, 23, 42, 0.86);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 10px 14px;
            display: flex;
            flex-direction: column;
            gap: 9px;
            flex-shrink: 0;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        }
        .top-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
        .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .brand-logo {
            width: 30px;
            height: 30px;
            border-radius: 9px;
            background: linear-gradient(135deg, #0ea5e9, #2563eb);
            display: grid;
            place-items: center;
            box-shadow: 0 4px 12px rgba(14, 165, 233, 0.35);
        }
        .brand h1 { margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: -0.01em; color: #f8fafc; }
        .model-tag {
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.2);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            color: #93c5fd;
            font-weight: 600;
        }
        .source-switch {
            display: inline-flex;
            background: #090f1d;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 11px;
            padding: 3px;
            gap: 4px;
        }
        .source-btn {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 7px 14px;
            border-radius: 8px;
            border: none;
            background: transparent;
            color: #94a3b8;
            font-weight: 600;
            font-size: 0.82rem;
            cursor: pointer;
            transition: all 0.18s ease;
        }
        .source-btn:hover { color: #e2e8f0; }
        .source-btn.active {
            background: linear-gradient(135deg, #0284c7, #2563eb);
            color: #ffffff;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
        }

        .ctrl-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
        .input-wrap {
            flex: 1;
            min-width: 210px;
            display: flex;
            align-items: center;
            gap: 8px;
            background: #090f1d;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 9px;
            padding: 0 10px;
            transition: border-color 0.18s ease;
        }
        .input-wrap:focus-within { border-color: #38bdf8; }
        .url-label { font-size: 0.78rem; color: #94a3b8; white-space: nowrap; font-weight: 600; }
        input[type="text"], select {
            flex: 1;
            min-width: 140px;
            padding: 8px 4px;
            border: none;
            background: transparent;
            color: #f8fafc;
            font-size: 0.85rem;
            outline: none;
        }
        select {
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: #090f1d;
            border-radius: 9px;
            padding: 8px 11px;
        }

        .btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            padding: 8px 14px;
            border-radius: 9px;
            border: 1px solid transparent;
            font-weight: 600;
            font-size: 0.82rem;
            cursor: pointer;
            white-space: nowrap;
            transition: transform 0.15s ease, box-shadow 0.18s ease, filter 0.18s ease;
        }
        .btn svg { width: 15px; height: 15px; flex-shrink: 0; }
        .btn:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.07); }
        .btn:active:not(:disabled) { transform: translateY(0); }
        .btn:disabled { opacity: 0.48; cursor: not-allowed; }
        .btn-primary {
            background: linear-gradient(135deg, #0ea5e9, #2563eb);
            color: #fff;
            box-shadow: 0 5px 16px rgba(14, 165, 233, 0.28);
        }
        .btn-accent {
            background: linear-gradient(135deg, #059669, #10b981);
            color: #fff;
            box-shadow: 0 5px 16px rgba(16, 185, 129, 0.24);
        }
        .btn-sec {
            background: rgba(30, 41, 59, 0.85);
            color: #e2e8f0;
            border-color: rgba(148, 163, 184, 0.22);
        }
        .btn-warn {
            background: linear-gradient(135deg, #d97706, #ea580c);
            color: #fff;
            box-shadow: 0 5px 16px rgba(234, 88, 12, 0.3);
        }
        .btn-danger {
            background: linear-gradient(135deg, #dc2626, #be123c);
            color: #fff;
            box-shadow: 0 5px 16px rgba(220, 38, 38, 0.28);
        }

        .status-line {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.78rem;
            color: #94a3b8;
            padding: 6px 11px;
            border-radius: 8px;
            background: rgba(9, 15, 29, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.12);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .dot { width: 8px; height: 8px; border-radius: 50%; background: #38bdf8; flex-shrink: 0; }
        .dot.live { background: #10b981; box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.2); }
        .hidden { display: none !important; }

        /* Satu konten: Kamera 640x480 (4:3) pas di tengah + Hasil klasifikasi di bawah */
        .unified-card {
            flex: 1;
            min-height: 0;
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            box-shadow: 0 14px 36px rgba(2, 6, 23, 0.55);
        }
        .media-stage {
            flex: 1;
            min-height: 0;
            background: radial-gradient(circle at center, rgba(15, 23, 42, 0.45), #020617);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 12px 18px;
            overflow: hidden;
        }
        .camera-frame {
            height: 100%;
            max-height: 440px;
            max-width: 100%;
            aspect-ratio: 4 / 3;
            border-radius: 12px;
            overflow: hidden;
            background: #030712;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.48);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 10px;
        }
        .camera-frame img, .camera-frame video {
            width: 100%;
            height: 100%;
            object-fit: cover;
            border-radius: 8px;
            display: none;
            background: #030712;
        }
        .placeholder {
            text-align: center;
            color: #64748b;
            font-size: 0.86rem;
            line-height: 1.55;
            max-width: 340px;
            padding: 16px;
            border: 1px dashed rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.35);
        }
        .result-pane {
            flex-shrink: 0;
            border-top: 1px solid rgba(148, 163, 184, 0.14);
            padding: 12px 18px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(9, 15, 29, 0.98));
        }
        .status-box {
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            padding: 9px 14px;
            border-radius: 11px;
            border: 1px solid rgba(148, 163, 184, 0.16);
            background: rgba(15, 23, 42, 0.72);
        }
        .badge {
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .kpi { font-size: 1.25rem; font-weight: 800; line-height: 1.15; }
        .desc { font-size: 0.82rem; color: #cbd5e1; }
        .meta-list { display: flex; flex-wrap: wrap; gap: 8px; }
        .meta-item {
            display: flex;
            flex-direction: column;
            gap: 2px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 9px;
            padding: 7px 12px;
            font-size: 0.74rem;
            color: #94a3b8;
            min-width: 112px;
        }
        .meta-item strong { color: #f1f5f9; font-size: 0.8rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 170px; }

        @media (max-width: 780px) {
            html, body { overflow: auto; }
            .app-shell { height: auto; min-height: 100dvh; padding: 12px; }
            .camera-frame { height: auto; width: 100%; }
            .result-pane { flex-direction: column; align-items: stretch; }
        }
    </style>
</head>
<body>
    <div class="app-shell">
        <div class="topbar">
            <div class="top-row">
                <div class="brand">
                    <div class="brand-logo" aria-hidden="true">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
                    </div>
                    <h1>ShoeSense-CAM IoT</h1>
                    <span class="model-tag">Klasifikasi Rapi vs Tidak Rapi</span>
                </div>
                <div class="source-switch" role="tablist" aria-label="Pilih Sumber Kamera">
                    <button id="tabEsp32" type="button" class="source-btn active">ESP32-CAM</button>
                    <button id="tabLaptop" type="button" class="source-btn">Kamera Laptop</button>
                </div>
            </div>

            <div id="esp32Controls" class="ctrl-row">
                <div class="input-wrap">
                    <span class="url-label">ESP32 URL</span>
                    <input id="esp32Url" type="text" value="http://192.168.4.1" placeholder="http://192.168.4.1 atau http://shoesense-cam.local">
                </div>
                <button id="btnDiscover" type="button" class="btn btn-sec">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
                    Cari Otomatis
                </button>
                <button id="btnCapturePredict" type="button" class="btn btn-primary">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
                    Ambil Foto &amp; Prediksi
                </button>
                <button id="btnAutoLoop" type="button" class="btn btn-accent">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                    Pantau 5 dtk
                </button>
            </div>

            <div id="laptopControls" class="ctrl-row hidden">
                <select id="laptopCamSelect" aria-label="Pilih Perangkat Kamera Laptop">
                    <option value="">Kamera Laptop Default</option>
                </select>
                <button id="btnToggleLaptop" type="button" class="btn btn-accent">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
                    Nyalakan Kamera
                </button>
                <button id="btnLaptopPredict" type="button" class="btn btn-primary" disabled>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
                    Ambil Foto &amp; Prediksi
                </button>
                <button id="btnLaptopAutoLoop" type="button" class="btn btn-accent" disabled>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>
                    Pantau 5 dtk
                </button>
            </div>

            <div class="status-line">
                <span id="statusDot" class="dot"></span>
                <span id="connStatus">Wi-Fi ESP32: ShoeSense-CAM (pass: shoesense) &rarr; http://192.168.4.1 (LED otomatis ON jika Tidak Rapi).</span>
            </div>
        </div>

        <div class="unified-card">
            <div class="media-stage">
                <div class="camera-frame">
                    <div id="previewPlaceholder" class="placeholder">
                        Preview kamera <strong>640 &times; 480 px (4:3)</strong><br>
                        (<strong>ESP32-CAM</strong> atau <strong>Kamera Laptop</strong>) akan tampil pas di tengah.
                    </div>
                    <video id="laptopVideo" autoplay playsinline muted></video>
                    <img id="previewImg" alt="Preview Kamera">
                </div>
            </div>

            <div id="resultCard" class="result-pane">
                <div class="status-box">
                    <span class="badge" style="background:#1e293b;color:#94a3b8;border:1px solid #334155;">Siap Deteksi</span>
                    <div>
                        <div class="kpi" style="color:#94a3b8;">Menunggu Foto</div>
                        <div class="desc">Klik <strong>Ambil Foto &amp; Prediksi</strong> atau <strong>Pantau 5 dtk</strong>.</div>
                    </div>
                </div>
                <div class="meta-list">
                    <div class="meta-item"><span>Resolusi</span><strong>640 &times; 480 px</strong></div>
                    <div class="meta-item"><span>Waktu Proses</span><strong>-</strong></div>
                    <div class="meta-item"><span>LED ESP32</span><strong>Otomatis</strong></div>
                    <div class="meta-item"><span>Sumber</span><strong>192.168.4.1</strong></div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const espUrlEl = document.getElementById('esp32Url');
        const connStatusEl = document.getElementById('connStatus');
        const statusDot = document.getElementById('statusDot');
        const previewImg = document.getElementById('previewImg');
        const laptopVideo = document.getElementById('laptopVideo');
        const previewPlaceholder = document.getElementById('previewPlaceholder');
        const resultCard = document.getElementById('resultCard');

        const tabEsp32 = document.getElementById('tabEsp32');
        const tabLaptop = document.getElementById('tabLaptop');
        const esp32Controls = document.getElementById('esp32Controls');
        const laptopControls = document.getElementById('laptopControls');

        const btnDiscover = document.getElementById('btnDiscover');
        const btnCapturePredict = document.getElementById('btnCapturePredict');
        const btnAutoLoop = document.getElementById('btnAutoLoop');

        const laptopCamSelect = document.getElementById('laptopCamSelect');
        const btnToggleLaptop = document.getElementById('btnToggleLaptop');
        const btnLaptopPredict = document.getElementById('btnLaptopPredict');
        const btnLaptopAutoLoop = document.getElementById('btnLaptopAutoLoop');

        const ICON_CAM = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>';
        const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>';
        const ICON_STOP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
        const ICON_VID = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>';

        let autoTimer = null;
        let laptopAutoTimer = null;
        let laptopStream = null;
        let espBusy = false;
        let laptopBusy = false;

        function setBtn(btn, icon, label) {
            btn.innerHTML = `${icon} ${label}`;
        }

        function stopEsp32AutoLoop() {
            if (autoTimer) {
                clearInterval(autoTimer);
                autoTimer = null;
                setBtn(btnAutoLoop, ICON_PLAY, 'Pantau 5 dtk');
                btnAutoLoop.className = 'btn btn-accent';
                statusDot.classList.remove('live');
            }
        }

        function stopLaptopAutoLoop() {
            if (laptopAutoTimer) {
                clearInterval(laptopAutoTimer);
                laptopAutoTimer = null;
                setBtn(btnLaptopAutoLoop, ICON_PLAY, 'Pantau 5 dtk');
                btnLaptopAutoLoop.className = 'btn btn-accent';
                statusDot.classList.remove('live');
            }
        }

        function stopLaptopCamera() {
            stopLaptopAutoLoop();
            if (laptopStream) {
                laptopStream.getTracks().forEach(t => t.stop());
                laptopStream = null;
            }
            laptopVideo.srcObject = null;
            laptopVideo.style.display = 'none';
            setBtn(btnToggleLaptop, ICON_VID, 'Nyalakan Kamera');
            btnToggleLaptop.className = 'btn btn-accent';
            btnLaptopPredict.disabled = true;
            btnLaptopAutoLoop.disabled = true;
        }

        async function refreshLaptopDevices() {
            if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
            try {
                const devices = await navigator.mediaDevices.enumerateDevices();
                const cams = devices.filter(d => d.kind === 'videoinput');
                const prev = laptopCamSelect.value;
                laptopCamSelect.innerHTML = '';
                if (!cams.length) {
                    laptopCamSelect.innerHTML = '<option value="">Kamera Laptop Default</option>';
                    return;
                }
                cams.forEach((cam, idx) => {
                    const opt = document.createElement('option');
                    opt.value = cam.deviceId;
                    opt.textContent = cam.label || `Kamera Laptop #${idx + 1}`;
                    laptopCamSelect.appendChild(opt);
                });
                if (prev && cams.some(c => c.deviceId === prev)) laptopCamSelect.value = prev;
            } catch (_) {}
        }

        function switchCameraMode(mode) {
            if (mode === 'esp32') {
                stopLaptopCamera();
                tabEsp32.classList.add('active');
                tabLaptop.classList.remove('active');
                esp32Controls.classList.remove('hidden');
                laptopControls.classList.add('hidden');
                if (!previewImg.src) previewPlaceholder.style.display = 'block';
                connStatusEl.textContent = 'Wi-Fi ESP32: ShoeSense-CAM (pass: shoesense) → http://192.168.4.1 (LED otomatis ON jika Tidak Rapi).';
            } else {
                stopEsp32AutoLoop();
                tabLaptop.classList.add('active');
                tabEsp32.classList.remove('active');
                laptopControls.classList.remove('hidden');
                esp32Controls.classList.add('hidden');
                previewImg.style.display = 'none';
                previewPlaceholder.style.display = 'block';
                refreshLaptopDevices();
                connStatusEl.textContent = 'Mode Kamera Laptop aktif. Klik Nyalakan Kamera lalu Ambil Foto & Prediksi atau Pantau 5 dtk.';
            }
        }
        tabEsp32.addEventListener('click', () => switchCameraMode('esp32'));
        tabLaptop.addEventListener('click', () => switchCameraMode('laptop'));

        function renderClassification(data, sourceLabel, endpointText) {
            const isRapi = Number(data.label) === 1;
            const col = isRapi ? '#4ade80' : '#f87171';
            const bgTint = isRapi ? 'rgba(34, 197, 94, 0.10)' : 'rgba(239, 68, 68, 0.12)';
            const bdTint = isRapi ? 'rgba(34, 197, 94, 0.35)' : 'rgba(239, 68, 68, 0.35)';
            const statusDesc = isRapi
                ? 'Alas kaki tertata rapi di area rak/lantai.'
                : 'Alas kaki terdeteksi berantakan — perlu dirapikan.';
            const led = data.led_action || {};
            let ledText = 'Tidak dipakai';
            if (led.ok) {
                ledText = led.led_state === 'on' ? 'ON (Peringatan)' : 'OFF (Rapi)';
            } else if (led.led_state) {
                ledText = `Gagal (${led.error || 'offline'})`;
            }

            resultCard.innerHTML = `
                <div class="status-box" style="background:${bgTint};border-color:${bdTint};">
                    <span class="badge" style="background:${col}22;color:${col};border:1px solid ${col};">${sourceLabel}</span>
                    <div>
                        <div class="kpi" style="color:${col};">${data.predicted_class}</div>
                        <div class="desc">${statusDesc}</div>
                    </div>
                </div>

                <div class="meta-list">
                    <div class="meta-item"><span>Resolusi</span><strong>${(data.image_size || []).join(' × ')} px</strong></div>
                    <div class="meta-item"><span>Waktu Proses</span><strong>${data.inference_latency_ms} ms</strong></div>
                    <div class="meta-item"><span>LED ESP32</span><strong>${ledText}</strong></div>
                    <div class="meta-item"><span>Sumber</span><strong title="${endpointText}">${endpointText}</strong></div>
                </div>
            `;
        }

        btnDiscover.addEventListener('click', async () => {
            btnDiscover.disabled = true;
            connStatusEl.textContent = 'Mencari ESP32-CAM via UDP port 4210 & cek http://192.168.4.1 ...';
            try {
                const res = await fetch('/api/v1/esp32/discover', { method: 'POST' });
                const data = await res.json();
                if (data.found) {
                    espUrlEl.value = data.esp32_url;
                    connStatusEl.innerHTML = `<span style="color:#4ade80;">ESP32-CAM ditemukan di <strong>${data.esp32_url}</strong>.</span>`;
                } else {
                    connStatusEl.innerHTML = `<span style="color:#fbbf24;">${data.message}</span>`;
                }
            } catch (err) {
                connStatusEl.innerHTML = `<span style="color:#f87171;">Gagal mencari ESP32: ${err.message}</span>`;
            } finally {
                btnDiscover.disabled = false;
            }
        });

        async function captureAndPredict() {
            if (espBusy) return;
            espBusy = true;
            btnCapturePredict.disabled = true;
            setBtn(btnCapturePredict, ICON_CAM, 'Memprediksi...');
            connStatusEl.textContent = `Mengambil foto dari ${espUrlEl.value}/capture ...`;
            try {
                const res = await fetch('/api/v1/esp32/capture-predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ esp32_url: espUrlEl.value, auto_led: true })
                });
                const data = await res.json();
                if (!res.ok) {
                    connStatusEl.innerHTML = `<span style="color:#f87171;">${data.detail}</span>`;
                    return;
                }
                previewPlaceholder.style.display = 'none';
                laptopVideo.style.display = 'none';
                previewImg.src = data.image_data_uri;
                previewImg.style.display = 'block';
                renderClassification(data, 'ESP32-CAM', data.esp32_url);
                const loopTag = autoTimer ? ' [Pantau 5 dtk aktif]' : '';
                connStatusEl.innerHTML = `<span style="color:#4ade80;">Hasil (${new Date().toLocaleTimeString('id-ID')}): ${data.predicted_class}${loopTag}</span>`;
            } catch (err) {
                connStatusEl.innerHTML = `<span style="color:#f87171;">Error: ${err.message}</span>`;
            } finally {
                espBusy = false;
                btnCapturePredict.disabled = false;
                setBtn(btnCapturePredict, ICON_CAM, 'Ambil Foto &amp; Prediksi');
            }
        }
        btnCapturePredict.addEventListener('click', captureAndPredict);

        btnAutoLoop.addEventListener('click', () => {
            if (autoTimer) {
                stopEsp32AutoLoop();
                connStatusEl.textContent = 'Pantau otomatis 5 detik dihentikan.';
            } else {
                statusDot.classList.add('live');
                setBtn(btnAutoLoop, ICON_STOP, 'Hentikan Pantau');
                btnAutoLoop.className = 'btn btn-warn';
                captureAndPredict();
                autoTimer = setInterval(captureAndPredict, 5000);
            }
        });

        async function startLaptopCamera() {
            stopLaptopCamera();
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                connStatusEl.innerHTML = '<span style="color:#f87171;">Browser tidak mendukung webcam (akses lewat http://localhost:8020/).</span>';
                return;
            }
            const deviceId = laptopCamSelect.value;
            const videoConstraints = deviceId
                ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
                : { width: { ideal: 640 }, height: { ideal: 480 } };
            try {
                laptopStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
                laptopVideo.srcObject = laptopStream;
                previewPlaceholder.style.display = 'none';
                previewImg.style.display = 'none';
                laptopVideo.style.display = 'block';
                setBtn(btnToggleLaptop, ICON_STOP, 'Matikan Kamera');
                btnToggleLaptop.className = 'btn btn-danger';
                btnLaptopPredict.disabled = false;
                btnLaptopAutoLoop.disabled = false;
                await refreshLaptopDevices();
                connStatusEl.innerHTML = '<span style="color:#4ade80;">Kamera laptop aktif (640&times;480 px sesuai panduan). Klik Ambil Foto &amp; Prediksi atau Pantau 5 dtk.</span>';
            } catch (err) {
                connStatusEl.innerHTML = `<span style="color:#f87171;">Gagal menyalakan kamera laptop: ${err.message}</span>`;
            }
        }

        btnToggleLaptop.addEventListener('click', () => {
            if (laptopStream) {
                stopLaptopCamera();
                if (!previewImg.src) previewPlaceholder.style.display = 'block';
                connStatusEl.textContent = 'Kamera laptop dimatikan.';
            } else {
                startLaptopCamera();
            }
        });

        laptopCamSelect.addEventListener('change', () => {
            if (laptopStream) startLaptopCamera();
        });

        async function captureLaptopAndPredict() {
            if (laptopBusy) return;
            if (!laptopStream || laptopVideo.readyState < 2) {
                connStatusEl.innerHTML = '<span style="color:#fbbf24;">Nyalakan kamera terlebih dahulu.</span>';
                return;
            }
            laptopBusy = true;
            btnLaptopPredict.disabled = true;
            setBtn(btnLaptopPredict, ICON_CAM, 'Memprediksi...');
            try {
                const vw = laptopVideo.videoWidth || 640;
                const vh = laptopVideo.videoHeight || 480;
                const targetW = 640;
                const targetH = 480;
                const targetAspect = targetW / targetH;
                const srcAspect = vw / vh;
                let sx = 0, sy = 0, sw = vw, sh = vh;
                if (srcAspect > targetAspect) {
                    sw = Math.round(vh * targetAspect);
                    sx = Math.round((vw - sw) / 2);
                } else if (srcAspect < targetAspect) {
                    sh = Math.round(vw / targetAspect);
                    sy = Math.round((vh - sh) / 2);
                }
                const canvas = document.createElement('canvas');
                canvas.width = targetW;
                canvas.height = targetH;
                canvas.getContext('2d').drawImage(laptopVideo, sx, sy, sw, sh, 0, 0, targetW, targetH);
                const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
                const fd = new FormData();
                fd.append('file', blob, 'laptop_webcam.jpg');
                const res = await fetch('/api/v1/predict', { method: 'POST', body: fd });
                const data = await res.json();
                if (!res.ok) {
                    connStatusEl.innerHTML = `<span style="color:#f87171;">${data.detail}</span>`;
                    return;
                }
                const camLabel = laptopCamSelect.options[laptopCamSelect.selectedIndex]?.text || 'Kamera Laptop';
                renderClassification(data, 'Kamera Laptop', camLabel);
                const loopTag = laptopAutoTimer ? ' [Pantau 5 dtk aktif]' : '';
                connStatusEl.innerHTML = `<span style="color:#4ade80;">Hasil (${new Date().toLocaleTimeString('id-ID')}): ${data.predicted_class}${loopTag}</span>`;
            } catch (err) {
                connStatusEl.innerHTML = `<span style="color:#f87171;">Error prediksi: ${err.message}</span>`;
            } finally {
                laptopBusy = false;
                btnLaptopPredict.disabled = false;
                setBtn(btnLaptopPredict, ICON_CAM, 'Ambil Foto &amp; Prediksi');
            }
        }
        btnLaptopPredict.addEventListener('click', captureLaptopAndPredict);

        btnLaptopAutoLoop.addEventListener('click', () => {
            if (laptopAutoTimer) {
                stopLaptopAutoLoop();
                connStatusEl.textContent = 'Pantau otomatis 5 detik dihentikan.';
            } else {
                statusDot.classList.add('live');
                setBtn(btnLaptopAutoLoop, ICON_STOP, 'Hentikan Pantau');
                btnLaptopAutoLoop.className = 'btn btn-warn';
                captureLaptopAndPredict();
                laptopAutoTimer = setInterval(captureLaptopAndPredict, 5000);
            }
        });
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def web_home():
    return HTML_PAGE


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Jalankan Web App ShoeSense-CAM IoT")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("IOT_WEB_PORT", "8020")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)

