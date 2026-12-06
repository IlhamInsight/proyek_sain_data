import csv
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

CURRENT_DIR = Path(__file__).resolve().parent
MODELS_DIR = CURRENT_DIR / "models"
if not (MODELS_DIR / "air_quality_classifier.joblib").exists():
    MODELS_DIR = CURRENT_DIR.parent / "5-modeling" / "models"

CLF_PATH = MODELS_DIR / "air_quality_classifier.joblib"
REG_PATH = MODELS_DIR / "co_regressor.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
TS_PATH = CURRENT_DIR / "models" / "mendenrejo_timeseries.csv"

# Poligon batas riil Desa Mendenrejo, Kec. Kradenan, Kab. Blora (WGS84 / EPSG:4326)
MENDENREJO_POLYGON_LONLAT = [
    [111.4169463, -7.2206585],
    [111.4033975, -7.2382142],
    [111.4046418, -7.2527521],
    [111.4215087, -7.2635865],
    [111.4461177, -7.2659180],
    [111.4633993, -7.2649580],
    [111.4692060, -7.2404087],
    [111.4523391, -7.2232645],
    [111.4327072, -7.2198356],
    [111.4169463, -7.2206585],
]
_RING = MENDENREJO_POLYGON_LONLAT[:-1]
MENDENREJO_CENTROID = {
    "name": "Desa Mendenrejo, Kec. Kradenan, Kab. Blora, Jawa Tengah",
    "lat": round(sum(pt[1] for pt in _RING) / len(_RING), 6),
    "lon": round(sum(pt[0] for pt in _RING) / len(_RING), 6),
}

classifier = None
regressor = None
metadata = None
timeseries_records = []
timeseries_by_date = {}

try:
    if CLF_PATH.exists():
        classifier = joblib.load(CLF_PATH)
    if REG_PATH.exists():
        regressor = joblib.load(REG_PATH)
    if META_PATH.exists():
        with META_PATH.open(encoding="utf-8") as f:
            metadata = json.load(f)
except Exception as exc:
    print(f"Warning: Gagal memuat artefak model: {exc}")


def _load_timeseries() -> None:
    """Memuat deret waktu harian Sentinel-5P Desa Mendenrejo dan menghitung fitur rolling otomatis."""
    if not TS_PATH.exists():
        return
    rows = []
    with TS_PATH.open(encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "date": raw["DATE_TIME"],
                    "CO": float(raw["CO"]),
                    "NO2": float(raw["NO2"]),
                    "SO2": float(raw["SO2"]),
                    "co_observed": bool(int(raw["co_observed"])),
                    "no2_observed": bool(int(raw["no2_observed"])),
                    "so2_observed": bool(int(raw["so2_observed"])),
                }
            )
    rows.sort(key=lambda r: r["date"])
    for idx, row in enumerate(rows):
        w3 = rows[max(0, idx - 2) : idx + 1]
        w7 = rows[max(0, idx - 6) : idx + 1]
        row["CO_roll3"] = round(sum(r["CO"] for r in w3) / len(w3), 8)
        row["CO_roll7"] = round(sum(r["CO"] for r in w7) / len(w7), 8)
        row["NO2_roll3"] = round(sum(r["NO2"] for r in w3) / len(w3), 10)
        row["SO2_roll3"] = round(sum(r["SO2"] for r in w3) / len(w3), 10)
        timeseries_records.append(row)
        timeseries_by_date[row["date"]] = row


_load_timeseries()


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(min(1.0, math.sqrt(a))), 3)


def _point_in_polygon(lat: float, lon: float) -> bool:
    inside = False
    n = len(_RING)
    j = n - 1
    for i in range(n):
        xi, yi = _RING[i][0], _RING[i][1]
        xj, yj = _RING[j][0], _RING[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _classify_aqi(us_aqi: Optional[float]) -> dict:
    if us_aqi is None:
        return {"category": "Tidak Tersedia", "color": "#94a3b8", "advice": "Data AQI permukaan tidak tersedia."}
    if us_aqi <= 50:
        return {"category": "Baik (ISPU 0-50)", "color": "#4ade80", "advice": "Kualitas udara bersih dan aman untuk seluruh aktivitas luar ruang."}
    if us_aqi <= 100:
        return {"category": "Sedang (ISPU 51-100)", "color": "#facc15", "advice": "Udara dapat diterima; kelompok sensitif sebaiknya memantau gejala pernapasan."}
    if us_aqi <= 150:
        return {"category": "Tidak Sehat untuk Kelompok Sensitif", "color": "#fb923c", "advice": "Kurangi aktivitas fisik berat di luar ruang bagi kelompok rentan."}
    if us_aqi <= 200:
        return {"category": "Tidak Sehat", "color": "#f87171", "advice": "Gunakan masker pelindung dan batasi aktivitas di luar ruangan."}
    if us_aqi <= 300:
        return {"category": "Sangat Tidak Sehat", "color": "#c084fc", "advice": "Hindari aktivitas luar ruang; berpotensi memicu gangguan pernapasan akut."}
    return {"category": "Berbahaya", "color": "#ef4444", "advice": "Darurat kualitas udara; tetap berada di dalam ruangan dengan sirkulasi tersaring."}


def _fetch_realtime_openmeteo(lat: float, lon: float) -> dict:
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat:.6f}&longitude={lon:.6f}"
        "&current=pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,european_aqi,us_aqi"
        "&timezone=Asia%2FJakarta"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "MendenrejoAirQualityAPI/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cur = payload.get("current", {})
        aqi_info = _classify_aqi(cur.get("us_aqi"))
        return {
            "status": "online",
            "source": "Open-Meteo Air Quality API (Real-Time Koordinat)",
            "time": cur.get("time"),
            "us_aqi": cur.get("us_aqi"),
            "european_aqi": cur.get("european_aqi"),
            "category": aqi_info["category"],
            "color": aqi_info["color"],
            "advice": aqi_info["advice"],
            "pollutants_ug_m3": {
                "PM2.5": cur.get("pm2_5"),
                "PM10": cur.get("pm10"),
                "CO": cur.get("carbon_monoxide"),
                "NO2": cur.get("nitrogen_dioxide"),
                "SO2": cur.get("sulphur_dioxide"),
                "O3": cur.get("ozone"),
            },
        }
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return {
            "status": "offline",
            "source": "Open-Meteo Air Quality API",
            "message": f"Layanan real-time eksternal tidak terjangkau saat ini ({type(exc).__name__}); klasifikasi tetap berjalan melalui arsip Sentinel-5P koordinat Desa Mendenrejo.",
        }


app = FastAPI(
    title="Desa Mendenrejo Air Quality Classifier & CO Forecaster API",
    description="API Klasifikasi Kualitas Udara Berbasis Koordinat Lokasi (Poligon Sentinel-5P Desa Mendenrejo + Real-Time Koordinat Open-Meteo)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AirQualityInput(BaseModel):
    CO: float = Field(..., description="Konsentrasi CO hari t (mol/m^2)", example=0.0335)
    NO2: float = Field(..., description="Konsentrasi NO2 hari t (mol/m^2)", example=0.000035)
    SO2: float = Field(..., description="Konsentrasi SO2 hari t (mol/m^2)", example=0.00015)
    CO_roll3: Optional[float] = Field(None, description="Rata-rata CO 3 hari terakhir (opsional, default=CO)")
    CO_roll7: Optional[float] = Field(None, description="Rata-rata CO 7 hari terakhir (opsional, default=CO)")
    NO2_roll3: Optional[float] = Field(None, description="Rata-rata NO2 3 hari terakhir (opsional, default=NO2)")
    SO2_roll3: Optional[float] = Field(None, description="Rata-rata SO2 3 hari terakhir (opsional, default=SO2)")


class LocationQueryInput(BaseModel):
    lat: float = Field(MENDENREJO_CENTROID["lat"], description="Latitude lokasi (WGS84 / EPSG:4326)")
    lon: float = Field(MENDENREJO_CENTROID["lon"], description="Longitude lokasi (WGS84 / EPSG:4326)")
    date: Optional[str] = Field(None, description="Tanggal observasi Sentinel-5P (YYYY-MM-DD, default=tanggal observasi terbaru)")
    include_realtime: bool = Field(True, description="Ambil kondisi udara permukaan real-time pada koordinat (membutuhkan koneksi internet)")


def run_prediction(payload: AirQualityInput) -> dict:
    if classifier is None or regressor is None or metadata is None:
        raise RuntimeError("Model atau metadata belum dimuat di server.")

    t0 = time.perf_counter()
    co_val = float(payload.CO)
    no2_val = float(payload.NO2)
    so2_val = float(payload.SO2)
    co_r3 = float(payload.CO_roll3) if payload.CO_roll3 is not None else co_val
    co_r7 = float(payload.CO_roll7) if payload.CO_roll7 is not None else co_val
    no2_r3 = float(payload.NO2_roll3) if payload.NO2_roll3 is not None else no2_val
    so2_r3 = float(payload.SO2_roll3) if payload.SO2_roll3 is not None else so2_val

    X_cls = np.array([[co_val, no2_val, so2_val, co_r3, co_r7, no2_r3, so2_r3]], dtype=np.float64)
    X_reg = np.array([[co_val, no2_val, so2_val]], dtype=np.float64)

    probs = classifier.predict_proba(X_cls)[0]
    classes = list(classifier.classes_)
    prob_normal = float(probs[classes.index(0)])
    prob_waspada = float(probs[classes.index(1)])
    pred_label = 1 if prob_waspada >= 0.5 else 0
    pred_status = metadata["class_names"][pred_label]
    co_pred = float(regressor.predict(X_reg)[0])
    threshold = float(metadata["co_threshold_mol_m2"])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    recommendation = (
        "Peningkatan kolom karbon monoksida terdeteksi di atas median historis Desa Mendenrejo; "
        "hindari pembakaran sisa biomassa/sampah terbuka dan pantau eskalasi hari berikutnya."
        if pred_label == 1
        else "Konsentrasi CO diprakirakan berada pada level latar belakang normal Desa Mendenrejo; kondisi atmosfer stabil."
    )

    return {
        "status": "success",
        "predicted_label": pred_label,
        "predicted_status": pred_status,
        "confidence": round(max(prob_normal, prob_waspada), 4),
        "class_probabilities": {
            metadata["class_names"][0]: round(prob_normal, 4),
            metadata["class_names"][1]: round(prob_waspada, 4),
        },
        "predicted_co_next_mol_m2": round(co_pred, 6),
        "co_threshold_mol_m2": round(threshold, 6),
        "recommendation": recommendation,
        "inference_latency_ms": round(latency_ms, 2),
    }


def predict_by_location(payload: LocationQueryInput) -> dict:
    if not timeseries_records:
        raise RuntimeError("Data deret waktu lokasi Desa Mendenrejo belum tersedia.")

    raw_date = (payload.date or "").strip()
    date_fallback_note = None
    if not raw_date:
        target_date = timeseries_records[-1]["date"]
    elif raw_date in timeseries_by_date:
        target_date = raw_date
    else:
        target_date = timeseries_records[-1]["date"]
        date_fallback_note = (
            f"Tanggal '{raw_date}' di luar arsip Sentinel-5P ({timeseries_records[6]['date']} s/d {timeseries_records[-1]['date']}); "
            f"panel Sentinel-5P menampilkan data arsip terbaru ({target_date}), sedangkan panel real-time tetap membaca kondisi terkini."
        )

    rec = timeseries_by_date[target_date]
    in_polygon = _point_in_polygon(payload.lat, payload.lon)
    dist_km = _distance_km(payload.lat, payload.lon, MENDENREJO_CENTROID["lat"], MENDENREJO_CENTROID["lon"])
    near_mendenrejo = in_polygon or dist_km <= 5.0

    model_res = run_prediction(
        AirQualityInput(
            CO=rec["CO"],
            NO2=rec["NO2"],
            SO2=rec["SO2"],
            CO_roll3=rec["CO_roll3"],
            CO_roll7=rec["CO_roll7"],
            NO2_roll3=rec["NO2_roll3"],
            SO2_roll3=rec["SO2_roll3"],
        )
    )
    realtime_res = _fetch_realtime_openmeteo(payload.lat, payload.lon) if payload.include_realtime else None

    scope_note = (
        "Koordinat berada di cakupan wilayah Desa Mendenrejo (Poligon Sentinel-5P)."
        if near_mendenrejo
        else f"Koordinat berjarak {dist_km} km dari pusat Desa Mendenrejo; panel Sentinel-5P menampilkan model terkalibrasi Desa Mendenrejo, sementara panel real-time membaca kondisi permukaan koordinat terpilih."
    )
    if date_fallback_note:
        scope_note = f"{scope_note} {date_fallback_note}"

    return {
        "status": "success",
        "location": {
            "requested_lat": round(payload.lat, 6),
            "requested_lon": round(payload.lon, 6),
            "reference_area": MENDENREJO_CENTROID["name"],
            "inside_mendenrejo_polygon": in_polygon,
            "distance_to_mendenrejo_km": dist_km,
            "sentinel5p_scope_note": scope_note,
        },
        "sentinel5p_date": rec["date"],
        "sentinel5p_observation_source": (
            "Observasi Langsung Satelit Sentinel-5P" if rec["co_observed"] else "Interpolasi Harian (Tertutup Awan)"
        ),
        "auto_extracted_features": {
            "CO": rec["CO"],
            "NO2": rec["NO2"],
            "SO2": rec["SO2"],
            "CO_roll3": rec["CO_roll3"],
            "CO_roll7": rec["CO_roll7"],
            "NO2_roll3": rec["NO2_roll3"],
            "SO2_roll3": rec["SO2_roll3"],
        },
        "sentinel5p_model_prediction": model_res,
        "realtime_surface_air_quality": realtime_res,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Klasifikasi Kualitas Udara Berbasis Lokasi — Desa Mendenrejo (Sentinel-5P)</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }
        .container { max-width: 1080px; margin: auto; background: #111827; padding: 26px; border-radius: 14px; border: 1px solid #1f2937; box-shadow: 0 12px 30px rgba(0,0,0,0.45); }
        h1 { color: #38bdf8; margin: 0 0 6px 0; font-size: 1.55rem; }
        .subtitle { color: #94a3b8; font-size: 0.92rem; margin-bottom: 18px; line-height: 1.5; }
        .controls { position: relative; z-index: 20; display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; align-items: end; background: #0f172a; padding: 14px; border-radius: 10px; border: 1px solid #1e293b; margin-bottom: 16px; }
        label { display: block; font-size: 0.8rem; color: #cbd5e1; margin-bottom: 5px; font-weight: 600; }
        input, select { width: 100%; box-sizing: border-box; padding: 9px 10px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font-size: 0.9rem; }
        .btn-row { position: relative; z-index: 20; display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
        button { padding: 9px 15px; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.88rem; transition: opacity 0.15s, transform 0.08s; }
        button:active { transform: scale(0.98); }
        button:disabled { opacity: 0.6; cursor: wait; }
        .btn-primary { background: #0284c7; color: #fff; }
        .btn-primary:hover { background: #0369a1; }
        .btn-secondary { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; }
        .btn-secondary:hover { background: #334155; }
        #map { position: relative; z-index: 1; height: 320px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 18px; background: #0f172a; }
        .grid-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
        .card { background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 18px; }
        .card h3 { margin: 0 0 10px 0; font-size: 1.05rem; color: #7dd3fc; }
        .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; margin-bottom: 10px; }
        .kpi { font-size: 1.3rem; font-weight: 700; margin: 6px 0; }
        .meta { color: #94a3b8; font-size: 0.84rem; line-height: 1.5; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.82rem; }
        td, th { padding: 5px 6px; border-bottom: 1px solid #1e293b; text-align: left; }
        th { color: #94a3b8; font-weight: 600; }
        .note-box { margin-top: 12px; padding: 10px 12px; border-radius: 8px; background: #172554; border: 1px solid #1d4ed8; font-size: 0.82rem; color: #bfdbfe; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Pemantau &amp; Klasifikasi Kualitas Udara Berbasis Lokasi</h1>
        <p class="subtitle">
            Menggunakan koordinat geografis &amp; batas poligon <strong>Desa Mendenrejo, Kec. Kradenan, Kab. Blora</strong>
            (<code>Lat: -7.243288, Lon: 111.434474</code>). Fitur satelit Sentinel-5P dan <em>rolling mean</em> 3/7 hari
            diekstrak otomatis dari koordinat &amp; tanggal tanpa pengisian angka manual.
        </p>

        <div class="btn-row">
            <button type="button" class="btn-secondary" onclick="selectScenario('normal')">Skenario Mendenrejo: Hari Normal (2026-06-30)</button>
            <button type="button" class="btn-secondary" onclick="selectScenario('waspada')">Skenario Mendenrejo: Hari Emisi Tinggi (2026-08-27)</button>
            <button type="button" class="btn-secondary" onclick="resetMendenrejo()">Reset ke Poligon Desa Mendenrejo</button>
        </div>

        <div class="controls">
            <div>
                <label>Latitude Lokasi (WGS84)</label>
                <input id="latInput" type="number" step="0.000001" readonly>
            </div>
            <div>
                <label>Longitude Lokasi (WGS84)</label>
                <input id="lonInput" type="number" step="0.000001" readonly>
            </div>
            <div>
                <label>Tanggal Observasi Sentinel-5P</label>
                <input id="dateInput" type="date" min="2025-09-07" max="2026-08-31">
            </div>
            <div>
                <button id="btnClassify" type="button" class="btn-primary" style="width:100%;">Klasifikasikan Udara Lokasi</button>
            </div>
        </div>
        <div id="statusLine" class="meta" style="margin:-8px 0 14px 0;">Siap melakukan klasifikasi berbasis koordinat lokasi.</div>

        <div id="map"></div>

        <div class="grid-cards">
            <div class="card" id="sentinelCard">
                <h3>1. Model Satelit Sentinel-5P (Desa Mendenrejo)</h3>
                <div class="meta">Memuat prediksi berbasis poligon lokasi...</div>
            </div>
            <div class="card" id="realtimeCard">
                <h3>2. Kualitas Udara Permukaan Real-Time (Koordinat Peta)</h3>
                <div class="meta">Memeriksa stasiun / model permukaan Open-Meteo...</div>
            </div>
        </div>
    </div>

    <script>
        const CONFIG = __LOCATION_CONFIG__;
        const latInput = document.getElementById('latInput');
        const lonInput = document.getElementById('lonInput');
        const dateInput = document.getElementById('dateInput');

        latInput.value = CONFIG.centroid.lat;
        lonInput.value = CONFIG.centroid.lon;
        dateInput.value = CONFIG.default_date;

        let map = null;
        let marker = null;

        if (typeof L !== 'undefined') {
            map = L.map('map').setView([CONFIG.centroid.lat, CONFIG.centroid.lon], 13);
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '&copy; OpenStreetMap contributors'
            }).addTo(map);

            const polyLatLon = CONFIG.polygon_lonlat.map(p => [p[1], p[0]]);
            L.polygon(polyLatLon, { color: '#38bdf8', fillColor: '#0284c7', fillOpacity: 0.22, weight: 2 })
                .addTo(map)
                .bindPopup('<b>Poligon AOI Desa Mendenrejo</b><br>Area Ekstraksi Sentinel-5P');

            marker = L.marker([CONFIG.centroid.lat, CONFIG.centroid.lon]).addTo(map)
                .bindPopup('Titik Pantau Terpilih').openPopup();

            map.on('click', (e) => {
                latInput.value = e.latlng.lat.toFixed(6);
                lonInput.value = e.latlng.lng.toFixed(6);
                marker.setLatLng(e.latlng);
                classifyLocation();
            });
        } else {
            document.getElementById('map').innerHTML =
                '<div style="padding:20px;color:#94a3b8;">Peta interaktif memerlukan koneksi tile internet; klasifikasi koordinat Desa Mendenrejo tetap aktif di bawah.</div>';
        }

        function resetMendenrejo() {
            latInput.value = CONFIG.centroid.lat;
            lonInput.value = CONFIG.centroid.lon;
            if (map && marker) {
                marker.setLatLng([CONFIG.centroid.lat, CONFIG.centroid.lon]);
                map.setView([CONFIG.centroid.lat, CONFIG.centroid.lon], 13);
            }
            classifyLocation();
        }

        function selectScenario(kind) {
            latInput.value = CONFIG.centroid.lat;
            lonInput.value = CONFIG.centroid.lon;
            dateInput.value = kind === 'normal' ? '2026-06-30' : '2026-08-27';
            if (map && marker) {
                marker.setLatLng([CONFIG.centroid.lat, CONFIG.centroid.lon]);
            }
            classifyLocation();
        }

        async function classifyLocation() {
            const btn = document.getElementById('btnClassify');
            const statusLine = document.getElementById('statusLine');
            const sCard = document.getElementById('sentinelCard');
            const rCard = document.getElementById('realtimeCard');

            btn.disabled = true;
            btn.textContent = 'Sedang Memproses...';
            statusLine.textContent = `Memproses koordinat (${latInput.value}, ${lonInput.value}) tanggal ${dateInput.value || 'terbaru'}...`;

            try {
                const payload = {
                    lat: parseFloat(latInput.value) || CONFIG.centroid.lat,
                    lon: parseFloat(lonInput.value) || CONFIG.centroid.lon,
                    date: dateInput.value || null,
                    include_realtime: true
                };
                const res = await fetch('/api/v1/predict-by-location', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                if (!res.ok) {
                    sCard.innerHTML = `<h3>1. Model Satelit Sentinel-5P</h3><p style="color:#f87171;">${data.detail || 'Gagal memproses permintaan.'}</p>`;
                    statusLine.textContent = 'Terjadi kesalahan saat memproses koordinat.';
                    return;
                }

                const pred = data.sentinel5p_model_prediction;
                const col = pred.predicted_label === 0 ? '#4ade80' : '#fbbf24';
                const f = data.auto_extracted_features;
                sCard.innerHTML = `
                    <h3>1. Model Satelit Sentinel-5P (Desa Mendenrejo)</h3>
                    <span class="badge" style="background:${col}22;color:${col};border:1px solid ${col};">
                        ${data.sentinel5p_date} &bull; ${data.sentinel5p_observation_source}
                    </span>
                    <div class="kpi" style="color:${col};">Status Esok Hari: ${pred.predicted_status}</div>
                    <div class="meta">
                        <strong>Keyakinan:</strong> ${(pred.confidence * 100).toFixed(2)}% |
                        <strong>Estimasi CO (t+1):</strong> ${pred.predicted_co_next_mol_m2} mol/m&sup2; (Ambang: ${pred.co_threshold_mol_m2})<br>
                        <strong>Rekomendasi:</strong> ${pred.recommendation}
                    </div>
                    <table>
                        <tr><th>Parameter Satelit (Ekstrak Otomatis)</th><th>Nilai (mol/m&sup2;)</th></tr>
                        <tr><td>CO Hari Ini / Roll 3h / Roll 7h</td><td>${f.CO} / ${f.CO_roll3} / ${f.CO_roll7}</td></tr>
                        <tr><td>NO&#8322; Hari Ini / Roll 3h</td><td>${f.NO2} / ${f.NO2_roll3}</td></tr>
                        <tr><td>SO&#8322; Hari Ini / Roll 3h</td><td>${f.SO2} / ${f.SO2_roll3}</td></tr>
                    </table>
                    <div class="note-box">${data.location.sentinel5p_scope_note}</div>
                `;

                const rt = data.realtime_surface_air_quality;
                if (rt && rt.status === 'online') {
                    const p = rt.pollutants_ug_m3;
                    rCard.innerHTML = `
                        <h3>2. Kualitas Udara Permukaan Real-Time (Koordinat Peta)</h3>
                        <span class="badge" style="background:${rt.color}22;color:${rt.color};border:1px solid ${rt.color};">
                            Lat ${data.location.requested_lat}, Lon ${data.location.requested_lon}
                        </span>
                        <div class="kpi" style="color:${rt.color};">${rt.category} (US AQI: ${rt.us_aqi ?? '-'})</div>
                        <div class="meta">
                            <strong>Waktu Update:</strong> ${rt.time || '-'} WIB | <strong>EU AQI:</strong> ${rt.european_aqi ?? '-'}<br>
                            <strong>Arahan Kesehatan:</strong> ${rt.advice}
                        </div>
                        <table>
                            <tr><th>Polutan Permukaan</th><th>Konsentrasi (&mu;g/m&sup3;)</th></tr>
                            <tr><td>PM2.5 / PM10</td><td>${p['PM2.5'] ?? '-'} / ${p['PM10'] ?? '-'}</td></tr>
                            <tr><td>CO / NO&#8322;</td><td>${p['CO'] ?? '-'} / ${p['NO2'] ?? '-'}</td></tr>
                            <tr><td>SO&#8322; / O&#8323;</td><td>${p['SO2'] ?? '-'} / ${p['O3'] ?? '-'}</td></tr>
                        </table>
                    `;
                } else {
                    rCard.innerHTML = `
                        <h3>2. Kualitas Udara Permukaan Real-Time (Koordinat Peta)</h3>
                        <div class="meta" style="color:#fbbf24;">${rt ? rt.message : 'Mode real-time tidak aktif.'}</div>
                    `;
                }
                const nowStr = new Date().toLocaleTimeString('id-ID');
                statusLine.textContent = `Diperbarui pukul ${nowStr} untuk Lat ${data.location.requested_lat}, Lon ${data.location.requested_lon} (Tanggal Sentinel-5P: ${data.sentinel5p_date}).`;
            } catch (err) {
                sCard.innerHTML = `<h3>1. Model Satelit Sentinel-5P</h3><p style="color:#f87171;">Gagal menghubungi server API: ${err}</p>`;
                statusLine.textContent = `Gagal menghubungi server API (${err}).`;
            } finally {
                btn.disabled = false;
                btn.textContent = 'Klasifikasikan Udara Lokasi';
            }
        }

        document.getElementById('btnClassify').addEventListener('click', classifyLocation);
        dateInput.addEventListener('change', classifyLocation);
        classifyLocation();
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    loc_config = {
        "centroid": MENDENREJO_CENTROID,
        "polygon_lonlat": MENDENREJO_POLYGON_LONLAT,
        "default_date": timeseries_records[-2]["date"] if len(timeseries_records) >= 2 else "",
        "min_date": timeseries_records[6]["date"] if len(timeseries_records) >= 7 else "",
        "max_date": timeseries_records[-1]["date"] if timeseries_records else "",
    }
    return HTML_TEMPLATE.replace("__LOCATION_CONFIG__", json.dumps(loc_config))


@app.get("/health")
def health_check():
    ready = classifier is not None and regressor is not None and metadata is not None and len(timeseries_records) > 0
    return {
        "status": "healthy" if ready else "unavailable",
        "service": "mendenrejo-air-quality-api",
        "classifier": metadata["best_classifier"] if metadata else None,
        "regressor": metadata["best_regressor"] if metadata else None,
        "location": MENDENREJO_CENTROID,
        "timeseries_days": len(timeseries_records),
        "timestamp": time.time(),
    }


@app.get("/api/v1/location")
def location_metadata():
    return {
        "centroid": MENDENREJO_CENTROID,
        "polygon_geojson": {
            "type": "Feature",
            "properties": {"name": MENDENREJO_CENTROID["name"]},
            "geometry": {"type": "Polygon", "coordinates": [MENDENREJO_POLYGON_LONLAT]},
        },
        "available_date_range": {
            "start": timeseries_records[6]["date"] if len(timeseries_records) >= 7 else None,
            "end": timeseries_records[-1]["date"] if timeseries_records else None,
            "total_days": len(timeseries_records),
        },
    }


@app.post("/api/v1/predict-by-location")
def predict_by_location_endpoint(payload: LocationQueryInput):
    try:
        return predict_by_location(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/predict")
def predict_endpoint(payload: AirQualityInput):
    try:
        return run_prediction(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8017, reload=True)
