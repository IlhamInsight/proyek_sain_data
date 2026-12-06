# Deployment Layanan Kualitas Udara Desa Mendenrejo (Sentinel-5P)

Microservice **FastAPI + Uvicorn** pada **Port `8017`** terkemas **Docker & Docker Compose** untuk klasifikasi status kualitas udara karbon monoksida esok hari (`Baik / Normal` vs `Waspada / Tinggi`) dan estimasi konsentrasi CO (`mol/m²`).

## Menjalankan dengan Docker

### Menggunakan Docker Compose
```bash
cd "src/1-kualitas_udara/7-deployment"
docker compose up --build -d
```

### Menggunakan Docker CLI
```bash
cd "src/1-kualitas_udara/7-deployment"
docker build -t mendenrejo-air-quality-api .
docker run -d --name mendenrejo-air-quality-api -p 8017:8017 mendenrejo-air-quality-api
```

## Menjalankan Secara Lokal

```bash
cd "src/1-kualitas_udara/7-deployment"
python -m uvicorn app:app --host 0.0.0.0 --port 8017 --reload
```

## Endpoint & Akses
* **Web UI Dashboard (Peta Koordinat Desa Mendenrejo):** `http://localhost:8017/`
* **Swagger API Docs:** `http://localhost:8017/docs`
* **Health Check:** `GET http://localhost:8017/health`
* **Metadata Poligon & Koordinat:** `GET http://localhost:8017/api/v1/location`
* **Klasifikasi Otomatis Berbasis Koordinat & Tanggal:** `POST http://localhost:8017/api/v1/predict-by-location`
* **Prediksi JSON Numerik (Opsional):** `POST http://localhost:8017/api/v1/predict`

