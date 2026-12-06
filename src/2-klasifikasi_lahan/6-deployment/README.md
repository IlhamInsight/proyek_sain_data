# Deployment Klasifikasi Lahan Sawah vs Bukan Sawah (Sentinel-2A)

Microservice **FastAPI + Uvicorn** pada **Port `8018`** terkemas **Docker & Docker Compose** untuk mengklasifikasikan lahan sawah vs bukan sawah berbasis band optik Sentinel-2A (`B02, B03, B04, B08`) maupun unggahan citra **GeoTIFF (`.tif/.tiff`) dan gambar visual (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`)** melalui endpoint `POST /api/v1/predict-image`.

## Menjalankan dengan Docker

```bash
cd src/2-klasifikasi_lahan/6-deployment
docker compose up --build -d
```

## Menjalankan Secara Lokal

```bash
cd src/2-klasifikasi_lahan/6-deployment
python -m uvicorn app:app --host 0.0.0.0 --port 8018 --reload
```

Akses dashboard web di `http://localhost:8018/` atau dokumentasi OpenAPI/Swagger di `http://localhost:8018/docs`.

