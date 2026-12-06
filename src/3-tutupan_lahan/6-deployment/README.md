# Deployment Klasifikasi Tutupan Lahan Sentinel-2 Jawa Timur (5 Kelas)

Dashboard Web GIS **Streamlit + Leaflet + LightGBM** pada **Port `8019`** terkemas **Docker & Docker Compose** untuk klasifikasi 5 kelas tutupan lahan (*Bangunan, Lahan Pertanian, Perairan, Hutan Daratan, Hutan Mangrove*) baik dari *scene* GeoTIFF Sentinel-2 Jawa Timur maupun unggahan citra (`.tif`, `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`).

## Menjalankan dengan Docker

```bash
cd "src/3-tutupan_lahan/6-deployment"
docker compose up --build -d
```

Setelah kontainer berstatus *healthy*, akses Web UI di **`http://localhost:8019/`**.

## Menjalankan Secara Lokal

```bash
cd "src/3-tutupan_lahan/6-deployment"
streamlit run app.py --server.port 8019
```

