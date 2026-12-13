# Klasifikasi Tutupan Lahan Sentinel-2 Jawa Timur (Port `8061`)

## Apa yang Dikerjakan & Dibuat Proyek Ini?
* **Mengerjakan apa:** Mengklasifikasikan kondisi tutupan lahan (*Land Use / Land Cover*) wilayah Provinsi Jawa Timur ke dalam **5 kelas** (*Bangunan, Lahan Pertanian, Perairan, Hutan Daratan, Hutan Mangrove*) berdasarkan 12 band spektral citra satelit Sentinel-2 L2A dan indeks turunan (`NDVI`, `NDWI`, `NDBI`).
* **Apa yang dibuat:** Model terbaik **`LightGBM`** (`Test OA = 97,01%`) yang dikemas menjadi **Dashboard Web GIS interaktif Streamlit + Peta Leaflet** dalam **Docker** pada **Port `8061`** untuk memprediksi *scene* GeoTIFF maupun unggahan citra (`.tif`, `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`).

---

## 1. Menjalankan di Server Produksi (VPS / Cloud)

```bash
# 1. Clone repo deployment ini di server
git clone https://github.com/IlhamInsight/klasifikasi-tutupan-lahan.git
cd klasifikasi-tutupan-lahan

# 2. Build & jalankan kontainer Docker di background
docker compose up -d --build

# 3. Cek status kontainer & log
docker ps
docker compose logs -f
```

*(Pastikan port TCP **`8061`** dibuka pada firewall/security group server.)*
* Akses lokal: **`http://localhost:8061/`**
* Akses server: **`http://<IP_SERVER>:8061/`**

## 2. Memperbarui Layanan di Server
Setelah kode terbaru disinkronkan dan di-*push* dari repo induk ke GitHub:
```bash
cd klasifikasi-tutupan-lahan
git pull
docker compose up -d --build
```

## 3. Menjalankan dari Repo Induk / Lokal Python
* **Via Docker dari repo induk (`proyek_sain_data`):**
  ```bash
  cd "src/3-tutupan_lahan/6-deployment"
  docker compose up -d --build
  ```
* **Via Python lokal tanpa Docker:**
  ```bash
  streamlit run app.py --server.port 8061
  ```

