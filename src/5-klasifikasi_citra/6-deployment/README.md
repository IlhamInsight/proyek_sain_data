# Rapiin: Klasifikasi Kerapian Sandal & Sepatu + Modul IoT (Port `8068`)

## Apa yang Dikerjakan & Dibuat Proyek Ini?
* **Mengerjakan apa:** Mendeteksi kondisi penataan rak sandal/sepatu secara otomatis ke dalam 2 kelas (**`Rapi (Tidy)`** vs **`Tidak Rapi (Berantakan)`**) menggunakan foto rak alas kaki maupun tangkapan kamera langsung.
* **Apa yang dibuat:** Model tunggal **`Linear Discriminant Analysis (Shrinkage LDA)`** (*dengan pra-pemrosesan proyeksi `PCA`*, `Unseen Test Accuracy = 83,33%`, `Macro-F1 = 83,31%`, `ROC-AUC = 0,9378`) berbasis `3.791` fitur hibrida (*79 fitur klasik invarian + 3.712 fitur beku MobileNetV3-Small & EfficientNet-B0* + *EXIF & Mirror TTA*), serta Web App responsif Desktop & Mobile **Rapiin** (`ui_rapiin.py`) yang terhubung ke **ESP32-CAM IoT**, **Kamera Laptop**, dan **Kamera HP** melalui **FastAPI + Docker** pada **Port `8068`**.

---

## 1. Menjalankan di Server / Docker (Direkomendasikan)

### A. Dari Repo Deployment Mandiri (`klasifikasi-penataan-alas-kaki`) di Server
```bash
# 1. Clone repo deployment di server
git clone https://github.com/IlhamInsight/klasifikasi-penataan-alas-kaki.git
cd klasifikasi-penataan-alas-kaki

# 2. Build & jalankan kontainer
docker compose up -d --build

# 3. Cek status & log kontainer
docker ps
docker compose logs -f
```

### B. Memperbarui Layanan di Server
Setelah pembaruan di-push dari repo induk via `sync_deploy_repos.ps1 -Push`:
```bash
cd klasifikasi-penataan-alas-kaki
git pull
docker compose up -d --build
```

### C. Dari Repo Induk (`proyek_sain_data`)
```powershell
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" up -d --build

# Untuk menghentikan layanan:
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" down
```

*Jika ingin memakai **Kamera HP** lewat IP server/laptop menggunakan kontainer Docker, aktifkan `RAPIIN_HTTPS=1` di `docker-compose.yml` (atau gunakan reverse proxy HTTPS di server), lalu buka `https://<IP-SERVER-ATAU-LAPTOP>:8068/`.*

---

## 2. Menjalankan Secara Lokal Tanpa Docker (Python Virtual Environment)

```powershell
# Mode HTTP lokal (http://localhost:8068/)
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py"

# Mode HTTPS untuk Kamera HP lewat IP laptop (https://<IP-LAPTOP>:8068/)
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py" --https
```

Akses melalui browser:
* **Web App Rapiin (ESP32-CAM & Kamera):** [http://localhost:8068/](http://localhost:8068/)
* **Dokumentasi Interaktif API (Swagger UI):** [http://localhost:8068/docs](http://localhost:8068/docs)
* **Status Layanan (Health Check):** [http://localhost:8068/health](http://localhost:8068/health)

*(Catatan ESP32-CAM dengan Docker di Windows: di balik jaringan bridge NAT Docker Desktop, akses HTTP ke `http://192.168.4.1/capture` bekerja saat laptop terhubung ke Wi-Fi `ShoeSense-CAM`, sedangkan UDP Broadcast discovery port `4210` memerlukan eksekusi langsung Python di laptop.)*

---

## 3. Spesifikasi Endpoint REST API

### `POST /api/v1/predict`
Mengunggah satu berkas citra untuk memperoleh hasil prediksi kerapian (**EXIF + Mirror TTA**).

* **Content-Type:** `multipart/form-data`
* **Body:** `file` (binary image JPEG/PNG)
* **Response Contoh:**
```json
{
  "filename": "rak_sepatu_01.jpg",
  "image_size": [640, 480],
  "predicted_class": "Rapi (Tidy)",
  "label": 1,
  "confidence": 0.942,
  "class_probabilities": {
    "Rapi (Tidy)": 0.942,
    "Tidak Rapi (Berantakan)": 0.058
  },
  "inference_latency_ms": 38.4,
  "status": "success"
}
```
