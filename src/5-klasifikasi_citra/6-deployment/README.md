# Deployment & Modul IoT Rapiin: Klasifikasi Kerapian Sandal & Sepatu (Port `8034`)

Layanan microservice **FastAPI + Uvicorn** dan Web App **Rapiin (`ShoeSense-CAM IoT`)** untuk klasifikasi kerapian alas kaki menggunakan model **PCA + Shrinkage LDA (3.791 fitur hibrida)** serta dukungan kamera **ESP32-CAM** dan **Kamera Laptop / Kamera HP**.

---

## 1. Menjalankan Layanan dengan Docker (Direkomendasikan)

Pastikan **Docker Desktop** sudah menyala, lalu jalankan dari direktori proyek:

### Opsi A: Menggunakan Docker Compose
```powershell
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" up -d --build
```

Untuk menghentikan layanan:
```powershell
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" down
```

### Opsi B: Menggunakan Docker CLI
```powershell
cd "src/5-klasifikasi_citra/6-deployment"
docker build -t rapiin-iot-classifier:latest .
docker run -d -p 8034:8034 --name rapiin_iot_app rapiin-iot-classifier:latest
```

*Jika ingin memakai **Kamera HP** lewat IP laptop menggunakan kontainer Docker, aktifkan `-e RAPIIN_HTTPS=1` (atau ubah di `docker-compose.yml`), lalu buka `https://<IP-LAPTOP>:8034/`.*

---

## 2. Menjalankan Secara Lokal Tanpa Docker (Python Virtual Environment)

```powershell
# Mode HTTP lokal (http://localhost:8034/)
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py"

# Mode HTTPS untuk Kamera HP lewat IP laptop (https://<IP-LAPTOP>:8034/)
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py" --https
```

Akses melalui browser:
* **Web App Rapiin (ESP32-CAM & Kamera):** [http://localhost:8034/](http://localhost:8034/)
* **Dokumentasi Interaktif API (Swagger UI):** [http://localhost:8034/docs](http://localhost:8034/docs)
* **Status Layanan (Health Check):** [http://localhost:8034/health](http://localhost:8034/health)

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
