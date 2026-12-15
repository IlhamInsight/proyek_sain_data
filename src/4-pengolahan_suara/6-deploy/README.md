# Speech Emotion Recognition (SER) — Production Deployment (Port `8054`)

## Apa yang Dikerjakan & Dibuat Proyek Ini?
* **Mengerjakan apa:** Mengenali **8 emosi dasar manusia** (*Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised*) dari sinyal suara (*Speech/Audio*, dataset RAVDESS) lengkap dengan pemetaan psikometri *Arousal–Valence* (*Russell Circumplex*).
* **Apa yang dibuat:** Layanan microservice **FastAPI + Uvicorn** dalam kontainer **Docker & Docker Compose** pada **Port `8054`**, berisi dashboard web interaktif (unggah audio/video, contoh uji, rekam mikrofon) & REST API dengan model final tunggal **SVC Kernel RBF (850 fitur akustik invarian CMVN)**.

---

## Alamat Akses dan Port Layanan

Microservice ini berjalan pada **Port `8054`**:

| Layanan | URL Akses Lokal | URL Akses Server VPS |
| :--- | :--- | :--- |
| **Web Dashboard Interaktif** | `http://localhost:8054/` | `http://<IP_SERVER>:8054/` |
| **Dokumentasi REST API (Swagger UI)** | `http://localhost:8054/docs` | `http://<IP_SERVER>:8054/docs` |
| **Healthcheck Status Server** | `http://localhost:8054/health` | `http://<IP_SERVER>:8054/health` |
| **Dokumentasi Redoc** | `http://localhost:8054/redoc` | `http://<IP_SERVER>:8054/redoc` |

---

## Cara Menjalankan Layanan

### Opsi 1: Menjalankan & Memperbarui di Server Produksi (Docker — Direkomendasikan)

Gunakan opsi ini saat aplikasi di-deploy ke server cloud atau VPS dari repo `klasifikasi-suara`:

1. **Clone Repo & Jalankan Kontainer Pertama Kali:**
   ```bash
   git clone https://github.com/IlhamInsight/klasifikasi-suara.git
   cd klasifikasi-suara
   docker compose up --build -d
   ```
2. **Memperbarui Layanan Setelah Ada Update Kode dari GitHub:**
   ```bash
   cd klasifikasi-suara
   git pull
   docker compose up --build -d
   ```
3. **Melihat Log Server:**
   ```bash
   docker compose logs -f
   ```
4. **Memeriksa Status Kesehatan Kontainer:**
   ```bash
   docker ps
   ```
5. **Menghentikan Layanan:**
   ```bash
   docker compose down
   ```

*Catatan: Konfigurasi Docker sudah dilengkapi `restart: unless-stopped` sehingga aplikasi otomatis menyala kembali jika server reboot atau restart.*

---

### Opsi 2: Menjalankan Langsung dengan Python (Lokal / Tanpa Docker)

Gunakan opsi ini jika ingin mencoba langsung di laptop tanpa memasang Docker Desktop:

1. **Instal Dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Jalankan Aplikasi:**
   ```bash
   python app.py
   ```
   *Atau melalui runner Uvicorn:*
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8054
   ```

---

## Struktur Berkas Deployment

```text
6-deploy/
├── app.py                      # Server tunggal FastAPI, router REST API, & Web UI
├── audio_features.py           # Modul ekstraksi fitur bersama (identik Tahap 3 & Tahap 6)
├── Dockerfile                  # Cetak biru Linux container, FFmpeg, & libsndfile
├── docker-compose.yml          # Konfigurasi container service & port mapping 8054:8054
├── requirements.txt            # Dependensi runtime Python produksi
├── .dockerignore               # Filter file sampah (cache, venv, log)
├── README.md                   # Panduan pengoperasian deployment ini
├── models/
│   ├── master_svm_model.joblib                # Model final tunggal (SVC Kernel RBF + RobustScaler)
│   ├── ravdess_prepared_features_and_scaler.npz # Parameter penskalaan & manifest split
│   └── ravdess_data_understanding_catalog.csv # Metadata label psikometri audio
└── uji_deploy/                   # 32 berkas sampel audio MP3 (8 folder emosi) untuk contoh web
```

---

## Dokumentasi REST API

### 1. GET /health
Mengecek status kesehatan server dan kesiapan model.

**Contoh Respons:**
```json
{
  "status": "healthy",
  "service": "Speech Emotion Recognition API",
  "model": "SVC Kernel RBF (850 Invariant Acoustic Features)",
  "framework": "FastAPI + Uvicorn",
  "classes": ["Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"]
}
```

### 2. POST /api/v1/predict
Mengklasifikasikan emosi dari berkas audio atau video secara real-time.

* **Parameter:** `file` (Multipart FormData: WAV, MP3, M4A, OGG, atau video MP4).
* **Contoh Pemanggilan via cURL:**
  ```bash
  curl -X POST "http://localhost:8054/api/v1/predict" \
       -H "accept: application/json" \
       -F "file=@contoh_suara.mp3"
  ```
* **Contoh Respons:**
  ```json
  {
    "status": "success",
    "endpoint": "POST /api/v1/predict",
    "input_file": "contoh_suara.mp3",
    "predicted_emotion": "Angry",
    "emotion_id": "Marah / Tegang",
    "emotion_code": "05",
    "status_label": "TERVERIFIKASI STABIL",
    "affective_profile": {
      "arousal": "Sangat Tinggi (+0.90)",
      "valence": "Sangat Negatif (-0.85)",
      "quadrant": "Kuadran II (Negatif - Berenergi Tinggi)",
      "pitch_mean_hz": 234.5
    },
    "inference_latency_ms": 78.4
  }
  ```

---

## Catatan Pengaturan Server

1. **Firewall / Security Group:**
   Buka izin akses masuk (Inbound Rule) untuk **Port `8054` TCP** pada panel cloud provider Anda.
2. **Izin Mikrofon Browser:**
   * Fitur **Unggah Berkas** dan **Contoh Audio** dapat berjalan di protokol HTTP maupun HTTPS.
   * Khusus untuk fitur **Rekam Mikrofon Langsung**, browser modern mewajibkan koneksi HTTPS jika diakses melalui IP publik server.
