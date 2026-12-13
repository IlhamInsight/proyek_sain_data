# Speech Emotion Recognition (SER) — Production Deployment (Port `8027`)

## Apa yang Dikerjakan & Dibuat Proyek Ini?
* **Mengerjakan apa:** Mengenali **8 emosi dasar manusia** (*Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised*) dari sinyal suara wicara (*Speech/Audio*, dataset RAVDESS) lengkap dengan pemetaan psikometri *Arousal–Valence* (*Russell Circumplex*).
* **Apa yang dibuat:** Layanan microservice **FastAPI + Uvicorn** dalam kontainer **Docker & Docker Compose** pada **Port `8027`**, berisi dashboard web interaktif (unggah audio, contoh 8 emosi, rekam mikrofon) & REST API dengan model **Master Hybrid Ensemble (RBF-SVM + Deep MLP pada 845 fitur akustik invarian CMVN)**.

---

## Alamat Akses dan Port Layanan

Microservice ini berjalan pada **Port `8027`**:

| Layanan | URL Akses Lokal | URL Akses Server VPS |
| :--- | :--- | :--- |
| **Web Dashboard Interaktif** | `http://localhost:8027/` | `http://<IP_SERVER>:8027/` |
| **Dokumentasi REST API (Swagger UI)** | `http://localhost:8027/docs` | `http://<IP_SERVER>:8027/docs` |
| **Healthcheck Status Server** | `http://localhost:8027/health` | `http://<IP_SERVER>:8027/health` |
| **Dokumentasi Redoc** | `http://localhost:8027/redoc` | `http://<IP_SERVER>:8027/redoc` |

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
   uvicorn app:app --host 0.0.0.0 --port 8027
   ```

---

## Struktur Berkas Deployment

```text
6-deploy/
├── app.py                      # Server tunggal FastAPI, router REST API, & Web UI
├── Dockerfile                  # Cetak biru Linux container, FFmpeg, & libsndfile
├── docker-compose.yml          # Konfigurasi container service & port mapping 8027:8027
├── requirements.txt            # Dependensi runtime Python produksi
├── .dockerignore               # Filter file sampah (cache, venv, log)
├── README.md                   # Panduan pengoperasian deployment ini
├── models/
│   ├── master_hybrid_model.joblib            # Model produksi (Soft-Voting RBF-SVM + MLP)
│   ├── ravdess_prepared_features_and_scaler.npz # Parameter RobustScaler & manifest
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
  "model": "Master Hybrid Ensemble (845 Invariant Acoustic Features)",
  "framework": "FastAPI + Uvicorn",
  "classes": ["Neutral", "Calm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"]
}
```

### 2. POST /api/v1/predict
Mengklasifikasikan emosi dari berkas audio atau video secara real-time.

* **Parameter:** `file` (Multipart FormData: WAV, MP3, M4A, OGG, atau video MP4).
* **Contoh Pemanggilan via cURL:**
  ```bash
  curl -X POST "http://localhost:8027/api/v1/predict" \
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
   Buka izin akses masuk (Inbound Rule) untuk **Port `8027` TCP** pada panel cloud provider Anda.
2. **Izin Mikrofon Browser:**
   * Fitur **Unggah Berkas** dan **Contoh Audio** dapat berjalan di protokol HTTP maupun HTTPS.
   * Khusus untuk fitur **Rekam Mikrofon Langsung**, browser modern mewajibkan koneksi HTTPS jika diakses melalui IP publik server.
