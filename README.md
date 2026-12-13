# Proyek Sains Data — Portofolio & Implementasi CRISP-DM End-to-End

Repositori ini memuat kumpulan proyek dan penelitian **Proyek Sains Data (*Data Science*)** yang disusun menggunakan metodologi standar industri **CRISP-DM (*Cross-Industry Standard Process for Data Mining*)**, mulai dari *Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, hingga *Deployment*. Seluruh dokumentasi juga terintegrasi dengan **MyST Markdown (`mystmd`)** sebagai buku interaktif web.

---

## Profil Penulis

| Atribut | Keterangan |
| :--- | :--- |
| **Nama Lengkap** | **Muhammad Ilham** |
| **NIM** | `240411100187` |
| **Program Studi / Jurusan** | Teknik Informatika |
| **Institusi** | Universitas Trunojoyo Madura (UTM) |
| **Email** | ilhamm8615@gmail.com |
| **GitHub** | [github.com/IlhamInsight](https://github.com/IlhamInsight) |

---

## Daftar Proyek dalam Repositori

1. **Tugas 1 — Klasifikasi & Pemantauan Kualitas Udara Desa Mendenrejo (`src/1-kualitas_udara`)**
   * Akuisisi data satelit Sentinel-5P, pemahaman serta pembersihan data deret waktu + TSFEL, klasifikasi status kualitas udara (`LogReg_L2`) & regresi konsentrasi CO (`HuberRegressor`), evaluasi kronologis, hingga deployment FastAPI + Docker (Port `8017`).
2. **Tugas 2 — Klasifikasi Lahan Sawah vs Bukan Sawah Sentinel-2A (`src/2-klasifikasi_lahan`)**
   * Akuisisi citra Sentinel-2A, eksplorasi fitur spektral, *feature engineering* (11 fitur), pemodelan `LightGBM`, evaluasi pada *test set*, dan deployment FastAPI + Docker (Port `8018`).
3. **Tugas UTS — Pemetaan Tutupan Lahan Sentinel-2 Jawa Timur (`src/3-tutupan_lahan`)**
   * Implementasi siklus penuh 6 tahap CRISP-DM untuk klasifikasi 5 kelas tutupan lahan (Bangunan, Lahan Pertanian, Perairan, Hutan Daratan, Hutan Mangrove) dengan `LightGBM` (`Test OA = 97,01%`) beserta aplikasi *deployment* interaktif Streamlit + Leaflet & Docker (Port **`8019`**).
4. **Tugas 4 (Project Akhir) — Speech Emotion Recognition (SER) Berbasis Affective Computing pada Dataset RAVDESS (`src/4-pengolahan_suara`)**
   * Sistem pengenalan emosi manusia dari sinyal suara vokal (*Audio/Speech*) untuk **8 kelas emosi** dengan pendekatan dua pilar: **Master Hybrid Soft-Voting Ensemble (RBF-SVM + Deep MLP)** untuk inferensi produksi microservice real-time (**FastAPI pada Port `8027`**) dan **Attention-based CRNN (2D-CNN + Bi-LSTM + Multi-Head Self-Attention)** sebagai benchmark deep learning sekuensial temporal, didukung strategi **Hybrid Class Balancing**, **Speaker-Independent Validation**, dan **Normalisasi Invarian CMVN**.
5. **Tugas 5 — Klasifikasi Citra Kerapian Sandal & Sepatu (`src/5-klasifikasi_citra`)**
   * Klasifikasi biner (`RAPI` vs `BERANTAKAN`) menggunakan 3.791 fitur hibrida (`79 Fitur Klasik Invarian + 3.712 Frozen Multi-View Deep Embeddings`) dengan model `Shrinkage_LDA` + *Mirror TTA* (`Unseen Test Accuracy = 83,33%`, `Macro-F1 = 83,31%`, `ROC-AUC = 0,9378`), hingga deployment FastAPI + Web App IoT **Rapiin** (`6-deployment/modul_iot/app_esp32.py`, Port **`8034`**, plus REST API `app.py` Port **`8016`** & Docker).

---

## Ringkasan Teknis Project Akhir: Speech Emotion Recognition (SER)

### 1. Daftar 8 Kelas Emosi Vokal (Dataset RAVDESS)

Dataset menggunakan **RAVDESS (*Ryerson Audio-Visual Database of Emotional Speech and Song*)** porsi *Audio-Only Speech* (`1.440 file .wav`, `24 aktor` — 12 Pria & 12 Wanita).

| Kode | Nama Kelas (Inggris) | Terjemahan (Indonesia) | Sampel Asli | Sampel Train Asli | Sampel Train Pasca-Balancing | Karakteristik Psikologis (*Arousal & Valence*) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **`01`** | **`Neutral`** | Netral / Biasa | `96` *(Minoritas)* | `72` | **`288`** *(Augmentasi $4\times$)* | *Low–Medium Arousal*, *Neutral Valence* |
| **`02`** | **`Calm`** | Tenang / Rileks | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *Low Arousal*, *Positive Valence* |
| **`03`** | **`Happy`** | Bahagia / Senang | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *High Arousal*, *Positive Valence* |
| **`04`** | **`Sad`** | Sedih / Muram | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *Low Arousal*, *Negative Valence* |
| **`05`** | **`Angry`** | Marah / Tegang | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *Very High Arousal*, *Negative Valence* |
| **`06`** | **`Fearful`** | Takut / Cemas | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *High Arousal*, *Negative Valence* |
| **`07`** | **`Disgust`** | Jijik / Tidak Suka | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *Medium Arousal*, *Negative Valence* |
| **`08`** | **`Surprised`** | Terkejut / Kaget | `192` | `144` | **`288`** *(Augmentasi $2\times$)* | *High Arousal*, *Positive–Neutral Valence* |

### 2. Metodologi, Arsitektur Model, & Hasil Evaluasi Riil

* **Pra-pemrosesan Sinyal & Ekstraksi Fitur Multi-Domain (528, 766, dan 845 Fitur):**
  * Konversi *Mono*, *Resampling* ke `16.000 Hz`, *Silence Trimming (`25 dB`)*, *Pre-Emphasis Filter ($\alpha = 0,97$)*, dan penyeragaman durasi `3,0 detik` (`48.000 sampel`).
  * **528 Fitur Tabular:** $264\text{ Mean } \mu + 264\text{ Std } \sigma$ dari 264 kanal sekuensial (Log-Mel 128, MFCC 120 kanal, Chroma 12, Prosodi 4) disimpan di `ravdess_extracted_features_528.csv`.
  * **766 Fitur Master Multidimensi:** Pengayaan fitur ($528 + 35\text{ Fast Affective} + 35\text{ Log-Energy} + 71\text{ Prosody/Pitch } f_0 + 97\text{ Dinamika 3-Segmen}$) disimpan di `ravdess_prepared_features_and_scaler.npz` untuk menangani kalimat identik RAVDESS.
  * **845 Fitur Produksi Runtime:** Ekstraksi terkalibrasi CMVN (*Utterance-Level Cepstral Mean & Variance Normalization*) untuk deployment FastAPI bebas bias mikrofon.
* **Pendekatan Dua Pilar Pemodelan Afektif:**
  * **Pilar 1 (Produksi Microservice): Master Hybrid Soft-Voting Ensemble (RBF-SVM + Deep MLP):** Menggabungkan ketangguhan margin RBF-SVM ($C=4.0$) dengan fleksibilitas korelasi non-linier Deep MLP (256/128 neuron) melalui *Soft-Voting* probabilitas terkalibrasi.
  * **Pilar 2 (Benchmark Sekuensial): Attention-based CRNN (2D-CNN + 2-Layer Bi-LSTM + Multi-Head Self-Attention):** Memetakan tensor waktu-frekuensi ($264 \times 94$) untuk mendeteksi suku kata dengan intensitas afektif puncak melalui matriks *Scaled Dot-Product Attention*.
* **Hasil Evaluasi Riil Terverifikasi:**
  * **Testing Set Murni (288 sampel uji unseen):** `WAR / Akurasi = 80,21%` (231 / 288 audio tepat) murni bebas data leakage.
  * **Top-2 Diagnostic Accuracy:** `89,93%` (259 / 288 audio).
  * **Top-3 Diagnostic Accuracy:** `94,79%` (273 / 288 audio).
  * **5-Fold Stratified Cross-Validation (1.440 sampel):** `Akurasi Rata-rata = 81,11%` (1.168 / 1.440 audio).
  * **Data Latih (1.152 sampel):** `Konvergensi = 100,00%`.
  * **Deployment FastAPI (Port 8027):** Latensi end-to-end `< 85 ms` per audio wicara.

---

## Struktur Direktori Repositori

```text
proyek sain data/
├── .streamlit/
│   └── config.toml                                    # Konfigurasi tema gelap (#000000) untuk Streamlit
├── scripts/
│   └── sync_deploy_repos.ps1                          # Skrip sinkronisasi 3 repo deployment mandiri ke GitHub
├── src/
│   ├── 0-personal_data/
│   │   └── 1-personal_data.md                         # Profil penulis pada buku MyST
│   ├── 1-kualitas_udara/                              # Tugas 1: Kualitas Udara Sentinel-5P + Docker (Port 8017)
│   ├── 2-klasifikasi_lahan/                           # Tugas 2: Klasifikasi Lahan Sentinel-2A + Docker (Port 8018)
│   ├── 3-tutupan_lahan/                               # Tugas UTS: Tutupan Lahan Sentinel-2 + Docker Streamlit GIS (Port 8019)
│   │   └── 6-deployment/                              # Layanan Streamlit + Leaflet, Dockerfile, & docker-compose.yml (Port 8019)
│   ├── 4-pengolahan_suara/                            # Tugas 4: Speech Emotion Recognition (RAVDESS)
│   │   ├── 1-business_understading/
│   │   │   ├── 1-business.ipynb                       # Notebook pemahaman bisnis, matematis, & arsitektur CRNN/Hybrid
│   │   │   └── ser_pipeline_flowchart.svg             # Diagram alir vektor arsitektur CRISP-DM SER
│   │   ├── 2-data_understanding/
│   │   │   ├── 1-data_understanding.ipynb             # Notebook audit sinyal, distribusi kelas, & EDA akustik
│   │   │   ├── ravdess_data_understanding_catalog.csv # Katalog metadata & fitur dasar 1.440 file audio
│   │   │   ├── dataset/                               # [Diabaikan di Git] 1.440 file .wav RAVDESS
│   │   │   └── images/                                # Visualisasi waveform, spectrogram, MFCC, & boxplot
│   │   ├── 3-data_preparation/
│   │   │   ├── 1-data_preparation.ipynb               # Notebook trimming, augmentasi, ekstraksi 264 kanal, & Z-Score
│   │   │   ├── data/                                  # Manifest data seimbang (2.304 train) & metadata partisi
│   │   │   └── images/                                # Visualisasi tahapan pembersihan sinyal & class balancing
│   │   ├── 4-modelling/
│   │   │   ├── 1-modeling.ipynb                       # Notebook pelatihan Hybrid SVM+MLP, Attention CRNN, & Optuna
│   │   │   ├── models/                                # Riwayat training, hasil 5-Fold CV, & log trial Optuna
│   │   │   └── images/                                # Kurva loss/UAR, optimasi Optuna, & peta bobot Self-Attention
│   │   ├── 5-evaluation/
│   │   │   ├── 1-evaluation.ipynb                     # Notebook evaluasi metrik per-kelas, WAR/UAR, & keadilan gender
│   │   │   ├── results/                               # Tabel CSV hasil evaluasi Test Set & 5-Fold CV
│   │   │   └── images/                                # Confusion matrix 8x8, kurva ROC/PR, & analisis sub-kelompok
│   │   └── 6-deploy/
│   │       ├── 1-deployment.ipynb                     # Notebook eksportasi runtime, benchmark latensi, & pemetaan afektif
│   │       ├── app.py                                 # Layanan Mikro REST API & Web Dashboard FastAPI (Port 8027)
│   │       ├── Dockerfile & docker-compose.yml        # Kontainerisasi layanan deployment Port 8027
│   │       ├── uji_deploy/                            # 32 audio demo terpisah dalam 8 folder emosi diskrit
│   │       ├── requirements.txt                       # Dependensi paket deployment
│   │       └── models/                                # Bobot runtime (`master_hybrid_model.joblib`, FP16) & log uji
│   └── 5-klasifikasi_citra/                           # Tugas 5: Klasifikasi Penataan Alas Kaki (Rapi & Tidak Rapi)
│       ├── 1-business_understanding/
│       │   └── 1-business.ipynb                       # Notebook tujuan bisnis, kriteria sukses, & arsitektur Rapiin
│       ├── 2-data_understanding/ ... 5-evaluation/    # Notebook CRISP-DM klasifikasi citra MobileNetV2 & SVM
│       └── 6-deployment/                              # Layanan Rapiin Web UI & Modul IoT ESP32-CAM (Port 8034)
│           ├── 1-deployment.ipynb                     # Notebook dokumentasi arsitektur deployment Web & IoT
│           ├── ui_rapiin.py                           # Antarmuka Web Desktop & Mobile (ESP32-CAM / Kamera Perangkat)
│           ├── app.py                                 # Backend FastAPI Rapiin + HTTPS (--https)
│           ├── Dockerfile & docker-compose.yml        # Kontainerisasi layanan IoT & Web UI Port 8034
│           └── modul_iot/                             # Firmware ESP32-CAM & backend FastAPI IoT (app_esp32.py)
├── .gitignore                                         # Pengecualian dataset mentah, venv, .ssl_cert, deploy-repos, cache
├── myst.yml                                           # Konfigurasi daftar isi (TOC) buku web MyST Markdown
├── requirements.txt                                   # Daftar pustaka Python utama
└── README.md                                          # Dokumentasi utama repositori
```

> **Catatan Dataset & Keamanan pada Git (`.gitignore`):**
> Folder dataset mentah (`.wav` RAVDESS, gambar mentah ukuran besar), sertifikat SSL lokal (`.ssl_cert/`, `rapiin_ssl/`, `*.crt`), folder staging `deploy-repos/`, tangkapan kamera IoT (`6-deployment/modul_iot/captures/`), serta lingkungan virtual (`venv/`) dikecualikan di dalam `.gitignore` agar repositori tetap ringan dan aman saat di-*push* ke GitHub. Artefak model ringkas untuk runtime tetap disertakan agar layanan Docker pada port `8019`, `8027`, dan `8034` langsung siap dijalankan.

---

## Cara Menjalankan Proyek

### 1. Persiapan Lingkungan Virtual (*Virtual Environment*)

```powershell
# Buat atau aktifkan virtual environment
.\venv\Scripts\activate

# Instal dependensi yang diperlukan
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Menjalankan 3 Layanan Utama dengan Docker (Lokal / Server)

Pastikan **Docker Desktop** (atau Docker Engine di server) sudah menyala, lalu jalankan perintah berikut:

```powershell
# A. Tutupan Lahan Sentinel-2 (Streamlit GIS — Port 8019)
docker compose -f "src/3-tutupan_lahan/6-deployment/docker-compose.yml" up -d --build

# B. Pengolahan Suara / SER (FastAPI — Port 8027)
docker compose -f "src/4-pengolahan_suara/6-deploy/docker-compose.yml" up -d --build

# C. Klasifikasi Penataan Alas Kaki & Modul IoT Rapiin (FastAPI — Port 8034)
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" up -d --build
```

* **Tutupan Lahan:** `http://localhost:8019/`
* **Pengolahan Suara:** `http://localhost:8027/` *(Swagger UI: `/docs`, Health: `/health`, Prediksi: `POST /api/v1/predict`)*
* **Klasifikasi Alas Kaki (`Rapiin`):** `http://localhost:8034/` *(Swagger UI: `/docs`, Health: `/health`; aktifkan `RAPIIN_HTTPS=1` di `docker-compose.yml` atau jalankan `.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py" --https` bila ingin kamera HP langsung lewat HTTPS)*

### 3. Sinkronisasi & Deploy ke 3 Repo GitHub Terpisah (Hemat Storage Server)

Agar server tidak ikut menyimpan dataset maupun riwayat `.git` proyek lain, ketiga folder deploy disinkronkan ke 3 repo terpisah (`klasifikasi-tutupan-lahan`, `klasifikasi-suara`, `klasifikasi-penataan-alas-kaki`):

```powershell
# Setelah membuat 3 repo kosong di GitHub (IlhamInsight) dan push repo induk proyek_sain_data:
.\scripts\sync_deploy_repos.ps1 -Push -CommitMessage "Sync deployment"
```

Di server cukup `git clone` ketiga repo ringan tersebut (`~65 MB` total), lalu saat ada update cukup `git pull && docker compose up -d --build`.

### 4. Menjalankan Dokumentasi Buku Interaktif MyST Markdown

```powershell
npx mystmd start
```

