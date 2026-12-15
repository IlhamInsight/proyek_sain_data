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

Repositori ini berisi **5 proyek utama** yang mencakup domain data tabular deret waktu, geospasial satelit, rekaman suara, hingga citra & IoT:

1. **Tugas 1 — Pemantauan & Prediksi Kualitas Udara Desa Mendenrejo (`src/1-kualitas_udara`)**
   * **Apa yang dikerjakan:** Mengolah data konsentrasi karbon monoksida ($CO$) deret waktu dari satelit **Sentinel-5P** untuk memantau dan memprediksi kondisi udara esok hari di wilayah Desa Mendenrejo.
   * **Apa yang dibuat:** Ekstraksi fitur deret waktu (`TSFEL`), model klasifikasi status udara (`LogReg_L2`: `Baik / Normal` vs `Waspada / Tinggi`) dan regresi konsentrasi CO (`HuberRegressor`), serta aplikasi web & REST API **FastAPI + Docker** pada **Port `8017`**.

2. **Tugas 2 — Klasifikasi Lahan Sawah vs Bukan Sawah Sentinel-2A (`src/2-klasifikasi_lahan`)**
   * **Apa yang dikerjakan:** Membedakan area lahan persawahan dan non-sawah dari citra multispektral satelit **Sentinel-2A** menggunakan band optik (`B02, B03, B04, B08`) dan fitur turunan spektral (`11 fitur`).
   * **Apa yang dibuat:** Pipeline klasifikasi biner berbasis **`LightGBM`** beserta dashboard web & endpoint prediksi gambar/GeoTIFF **FastAPI + Docker** pada **Port `8018`**.

3. **Tugas UTS — Pemetaan Tutupan Lahan Jawa Timur Sentinel-2 (`src/3-tutupan_lahan` | Repo Deploy: [`klasifikasi-tutupan-lahan`](https://github.com/IlhamInsight/klasifikasi-tutupan-lahan))**
   * **Apa yang dikerjakan:** Memetakan **5 kelas tutupan lahan** Provinsi Jawa Timur (*Bangunan, Lahan Pertanian, Perairan, Hutan Daratan, Hutan Mangrove*) dari citra satelit **Sentinel-2 L2A** (12 band spektral + indeks NDVI/NDWI/NDBI).
   * **Apa yang dibuat:** Model **`LightGBM`** terkalibrasi (`Test OA = 97,01%`) serta **Dashboard Web GIS interaktif Streamlit + Peta Leaflet** dalam **Docker** pada **Port `8061`** untuk analisis *scene* GeoTIFF maupun unggahan citra.

4. **Tugas 4 (Project Akhir) — Pengenalan Emosi Suara Manusia / Speech Emotion Recognition (`src/4-pengolahan_suara` | Repo Deploy: [`klasifikasi-suara`](https://github.com/IlhamInsight/klasifikasi-suara))**
   * **Apa yang dikerjakan:** Mengenali **8 emosi dasar manusia** (*Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised*) dari rekaman suara berbasis dataset **RAVDESS** (`1.440` file `.wav`, `24` aktor) lengkap dengan pemetaan psikometri *Arousal–Valence*.
   * **Apa yang dibuat:** Pipeline terpadu satu model dari hulu ke hilir menggunakan modul bersama [`audio_features.py`](src/4-pengolahan_suara/6-deploy/audio_features.py) (**`850` fitur akustik invarian CMVN** + `RobustScaler`), penyeimbangan data latih (`+77` AWGN `Neutral` → `1.229` latih), optimasi **Optuna TPE (`15` trials)** langsung pada model tunggal **`SVC` Kernel RBF** (`Test = 80,21%`, `5-Fold CV = 82,43%`), serta **Web Dashboard + REST API FastAPI** dalam **Docker** pada **Port `8054`**.

5. **Tugas 5 — Rapiin: Klasifikasi Kerapian Sandal & Sepatu Berbasis Citra & IoT (`src/5-klasifikasi_citra` | Repo Deploy: [`klasifikasi-penataan-alas-kaki`](https://github.com/IlhamInsight/klasifikasi-penataan-alas-kaki))**
   * **Apa yang dikerjakan:** Mendeteksi kondisi penataan rak sandal/sepatu secara otomatis ke dalam 2 kelas (**`Rapi`** vs **`Tidak Rapi / Berantakan`**) dari foto atau tangkapan kamera langsung.
   * **Apa yang dibuat:** Model tunggal **`Linear Discriminant Analysis (Shrinkage LDA)`** (*dengan proyeksi fitur `PCA`*, `Unseen Test Accuracy = 83,33%`, `Macro-F1 = 83,31%`, `ROC-AUC = 0,9378`) dengan `3.791` fitur hibrida (*79 fitur klasik + 3.712 fitur beku MobileNetV3-Small & EfficientNet-B0* + *Mirror TTA*), serta aplikasi web responsif Desktop & Mobile **Rapiin** (`ui_rapiin.py`) terintegrasi **ESP32-CAM IoT**, **Kamera Laptop / Kamera HP** (dukungan `--https`), dan **REST API FastAPI + Docker** pada **Port `8068`**.

---

## Ringkasan Teknis Project Akhir: Speech Emotion Recognition (SER)

### 1. Daftar 8 Kelas Emosi Vokal (Dataset RAVDESS)

Dataset menggunakan **RAVDESS (*Ryerson Audio-Visual Database of Emotional Speech and Song*)** porsi *Audio-Only Speech* (`1.440 file .wav`, `24 aktor` — 12 Pria & 12 Wanita).

| Kode | Nama Kelas (Inggris) | Terjemahan (Indonesia) | Sampel Asli | Train Asli (80%) | Train Pasca-Balancing | Karakteristik Psikologis (*Arousal & Valence*) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **`01`** | **`Neutral`** | Netral / Biasa | `96` *(Minoritas)* | `77` | **`154`** *(+77 AWGN `18 dB`)* | *Low–Medium Arousal*, *Neutral Valence* |
| **`02`** | **`Calm`** | Tenang / Rileks | `192` | `154` | **`154`** | *Low Arousal*, *Positive Valence* |
| **`03`** | **`Happy`** | Bahagia / Senang | `192` | `154` | **`154`** | *High Arousal*, *Positive Valence* |
| **`04`** | **`Sad`** | Sedih / Muram | `192` | `154` | **`154`** | *Low Arousal*, *Negative Valence* |
| **`05`** | **`Angry`** | Marah / Tegang | `192` | `153` | **`153`** | *Very High Arousal*, *Negative Valence* |
| **`06`** | **`Fearful`** | Takut / Cemas | `192` | `153` | **`153`** | *High Arousal*, *Negative Valence* |
| **`07`** | **`Disgust`** | Jijik / Tidak Suka | `192` | `154` | **`154`** | *Medium Arousal*, *Negative Valence* |
| **`08`** | **`Surprised`** | Terkejut / Kaget | `192` | `153` | **`153`** | *High Arousal*, *Positive–Neutral Valence* |

### 2. Metodologi Satu Model Terpadu & Hasil Evaluasi Riil

* **Pra-pemrosesan & Ekstraksi Fitur Terpadu ([`audio_features.py`](src/4-pengolahan_suara/6-deploy/audio_features.py)):**
  * Konversi *Mono*, *Resampling* ke `16.000 Hz`, *Silence Trimming (`25 dB`)*, *Pre-Emphasis Filter ($\alpha = 0,97$)*, normalisasi amplitudo `[-1, 1]`, dan penyeragaman durasi `3,0 detik` (`48.000 sampel`).
  * **528 Fitur Dasar Tabular:** Disimpan di `ravdess_extracted_features_528.csv` (`Log-Mel 128`, `MFCC+Delta+Delta2 120`, `Chroma 12`, `Prosodi 4`).
  * **931 → 850 Fitur Master Invarian CMVN:** Pengayaan `528` fitur dengan `35 Fast Affective + 35 Log-Energy + 71 Pitch/Prosodi + 97 Dinamika 3-Segmen + 165 CMVN`, diseleksi otomatis membuang `80` kanal rata-rata delta + variansi nol menjadi **`850` fitur bersih**, lalu diskalakan dengan **`RobustScaler`** (`[-4, 4]`) murni dari himpunan latih.
* **Satu Model Final dari Training hingga Deployment (`master_svm_model.joblib`):**
  * **`SVC` (*Support Vector Classifier*) Kernel RBF** hasil penyetelan **Optuna TPE (`15` trials)** di dalam `5-Fold CV` data latih (`C = 15,2811`, `gamma = 0,007791`, `class_weight = 'balanced'`), dilatih pada `1.229` sampel seimbang dan dijalankan **identik** pada Tahap 4, Tahap 5, serta server web FastAPI (`6-deploy/app.py`, **Port `8054`**).
* **Hasil Evaluasi Riil Terverifikasi:**
  * **Testing Set Murni (`N = 288`):** **`Accuracy (Top-1) = 80,21%`** (`231 / 288`), **Macro UAR = `80,11%`**, **Macro F1 = `79,66%`**, **Macro ROC-AUC = `97,41%`**.
  * **Top-2 / Top-3 Diagnostic Accuracy:** **`93,06%`** / **`95,49%`** *(Kuadran Russell: **`86,11%`**)*.
  * **5-Fold Stratified Cross-Validation (`N = 1.440`):** **`Akurasi Rata-rata = 82,43%`** (`1.187 / 1.440`), **Macro UAR = `82,23%`**, **Macro F1 = `81,89%`**.
  * **Deployment FastAPI (Port `8054`):** Inferensi model rata-rata **`0,823 ms`**, total pipeline end-to-end **`~59 ms`** per rekaman audio.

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
│   ├── 3-tutupan_lahan/                               # Tugas UTS: Tutupan Lahan Sentinel-2 + Docker Streamlit GIS (Port 8061)
│   │   └── 6-deployment/                              # Layanan Streamlit + Leaflet, Dockerfile, & docker-compose.yml (Port 8061)
│   ├── 4-pengolahan_suara/                            # Tugas 4: Speech Emotion Recognition (RAVDESS)
│   │   ├── 1-business_understading/
│   │   │   ├── 1-business.ipynb                       # Notebook pemahaman bisnis, pemetaan tahapan & berkas, serta model final
│   │   │   └── ser_pipeline_flowchart.svg             # Diagram alir vektor arsitektur CRISP-DM SER
│   │   ├── 2-data_understanding/
│   │   │   ├── 1-data_understanding.ipynb             # Notebook audit sinyal, distribusi kelas, & EDA akustik
│   │   │   ├── ravdess_data_understanding_catalog.csv # Katalog metadata & fitur dasar 1.440 file audio
│   │   │   ├── dataset/                               # [Diabaikan di Git] 1.440 file .wav RAVDESS
│   │   │   └── images/                                # Visualisasi waveform, spectrogram, MFCC, & boxplot
│   │   ├── 3-data_preparation/
│   │   │   ├── 1-data_preparation.ipynb               # Notebook pembersihan sinyal, split 80:20, augmentasi AWGN Neutral, & 850 fitur CMVN
│   │   │   ├── data/                                  # Manifest data seimbang (1.229 train) & ravdess_prepared_features_and_scaler.npz
│   │   │   └── images/                                # Visualisasi pembersihan sinyal, class balancing, & RobustScaler
│   │   ├── 4-modelling/
│   │   │   ├── 1-modeling.ipynb                       # Notebook optimasi Optuna TPE (15 trials) & pelatihan SVC RBF final
│   │   │   ├── models/                                # master_svm_model.joblib, svm_5fold_cv_results.csv, & log Optuna
│   │   │   └── images/                                # Grafik Optuna TPE & kurva generalisasi C
│   │   ├── 5-evaluation/
│   │   │   ├── 1-evaluation.ipynb                     # Notebook evaluasi metrik per-kelas, WAR/UAR, Top-2/3, ROC-AUC, & keadilan gender
│   │   │   ├── results/                               # Tabel CSV hasil evaluasi Test Set & 5-Fold CV
│   │   │   └── images/                                # Confusion matrix 8x8, kurva ROC/PR, & analisis sub-kelompok
│   │   └── 6-deploy/
│   │       ├── 1-deployment.ipynb                     # Notebook verifikasi model deployment tunggal & kontrak REST API
│   │       ├── audio_features.py                      # Modul ekstraksi fitur terpadu (dipakai bersama Tahap 3 & Tahap 6)
│   │       ├── app.py                                 # Layanan Mikro REST API & Web Dashboard FastAPI (Port 8054)
│   │       ├── Dockerfile & docker-compose.yml        # Kontainerisasi layanan deployment Port 8054
│   │       ├── uji_deploy/                            # 32 audio demo terpisah dalam 8 folder emosi diskrit
│   │       ├── requirements.txt                       # Dependensi paket deployment
│   │       └── models/                                # master_svm_model.joblib, scaler/npz, katalog CSV, & log uji 288 sampel
│   └── 5-klasifikasi_citra/                           # Tugas 5: Klasifikasi Penataan Alas Kaki (Rapi & Tidak Rapi)
│       ├── 1-business_understanding/
│       │   └── 1-business.ipynb                       # Notebook tujuan bisnis, kriteria sukses, & arsitektur Rapiin
│       ├── 2-data_understanding/ ... 5-evaluation/    # Notebook CRISP-DM klasifikasi citra MobileNetV2 & SVM
│       └── 6-deployment/                              # Layanan Rapiin Web UI & Modul IoT ESP32-CAM (Port 8068)
│           ├── 1-deployment.ipynb                     # Notebook dokumentasi arsitektur deployment Web & IoT
│           ├── ui_rapiin.py                           # Antarmuka Web Desktop & Mobile (ESP32-CAM / Kamera Perangkat)
│           ├── app.py                                 # Backend FastAPI Rapiin + HTTPS (--https)
│           ├── Dockerfile & docker-compose.yml        # Kontainerisasi layanan IoT & Web UI Port 8068
│           └── modul_iot/                             # Firmware ESP32-CAM & backend FastAPI IoT (app_esp32.py)
├── .gitignore                                         # Pengecualian dataset mentah, venv, .ssl_cert, deploy-repos, cache
├── myst.yml                                           # Konfigurasi daftar isi (TOC) buku web MyST Markdown
├── requirements.txt                                   # Daftar pustaka Python utama
└── README.md                                          # Dokumentasi utama repositori
```

> **Catatan Dataset & Keamanan pada Git (`.gitignore`):**
> Folder dataset mentah (`.wav` RAVDESS, gambar mentah ukuran besar), sertifikat SSL lokal (`.ssl_cert/`, `rapiin_ssl/`, `*.crt`), folder staging `deploy-repos/`, tangkapan kamera IoT (`6-deployment/modul_iot/captures/`), serta lingkungan virtual (`venv/`) dikecualikan di dalam `.gitignore` agar repositori tetap ringan dan aman saat di-*push* ke GitHub. Artefak model ringkas untuk runtime tetap disertakan agar layanan Docker pada port `8061`, `8054`, dan `8068` langsung siap dijalankan.

---

## Cara Menjalankan Proyek

### 1. Persiapan Lingkungan Virtual (*Virtual Environment*)

```powershell
# Buat atau aktifkan virtual environment
.\venv\Scripts\activate

# Instal dependensi yang diperlukan
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Menjalankan 3 Layanan Utama di Laptop (Lokal / Docker Desktop)

Pastikan **Docker Desktop** sudah menyala, lalu jalankan layanan yang diinginkan:

```powershell
# A. Tutupan Lahan Sentinel-2 (Streamlit GIS — Port 8061)
docker compose -f "src/3-tutupan_lahan/6-deployment/docker-compose.yml" up -d --build

# B. Pengolahan Suara / SER (FastAPI — Port 8054)
docker compose -f "src/4-pengolahan_suara/6-deploy/docker-compose.yml" up -d --build

# C. Klasifikasi Penataan Alas Kaki & Modul IoT Rapiin (FastAPI — Port 8068)
docker compose -f "src/5-klasifikasi_citra/6-deployment/docker-compose.yml" up -d --build
```

*(Tugas 1 & 2 juga memiliki kontainer Docker masing-masing pada Port `8017` dan `8018` di `src/1-kualitas_udara/7-deployment/` serta `src/2-klasifikasi_lahan/6-deployment/`.)*

Alamat akses lokal:
* **Tutupan Lahan:** `http://localhost:8061/`
* **Pengolahan Suara:** `http://localhost:8054/` *(Swagger UI: `/docs`, Health: `/health`, Prediksi: `POST /api/v1/predict`)*
* **Klasifikasi Alas Kaki (`Rapiin`):** `http://localhost:8068/` *(Swagger UI: `/docs`, Health: `/health`; aktifkan `RAPIIN_HTTPS=1` di `docker-compose.yml` atau jalankan `.\venv\Scripts\python.exe "src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py" --https` bila ingin kamera HP langsung lewat HTTPS)*

---

### 3. Menjalankan di Server Produksi (VPS / Cloud — Hemat Storage)

Untuk menghemat *storage* server bersama, server **tidak perlu** meng-*clone* repo induk `proyek_sain_data` (yang memuat dataset, notebook, dan laporan). Cukup *clone* **3 repository deployment terpisah** (`~65 MB` total file kode + model).

#### Prasyarat Server
* Terpasang **Git**, **Docker**, dan **Docker Compose** (`docker compose version`).
* Buka port inbound firewall/security group untuk TCP **`8061`**, **`8054`**, dan **`8068`**.

#### Langkah Clone & Jalankan Container di Server
```bash
# 1. Buat direktori kerja di server dan clone ke-3 repo deploy
mkdir -p ~/apps && cd ~/apps
git clone https://github.com/IlhamInsight/klasifikasi-tutupan-lahan.git
git clone https://github.com/IlhamInsight/klasifikasi-suara.git
git clone https://github.com/IlhamInsight/klasifikasi-penataan-alas-kaki.git

# 2. Build & jalankan masing-masing layanan di background (-d)
docker compose -f ~/apps/klasifikasi-tutupan-lahan/docker-compose.yml up -d --build
docker compose -f ~/apps/klasifikasi-suara/docker-compose.yml up -d --build
docker compose -f ~/apps/klasifikasi-penataan-alas-kaki/docker-compose.yml up -d --build

# 3. Verifikasi container sudah berjalan & sehat
docker ps
```

Akses melalui browser menggunakan IP server:
* **Tutupan Lahan:** `http://<IP_SERVER>:8061/`
* **Pengolahan Suara:** `http://<IP_SERVER>:8054/`
* **Rapiin (Klasifikasi Alas Kaki):** `http://<IP_SERVER>:8068/` *(Catatan: akses mikrofon browser di `8054` dan kamera HP di `8068` via IP publik membutuhkan HTTPS/reverse proxy seperti Nginx/Caddy atau `RAPIIN_HTTPS=1`.)*

Perintah perawatan harian di server:
```bash
# Melihat log layanan tertentu (misal dari dalam folder repo deploy)
docker compose logs -f

# Menghentikan layanan
docker compose down
```

---

### 4. Cara Memperbarui Kode (Alur Laptop → GitHub → Server)

Setiap kali Anda mengubah kode aplikasi deployment di workspace laptop (`src/3-tutupan_lahan/6-deployment`, `src/4-pengolahan_suara/6-deploy`, atau `src/5-klasifikasi_citra/6-deployment`):

#### Langkah A — Push Perubahan ke Repo Induk (Di Laptop)
```powershell
git add .
git commit -m "Deskripsi pembaruan kode"
git push
```

#### Langkah B — Sinkronkan & Push ke 3 Repo Deploy GitHub (Di Laptop)
```powershell
powershell -ExecutionPolicy Bypass -File "scripts\sync_deploy_repos.ps1" -Push -CommitMessage "Update deployment terbaru"
```
Skrip [`scripts/sync_deploy_repos.ps1`](scripts/sync_deploy_repos.ps1) otomatis menyaring file sampah/notebook, menyalin aset bersih ke `..\deploy-repos\`, lalu meng-*commit* dan mem-*push* perubahan ke GitHub masing-masing repo deploy.

#### Langkah C — Tarik Update & Rebuild di Server
Masuk ke server (SSH), lalu masuk **hanya** ke folder repo yang berubah:
```bash
cd ~/apps/klasifikasi-suara   # ganti sesuai repo yang diperbarui
git pull
docker compose up -d --build
```

---

### 5. Menjalankan Dokumentasi Buku Interaktif MyST Markdown

```powershell
npx mystmd start
```

