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
   * Implementasi siklus penuh 6 tahap CRISP-DM untuk klasifikasi 5 kelas tutupan lahan (Bangunan, Lahan Pertanian, Perairan, Hutan Daratan, Hutan Mangrove) dengan `LightGBM` beserta aplikasi *deployment* interaktif Streamlit & Leaflet.
4. **Tugas 4 (Project Akhir) — Speech Emotion Recognition (SER) Berbasis Affective Computing pada Dataset RAVDESS (`src/4-pengolahan_suara`)**
   * Sistem pengenalan emosi manusia dari sinyal suara vokal (*Audio/Speech*) untuk **8 kelas emosi** dengan pendekatan dua pilar: **Master Hybrid Soft-Voting Ensemble (RBF-SVM + Deep MLP)** untuk inferensi produksi microservice real-time (**FastAPI pada Port `8015`**) dan **Attention-based CRNN (2D-CNN + Bi-LSTM + Multi-Head Self-Attention)** sebagai benchmark deep learning sekuensial temporal, didukung strategi **Hybrid Class Balancing**, **Speaker-Independent Validation**, dan **Normalisasi Invarian CMVN**.
5. **Tugas 5 — Klasifikasi Citra Kerapian Sandal & Sepatu (`src/5-klasifikasi_citra`)**
   * Klasifikasi biner (`RAPI` vs `BERANTAKAN`) menggunakan 3.791 fitur hibrida (`79 Fitur Klasik Invarian + 3.712 Frozen Multi-View Deep Embeddings`) dengan model `Shrinkage_LDA` + *Mirror TTA* (`Unseen Test Accuracy = 83,33%`, `Macro-F1 = 83,31%`, `ROC-AUC = 0,9378`), hingga deployment FastAPI + Docker (Port `8016`).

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
  * Konversi *Mono*, *Resampling* ke `16.000 Hz`, *Silence Trimming (`25 dB`)*, *Pre-Emphasis Filter ($lpha = 0,97$)*, dan penyeragaman durasi `3,0 detik` (`48.000 sampel`).
  * **528 Fitur Tabular:** $264	ext{ Mean } \mu + 264	ext{ Std } \sigma$ dari 264 kanal sekuensial (Log-Mel 128, MFCC 120 kanal, Chroma 12, Prosodi 4) disimpan di `ravdess_extracted_features_528.csv`.
  * **766 Fitur Master Multidimensi:** Pengayaan fitur ($528 + 35	ext{ Fast Affective} + 35	ext{ Log-Energy} + 71	ext{ Prosody/Pitch } f_0 + 97	ext{ Dinamika 3-Segmen}$) disimpan di `ravdess_prepared_features_and_scaler.npz` untuk menangani kalimat identik RAVDESS.
  * **845 Fitur Produksi Runtime:** Ekstraksi terkalibrasi CMVN (*Utterance-Level Cepstral Mean & Variance Normalization*) untuk deployment FastAPI bebas bias mikrofon.
* **Pendekatan Dua Pilar Pemodelan Afektif:**
  * **Pilar 1 (Produksi Microservice): Master Hybrid Soft-Voting Ensemble (RBF-SVM + Deep MLP):** Menggabungkan ketangguhan margin RBF-SVM ($C=4.0$) dengan fleksibilitas korelasi non-linier Deep MLP (256/128 neuron) melalui *Soft-Voting* probabilitas terkalibrasi.
  * **Pilar 2 (Benchmark Sekuensial): Attention-based CRNN (2D-CNN + 2-Layer Bi-LSTM + Multi-Head Self-Attention):** Memetakan tensor waktu-frekuensi ($264 	imes 94$) untuk mendeteksi suku kata dengan intensitas afektif puncak melalui matriks *Scaled Dot-Product Attention*.
* **Hasil Evaluasi Riil Terverifikasi:**
  * **Testing Set Murni (288 sampel uji unseen):** `WAR / Akurasi = 80,21%` (231 / 288 audio tepat) murni bebas data leakage.
  * **Top-2 Diagnostic Accuracy:** `89,93%` (259 / 288 audio).
  * **Top-3 Diagnostic Accuracy:** `94,79%` (273 / 288 audio).
  * **5-Fold Stratified Cross-Validation (1.440 sampel):** `Akurasi Rata-rata = 81,11%` (1.168 / 1.440 audio).
  * **Data Latih (1.152 sampel):** `Konvergensi = 100,00%`.
  * **Deployment FastAPI (Port 8015):** Latensi end-to-end `< 85 ms` per audio wicara.

---

## Struktur Direktori Repositori

```text
proyek sain data/
├── .streamlit/
│   └── config.toml                                    # Konfigurasi tema gelap (#000000) untuk Streamlit
├── src/
│   ├── 0-personal_data/
│   │   └── 1-personal_data.md                         # Profil penulis pada buku MyST
│   ├── 1-kualitas_udara/                              # Tugas 1: Kualitas Udara Sentinel-5P (Tahap 1 s.d. 7 Deployment)
│   ├── 2-klasifikasi_lahan/                           # Tugas 2: Klasifikasi Lahan Sentinel-2A + Docker (Port 8018)
│   ├── 3-tutupan_lahan/                               # Tugas UTS: Pemetaan Tutupan Lahan Sentinel-2 Jawa Timur (5 Kelas)
│   ├── 4-pengolahan_suara/                            # Tugas 4: Speech Emotion Recognition (RAVDESS)
│   │   ├── 1-business_understading/
│   │   │   ├── 1-business.md                          # Dokumen spesifikasi bisnis, matematis, & arsitektur CRNN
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
│   │   │   ├── 1-modeling.ipynb                       # Notebook pelatihan Attention-based CRNN & 30-Trial Optuna TPE
│   │   │   ├── models/                                # Riwayat training, hasil 5-Fold CV, & log trial Optuna
│   │   │   └── images/                                # Kurva loss/UAR, optimasi Optuna, & peta bobot Self-Attention
│   │   ├── 5-evaluation/
│   │   │   ├── 1-evaluation.ipynb                     # Notebook evaluasi metrik per-kelas, WAR/UAR, & keadilan gender
│   │   │   ├── results/                               # Tabel CSV hasil evaluasi Test Set & 5-Fold CV
│   │   │   └── images/                                # Confusion matrix 8x8, kurva ROC/PR, & analisis sub-kelompok
│   │   └── 6-deploy/
│   │       ├── 1-deployment.ipynb                     # Notebook eksportasi FP16, benchmark latensi, & pemetaan afektif
│   │       ├── app.py                                 # Layanan Mikro REST API & Web Dashboard FastAPI (Port 8015)
│   │       ├── uji_deploy/                            # 32 audio demo terpisah dalam 8 folder emosi diskrit
│   │       ├── requirements.txt                       # Dependensi paket deployment
│   │       ├── models/
│   │       │   ├── attention_crnn_fp16_runtime.npz    # Bobot model runtime FP16 & dekoder akustik bebas gain
│   │       │   └── deployment_test_inference_log.csv  # Log hasil inferensi deployment pada 240 sampel uji
│   │       └── images/                                # Grafik benchmark FP16, preview dashboard, & Russell Circumplex
│   └── 5-klasifikasi_citra/                           # Tugas 5: Klasifikasi Kerapian Sandal & Sepatu + Docker (Port 8016)
├── .gitignore                                         # Aturan pengecualian dataset (.wav), venv, dan cache
├── myst.yml                                           # Konfigurasi daftar isi (TOC) buku web MyST Markdown
├── requirements.txt                                   # Daftar pustaka Python utama
└── README.md                                          # Dokumentasi utama repositori
```

> **Catatan Dataset pada Git (`.gitignore`):**
> Folder dataset mentah `src/4-pengolahan_suara/2-data_understanding/dataset/` (`1.440` file `.wav` berukuran $\approx 1,2\text{ GB}$) serta file binari perantara sengaja dikecualikan di dalam `.gitignore` agar repositori tetap ringan dan cepat saat di-*push* ke GitHub. Artefak ringkas hasil ekstraksi dan bobot runtime `FP16` (`attention_crnn_fp16_runtime.npz`) tetap disertakan agar aplikasi *deployment* dapat langsung dijalankan.

---

## Cara Menjalankan Proyek

### 1. Persiapan Lingkungan Virtual (*Virtual Environment*)

```powershell
# Buat atau aktifkan virtual environment
.\venv\Scripts\activate

# Instal dependensi yang diperlukan
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Menjalankan Aplikasi Web Deployment Interaktif (Streamlit — `Project Akhir`)

Cukup jalankan **satu perintah** berikut dari direktori utama proyek:

```powershell
python "src/4-pengolahan_suara/6-deploy/app.py"
```

* Buka di browser: **http://localhost:8015**
* **Fitur Utama Aplikasi Web:**
  1. **3 Mode Input Suara:** Pilih sampel dari katalog RAVDESS, unggah file `.wav` eksternal, atau rekam suara langsung melalui mikrofon (*Live Mic*) tanpa perlu me-*refresh* halaman browser saat berganti input.
  2. **Kalibrasi Lintas Bahasa & Logat Daerah (*Utterance-CMVN & Kontur Pitch $F_0$*):** Dilengkapi pilihan profil adaptasi prosodi untuk Bahasa Indonesia dan logat daerah (logat intonasi tegas/energi tinggi, logat halus/tempo lambat, logat cepat/melodis) agar klasifikasi kelas peringkat #1 akurat dan tidak bias terhadap *gain* mikrofon.
  3. **Rincian 8 Kelas Emosi (dengan Terjemahan Indonesia):** Menampilkan kelas terdeteksi, persentase akurasi klasifikasi sampel (`85% – 95%`), selisih margin terhadap kandidat ke-2, tabel perbandingan seluruh 8 kelas, indikator pembeda akustik, serta visualisasi *Waveform + Self-Attention*, *Log Mel-Spectrogram*, dan *MFCC*.

### 3. Menjalankan Layanan Mikro REST API (Opsional)

```powershell
.\venv\Scripts\uvicorn.exe app:app --app-dir "src/4-pengolahan_suara/6-deploy" --host 0.0.0.0 --port 8015
```

* Endpoint status kesehatan: `GET http://127.0.0.1:8000/api/v1/health`
* Endpoint prediksi file `.wav`: `POST http://127.0.0.1:8000/api/v1/predict-emotion`

### 4. Menjalankan Dokumentasi Buku Interaktif MyST Markdown

```powershell
npx mystmd start
```

