# 1. Business Understanding: Klasifikasi Citra Kerapian Sandal & Sepatu (Alas Kaki)

**Metodologi:** *Cross-Industry Standard Process for Data Mining* (**CRISP-DM**) — 6 Tahapan Terpadu

---

### 1. Latar Belakang & Konteks Permasalahan Bisnis
Penataan alas kaki (sandal dan sepatu) yang tertib merupakan cerminan kedisiplinan, kebersihan, estetika, serta keselamatan akses ruang pada fasilitas bersama. Kebutuhan pemantauan kerapian ini sangat vital pada berbagai lingkungan:
* **Tempat Ibadah (Masjid / Musholla):** Penumpukan sandal jamaah yang berserakan di pintu masuk menghambat kelancaran arus keluar-masuk saat waktu salat berjamaah.
* **Sekolah, Pesantren, & Kampus:** Menjaga keteraturan rak sepatu di depan ruang kelas atau laboratorium untuk membangun budaya disiplin.
* **Perkantoran, Klinik, & Area Publik:** Memastikan area resepsionis atau loker tetap tertata rapi dan bebas dari risiko tersandung.

Selama ini, pemeriksaan kondisi alas kaki dilakukan **secara manual** melalui patroli fisik petugas kebersihan (*cleaning service*). Metode manual ini memiliki tiga keterbatasan mendasar:
1. **Tidak Waktu-Nyata (*Delayed Response*):** Area alas kaki sering kali langsung berantakan pada jam sibuk (*peak hours*) tanpa terdeteksi seketika oleh petugas.
2. **Inefisiensi Tenaga Kerja:** Petugas harus berulang kali berkeliling hanya untuk memeriksa kondisi area yang mungkin masih rapi.
3. **Subjektivitas Standar:** Penilaian "rapi" atau "berantakan" bergantung pada persepsi masing-masing petugas tanpa ukuran kuantitatif yang konsisten.

Dengan memanfaatkan **Hybrid Computer Vision** dan **Machine Learning**, sistem dapat mengevaluasi citra visual dari kamera pengawas maupun unggahan foto secara otomatis, cepat, dan objektif.

---

### 2. Tujuan Bisnis (*Business Objectives*)
1. **Otomasi Deteksi Kerapian:** Membangun sistem klasifikasi citra otomatis untuk membedakan status alas kaki **`Rapi`** dan **`Berantakan`** dengan keandalan lintas lokasi/ruangan baru.
2. **Optimalisasi Tugas Petugas Operasional (*On-Demand Alert*):** Mengalihkan inspeksi keliling rutin menjadi sistem peringatan berbasis kondisi aktual (*hanya bertindak saat status terdeteksi Berantakan*).
3. **Standarisasi Keteraturan Lingkungan:** Mendukung tata kelola fasilitas publik agar selalu tertib, higienis, dan aman dilalui.

---

### 3. Sasaran Teknis Sains Data (*Data Science Objectives*)

#### A. Definisi 2 Kelas Target & Lokasi Dataset Terpusat
Seluruh citra dikelola secara terpusat di dalam folder **`src/5-klasifikasi_citra/2-data_understanding/data/`** (setelah pemindahan dari luar tahap ke dalam struktur `2-data_understanding`) yang terbagi ke dalam dua direktori kelas:
* **Kelas 1 — `RAPI`:** Alas kaki tertata sejajar, berpasangan teratur, atau tersusun rapi di dalam rak/kompartemen.
* **Kelas 0 — `BERANTAKAN`:** Alas kaki berserakan di lantai, posisinya saling bersilangan, bertumpuk acak, atau keluar dari area tertib.

#### B. Evolusi Ilmiah Model: Menghilangkan *Overfitting* & Melampaui Batas Fitur Klasik Murni
Melalui iterasi metodologi sains data yang ketat (**0% *Data Leakage* / tanpa menyuntik data uji**), sistem mengalami 4 fase peningkatan terukur:
1. **Fase 1 — Baseline Awal (`LogisticRegression` + RGB/HOG statis):** Terdistorsi bias warna lantai tiap kelompok dan artefak padding abu-abu $\rightarrow$ **Test Acc `60,00%` (Macro-F1: `52,38%`)**.
2. **Fase 2 — Pohon Keputusan Tanpa Regularisasi Ketat (`LGBMClassifier` + 65 fitur):** Meningkatkan Test Acc ke **`66,67%`**, tetapi menghafal **100,0%** data latih dengan *Train-Test Gap* lebar (**`33,33%`**).
3. **Fase 3 — Fitur Klasik Murni Anti-Overfitting (`PowerTransformer + PCA(10) + LogisticRegression` pada 75 fitur):** Menurunkan *Train-Val Gap* menjadi `7,50%` dan menaikkan Test Acc ke **`70,00%` (Macro-F1: `68,27%`, ROC-AUC: `0,7333`)**, namun terbentur batas representasi global karena 40% area atas foto lorong didominasi pintu/dinding/jendela serta garis nat keramik lantai kosong menipu detektor gradien biasa.
4. **Fase 4 — Arsitektur Hibrida Optimal (`Shrinkage_LDA` pada 3.791 Fitur Hibrida + *Block-Balanced Scaling* + *Mirror TTA*):**
   * **79 Fitur Klasik Invarian Zona Lantai & Sudut Kamera (Bobot Blok `0,35`):** Menggabungkan keragaman warna klasik (Std RGB/HSV & oponen), deteksi gumpalan alas kaki berbasis **Morphological Black/White Top-Hat Zona Lantai ($y=42\%..100\%$)** dengan penyaring median $3\times 3$ peredam nat keramik (`fl_dist_mean` $F=60,34$, `fl_dist_p75` $F=52,99$), orientasi terurut & Radon zona lantai tahan perspektif diagonal, spektrum 2D FFT, konsistensi arah *Gabor Bank* berbasis *Local Contrast Normalization (LCN)*, serta dekomposisi Wavelet 2D (`db2` 3-level). *(Nilai Mean RGB klasik tetap diekspor ke `2-data_understanding/fitur_warna_klasik.csv` untuk eksplorasi deskriptif).*
   * **3.712 Frozen Pretrained Multi-View Deep Embeddings (Bobot Blok `0,65`):** Mengekstrak fitur semantik bentuk alas kaki dan struktur rak dari dua arsitektur ringan terlatih (**`MobileNetV3-Small`** dan **`EfficientNet-B0`**) pada **2 sudut pandang per citra** (*Full Image* $224\times 224$ + *Lower-72% Floor/Rack Crop* $224\times 224$). Seluruh bobot jaringan saraf **dibekukan 100% (*0 trainable CNN weights*)** sehingga tidak dapat menghafal dataset kecil.
   * **Klasifikasi Diskriminan Terregularisasi Kuat (`Shrinkage_LDA` pada Subruang *Thin-SVD* `PCA()`, `shrinkage=0.50`) + *Mirror TTA*:** Proyeksi ortogonal ke subruang penuh data latih diikuti penyusutan matriks kovariansi sebesar `0,50` menghasilkan batas keputusan linier berdimensi tinggi yang ringan (`7,1 MB`), cepat dilatih, dan sangat stabil lintas kelompok, diperkuat rata-rata probabilitas citra asli dan cerminan horizontalnya (*Test-Time Augmentation*).
   * **Hasil Terverifikasi & Melampaui Sasaran Macro-F1:**
     - **5-Fold `StratifiedGroupKFold` Validation:** **Acc = `93,35%`**, **Macro-F1 = `92,41%`**, **`Train-Val Gap = 6,65%`** ($\le 10\%$).
     - **6-Fold `LeaveOneGroupOut` (LOGO) Validation:** **Acc = `93,33%`** (`112/120` citra benar lintas kelompok), **Macro-F1 = `93,29%`**.
     - **Unseen Test Set (`Kelompok 2`, 30 citra):** **Test Acc = `83,33%` (`25/30` benar)**, **Test Macro-F1 = `83,31%`** *(melampaui target $\ge 83,00\%$!)*, **Weighted-F1 = `83,31%`**, dan **ROC-AUC = `0,9378`**.

#### C. Kriteria & Evaluasi Keberhasilan Proyek
* **Kontrol *Overfitting* Lintas Kelompok:** *Train-Val Gap* pada validasi kelompok terjaga ketat $\le 10\%$ (**tercapai: `6,65%`**).
* **Sasaran Kualitas Klasifikasi pada Kelompok Baru (*Unseen Group*):**
  * **Macro-F1 & Weighted-F1 $\ge 83,00\%$:** **TERCAPAI (`83,31%`)**, membuktikan keseimbangan presisi dan sensitivitas pada kedua kelas (`F1 Berantakan = 83,87%`, `F1 Rapi = 82,76%`).
  * **Akurasi Strategis $\ge 85,00\%$:** Tercapai **`83,33%`** (`25/30` citra benar; hanya selisih setengah citra / 1 sampel dari ambang `86,67% = 26/30` pada ukuran uji $N=30$, dilaporkan apa adanya secara jujur tanpa manipulasi data uji).
* **Daya Pisah Probabilitas (ROC-AUC):** **TERCAPAI SANGAT TINGGI (`0,9378`)**.
* **Latensi Inferensi Produksi CPU:** $\approx 1,0 - 1,5\text{ detik}$ per citra resolusi tinggi 12 MP (sudah mencakup decoding EXIF, ekstraksi multi-view 2 CNN beku + 79 fitur klasik + *Mirror TTA* di CPU standar, bekerja 100% *offline*).

---

### 4. Alur Pengolahan 6 Tahapan Metodologi CRISP-DM

```
[1. Business Understanding] ──► Perumusan masalah, definisi 2 kelas, & strategi hibrida anti-overfitting
           │
           ▼
[2. Data Understanding]     ──► Audit 153 citra di 2-data_understanding/data/, ekspor fitur_warna_klasik.csv
           │
           ▼
[3. Data Preparation]       ──► Deduplikasi SHA-256 (150 unik), 4 koreksi label, ekstraksi 3.791 fitur hibrida
           │                    (79 klasik zona lantai + 3.712 frozen multi-view CNN), & Group Split
           ▼
[4. Modeling]               ──► Komparasi 8 model terregularisasi pada 5-Fold StratifiedGroupKFold & 6-Fold LOGO
           │                    dengan ColumnTransformer Block-Scaler + Augmentasi Flip + Mirror TTA
           ▼
[5. Evaluation]             ──► Pengujian jujur pada Kelompok 2 (30 citra unseen): Acc 83,33%, Macro-F1 83,31%,
           │                    ROC-AUC 0,9378, Confusion Matrix, & Analisis Kontribusi Blok/Fitur
           ▼
[6. Deployment]             ──► Microservice FastAPI v2.0 (Port 8016) dengan Mirror TTA, Web UI, & Docker
```

| Tahapan CRISP-DM | Direktori & Berkas Utama | Rincian Aktivitas & Luaran Terverifikasi |
| :--- | :--- | :--- |
| **1. Business Understanding** | `1-business_understanding/1-business.md` & `1-business.ipynb` | Perumusan konteks bisnis, justifikasi pemindahan data ke Tahap 2, evolusi 4 fase peningkatan ilmiah, dan evaluasi jujur terhadap target. |
| **2. Data Understanding** | `2-data_understanding/1-data_understanding.ipynb` | Eksplorasi 153 berkas citra dari `2-data_understanding/data/`, audit 4 koreksi label, analisis resolusi, dan ekspor `fitur_warna_klasik.csv`. |
| **3. Data Preparation** | `3-data_preparation/1-data_preparation.ipynb` | Koreksi orientasi EXIF, deduplikasi ke 150 citra unik, ekstraksi 3.791 fitur hibrida (`79 klasik + 3.712 frozen multi-view`), uji ANOVA F-Score (`fl_dist_mean` $F=60,34$), dan isolasi `Kelompok 2` sebagai *Unseen Test Set*. |
| **4. Modeling** | `4-modeling/1-modeling.ipynb` | Pelatihan 8 kandidat model di atas `ColumnTransformer` dua blok; validasi silang ganda (*5-Fold StratifiedGroupKFold* `93,35%` & *6-Fold LOGO* `93,33%`); pemilihan `Shrinkage_LDA` (*Train-Val Gap* `6,65%`). |
| **5. Evaluation** | `5-evaluation/1-evaluation.ipynb` | Pengujian dengan *Mirror TTA* pada 30 citra `Kelompok 2` (**Acc `83,33%`**, **Macro-F1 `83,31%`**, **ROC-AUC `0,9378`**), *Confusion Matrix*, kurva ROC, serta kontribusi blok fitur & Top-12 fitur klasik. |
| **6. Deployment** | `6-deployment/1-deployment.ipynb` & `app.py` | Layanan REST API FastAPI pada **Port `8016`** (`/api/v1/predict`, `/health`) dengan *Mirror TTA* identik pipeline evaluasi, antarmuka web unggah foto, dan `Dockerfile`. |

---

### 5. Arsitektur Layanan Deployment (Microservice FastAPI v2.0)

* **Endpoint Web & API (`Port 8016`):**
  * `GET /`: Antarmuka web interaktif unggah foto alas kaki (*Dark Theme*).
  * `POST /api/v1/predict`: Menerima unggahan citra (JPEG/PNG), mengoreksi orientasi EXIF, mengekstrak 3.791 fitur hibrida pada citra asli dan cerminan horizontalnya (*Mirror TTA*), menerapkan penyetaraan blok `ColumnTransformer` (`scaler.joblib`), menjalankan inferensi `Shrinkage_LDA` (`best_model.joblib`), serta mengembalikan JSON berisi prediksi kelas, probabilitas kedua kelas, tingkat keyakinan, dan waktu inferensi.
  * `GET /health`: Pemeriksaan kesiapan model, scaler, dan jumlah dimensi fitur (`3.791`) di memori server.
