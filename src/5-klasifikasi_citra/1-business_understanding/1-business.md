# 1. Business Understanding: Klasifikasi Citra Kerapian Sandal & Sepatu

**Metodologi:** *Cross-Industry Standard Process for Data Mining* (**CRISP-DM**)

---
### 1. Latar Belakang & Konteks Permasalahan Bisnis

Penataan alas kaki (sandal dan sepatu) yang tertib penting pada ruang bersama seperti tempat ibadah (masjid atau musholla), ruang kelas, perkantoran, dan klinik agar arus jalan tetap aman, bersih, dan rapi. Pemeriksaan visual secara manual oleh petugas memiliki kendala keterlambatan deteksi saat jam ramai, pemborosan tenaga patroli rutin, serta penilaian kerapian yang subjektif.

Melalui pendekatan **Hybrid Computer Vision** dan **Machine Learning**, sistem dapat menilai foto area alas kaki secara otomatis, objektif, dan cepat menjadi dua kategori:

* **Kelas 1 (Rapi):** Alas kaki tertata sejajar, berpasangan teratur, atau tersusun di dalam rak.
* **Kelas 0 (Berantakan):** Alas kaki berserakan di lantai, posisi saling bersilangan, atau bertumpuk acak.

---
### 2. Ringkasan Alur Proses dari Pengambilan Data hingga Deployment

Seluruh proses disusun mandiri di dalam notebook `.ipynb` dari eksplorasi awal hingga layanan web dan kamera IoT:

| Tahap | Notebook / Modul | Ringkasan Proses yang Dilakukan |
| :--- | :--- | :--- |
| **1. Business Understanding** | `1-business_understanding/` | Merumuskan dua kelas target, sasaran evaluasi (**Macro-F1 >= 83%**, **ROC-AUC** tinggi, kontrol *overfitting* lintas lokasi), serta desain alur pengolahan. |
| **2. Data Understanding** | `2-data_understanding/1-data_understanding.ipynb` | Mengaudit **153 berkas foto** dari 7 kelompok pengambilan (`2-data_understanding/data/`), menerapkan **4 koreksi label** terverifikasi, mengecek resolusi pasca-koreksi EXIF, dan mengekspor tabel warna klasik awal (`fitur_warna_klasik.csv`). |
| **3. Data Preparation** | `3-data_preparation/1-data_preparation.ipynb` | Menghapus **3 duplikat identik (SHA-256)** sehingga tersisa **150 citra unik**, mengekstrak **3.791 fitur hibrida** (79 fitur klasik zona lantai dan sudut kamera + 3.712 fitur *frozen CNN* `MobileNetV3-Small` & `EfficientNet-B0` dua sudut pandang), membuat pasangan cermin horizontal (*Horizontal Flip*), serta memisahkan **Kelompok 2 (30 citra)** secara penuh sebagai *Unseen Test Set*. |
| **4. Modeling & Optimasi** | `4-modeling/1-modeling.ipynb` | Menyeimbangkan pengaruh kelas latih (66 Berantakan : 54 Rapi) melalui augmentasi *Horizontal Flip* (**240 sampel**) serta penetapan `priors=[0.5, 0.5]`, melatih **1 model final tunggal** yaitu **Principal Component Analysis + Linear Discriminant Analysis** di atas `ColumnTransformer` dua blok, dan mengoptimasi hiperparameter `shrinkage` pada validasi ganda **5-Fold StratifiedGroupKFold** (**93,35%**) & **6-Fold LeaveOneGroupOut** (**93,33%**). |
| **5. Evaluation** | `5-evaluation/1-evaluation.ipynb` | Menguji model final dengan **Mirror Test-Time Augmentation (TTA)** pada 30 citra baru **Kelompok 2**: meraih **Accuracy = 83,33%** (25 dari 30 tepat), **Macro-F1 = 83,31%**, **Weighted-F1 = 83,31%**, dan **ROC-AUC = 0,9378**. |
| **6. Deployment & Modul IoT** | `6-deployment/` & `7-modul_iot/` | Menyajikan layanan REST API **FastAPI** (`app.py`, Port 8016, Docker) dengan **Mirror TTA** serta jembatan kamera **ESP32-CAM** (`app_esp32.py`, Port 8017) untuk pemantauan langsung. |

---
### 3. Alasan Pendekatan Hibrida, Penyeimbang Data, & Kontrol Overfitting

1. **Mengapa Tidak Memakai CNN yang Dilatih Penuh (*End-to-End Fine-Tuning*)?**
   Dengan **150 citra unik**, jaringan saraf yang dilatih ulang mudah menghafal motif keramik atau warna pintu lokasi tertentu. Oleh karena itu, ekstraktor `MobileNetV3-Small` dan `EfficientNet-B0` dibekukan **100%** (nol bobot dilatih ulang), lalu digabungkan dengan **79 fitur fisik klasik** (morfologi *Top-Hat* zona lantai bawah, orientasi gradien, proyeksi Radon, spektrum 2D FFT, Gabor, dan Wavelet `db2`).
2. **Penyetaraan Skala Dua Blok (`ColumnTransformer`):**
   * **79 Fitur Klasik** distandarkan dengan `PowerTransformer(method='yeo-johnson')` + `Normalizer('l2')` berbobot blok **0,35**.
   * **3.712 Fitur CNN Beku** distandarkan dengan `StandardScaler()` + `Normalizer('l2')` berbobot blok **0,65**.
3. **Penyeimbang Data (`priors=[0.5, 0.5]` & Augmentasi Horizontal Flip):**
   Himpunan pengembangan terdiri atas **66 citra Berantakan (55%)** dan **54 citra Rapi (45%)**. Penyeimbangan dilakukan tanpa sintesis fitur SMOTE, melainkan menggandakan seluruh sampel latih dengan cerminan horizontal (*Horizontal Flip* -> **240 sampel**) serta menetapkan bobot prior seimbang `priors=[0.5, 0.5]` pada **Linear Discriminant Analysis** agar kedua kelas memiliki peluang awal seimbang **50% : 50%**.
4. **Satu Model Final Terbaik + Optimasi `shrinkage`:**
   Notebook pemodelan langsung memfokuskan pelatihan dan optimasi hiperparameter `shrinkage` pada **Principal Component Analysis + Linear Discriminant Analysis** (`solver='lsqr'`), menghasilkan **`shrinkage = 0.50`** dengan kesenjangan latih-validasi terjaga rendah (**Train-Val Gap = 6,65%**).

---
### 4. Arsitektur Deployment & Integrasi IoT ESP32-CAM

* **Microservice Web API (`6-deployment/app.py`, Port 8016):** Menerima unggahan foto (JPEG/PNG) lewat `POST /api/v1/predict`, mengoreksi orientasi EXIF, mengekstrak **3.791 fitur** pada citra asli dan cerminannya (**Mirror TTA**), melakukan penskalaan `scaler.joblib`, lalu memprediksi status kerapian dan keyakinannya menggunakan `best_model.joblib` dalam waktu sekitar 1–1,5 detik pada CPU standar.
* **Modul Kamera IoT (`7-modul_iot/app_esp32.py`, Port 8017):** Menghubungkan kamera **ESP32-CAM** (`shoesense-cam.local`) dengan API prediksi kerapian alas kaki untuk pemantauan langsung dari lapangan.