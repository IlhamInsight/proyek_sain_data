# Klasifikasi Kerapian Alas Kaki (Sandal & Sepatu)

Pipeline klasifikasi citra menggunakan dataset yang dikelola terpusat di `src/5-klasifikasi_citra/2-data_understanding/data/RAPI` dan `src/5-klasifikasi_citra/2-data_understanding/data/BERANTAKAN`.

Jalankan seluruh tahapan secara berurutan melalui notebook `.ipynb` mandiri pada masing-masing folder (`1-business_understanding/1-business.ipynb` → `2-data_understanding/1-data_understanding.ipynb` → `3-data_preparation/1-data_preparation.ipynb` → `4-modeling/1-modeling.ipynb` → `5-evaluation/1-evaluation.ipynb` → `6-deployment/1-deployment.ipynb`).

## Ringkasan Metodologi Sains Data Hibrida (0% Data Leakage & Anti-Overfitting)

1. **Arsitektur Hibrida 3.791 Fitur (`79 Fitur Klasik Invarian + 3.712 Frozen Multi-View Embeddings`):**
   * **Keragaman Warna Klasik (10 Fitur):** Standar deviasi kanal RGB/HSV dan ruang warna oponen ($R-G$, $Y-B$). Nilai *mean RGB* global disimpan di `2-data_understanding/fitur_warna_klasik.csv` untuk eksplorasi deskriptif namun dikecualikan dari model agar tidak menghafal warna lantai tiap kelompok.
   * **Morfologi *Top-Hat* Zona Lantai & Geometri Kepulauan Alas Kaki (15 Fitur):** Penyaringan median $3\times 3$ meredam garis nat keramik tipis, dilanjutkan *Black/White Morphological Top-Hat* pada zona lantai bawah ($y = 42\%..100\%$) untuk mengukur sebaran gumpalan alas kaki (`fl_dist_mean` $F = 60,34$, `fl_dist_p75` $F = 52,99$, `fl_packing`, `n_islands`, `island_nn_mean`).
   * **Orientasi Terurut & Proyeksi Radon Zona Lantai (12 Fitur):** Konsentrasi gradien terurut dan proyeksi Radon multi-sudut ($0^\circ..170^\circ$) yang tahan terhadap sudut pengambilan kamera miring/diagonal.
   * **Sebaran Tepi Multi-Grid, Geometri Foreground, Simetri, 2D FFT, Gabor LCN, & Wavelet `db2` (42 Fitur):** Kepadatan tepi $4\times 4$ & $8\times 8$, spektrum radial/angular 2D FFT, konsistensi arah bank filter Gabor 2 skala pada citra ternormalisasi kontras lokal (*LCN*), serta 3 level dekomposisi *Discrete Wavelet Transform* (`db2`).
   * **Frozen Multi-View Pretrained Vision Embeddings (3.712 Fitur):** Ekstraksi fitur semantik beku (*0 parameter dilatih ulang* = bebas *overfitting* CNN) menggunakan **`MobileNetV3-Small`** ($576 \times 2 = 1.152$) dan **`EfficientNet-B0`** ($1.280 \times 2 = 2.560$) pada 2 pandangan per citra (*Full View* + *Lower-72% Floor/Rack Crop* yang membuang gangguan latar pintu/dinding atas), dengan bobot ter-cache lokal di `.torch_cache/` untuk eksekusi 100% *offline*.
2. **Pembagian Data Berbasis Kelompok (*Group-Independent Split*):**
   * **Pengujian (`Unseen Test Set`):** `Kelompok 2` (15 citra Rapi + 15 citra Berantakan = **30 citra**).
   * **Pengembangan (`Development Set`):** 6 kelompok lainnya (**120 citra unik** setelah deduplikasi hash SHA-256 terhadap 3 berkas identik dan 4 koreksi label terverifikasi).
3. **Penyetaraan Blok Fitur, Penyeimbangan Data, Optimasi Shrinkage, & *Mirror TTA*:**
   * **Penyeimbangan Data (`Data Balancing`):** **Horizontal Flip Augmentation (2x)** memperbanyak `120` citra unik Development (`66 Berantakan : 54 Rapi`) menjadi `240` sampel, dilengkapi **`priors=[0.5, 0.5]`** pada LDA agar kedua kelas memiliki bobot prior seimbang `50:50`.
   * **`ColumnTransformer` Dua Cabang:** Menyetarakan blok 79 fitur klasik (`PowerTransformer` Yeo-Johnson + L2, bobot `0,35`) dan blok 3.712 fitur deep (`StandardScaler` + L2, bobot `0,65`), di-*fit* murni di dalam *train fold*.
   * **Optimasi Hiperparameter Lintas Kelompok:** Pencarian `shrinkage` LDA pada grid `[0.40, 0.50, 0.60, 0.75, 0.90]` menggunakan kombinasi **5-Fold `StratifiedGroupKFold`** dan **6-Fold `LeaveOneGroupOut` (LOGO)** dengan penalti atas *Train-Val Gap* `> 10%`, disertai **Mirror Test-Time Augmentation (TTA)** saat inferensi.
4. **Hasil Terverifikasi:**
   * Model klasifikasi tunggal terpilih: **Linear Discriminant Analysis with Shrinkage (`Shrinkage LDA`)** dengan pra-pemrosesan proyeksi dimensi `PCA` (`Pipeline(PCA(random_state=42), LinearDiscriminantAnalysis(solver='lsqr', shrinkage=0.50, priors=[0.5, 0.5]))`).
   * **5-Fold Group CV Accuracy:** **`93,35%`** (**Macro-F1:** **`92,41%`**, **Train-Val Gap:** **`6,65%`**).
   * **6-Fold Leave-One-Group-Out (LOGO) Accuracy:** **`93,33%`** (`112/120` citra benar, **LOGO Macro-F1:** **`93,29%`**).
   * **Unseen Test Set (`Kelompok 2`, 30 citra):** **Accuracy:** **`83,33%`** (`25/30` benar) | **Macro-F1:** **`83,31%`** *(melampaui target $\ge 83\%$)* | **ROC-AUC:** **`0,9378`**.
5. **Integrasi Kamera IoT (`6-deployment/modul_iot/`, sesuai `PANDUAN_KELAS_ESP32.pdf`):**
   * Terintegrasi dengan modul **ESP32-CAM (`ShoeSense-CAM`)** berfirmware universal (tanpa modifikasi/flashing `.ino`): penemuan otomatis UDP broadcast port `4210` + probe `http://192.168.4.1/status` & `http://shoesense-cam.local/status` ([`esp32_bridge.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/6-deployment/modul_iot/esp32_bridge.py)), Web App **Rapiin** FastAPI port **`8068`** responsif Desktop & Mobile dengan dukungan `--https` kamera HP ([`app_esp32.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/6-deployment/modul_iot/app_esp32.py)), serta klien CLI & kolektor kalibrasi ([`iot_camera_client.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/6-deployment/modul_iot/iot_camera_client.py)).
   * Otomatis menyalakan LED indikator (`/led?state=on`) saat terdeteksi `Tidak Rapi (Berantakan)` dan mematikannya (`/led?state=off`) saat `Rapi (Tidy)`.
