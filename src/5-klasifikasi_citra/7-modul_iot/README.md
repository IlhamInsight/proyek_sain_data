# Modul Kamera IoT ESP32-CAM (`ShoeSense-CAM`) — Klasifikasi Kerapian Sandal & Sepatu

Implementasi pada folder `7-modul_iot/` mengikuti seluruh ketentuan [**PANDUAN_KELAS_ESP32.pdf**](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/7-modul_iot/PANDUAN_KELAS_ESP32.pdf):
* **Tidak mengubah atau mem-flash ulang firmware ESP32-CAM** (berkas `.ino` tidak dibuat/digunakan).
* Menggunakan **ESP32-CAM Universal (`ShoeSense-CAM`, password `shoesense`, kamera OV3660 640×480)** melalui endpoint HTTP & UDP Discovery yang sudah tersedia di papan ESP32.

---

## Daftar Berkas di `7-modul_iot/`
1. **[`esp32_bridge.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/7-modul_iot/esp32_bridge.py)** — Jembatan komunikasi ke ESP32-CAM:
   * **`discover_esp32()`**: Kirim UDP Broadcast ke port **`4210`** (`"SHOESENSE_DISCOVER"`) + cek fallback `http://192.168.4.1/status` dan `http://shoesense-cam.local/status`.
   * **`capture_esp32_jpeg()`**: Tarik JPEG 640×480 dari `GET {ESP32_URL}/capture` lewat backend Python (bebas CORS).
   * **`set_esp32_led()`**: Kendalikan LED merah indikator ESP32 via `GET {ESP32_URL}/led?state=on|off`.
2. **[`app_esp32.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/7-modul_iot/app_esp32.py)** — Web App FastAPI **Rapiin (`ShoeSense-CAM IoT`)** responsif **Desktop & Mobile** sesuai **Prompt 1 Panduan** dan spesifikasi di [`DESAIN/`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/DESAIN/shoesense_cam_iot_design_system.md) (default port **`8020`**, berjalan penuh baik online maupun offline saat terhubung hotspot Wi-Fi `ShoeSense-CAM`):
   * **Pemilih Sumber Kamera Segmented Pill:** beralih instan antara **ESP32-CAM** dan **Kamera Laptop / HP** (mendukung *live webcam* browser serta fallback **Unggah Foto / Kamera HP**).
   * **Stage Kamera `640 × 480` (`4:3`) Terpusat + Pill Hasil Biner:** menampilkan status **Rapi** / **Tidak Rapi** serta indikator **LED ESP32** (`LED Mati` / `LED Menyala`) langsung di atas frame tanpa angka akurasi yang mengganggu.
   * **Tampilan Desktop & Mobile Adaptif:** tampilan Desktop (`max-w-3xl`) lengkap dengan strip footer horizontal bersih, serta tampilan Mobile (`< 640px`) dengan **Sticky Bottom Action Dock** (`Ambil Foto` & `Pantau 5 dtk`) dan strip status tersusun rapi.
   * **ESP32-CAM & Simulasi Nyata:** input **ESP32 URL** (`http://192.168.4.1`), tombol **Cari Otomatis**, **Ambil Foto & Prediksi**, **Pantau 5 dtk** (otomatis mengirim sinyal `led?state=on` jika **Tidak Rapi** atau `led?state=off` jika **Rapi**), serta tombol **Simulasi** (`Rapi` / `Tidak Rapi`) yang menjalankan inferensi model nyata pada sampel `Kelompok 2`.
3. **[`iot_camera_client.py`](file:///d:/university/semester%205_book/proyek%20sain%20data/src/5-klasifikasi_citra/7-modul_iot/iot_camera_client.py)** — Skrip CLI Python (**Prompt 2 & 3 Panduan**) untuk menjalankan inferensi lewat terminal maupun mengumpulkan `20–30` foto kalibrasi OV3660 ke dataset.

---

## Cara Pakai Saat Demo dengan ESP32-CAM Kelas

1. Colokkan ESP32-CAM ke USB laptop/powerbank ($\pm 5$ detik), lalu hubungkan Wi-Fi laptop ke **`ShoeSense-CAM`** (password: **`shoesense`**).
2. *(Opsional tes cepat)* Pastikan `http://192.168.4.1/capture` menampilkan foto di browser.
3. Jalankan **Web App IoT** dari direktori root proyek *(disarankan langsung via Python laptop — bukan container Docker NAT — agar UDP Broadcast port `4210` dan Hotspot `192.168.4.1` terbaca langsung lewat Wi-Fi laptop)*:
   ```powershell
   .\venv\Scripts\python.exe "src/5-klasifikasi_citra/7-modul_iot/app_esp32.py"
   ```
4. Buka di browser: **http://localhost:8020/** (atau dokumentasi API **http://localhost:8020/docs**).

### Pemakaian CLI (`iot_camera_client.py`)
```powershell
# Cari ESP32 otomatis + ambil foto sekali + prediksi lokal + kontrol LED
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/7-modul_iot/iot_camera_client.py" --discover --once --local-model

# Ambil 25 foto sampel OV3660 kelas BERANTAKAN untuk kalibrasi/retrain (Prompt 3)
.\venv\Scripts\python.exe "src/5-klasifikasi_citra/7-modul_iot/iot_camera_client.py" --collect-class BERANTAKAN --count 25
```
