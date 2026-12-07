"""
Klien Python & Kolektor Sampel Kalibrasi ESP32-CAM ('ShoeSense-CAM')
Sesuai PANDUAN_KELAS_ESP32.pdf — TANPA mengubah/flash ulang ESP32.

Fitur:
1. Cari otomatis ESP32 via UDP Broadcast port 4210 ("SHOESENSE_DISCOVER") + cek 192.168.4.1 / shoesense-cam.local.
2. Ambil foto JPEG (640x480) dari GET {ESP32_URL}/capture dan kirim ke model FastAPI atau prediksi lokal.
3. Kontrol LED indikator otomatis: GET {ESP32_URL}/led?state=on jika 'Tidak Rapi (Berantakan)', atau state=off jika 'Rapi (Tidy)'.
4. Mode koleksi dataset (--collect-class RAPI|BERANTAKAN --count 25) untuk kalibrasi/fine-tuning foto OV3660 (Prompt 3).
"""

import argparse
import io
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

CURRENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent
DEPLOY_DIR = PROJECT_DIR / "6-deployment"

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from esp32_bridge import (  # noqa: E402
    DEFAULT_ESP32_URL,
    capture_esp32_jpeg,
    discover_esp32,
    get_esp32_status,
    normalize_esp32_url,
    set_esp32_led,
)


def classify_via_api(image_bytes: bytes, api_url: str, timeout: float = 15.0) -> dict:
    """Mengirim JPEG ESP32-CAM ke server FastAPI POST /api/v1/predict."""
    boundary = "----ShoeSenseESP32Boundary"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="esp32_capture.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def classify_local_model(image_bytes: bytes) -> dict:
    """Fallback inferensi langsung di Python jika server HTTP 8016 belum dijalankan."""
    from PIL import Image

    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from app import predict_pil_image  # noqa: E402

    t0 = time.perf_counter()
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.load()
        res = predict_pil_image(img)
    return {
        "predicted_class": res["predicted_class"],
        "label": res["label"],
        "confidence": round(res["confidence"], 4),
        "class_probabilities": {
            "Rapi (Tidy)": round(res["prob_rapi"], 4),
            "Tidak Rapi (Berantakan)": round(res["prob_berantakan"], 4),
        },
        "inference_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "status": "success",
    }


def collect_samples_from_esp32(esp32_url: str, class_name: str, count: int, delay_sec: float) -> None:
    """Mengambil 20-30 foto sampel OV3660 per kelas ke dataset lokal (Prompt 3 Panduan)."""
    target_dir = PROJECT_DIR / "2-data_understanding" / "data" / class_name.upper() / "ESP32_OV3660"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[COLLECT] Mengambil {count} foto dari {esp32_url}/capture -> {target_dir}")
    for i in range(1, count + 1):
        jpg = capture_esp32_jpeg(esp32_url)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out = target_dir / f"esp32_{class_name.lower()}_{ts}.jpg"
        out.write_bytes(jpg)
        print(f"  [{i}/{count}] Tersimpan: {out.name} ({len(jpg):,} bytes)")
        if i < count:
            time.sleep(delay_sec)


def run_once_or_loop(
    esp32_url: str,
    api_url: str,
    use_local_fallback: bool,
    save_alerts: bool,
    once: bool,
    interval_sec: float,
) -> None:
    captures_dir = CURRENT_DIR / "captures"
    print(f"[ESP32-CAM] Target Kamera: {esp32_url} | Model API: {api_url}")

    while True:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            jpg = capture_esp32_jpeg(esp32_url)
            try:
                res = classify_via_api(jpg, api_url)
            except urllib.error.URLError:
                if not use_local_fallback:
                    raise
                res = classify_local_model(jpg)

            label = int(res.get("label", -1))
            pred_cls = res.get("predicted_class", "Unknown")
            conf = float(res.get("confidence", 0.0))
            lat_ms = float(res.get("inference_latency_ms", 0.0))

            # Kontrol LED ESP32: on jika Tidak Rapi (label == 0), off jika Rapi (label == 1)
            is_berantakan = (label == 0)
            led_res = set_esp32_led(esp32_url, state_on=is_berantakan)
            led_tag = "LED ON" if (is_berantakan and led_res.get("ok")) else (
                "LED OFF" if led_res.get("ok") else "LED unreachable"
            )

            print(
                f"[{now_str}] [{'PERINGATAN' if is_berantakan else 'OK'}] "
                f"prediksi={pred_cls} | conf={conf * 100:.2f}% | latensi={lat_ms:.1f} ms | {led_tag}"
            )
            if save_alerts and is_berantakan:
                captures_dir.mkdir(parents=True, exist_ok=True)
                out_jpg = captures_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_berantakan.jpg"
                out_jpg.write_bytes(jpg)
        except Exception as exc:
            print(f"[{now_str}] [ERROR] {exc}")

        if once:
            break
        time.sleep(interval_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Klien ESP32-CAM ('ShoeSense-CAM') Klasifikasi Kerapian Alas Kaki")
    parser.add_argument(
        "--esp32-url",
        default=os.getenv("ESP32_CAM_URL", DEFAULT_ESP32_URL),
        help="Alamat ESP32-CAM (default: http://192.168.4.1 atau http://shoesense-cam.local).",
    )
    parser.add_argument("--discover", action="store_true", help="Cari otomatis ESP32-CAM via UDP port 4210 & fallback.")
    parser.add_argument("--status", action="store_true", help="Cek JSON status kamera ESP32 (/status) lalu keluar.")
    parser.add_argument(
        "--api-url",
        default=os.getenv("IOT_API_URL", "http://127.0.0.1:8016/api/v1/predict"),
        help="Endpoint FastAPI klasifikasi citra (default: http://127.0.0.1:8016/api/v1/predict).",
    )
    parser.add_argument("--local-model", action="store_true", help="Gunakan model lokal jika API port 8016 tidak aktif.")
    parser.add_argument("--interval", type=float, default=5.0, help="Interval antar capture (detik).")
    parser.add_argument("--once", action="store_true", help="Ambil foto & prediksi satu kali lalu keluar.")
    parser.add_argument("--no-save", action="store_true", help="Jangan simpan foto Berantakan ke folder captures/.")
    parser.add_argument(
        "--collect-class",
        choices=["RAPI", "BERANTAKAN"],
        help="Mode Prompt 3: ambil foto sampel ESP32-CAM OV3660 ke folder dataset kelas ini.",
    )
    parser.add_argument("--count", type=int, default=25, help="Jumlah foto saat mode --collect-class (default: 25).")
    args = parser.parse_args()

    esp_url = normalize_esp32_url(args.esp32_url)
    if args.discover:
        disc = discover_esp32()
        print(json.dumps(disc, indent=2, ensure_ascii=False))
        if disc.get("found"):
            esp_url = disc["esp32_url"]
        if args.status:
            return
        if not args.once and not args.collect_class:
            return

    if args.status:
        print(json.dumps(get_esp32_status(esp_url), indent=2, ensure_ascii=False))
        return

    if args.collect_class:
        collect_samples_from_esp32(esp_url, args.collect_class, args.count, delay_sec=1.5)
        return

    run_once_or_loop(
        esp32_url=esp_url,
        api_url=args.api_url,
        use_local_fallback=args.local_model,
        save_alerts=not args.no_save,
        once=args.once,
        interval_sec=args.interval,
    )


if __name__ == "__main__":
    main()
