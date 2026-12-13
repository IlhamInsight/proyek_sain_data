"""
Modul Jembatan Komunikasi ESP32-CAM Universal ('ShoeSense-CAM')
Sesuai PANDUAN_KELAS_ESP32.pdf — TANPA mengubah firmware ESP32-CAM.

Spesifikasi ESP32-CAM:
- Hotspot Wi-Fi AP : ShoeSense-CAM (password: shoesense)
- Default URL      : http://192.168.4.1
- Hostname mDNS    : http://shoesense-cam.local
- UDP Discovery    : Port 4210, pesan "SHOESENSE_DISCOVER"
- Endpoints        : GET /capture, GET /status, GET /led?state=on|off
"""

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

DEFAULT_ESP32_URL = "http://192.168.4.1"
MDNS_ESP32_URL = "http://shoesense-cam.local"
UDP_DISCOVERY_PORT = 4210
UDP_DISCOVERY_MESSAGE = b"SHOESENSE_DISCOVER"

# Bypass proxy sistem/kampus agar koneksi lokal ke 192.168.4.1 / LAN tidak nyasar ke proxy
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_HOST_IP_CACHE: dict[str, tuple[str, float]] = {}
_HOST_CACHE_TTL_SEC = 30.0


def _resolve_fast_base(base_url: str) -> str:
    """Cache resolusi mDNS (.local -> IPv4) agar /capture dan /led tidak DNS lookup berulang."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host or not host.endswith(".local"):
        return base_url
    now = time.monotonic()
    cached = _HOST_IP_CACHE.get(host)
    if cached and (now - cached[1]) < _HOST_CACHE_TTL_SEC:
        ip = cached[0]
    else:
        try:
            ip = socket.gethostbyname(host)
            _HOST_IP_CACHE[host] = (ip, now)
        except OSError:
            return base_url
    port_part = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{ip}{port_part}"


def normalize_esp32_url(url: Optional[str]) -> str:
    """Menormalisasi alamat URL ESP32-CAM (menambahkan http://, menghapus trailing slash & suffix endpoint)."""
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_ESP32_URL
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"http://{cleaned}"
    cleaned = cleaned.rstrip("/")
    for suffix in ("/capture", "/status", "/led"):
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break
    return cleaned or DEFAULT_ESP32_URL


def get_esp32_status(esp32_url: str = DEFAULT_ESP32_URL, timeout: float = 3.5) -> dict:
    """Memanggil GET {esp32_url}/status dan mengembalikan JSON status kamera."""
    base = normalize_esp32_url(esp32_url)
    fast_base = _resolve_fast_base(base)
    req = urllib.request.Request(f"{fast_base}/status", headers={"User-Agent": "ShoeSenseClient/1.0"})
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        _HOST_IP_CACHE.clear()
        raise
    if isinstance(data, dict):
        data.setdefault("url", base)
    return data


def discover_esp32(timeout: float = 1.5) -> dict:
    """
    Mencari ESP32-CAM secara otomatis:
    1. Mengirim UDP Broadcast port 4210 dengan pesan "SHOESENSE_DISCOVER".
    2. Mengecek endpoint fallback http://192.168.4.1/status dan http://shoesense-cam.local/status.
    """
    candidates: list[dict] = []
    seen_urls: set[str] = set()

    # 1. UDP Broadcast Discovery (Port 4210)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(timeout)
        sock.sendto(UDP_DISCOVERY_MESSAGE, ("255.255.255.255", UDP_DISCOVERY_PORT))
        deadline = __import__("time").monotonic() + timeout
        while True:
            rem = deadline - __import__("time").monotonic()
            if rem <= 0:
                break
            sock.settimeout(rem)
            try:
                raw, addr = sock.recvfrom(2048)
            except socket.timeout:
                break
            text = raw.decode("utf-8", errors="ignore").strip()
            info: dict = {"sender_ip": addr[0], "raw": text}
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    info.update(parsed)
            except ValueError:
                pass
            ip = str(info.get("ip") or addr[0])
            url = normalize_esp32_url(ip)
            info["url"] = url
            info["discovery_method"] = "udp_broadcast_4210"
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(info)
    except OSError:
        pass
    finally:
        sock.close()

    # 2. Cek fallback Hotspot AP & mDNS kelas
    for probe_url, method in [
        (DEFAULT_ESP32_URL, "hotspot_ap_default"),
        (MDNS_ESP32_URL, "mdns_shoesense_local"),
    ]:
        if probe_url in seen_urls:
            continue
        try:
            st = get_esp32_status(probe_url, timeout=1.5)
            st["url"] = probe_url
            st["discovery_method"] = method
            seen_urls.add(probe_url)
            candidates.append(st)
        except Exception:
            continue

    if candidates:
        primary = candidates[0]
        return {
            "found": True,
            "esp32_url": primary["url"],
            "device": primary,
            "all_candidates": candidates,
        }

    return {
        "found": False,
        "esp32_url": DEFAULT_ESP32_URL,
        "message": (
            "ESP32-CAM belum ditemukan. Pastikan laptop sudah terhubung ke Wi-Fi "
            "'ShoeSense-CAM' (password: shoesense) atau satu jaringan Wi-Fi kelas 2.4 GHz."
        ),
        "all_candidates": [],
    }


def capture_esp32_jpeg(esp32_url: str = DEFAULT_ESP32_URL, timeout: float = 12.0) -> bytes:
    """Mengambil 1 foto JPEG terbaru dari GET {esp32_url}/capture."""
    base = normalize_esp32_url(esp32_url)
    fast_base = _resolve_fast_base(base)
    req = urllib.request.Request(f"{fast_base}/capture", headers={"User-Agent": "ShoeSenseClient/1.0"})
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            data = resp.read()
    except Exception:
        _HOST_IP_CACHE.clear()
        raise
    if not data or len(data) < 100:
        raise ValueError("Data gambar dari ESP32-CAM kosong atau terlalu kecil.")
    return data


def set_esp32_led(esp32_url: str = DEFAULT_ESP32_URL, state_on: bool = False, timeout: float = 3.0) -> dict:
    """Mengontrol LED indikator belakang ESP32 via GET {esp32_url}/led?state=on|off."""
    base = normalize_esp32_url(esp32_url)
    fast_base = _resolve_fast_base(base)
    state_str = "on" if state_on else "off"
    req = urllib.request.Request(f"{fast_base}/led?state={state_str}", headers={"User-Agent": "ShoeSenseClient/1.0"})
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="ignore").strip()
        return {"ok": True, "led_state": state_str, "url": f"{base}/led?state={state_str}", "response": body}
    except Exception as exc:
        return {"ok": False, "led_state": state_str, "url": f"{base}/led?state={state_str}", "error": str(exc)}

