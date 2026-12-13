"""Utilitas deteksi IP jaringan lokal dan pembuatan sertifikat SSL lokal (HTTPS)
agar Web App Rapiin dapat mengakses kamera HP secara langsung melalui IP laptop.
"""

from __future__ import annotations

import ipaddress
import json
import os
import pathlib
import shutil
import socket
import subprocess
import tempfile
from typing import Iterable


def get_lan_ips() -> list[str]:
    """Kembalikan daftar alamat IPv4 LAN aktif pada mesin saat ini."""
    ips: set[str] = set()

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass

    try:
        _, _, host_ips = socket.gethostbyname_ex(socket.gethostname())
        for ip in host_ips:
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass

    return sorted(ips)


def find_openssl_binaries() -> list[str]:
    """Cari semua binary `openssl`, memprioritaskan build native Windows (non-MSYS2)."""
    ordered: list[str] = []
    candidates = [
        r"C:\Program Files\Git\mingw64\bin\openssl.exe",
        r"D:\laragon\bin\git\mingw64\bin\openssl.exe",
    ]
    laragon_apache = pathlib.Path(r"D:\laragon\bin\apache")
    if laragon_apache.is_dir():
        candidates.extend(sorted(str(p) for p in laragon_apache.glob("*/bin/openssl.exe")))

    which_bin = shutil.which("openssl")
    if which_bin:
        candidates.append(which_bin)
    candidates.append(r"C:\Program Files\Git\usr\bin\openssl.exe")

    for cand in candidates:
        if cand and os.path.isfile(cand) and cand not in ordered:
            ordered.append(cand)
    return ordered


def _generate_with_cryptography(
    cert_path: pathlib.Path, key_path: pathlib.Path, ips: Iterable[str]
) -> bool:
    """Fallback pembuat sertifikat lokal jika library Python `cryptography` terpasang."""
    try:
        import datetime
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return False

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Rapiin Local HTTPS")])
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    for ip in ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            continue

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return True


def _generate_with_openssl(cert_path: pathlib.Path, key_path: pathlib.Path, ips: Iterable[str]) -> bool:
    openssl_bins = find_openssl_binaries()
    if not openssl_bins:
        return False

    san_items = ["DNS:localhost", "IP:127.0.0.1"]
    for ip in ips:
        san_items.append(f"IP:{ip}")
    san_line = ",".join(san_items)

    cfg_path = cert_path.parent / "openssl_san.cnf"
    cfg_path.write_text(
        "[req]\n"
        "default_bits = 2048\n"
        "prompt = no\n"
        "default_md = sha256\n"
        "x509_extensions = v3_req\n"
        "distinguished_name = dn\n"
        "[dn]\n"
        "CN = Rapiin Local HTTPS\n"
        "[v3_req]\n"
        f"subjectAltName = {san_line}\n",
        encoding="utf-8",
    )

    last_err = ""
    for openssl_bin in openssl_bins:
        cmd = [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "365",
            "-config",
            str(cfg_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and cert_path.is_file() and key_path.is_file():
            return True
        last_err = res.stderr.strip() or f"exit code {res.returncode}"

    if last_err:
        raise RuntimeError(f"OpenSSL gagal membuat sertifikat HTTPS lokal: {last_err}")
    return False


def ensure_local_https_cert(cert_dir: pathlib.Path | None = None) -> tuple[str, str, list[str]]:
    """Pastikan pasangan sertifikat SSL lokal tersedia dengan SAN mencakup semua IP LAN saat ini."""
    target_dir = cert_dir or (pathlib.Path(tempfile.gettempdir()) / "rapiin_ssl")
    target_dir.mkdir(parents=True, exist_ok=True)

    cert_path = target_dir / "cert.pem"
    key_path = target_dir / "key.pem"
    meta_path = target_dir / "san_ips.json"

    lan_ips = get_lan_ips()
    expected_meta = {"ips": lan_ips}

    if cert_path.is_file() and key_path.is_file() and meta_path.is_file():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached == expected_meta:
                return str(cert_path), str(key_path), lan_ips
        except Exception:
            pass

    created = _generate_with_openssl(cert_path, key_path, lan_ips) or _generate_with_cryptography(
        cert_path, key_path, lan_ips
    )
    if not created:
        raise RuntimeError(
            "Tidak dapat membuat sertifikat SSL lokal otomatis (OpenSSL maupun paket `cryptography` tidak ditemukan). "
            "Sediakan `--ssl-certfile` dan `--ssl-keyfile` secara manual."
        )

    meta_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    return str(cert_path), str(key_path), lan_ips


def print_server_urls(port: int, use_https: bool) -> None:
    """Cetak tautan akses Desktop & Mobile IP laptop dengan jelas pada terminal."""
    scheme = "https" if use_https else "http"
    lan_ips = get_lan_ips()
    print(f"\n=== Rapiin Web App ({scheme.upper()}) ===")
    print(f"  Laptop / Desktop : {scheme}://localhost:{port}/")
    for ip in lan_ips:
        print(f"  HP / Jaringan    : {scheme}://{ip}:{port}/")
    if use_https:
        print("  [Info SSL] Pada HP, klik 'Lanjutan / Advanced' -> 'Lanjutkan' sekali untuk menyetujui sertifikat lokal.")
    else:
        print("  [Tips HP] Untuk memakai kamera HP via IP laptop, jalankan ulang dengan opsi `--https`.")
    print("=" * 40 + "\n", flush=True)


def run_uvicorn_cli(app_target, *, default_port: int, description: str) -> None:
    """Jalankan Uvicorn CLI standar dengan dukungan `--https` otomatis untuk akses kamera HP."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument(
        "--https",
        action="store_true",
        default=os.getenv("RAPIIN_HTTPS", "").strip().lower() in {"1", "true", "yes"},
        help="Aktifkan HTTPS lokal (sertifikat self-signed multi-IP) agar kamera HP bisa diakses via IP laptop.",
    )
    parser.add_argument("--ssl-certfile", default=os.getenv("RAPIIN_SSL_CERTFILE", ""))
    parser.add_argument("--ssl-keyfile", default=os.getenv("RAPIIN_SSL_KEYFILE", ""))
    args = parser.parse_args()

    ssl_kwargs: dict[str, str] = {}
    use_https = bool(args.https or (args.ssl_certfile and args.ssl_keyfile))
    if use_https:
        if args.ssl_certfile and args.ssl_keyfile:
            ssl_kwargs["ssl_certfile"] = args.ssl_certfile
            ssl_kwargs["ssl_keyfile"] = args.ssl_keyfile
        else:
            cert_file, key_file, _ = ensure_local_https_cert()
            ssl_kwargs["ssl_certfile"] = cert_file
            ssl_kwargs["ssl_keyfile"] = key_file

    print_server_urls(args.port, use_https)
    uvicorn.run(app_target, host=args.host, port=args.port, **ssl_kwargs)
