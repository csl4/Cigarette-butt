# -*- coding: utf-8 -*-
"""生成局域网 HTTPS 临时证书（自签 CA + 服务器证书），供 Gradio WebUI / Flask API 使用。

浏览器要求 getUserMedia（网页调用摄像头）必须在安全上下文（localhost 或 HTTPS）下，
局域网 HTTP 访问时无法调用摄像头，因此用本脚本签发包含本机 IP 的证书。

用法：
    python make_cert.py                         # 自动加入默认 IP（192.168.15.140）、当前局域网 IP、127.0.0.1、localhost
    python make_cert.py --ips 192.168.15.140 192.168.0.241 --days 365

产物：certs/server.crt、certs/server.key（服务端使用）、certs/rootCA.crt（可导入受信任根证书以消除浏览器警告）。
证书有效期默认 365 天；IP 变化后重新运行本脚本即可。
"""

from __future__ import annotations

import argparse
import ipaddress
import sys
import time
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

try:
    from config import detect_lan_ip
except Exception:  # pragma: no cover
    def detect_lan_ip() -> str:
        return ""


PROJECT_ROOT = Path(__file__).resolve().parent
CERT_DIR = PROJECT_ROOT / "certs"


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _key_bytes(key) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )


def make_cert(ips: list[str], dns_names: list[str], days: int, out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime, timedelta, timezone

    nb = datetime.now(timezone.utc) - timedelta(days=1)
    na = nb + timedelta(days=3650)  # CA 有效期 10 年

    # 1) 自签 CA
    ca_key = _new_key()
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Cigarette Butt Detection (Local)"),
        x509.NameAttribute(NameOID.COMMON_NAME, "Cigarette-Butt Detection Local CA"),
    ])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(nb)
        .not_valid_after(na)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    # 2) 服务器证书（SAN 含 IP 与域名）
    srv_key = _new_key()
    san_entries: list[x509.GeneralName] = []
    for ip in ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip.strip())))
        except ValueError:
            print(f"[警告] 忽略非法 IP: {ip}")
    for d in dns_names:
        san_entries.append(x509.DNSName(d))

    # 服务器证书有效期按「天」计算，与参数一致
    srv_nb = datetime.now(timezone.utc) - timedelta(hours=1)
    srv_na = srv_nb + timedelta(days=days)
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Cigarette Butt Detection (Local)"),
            x509.NameAttribute(NameOID.COMMON_NAME, ips[0] if ips else "localhost"),
        ]))
        .issuer_name(ca_cert.subject)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(srv_nb)
        .not_valid_after(srv_na)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=True,
                data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    cert_path = out_dir / "server.crt"
    key_path = out_dir / "server.key"
    ca_path = out_dir / "rootCA.crt"
    cert_pem = srv_cert.public_bytes(serialization.Encoding.PEM)
    ca_pem = ca_cert.public_bytes(serialization.Encoding.PEM)
    _write(cert_path, cert_pem)
    # fullchain：服务器证书 + 中间/根 CA，服务端把它发给客户端以形成完整链条
    _write(out_dir / "fullchain.crt", cert_pem + ca_pem)
    _write(key_path, _key_bytes(srv_key))
    _write(ca_path, ca_pem)
    _write(out_dir / "rootCA.key", _key_bytes(ca_key))
    return cert_path, key_path, ca_path


def main() -> None:
    default_ips = ["192.168.15.140", "127.0.0.1", "::1"]
    lan = detect_lan_ip()
    if lan and lan not in default_ips:
        default_ips.insert(1, lan)

    ap = argparse.ArgumentParser(description="生成局域网 HTTPS 临时证书")
    ap.add_argument("--ips", nargs="+", default=default_ips, help="证书 SAN 中要包含的 IP")
    ap.add_argument("--dns", nargs="+", default=["localhost"], help="证书 SAN 中要包含的域名")
    ap.add_argument("--days", type=int, default=365, help="服务器证书有效期（天）")
    ap.add_argument("--out", default=str(CERT_DIR))
    args = ap.parse_args()

    cert, key, ca = make_cert(args.ips, args.dns, args.days, Path(args.out))
    print(f"[证书] 服务器证书: {cert}")
    print(f"[证书] 私钥:       {key}")
    print(f"[证书] 本地 CA:    {ca}（可选：导入受信任根证书以消除浏览器警告）")
    print(f"[证书] SAN IP: {args.ips} | DNS: {args.dns} | 有效期: {args.days} 天")


if __name__ == "__main__":
    main()
