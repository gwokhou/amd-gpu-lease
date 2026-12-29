# SPDX-License-Identifier: Apache-2.0

"""SSH fingerprint matching, proxy tunneling, connectivity probing, and cloud-init."""

from __future__ import annotations

import base64
import hashlib
import socket
import ssl
import struct
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote, urlparse

from amd_gpu_lease.models import (
    ConnectivityReport,
    ConnectivityVerdict,
    SSHKeyInfo,
)


def redact_proxy_url(proxy_url: str | None) -> str | None:
    """Strip any embedded credentials from a proxy URL for safe reporting."""
    if not proxy_url:
        return None
    parsed = urlparse(proxy_url)
    if not parsed.scheme or not parsed.hostname:
        if "@" in proxy_url:
            return f"***REDACTED***@{proxy_url.rsplit('@', 1)[1]}"
        return proxy_url
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{host}{port_part}"


def parse_ssh_pub_line(raw_line: str) -> tuple[str, str, str] | None:
    """Return `(md5_fp, sha256_fp, comment)` for a valid OpenSSH public key line."""
    parts = raw_line.strip().split()
    if len(parts) < 2 or parts[0].startswith("#"):
        return None
    try:
        blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    except ValueError:
        return None
    md5_hex = hashlib.md5(blob).hexdigest()
    md5_fp = ":".join(md5_hex[idx : idx + 2] for idx in range(0, len(md5_hex), 2))
    sha256_b64 = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii")
    sha256_fp = f"SHA256:{sha256_b64.rstrip('=')}"
    comment = " ".join(parts[2:]) if len(parts) > 2 else ""
    return md5_fp.lower(), sha256_fp, comment


def resolve_pub_key_path(key_path: Path) -> Path:
    """Resolve the `.pub` file corresponding to a private or public key path."""
    expanded = key_path.expanduser()
    if expanded.suffix == ".pub":
        return expanded
    return expanded.with_name(f"{expanded.name}.pub")


def resolve_private_key_path(key_path: Path) -> Path:
    """Resolve the private key path corresponding to a private or `.pub` path."""
    expanded = key_path.expanduser()
    if expanded.suffix == ".pub":
        return expanded.with_suffix("")
    return expanded


def _ordered_ssh_pub_paths(ssh_dir: Path) -> list[Path]:
    if not ssh_dir.is_dir():
        return []
    preferred = ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")
    all_pubs = sorted(ssh_dir.glob("*.pub"))
    by_name = {p.name: p for p in all_pubs}
    ordered = [by_name[name] for name in preferred if name in by_name]
    ordered.extend(p for p in all_pubs if p.name not in preferred)
    return ordered


def read_local_pub_key_line(local_key_path: Path) -> str | None:
    """Read the first valid OpenSSH public key line from a local key path."""
    pub_path = resolve_pub_key_path(local_key_path)
    if not pub_path.is_file():
        return None
    for line in pub_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if parse_ssh_pub_line(line) is not None:
            return line.strip()
    return None


def resolve_local_pub_key(preferred_key_path: Path) -> tuple[Path, str] | None:
    """Return `(private_key_path, pub_line)` preferring `preferred_key_path`."""
    preferred_priv = resolve_private_key_path(preferred_key_path)
    line = read_local_pub_key_line(preferred_key_path)
    if line is not None:
        return preferred_priv, line
    for pub_path in _ordered_ssh_pub_paths(preferred_priv.parent):
        priv_candidate = pub_path.with_suffix("")
        if not priv_candidate.is_file():
            continue
        cand_line = read_local_pub_key_line(pub_path)
        if cand_line is not None:
            return priv_candidate, cand_line
    return None


def local_ssh_pub_identities(ssh_dir: Path | None = None) -> list[dict[str, str]]:
    """List MD5 and SHA256 fingerprints for local `~/.ssh/*.pub` files."""
    root = (ssh_dir or (Path.home() / ".ssh")).expanduser()
    if not root.is_dir():
        return []
    identities: list[dict[str, str]] = []
    for pub_path in sorted(root.glob("*.pub")):
        text = pub_path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            parsed = parse_ssh_pub_line(line)
            if parsed is None:
                continue
            md5_fp, sha256_fp, comment = parsed
            identities.append(
                {
                    "file": pub_path.name,
                    "path": str(pub_path),
                    "md5": md5_fp,
                    "sha256": sha256_fp,
                    "comment": comment,
                }
            )
    return identities


def match_ssh_key(
    local_key_path: Path, cloud_keys: Sequence[SSHKeyInfo]
) -> SSHKeyInfo | None:
    """Match a local SSH key (`.pub` or private path) to registered cloud keys."""
    pub_path = resolve_pub_key_path(local_key_path)
    if not pub_path.is_file():
        return None
    for line in pub_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parsed = parse_ssh_pub_line(line)
        if parsed is None:
            continue
        md5_fp, sha256_fp, _ = parsed
        for key in cloud_keys:
            fp = key.fingerprint.lower()
            if fp == md5_fp or key.fingerprint == sha256_fp:
                return key
            if key.public_key:
                cloud_parsed = parse_ssh_pub_line(key.public_key)
                if cloud_parsed is not None and cloud_parsed[0] == md5_fp:
                    return key
    return None


def resolve_matching_local_ssh_key(
    preferred_key_path: Path, cloud_keys: Sequence[SSHKeyInfo]
) -> tuple[SSHKeyInfo, Path] | None:
    """Match `preferred_key_path` first, then any sibling `~/.ssh/*.pub` keypair."""
    preferred_priv = resolve_private_key_path(preferred_key_path)
    direct = match_ssh_key(preferred_key_path, cloud_keys)
    if direct is not None:
        return direct, preferred_priv
    for pub_path in _ordered_ssh_pub_paths(preferred_priv.parent):
        priv_candidate = pub_path.with_suffix("")
        if priv_candidate == preferred_priv or not priv_candidate.is_file():
            continue
        matched = match_ssh_key(pub_path, cloud_keys)
        if matched is not None:
            return matched, priv_candidate
    return None


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise OSError("Unexpected EOF during proxy handshake")
        buf.extend(chunk)
    return bytes(buf)


def _basic_proxy_auth_header(username: str | None, password: str | None) -> str:
    if username is None:
        return ""
    raw = f"{username}:{password or ''}".encode()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"Proxy-Authorization: Basic {encoded}\r\n"


def _open_socks5_tunnel(
    proxy_host: str,
    proxy_port: int,
    target_host: str,
    target_port: int,
    timeout_s: float,
    *,
    username: str | None = None,
    password: str | None = None,
) -> socket.socket:
    sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout_s)
    sock.settimeout(timeout_s)
    try:
        if username is None:
            sock.sendall(b"\x05\x01\x00")
            if _recv_exact(sock, 2) != b"\x05\x00":
                raise OSError("SOCKS5 proxy rejected no-auth greeting")
        else:
            sock.sendall(b"\x05\x02\x00\x02")
            ver, method = _recv_exact(sock, 2)
            if ver != 5 or method not in (0, 2):
                raise OSError("SOCKS5 proxy rejected authentication methods")
            if method == 2:
                u_bytes = username.encode("utf-8")
                p_bytes = (password or "").encode("utf-8")
                if len(u_bytes) > 255 or len(p_bytes) > 255:
                    raise ValueError("SOCKS5 credentials exceed 255 bytes")
                sock.sendall(
                    bytes([1, len(u_bytes)]) + u_bytes + bytes([len(p_bytes)]) + p_bytes
                )
                _, auth_status = _recv_exact(sock, 2)
                if auth_status != 0:
                    raise OSError("SOCKS5 username/password authentication failed")
        addr_part = _encode_socks5_addr(target_host)
        sock.sendall(b"\x05\x01\x00" + addr_part + struct.pack("!H", target_port))
        head = _recv_exact(sock, 4)
        if head[1] != 0:
            raise OSError(f"SOCKS5 connect failed with reply code {head[1]}")
        _drain_socks5_bound_addr(sock, head[3])
    except Exception:
        sock.close()
        raise
    return sock


def _encode_socks5_addr(host: str) -> bytes:
    try:
        return b"\x01" + socket.inet_pton(socket.AF_INET, host)
    except OSError:
        pass
    try:
        return b"\x04" + socket.inet_pton(socket.AF_INET6, host)
    except OSError:
        host_bytes = host.encode("utf-8")
        if len(host_bytes) > 255:
            raise ValueError(f"Hostname too long for SOCKS5: {host!r}") from None
        return b"\x03" + bytes([len(host_bytes)]) + host_bytes


def _drain_socks5_bound_addr(sock: socket.socket, atyp: int) -> None:
    if atyp == 1:
        _recv_exact(sock, 6)
    elif atyp == 3:
        length = _recv_exact(sock, 1)[0]
        _recv_exact(sock, length + 2)
    elif atyp == 4:
        _recv_exact(sock, 18)
    else:
        raise OSError(f"Unsupported SOCKS5 address type {atyp}")


def _open_http_connect_tunnel(
    proxy_host: str,
    proxy_port: int,
    target_host: str,
    target_port: int,
    timeout_s: float,
    *,
    username: str | None = None,
    password: str | None = None,
    use_tls: bool = False,
) -> socket.socket:
    sock: socket.socket = socket.create_connection(
        (proxy_host, proxy_port), timeout=timeout_s
    )
    sock.settimeout(timeout_s)
    try:
        if use_tls:
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(sock, server_hostname=proxy_host)
            sock.settimeout(timeout_s)
        auth_hdr = _basic_proxy_auth_header(username, password)
        req = (
            f"CONNECT {target_host}:{target_port} HTTP/1.1\r\n"
            f"Host: {target_host}:{target_port}\r\n"
            f"{auth_hdr}\r\n"
        ).encode("ascii")
        sock.sendall(req)
        # Read byte-by-byte until end-of-headers so coalesced SSH banner bytes
        # immediately following "\r\n\r\n" are never swallowed from the socket.
        buf = bytearray()
        while not buf.endswith(b"\r\n\r\n") and len(buf) < 8192:
            chunk = sock.recv(1)
            if not chunk:
                break
            buf.extend(chunk)
        status_line = bytes(buf).split(b"\r\n", 1)[0]
        if b" 200 " not in status_line:
            text = status_line.decode("latin-1", errors="replace")
            raise OSError(f"HTTP CONNECT rejected: {text}")
    except Exception:
        sock.close()
        raise
    return sock


def open_tcp_or_proxy(
    host: str,
    port: int,
    *,
    proxy: str | None = None,
    timeout_s: float = 10.0,
) -> socket.socket:
    """Open a TCP socket to host:port directly or via HTTP/SOCKS5 proxy."""
    if not proxy:
        sock = socket.create_connection((host, port), timeout=timeout_s)
        sock.settimeout(timeout_s)
        return sock
    parsed = urlparse(proxy)
    if parsed.hostname is None or parsed.port is None:
        raise ValueError(f"Unsupported proxy URL: {redact_proxy_url(proxy)!r}")
    username = unquote(parsed.username) if parsed.username is not None else None
    password = unquote(parsed.password) if parsed.password is not None else None
    scheme = parsed.scheme.lower()
    if scheme in {"socks5", "socks5h"}:
        return _open_socks5_tunnel(
            parsed.hostname,
            parsed.port,
            host,
            port,
            timeout_s,
            username=username,
            password=password,
        )
    if scheme in {"http", "https"}:
        return _open_http_connect_tunnel(
            parsed.hostname,
            parsed.port,
            host,
            port,
            timeout_s,
            username=username,
            password=password,
            use_tls=(scheme == "https"),
        )
    raise ValueError(
        f"Unsupported proxy scheme {scheme!r} in {redact_proxy_url(proxy)!r}"
    )


def _probe_ssh_banner(
    host: str,
    port: int,
    *,
    proxy: str | None,
    timeout_s: float,
) -> tuple[bool, bool, str]:
    try:
        sock = open_tcp_or_proxy(host, port, proxy=proxy, timeout_s=timeout_s)
    except OSError as exc:
        return False, False, f"ssh_connect_failed:{exc}"
    try:
        sock.sendall(b"SSH-2.0-AMDGPULeaseProbe_1.0\r\n")
        banner = sock.recv(256)
        if banner.startswith(b"SSH-"):
            line = banner.splitlines()[0].decode("ascii", errors="replace")
            return True, True, f"ssh_banner:{line}"
        return True, False, f"ssh_no_banner:{banner[:32]!r}"
    except OSError as exc:
        return True, False, f"ssh_banner_timeout:{exc}"
    finally:
        sock.close()


def _probe_http_endpoint(
    host: str,
    port: int,
    *,
    proxy: str | None,
    timeout_s: float,
) -> tuple[bool, str]:
    parsed = urlparse(proxy) if proxy else None
    use_http_proxy = (
        parsed is not None
        and parsed.scheme.lower() in {"http", "https"}
        and parsed.hostname is not None
        and parsed.port is not None
    )
    try:
        if use_http_proxy and parsed is not None and parsed.port is not None:
            sock: socket.socket = socket.create_connection(
                (str(parsed.hostname), parsed.port), timeout=timeout_s
            )
            sock.settimeout(timeout_s)
            if parsed.scheme.lower() == "https":
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=str(parsed.hostname))
                sock.settimeout(timeout_s)
            auth_hdr = _basic_proxy_auth_header(
                unquote(parsed.username) if parsed.username is not None else None,
                unquote(parsed.password) if parsed.password is not None else None,
            )
            req = (
                f"GET http://{host}:{port}/ HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n{auth_hdr}Connection: close\r\n\r\n"
            ).encode("ascii")
        else:
            sock = open_tcp_or_proxy(host, port, proxy=proxy, timeout_s=timeout_s)
            req = (
                f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
            ).encode("ascii")
        with sock:
            sock.sendall(req)
            resp = sock.recv(512)
            first_line = resp.split(b"\r\n", 1)[0]
            if first_line.startswith(b"HTTP/"):
                return True, first_line.decode("latin-1", errors="replace")
            return False, f"non_http_response:{first_line[:40]!r}"
    except OSError as exc:
        return False, f"http_probe_failed:{exc}"


def probe_connectivity(
    host: str,
    *,
    ssh_port: int = 22,
    http_port: int = 80,
    proxy: str | None = None,
    timeout_s: float = 3.0,
    check_http: bool = True,
) -> ConnectivityReport:
    """Classify SSH vs HTTP reachability within a bounded timeout."""
    ssh_tcp, ssh_banner, ssh_detail = _probe_ssh_banner(
        host, ssh_port, proxy=proxy, timeout_s=timeout_s
    )
    if check_http:
        http_ok, http_detail = _probe_http_endpoint(
            host, http_port, proxy=proxy, timeout_s=timeout_s
        )
    else:
        http_ok, http_detail = False, "http_skipped"
    if ssh_banner:
        verdict = ConnectivityVerdict.SSH_READY
    elif http_ok and ssh_tcp:
        verdict = ConnectivityVerdict.SSH_BANNER_BLOCKED_HTTP_OPEN
    elif http_ok:
        verdict = ConnectivityVerdict.HTTP_ONLY
    else:
        verdict = ConnectivityVerdict.UNREACHABLE
    return ConnectivityReport(
        host=host,
        ssh_port=ssh_port,
        http_port=http_port,
        proxy=redact_proxy_url(proxy),
        verdict=verdict,
        ssh_tcp_connected=ssh_tcp,
        ssh_banner_received=ssh_banner,
        http_reachable=http_ok,
        detail=f"{ssh_detail}; {http_detail}",
    )


def build_user_data(*, alt_ssh_port: int | None = 2222) -> str:
    """Generate secret-free cloud-init config enabling optional alt SSH port."""
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if alt_ssh_port is not None:
        if alt_ssh_port != 443 and not (1024 <= alt_ssh_port <= 65535):
            raise ValueError(
                f"alt_ssh_port must be 443 or in 1024..65535, got {alt_ssh_port}"
            )
        # Ubuntu 24.04 uses systemd socket activation: sshd takes its listeners
        # from ssh.socket. Only APPEND explicit IPv4+IPv6 listeners (never clear
        # the stock 0.0.0.0:22 / [::]:22 ones: a bare ``ListenStream=22`` binds
        # IPv6-only on some images and breaks every IPv4 SSH client).
        lines.extend(
            [
                "if systemctl is-active --quiet ssh.socket "
                "|| systemctl is-enabled --quiet ssh.socket; then",
                "  mkdir -p /etc/systemd/system/ssh.socket.d",
                "  cat > /etc/systemd/system/ssh.socket.d/override.conf <<'EOF'",
                "[Socket]",
                f"ListenStream=0.0.0.0:{alt_ssh_port}",
                f"ListenStream=[::]:{alt_ssh_port}",
                "EOF",
                "  systemctl daemon-reload",
                "  systemctl restart ssh.socket || systemctl restart ssh || true",
                "else",
                "  mkdir -p /etc/ssh/sshd_config.d",
                "  cat > /etc/ssh/sshd_config.d/99-amd-lease-alt-port.conf <<'EOF'",
                "Port 22",
                f"Port {alt_ssh_port}",
                "EOF",
                "  systemctl restart ssh || systemctl restart sshd || true",
                "fi",
                "if command -v ufw >/dev/null 2>&1 "
                "&& ufw status | grep -q 'Status: active'; then",
                f"  ufw allow {alt_ssh_port}/tcp || true",
                "fi",
            ]
        )
    lines.append("touch /run/amd-gpu-lease-ready")
    return "\n".join(lines) + "\n"
