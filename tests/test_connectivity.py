# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SSH fingerprint matching, user_data, and connectivity probes."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest

from amd_gpu_lease.connectivity import (
    build_user_data,
    local_ssh_pub_identities,
    match_ssh_key,
    probe_connectivity,
    resolve_matching_local_ssh_key,
)
from amd_gpu_lease.models import ConnectivityVerdict, SSHKeyInfo


def _make_ssh_pub_line(blob_bytes: bytes = b"mock-ed25519-pub-blob") -> tuple[str, str]:
    b64 = base64.b64encode(blob_bytes).decode("ascii")
    md5_hex = hashlib.md5(blob_bytes).hexdigest()
    md5_fp = ":".join(md5_hex[idx : idx + 2] for idx in range(0, len(md5_hex), 2))
    return f"ssh-ed25519 {b64} user@host\n", md5_fp


def test_local_ssh_fingerprint_and_matching(tmp_path: Path) -> None:
    line, expected_md5 = _make_ssh_pub_line()
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("PRIVATE", encoding="utf-8")
    pub.write_text(line, encoding="utf-8")

    identities = local_ssh_pub_identities(tmp_path)
    assert len(identities) == 1
    assert identities[0]["md5"] == expected_md5
    assert identities[0]["sha256"].startswith("SHA256:")

    cloud_keys = [
        SSHKeyInfo(id=1, name="other", fingerprint="00:11:22"),
        SSHKeyInfo(id=100001, name="dev-key", fingerprint=expected_md5.upper()),
    ]
    matched = match_ssh_key(priv, cloud_keys)
    assert matched is not None
    assert matched.id == 100001

    # Sibling fallback: if default id_ed25519 is missing, auto-match id_rsa pair.
    rsa_dir = tmp_path / "rsa_only"
    rsa_dir.mkdir()
    rsa_line, rsa_md5 = _make_ssh_pub_line(b"mock-rsa-key-material")
    (rsa_dir / "id_rsa").write_text("PRIVATE_RSA", encoding="utf-8")
    (rsa_dir / "id_rsa.pub").write_text(rsa_line, encoding="utf-8")
    pair = resolve_matching_local_ssh_key(
        rsa_dir / "id_ed25519",
        [SSHKeyInfo(id=99, name="rsa-cloud", fingerprint=rsa_md5)],
    )
    assert pair is not None
    assert pair[0].id == 99
    assert pair[1] == rsa_dir / "id_rsa"


def test_build_user_data_ubuntu24_socket_and_no_secrets() -> None:
    ud = build_user_data(alt_ssh_port=2222)
    assert "systemctl is-active --quiet ssh.socket" in ud
    assert "systemctl is-enabled --quiet ssh.socket" in ud
    assert "/etc/systemd/system/ssh.socket.d/override.conf" in ud
    assert "ListenStream=0.0.0.0:2222" in ud
    assert "ListenStream=[::]:2222" in ud
    assert "TOKEN" not in ud.upper()

    # Regression: a bare/cleared ListenStream made sshd IPv6-only on the AMD image.
    listen_lines = [x for x in ud.splitlines() if x.startswith("ListenStream")]
    assert listen_lines == ["ListenStream=0.0.0.0:2222", "ListenStream=[::]:2222"]

    # sshd_config Port lines only belong to the non-socket-activated branch.
    socket_branch, _, else_branch = ud.partition("\nelse\n")
    assert "Port 2222" not in socket_branch
    assert "/etc/ssh/sshd_config.d/99-amd-lease-alt-port.conf" in else_branch
    assert "Port 2222" in else_branch

    ud_disabled = build_user_data(alt_ssh_port=None)
    assert "99-amd-lease-alt-port.conf" not in ud_disabled
    assert "ListenStream" not in ud_disabled
    assert "touch /run/amd-gpu-lease-ready" in ud_disabled

    with pytest.raises(ValueError, match="alt_ssh_port"):
        build_user_data(alt_ssh_port=22)


class _FakeSocket:
    def __init__(
        self, response: bytes = b"", *, recv_exc: Exception | None = None
    ) -> None:
        self._response = response
        self._recv_exc = recv_exc
        self.sent: list[bytes] = []

    def __enter__(self) -> _FakeSocket:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def settimeout(self, _timeout: float | None) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, _bufsize: int) -> bytes:
        if self._recv_exc is not None:
            raise self._recv_exc
        return self._response

    def close(self) -> None:
        pass


@pytest.mark.parametrize(
    ("ssh_action", "http_action", "expected"),
    [
        (
            lambda: _FakeSocket(b"SSH-2.0-OpenSSH_9.6\r\n"),
            lambda: _FakeSocket(b"HTTP/1.1 200 OK\r\n"),
            ConnectivityVerdict.SSH_READY,
        ),
        (
            lambda: _FakeSocket(recv_exc=TimeoutError("blocked")),
            lambda: _FakeSocket(b"HTTP/1.1 200 OK\r\n"),
            ConnectivityVerdict.SSH_BANNER_BLOCKED_HTTP_OPEN,
        ),
        (
            lambda: (_ for _ in ()).throw(OSError("refused")),
            lambda: _FakeSocket(b"HTTP/1.1 404 Not Found\r\n"),
            ConnectivityVerdict.HTTP_ONLY,
        ),
        (
            lambda: (_ for _ in ()).throw(OSError("refused")),
            lambda: (_ for _ in ()).throw(OSError("refused")),
            ConnectivityVerdict.UNREACHABLE,
        ),
    ],
    ids=["ssh_ready", "banner_blocked_http_open", "http_only", "unreachable"],
)
def test_probe_connectivity_verdicts(
    monkeypatch: pytest.MonkeyPatch,
    ssh_action: Any,
    http_action: Any,
    expected: ConnectivityVerdict,
) -> None:
    def _fake_open(_host: str, port: int, **_kwargs: Any) -> _FakeSocket:
        return ssh_action() if port == 22 else http_action()

    monkeypatch.setattr("amd_gpu_lease.connectivity.open_tcp_or_proxy", _fake_open)
    report = probe_connectivity("198.51.100.42", ssh_port=22, http_port=80)
    assert report.verdict == expected


def test_probe_connectivity_check_http_false(monkeypatch: pytest.MonkeyPatch) -> None:
    called_ports: list[int] = []

    def _fake_open(_host: str, port: int, **_kwargs: Any) -> _FakeSocket:
        called_ports.append(port)
        return _FakeSocket(b"SSH-2.0-OpenSSH_9.6\r\n")

    monkeypatch.setattr("amd_gpu_lease.connectivity.open_tcp_or_proxy", _fake_open)
    report = probe_connectivity("198.51.100.42", ssh_port=2222, check_http=False)
    assert report.verdict == ConnectivityVerdict.SSH_READY
    assert called_ports == [2222]


def test_probe_connectivity_redacts_proxy_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "amd_gpu_lease.connectivity.open_tcp_or_proxy",
        lambda *_a, **_kw: _FakeSocket(b"SSH-2.0-OpenSSH_9.6\r\n"),
    )
    report = probe_connectivity(
        "198.51.100.42",
        ssh_port=22,
        proxy="socks5://user:supersecret@127.0.0.1:1080",
        check_http=False,
    )
    assert report.proxy == "socks5://127.0.0.1:1080"
    assert "supersecret" not in str(report.to_dict())
