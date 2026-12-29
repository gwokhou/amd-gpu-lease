# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SOCKS5/HTTP CONNECT proxy tunnels, stdio relay, and SSH runner."""

from __future__ import annotations

import os
import socket
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from amd_gpu_lease._proxy_stdio import relay_stdio
from amd_gpu_lease.connectivity import open_tcp_or_proxy
from amd_gpu_lease.ssh_runner import SubprocessSSHExecutor, run_process_bounded


def _start_tcp_server(handler: Any) -> tuple[int, threading.Thread, socket.socket]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(3.0)
    port = int(srv.getsockname()[1])

    def _run() -> None:
        try:
            conn, _ = srv.accept()
            conn.settimeout(3.0)
            with conn:
                handler(conn)
        except OSError:
            pass

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return port, thread, srv


@pytest.mark.parametrize("target", ["198.51.100.42", "gpu.example.internal"])
def test_open_tcp_or_proxy_socks5_success(target: str) -> None:
    seen: dict[str, Any] = {}

    def _socks5_ok(conn: socket.socket) -> None:
        greeting = conn.recv(16)
        seen["greeting"] = greeting
        conn.sendall(b"\x05\x00")
        req = conn.recv(256)
        seen["req"] = req
        conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x16")
        seen["payload"] = conn.recv(16)
        conn.sendall(b"SSH-2.0-Mock\r\n")

    port, thread, srv = _start_tcp_server(_socks5_ok)
    try:
        sock = open_tcp_or_proxy(
            target, 2222, proxy=f"socks5://127.0.0.1:{port}", timeout_s=2.0
        )
        with sock:
            sock.sendall(b"PING")
            assert sock.recv(64) == b"SSH-2.0-Mock\r\n"
    finally:
        thread.join(timeout=2.0)
        srv.close()

    assert seen["greeting"] == b"\x05\x01\x00"
    assert seen["payload"] == b"PING"
    expected_atyp = 1 if target == "198.51.100.42" else 3
    assert seen["req"][3] == expected_atyp
    assert struct.unpack("!H", seen["req"][-2:])[0] == 2222


def test_open_tcp_or_proxy_socks5_rejected() -> None:
    def _socks5_reject(conn: socket.socket) -> None:
        conn.recv(16)
        conn.sendall(b"\x05\xff")

    port, thread, srv = _start_tcp_server(_socks5_reject)
    try:
        with pytest.raises(OSError, match="rejected"):
            open_tcp_or_proxy(
                "198.51.100.42",
                22,
                proxy=f"socks5://127.0.0.1:{port}",
                timeout_s=2.0,
            )
    finally:
        thread.join(timeout=2.0)
        srv.close()


def test_open_tcp_or_proxy_http_connect_success_and_reject() -> None:
    def _http_ok(conn: socket.socket) -> None:
        req = conn.recv(1024)
        assert req.startswith(b"CONNECT 198.51.100.42:22 HTTP/1.1\r\n")
        conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        assert conn.recv(16) == b"HELLO"
        conn.sendall(b"WORLD")

    port, thread, srv = _start_tcp_server(_http_ok)
    try:
        with open_tcp_or_proxy(
            "198.51.100.42", 22, proxy=f"http://127.0.0.1:{port}", timeout_s=2.0
        ) as sock:
            sock.sendall(b"HELLO")
            assert sock.recv(16) == b"WORLD"
    finally:
        thread.join(timeout=2.0)
        srv.close()

    def _http_deny(conn: socket.socket) -> None:
        conn.recv(1024)
        conn.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")

    port2, thread2, srv2 = _start_tcp_server(_http_deny)
    try:
        with pytest.raises(OSError, match="403 Forbidden"):
            open_tcp_or_proxy(
                "198.51.100.42", 22, proxy=f"http://127.0.0.1:{port2}", timeout_s=2.0
            )
    finally:
        thread2.join(timeout=2.0)
        srv2.close()


def test_open_tcp_or_proxy_authenticated_socks5_and_http_connect() -> None:
    import base64

    seen_socks: dict[str, bytes] = {}

    def _socks5_auth(conn: socket.socket) -> None:
        seen_socks["greeting"] = conn.recv(16)
        conn.sendall(b"\x05\x02")
        seen_socks["auth"] = conn.recv(64)
        conn.sendall(b"\x01\x00")
        conn.recv(64)
        conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x16")
        conn.sendall(b"OK-SOCKS")

    port, thread, srv = _start_tcp_server(_socks5_auth)
    try:
        with open_tcp_or_proxy(
            "198.51.100.42",
            22,
            proxy=f"socks5://alice:s3cr3t@127.0.0.1:{port}",
            timeout_s=2.0,
        ) as sock:
            assert sock.recv(16) == b"OK-SOCKS"
    finally:
        thread.join(timeout=2.0)
        srv.close()

    assert seen_socks["greeting"] == b"\x05\x02\x00\x02"
    assert seen_socks["auth"] == b"\x01\x05alice\x06s3cr3t"

    expected_b64 = base64.b64encode(b"alice:s3cr3t").decode("ascii").encode("ascii")

    def _http_auth(conn: socket.socket) -> None:
        req = conn.recv(1024)
        assert b"Proxy-Authorization: Basic " + expected_b64 in req
        # Coalesce CONNECT response and tunneled payload into one TCP write.
        conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\nOK-HTTP")

    port2, thread2, srv2 = _start_tcp_server(_http_auth)
    try:
        with open_tcp_or_proxy(
            "198.51.100.42",
            22,
            proxy=f"http://alice:s3cr3t@127.0.0.1:{port2}",
            timeout_s=2.0,
        ) as sock:
            assert sock.recv(16) == b"OK-HTTP"
    finally:
        thread2.join(timeout=2.0)
        srv2.close()


def test_relay_stdio_bidirectional_and_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    def _echo_upper(conn: socket.socket) -> None:
        data = conn.recv(1024)
        conn.sendall(data.upper())
        conn.shutdown(socket.SHUT_WR)

    port, thread, srv = _start_tcp_server(_echo_upper)
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()

    class _FdProxy:
        def __init__(self, fd: int) -> None:
            self._fd = fd

        def fileno(self) -> int:
            return self._fd

    monkeypatch.setattr(sys, "stdin", _FdProxy(in_r))
    monkeypatch.setattr(sys, "stdout", _FdProxy(out_w))

    try:
        client_sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        os.write(in_w, b"hello-rocm")
        os.close(in_w)
        in_w = -1
        rc = relay_stdio(client_sock)
        assert rc == 0
        os.close(out_w)
        out_w = -1
        received = os.read(out_r, 1024)
        assert received == b"HELLO-ROCM"
    finally:
        for fd in (in_r, in_w, out_r, out_w):
            if fd >= 0:
                os.close(fd)
        thread.join(timeout=2.0)
        srv.close()


def test_subprocess_ssh_options_and_bounded_runner(tmp_path: Path) -> None:
    key = tmp_path / "id_ed25519"
    ex = SubprocessSSHExecutor(ssh_proxy="socks5://127.0.0.1:1080")
    opts = ex._base_ssh_options(key)
    joined = " ".join(opts)
    assert "BatchMode=yes" in joined
    assert "ForwardAgent=no" in joined
    assert "ServerAliveInterval=5" in joined
    assert "ServerAliveCountMax=6" in joined
    assert "amd_gpu_lease._proxy_stdio" in joined
    assert "socks5://127.0.0.1:1080" in joined

    ex_direct = SubprocessSSHExecutor(ssh_proxy=None)
    assert "ProxyCommand" not in " ".join(ex_direct._base_ssh_options(key))

    rc_to, _, _, timed_out = run_process_bounded(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout_s=0.15,
    )
    assert timed_out is True
    assert rc_to == 124

    rc_trunc, out, _, timed_out2 = run_process_bounded(
        [sys.executable, "-c", "print('A' * 200)"],
        timeout_s=5.0,
        output_limit_bytes=50,
    )
    assert timed_out2 is False
    assert rc_trunc == 0
    assert "truncated" in out


def test_ssh_executor_retries_pre_exec_handshake_errors_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import amd_gpu_lease.ssh_runner as ssh_mod

    now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    responses: list[tuple[int, str, str, bool]] = []
    invocations: list[list[str]] = []

    def _fake_bounded(
        argv: list[str], *, timeout_s: float, output_limit_bytes: int = 0
    ) -> tuple[int, str, str, bool]:
        del timeout_s, output_limit_bytes
        invocations.append(argv)
        return responses.pop(0)

    monkeypatch.setattr(ssh_mod, "run_process_bounded", _fake_bounded)
    ex = SubprocessSSHExecutor(sleep_fn=_sleep, clock_fn=_clock)
    key = tmp_path / "id_ed25519"

    # Pre-exec SOCKS5/SSH banner drops retry up to 3 attempts and succeed.
    responses[:] = [
        (
            255,
            "",
            "kex_exchange_identification: Connection closed by UNKNOWN port 65535",
            False,
        ),
        (255, "", "Connection closed by UNKNOWN port 65535", False),
        (0, "ok\n", "", False),
    ]
    res = ex.run_command("198.51.100.42", 2222, "echo hi", key_path=key, timeout_s=30.0)
    assert res.returncode == 0
    assert res.stdout == "ok\n"
    assert len(invocations) == 3
    assert sleeps == [1.0, 2.0]

    # Non-pre-exec remote SIGABRT and mid-session connection drops must NOT retry.
    invocations.clear()
    sleeps.clear()
    responses[:] = [(134, "", "HSA_STATUS_ERROR_MEMORY_FAULT", False)]
    res_abort = ex.run_command(
        "198.51.100.42", 2222, "./gpu", key_path=key, timeout_s=30.0
    )
    assert res_abort.returncode == 134
    assert len(invocations) == 1

    invocations.clear()
    responses[:] = [(255, "", "Shared connection to 198.51.100.42 closed.", False)]
    res_mid = ex.run_command(
        "198.51.100.42", 2222, "./gpu", key_path=key, timeout_s=30.0
    )
    assert res_mid.returncode == 255
    assert len(invocations) == 1

    # SCP retries transient rc=255 proxy resets, never missing-file errors.
    local_src = tmp_path / "bundle.tar.gz"
    local_src.write_bytes(b"payload")
    invocations.clear()
    sleeps.clear()
    responses[:] = [
        (255, "", "Connection closed by UNKNOWN port 65535", False),
        (0, "", "", False),
    ]
    ex.upload(
        "198.51.100.42",
        2222,
        local_src,
        "/root/lease_job/",
        key_path=key,
        timeout_s=30.0,
    )
    assert len(invocations) == 2
    assert sleeps == [1.0]

    invocations.clear()
    sleeps.clear()
    responses[:] = [
        (255, "", "Connection closed by UNKNOWN port 65535", False),
        (0, "", "", False),
    ]
    ex.download(
        "198.51.100.42",
        2222,
        "/root/lease_job/out.tar.gz",
        tmp_path / "dl" / "out.tar.gz",
        key_path=key,
        timeout_s=30.0,
    )
    assert len(invocations) == 2
    assert sleeps == [1.0]

    invocations.clear()
    responses[:] = [(1, "", "scp: /missing: No such file or directory", False)]
    with pytest.raises(RuntimeError, match="No such file or directory"):
        ex.download(
            "198.51.100.42",
            2222,
            "/missing",
            tmp_path / "dl" / "missing",
            key_path=key,
            timeout_s=30.0,
        )
    assert len(invocations) == 1

    # Proxy credentials echoed in ssh/scp stderr must be redacted.
    responses[:] = [
        (
            1,
            "",
            "ProxyCommand failed for socks5://alice:topsecret@127.0.0.1:1080",
            False,
        )
    ]
    res_redacted = ex.run_command(
        "198.51.100.42", 2222, "echo hi", key_path=key, timeout_s=30.0
    )
    assert "topsecret" not in res_redacted.stderr
    assert "***REDACTED***" in res_redacted.stderr
