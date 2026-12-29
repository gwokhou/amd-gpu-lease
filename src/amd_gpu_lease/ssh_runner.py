# SPDX-License-Identifier: Apache-2.0

"""Bounded SSH/SCP runner with process-group cleanup and optional proxy relay."""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from amd_gpu_lease.http_client import redact_embedded_credentials
from amd_gpu_lease.models import RemoteRunResult

_DEFAULT_OUTPUT_LIMIT_BYTES = 262144
_MAX_SSH_ATTEMPTS = 3
_PRE_EXEC_SSH_ERROR_MARKERS = (
    "kex_exchange_identification",
    "ssh_exchange_identification",
    "banner exchange",
    "connection closed by unknown",
    "proxy tunnel",
    "socks5",
)
_TRANSIENT_SCP_ERROR_MARKERS = (
    *_PRE_EXEC_SSH_ERROR_MARKERS,
    "connection closed",
    "connection reset",
    "broken pipe",
    "lost connection",
    "connection timed out",
    "operation timed out",
)
_PERMANENT_SCP_ERROR_MARKERS = (
    "no such file or directory",
    "permission denied",
    "not a directory",
)


def _is_pre_exec_ssh_error(rc: int, stderr: str, timed_out: bool) -> bool:
    """Return True only when SSH failed before remote command startup."""
    if timed_out or rc != 255:
        return False
    lower = stderr.lower()
    return any(marker in lower for marker in _PRE_EXEC_SSH_ERROR_MARKERS)


def _is_transient_scp_error(rc: int, stderr: str, timed_out: bool) -> bool:
    """Return True when SCP failed due to a transient transport or proxy drop."""
    if timed_out or rc == 0:
        return False
    lower = stderr.lower()
    if any(marker in lower for marker in _PERMANENT_SCP_ERROR_MARKERS):
        return False
    return rc == 255 or any(marker in lower for marker in _TRANSIENT_SCP_ERROR_MARKERS)


class RemoteExecutor(Protocol):
    """Injectable SSH execution interface for remote commands and transfers."""

    def wait_for_ssh(
        self,
        host: str,
        port: int,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> bool: ...

    def upload(
        self,
        host: str,
        port: int,
        local_path: Path,
        remote_path: str,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> None: ...

    def run_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> RemoteRunResult: ...

    def download(
        self,
        host: str,
        port: int,
        remote_path: str,
        local_path: Path,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> None: ...


def _truncate_text(raw: bytes | str | None, limit_bytes: int) -> str:
    if raw is None:
        return ""
    data = raw if isinstance(raw, bytes) else raw.encode("utf-8", errors="replace")
    if len(data) <= limit_bytes:
        return data.decode("utf-8", errors="replace")
    kept = data[:limit_bytes].decode("utf-8", errors="replace")
    return f"{kept}\n...[truncated {len(data) - limit_bytes} bytes]"


def run_process_bounded(
    argv: list[str],
    *,
    timeout_s: float,
    output_limit_bytes: int = _DEFAULT_OUTPUT_LIMIT_BYTES,
) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        stdout_b, stderr_b = proc.communicate()
    rc = 124 if timed_out else (proc.returncode if proc.returncode is not None else 1)
    return (
        rc,
        _truncate_text(stdout_b, output_limit_bytes),
        _truncate_text(stderr_b, output_limit_bytes),
        timed_out,
    )


class SubprocessSSHExecutor:
    """OpenSSH `ssh`/`scp` executor with process-group cleanup and proxy relay."""

    def __init__(
        self,
        *,
        user: str = "root",
        ssh_proxy: str | None = None,
        output_limit_bytes: int = _DEFAULT_OUTPUT_LIMIT_BYTES,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.user = user
        self.ssh_proxy = ssh_proxy
        self.output_limit_bytes = output_limit_bytes
        self._sleep = sleep_fn
        self._clock = clock_fn

    def _base_ssh_options(self, key_path: Path) -> list[str]:
        opts = [
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=5",
            "-o",
            "ServerAliveCountMax=6",
            "-o",
            "LogLevel=ERROR",
            "-i",
            str(key_path.expanduser()),
        ]
        if self.ssh_proxy:
            proxy_cmd = shlex.join(
                [
                    sys.executable,
                    "-m",
                    "amd_gpu_lease._proxy_stdio",
                    "--proxy",
                    self.ssh_proxy,
                    "%h",
                    "%p",
                ]
            )
            opts.extend(["-o", f"ProxyCommand={proxy_cmd}"])
        return opts

    def wait_for_ssh(
        self,
        host: str,
        port: int,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> bool:
        deadline = self._clock() + timeout_s
        while self._clock() < deadline:
            remaining = max(5.0, min(15.0, deadline - self._clock()))
            res = self.run_command(
                host,
                port,
                "true",
                key_path=key_path,
                timeout_s=remaining,
                user=user,
            )
            if res.returncode == 0 and not res.timed_out:
                return True
            if self._clock() >= deadline:
                break
            self._sleep(min(3.0, max(0.2, deadline - self._clock())))
        return False

    def run_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> RemoteRunResult:
        started = self._clock()
        deadline = started + timeout_s
        ssh_user = user or self.user
        argv = [
            "ssh",
            *self._base_ssh_options(key_path),
            "-p",
            str(port),
            f"{ssh_user}@{host}",
            command,
        ]
        rc = 1
        stdout = ""
        stderr = ""
        timed_out = False
        for attempt in range(1, _MAX_SSH_ATTEMPTS + 1):
            attempt_timeout = max(0.1, deadline - self._clock())
            rc, stdout, stderr, timed_out = run_process_bounded(
                argv,
                timeout_s=attempt_timeout,
                output_limit_bytes=self.output_limit_bytes,
            )
            if (
                attempt >= _MAX_SSH_ATTEMPTS
                or not _is_pre_exec_ssh_error(rc, stderr, timed_out)
                or self._clock() >= deadline
            ):
                break
            backoff = min(float(attempt), max(0.0, deadline - self._clock()))
            if backoff > 0.0:
                self._sleep(backoff)
        return RemoteRunResult(
            command=command,
            returncode=rc,
            stdout=redact_embedded_credentials(stdout),
            stderr=redact_embedded_credentials(stderr),
            duration_s=round(self._clock() - started, 3),
            timed_out=timed_out,
        )

    def _run_scp_with_retries(
        self,
        argv: list[str],
        *,
        op_name: str,
        timeout_s: float,
    ) -> None:
        deadline = self._clock() + timeout_s
        for attempt in range(1, _MAX_SSH_ATTEMPTS + 1):
            attempt_timeout = max(0.1, deadline - self._clock())
            rc, stdout, stderr, timed_out = run_process_bounded(
                argv,
                timeout_s=attempt_timeout,
                output_limit_bytes=self.output_limit_bytes,
            )
            if not timed_out and rc == 0:
                return
            if (
                attempt < _MAX_SSH_ATTEMPTS
                and _is_transient_scp_error(rc, stderr, timed_out)
                and self._clock() < deadline
            ):
                backoff = min(float(attempt), max(0.0, deadline - self._clock()))
                if backoff > 0.0:
                    self._sleep(backoff)
                continue
            detail = redact_embedded_credentials(stderr or stdout)
            raise RuntimeError(
                f"scp {op_name} failed (rc={rc}, timed_out={timed_out}): {detail}"
            )

    def upload(
        self,
        host: str,
        port: int,
        local_path: Path,
        remote_path: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> None:
        ssh_user = user or self.user
        argv = ["scp", *self._base_ssh_options(key_path), "-P", str(port)]
        if local_path.is_dir():
            argv.append("-r")
        argv.extend([str(local_path), f"{ssh_user}@{host}:{remote_path}"])
        self._run_scp_with_retries(argv, op_name="upload", timeout_s=timeout_s)

    def download(
        self,
        host: str,
        port: int,
        remote_path: str,
        local_path: Path,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> None:
        ssh_user = user or self.user
        local_path.parent.mkdir(parents=True, exist_ok=True)
        argv = [
            "scp",
            *self._base_ssh_options(key_path),
            "-P",
            str(port),
            "-r",
            f"{ssh_user}@{host}:{remote_path}",
            str(local_path),
        ]
        self._run_scp_with_retries(argv, op_name="download", timeout_s=timeout_s)
