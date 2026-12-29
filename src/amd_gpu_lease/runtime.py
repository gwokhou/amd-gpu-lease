# SPDX-License-Identifier: Apache-2.0

"""Production manager construction shared by SDK and CLI."""

from __future__ import annotations

import hmac
import json
import os
import selectors
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from amd_gpu_lease.config import LeaseConfig, load_config, load_token
from amd_gpu_lease.models import FailureGuidance, LeaseRecord, LeaseRuntimeError
from amd_gpu_lease.providers import ProviderBackend, build_provider_client
from amd_gpu_lease.providers.hotaisle import HotAisleProvider
from amd_gpu_lease.state_machine import LeaseManager


def load_manager(
    provider: str | None = None,
    *,
    config_path: Path | None = None,
    credentials_path: Path | None = None,
    state_dir: Path | None = None,
    watchdog: bool = True,
) -> LeaseManager:
    """Load a CLI-compatible manager with a required detached watchdog by default."""
    cfg = load_config(config_path, credentials_path, state_dir, provider=provider)
    token, warnings = load_token(cfg.credentials_path, provider=cfg.provider)
    manager = build_manager(cfg, token, warnings)
    if not watchdog:
        manager.watchdog_launcher = None
    return manager


def build_manager(cfg: LeaseConfig, token: str, warnings: list[str]) -> LeaseManager:
    client = build_provider_client(cfg, token)
    manager = LeaseManager(cfg, client, warnings=warnings)

    def launch(record: LeaseRecord) -> None:
        tags = account_tags(cfg, token, record.run_id, client)
        _launch_watchdog(cfg, record, b"".join(tags))

    manager.watchdog_launcher = launch
    return manager


def account_tags(
    cfg: LeaseConfig, token: str, run_id: str, client: ProviderBackend
) -> Iterator[bytes]:
    """Verify credentials and endpoint before team discovery can send a request."""
    key = token.strip().encode()
    scope = [run_id, cfg.provider, cfg.api_base_url]
    yield hmac.digest(key, json.dumps(scope).encode(), "sha256")
    if isinstance(client, HotAisleProvider):
        yield hmac.digest(
            key, json.dumps([*scope, client.resolve_team()]).encode(), "sha256"
        )


def _launch_watchdog(cfg: LeaseConfig, record: LeaseRecord, tags: bytes) -> None:
    log_dir = cfg.state_dir / "watchdog"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{record.run_id}.log"
    # Pass paths, never credential values. The child must have loaded the exact
    # saved lease and credentials before we can safely return a paid instance.
    argv = [
        sys.executable,
        "-m",
        "amd_gpu_lease._watchdog",
        record.provider,
        record.run_id,
        str(cfg.config_path.absolute()),
        str(cfg.credentials_path.absolute()),
        str(cfg.state_dir.absolute()),
    ]
    # Prefill the private pipe before spawning. Even if the parent dies just
    # after Popen, the child can still check its identity and enforce the TTL.
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as identity:
        with os.fdopen(writer, "wb") as output:
            output.write(tags)
        with log_path.open("ab") as log:
            proc = subprocess.Popen(
                argv,
                stdin=identity,
                stdout=subprocess.PIPE,
                stderr=log,
                start_new_session=True,
                close_fds=True,
            )
    assert proc.stdout is not None
    with proc.stdout as pipe, selectors.DefaultSelector() as selector:
        selector.register(pipe, selectors.EVENT_READ)
        if not selector.select(timeout=10.0) or pipe.read(1) != b"1":
            raise LeaseRuntimeError(
                f"Watchdog failed to start for {record.run_id}; see {log_path}",
                guidance=FailureGuidance(
                    error_code="WATCHDOG_STARTUP_FAILED",
                    retryable=True,
                    safe_to_provision=False,
                    next_action=(
                        f"Inspect {log_path} and verify host/credentials before "
                        f"checking 'amd-gpu-lease status --provider {record.provider} "
                        "--json'."
                    ),
                ),
            )
