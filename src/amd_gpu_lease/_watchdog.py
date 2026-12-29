# SPDX-License-Identifier: Apache-2.0

"""Detached TTL worker. Only its startup acknowledgement goes to stdout."""

from __future__ import annotations

import contextlib
import hmac
import os
import sys
from pathlib import Path

from amd_gpu_lease.config import load_config, load_token
from amd_gpu_lease.providers import build_provider_client
from amd_gpu_lease.runtime import account_tags
from amd_gpu_lease.state_machine import LeaseManager


def _verified_manager(
    provider: str, run_id: str, config: str, credentials: str, state: str
) -> LeaseManager:
    cfg = load_config(
        provider=provider,
        config_path=Path(config),
        credentials_path=Path(credentials),
        state_dir=Path(state),
    )
    token, warnings = load_token(cfg.credentials_path, provider=provider)
    client = build_provider_client(cfg, token)
    for tag in account_tags(cfg, token, run_id, client):
        if not hmac.compare_digest(sys.stdin.buffer.read(len(tag)), tag):
            raise SystemExit("Watchdog account settings changed. Reload the manager.")
    # Use exactly the values just verified, without a second config/token read.
    return LeaseManager(cfg, client, warnings=warnings)


def main() -> None:
    provider, run_id, config, credentials, state = sys.argv[1:]
    try:
        manager = _verified_manager(provider, run_id, config, credentials, state)
    except Exception as exc:
        # Config errors can include raw URLs with embedded credentials.
        raise SystemExit(
            f"Watchdog account setup failed ({type(exc).__name__}). "
            "Check credentials, API endpoint and team, then reload the manager."
        ) from None
    lease = manager.store.load(run_id)
    if lease is None or lease.provider != provider:
        raise RuntimeError(f"Watchdog could not find {provider} lease {run_id}")
    # The parent may have died between creating the instance and receiving
    # this acknowledgement. The child still has to honor the TTL.
    with contextlib.suppress(BrokenPipeError):
        os.write(1, b"1")
    print(manager.watchdog(run_id), file=sys.stderr)


if __name__ == "__main__":
    main()
