# SPDX-License-Identifier: Apache-2.0

"""Loopback DevCloud for the CLI, installed SDK and detached process tests."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.fakes import FakeDevCloudTransport
from tests.test_state_machine import _setup_manager


@pytest.fixture
def local_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeDevCloudTransport]:
    # Ensure subprocesses use only this temporary configuration.
    for name in list(os.environ):
        if name.lower().endswith(("_proxy", "_token", "_api_key", "_api_url")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state-root"))
    monkeypatch.setenv("AMD_GPU_LEASE_PROVIDER", "devcloud")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    mgr, cloud, _, _ = _setup_manager(tmp_path)

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            # A different account cannot see or delete the original droplet.
            if self.path.startswith("/v2/droplets/") and (
                self.headers.get("Authorization") != "Bearer fake_local_only"
            ):
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            status, _, data = cloud.request(
                self.command, self.path, {}, self.rfile.read(length), 5.0
            )
            self.send_response(status)
            self.end_headers()
            self.wfile.write(data)

        do_POST = do_GET = do_DELETE = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        cloud.base_url = f"http://127.0.0.1:{server.server_port}"
        root = tmp_path / "cfg" / "amd-gpu-lease"
        root.mkdir(parents=True)
        (root / "config.json").write_text(
            json.dumps(
                {
                    "api_base_url": cloud.base_url,
                    "default_ssh_key_path": str(mgr.config.default_ssh_key_path),
                }
            )
        )
        creds = root / "credentials.env"
        creds.write_text("AMD_DEVCLOUD_TOKEN=fake_local_only\n")
        creds.chmod(0o600)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            yield cloud
        finally:
            server.shutdown()
            thread.join(timeout=3)
