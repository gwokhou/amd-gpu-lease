# SPDX-License-Identifier: Apache-2.0

"""Verify production entry points against an isolated loopback provider."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

import amd_gpu_lease as sdk
from amd_gpu_lease.cli import main
from amd_gpu_lease.models import utc_now
from tests.fakes import FakeDevCloudTransport


def _assert_watchdog_teardown(state: Path, run_id: str) -> None:
    archive = state / "archive" / f"{run_id}.json"
    deadline = time.monotonic() + 8
    while not archive.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert json.loads(archive.read_text())["state"] == "destroyed"


def test_shared_watchdog_defaults_and_cli_opt_out(
    local_cloud: FakeDevCloudTransport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = sdk.ProvisionSpec(project="preview")
    assert sdk.load_manager().plan_provision(spec)["watchdog_enabled"]
    assert not sdk.load_manager(watchdog=False).plan_provision(spec)["watchdog_enabled"]
    for flags, expected in [([], True), (["--no-watchdog"], False)]:
        assert main(["up", "--dry-run", "--json", *flags]) == 0
        assert json.loads(capsys.readouterr().out)["watchdog_enabled"] is expected
    assert not local_cloud.droplets


@pytest.mark.parametrize("change", ["token", "endpoint"])
def test_cli_cannot_confirm_absence_after_account_change(
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    local_cloud.transient_errors[("POST", "/v2/droplets")] = [504]
    mgr = sdk.load_manager(watchdog=False)
    with pytest.raises(sdk.ProviderAPIError):
        mgr.up(project="unknown")
    (lease,) = mgr.store.list_active()
    command = ["destroy", lease.run_id, "--confirm-absent", "--json"]
    with monkeypatch.context() as changed:
        if change == "token":
            changed.setenv("AMD_DEVCLOUD_TOKEN", "other-account")
        else:
            changed.setenv("AMD_DEVCLOUD_API_URL", local_cloud.base_url + "/different")
        assert main(command) == 1
        failure = json.loads(capsys.readouterr().out)
        assert failure["error_code"] == "LEASE_SCOPE_UNVERIFIED"
        assert not failure["safe_to_provision"]
        assert mgr.store.list_active() == [lease]
    assert main(command) == 0
    assert "account_scope" not in capsys.readouterr().out
    assert not mgr.store.list_active()
    assert not any(method == "DELETE" for method, _, _ in local_cloud.requests_log)


@pytest.mark.parametrize("min_fd", [0, 1024])
def test_detached_watchdog_outlives_sdk_and_uses_custom_paths(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    min_fd: int,
) -> None:
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit != resource.RLIM_INFINITY and soft_limit < min_fd + 32:
        pytest.skip("Insufficient file descriptor limit")
    state = tmp_path / "custom state"
    root = tmp_path / "custom cfg"
    (tmp_path / "cfg/amd-gpu-lease").rename(root)
    # Shorten just the parent's lease clock. The worker runs with real time.
    script = """
import os
import sys
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from amd_gpu_lease import ProvisionSpec, load_manager
from amd_gpu_lease.models import utc_now

root, state = map(Path, sys.argv[1:3])
mgr = load_manager("devcloud", config_path=root/"config.json",
                   credentials_path=root/"credentials.env", state_dir=state)
start = utc_now() - timedelta(seconds=58)
with (
    ExitStack() as files,
    patch("amd_gpu_lease.state_machine.utc_now", return_value=start),
):
    while files.enter_context(open(os.devnull, "rb")).fileno() < int(sys.argv[3]):
        pass
    rec = mgr.up_spec(ProvisionSpec(project="TTL", wait=False, ttl_minutes=1))
print(rec.run_id)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(root), str(state), str(min_fd)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    _assert_watchdog_teardown(state, proc.stdout.strip())
    assert not local_cloud.droplets
    assert [(m, p) for m, p, _ in local_cloud.requests_log][-2:] == [
        ("DELETE", "/v2/droplets/1001"),
        ("GET", "/v2/droplets/1001"),
    ]


def test_watchdog_child_startup_failure_rolls_back(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
) -> None:
    mgr = sdk.load_manager()
    # Parent already loaded credentials. Child cannot load them.
    mgr.config.credentials_path.unlink()
    with pytest.raises(RuntimeError, match="Watchdog failed to start"):
        mgr.up_spec(sdk.ProvisionSpec(project="failed-start", wait=False))
    assert not mgr.store.list_active()
    assert not local_cloud.droplets
    assert [m for m, _, _ in local_cloud.requests_log if m != "GET"] == [
        "POST",
        "DELETE",
    ]
    assert (
        "fake_local_only"
        not in next((mgr.config.state_dir / "watchdog").glob("*.log")).read_text()
    )


@pytest.mark.parametrize(
    "change", ["env-token", "file-token", "endpoint", "invalid-endpoint"]
)
def test_watchdog_rejects_changed_account_before_acknowledging(
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    mgr = sdk.load_manager()
    replacement = "second_account_secret"
    if change == "env-token":
        monkeypatch.setenv("AMD_DEVCLOUD_TOKEN", replacement)
    elif change == "file-token":
        mgr.config.credentials_path.write_text(f"AMD_DEVCLOUD_TOKEN={replacement}\n")
    elif change == "invalid-endpoint":
        monkeypatch.setenv("AMD_DEVCLOUD_API_URL", f"http://user:{replacement}@invalid")
    else:
        monkeypatch.setenv("AMD_DEVCLOUD_API_URL", local_cloud.base_url + "/different")

    try:
        with pytest.raises(RuntimeError, match="Watchdog failed to start"):
            mgr.up_spec(sdk.ProvisionSpec(project="changed-account", wait=False))
        assert not mgr.store.list_active()
        assert not local_cloud.droplets
        assert [
            method for method, _, _ in local_cloud.requests_log if method != "GET"
        ] == ["POST", "DELETE"]
        for file in mgr.config.state_dir.rglob("*"):
            if file.is_file():
                assert replacement not in file.read_text()
                assert "fake_local_only" not in file.read_text()
    finally:
        for lease in mgr.store.list_active():
            mgr.destroy(lease.run_id)


@pytest.mark.parametrize(
    "team_case", ["auto-changed", "explicit-changed", "auto-stable"]
)
def test_watchdog_checks_and_reuses_the_effective_hotaisle_team(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
    team_case: str,
) -> None:
    monkeypatch.setenv("HOTAISLE_API_URL", local_cloud.base_url)
    monkeypatch.setenv("HOTAISLE_API_KEY", "fake_hotaisle_key")
    if team_case != "explicit-changed":
        monkeypatch.delenv("HOTAISLE_TEAM", raising=False)
    else:
        monkeypatch.setenv("HOTAISLE_TEAM", "first")
    pub = (tmp_path / "id_ed25519.pub").read_text()
    path = "/teams/first/virtual_machines/"
    requests: list[tuple[str, str]] = []

    def request(
        method: str, url: str, headers: dict[str, str], body: bytes, timeout_s: float
    ) -> tuple[int, dict[str, str], bytes]:
        requests.append((method, url))
        if url == "/teams/":
            changed = team_case == "auto-changed" and ("POST", path) in requests
            team = "second" if changed else "first"
            return local_cloud._json_resp(200, {"teams": [{"handle": team}]})
        if url == path + "available/":
            specs = {"gpus": [{"model": "MI300X", "count": 1}]}
            return local_cloud._json_resp(200, {"available": [{"Specs": specs}]})
        if url == "/user/ssh_keys/":
            return local_cloud._json_resp(200, {"keys": [{"authorized_key": pub}]})
        if url == path and method == "GET":
            return local_cloud._json_resp(200, {"items": []})
        if url == path and method == "POST":
            return local_cloud._json_resp(
                201, {"deployment_id": "vm-1", "name": json.loads(body)["name"]}
            )
        if url == path + "vm-1/" and method == "DELETE":
            return local_cloud._json_resp(204)
        return local_cloud._json_resp(404)

    monkeypatch.setattr(local_cloud, "request", request)
    mgr = sdk.load_manager("hotaisle")
    if team_case == "explicit-changed":
        monkeypatch.setenv("HOTAISLE_TEAM", "second")
    spec = sdk.ProvisionSpec(project="team-check", wait=False, ttl_minutes=1)
    try:
        if team_case == "auto-stable":
            start = utc_now() - timedelta(seconds=59)
            monkeypatch.setattr("amd_gpu_lease.state_machine.utc_now", lambda: start)
            lease = mgr.up_spec(spec)
            _assert_watchdog_teardown(mgr.config.state_dir, lease.run_id)
            assert requests.count(("GET", "/teams/")) == 2
        else:
            with pytest.raises(RuntimeError, match="Watchdog failed to start"):
                mgr.up_spec(spec)
        assert not mgr.store.list_active()
        assert ("DELETE", path + "vm-1/") in requests
        assert all("/teams/second/" not in url for _, url in requests)
    finally:
        for lease in mgr.store.list_active():
            mgr.destroy(lease.run_id)
