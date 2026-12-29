# SPDX-License-Identifier: Apache-2.0

"""Tests for polling resilience, TTL watchdog, hooks, and in-container runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from amd_gpu_lease.artifacts import PROBE_MARKER, harvest_expected_artifacts
from amd_gpu_lease.cli import main
from amd_gpu_lease.http_client import ProviderAPIError, ProviderAuthError
from amd_gpu_lease.models import (
    ArtifactItemStatus,
    ExpectedArtifact,
    LeaseRecord,
    LeaseState,
    RemoteRunResult,
)
from amd_gpu_lease.state_machine import (
    ProvisionSpec,
    RunJobSpec,
    _wrap_in_container,
)
from tests.fakes import FakeSSHExecutor
from tests.test_state_machine import _setup_manager


def test_wait_active_tolerates_transient_errors_but_not_auth_errors(
    tmp_path: Path,
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    rec = mgr.up_spec(ProvisionSpec(project="x", wait=False))
    assert rec.instance_id is not None
    path = ("GET", f"/v2/droplets/{rec.instance_id}")

    # More failures than one client retry cycle: polling must still recover.
    tr.transient_errors[path] = [ProviderAPIError(None, "Transport error: eof")] * 5
    active = mgr._wait_active(rec)
    assert active.state == LeaseState.PROBING
    assert active.public_ip == "198.51.100.42"

    # Authorization failures are never treated as transient.
    tr.transient_errors[path] = [403]
    with pytest.raises(ProviderAuthError):
        mgr._wait_active(rec)


def test_destroy_confirmation_survives_transient_poll_errors(tmp_path: Path) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="x")
    assert lease.instance_id is not None
    path = ("GET", f"/v2/droplets/{lease.instance_id}")
    tr.transient_errors[path] = [ProviderAPIError(None, "Transport error: eof")] * 4
    done = mgr.destroy(lease.run_id, skip_salvage=True)
    assert isinstance(done, LeaseRecord)
    assert done.state == LeaseState.DESTROYED
    assert tr.droplets == {}


def test_watchdog_destroys_expired_lease_and_exits_when_gone(tmp_path: Path) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="x")

    # Not expired: watchdog keeps polling until someone else removes the lease.
    polls: list[float] = []

    def _sleep_then_destroy(seconds: float) -> None:
        polls.append(seconds)
        mgr.destroy(lease.run_id, skip_salvage=True)

    mgr._sleep = _sleep_then_destroy
    assert mgr.watchdog(lease.run_id, poll_s=30.0) == "gone"
    assert len(polls) == 1 and 1.0 <= polls[0] <= 30.0
    assert tr.droplets == {}

    # Expired TTL: watchdog performs the destroy itself.
    lease2 = mgr.up(project="y")
    expired = LeaseRecord.from_dict(
        {**lease2.to_dict(), "ttl_deadline": "2000-01-01T00:00:00Z"}
    )
    mgr.store.save(expired)
    mgr._sleep = lambda _s: pytest.fail("must not sleep when already expired")
    assert mgr.watchdog(lease2.run_id) == "destroyed"
    assert tr.droplets == {}
    assert mgr.store.list_active() == []

    assert mgr.watchdog("never-existed") == "gone"


def test_on_provisioned_hook_fires_once_and_never_blocks(tmp_path: Path) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    seen: list[str] = []
    mgr.on_provisioned = lambda rec: seen.append(rec.run_id)
    lease = mgr.up(project="x")
    assert seen == [lease.run_id]
    mgr.destroy(lease.run_id, skip_salvage=True)

    def _boom(_rec: LeaseRecord) -> None:
        raise OSError("spawn failed")

    mgr.on_provisioned = _boom
    lease2 = mgr.up(project="y")
    assert lease2.state == LeaseState.READY
    assert any("spawn failed" in w for w in mgr.warnings)
    mgr.destroy(lease2.run_id, skip_salvage=True)
    assert tr.droplets == {}


def test_cli_no_watchdog_flag_and_watchdog_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, _, _, _ = _setup_manager(tmp_path)
    spawned: list[str] = []
    mgr.on_provisioned = lambda rec: spawned.append(rec.run_id)

    assert main(["up", "--project", "p", "--no-watchdog", "--json"], manager=mgr) == 0
    first = json.loads(capsys.readouterr().out)
    assert spawned == []
    mgr.destroy(first["run_id"], skip_salvage=True)

    mgr.on_provisioned = lambda rec: spawned.append(rec.run_id)
    assert main(["up", "--project", "p", "--json"], manager=mgr) == 0
    second = json.loads(capsys.readouterr().out)
    assert spawned == [second["run_id"]]
    mgr.destroy(second["run_id"], skip_salvage=True)

    assert main(["watchdog", second["run_id"], "--json"], manager=mgr) == 0
    assert json.loads(capsys.readouterr().out)["watchdog"] == "gone"


def test_in_container_wraps_command_and_validates_name(tmp_path: Path) -> None:
    wrapped = _wrap_in_container("rocm", "/root/lease_job", "bash run.sh")
    assert 'MAX_JOBS="$ncpu"' in wrapped
    assert 'CMAKE_BUILD_PARALLEL_LEVEL="$ncpu"' in wrapped
    assert (
        'docker exec -e MAX_JOBS="$ncpu" -e CMAKE_BUILD_PARALLEL_LEVEL="$ncpu" '
        "-w /root/lease_job rocm bash -lc 'bash run.sh'" in wrapped
    )
    assert "docker cp /root/lease_job/. rocm:/root/lease_job" in wrapped
    assert "docker cp rocm:/root/lease_job/. /root/lease_job" in wrapped
    assert wrapped.endswith("exit $rc")

    ex = FakeSSHExecutor()
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="c"),
        RunJobSpec(command="python3 -c 'print(1)'", in_container="rocm"),
    )
    assert outcome.ok is True
    cmds = [c[1][2] for c in ex.calls if c[0] == "run_command"]
    assert any(
        'MAX_JOBS="$ncpu"' in c and "-w /root/lease_job rocm bash -lc" in c
        for c in cmds
    )
    assert tr.droplets == {}

    with pytest.raises(ValueError, match="Invalid container name"):
        mgr.run_ephemeral(
            ProvisionSpec(project="c"),
            RunJobSpec(command="true", in_container="rocm; rm -rf /"),
        )
    assert tr.droplets == {}


def test_missing_is_inferred_when_probe_has_no_python3(tmp_path: Path) -> None:
    class _NoPython(FakeSSHExecutor):
        def run_command(self, *args: object, **kwargs: object) -> RemoteRunResult:
            return RemoteRunResult(
                command="probe",
                returncode=127,
                stdout="",
                stderr="python3: not found",
                duration_s=0.0,
            )

        def download(self, host: str, port: int, remote_path: str, *a, **kw) -> None:
            raise RuntimeError(f"scp: {remote_path}: No such file or directory")

    report = harvest_expected_artifacts(
        _NoPython(),
        host="198.51.100.42",
        port=2222,
        key_path=tmp_path / "k",
        artifact_dir=tmp_path / "out",
        expected=(ExpectedArtifact("/root/a.json", "a.json"),),
    )
    assert report.items[0].status == ArtifactItemStatus.MISSING


def test_destroy_uses_lease_remote_dir_for_relative_salvage_paths(
    tmp_path: Path,
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    ex.remote_files = {"/data/job/extra.txt": b"payload"}
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    out = tmp_path / "salvage"
    lease = mgr.up_spec(
        ProvisionSpec(
            project="rd",
            artifact_dir=out,
            expected_artifacts=("/data/job/main.txt",),
            remote_dir="/data/job",
        )
    )
    assert lease.remote_dir == "/data/job"
    done = mgr.destroy(lease.run_id, salvage_artifacts=("extra.txt",))
    assert isinstance(done, LeaseRecord)
    assert (out / "extra.txt").read_bytes() == b"payload"
    assert tr.droplets == {}


def test_in_container_timeout_and_watchdog_sync_container_before_salvage(
    tmp_path: Path,
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    ex.remote_files = {"/root/lease_job/partial.json": b'{"ok":true}'}
    wrapped = _wrap_in_container("rocm", "/root/lease_job", "sleep 999")
    ex.command_results[wrapped] = RemoteRunResult(
        command=wrapped,
        returncode=124,
        stdout="",
        stderr="",
        duration_s=10.0,
        timed_out=True,
    )
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    out_dir = tmp_path / "timeout_out"
    outcome = mgr.run_ephemeral(
        ProvisionSpec(
            project="c",
            artifact_dir=out_dir,
            expected_artifacts=("/root/lease_job/partial.json",),
        ),
        RunJobSpec(command="sleep 999", in_container="rocm"),
    )
    assert outcome.ok is False
    assert (out_dir / "partial.json").read_bytes() == b'{"ok":true}'
    cmds = [c[1][2] for c in ex.calls if c[0] == "run_command"]
    sync_idx = next(
        i
        for i, cmd in enumerate(cmds)
        if "docker cp rocm:/root/lease_job/. /root/lease_job" in cmd
        and PROBE_MARKER not in cmd
    )
    probe_idx = next(i for i, cmd in enumerate(cmds) if PROBE_MARKER in cmd)
    assert sync_idx < probe_idx
    assert tr.droplets == {}

    ex2 = FakeSSHExecutor()
    ex2.use_remote_fs = True
    ex2.remote_files = {"/root/lease_job/wd.json": b'{"wd":1}'}
    wd_case = tmp_path / "wd_case"
    wd_case.mkdir()
    mgr2, tr2, _, _ = _setup_manager(wd_case, executor=ex2)
    wd_out = tmp_path / "wd_out"
    lease = mgr2.up_spec(
        ProvisionSpec(
            project="w",
            artifact_dir=wd_out,
            expected_artifacts=("/root/lease_job/wd.json",),
            in_container="rocm",
        )
    )
    assert lease.in_container == "rocm"
    loaded = mgr2.store.load(lease.run_id)
    assert loaded is not None and loaded.in_container == "rocm"
    expired = LeaseRecord.from_dict(
        {**lease.to_dict(), "ttl_deadline": "2000-01-01T00:00:00Z"}
    )
    mgr2.store.save(expired)
    mgr2._sleep = lambda _s: pytest.fail("must not sleep when expired")
    assert mgr2.watchdog(lease.run_id) == "destroyed"
    assert (wd_out / "wd.json").read_bytes() == b'{"wd":1}'
    cmds2 = [c[1][2] for c in ex2.calls if c[0] == "run_command"]
    sync_idx2 = next(
        i
        for i, cmd in enumerate(cmds2)
        if "docker cp rocm:/root/lease_job/. /root/lease_job" in cmd
    )
    probe_idx2 = next(i for i, cmd in enumerate(cmds2) if PROBE_MARKER in cmd)
    assert sync_idx2 < probe_idx2
    assert tr2.droplets == {}


def test_custom_manager_previews_no_watchdog_and_rolls_back_required_spawn_failure(
    tmp_path: Path,
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    spec = ProvisionSpec(project="guarded", wait=False)
    assert not mgr.plan_provision(spec)["watchdog_enabled"]
    mgr.on_provisioned = lambda record: None
    assert not mgr.plan_provision(spec)["watchdog_enabled"]

    def failed_launch(_record: LeaseRecord) -> None:
        raise OSError("watchdog not ready")

    mgr.watchdog_launcher = failed_launch
    assert mgr.plan_provision(spec)["watchdog_enabled"]
    with pytest.raises(OSError, match="watchdog not ready"):
        mgr.up_spec(spec)
    assert not tr.droplets and not mgr.store.list_active()
    assert [m for m, _, _ in tr.requests_log if m != "GET"] == ["POST", "DELETE"]
