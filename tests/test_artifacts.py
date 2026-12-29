# SPDX-License-Identifier: Apache-2.0

"""Tests for manifest-driven artifact harvesting, salvage, and disclosure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from amd_gpu_lease.artifacts import (
    MAX_EXPECTED_ARTIFACTS,
    hash_local_artifact,
    normalize_expected_artifacts,
    parse_expect_spec,
)
from amd_gpu_lease.cli import main
from amd_gpu_lease.models import (
    MANAGED_BY_TAG,
    ArtifactAuditStatus,
    ArtifactItemStatus,
    ExpectedArtifact,
    LeaseRecord,
    LeaseState,
    RemoteRunResult,
)
from amd_gpu_lease.state_machine import ProvisionSpec, RunJobSpec
from tests.fakes import FakeSSHExecutor
from tests.test_state_machine import _setup_manager


def test_parse_and_normalize_expected_artifacts_and_bounds(tmp_path: Path) -> None:
    art_dir = tmp_path / "artifacts"
    resolved_dir, items = normalize_expected_artifacts(
        artifact_dir=art_dir,
        expected=(
            "out/step1/metrics.json",
            "out/step2/metrics.json:optional",
            "logs/custom.log=/var/log/syslog:optional",
        ),
        remote_dir="/root/lease_job",
    )
    assert resolved_dir == art_dir
    assert [x.remote_path for x in items] == [
        "/root/lease_job/out/step1/metrics.json",
        "/root/lease_job/out/step2/metrics.json",
        "/var/log/syslog",
    ]
    assert [x.local_relpath for x in items] == [
        "metrics.json",
        "step2_metrics.json",
        "logs/custom.log",
    ]
    assert [x.required for x in items] == [True, False, False]

    # Bounded accepted count (MAX_EXPECTED_ARTIFACTS) vs rejected excessive count
    _, max_ok = normalize_expected_artifacts(
        artifact_dir=art_dir,
        expected=[f"/tmp/f_{idx}.json" for idx in range(MAX_EXPECTED_ARTIFACTS)],
    )
    assert len(max_ok) == MAX_EXPECTED_ARTIFACTS
    with pytest.raises(ValueError, match="Expected artifact count"):
        normalize_expected_artifacts(
            artifact_dir=art_dir,
            expected=[
                f"/tmp/f_{idx}.json" for idx in range(MAX_EXPECTED_ARTIFACTS + 1)
            ],
        )

    for bad_spec in ("../escape.json=/tmp/a", "/"):
        with pytest.raises(ValueError):
            parse_expect_spec(bad_spec)

    # A remote path that merely contains "=" is not split into local=remote.
    eq = parse_expect_spec("/data/run=1/result.json")
    assert eq.remote_path == "/data/run=1/result.json"
    assert eq.local_relpath == "result.json"
    split = parse_expect_spec("out/r.json=/data/run=1/result.json")
    assert (split.local_relpath, split.remote_path) == (
        "out/r.json",
        "/data/run=1/result.json",
    )

    with pytest.raises(ValueError, match="artifact_dir is required"):
        normalize_expected_artifacts(expected=("/tmp/a.json",))

    # Symlink escape check during local hashing
    art_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    symlink_target = art_dir / "link.txt"
    symlink_target.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        hash_local_artifact(symlink_target, root_dir=art_dir)


def test_mode_a_failure_salvages_partial_artifacts_with_per_item_disclosure(
    tmp_path: Path,
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    smoke_bytes = b'{"case":1,"ok":true}\n'
    log_bytes = b"step 1 ok\nfatal error on step 2\n"
    ex.remote_files = {
        "/root/lease_job/out/smoke.json": smoke_bytes,
        "/root/lease_job/out/empty.json": b"",
        "/root/lease_job/out/run.log": log_bytes,
    }
    ex.command_results["bash bench.sh"] = RemoteRunResult(
        command="bash bench.sh",
        returncode=2,
        stdout="step 1 ok\n",
        stderr="step 2 crashed\n",
        duration_s=4.2,
    )

    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    art_dir = tmp_path / "salvaged_a"
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="bench"),
        RunJobSpec(
            command="bash bench.sh",
            task_summary="calibrate mi300x gemm",
            artifact_dir=art_dir,
            expected_artifacts=(
                "out/smoke.json",
                "out/empty.json",
                "out/full.json",
                "out/run.log:optional",
            ),
        ),
    )

    assert outcome.ok is False
    assert tr.droplets == {}
    assert outcome.lease.state == LeaseState.DESTROYED
    assert outcome.artifact_status == ArtifactAuditStatus.PARTIAL
    assert outcome.pulled_to == str(art_dir)
    assert outcome.artifact_audit is not None
    assert outcome.artifact_audit.salvage_mode is True
    assert "Remote rc=2" in outcome.artifact_audit.disclosure
    assert "full.json" in outcome.artifact_audit.disclosure
    assert "empty.json" in outcome.artifact_audit.disclosure

    by_rel = {Path(item.local_path).name: item for item in outcome.artifact_audit.items}
    assert by_rel["smoke.json"].status == ArtifactItemStatus.PRESENT
    assert by_rel["smoke.json"].size_bytes == len(smoke_bytes)
    assert by_rel["smoke.json"].sha256 == hashlib.sha256(smoke_bytes).hexdigest()
    assert (art_dir / "smoke.json").read_bytes() == smoke_bytes

    assert by_rel["empty.json"].status == ArtifactItemStatus.EMPTY
    assert by_rel["empty.json"].size_bytes == 0
    assert by_rel["full.json"].status == ArtifactItemStatus.MISSING
    assert by_rel["run.log"].status == ArtifactItemStatus.PRESENT
    assert (art_dir / "run.log").read_bytes() == log_bytes

    # Missing file was skipped via probe without calling scp download on it
    downloaded_remotes = [c[1][2] for c in ex.calls if c[0] == "download"]
    assert "/root/lease_job/out/full.json" not in downloaded_remotes

    # Archived lease JSON retains task_summary, expected_artifacts, and artifact_audit
    archived_path = mgr.store.archive_dir / f"{outcome.lease.run_id}.json"
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    assert archived["task_summary"] == "calibrate mi300x gemm"
    assert len(archived["expected_artifacts"]) == 4
    assert archived["artifact_audit"]["status"] == "partial"


def test_mode_a_silent_missing_required_and_verify_failure(tmp_path: Path) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)

    # Case 1: command exits 0, but required file was never written -> fails closed
    art_dir1 = tmp_path / "silent_missing"
    out1 = mgr.run_ephemeral(
        ProvisionSpec(project="bench"),
        RunJobSpec(
            command="echo ok",
            artifact_dir=art_dir1,
            expected_artifacts=("out/summary.json",),
        ),
    )
    assert out1.ok is False
    assert out1.artifact_status == ArtifactAuditStatus.NONE_SALVAGED
    assert tr.droplets == {}

    # Case 2: required directory present, but local --verify rejects it -> verify_failed
    ex.remote_files = {
        "/root/lease_job/out/traces": {"t0.json": b"{truncated"},
    }
    art_dir2 = tmp_path / "verify_fail"
    out2 = mgr.run_ephemeral(
        ProvisionSpec(project="bench"),
        RunJobSpec(
            command="echo ok",
            artifact_dir=art_dir2,
            expected_artifacts=("out/traces",),
            verify_command="exit 3",
        ),
    )
    assert out2.ok is False
    assert out2.artifact_status == ArtifactAuditStatus.VERIFY_FAILED
    assert out2.artifact_audit is not None
    assert out2.artifact_audit.items[0].kind == "dir"
    assert out2.artifact_audit.items[0].file_count == 1
    assert "VERIFY FAILED" in out2.artifact_audit.disclosure
    assert tr.droplets == {}


def test_mode_b_cli_up_persists_manifest_and_destroy_salvages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    art_dir = tmp_path / "mode_b_out"

    rc_up = main(
        [
            "up",
            "--project",
            "tune-attn",
            "--task",
            "multi-round attention tuning",
            "--artifact-dir",
            str(art_dir),
            "--expect",
            "round1.json",
            "--expect",
            "round2.json",
            "--json",
        ],
        manager=mgr,
    )
    assert rc_up == 0
    up_payload = json.loads(capsys.readouterr().out)
    run_id = up_payload["run_id"]
    assert up_payload["task_summary"] == "multi-round attention tuning"
    assert len(up_payload["expected_artifacts"]) == 2

    # Simulate round 1 succeeding and an extra crash log being written before teardown
    ex.remote_files = {
        "/root/lease_job/round1.json": b'{"tflops":412.5}',
        "/var/log/kern_tail.log": b"gpu page fault",
    }
    rc_dest = main(
        [
            "destroy",
            run_id,
            "--expect",
            "kern_tail.log=/var/log/kern_tail.log:optional",
            "--json",
        ],
        manager=mgr,
    )
    assert rc_dest == 0
    dest_payload = json.loads(capsys.readouterr().out)
    assert dest_payload["state"] == "destroyed"
    assert tr.droplets == {}
    audit = dest_payload["artifact_audit"]
    assert audit["status"] == "partial"
    statuses = {Path(i["local_path"]).name: i["status"] for i in audit["items"]}
    assert statuses == {
        "round1.json": "present",
        "round2.json": "missing",
        "kern_tail.log": "present",
    }
    assert (art_dir / "round1.json").read_bytes() == b'{"tflops":412.5}'
    assert (art_dir / "kern_tail.log").read_bytes() == b"gpu page fault"


def test_mode_c_context_manager_and_reap_salvage_and_ssh_blackhole(
    tmp_path: Path,
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    ex.remote_files = {"/root/lease_job/partial.json": b'{"step":1}'}
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)

    # Mode C: exception inside `with mgr.lease(...)` salvages partial.json
    art_c = tmp_path / "mode_c"
    spec_c = ProvisionSpec(
        project="ctx-salvage",
        artifact_dir=art_c,
        expected_artifacts=("partial.json",),
    )
    with pytest.raises(RuntimeError, match="abort mid-tuning"), mgr.lease(spec_c) as n:
        run_id_c = n.run_id
        raise RuntimeError("abort mid-tuning")
    assert tr.droplets == {}
    assert (art_c / "partial.json").read_bytes() == b'{"step":1}'
    arch_c = json.loads(
        (mgr.store.archive_dir / f"{run_id_c}.json").read_text(encoding="utf-8")
    )
    assert arch_c["artifact_audit"]["status"] == "partial"
    assert "abort mid-tuning" in arch_c["artifact_audit"]["disclosure"]

    # Unreachable SSH during expired reap: discloses unreachable & deletes droplet
    ex.ssh_unreachable_on_probe = True
    tr.droplets[4001] = {
        "id": 4001,
        "name": "hung-vm",
        "status": "active",
        "size_slug": "gpu-mi300x1-192gb-devcloud",
        "networks": {"v4": [{"type": "public", "ip_address": "198.51.100.99"}]},
        "tags": [MANAGED_BY_TAG, "project:hung", "run:run-hung"],
    }
    art_hung = tmp_path / "hung_out"
    mgr.store.save(
        LeaseRecord(
            run_id="run-hung",
            project="hung",
            state=LeaseState.RUNNING,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2026-11-20T00:30:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="hung-vm",
            tags=(MANAGED_BY_TAG, "project:hung", "run:run-hung"),
            instance_id=4001,
            public_ip="198.51.100.99",
            artifact_dir=str(art_hung),
            expected_artifacts=(
                ExpectedArtifact(
                    remote_path="/root/lease_job/trace.json",
                    local_relpath="trace.json",
                    required=True,
                ),
            ),
        )
    )
    reap_res = mgr.reap(project="hung")
    assert reap_res["destroyed"] == ["run-hung"]
    assert 4001 not in tr.droplets
    arch_hung = json.loads(
        (mgr.store.archive_dir / "run-hung.json").read_text(encoding="utf-8")
    )
    assert arch_hung["artifact_audit"]["status"] == "none_salvaged"
    assert arch_hung["artifact_audit"]["items"][0]["status"] == "unreachable"


def test_salvage_failure_or_interrupt_never_blocks_droplet_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    art = tmp_path / "out"

    # Case 1: unexpected exception inside salvage -> droplet still deleted + noted
    lease1 = mgr.up_spec(
        ProvisionSpec(project="a", artifact_dir=art, expected_artifacts=("x.json",))
    )

    def _boom(*_a: object, **_kw: object) -> None:
        raise RuntimeError("salvage exploded")

    monkeypatch.setattr("amd_gpu_lease.state_machine.harvest_expected_artifacts", _boom)
    done = mgr.destroy(lease1.run_id)
    assert isinstance(done, LeaseRecord)
    assert done.state == LeaseState.DESTROYED
    assert tr.droplets == {}
    assert "salvage exploded" in (done.last_error or "")

    # Case 2: Ctrl+C during salvage -> droplet deleted, then interrupt re-raised
    lease2 = mgr.up_spec(
        ProvisionSpec(project="b", artifact_dir=art, expected_artifacts=("y.json",))
    )

    def _interrupt(*_a: object, **_kw: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "amd_gpu_lease.state_machine.harvest_expected_artifacts", _interrupt
    )
    with pytest.raises(KeyboardInterrupt):
        mgr.destroy(lease2.run_id)
    assert tr.droplets == {}
    assert mgr.store.list_active() == []
    archived = json.loads(
        (mgr.store.archive_dir / f"{lease2.run_id}.json").read_text(encoding="utf-8")
    )
    assert archived["state"] == "destroyed"


def test_garbage_probe_output_and_merge_collisions_are_safe(tmp_path: Path) -> None:
    from amd_gpu_lease.artifacts import (
        PROBE_MARKER,
        merge_expected_artifacts,
        probe_remote_artifacts,
    )

    class _GarbageExecutor(FakeSSHExecutor):
        def run_command(self, *args: object, **kwargs: object) -> RemoteRunResult:
            return RemoteRunResult(
                command="probe",
                returncode=0,
                stdout=f"{PROBE_MARKER}{{not-json\n",
                stderr="",
                duration_s=0.0,
            )

    reachable, probe_map, _ = probe_remote_artifacts(
        _GarbageExecutor(),
        "198.51.100.42",
        22,
        ["/root/a"],
        key_path=tmp_path / "k",
    )
    assert reachable is True and probe_map is None

    base = (ExpectedArtifact("/root/a/log.txt", "log.txt"),)
    extra = (
        ExpectedArtifact("/root/a/log.txt", "dup.txt"),  # same remote -> dropped
        ExpectedArtifact("/var/log/log.txt", "log.txt"),  # local collision -> renamed
    )
    merged = merge_expected_artifacts(base, extra)
    assert [m.remote_path for m in merged] == ["/root/a/log.txt", "/var/log/log.txt"]
    assert [m.local_relpath for m in merged] == ["log.txt", "extra2_log.txt"]


def test_all_optional_artifacts_missing_on_success_stays_complete(
    tmp_path: Path,
) -> None:
    ex = FakeSSHExecutor()
    ex.use_remote_fs = True
    ex.remote_files = {}
    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    art_dir = tmp_path / "opt_only"
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="opt-demo"),
        RunJobSpec(
            command="echo ok",
            artifact_dir=art_dir,
            expected_artifacts=("out/summary.json:optional",),
        ),
    )
    assert outcome.ok is True
    assert outcome.artifact_status == ArtifactAuditStatus.COMPLETE
    assert outcome.artifact_audit is not None
    assert "optional not present" in outcome.artifact_audit.disclosure
    assert tr.droplets == {}
