# SPDX-License-Identifier: Apache-2.0

"""Closed-loop unit tests for LeaseManager state machine and fail-safe cleanup."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest

from amd_gpu_lease.config import LeaseConfig
from amd_gpu_lease.models import (
    MANAGED_BY_TAG,
    ConnectivityReport,
    ConnectivityVerdict,
    LeaseRecord,
    LeaseState,
    RemoteRunResult,
)
from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
from amd_gpu_lease.state_machine import LeaseManager, ProvisionSpec, RunJobSpec
from amd_gpu_lease.store import LeaseStore
from tests.fakes import FakeDevCloudTransport, FakeSSHExecutor


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.1, seconds)


def _setup_manager(
    tmp_path: Path,
    *,
    transport: FakeDevCloudTransport | None = None,
    executor: FakeSSHExecutor | None = None,
    probe_fn: Any = None,
) -> tuple[LeaseManager, FakeDevCloudTransport, FakeSSHExecutor, Path]:
    clock = _FakeClock()
    blob = b"test-ed25519-key-material"
    md5_hex = hashlib.md5(blob).hexdigest()
    md5_fp = ":".join(md5_hex[idx : idx + 2] for idx in range(0, len(md5_hex), 2))
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("PRIVATE", encoding="utf-8")
    pub.write_text(
        f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} test@local\n",
        encoding="utf-8",
    )

    tr = transport or FakeDevCloudTransport()
    if not tr.ssh_keys:
        tr.ssh_keys = [{"id": 100001, "name": "dev-key", "fingerprint": md5_fp}]
    ex = executor or FakeSSHExecutor()

    def _default_probe(
        host: str,
        *,
        ssh_port: int = 22,
        http_port: int = 80,
        proxy: str | None = None,
        timeout_s: float = 3.0,
        check_http: bool = True,
    ) -> ConnectivityReport:
        del http_port, timeout_s, check_http
        return ConnectivityReport(
            host=host,
            ssh_port=ssh_port,
            http_port=80,
            proxy=proxy,
            verdict=ConnectivityVerdict.SSH_READY,
            ssh_tcp_connected=True,
            ssh_banner_received=True,
            http_reachable=True,
            detail="ok",
        )

    cfg = LeaseConfig(
        default_ssh_key_path=priv,
        state_dir=tmp_path / "state",
        config_path=tmp_path / "config.json",
        credentials_path=tmp_path / "credentials.env",
    )
    client = DigitalOceanV2Provider("tok_test_123", transport=tr, sleep_fn=clock.sleep)
    store = LeaseStore(cfg.state_dir)
    mgr = LeaseManager(
        cfg,
        client,
        store,
        executor=ex,
        probe_fn=probe_fn or _default_probe,
        sleep_fn=clock.sleep,
        clock_fn=clock.monotonic,
    )
    return mgr, tr, ex, tmp_path


def test_doctor_and_catalog_and_empty_region_size_rejection(tmp_path: Path) -> None:
    mgr, _, _, _ = _setup_manager(tmp_path)
    doc = mgr.doctor()
    assert doc["ok"] is True
    assert doc["ssh_key_match"]["id"] == 100001
    assert doc["default_size"]["available_in_region"] is True

    cat = mgr.catalog()
    assert cat["total_images_count"] == 3
    assert len(cat["images"]) == 2

    # gpu-mi300x8-1536gb-devcloud has available=True but regions=[] -> must reject!
    with pytest.raises(ValueError, match="unavailable in region 'atl1'"):
        mgr.up(project="demo", size="gpu-mi300x8-1536gb-devcloud")


def test_up_rolls_back_and_destroys_if_probe_fails(tmp_path: Path) -> None:
    def _always_unreachable(
        host: str,
        *,
        ssh_port: int = 22,
        http_port: int = 80,
        proxy: str | None = None,
        timeout_s: float = 3.0,
        check_http: bool = True,
    ) -> ConnectivityReport:
        del http_port, timeout_s, check_http
        return ConnectivityReport(
            host=host,
            ssh_port=ssh_port,
            http_port=80,
            proxy=proxy,
            verdict=ConnectivityVerdict.UNREACHABLE,
            ssh_tcp_connected=False,
            ssh_banner_received=False,
            http_reachable=False,
            detail="unreachable",
        )

    mgr, tr, _, _ = _setup_manager(tmp_path, probe_fn=_always_unreachable)
    with pytest.raises(TimeoutError):
        mgr.up(project="demo")
    assert tr.droplets == {}
    assert mgr.store.list_active() == []


def test_up_recovers_ambiguous_post_timeout_and_enforces_concurrency(
    tmp_path: Path,
) -> None:
    tr = FakeDevCloudTransport(ambiguous_create_timeout=True)
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr)

    lease = mgr.up(project="demo")
    assert lease.state == LeaseState.READY
    assert lease.instance_id == 1001
    assert len(tr.droplets) == 1

    # Second `up` blocked by max_concurrent_instances=1 unless allow_multiple=True
    with pytest.raises(RuntimeError, match="already active"):
        mgr.up(project="other")

    destroyed = mgr.destroy(lease.run_id)
    assert isinstance(destroyed, LeaseRecord)
    assert destroyed.state == LeaseState.DESTROYED
    assert tr.droplets == {}


def test_run_ephemeral_closed_loop_and_port22_fallback(tmp_path: Path) -> None:
    tr = FakeDevCloudTransport(delete_404_delay_polls=2)
    ex = FakeSSHExecutor()

    def _port22_blocked_alt_open(
        host: str,
        *,
        ssh_port: int = 22,
        http_port: int = 80,
        proxy: str | None = None,
        timeout_s: float = 3.0,
        check_http: bool = True,
    ) -> ConnectivityReport:
        del http_port, timeout_s, check_http
        if ssh_port == 22:
            return ConnectivityReport(
                host=host,
                ssh_port=22,
                http_port=80,
                proxy=proxy,
                verdict=ConnectivityVerdict.SSH_BANNER_BLOCKED_HTTP_OPEN,
                ssh_tcp_connected=True,
                ssh_banner_received=False,
                http_reachable=True,
                detail="blocked",
            )
        return ConnectivityReport(
            host=host,
            ssh_port=ssh_port,
            http_port=80,
            proxy=proxy,
            verdict=ConnectivityVerdict.SSH_READY,
            ssh_tcp_connected=True,
            ssh_banner_received=True,
            http_reachable=True,
            detail="alt ok",
        )

    mgr, _, _, _ = _setup_manager(
        tmp_path, transport=tr, executor=ex, probe_fn=_port22_blocked_alt_open
    )
    script = tmp_path / "bench.sh"
    script.write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    pulled = tmp_path / "out" / "result.bin"

    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="Demo_ROCm_Bench"),
        RunJobSpec(
            script_path=script,
            pull_remote="/tmp/result.bin",
            pull_local=pulled,
            verify_command=f"test -f {pulled}",
        ),
    )
    assert outcome.ok is True
    assert outcome.lease.state == LeaseState.DESTROYED
    assert outcome.lease.ssh_port == 2222
    assert pulled.read_bytes() == b"artifact-ok"
    assert outcome.verify_returncode == 0
    assert tr.droplets == {}
    assert mgr.store.list_active() == []


@pytest.mark.parametrize(
    "failure_mode",
    ["nonzero_rc", "timeout", "interrupt"],
    ids=["nonzero_rc", "timeout", "interrupt"],
)
def test_run_ephemeral_always_destroys_on_failure_or_interrupt(
    tmp_path: Path, failure_mode: str
) -> None:
    ex = FakeSSHExecutor()
    if failure_mode == "nonzero_rc":
        ex.command_results["echo fail"] = RemoteRunResult(
            command="echo fail",
            returncode=2,
            stdout="",
            stderr="boom",
            duration_s=0.1,
            timed_out=False,
        )
    elif failure_mode == "timeout":
        ex.command_results["echo fail"] = RemoteRunResult(
            command="echo fail",
            returncode=124,
            stdout="",
            stderr="timed out",
            duration_s=10.0,
            timed_out=True,
        )
    else:
        ex.raise_on_command = KeyboardInterrupt()

    mgr, tr, _, _ = _setup_manager(tmp_path, executor=ex)
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="demo"),
        RunJobSpec(command="echo fail", keep_on_failure=(failure_mode == "interrupt")),
    )
    assert outcome.ok is False
    assert outcome.kept_for_debug is False
    assert outcome.lease.state == LeaseState.DESTROYED
    assert tr.droplets == {}


def test_destroy_failure_marks_destroy_failed(tmp_path: Path) -> None:
    tr = FakeDevCloudTransport(never_404_on_delete=True)
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr)
    lease = mgr.up(project="demo")
    with pytest.raises(RuntimeError, match="Failed to confirm 404"):
        mgr.destroy(lease.run_id, confirm_timeout_s=0.1)
    saved = mgr.store.load(lease.run_id)
    assert saved is not None
    assert saved.state == LeaseState.DESTROY_FAILED


def test_reap_scopes_expired_orphans_stale_and_unmanaged(tmp_path: Path) -> None:
    tr = FakeDevCloudTransport()
    tr.droplets = {
        2001: {
            "id": 2001,
            "name": "expired-a",
            "status": "active",
            "size_slug": "gpu-mi300x1-192gb-devcloud",
            "tags": [MANAGED_BY_TAG, "project:proj-a", "run:run-expired"],
        },
        2002: {
            "id": 2002,
            "name": "active-a",
            "status": "active",
            "size_slug": "gpu-mi300x1-192gb-devcloud",
            "tags": [MANAGED_BY_TAG, "project:proj-a", "run:run-active"],
        },
        2003: {
            "id": 2003,
            "name": "orphan-b",
            "status": "active",
            "size_slug": "gpu-mi300x1-192gb-devcloud",
            "tags": [MANAGED_BY_TAG, "project:proj-b", "run:run-orphan-b"],
        },
        2004: {
            "id": 2004,
            "name": "manual-console-vm",
            "status": "active",
            "size_slug": "gpu-mi300x1-192gb-devcloud",
            "tags": [],
        },
    }
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr)
    mgr.store.save(
        LeaseRecord(
            run_id="run-expired",
            project="proj-a",
            state=LeaseState.READY,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2026-11-20T00:30:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="expired-a",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-expired"),
            instance_id=2001,
        )
    )
    mgr.store.save(
        LeaseRecord(
            run_id="run-active",
            project="proj-a",
            state=LeaseState.READY,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=60,
            ttl_deadline="2099-01-01T00:00:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="active-a",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-active"),
            instance_id=2002,
        )
    )
    mgr.store.save(
        LeaseRecord(
            run_id="run-stale",
            project="proj-a",
            state=LeaseState.READY,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2099-01-01T00:00:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="stale-a",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-stale"),
            instance_id=9999,
        )
    )

    dry = mgr.reap(project="proj-a", dry_run=True)
    assert dry["stale_archived"] == ["run-stale"]
    assert dry["destroy_targets"] == ["run-expired"]
    assert dry["skipped_active"] == ["run-active"]
    assert dry["other_projects_reapable_count"] == 1
    assert dry["other_projects_with_reapable"] == ["proj-b"]
    assert set(tr.droplets.keys()) == {2001, 2002, 2003, 2004}

    res_a = mgr.reap(project="proj-a")
    assert res_a["destroyed"] == ["run-expired"]
    assert 2001 not in tr.droplets
    assert 2002 in tr.droplets  # active in proj-a skipped
    assert 2003 in tr.droplets  # proj-b untouched
    assert 2004 in tr.droplets  # unmanaged untouched

    res_all = mgr.reap(all_projects=True, include_active=True)
    assert set(res_all["destroyed"]) == {"run-active", "2003"}
    assert set(tr.droplets.keys()) == {2004}  # unmanaged STILL untouched


def test_lease_context_manager_destroys_on_normal_and_error(tmp_path: Path) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    with mgr.lease(ProvisionSpec(project="ctx")) as node:
        assert node.state == LeaseState.READY
        assert len(tr.droplets) == 1
    assert tr.droplets == {}
    assert mgr.store.list_active() == []

    with (
        pytest.raises(ValueError, match="boom"),
        mgr.lease(ProvisionSpec(project="ctx")),
    ):
        assert len(tr.droplets) == 1
        raise ValueError("boom")
    assert tr.droplets == {}
    assert mgr.store.list_active() == []


@pytest.mark.parametrize("disabled_port", [0, None], ids=["zero", "none"])
def test_up_disables_alt_ssh_port_when_zero_or_none(
    tmp_path: Path, disabled_port: int | None
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="demo", alt_ssh_port=disabled_port)
    assert lease.alt_ssh_port is None
    post_payload = next(b for m, _, b in reversed(tr.requests_log) if m == "POST")
    assert post_payload is not None
    assert "99-amd-lease-alt-port.conf" not in post_payload["user_data"]


def test_up_surfaces_loud_error_when_rollback_destroy_fails(tmp_path: Path) -> None:
    def _always_unreachable(
        host: str,
        *,
        ssh_port: int = 22,
        http_port: int = 80,
        proxy: str | None = None,
        timeout_s: float = 3.0,
        check_http: bool = True,
    ) -> ConnectivityReport:
        del http_port, timeout_s, check_http
        return ConnectivityReport(
            host=host,
            ssh_port=ssh_port,
            http_port=80,
            proxy=proxy,
            verdict=ConnectivityVerdict.UNREACHABLE,
            ssh_tcp_connected=False,
            ssh_banner_received=False,
            http_reachable=False,
            detail="unreachable",
        )

    tr = FakeDevCloudTransport(never_404_on_delete=True)
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr, probe_fn=_always_unreachable)
    with pytest.raises(RuntimeError, match="ROLLBACK DESTROY FAILED"):
        mgr.up(project="demo")
    saved = mgr.store.list_active()
    assert len(saved) == 1
    assert saved[0].state == LeaseState.DESTROY_FAILED


def test_doctor_checks_default_image_and_redacts_proxy_password(
    tmp_path: Path,
) -> None:
    mgr, _, _, _ = _setup_manager(tmp_path)
    object.__setattr__(
        mgr,
        "config",
        LeaseConfig(
            http_proxy="http://user:s3cret@127.0.0.1:8080",
            ssh_proxy="socks5://user:s3cret@127.0.0.1:1080",
            default_image="missing-image-slug",
            default_ssh_key_path=mgr.config.default_ssh_key_path,
            state_dir=mgr.config.state_dir,
            config_path=mgr.config.config_path,
            credentials_path=mgr.config.credentials_path,
        ),
    )
    doc = mgr.doctor()
    assert doc["ok"] is True
    assert doc["defaults_ready"] is False
    assert doc["default_image"]["available_in_region"] is False
    assert any("missing-image-slug" in w for w in doc["warnings"])
    assert doc["http_proxy"] == "http://127.0.0.1:8080"
    assert doc["ssh_proxy"] == "socks5://127.0.0.1:1080"


def test_inflight_provisioning_blocks_concurrent_up_and_reap_recovers_crash(
    tmp_path: Path,
) -> None:
    tr = FakeDevCloudTransport()
    tr.droplets = {
        3001: {
            "id": 3001,
            "name": "crashed-prov",
            "status": "active",
            "size_slug": "gpu-mi300x1-192gb-devcloud",
            "tags": [MANAGED_BY_TAG, "project:proj-a", "run:run-crashed-cloud"],
        }
    }
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr)
    mgr.store.save(
        LeaseRecord(
            run_id="run-inflight",
            project="proj-a",
            state=LeaseState.PROVISIONING,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2099-01-01T00:00:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="inflight",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-inflight"),
            instance_id=None,
        )
    )
    with pytest.raises(RuntimeError, match="already active"):
        mgr.up(project="proj-a")

    mgr.store.save(
        LeaseRecord(
            run_id="run-crashed-cloud",
            project="proj-a",
            state=LeaseState.PROVISIONING,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2026-11-20T00:30:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="crashed-prov",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-crashed-cloud"),
            instance_id=None,
        )
    )
    mgr.store.save(
        LeaseRecord(
            run_id="run-crashed-none",
            project="proj-a",
            state=LeaseState.PROVISIONING,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2026-11-20T00:30:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name="crashed-none",
            tags=(MANAGED_BY_TAG, "project:proj-a", "run:run-crashed-none"),
            instance_id=None,
        )
    )

    reaped = mgr.reap(project="proj-a")
    assert set(reaped["destroyed"]) == {"run-crashed-cloud", "run-crashed-none"}
    assert 3001 not in tr.droplets
    assert [x.run_id for x in mgr.store.list_active()] == ["run-inflight"]


def test_run_ephemeral_expired_ttl_fast_fails_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    monkeypatch.setattr(
        "amd_gpu_lease.state_machine._remaining_ttl_seconds", lambda _r: -1.0
    )
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="demo"),
        RunJobSpec(command="echo hi"),
    )
    assert outcome.ok is False
    assert "expired" in (outcome.error or "").lower()
    assert outcome.lease.state == LeaseState.DESTROYED
    assert tr.droplets == {}


def test_run_ephemeral_verify_command_timeout_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    monkeypatch.setattr(
        "amd_gpu_lease.state_machine.run_process_bounded",
        lambda *_a, **_kw: (124, "", "killed", True),
    )
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="demo"),
        RunJobSpec(command="echo ok", verify_command="sleep 999"),
    )
    assert outcome.ok is False
    assert outcome.verify_returncode == 124
    assert "timed out" in (outcome.error or "").lower()
    assert outcome.lease.state == LeaseState.DESTROYED
    assert tr.droplets == {}


def test_destroy_interrupt_marks_destroy_failed_and_reap_recovers_destroying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="demo")

    def _raise_kb(_droplet_id: int) -> bool:
        raise KeyboardInterrupt()

    monkeypatch.setattr(mgr.client, "delete_instance", _raise_kb)
    with pytest.raises(KeyboardInterrupt):
        mgr.destroy(lease.run_id)

    saved = mgr.store.load(lease.run_id)
    assert saved is not None
    assert saved.state == LeaseState.DESTROY_FAILED

    # Restore delete_instance and verify a non-expired DESTROYING lease is reaped
    tr2 = FakeDevCloudTransport()
    tr2.droplets = dict(tr.droplets)
    mgr2, _, _, _ = _setup_manager(tmp_path, transport=tr2)
    mgr2.store.save(
        LeaseRecord(
            run_id=lease.run_id,
            project="demo",
            state=LeaseState.DESTROYING,
            created_at="2026-11-20T00:00:00Z",
            ttl_minutes=60,
            ttl_deadline="2099-01-01T00:00:00Z",
            region="atl1",
            size="gpu-mi300x1-192gb-devcloud",
            image="amddeveloperclou-pytorch2100rocm7",
            instance_name=lease.instance_name,
            tags=lease.tags,
            instance_id=lease.instance_id,
        )
    )
    reaped = mgr2.reap(project="demo")
    assert reaped["destroyed"] == [lease.run_id]
    assert reaped["skipped_active"] == []
    assert tr2.droplets == {}
    assert mgr2.store.list_active() == []


def test_hostname_sanitizes_underscores_and_sibling_ssh_key_automatch(
    tmp_path: Path,
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    # Underscore in project name must produce an RFC-1123 DNS hostname without '_'.
    lease = mgr.up(project="Demo_ROCm_App:v2")
    assert "_" not in lease.instance_name and ":" not in lease.instance_name
    assert lease.instance_name.startswith("lease-demo-rocm-app-v2-")
    mgr.destroy(lease.run_id, skip_salvage=True)
    assert tr.droplets == {}

    # Remove id_ed25519 and register an id_rsa keypair instead -> doctor & up succeed.
    rsa_dir = tmp_path / "rsa_ssh"
    rsa_dir.mkdir()
    blob = b"sibling-rsa-key-blob"
    md5_hex = hashlib.md5(blob).hexdigest()
    md5_fp = ":".join(md5_hex[idx : idx + 2] for idx in range(0, len(md5_hex), 2))
    (rsa_dir / "id_rsa").write_text("RSA_PRIV", encoding="utf-8")
    (rsa_dir / "id_rsa.pub").write_text(
        f"ssh-rsa {base64.b64encode(blob).decode('ascii')} rsa@local\n",
        encoding="utf-8",
    )
    tr.ssh_keys = [{"id": 777, "name": "my-rsa", "fingerprint": md5_fp}]
    object.__setattr__(
        mgr,
        "config",
        LeaseConfig(
            default_ssh_key_path=rsa_dir / "id_ed25519",
            state_dir=mgr.config.state_dir,
            config_path=mgr.config.config_path,
            credentials_path=mgr.config.credentials_path,
        ),
    )
    doc = mgr.doctor()
    assert doc["ok"] is True
    assert doc["ssh_key_match"]["id"] == 777
    assert doc["matched_ssh_key_path"] == str(rsa_dir / "id_rsa")

    rsa_lease = mgr.up(project="rsa-auto")
    assert rsa_lease.ssh_key_id == 777
    assert rsa_lease.ssh_key_path == str(rsa_dir / "id_rsa")
    mgr.destroy(rsa_lease.run_id, skip_salvage=True)


def test_run_ephemeral_interrupt_during_harvest_and_long_tagless_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)

    def _interrupt_harvest(*_a: Any, **_kw: Any) -> Any:
        raise KeyboardInterrupt()

    monkeypatch.setattr(mgr, "_harvest_job_outputs", _interrupt_harvest)
    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="int-harvest"),
        RunJobSpec(command="echo hi", keep_on_failure=True),
    )
    assert outcome.ok is False
    assert outcome.kept_for_debug is False
    assert outcome.lease.state == LeaseState.DESTROYED
    assert tr.droplets == {}

    # Tagless orphan with >20-char underscored project name must match status/reap.
    tr.droplets[909] = {
        "id": 909,
        "name": "lease-very-long-rocm-proje-20261229t000000z-abc123",
        "status": "active",
        "size_slug": "gpu-mi300x1-192gb-devcloud",
        "tags": [],
    }
    st = mgr.status(project="very_long_rocm_project_name")
    assert st.orphan_cloud_instance_ids == (909,)
    reap_dry = mgr.reap(project="very_long_rocm_project_name", dry_run=True)
    assert reap_dry["destroy_targets"] == ["909"]


def test_shared_state_caps_all_providers_without_double_counting(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    first, transport, _, _ = _setup_manager(tmp_path)
    other_transport = FakeDevCloudTransport(ssh_keys=transport.ssh_keys)
    other = LeaseManager(
        replace(first.config, provider="digitalocean"),
        DigitalOceanV2Provider(
            "test", provider_name="digitalocean", transport=other_transport
        ),
    )
    one = first.up(project="p1")
    spec = ProvisionSpec(project="p2", wait=False)
    with pytest.raises(RuntimeError, match="devcloud"):
        other.plan_provision(spec)
    with pytest.raises(RuntimeError, match="devcloud"):
        other.up_spec(spec)
    assert not any(m == "POST" for m, _, _ in other_transport.requests_log)
    two = other.up_spec(replace(spec, allow_multiple=True))
    # IDs from distinct providers can collide, and each record also exists remotely.
    assert one.instance_id == two.instance_id
    other.config = replace(other.config, max_concurrent_instances=2)
    with pytest.raises(RuntimeError, match="already active"):
        other.plan_provision(spec)
    first.destroy(one.run_id)
    assert other.plan_provision(spec)["ok"]
    other.destroy(two.run_id)


def test_plan_uses_provider_minimum_and_keeps_unknown_prices_unknown(
    tmp_path: Path,
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    spec = ProvisionSpec(project="brief", ttl_minutes=1)
    plan = mgr.plan_provision(spec)
    assert plan["ttl_minutes"] == 1
    assert plan["max_estimated_cost_usd"] == 0.1658
    assert plan["billable_minutes"] == 5
    tr.sizes[0]["price_hourly"] = 0
    assert mgr.plan_provision(spec)["max_estimated_cost_usd"] is None
    assert not any(m == "POST" for m, _, _ in tr.requests_log)
