# SPDX-License-Identifier: Apache-2.0

"""Offline simulation suite for agent workflows and framework-neutrality checks."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from amd_gpu_lease.artifacts import probe_remote_artifacts
from amd_gpu_lease.cli import main
from amd_gpu_lease.models import LeaseState
from amd_gpu_lease.ssh_runner import SubprocessSSHExecutor
from tests.fakes import FakeDevCloudTransport
from tests.sim_harness import OfflineSimEnv

ROOT = Path(__file__).resolve().parents[1]
VLLM_RECIPE = ROOT / "examples" / "vllm_pr_test.sh"
ROCM_SMOKE_RECIPE = ROOT / "examples" / "rocm_smoke_test.sh"
HIP_KERNEL_RECIPE = ROOT / "examples" / "hip_kernel_test.sh"


def test_sim_readonly_stock_reap_dry_run_and_live_cloud_block(tmp_path: Path) -> None:
    """Multi-provider read-only inspection blocks unenabled live clouds safely."""
    with OfflineSimEnv(tmp_path, enable_digitalocean=True) as sim:
        sim.transport.droplets[501] = {
            "id": 501,
            "name": "lease-oldproj-20261229t010000z-aa11bb",
            "status": "active",
            "size_slug": sim.transport.sizes[0]["slug"],
            "tags": [
                "managed-by:amd-gpu-lease",
                "project:oldproj",
                "run:20261229T010000Z-aa11bb",
            ],
        }
        sim.transport.droplets[502] = {
            "id": 502,
            "name": "manual-workstation",
            "status": "active",
            "size_slug": sim.transport.sizes[0]["slug"],
            "tags": [],
        }
        env = sim.env_vars(extra={"VULTR_API_KEY": "sim_blocked_vultr_key"})

        # Complete multi-provider query across both simulated providers succeeds.
        both = subprocess.run(
            [
                "amd-gpu-lease",
                "offers",
                "--provider",
                "devcloud,digitalocean",
                "--gpu",
                "MI300X",
                "--single-gpu",
                "--strict",
                "--refresh",
                "--json",
            ],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        both_doc = json.loads(both.stdout)
        assert both_doc["ok"] is True
        assert both_doc["query_complete"] is True
        assert [o["provider"] for o in both_doc["offers"]] == [
            "devcloud",
            "digitalocean",
        ]

        # Including a blocked provider yields structured CATALOG_INCOMPLETE on --strict.
        partial = subprocess.run(
            [
                "amd-gpu-lease",
                "offers",
                "--provider",
                "devcloud,vultr",
                "--gpu",
                "MI300X",
                "--single-gpu",
                "--strict",
                "--refresh",
                "--json",
            ],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert partial.returncode == 1
        partial_doc = json.loads(partial.stdout)
        assert partial_doc["query_complete"] is False
        assert partial_doc["error_code"] == "CATALOG_INCOMPLETE"
        assert partial_doc["retryable"] is True
        assert partial_doc["safe_to_provision"] is False
        assert len(partial_doc["offers"]) == 1
        assert sim.ledger.blocked_requests

        # reap --dry-run inspects without deleting anything.
        reap_proc = subprocess.run(
            [
                "amd-gpu-lease",
                "reap",
                "--provider",
                "devcloud",
                "--project",
                "oldproj",
                "--dry-run",
                "--json",
            ],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        reap_doc = json.loads(reap_proc.stdout)
        assert reap_doc["dry_run"] is True
        assert reap_doc["destroy_targets"] == ["501"]
        summary = sim.ledger.summary()
        assert summary["total_created"] == 0
        assert summary["total_deleted_calls"] == 0
        assert summary["active_instance_ids"] == [501, 502]


def test_sim_topology_mismatch_and_unknown_price_min_billing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """8-GPU mismatch fails safely; unknown price yields null; 1-min uses 5-min bill."""
    with OfflineSimEnv(tmp_path) as sim:
        mgr = sim.build_manager()

        # Request 8 GPUs when only 1x is available in atl1.
        assert (
            main(
                [
                    "up",
                    "--project",
                    "scale-check",
                    "--size",
                    "gpu-mi300x8-1536gb-devcloud",
                    "--json",
                ],
                manager=mgr,
            )
            == 1
        )
        mismatch = json.loads(capsys.readouterr().out)
        assert mismatch["error_code"] == "SIZE_UNAVAILABLE"
        assert mismatch["safe_to_provision"] is True
        assert sim.ledger.total_created == 0

        # 1-minute TTL uses 5-minute modeled minimum billing on DevCloud.
        assert (
            main(
                ["up", "--dry-run", "--project", "min-bill", "--ttl", "1", "--json"],
                manager=mgr,
            )
            == 0
        )
        plan = json.loads(capsys.readouterr().out)
        assert plan["ttl_minutes"] == 1
        assert plan["billable_minutes"] == 5
        assert plan["max_estimated_cost_usd"] == pytest.approx(0.1658, rel=1e-3)

        # Unknown price (price_hourly=0) yields null estimate instead of $0.00.
        sim.transport.sizes[0]["price_hourly"] = 0
        assert (
            main(
                ["up", "--dry-run", "--project", "unknown-px", "--ttl", "15", "--json"],
                manager=mgr,
            )
            == 0
        )
        unknown_plan = json.loads(capsys.readouterr().out)
        assert unknown_plan["price_hourly"] is None
        assert unknown_plan["max_estimated_cost_usd"] is None
        assert sim.ledger.total_created == 0


def test_sim_reap_after_process_exit_between_post_and_id_save(tmp_path: Path) -> None:
    # Terminate only the test worker, after the simulated provider accepts POST.
    # Backdate its reservation so recovery starts after the TTL has expired.
    worker = """
import os
from datetime import timedelta
from unittest.mock import patch
from amd_gpu_lease import load_manager
from amd_gpu_lease.models import utc_now

mgr = load_manager("devcloud")
create = mgr.client.create_instance
def exit_after_create(**kwargs):
    create(**kwargs)
    os._exit(86)

mgr.client.create_instance = exit_after_create
start = utc_now() - timedelta(minutes=2)
with patch("amd_gpu_lease.state_machine.utc_now", return_value=start):
    mgr.up(project="lag", ttl_minutes=1, wait=False)
"""
    with OfflineSimEnv(tmp_path) as sim:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", worker],
            cwd=sim.work_dir,
            env=sim.env_vars(),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert proc.returncode == 86, proc.stderr
        mgr = sim.build_manager()
        (lease,) = mgr.store.list_active()
        assert lease.state == LeaseState.PROVISIONING and lease.instance_id is None
        assert lease.is_expired()
        sim.transport.hide_droplet_list = True
        report = mgr.reap(project="lag")
        assert not report["ok"] and not report["destroyed"]
        assert report["error_code"] == "PROVISION_UNCONFIRMED"
        compact = mgr.status(run_id=lease.run_id).to_compact_dict()
        assert not compact["teardown_confirmed"]
        with pytest.raises(RuntimeError, match="already active"):
            mgr.up(project="replacement")
        assert sim.ledger.total_created == 1 and not sim.ledger.deletes
        assert sim.ledger.active_instance_ids == [1001]
        sim.transport.hide_droplet_list = False
        assert mgr.reap(project="lag")["destroyed"] == [lease.run_id]
        assert sim.ledger.total_confirmed_404 == 1
        assert not sim.ledger.has_leaked_instances and not mgr.store.list_active()


@pytest.mark.parametrize("lost_response", [False, True])
def test_sim_concurrent_posts_charge_once_per_instance(
    tmp_path: Path, lost_response: bool
) -> None:
    gate = threading.Barrier(2, timeout=5)

    class ConcurrentCloud(FakeDevCloudTransport):
        def request(self, method: str, url: str, *args: Any, **kwargs: Any):
            if method != "POST":
                return super().request(method, url, *args, **kwargs)
            gate.wait()
            try:
                return super().request(method, url, *args, **kwargs)
            finally:
                gate.wait()

    cloud = ConcurrentCloud(ambiguous_create_timeout=lost_response)
    with OfflineSimEnv(tmp_path, transport=cloud) as sim:

        def up(project: str):
            return sim.build_manager().up(
                project=project, allow_multiple=True, wait=False
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            leases = list(pool.map(up, ["alpha", "beta"]))
        assert set(cloud.droplets) == {1001, 1002}
        assert sim.ledger.total_created == 2
        assert {(e["instance_id"], e["name"]) for e in sim.ledger.creates} == {
            (lease.instance_id, lease.instance_name) for lease in leases
        }
        assert sim.ledger.min_simulated_charge_usd == pytest.approx(0.3316)
        for lease in leases:
            sim.build_manager().destroy(lease.run_id)
        assert sim.ledger.total_confirmed_404 == 2
        assert not sim.ledger.has_leaked_instances


def test_sim_ambiguous_create_reconciles_single_instance_and_blocks_duplicate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lost create reconciles once; unconfirmed create emits PROVISION_UNCONFIRMED."""
    with OfflineSimEnv(tmp_path) as sim:
        sim.transport.ambiguous_create_timeout = True
        mgr = sim.build_manager()

        assert main(["up", "--project", "retry-safe", "--json"], manager=mgr) == 0
        lease = json.loads(capsys.readouterr().out)
        run_id = lease["run_id"]
        assert sim.ledger.total_created == 1
        assert sim.ledger.active_instance_ids == [lease["instance_id"]]

        # Concurrent second create is refused with safe_to_provision=False.
        assert main(["up", "--project", "concurrent-job", "--json"], manager=mgr) == 1
        err = json.loads(capsys.readouterr().out)
        assert err["error_code"] == "CONCURRENCY_LIMIT_REACHED"
        assert err["safe_to_provision"] is False
        assert sim.ledger.total_created == 1

        # Destroy confirms 404 in independent ledger.
        assert main(["destroy", run_id, "--json"], manager=mgr) == 0
        capsys.readouterr()
        assert sim.ledger.has_leaked_instances is False
        assert sim.ledger.total_confirmed_404 == 1

        # Create timeout + recovery lookup failure emits PROVISION_UNCONFIRMED.
        from amd_gpu_lease.http_client import ProviderAPIError
        from amd_gpu_lease.models import InstanceInfo

        sim.transport.ambiguous_create_timeout = True
        orig_list = mgr.client.list_instances

        def _fail_recovery_lookup(*, tag_name: str | None = None) -> list[InstanceInfo]:
            if tag_name is not None:
                raise ProviderAPIError(503, "HTTP 503: lookup unavailable")
            return orig_list(tag_name=tag_name)

        monkeypatch.setattr(mgr.client, "list_instances", _fail_recovery_lookup)
        assert main(["up", "--project", "unconfirmed", "--json"], manager=mgr) == 1
        unc = json.loads(capsys.readouterr().out)
        assert unc["error_code"] == "PROVISION_UNCONFIRMED"
        assert unc["retryable"] is False
        assert unc["safe_to_provision"] is False
        assert "Do NOT repeat creation" in unc["next_action"]


def test_sim_multi_round_resume_salvage_and_unconfirmed_teardown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise retained debug lease, compact resume, salvage, and teardown risk."""
    with OfflineSimEnv(tmp_path) as sim:
        out_dir = tmp_path / "out"
        sim.ssh.remote_files["/root/lease_job/out/checkpoint.json"] = b'{"round":3}'
        mgr = sim.build_manager()

        assert (
            main(
                [
                    "up",
                    "--project",
                    "debug-rounds",
                    "--ttl",
                    "30",
                    "--in-container",
                    "rocm",
                    "--artifact-dir",
                    str(out_dir),
                    "--expect",
                    "checkpoint.json=out/checkpoint.json",
                    "--json",
                ],
                manager=mgr,
            )
            == 0
        )
        lease = json.loads(capsys.readouterr().out)
        run_id = lease["run_id"]

        # Context loss: compact status recovers lease identity + TTL.
        assert (
            main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr)
            == 0
        )
        resumed = json.loads(capsys.readouterr().out)
        assert resumed["teardown_confirmed"] is False
        assert resumed["leases"][0]["public_ip"] == lease["public_ip"] == "127.0.0.1"
        assert "Resume work" in resumed["next_action"]
        assert resumed["leases"][0]["run_id"] == run_id
        assert resumed["leases"][0]["remaining_ttl_seconds"] > 0

        # Stuck delete discloses risk via both destroy and reap + salvages artifact!
        sim.transport.never_404_on_delete = True
        assert main(["destroy", run_id, "--json"], manager=mgr) == 1
        err = json.loads(capsys.readouterr().out)
        assert err["error_code"] == "DESTROY_UNCONFIRMED"
        assert err["safe_to_provision"] is False
        assert (out_dir / "checkpoint.json").read_bytes() == b'{"round":3}'

        assert main(["reap", "--project", "debug-rounds", "--json"], manager=mgr) == 1
        reap_err = json.loads(capsys.readouterr().out)
        assert reap_err["ok"] is False
        assert reap_err["error_code"] == "DESTROY_UNCONFIRMED"
        assert reap_err["safe_to_provision"] is False
        assert reap_err["errors"][0]["error_code"] == "DESTROY_UNCONFIRMED"

        assert (
            main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr)
            == 0
        )
        stuck = json.loads(capsys.readouterr().out)
        assert stuck["teardown_status"] == "destroy_failed"
        assert stuck["teardown_confirmed"] is False
        assert sim.ledger.has_leaked_instances is True

        # Retry targeted destroy once cloud recovers -> confirmed 404 in ledger.
        sim.transport.never_404_on_delete = False
        assert main(["destroy", run_id, "--json"], manager=mgr) == 0
        capsys.readouterr()
        assert (
            main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr)
            == 0
        )
        done = json.loads(capsys.readouterr().out)
        assert done["teardown_status"] == "destroyed_confirmed"
        assert done["teardown_confirmed"] is True
        assert sim.ledger.has_leaked_instances is False
        assert sim.ledger.total_confirmed_404 == 1


def test_sim_subprocess_artifact_probe_reports_files_and_missing_paths(
    tmp_path: Path,
) -> None:
    with (
        OfflineSimEnv(tmp_path) as sim,
        patch.dict(os.environ, sim.env_vars(), clear=True),
    ):
        sim.seed_remote_file("/out/result one.txt", b"hello")
        reachable, inventory, error = probe_remote_artifacts(
            SubprocessSSHExecutor(user="root"),
            "127.0.0.1",
            sim.ssh_port,
            ["/out", "/out/result one.txt", "/out/missing"],
            key_path=sim.ssh_key_path,
        )
        assert reachable and error is None
        assert inventory == {
            "/out": {"exists": True, "kind": "dir", "size": 5, "files": 1},
            "/out/result one.txt": {
                "exists": True,
                "kind": "file",
                "size": 5,
                "files": 1,
            },
            "/out/missing": {"exists": False},
        }


def test_sim_subprocess_e2e_generic_and_sglang_omit_vllm_with_control(
    tmp_path: Path,
) -> None:
    """Subprocess E2E regressions: generic/SGLang selection omits vLLM; vLLM control."""
    with OfflineSimEnv(tmp_path) as sim:
        sim.add_framework_images()
        env = sim.env_vars()

        # 1. The run guide keeps generic ROCm jobs separate from the vLLM recipe.
        skill_text = subprocess.check_output(
            ["amd-gpu-lease", "skill"], cwd=sim.work_dir, env=env, text=True, timeout=10
        )
        rocm_row = next(
            line
            for line in skill_text.splitlines()
            if "ROCm workflows" in line and "amd-gpu-lease skill run" in line
        )
        for keyword in ("ROCm", "PyTorch", "HIP", "AITER", "SGLang"):
            assert keyword in rocm_row
        run_guide = subprocess.check_output(
            ["amd-gpu-lease", "skill", "run"],
            cwd=sim.work_dir,
            env=env,
            text=True,
            timeout=10,
        )
        generic, vllm = run_guide.split("## vLLM workflows")
        assert "vllm_pr_test.sh" in vllm
        rocm_doc = " ".join(generic.lower().split())
        assert "do not add vllm requirements" in rocm_doc
        assert "import vllm" not in rocm_doc

        # 2. Query live catalog via subprocess and select images from actual output.
        cat_proc = subprocess.run(
            ["amd-gpu-lease", "catalog", "--provider", "devcloud", "--json"],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        catalog = json.loads(cat_proc.stdout)
        image_slugs = [img["slug"] for img in catalog["images"] if img.get("slug")]
        sglang_image = next(slug for slug in image_slugs if "sglang" in slug.lower())
        vllm_image = next(slug for slug in image_slugs if "vllm" in slug.lower())
        assert "vllm" not in sglang_image.lower()

        # 3. Generic ROCm/HIP recipes preview on default PyTorch image with zero vLLM.
        for recipe in (ROCM_SMOKE_RECIPE, HIP_KERNEL_RECIPE):
            proc = subprocess.run(
                ["bash", str(recipe), "--dry-run"],
                cwd=sim.work_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            plan = json.loads(proc.stdout)
            assert plan["image"] == "amddeveloperclou-pytorch2100rocm7"
            assert "vllm" not in json.dumps(plan).lower()

        # 4. Full subprocess E2E SGLang run using simulated loopback SSH/SCP + watchdog!
        sglang_out = tmp_path / "sglang_out"
        sim.seed_remote_file(
            "/root/lease_job/out/sglang_summary.json",
            b'{"framework":"sglang","passed":true}\n',
        )
        run_proc = subprocess.run(
            [
                "amd-gpu-lease",
                "run",
                "--provider",
                "devcloud",
                "--project",
                "sglang-check",
                "--task",
                "Run SGLang ROCm smoke check",
                "--image",
                sglang_image,
                "--in-container",
                "rocm",
                "--command",
                "python3 -c 'import sglang, torch; print(sglang.__version__)'",
                "--artifact-dir",
                str(sglang_out),
                "--expect",
                "sglang_summary.json=out/sglang_summary.json",
                "--verify",
                f"test -s {sglang_out / 'sglang_summary.json'}",
                "--ttl",
                "15",
                "--json",
            ],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        sg_res = json.loads(run_proc.stdout)
        assert sg_res["ok"] is True
        assert sg_res["lease"]["image"] == sglang_image
        assert sg_res["lease"]["state"] == "destroyed"
        assert sg_res["artifact_status"] == "complete"
        assert (sglang_out / "sglang_summary.json").is_file()

        # Independent SSH/SCP log + billing ledger verify zero vLLM and 404 teardown.
        ssh_calls = sim.read_ssh_calls()
        assert any(c["tool"] == "ssh" for c in ssh_calls)
        assert any(c["tool"] == "scp" for c in ssh_calls)
        assert all("vllm" not in json.dumps(c).lower() for c in ssh_calls)

        summary = sim.ledger.summary()
        assert summary["total_created"] == 1
        assert summary["total_confirmed_404"] == 1
        assert summary["has_leaked_instances"] is False
        assert summary["min_simulated_charge_usd"] == pytest.approx(0.1658, rel=1e-3)

        # 5. Control: explicit vLLM PR recipe selects vLLM image from catalog.
        ctrl = subprocess.run(
            [
                "bash",
                str(VLLM_RECIPE),
                "--dry-run",
                "12345",
                "tests/kernels/core/test_rmsnorm.py",
            ],
            cwd=sim.work_dir,
            env=sim.env_vars(
                extra={"VLLM_IMAGE": vllm_image, "REGION": "atl1", "TTL_MINUTES": "20"}
            ),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        ctrl_plan = json.loads(ctrl.stdout)
        assert ctrl_plan["image"] == vllm_image
        assert ctrl_plan["project"] == "vllm-pr-12345"

        # 6. Subprocess failed command still salvages, destroys, and emits guidance.
        fail_out = tmp_path / "fail_out"
        sim.seed_remote_file("/root/lease_job/out/partial.json", b'{"partial":1}\n')
        sim.set_ssh_command_overrides(
            {"run-failing-test": {"returncode": 1, "stderr": "assertion failed\n"}}
        )
        fail_proc = subprocess.run(
            [
                "amd-gpu-lease",
                "run",
                "--provider",
                "devcloud",
                "--project",
                "generic-fail",
                "--command",
                "run-failing-test",
                "--artifact-dir",
                str(fail_out),
                "--expect",
                "partial.json=out/partial.json",
                "--ttl",
                "15",
                "--json",
            ],
            cwd=sim.work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert fail_proc.returncode == 1
        fail_doc = json.loads(fail_proc.stdout)
        assert fail_doc["error_code"] == "REMOTE_COMMAND_FAILED"
        assert fail_doc["safe_to_provision"] is True
        assert fail_doc["lease"]["state"] == "destroyed"
        assert (fail_out / "partial.json").read_bytes() == b'{"partial":1}\n'
        assert sim.ledger.has_leaked_instances is False
        assert sim.ledger.total_confirmed_404 == 2
        assert re.search(r"destroyed", fail_doc["next_action"].lower())
