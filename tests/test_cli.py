# SPDX-License-Identifier: Apache-2.0

"""CLI parsing and JSON output contract tests."""

from __future__ import annotations

import json
import shlex
from dataclasses import replace
from pathlib import Path

import pytest

from amd_gpu_lease.cli import default_project_name, main
from tests.test_state_machine import _setup_manager


def test_default_project_name_uses_git_root_or_cwd(tmp_path: Path) -> None:
    repo = tmp_path / "Demo-ROCm_Bench"
    sub = repo / "scripts" / "v1"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    assert default_project_name(sub) == "demo-rocm_bench"


def test_cli_json_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)

    assert main(["doctor", "--json"], manager=mgr) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["ok"] is True

    assert main(["catalog", "--json"], manager=mgr) == 0
    cat_out = json.loads(capsys.readouterr().out)
    assert len(cat_out["gpu_sizes"]) == 2

    assert main(["status", "--json"], manager=mgr) == 0
    stat_out = json.loads(capsys.readouterr().out)
    assert stat_out["total_cloud_instances"] == 0

    assert main(["up", "--project", "cli-test", "--json"], manager=mgr) == 0
    up_out = json.loads(capsys.readouterr().out)
    run_id = up_out["run_id"]
    assert up_out["state"] == "ready"
    assert len(tr.droplets) == 1

    assert main(["destroy", run_id, "--json"], manager=mgr) == 0
    dest_out = json.loads(capsys.readouterr().out)
    assert dest_out["state"] == "destroyed"
    assert tr.droplets == {}

    assert (
        main(
            [
                "run",
                "--project",
                "cli-test",
                "--command",
                "rocm-smi",
                "--json",
            ],
            manager=mgr,
        )
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["ok"] is True
    assert run_out["lease"]["state"] == "destroyed"

    assert main(["reap", "--dry-run", "--json"], manager=mgr) == 0
    reap_out = json.loads(capsys.readouterr().out)
    assert reap_out["dry_run"] is True


def test_cli_alt_ssh_port_zero_and_nonzero_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from amd_gpu_lease.config import LeaseConfig
    from amd_gpu_lease.models import RemoteRunResult
    from tests.fakes import FakeDevCloudTransport, FakeSSHExecutor

    mgr, tr, ex, _ = _setup_manager(
        tmp_path,
        transport=FakeDevCloudTransport(),
        executor=FakeSSHExecutor(),
    )
    assert (
        main(
            ["up", "--project", "cli-test", "--alt-ssh-port", "0", "--json"],
            manager=mgr,
        )
        == 0
    )
    up_out = json.loads(capsys.readouterr().out)
    assert up_out["alt_ssh_port"] is None
    assert main(["destroy", up_out["run_id"], "--json"], manager=mgr) == 0
    capsys.readouterr()

    # Remote failure returns rc=1 while destroying the droplet
    ex.command_results["false"] = RemoteRunResult(
        command="false", returncode=2, stdout="", stderr="err", duration_s=0.1
    )
    assert (
        main(
            ["run", "--project", "cli-test", "--command", "false", "--json"],
            manager=mgr,
        )
        == 1
    )
    fail_out = json.loads(capsys.readouterr().out)
    assert fail_out["ok"] is False
    assert fail_out["lease"]["state"] == "destroyed"
    assert tr.droplets == {}

    # Unavailable default image warns with defaults_ready=False but keeps ok=True
    object.__setattr__(
        mgr,
        "config",
        LeaseConfig(
            default_image="missing-image",
            default_ssh_key_path=mgr.config.default_ssh_key_path,
            state_dir=mgr.config.state_dir,
            config_path=mgr.config.config_path,
            credentials_path=mgr.config.credentials_path,
        ),
    )
    assert main(["doctor", "--json"], manager=mgr) == 0
    doc_warn = json.loads(capsys.readouterr().out)
    assert doc_warn["ok"] is True
    assert doc_warn["defaults_ready"] is False

    # doctor returns rc=1 when account or SSH setup is broken
    tr.ssh_keys = []
    assert main(["doctor", "--json"], manager=mgr) == 1
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["ok"] is False

    # reap returns rc=1 if destroy fails
    tr.never_404_on_delete = True
    tr.droplets[777] = {
        "id": 777,
        "name": "stuck",
        "status": "active",
        "size_slug": "gpu-mi300x1-192gb-devcloud",
        "tags": ["managed-by:amd-gpu-lease", "project:cli-test", "run:r777"],
    }
    assert main(["reap", "--project", "cli-test", "--json"], manager=mgr) == 1
    reap_err = json.loads(capsys.readouterr().out)
    assert len(reap_err["errors"]) == 1


@pytest.mark.parametrize("command", [["destroy", "my-run"], ["reap"], ["status"]])
def test_missing_credentials_cannot_confirm_cleanup(
    command: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("AMD_DEVCLOUD_TOKEN", raising=False)
    assert main([*command, "--provider", "devcloud", "--json"]) == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["error_code"] == "CONFIG_ERROR"
    assert failure["safe_to_provision"] is False
    assert "status --provider devcloud" in failure["next_action"]


def test_status_failure_blocks_replacement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="unreachable")
    tr.transient_errors[("GET", "/v2/droplets")] = [503, 503, 503]
    args = ["status", "--run-id", lease.run_id, "--compact", "--json"]
    assert main(args, manager=mgr) == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["error_code"] == "PROVIDER_API_ERROR"
    assert failure["retryable"] is True
    assert failure["safe_to_provision"] is False
    assert "teardown_confirmed" not in failure
    assert lease.instance_id in tr.droplets


def test_cli_keyboard_interrupt_and_early_token_redaction(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from amd_gpu_lease.config import LeaseConfig

    mgr, _, _, _ = _setup_manager(tmp_path)
    monkeypatch.setattr(
        mgr, "status", lambda **_kw: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    assert main(["status", "--json"], manager=mgr) == 130
    kb_out = json.loads(capsys.readouterr().out)
    assert kb_out["ok"] is False
    assert kb_out["error"] == "Interrupted"
    assert kb_out["error_code"] == "INTERRUPTED"
    assert kb_out["retryable"] is False
    assert kb_out["safe_to_provision"] is False
    assert "status --provider devcloud --json" in kb_out["next_action"]

    secret_token = "dop_v1_top_secret_token_999"
    creds = tmp_path / "credentials.env"
    creds.write_text(f"AMD_DEVCLOUD_TOKEN={secret_token}\n", encoding="utf-8")
    creds.chmod(0o600)
    bad_cfg = LeaseConfig(
        http_proxy="socks5://127.0.0.1:1080",
        state_dir=tmp_path / "state",
        config_path=tmp_path / "config.json",
        credentials_path=creds,
    )
    monkeypatch.setattr("amd_gpu_lease.cli.load_config", lambda **_kw: bad_cfg)
    monkeypatch.setattr(
        "amd_gpu_lease.cli._build_manager",
        lambda _c, tok, _w: (_ for _ in ()).throw(RuntimeError(f"leaked {tok}")),
    )
    monkeypatch.delenv("AMD_DEVCLOUD_TOKEN", raising=False)
    assert main(["doctor", "--json"]) == 1
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["ok"] is False
    assert secret_token not in err_out["error"]
    assert "***REDACTED***" in err_out["error"]


def test_cli_version_human_tables_and_up_in_container(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from amd_gpu_lease.catalog_service import CatalogService

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert "amd-gpu-lease " in capsys.readouterr().out

    svc = CatalogService(client_resolver=lambda _name: None)
    assert main(["providers"], catalog_service=svc) == 0
    prov_txt = capsys.readouterr().out
    assert "PROVIDER" in prov_txt and "devcloud" in prov_txt and "vultr" in prov_txt

    assert main(["offers"], catalog_service=svc) == 0
    off_txt = capsys.readouterr().out
    assert "No matching GPU offers found." in off_txt
    assert "Providers:" in off_txt
    assert "amd-gpu-lease init" in off_txt

    mgr, tr, _, _ = _setup_manager(tmp_path)
    assert main(["doctor"], manager=mgr) == 0
    assert "provider:" in capsys.readouterr().out

    assert main(["catalog"], manager=mgr) == 0
    cat_txt = capsys.readouterr().out
    assert "GPU SIZES" in cat_txt and "IMAGES" in cat_txt and "SSH KEYS" in cat_txt

    # Doctor prints an explicit SSH upload/config hint when no cloud SSH key matches.
    nokey_dir = tmp_path / "nokey"
    nokey_dir.mkdir()
    mgr_no_key, tr_no_key, _, _ = _setup_manager(nokey_dir)
    tr_no_key.ssh_keys = []
    assert main(["doctor"], manager=mgr_no_key) == 1
    doc_missing_txt = capsys.readouterr().out
    assert "ssh_hint:" in doc_missing_txt and "default_ssh_key_path" in doc_missing_txt

    # Human-readable default output for up, status, reap hint, destroy, and run.
    assert (
        main(
            [
                "up",
                "--project",
                "cli-cont",
                "--in-container",
                "rocm",
                "--no-watchdog",
            ],
            manager=mgr,
        )
        == 0
    )
    up_txt = capsys.readouterr().out
    assert (
        "LEASE READY" in up_txt
        and "ssh " in up_txt
        and "amd-gpu-lease destroy" in up_txt
    )
    run_id = next(line.split()[-1] for line in up_txt.splitlines() if "run_id:" in line)

    assert main(["status"], manager=mgr) == 0
    status_txt = capsys.readouterr().out
    assert "RUN_ID" in status_txt and run_id in status_txt

    # Cross-project orphan surfaces a reap hint when scoped to another project.
    tr.droplets[888] = {
        "id": 888,
        "name": "other-orphan",
        "status": "active",
        "size_slug": "gpu-mi300x1-192gb-devcloud",
        "tags": ["managed-by:amd-gpu-lease", "project:other-repo", "run:r888"],
    }
    assert main(["reap", "--project", "cli-cont", "--dry-run"], manager=mgr) == 0
    reap_txt = capsys.readouterr().out
    assert "reap (DRY-RUN)" in reap_txt and "--all-projects" in reap_txt
    tr.droplets.pop(888, None)

    assert main(["destroy", run_id], manager=mgr) == 0
    dest_txt = capsys.readouterr().out
    assert "DESTROYED" in dest_txt and run_id in dest_txt

    assert (
        main(["run", "--project", "cli-run", "--command", "echo hi"], manager=mgr) == 0
    )
    run_txt = capsys.readouterr().out
    assert "RUN OK" in run_txt and "remote:" in run_txt and "remote stdout" in run_txt


def test_cli_init_print_scopes_and_scope_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from amd_gpu_lease.config import parse_env_file
    from amd_gpu_lease.http_client import ProviderAuthError

    assert main(["init", "--provider", "devcloud", "--print-scopes"]) == 0
    txt = capsys.readouterr().out
    assert "droplet:create" in txt and "ssh_key:read" in txt and "billing:read" in txt

    assert main(["init", "--provider", "devcloud", "--print-scopes", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["provider"] == "devcloud"
    assert doc["env_var"] == "AMD_DEVCLOUD_TOKEN"

    # Seed existing credentials so init preserves comments and other provider keys.
    cfg_root = tmp_path / "xdg_cfg"
    cfg_dir = cfg_root / "amd-gpu-lease"
    cfg_dir.mkdir(parents=True)
    seed_creds = cfg_dir / "credentials.env"
    seed_creds.write_text(
        '# keep comment\nAMD_DEVCLOUD_TOKEN="old_dev_tok"\n', encoding="utf-8"
    )
    seed_creds.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))

    # Case 1: Interactive init with a missing required ssh_key:read scope (HTTP 403).
    class _MissingSSHKeyClient:
        def get_account(self) -> object:
            return {"status": "active"}

        def list_sizes(self) -> list[object]:
            return []

        def list_regions(self) -> list[object]:
            return []

        def list_images(self) -> list[object]:
            return []

        def list_ssh_keys(self) -> list[object]:
            raise ProviderAuthError(403, "HTTP 403: forbidden")

        def list_instances(self) -> list[object]:
            return []

        def get_balance(self) -> None:
            return None

    monkeypatch.setattr("amd_gpu_lease.cli.getpass.getpass", lambda _p: "ha_tok_new")
    monkeypatch.setattr("builtins.input", lambda _p: "acme-rocm")
    monkeypatch.setattr(
        "amd_gpu_lease.cli.build_provider_client",
        lambda _cfg, _tok: _MissingSSHKeyClient(),
    )
    rc = main(["init", "--provider", "hotaisle", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["missing_scopes"] == ["ssh_keys:read"]
    assert out["error_code"] == "MISSING_TOKEN_SCOPES"
    assert out["safe_to_provision"] is False

    new_creds = cfg_root / "amd-gpu-lease" / "credentials.env"
    assert (new_creds.stat().st_mode & 0o777) == 0o600
    parsed = parse_env_file(new_creds)
    assert parsed["AMD_DEVCLOUD_TOKEN"] == "old_dev_tok"
    assert parsed["HOTAISLE_API_KEY"] == "ha_tok_new"
    assert parsed["HOTAISLE_TEAM"] == "acme-rocm"

    # Case 2: Unexpected error during init never leaks the freshly pasted token.
    secret = "rp_super_secret_888"
    monkeypatch.setattr("amd_gpu_lease.cli.getpass.getpass", lambda _p: secret)
    monkeypatch.setattr(
        "amd_gpu_lease.cli.build_provider_client",
        lambda _cfg, tok: (_ for _ in ()).throw(RuntimeError(f"boom {tok}")),
    )
    assert main(["init", "--provider", "runpod", "--json"]) == 1
    leak_out = json.loads(capsys.readouterr().out)
    assert secret not in leak_out["error"]
    assert "***REDACTED***" in leak_out["error"]


def test_cli_dry_run_zero_provisioning_and_token_source(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from amd_gpu_lease.config import inspect_token_source

    mgr, tr, _, _ = _setup_manager(tmp_path)
    assert (
        main(
            [
                "run",
                "--dry-run",
                "--project",
                "dry-demo",
                "--command",
                "echo hi",
                "--ttl",
                "30",
                "--json",
            ],
            manager=mgr,
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["no_instance_created"] is True
    assert plan["price_hourly"] == 1.99
    assert plan["max_estimated_cost_usd"] == pytest.approx(0.995, rel=1e-3)
    assert not any(m == "POST" for m, _, _ in tr.requests_log)
    assert mgr.store.list_active() == []

    assert (
        main(["up", "--dry-run", "--project", "dry-up", "--ttl", "15"], manager=mgr)
        == 0
    )
    dry_txt = capsys.readouterr().out
    assert "DRY-RUN PREFLIGHT PASSED" in dry_txt
    assert not any(m == "POST" for m, _, _ in tr.requests_log)

    # Verify token_source provenance reporting without exposing secret values.
    cfg_root = tmp_path / "xdg_prov"
    creds_file = cfg_root / "amd-gpu-lease" / "credentials.env"
    creds_file.parent.mkdir(parents=True)
    creds_file.write_text('AMD_DEVCLOUD_TOKEN="hidden_val"\n', encoding="utf-8")
    creds_file.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
    monkeypatch.delenv("AMD_DEVCLOUD_TOKEN", raising=False)
    src_file, _ = inspect_token_source(provider="devcloud")
    assert src_file is not None
    assert src_file.startswith("file:") and "hidden_val" not in src_file

    monkeypatch.setenv("AMD_DEVCLOUD_TOKEN", "env_secret_val")
    src_env, _ = inspect_token_source(provider="devcloud")
    assert src_env == "env:AMD_DEVCLOUD_TOKEN"


def test_cli_run_maps_expected_artifacts_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, tr, ex, _ = _setup_manager(tmp_path)
    ex.remote_files["/root/lease_job/out/summary.json"] = b'{"ok":true}'
    args = [
        "run",
        "--project",
        "mapped",
        "--command",
        "collect",
        "--artifact-dir",
        str(tmp_path / "results"),
        "--expect",
        "reports/local.json=out/summary.json",
        "--json",
    ]
    assert main([*args, "--dry-run"], manager=mgr) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [x["local_relpath"] for x in plan["expected_artifacts"]] == [
        "reports/local.json"
    ]
    assert not any(m == "POST" for m, _, _ in tr.requests_log)
    assert main(args, manager=mgr) == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["artifact_status"] == "complete"
    assert outcome["lease"]["state"] == "destroyed"
    assert (tmp_path / "results/reports/local.json").read_bytes() == b'{"ok":true}'
    assert main([*args, "--expect", "reports/local.json=other.json"], manager=mgr) == 1
    assert "Duplicate local" in json.loads(capsys.readouterr().out)["error"]


def test_structured_failure_guidance_and_cost_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from amd_gpu_lease.models import RemoteRunResult
    from tests.fakes import FakeDevCloudTransport, FakeSSHExecutor

    tr = FakeDevCloudTransport()
    ex = FakeSSHExecutor()
    mgr, _, _, _ = _setup_manager(tmp_path, transport=tr, executor=ex)

    # 1. Unavailable size is safe_to_provision=True and never suggests bare reap.
    assert (
        main(
            [
                "up",
                "--project",
                "bad-size",
                "--size",
                "gpu-mi300x8-1536gb-devcloud",
                "--json",
            ],
            manager=mgr,
        )
        == 1
    )
    size_err = json.loads(capsys.readouterr().out)
    assert size_err["ok"] is False
    assert size_err["error_code"] == "SIZE_UNAVAILABLE"
    assert size_err["retryable"] is False
    assert size_err["safe_to_provision"] is True
    assert "offers --provider devcloud" in size_err["next_action"]

    # 2. Lease records persist cost snapshot metadata without blocking provisioning.
    assert (
        main(["up", "--project", "cost-snap", "--ttl", "1", "--json"], manager=mgr) == 0
    )
    up_doc = json.loads(capsys.readouterr().out)
    run_id = up_doc["run_id"]
    assert up_doc["price_hourly"] == 1.99
    assert up_doc["billable_minutes"] == 5
    assert up_doc["max_estimated_cost_usd"] == pytest.approx(0.1658, rel=1e-3)

    # 3. Concurrency conflict sets safe_to_provision=False and respects authorization.
    assert main(["up", "--project", "second", "--json"], manager=mgr) == 1
    conc_err = json.loads(capsys.readouterr().out)
    assert conc_err["error_code"] == "CONCURRENCY_LIMIT_REACHED"
    assert conc_err["retryable"] is False
    assert conc_err["safe_to_provision"] is False
    assert "reap " not in conc_err["next_action"]
    assert "status --provider devcloud --json" in conc_err["next_action"]

    # 4. Destroy failure sets DESTROY_UNCONFIRMED with targeted destroy next_action.
    tr.never_404_on_delete = True
    assert main(["destroy", run_id, "--json"], manager=mgr) == 1
    dest_err = json.loads(capsys.readouterr().out)
    assert dest_err["error_code"] == "DESTROY_UNCONFIRMED"
    assert dest_err["retryable"] is True
    assert dest_err["safe_to_provision"] is False
    assert f"destroy {run_id} --provider devcloud" in dest_err["next_action"]
    assert "reap " not in dest_err["next_action"]

    # Clean up properly.
    tr.never_404_on_delete = False
    assert main(["destroy", run_id, "--json"], manager=mgr) == 0
    capsys.readouterr()

    # 5. Failed run with confirmed destroy vs --keep-on-failure.
    ex.command_results["boom"] = RemoteRunResult(
        command="boom", returncode=3, stdout="", stderr="fail", duration_s=0.1
    )
    assert (
        main(
            ["run", "--project", "f1", "--command", "boom", "--json"],
            manager=mgr,
        )
        == 1
    )
    run_fail = json.loads(capsys.readouterr().out)
    assert run_fail["error_code"] == "REMOTE_COMMAND_FAILED"
    assert run_fail["retryable"] is False
    assert run_fail["safe_to_provision"] is True
    assert run_fail["lease"]["state"] == "destroyed"

    assert (
        main(
            [
                "run",
                "--project",
                "f2",
                "--command",
                "boom",
                "--keep-on-failure",
                "--json",
            ],
            manager=mgr,
        )
        == 1
    )
    kept_fail = json.loads(capsys.readouterr().out)
    assert kept_fail["error_code"] == "JOB_FAILED_KEPT_FOR_DEBUG"
    assert kept_fail["safe_to_provision"] is False
    kept_id = kept_fail["lease"]["run_id"]
    assert f"destroy {kept_id} --provider devcloud" in kept_fail["next_action"]
    assert main(["destroy", kept_id, "--json"], manager=mgr) == 0
    capsys.readouterr()

    # 6. Rollback failure recommends targeted destroy, never bare reap.
    tr.never_404_on_delete = True
    mgr.watchdog_launcher = lambda _rec: (_ for _ in ()).throw(
        RuntimeError("Watchdog failed to start")
    )
    assert main(["up", "--project", "rb-fail", "--json"], manager=mgr) == 1
    rb_err = json.loads(capsys.readouterr().out)
    assert rb_err["error_code"] == "ROLLBACK_DESTROY_FAILED"
    assert rb_err["safe_to_provision"] is False
    assert "reap " not in rb_err["error"]
    assert "reap " not in rb_err["next_action"]
    assert "destroy " in rb_err["next_action"]


@pytest.mark.parametrize("status", [401, 403, 503])
def test_destroy_retry_guidance_distinguishes_permissions_from_transient_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="cleanup")
    path = f"/v2/droplets/{lease.instance_id}"
    for args in (["destroy", lease.run_id], ["reap", "--project", lease.project]):
        tr.transient_errors[("DELETE", path)] = [status] * 3
        assert main([*args, "--json"], manager=mgr) == 1
        failure = json.loads(capsys.readouterr().out)
        assert failure["error_code"] == "DESTROY_UNCONFIRMED"
        assert failure["retryable"] is (status == 503)
        assert failure["safe_to_provision"] is False
        assert lease.run_id in failure["next_action"]
        if status in {401, 403}:
            assert "permission" in failure["next_action"].lower()
        assert lease.instance_id in tr.droplets


@pytest.mark.parametrize("statuses", [(403, 503), (401, 403), (503, 503)])
def test_reap_recommends_retry_only_for_transient_targets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], statuses: tuple[int, int]
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    leases = [mgr.up(project="mixed", allow_multiple=True) for _ in statuses]
    for lease, status in zip(leases, statuses, strict=True):
        mgr.store.save(replace(lease, ttl_deadline=lease.created_at))
        path = f"/v2/droplets/{lease.instance_id}"
        tr.transient_errors[("DELETE", path)] = [status] * 3

    assert main(["reap", "--project", "mixed", "--json"], manager=mgr) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error_code"] == "REAP_PARTIAL_FAILURE"
    assert report["retryable"] is all(code == 503 for code in statuses)
    assert not report["safe_to_provision"]
    errors = {e["target"]: e for e in report["errors"]}
    for lease, status in zip(leases, statuses, strict=True):
        error = errors[lease.run_id]
        assert error["retryable"] is (status == 503)
        if status == 503:
            assert lease.run_id in report["next_action"]
        else:
            assert lease.run_id not in report["next_action"]
            assert "permission" in error["next_action"]
            assert "errors" in report["next_action"]
    assert ("Retry" in report["next_action"]) == (503 in statuses)


def test_confirm_absent_requires_unresolved_run_and_valid_empty_lookup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, tr, _, _ = _setup_manager(tmp_path)
    tr.transient_errors[("POST", "/v2/droplets")] = [504]
    assert main(["up", "--project", "lost", "--json"], manager=mgr) == 1
    error = json.loads(capsys.readouterr().out)
    assert error["error_code"] == "PROVISION_UNCONFIRMED"
    (lease,) = mgr.store.list_active()
    assert (
        lease.run_id in error["next_action"]
        and "--confirm-absent" in error["next_action"]
    )
    args = ["destroy", lease.run_id, "--confirm-absent"]
    tr.transient_errors[("GET", "/v2/droplets")] = [200]
    assert main([*args, "--json"], manager=mgr) == 1
    assert not json.loads(capsys.readouterr().out)["safe_to_provision"]
    assert mgr.store.list_active() == [lease]
    assert main(args, manager=mgr) == 0
    text = capsys.readouterr().out
    assert "ABSENCE CONFIRMED" in text and "DESTROYED" not in text
    report = mgr.status(run_id=lease.run_id).to_compact_dict()
    assert report["teardown_status"] == "failed_no_instance"
    assert report["teardown_confirmed"]
    assert "destroyed_at" not in report["leases"][0]

    ready = mgr.up(project="replacement")
    for target in (ready.run_id, str(ready.instance_id), "9999"):
        assert main(["destroy", target, "--confirm-absent", "--json"], manager=mgr) == 1
        assert not json.loads(capsys.readouterr().out)["safe_to_provision"]
    assert mgr.store.list_active() == [ready]
    assert all(method != "DELETE" for method, _, _ in tr.requests_log)


def test_status_text_distinguishes_archived_and_unknown_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, _, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="finished")
    mgr.destroy(lease.run_id)
    assert main(["status", "--run-id", lease.run_id], manager=mgr) == 0
    archived = capsys.readouterr().out
    assert lease.run_id in archived and "destroyed" in archived
    assert "archived" in archived.lower() and "local_leases=0" in archived

    assert main(["status", "--run-id", "unknown-id"], manager=mgr) == 0
    missing = capsys.readouterr().out
    assert "unknown-id" in missing and "not found" in missing.lower()


def test_compact_cleanup_preview_targets_recorded_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    mgr, tr, _, _ = _setup_manager(tmp_path)
    lease = mgr.up(project="chosen-project")
    mgr.store.save(replace(lease, ttl_deadline=lease.created_at))
    args = ["status", "--run-id", lease.run_id, "--compact", "--json"]
    assert main(args, manager=mgr) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["teardown_status"] == "cleanup_needed"
    command = shlex.split(result["next_action"].split("'")[1])
    assert command[:2] == ["amd-gpu-lease", "reap"] and "--dry-run" in command
    assert main(command[1:], manager=mgr) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["scope_project"] == lease.project
    assert preview["destroy_targets"] == [lease.run_id]
    assert lease.instance_id in tr.droplets


def test_cli_status_compact_resume_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mgr, tr, ex, _ = _setup_manager(tmp_path)
    out_dir = tmp_path / "compact_out"
    ex.remote_files["/root/lease_job/out/summary.json"] = b'{"passed":true}'

    # Clean state
    assert main(["status", "--compact", "--json"], manager=mgr) == 0
    clean = json.loads(capsys.readouterr().out)
    assert clean["teardown_status"] == "clean"
    assert clean["teardown_confirmed"] is True
    assert clean["leases"] == []
    assert "cloud_instances" not in clean

    # Active lease with expected artifact
    assert (
        main(
            [
                "up",
                "--project",
                "resume-demo",
                "--ttl",
                "20",
                "--in-container",
                "rocm",
                "--artifact-dir",
                str(out_dir),
                "--expect",
                "summary.json=out/summary.json",
                "--json",
            ],
            manager=mgr,
        )
        == 0
    )
    run_id = json.loads(capsys.readouterr().out)["run_id"]

    assert main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr) == 0
    active = json.loads(capsys.readouterr().out)
    assert active["teardown_status"] == "active"
    assert active["teardown_confirmed"] is False
    assert len(active["leases"]) == 1
    entry = active["leases"][0]
    assert entry["run_id"] == run_id
    assert entry["remaining_ttl_seconds"] > 0
    assert entry["artifact_status"] == "pending"
    assert entry["artifacts_expected"] == 1
    assert entry["in_container"] == "rocm"
    assert entry["price_hourly"] == 1.99

    # Human-readable compact output
    assert main(["status", "--compact"], manager=mgr) == 0
    txt = capsys.readouterr().out
    assert run_id in txt and "REM_TTL" in txt

    # Destroy lease and confirm compact resume reports destroyed_confirmed + artifacts
    assert main(["destroy", run_id, "--json"], manager=mgr) == 0
    capsys.readouterr()

    assert main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["teardown_status"] == "destroyed_confirmed"
    assert after["teardown_confirmed"] is True
    assert len(after["leases"]) == 1
    done_entry = after["leases"][0]
    assert done_entry["archived"] is True
    assert done_entry["teardown_confirmed"] is True
    assert done_entry["artifact_status"] == "complete"
    assert done_entry["artifacts_present"] == 1

    # Fail-closed: if an archived run reappears on cloud, teardown is not confirmed
    tr.droplets[9999] = {
        "id": 9999,
        "name": f"lease-resume-demo-{run_id.lower()}",
        "status": "active",
        "size_slug": tr.sizes[0]["slug"],
        "tags": [
            "managed-by:amd-gpu-lease",
            "project:resume-demo",
            f"run:{run_id}",
        ],
    }
    assert main(["status", "--run-id", run_id, "--compact", "--json"], manager=mgr) == 0
    orphan_live = json.loads(capsys.readouterr().out)
    assert orphan_live["teardown_confirmed"] is False
    assert orphan_live["teardown_status"] == "cleanup_needed"
    assert orphan_live["leases"][0]["teardown_status"] == "orphan_still_live"

    # Archived FAILED lease (no instance created) must not report active/cleanup_needed
    tr.droplets.clear()
    tr.transient_errors[("POST", "/v2/droplets")] = [422]
    assert main(["up", "--project", "rejected", "--json"], manager=mgr) == 1
    rej_err = json.loads(capsys.readouterr().out)
    assert rej_err["error_code"] == "PROVISION_REJECTED"
    assert rej_err["safe_to_provision"] is True
    archived_files = sorted(mgr.store.archive_dir.glob("*.json"))
    failed_id = next(p.stem for p in archived_files if p.stem != run_id)
    assert (
        main(["status", "--run-id", failed_id, "--compact", "--json"], manager=mgr) == 0
    )
    failed_compact = json.loads(capsys.readouterr().out)
    assert failed_compact["teardown_status"] == "failed_no_instance"
    assert failed_compact["teardown_confirmed"] is True
    assert failed_compact["leases"][0]["teardown_status"] == "failed_no_instance"

    # doctor failure returns structured error_code and safe_to_provision=False
    tr.ssh_keys = []
    assert main(["doctor", "--json"], manager=mgr) == 1
    doc_fail = json.loads(capsys.readouterr().out)
    assert doc_fail["error_code"] == "SSH_KEY_NOT_FOUND"
    assert doc_fail["safe_to_provision"] is False
    assert "doctor --provider devcloud" in doc_fail["next_action"]
