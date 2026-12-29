# SPDX-License-Identifier: Apache-2.0

"""Exercise bundled agent workflows without a cloud account."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from tests.fakes import FakeDevCloudTransport

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "amd-gpu-lease"
CLI = Path(sys.executable).with_name("amd-gpu-lease")
RECIPE = ROOT / "examples" / "vllm_pr_test.sh"
ROCM_SMOKE_RECIPE = ROOT / "examples" / "rocm_smoke_test.sh"
HIP_KERNEL_RECIPE = ROOT / "examples" / "hip_kernel_test.sh"


def test_skill_entry_delegates_to_the_active_cli() -> None:
    entry = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert "name: amd-gpu-lease" in entry
    assert re.findall(r"`(amd-gpu-lease [^`]+)`", entry) == ["amd-gpu-lease skill"]
    assert "references/" not in entry
    assert not (SKILL / "references").exists()


def test_skill_overview_works_offline_outside_checkout(tmp_path: Path) -> None:
    config = tmp_path / "amd-gpu-lease" / "config.json"
    config.parent.mkdir()
    config.write_text("invalid config must not prevent reading guides")
    env = {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path)}
    version = subprocess.check_output([CLI, "--version"], text=True).strip()
    overview = subprocess.check_output(
        [CLI, "skill"], cwd=tmp_path, env=env, text=True, timeout=10
    )
    assert version in overview
    assert "amd-gpu-lease skill recovery" in overview
    assert "explicit paid intent" in overview
    assert "Never treat missing command output as confirmed destruction" in overview


def test_vllm_recipe_preview_pins_offer(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("PROVIDER", "devcloud")
    monkeypatch.setenv("VLLM_IMAGE", local_cloud.images[0]["slug"])
    monkeypatch.setenv("REGION", "atl1")
    local_cloud.sizes[0]["slug"] = "chosen-mi300x-1x"
    monkeypatch.setenv("SIZE", "chosen-mi300x-1x")
    monkeypatch.setenv("TTL_MINUTES", "20")
    proc = subprocess.run(
        ["bash", str(RECIPE), "--dry-run", "12345", "tests/test_gpu.py::test_shape[1]"],
        cwd=tmp_path,
        timeout=10,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] and plan["watchdog_enabled"]
    assert plan["project"] == "vllm-pr-12345"
    assert plan["in_container"] == "rocm" and plan["ttl_minutes"] == 20
    assert plan["size"] == "chosen-mi300x-1x" and plan["region"] == "atl1"
    assert [a["local_relpath"] for a in plan["expected_artifacts"]] == [
        "summary.json",
        "pytest.log",
    ]
    assert all(m == "GET" for m, _, _ in local_cloud.requests_log)


@pytest.mark.parametrize(
    ("recipe", "expected_project", "expected_artifacts"),
    [
        (ROCM_SMOKE_RECIPE, "rocm-smoke", ["summary.json"]),
        (HIP_KERNEL_RECIPE, "hip-kernel-test", ["summary.json", "hip_build.log"]),
    ],
)
def test_generic_rocm_and_hip_recipes_preview_without_vllm(
    recipe: Path,
    expected_project: str,
    expected_artifacts: list[str],
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("PROVIDER", "devcloud")
    monkeypatch.setenv("REGION", "atl1")
    monkeypatch.setenv("TTL_MINUTES", "15")
    proc = subprocess.run(
        ["bash", str(recipe), "--dry-run"],
        cwd=tmp_path,
        timeout=10,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] and plan["watchdog_enabled"]
    assert plan["project"] == expected_project
    assert plan["image"] == local_cloud.images[0]["slug"]
    assert plan["in_container"] == "rocm" and plan["ttl_minutes"] == 15
    assert [a["local_relpath"] for a in plan["expected_artifacts"]] == (
        expected_artifacts
    )
    assert "vllm" not in recipe.read_text(encoding="utf-8").lower()
    assert all(m == "GET" for m, _, _ in local_cloud.requests_log)


def test_hip_example_rejects_nan_device_output(tmp_path: Path) -> None:
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Host C++ compiler required for the HIP example regression")

    # Capture the actual generated workload without contacting a provider.
    runner = subprocess.check_output(
        [
            "bash",
            "-c",
            """
            amd-gpu-lease() {
                while [[ $# -gt 0 && "$1" != --script ]]; do shift; done
                cat "$2"
            }
            source "$0" --dry-run
            """,
            str(HIP_KERNEL_RECIPE),
        ],
        cwd=tmp_path,
        text=True,
        timeout=10,
    )
    source = runner.split("<<'CPP'\n", 1)[1].split("\nCPP\n", 1)[0]
    binary = tmp_path / "saxpy"
    subprocess.run(
        [compiler, "-I", ROOT / "tests/fixtures", "-x", "c++", "-", "-o", binary],
        input=source,
        text=True,
        check=True,
        timeout=30,
    )
    result = tmp_path / "result.json"
    env = os.environ.copy()
    env.pop("INJECT_NAN", None)
    subprocess.run([binary, result], env=env, check=True, timeout=10)
    assert json.loads(result.read_text())["passed"] is True
    env["INJECT_NAN"] = "1"
    failed = subprocess.run([binary, tmp_path / "nan.json"], env=env, timeout=10)
    assert failed.returncode == 1


def read_guide(*args: str) -> str:
    return subprocess.check_output([CLI, "skill", *args], text=True, timeout=10)


def test_skill_topics_and_shell_examples() -> None:
    topics = {
        "discovery": "Discovery and selection",
        "run": "one-shot jobs",
        "interactive": "multiple rounds on one lease",
        "sdk": "Python SDK",
        "providers": "Provider differences",
        "recovery": "Recovery and cleanup",
    }
    overview = read_guide()
    assert set(re.findall(r"amd-gpu-lease skill (\w+)", overview)) == set(topics)
    for topic, heading in topics.items():
        doc = read_guide(topic)
        assert heading in doc
        assert "](./" not in doc
        assert set(re.findall(r"amd-gpu-lease skill (\w+)", doc)) <= set(topics)
        for block in re.findall(r"```bash\n(.*?)```", doc, re.S):
            subprocess.run(["bash", "-n"], input=block, text=True, check=True)
        for line in doc.splitlines():
            # Cleanup instructions must be safe to paste during inspection.
            if line.startswith("amd-gpu-lease reap "):
                assert "--dry-run" in line and "--project" in line


@pytest.mark.parametrize("topic", ["rocm", "vllm", "../cli.py"])
def test_skill_rejects_unknown_topics(topic: str) -> None:
    result = subprocess.run(
        [CLI, "skill", topic], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
    assert not result.stdout


def test_skill_sdk_example_previews_without_provisioning(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    reference = read_guide("sdk")
    code, paid = re.findall(r"```python\n(.*?)```", reference, re.S)
    namespace: dict[str, Any] = {}
    exec(compile(code, "sdk.md", "exec"), namespace)
    plan = namespace["plan"]
    assert plan["watchdog_enabled"] and plan["no_instance_created"]
    assert plan["size"] == local_cloud.sizes[0]["slug"]
    assert plan["expected_artifacts"][0]["required"]
    assert "summary.json" in namespace["job"].command
    namespace["approved_budget_usd"] = 0.01
    with pytest.raises(SystemExit, match="budget"):
        exec(compile(paid, "sdk.md", "exec"), namespace)
    local_cloud.sizes[0]["price_hourly"] = 0
    with pytest.raises(SystemExit, match="priced offer"):
        exec(compile(code, "sdk.md", "exec"), {})
    local_cloud.sizes.clear()
    with pytest.raises(SystemExit, match="offer"):
        exec(compile(code, "sdk.md", "exec"), {})
    assert all(m == "GET" for m, _, _ in local_cloud.requests_log)


@pytest.mark.parametrize("guide", ["run", "interactive"])
def test_documented_mode_previews(
    guide: str,
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("SIZE", local_cloud.sizes[0]["slug"])
    monkeypatch.setenv("IMAGE", local_cloud.images[0]["slug"])
    monkeypatch.setenv("REGION", "atl1")
    (tmp_path / "bench.sh").write_text("echo ok\n")
    with tarfile.open(tmp_path / "bundle.tar.gz", "w:gz") as tar:
        tar.add(tmp_path / "bench.sh", arcname="bench.sh")
    example = read_guide(guide)
    preview = re.findall(r"```bash\n(.*?)```", example, re.S)[0]
    assert "--dry-run" in preview
    run = subprocess.run(
        ["bash", "-ec", preview],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
    plan = json.loads(run.stdout)
    assert plan["dry_run"] and plan["watchdog_enabled"]
    assert plan["expected_artifacts"][0]["required"]
    assert plan["in_container"] == "rocm"
    assert all(m == "GET" for m, _, _ in local_cloud.requests_log)


def test_cleanup_guide_previews_only_the_selected_project(
    tmp_path: Path,
    local_cloud: FakeDevCloudTransport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("PROVIDER", "devcloud")
    monkeypatch.setenv("PROJECT", "mine")
    for instance_id, project in [(981, "mine"), (982, "other")]:
        local_cloud.droplets[instance_id] = {
            "id": instance_id,
            "name": project,
            "status": "active",
            "size_slug": local_cloud.sizes[0]["slug"],
            "tags": ["managed-by:amd-gpu-lease", f"project:{project}"],
        }
    guide = read_guide("recovery")
    preview = re.findall(r"```bash\n(.*?)```", guide, re.S)[0]
    proc = subprocess.run(
        ["bash", "-ec", preview],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    status, end = json.JSONDecoder().raw_decode(proc.stdout)
    result = json.loads(proc.stdout[end:])
    assert status["total_cloud_instances"] == 2
    assert result["dry_run"] and result["destroy_targets"] == ["981"]
    assert result["other_projects_with_reapable"] == ["other"]
    assert all(method == "GET" for method, _, _ in local_cloud.requests_log)
    assert len(local_cloud.droplets) == 2
