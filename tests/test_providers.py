# SPDX-License-Identifier: Apache-2.0

"""Multi-provider backend tests: DigitalOcean, Hot Aisle, RunPod, and Vultr."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from amd_gpu_lease.config import LeaseConfig, load_config, load_token
from amd_gpu_lease.models import (
    ConnectivityReport,
    ConnectivityVerdict,
    LeaseState,
    RemoteRunResult,
)
from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
from amd_gpu_lease.providers.hotaisle import HotAisleProvider
from amd_gpu_lease.providers.runpod import RunPodProvider
from amd_gpu_lease.providers.vultr import VultrProvider
from amd_gpu_lease.state_machine import LeaseManager, ProvisionSpec, RunJobSpec
from amd_gpu_lease.store import LeaseStore


def _make_ssh_keypair(tmp_path: Path) -> tuple[Path, str]:
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    blob = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"K" * 32
    line = f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} test@local\n"
    priv.write_text("PRIVATE", encoding="utf-8")
    pub.write_text(line, encoding="utf-8")
    return priv, line.strip()


class _RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, str | None]] = []

    def wait_for_ssh(
        self,
        host: str,
        port: int,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> bool:
        del key_path, timeout_s
        self.calls.append(("wait", host, port, user))
        return True

    def upload(
        self,
        host: str,
        port: int,
        local_path: Path,
        remote_path: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> None:
        del local_path, remote_path, key_path, timeout_s
        self.calls.append(("upload", host, port, user))

    def run_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> RemoteRunResult:
        del key_path, timeout_s
        self.calls.append(("run", host, port, user))
        return RemoteRunResult(
            command=command, returncode=0, stdout="ok\n", stderr="", duration_s=0.1
        )

    def download(
        self,
        host: str,
        port: int,
        remote_path: str,
        local_path: Path,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> None:
        del remote_path, key_path, timeout_s
        self.calls.append(("download", host, port, user))
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text("ok", encoding="utf-8")


def _ready_probe(
    host: str,
    *,
    ssh_port: int = 22,
    proxy: str | None = None,
    timeout_s: float = 3.0,
    check_http: bool = True,
) -> ConnectivityReport:
    del proxy, timeout_s, check_http
    return ConnectivityReport(
        host=host,
        ssh_port=ssh_port,
        http_port=80,
        proxy=None,
        verdict=ConnectivityVerdict.SSH_READY,
        ssh_tcp_connected=True,
        ssh_banner_received=True,
        http_reachable=False,
        detail="ok",
    )


class _DictTransport:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]:
        del timeout_s
        parsed_body = json.loads(body.decode("utf-8")) if body else None
        self.requests.append((method, url, dict(headers), parsed_body))
        status, payload = self._handler(method, url, headers, parsed_body)
        encoded = json.dumps(payload).encode("utf-8") if payload is not None else b""
        return status, {"content-type": "application/json"}, encoded


def test_digitalocean_provider_mi325x_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds = tmp_path / "credentials.env"
    creds.write_text('DIGITALOCEAN_TOKEN="do_tok_123"\n', encoding="utf-8")
    creds.chmod(0o600)
    monkeypatch.delenv("DIGITALOCEAN_TOKEN", raising=False)
    monkeypatch.delenv("DO_API_TOKEN", raising=False)

    cfg = load_config(
        config_path=tmp_path / "config.json",
        credentials_path=creds,
        state_dir=tmp_path / "state",
        provider="digitalocean",
    )
    tok, warnings = load_token(creds, provider="digitalocean")
    assert cfg.provider == "digitalocean"
    assert cfg.api_base_url == "https://api.digitalocean.com"
    assert cfg.default_size == "gpu-mi300x1-192gb"
    assert tok == "do_tok_123"
    assert warnings == []

    def _handler(
        method: str, url: str, _headers: dict[str, str], _body: Any
    ) -> tuple[int, Any]:
        assert url.startswith("https://api.digitalocean.com/v2/")
        if method == "GET" and "/v2/sizes" in url:
            return 200, {
                "sizes": [
                    {
                        "slug": "gpu-mi325x1-256gb",
                        "vcpus": 20,
                        "memory": 163840,
                        "disk": 720,
                        "price_hourly": 3.1,
                        "regions": ["atl1"],
                        "available": True,
                        "description": "1x AMD MI325X",
                        "gpu_info": {"count": 1, "vram": {"amount": 256}},
                    }
                ],
                "links": {"pages": {}},
                "meta": {"total": 1},
            }
        return 404, {"message": "not found"}

    client = DigitalOceanV2Provider(
        "do_tok_123", provider_name="digitalocean", transport=_DictTransport(_handler)
    )
    sizes = client.list_sizes()
    assert len(sizes) == 1
    assert sizes[0].provider == "digitalocean"
    assert sizes[0].gpu_model == "MI325X"
    assert sizes[0].gpu_count == 1
    assert sizes[0].topology == "single"


def test_hotaisle_provider_full_closed_loop_with_hotaisle_ssh_user(
    tmp_path: Path,
) -> None:
    priv_key, pub_line = _make_ssh_keypair(tmp_path)
    vms: dict[str, dict[str, Any]] = {}
    specs_1x = {
        "cpu_cores": 16,
        "ram_capacity": 192 * (1024**3),
        "disk_capacity": 1000 * (1024**3),
        "gpus": [{"count": 1, "model": "MI300X"}],
    }

    def _handler(
        method: str, url: str, headers: dict[str, str], body: Any
    ) -> tuple[int, Any]:
        assert headers["Authorization"] == "Token ha_secret_key"
        if method == "GET" and url.endswith("/teams/"):
            return 200, [{"handle": "acme-rocm"}]
        if method == "GET" and url.endswith(
            "/teams/acme-rocm/virtual_machines/available/"
        ):
            return 200, [
                {"OnDemandPrice": 299, "Quantity": 4, "Specs": specs_1x},
            ]
        if method == "GET" and url.endswith("/user/ssh_keys/"):
            return 200, [{"id": 7, "authorized_key": pub_line}]
        if method == "GET" and url.endswith("/teams/acme-rocm/virtual_machines/"):
            return 200, list(vms.values())
        if method == "POST" and url.endswith("/teams/acme-rocm/virtual_machines/"):
            # Specs must be flattened at top level for VM creation.
            assert body["cpu_cores"] == 16
            assert body["gpus"] == [{"count": 1, "model": "MI300X"}]
            vm_id = "ha-vm-001"
            vms[vm_id] = {
                "deployment_id": vm_id,
                "name": body["name"],
                "state": "running",
                "ip_address": "198.51.100.55",
                "username": "hotaisle",
                "specs": specs_1x,
            }
            return 201, vms[vm_id]
        if method == "GET" and "/teams/acme-rocm/virtual_machines/ha-vm-001/" in url:
            if "ha-vm-001" not in vms:
                return 404, {"detail": "Not found"}
            return 200, vms["ha-vm-001"]
        if method == "DELETE" and "/teams/acme-rocm/virtual_machines/ha-vm-001/" in url:
            vms.pop("ha-vm-001", None)
            return 204, None
        return 404, {"detail": "unhandled"}

    tr = _DictTransport(_handler)
    client = HotAisleProvider("ha_secret_key", transport=tr, sleep_fn=lambda _: None)
    executor = _RecordingExecutor()
    cfg = LeaseConfig(
        provider="hotaisle",
        api_base_url=client.base_url,
        default_region="us-central",
        default_size="hotaisle-mi300x-1x",
        default_image="ubuntu-rocm",
        default_ssh_key_path=priv_key,
        alt_ssh_port=None,
        state_dir=tmp_path / "state",
        ssh_user="hotaisle",
    )
    mgr = LeaseManager(
        cfg,
        client,
        LeaseStore(cfg.state_dir),
        executor=executor,
        probe_fn=_ready_probe,
        sleep_fn=lambda _: None,
    )
    doc = mgr.doctor()
    assert doc["ok"] is True
    assert doc["provider"] == "hotaisle"

    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="vllm-tune", ttl_minutes=20),
        RunJobSpec(command="rocminfo"),
    )
    assert outcome.ok is True
    assert outcome.lease.provider == "hotaisle"
    assert outcome.lease.state == LeaseState.DESTROYED
    assert outcome.lease.ssh_user == "hotaisle"
    assert outcome.lease.remote_dir == "/home/hotaisle/lease_job"
    assert ("run", "198.51.100.55", 22, "hotaisle") in executor.calls
    assert not vms


def test_runpod_provider_nat_ssh_port_and_container_pod_lifecycle(
    tmp_path: Path,
) -> None:
    priv_key, pub_line = _make_ssh_keypair(tmp_path)
    pods: dict[str, dict[str, Any]] = {}
    poll_count = {"n": 0}

    def _handler(
        method: str, url: str, headers: dict[str, str], body: Any
    ) -> tuple[int, Any]:
        assert headers["Authorization"] == "Bearer rp_secret_key"
        if method == "GET" and "/catalog/gpus?product=POD" in url:
            return 200, {
                "gpus": [
                    {
                        "id": "AMD Instinct MI300X OAM",
                        "name": "MI300X",
                        "displayName": "MI300X",
                        "memoryInGb": 192,
                        "manufacturer": "AMD",
                        "secureCloud": True,
                        "price": {"secure": 2.39},
                        "maxCount": {"secure": 8},
                        "availability": "HIGH",
                        "dataCenters": [
                            {
                                "id": "US-TX-3",
                                "name": "US Texas 3",
                                "availability": "HIGH",
                            }
                        ],
                    }
                ]
            }
        if method == "GET" and url.endswith("/pods"):
            return 200, {"pods": list(pods.values())}
        if method == "POST" and url.endswith("/pods"):
            assert body["gpu"] == {"id": "AMD Instinct MI300X OAM", "count": 1}
            assert body["ports"] == ["22/tcp"]
            assert body["startSsh"] is True
            assert body["env"]["PUBLIC_KEY"] == pub_line
            pod = {
                "id": "pod_amd_42",
                "name": body["name"],
                "status": "PROVISIONING",
                "image": body["image"],
                "gpu": body["gpu"],
                "publicIp": None,
                "portMappings": {},
            }
            pods["pod_amd_42"] = pod
            return 201, pod
        if method == "GET" and url.endswith("/pods/pod_amd_42"):
            pod = pods.get("pod_amd_42")
            if pod is None:
                return 404, {"message": "not found"}
            if pod["status"] == "PROVISIONING":
                poll_count["n"] += 1
                pod["status"] = "RUNNING"
                pod["publicIp"] = "203.0.113.88"
                pod["portMappings"] = {"22": 41022}
            return 200, pod
        if method == "DELETE" and url.endswith("/pods/pod_amd_42"):
            if "pod_amd_42" in pods:
                pods["pod_amd_42"]["status"] = "TERMINATED"
            return 200, {"id": "pod_amd_42", "status": "TERMINATED"}
        return 404, {"message": "unhandled"}

    tr = _DictTransport(_handler)
    client = RunPodProvider("rp_secret_key", transport=tr, sleep_fn=lambda _: None)
    executor = _RecordingExecutor()
    probed_ports: list[int] = []

    def _capture_probe(
        host: str,
        *,
        ssh_port: int = 22,
        proxy: str | None = None,
        timeout_s: float = 3.0,
        check_http: bool = True,
    ) -> ConnectivityReport:
        probed_ports.append(ssh_port)
        return _ready_probe(
            host,
            ssh_port=ssh_port,
            proxy=proxy,
            timeout_s=timeout_s,
            check_http=check_http,
        )

    cfg = LeaseConfig(
        provider="runpod",
        api_base_url=client.base_url,
        default_region="any",
        default_size="runpod-mi300x-1x",
        default_image="rocm/vllm:latest",
        default_ssh_key_path=priv_key,
        alt_ssh_port=None,
        state_dir=tmp_path / "state",
    )
    mgr = LeaseManager(
        cfg,
        client,
        LeaseStore(cfg.state_dir),
        executor=executor,
        probe_fn=_capture_probe,
        sleep_fn=lambda _: None,
    )
    assert mgr.doctor()["ok"] is True

    outcome = mgr.run_ephemeral(
        ProvisionSpec(project="vllm-ci", ttl_minutes=20),
        RunJobSpec(command="python3 -c 'import vllm'"),
    )
    assert outcome.ok is True
    assert outcome.lease.ssh_port == 41022
    assert outcome.lease.state == LeaseState.DESTROYED
    assert probed_ports == [41022]
    assert ("run", "203.0.113.88", 41022, "root") in executor.calls


def test_vultr_provider_bare_metal_base64_user_data_and_pagination(
    tmp_path: Path,
) -> None:
    priv_key, pub_line = _make_ssh_keypair(tmp_path)
    bms: dict[str, dict[str, Any]] = {}

    def _handler(
        method: str, url: str, headers: dict[str, str], body: Any
    ) -> tuple[int, Any]:
        assert headers["Authorization"] == "Bearer vultr_key_99"
        if method == "GET" and url.endswith("/account"):
            return 200, {
                "account": {
                    "balance": -12.5,
                    "pending_charges": 4.25,
                    "acls": ["provisioning", "manage_users"],
                }
            }
        if method == "GET" and "/plans-metal" in url:
            if "cursor=page2" not in url:
                return 200, {
                    "plans_metal": [
                        {
                            "id": "vbm-256c-2048gb-8-mi300x-gpu",
                            "cpu_count": 256,
                            "ram": 2097152,
                            "disk": 3840,
                            "disk_count": 8,
                            "monthly_cost": 14600,
                            "type": "MI300X",
                            "locations": ["ewr"],
                        }
                    ],
                    "meta": {"links": {"next": "page2"}},
                }
            return 200, {
                "plans_metal": [
                    {
                        "id": "vbm-256c-3072gb-8-mi325x-gpu",
                        "cpu_count": 256,
                        "ram": 3145728,
                        "disk": 3840,
                        "disk_count": 8,
                        "monthly_cost": 18250,
                        "type": "MI325X",
                        "locations": ["ewr"],
                    }
                ],
                "meta": {"links": {"next": ""}},
            }
        if method == "GET" and "/regions" in url:
            return 200, {
                "regions": [{"id": "ewr", "city": "New Jersey", "country": "US"}],
                "meta": {"links": {"next": ""}},
            }
        if method == "GET" and "/os" in url:
            return 200, {
                "os": [
                    {"id": 2284, "name": "Ubuntu 24.04 LTS x64", "family": "ubuntu"}
                ],
                "meta": {"links": {"next": ""}},
            }
        if method == "GET" and "/ssh-keys" in url:
            return 200, {
                "ssh_keys": [
                    {"id": "ssh-uuid-1", "name": "dev-key", "ssh_key": pub_line}
                ],
                "meta": {"links": {"next": ""}},
            }
        if method == "GET" and "/bare-metals?" in url:
            return 200, {
                "bare_metals": list(bms.values()),
                "meta": {"links": {"next": ""}},
            }
        if method == "POST" and url.endswith("/bare-metals"):
            assert body["os_id"] == 2284
            assert body["sshkey_id"] == ["ssh-uuid-1"]
            assert body["enable_ipv6"] is False
            assert body["backups"] == "disabled"
            decoded_ud = base64.b64decode(body["user_data"]).decode("utf-8")
            assert "ListenStream=0.0.0.0:2222" in decoded_ud
            bm_id = "cb676a46-66fd-4dfb-b839-443f2e6c0b60"
            bms[bm_id] = {
                "id": bm_id,
                "label": body["label"],
                "status": "active",
                "plan": body["plan"],
                "region": body["region"],
                "os_id": body["os_id"],
                "main_ip": "198.51.100.99",
                "tags": body["tags"],
            }
            return 202, {"bare_metal": bms[bm_id]}
        if (
            method == "GET"
            and "/bare-metals/cb676a46-66fd-4dfb-b839-443f2e6c0b60" in url
        ):
            bm = bms.get("cb676a46-66fd-4dfb-b839-443f2e6c0b60")
            if bm is None:
                return 404, {"error": "Not found"}
            return 200, {"bare_metal": bm}
        if (
            method == "DELETE"
            and "/bare-metals/cb676a46-66fd-4dfb-b839-443f2e6c0b60" in url
        ):
            bms.pop("cb676a46-66fd-4dfb-b839-443f2e6c0b60", None)
            return 204, None
        return 404, {"error": "unhandled"}

    tr = _DictTransport(_handler)
    client = VultrProvider("vultr_key_99", transport=tr, sleep_fn=lambda _: None)
    sizes = client.list_sizes()
    assert len(sizes) == 2
    assert {s.gpu_model for s in sizes} == {"MI300X", "MI325X"}
    assert all(s.gpu_count == 8 and s.topology == "multi" for s in sizes)

    # Dynamic OS name lookup resolves to live /v2/os ID without hardcoded IDs.
    with pytest.raises(ValueError, match="/v2/os"):
        client._resolve_os_id("NonExistentOS 99")

    cfg = LeaseConfig(
        provider="vultr",
        api_base_url=client.base_url,
        default_region="ewr",
        default_size="vbm-256c-2048gb-8-mi300x-gpu",
        default_image="Ubuntu 24.04 LTS x64",
        default_ssh_key_path=priv_key,
        state_dir=tmp_path / "state",
    )
    mgr = LeaseManager(
        cfg,
        client,
        LeaseStore(cfg.state_dir),
        executor=_RecordingExecutor(),
        probe_fn=_ready_probe,
        sleep_fn=lambda _: None,
    )
    assert mgr.doctor()["ok"] is True
    lease = mgr.up(project="tp8-bench", ttl_minutes=30)
    assert lease.instance_id == "cb676a46-66fd-4dfb-b839-443f2e6c0b60"
    destroyed = mgr.destroy(lease.run_id)
    assert not isinstance(destroyed, dict)
    assert destroyed.state == LeaseState.DESTROYED
    assert not bms


def test_multi_provider_lease_store_isolation(tmp_path: Path) -> None:
    from amd_gpu_lease.models import LeaseRecord
    from tests.fakes import FakeDevCloudTransport

    store = LeaseStore(tmp_path / "state")
    store.save(
        LeaseRecord(
            run_id="20261229T000000Z-abc123",
            project="vllm-test",
            state=LeaseState.READY,
            created_at="2026-12-29T00:00:00Z",
            ttl_minutes=30,
            ttl_deadline="2099-12-29T00:30:00Z",
            region="any",
            size="runpod-mi300x-1x",
            image="rocm/vllm:latest",
            instance_name="lease-vllm-test-20261229t000000z-abc123",
            tags=("managed-by:amd-gpu-lease", "project:vllm-test"),
            instance_id="pod_other_1",
            provider="runpod",
        )
    )
    priv_key, _ = _make_ssh_keypair(tmp_path)
    tr = FakeDevCloudTransport()
    client = DigitalOceanV2Provider(
        "tok_dc", provider_name="devcloud", transport=tr, sleep_fn=lambda _: None
    )
    cfg = LeaseConfig(
        provider="devcloud",
        default_ssh_key_path=priv_key,
        state_dir=tmp_path / "state",
    )
    mgr = LeaseManager(cfg, client, store, sleep_fn=lambda _: None)
    rep = mgr.status()
    assert rep.provider == "devcloud"
    assert rep.active_leases == ()
    assert rep.stale_local_run_ids == ()
