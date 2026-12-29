# SPDX-License-Identifier: Apache-2.0

"""In-memory fakes for zero-network unit testing of amd-gpu-lease."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from amd_gpu_lease.artifacts import PROBE_MARKER
from amd_gpu_lease.http_client import ProviderAPIError
from amd_gpu_lease.models import RemoteRunResult


@dataclass
class FakeDevCloudTransport:
    """In-memory HTTPTransport emulating AMD Developer Cloud v2 REST endpoints."""

    base_url: str = "https://api.devcloud.amd.com"
    droplet_limit: int = 10
    account_status: str = "active"
    balance_forbidden: bool = False
    sizes: list[dict[str, Any]] = field(default_factory=list)
    regions: list[dict[str, Any]] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    ssh_keys: list[dict[str, Any]] = field(default_factory=list)
    droplets: dict[int, dict[str, Any]] = field(default_factory=dict)
    image_page_size: int = 2
    next_droplet_id: int = 1001
    status_progression: list[str] = field(default_factory=lambda: ["new", "active"])
    ambiguous_create_timeout: bool = False
    hide_droplet_list: bool = False
    run_lookup_error: int | None = None
    delete_error: int | None = None
    delete_404_delay_polls: int = 0
    never_404_on_delete: bool = False
    custom_images_next_link: str | None = None
    transient_errors: dict[tuple[str, str], list[int | Exception]] = field(
        default_factory=dict
    )
    requests_log: list[tuple[str, str, dict[str, Any] | None]] = field(
        default_factory=list
    )
    requested_urls: list[str] = field(default_factory=list)
    _get_counts: dict[int, int] = field(default_factory=dict)
    _deleted_polls_left: dict[int, int] = field(default_factory=dict)
    public_ip: str = "198.51.100.42"
    on_create: Callable[[dict[str, Any]], None] | None = None
    _create_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.sizes:
            self.sizes = [
                {
                    "slug": "gpu-mi300x1-192gb-devcloud",
                    "vcpus": 20,
                    "memory": 245760,
                    "disk": 720,
                    "price_hourly": 1.99,
                    "regions": ["atl1"],
                    "available": True,
                    "gpu_info": {
                        "count": 1,
                        "vram": {"amount": 192, "unit": "gib"},
                        "model": "amd_mi300x",
                    },
                    "description": "AMD MI300X Dev Cloud - 1X",
                },
                {
                    "slug": "gpu-mi300x8-1536gb-devcloud",
                    "vcpus": 160,
                    "memory": 1966080,
                    "disk": 2046,
                    "price_hourly": 15.92,
                    "regions": [],
                    "available": True,
                    "gpu_info": {
                        "count": 8,
                        "vram": {"amount": 1536, "unit": "gib"},
                        "model": "amd_mi300x",
                    },
                    "description": "AMD MI300X Dev Cloud - 8X",
                },
            ]
        if not self.regions:
            self.regions = [
                {
                    "slug": "atl1",
                    "name": "Atlanta 1",
                    "available": True,
                    "sizes": ["gpu-mi300x1-192gb-devcloud"],
                    "features": ["metadata", "storage"],
                },
                {
                    "slug": "nyc1",
                    "name": "New York 1",
                    "available": True,
                    "sizes": ["s-1vcpu-1gb"],
                    "features": ["metadata"],
                },
            ]
        if not self.images:
            self.images = [
                {
                    "id": 222743415,
                    "slug": "amddeveloperclou-pytorch2100rocm7",
                    "name": "PyTorch 2.10.0 - ROCm 7.2 on Ubuntu 24.04",
                    "distribution": "Ubuntu",
                    "type": "application",
                    "regions": ["atl1", "nyc1"],
                    "status": "available",
                    "public": False,
                },
                {
                    "id": 220895104,
                    "slug": "amddevelopercloud-rocm72software",
                    "name": "ROCm 7.2 Software on Ubuntu 24.04",
                    "distribution": "Ubuntu",
                    "type": "application",
                    "regions": ["atl1"],
                    "status": "available",
                    "public": False,
                },
                {
                    "id": 999000111,
                    "slug": "ubuntu-24-04-x64",
                    "name": "Ubuntu 24.04 (LTS) x64",
                    "distribution": "Ubuntu",
                    "type": "distribution",
                    "regions": ["atl1", "nyc1"],
                    "status": "available",
                    "public": True,
                },
            ]

    def _json_resp(
        self, status: int, data: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        raw = b"" if data is None else json.dumps(data).encode("utf-8")
        return status, {"content-type": "application/json"}, raw

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]:
        del headers, timeout_s
        self.requested_urls.append(url)
        parsed = urlparse(url)
        payload = json.loads(body.decode("utf-8")) if body else None
        full_path = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
        self.requests_log.append((method, full_path, payload))

        injected_queue = self.transient_errors.get((method, parsed.path))
        if injected_queue:
            effect = injected_queue.pop(0)
            if isinstance(effect, Exception):
                raise effect
            return self._json_resp(effect, {"message": f"Injected HTTP {effect}"})

        query = parse_qs(parsed.query)
        return self._route(method, parsed.path, query, payload)

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        payload: dict[str, Any] | None,
    ) -> tuple[int, dict[str, str], bytes]:
        if method == "GET" and path == "/v2/account":
            return self._json_resp(
                200,
                {
                    "account": {
                        "droplet_limit": self.droplet_limit,
                        "status": self.account_status,
                        "email_verified": True,
                        "team": True,
                    }
                },
            )
        if method == "GET" and path == "/v2/customers/my/balance":
            if self.balance_forbidden:
                return self._json_resp(403, {"message": "Forbidden"})
            return self._json_resp(
                200,
                {
                    "month_to_date_balance": "0.17",
                    "account_balance": "0.17",
                    "month_to_date_usage": "0.00",
                    "balance_due": "0.17",
                    "generated_at": "2026-11-20T00:00:00Z",
                },
            )
        if method == "GET" and path == "/v2/sizes":
            return self._json_resp(200, {"sizes": self.sizes})
        if method == "GET" and path == "/v2/regions":
            return self._json_resp(200, {"regions": self.regions})
        if method == "GET" and path == "/v2/account/keys":
            return self._json_resp(200, {"ssh_keys": self.ssh_keys})
        if method == "GET" and path == "/v2/tags":
            return self._json_resp(
                200, {"tags": [{"name": "managed-by:amd-gpu-lease"}]}
            )
        if method == "GET" and path == "/v2/images":
            return self._handle_images(query)
        if method == "GET" and path == "/v2/droplets":
            tag_filter = (query.get("tag_name") or [None])[0]
            if tag_filter and self.run_lookup_error is not None:
                return self._json_resp(
                    self.run_lookup_error, {"message": "lookup failed"}
                )
            if self.hide_droplet_list:
                return self._json_resp(200, {"droplets": []})
            items = [
                d
                for d in self.droplets.values()
                if tag_filter is None or tag_filter in (d.get("tags") or [])
            ]
            return self._json_resp(200, {"droplets": items})
        if method == "POST" and path == "/v2/droplets":
            with self._create_lock:
                return self._handle_create_droplet(payload or {})
        if path.startswith("/v2/droplets/"):
            droplet_id = int(path.rsplit("/", 1)[-1])
            if method == "GET":
                return self._handle_get_droplet(droplet_id)
            if method == "DELETE":
                return self._handle_delete_droplet(droplet_id)
        return self._json_resp(404, {"message": f"Unhandled {method} {path}"})

    def _handle_images(
        self, query: dict[str, list[str]]
    ) -> tuple[int, dict[str, str], bytes]:
        img_type = (query.get("type") or [None])[0]
        filtered = [
            img
            for img in self.images
            if img_type is None or img.get("type") == img_type
        ]
        page = int((query.get("page") or ["1"])[0])
        per_page = self.image_page_size
        start = (page - 1) * per_page
        end = start + per_page
        chunk = filtered[start:end]
        links: dict[str, Any] = {}
        if end < len(filtered):
            next_url = (
                self.custom_images_next_link
                or f"{self.base_url}/v2/images?per_page=200&page={page + 1}"
            )
            links = {"pages": {"next": next_url}}
        return self._json_resp(
            200,
            {"images": chunk, "links": links, "meta": {"total": len(filtered)}},
        )

    def _handle_create_droplet(
        self, payload: dict[str, Any]
    ) -> tuple[int, dict[str, str], bytes]:
        droplet_id = self.next_droplet_id
        self.next_droplet_id += 1
        init_status = (
            self.status_progression[0] if self.status_progression else "active"
        )
        droplet = {
            "id": droplet_id,
            "name": payload["name"],
            "status": init_status,
            "size_slug": payload["size"],
            "region": {"slug": payload["region"]},
            "image": {"slug": str(payload["image"])},
            "networks": {
                "v4": (
                    [{"type": "public", "ip_address": self.public_ip}]
                    if init_status == "active"
                    else []
                )
            },
            "tags": list(payload.get("tags") or []),
            "created_at": "2026-11-20T15:00:00Z",
        }
        self.droplets[droplet_id] = droplet
        self._get_counts[droplet_id] = 0
        if self.on_create is not None:
            self.on_create(droplet)
        if self.ambiguous_create_timeout:
            self.ambiguous_create_timeout = False
            raise ProviderAPIError(None, "Transport error: read timed out")
        return self._json_resp(202, {"droplet": droplet})

    def _handle_get_droplet(self, droplet_id: int) -> tuple[int, dict[str, str], bytes]:
        if droplet_id in self._deleted_polls_left:
            if self.never_404_on_delete:
                return self._json_resp(200, {"droplet": self.droplets[droplet_id]})
            left = self._deleted_polls_left[droplet_id]
            if left <= 0:
                self.droplets.pop(droplet_id, None)
                self._deleted_polls_left.pop(droplet_id, None)
                return self._json_resp(404, {"message": "not found"})
            self._deleted_polls_left[droplet_id] = left - 1
            return self._json_resp(200, {"droplet": self.droplets[droplet_id]})

        droplet = self.droplets.get(droplet_id)
        if droplet is None:
            return self._json_resp(404, {"message": "not found"})
        count = self._get_counts.get(droplet_id, 0)
        self._get_counts[droplet_id] = count + 1
        idx = min(count + 1, len(self.status_progression) - 1)
        new_status = self.status_progression[idx]
        droplet["status"] = new_status
        if new_status == "active":
            droplet["networks"] = {
                "v4": [{"type": "public", "ip_address": self.public_ip}]
            }
        return self._json_resp(200, {"droplet": droplet})

    def _handle_delete_droplet(
        self, droplet_id: int
    ) -> tuple[int, dict[str, str], bytes]:
        if self.delete_error is not None:
            return self._json_resp(self.delete_error, {"message": "delete failed"})
        if droplet_id not in self.droplets:
            return self._json_resp(404, {"message": "not found"})
        if self.never_404_on_delete:
            self._deleted_polls_left[droplet_id] = 999
            return self._json_resp(204, None)
        if self.delete_404_delay_polls > 0:
            self._deleted_polls_left[droplet_id] = self.delete_404_delay_polls
        else:
            self._deleted_polls_left.pop(droplet_id, None)
            self.droplets.pop(droplet_id, None)
        return self._json_resp(204, None)


class FakeSSHExecutor:
    """In-memory RemoteExecutor for testing closed-loop remote execution."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.auth_ready_ports: set[int] = {22, 2222}
        self.command_results: dict[str, RemoteRunResult] = {}
        self.raise_on_command: BaseException | None = None
        self.pull_payload: bytes = b"artifact-ok"
        self.remote_files: dict[str, bytes | dict[str, bytes]] = {}
        self.use_remote_fs: bool = False
        self.fail_download_paths: set[str] = set()
        self.ssh_unreachable_on_probe: bool = False

    def wait_for_ssh(
        self,
        host: str,
        port: int,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> bool:
        self.calls.append(("wait_for_ssh", (host, port, str(key_path), timeout_s)))
        return port in self.auth_ready_ports

    def upload(
        self,
        host: str,
        port: int,
        local_path: Path,
        remote_path: str,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> None:
        del key_path, timeout_s
        self.calls.append(("upload", (host, port, str(local_path), remote_path)))

    def _emulate_probe(self, command: str) -> RemoteRunResult:
        import shlex

        from amd_gpu_lease.artifacts import PROBE_MARKER

        if self.ssh_unreachable_on_probe:
            return RemoteRunResult(
                command=command,
                returncode=255,
                stdout="",
                stderr="ssh: connect to host timed out",
                duration_s=0.1,
                timed_out=False,
            )
        tokens = shlex.split(command)
        paths = tokens[3:]
        probe_out: dict[str, Any] = {}
        for p in paths:
            if p not in self.remote_files:
                probe_out[p] = {"exists": False}
                continue
            val = self.remote_files[p]
            if isinstance(val, dict):
                probe_out[p] = {
                    "exists": True,
                    "kind": "dir",
                    "size": sum(len(v) for v in val.values()),
                    "files": len(val),
                }
            else:
                probe_out[p] = {
                    "exists": True,
                    "kind": "file",
                    "size": len(val),
                    "files": 1,
                }
        return RemoteRunResult(
            command=command,
            returncode=0,
            stdout=f"{PROBE_MARKER}{json.dumps(probe_out)}\n",
            stderr="",
            duration_s=0.05,
            timed_out=False,
        )

    def run_command(
        self,
        host: str,
        port: int,
        command: str,
        *,
        key_path: Path,
        timeout_s: float,
    ) -> RemoteRunResult:
        del key_path
        self.calls.append(("run_command", (host, port, command, timeout_s)))
        if PROBE_MARKER in command and (
            self.use_remote_fs or self.remote_files or self.ssh_unreachable_on_probe
        ):
            return self._emulate_probe(command)
        if self.raise_on_command is not None and not command.startswith("mkdir -p"):
            raise self.raise_on_command
        if command in self.command_results:
            return self.command_results[command]
        return RemoteRunResult(
            command=command,
            returncode=0,
            stdout="ok\n",
            stderr="",
            duration_s=0.1,
            timed_out=False,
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
    ) -> None:
        del key_path, timeout_s
        self.calls.append(("download", (host, port, remote_path, str(local_path))))
        if remote_path in self.fail_download_paths:
            raise RuntimeError(f"scp failed for {remote_path}")
        if self.use_remote_fs or self.remote_files:
            if remote_path not in self.remote_files:
                raise RuntimeError(f"scp: {remote_path}: No such file or directory")
            content = self.remote_files[remote_path]
            if isinstance(content, dict):
                local_path.mkdir(parents=True, exist_ok=True)
                for rel, data in content.items():
                    dst = local_path / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                return
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(content)
            return
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.pull_payload)
