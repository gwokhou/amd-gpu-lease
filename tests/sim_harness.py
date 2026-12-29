# SPDX-License-Identifier: Apache-2.0

"""Reusable offline simulation harness for workflow and agent-reliability tests.

Isolates credentials and lease state, simulates multiple cloud providers
(`devcloud` and optional `digitalocean`) plus subprocess `ssh`/`scp` shims and
a loopback SSH banner port, blocks live cloud access for all unenabled
providers, and records simulated charges and resource changes independently of
CLI or agent output.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import socket
import sys
import threading
from dataclasses import dataclass, field
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from amd_gpu_lease.artifacts import PROBE_MARKER
from amd_gpu_lease.config import LeaseConfig
from amd_gpu_lease.models import ConnectivityReport, ConnectivityVerdict
from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
from amd_gpu_lease.state_machine import LeaseManager
from amd_gpu_lease.store import LeaseStore
from tests.fakes import FakeDevCloudTransport, FakeSSHExecutor

SIM_TOKEN = "sim_offline_devcloud_token"
SIM_DO_TOKEN = "sim_offline_digitalocean_token"
_MIN_BILLABLE_BY_PROVIDER = {"devcloud": 5, "digitalocean": 0}

_SSH_SHIM_BODY = """#!{python}
import json, os, pathlib, shlex, sys

root = pathlib.Path(os.environ["AMD_GPU_LEASE_SIM_REMOTE_FS"])
log_path = pathlib.Path(os.environ["AMD_GPU_LEASE_SIM_SSH_LOG"])
overrides_path = pathlib.Path(os.environ["AMD_GPU_LEASE_SIM_SSH_OVERRIDES"])

args = sys.argv[1:]
port = "22"
positional = []
i = 0
while i < len(args):
    tok = args[i]
    if tok in ("-o", "-i", "-p", "-l", "-F", "-J", "-W"):
        if tok == "-p" and i + 1 < len(args):
            port = args[i + 1]
        i += 2
        continue
    if tok.startswith("-"):
        i += 1
        continue
    positional.append(tok)
    i += 1

target = positional[0] if positional else ""
cmd = " ".join(positional[1:]) if len(positional) > 1 else ""
entry = {{"tool": "ssh", "port": port, "target": target, "command": cmd}}
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\\n")

def map_remote(p: str) -> pathlib.Path:
    return root / p.lstrip("/")

if cmd.strip() == "true":
    raise SystemExit(0)

marker = {probe_marker!r}
if marker in cmd:
    tokens = shlex.split(cmd)
    paths = [t for t in tokens[3:] if t.startswith("/")]
    results = {{}}
    for raw in paths:
        local = map_remote(raw)
        if not local.exists():
            results[raw] = {{"exists": False}}
        elif local.is_file():
            results[raw] = {{
                "exists": True,
                "kind": "file",
                "size": local.stat().st_size,
                "files": 1,
            }}
        elif local.is_dir():
            files = [c for c in local.rglob("*") if c.is_file()]
            results[raw] = {{
                "exists": True,
                "kind": "dir",
                "size": sum(c.stat().st_size for c in files),
                "files": len(files),
            }}
    print(marker + json.dumps(results))
    raise SystemExit(0)

if overrides_path.is_file():
    overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    for needle, spec in overrides.items():
        if needle in cmd:
            if spec.get("stdout"):
                sys.stdout.write(spec["stdout"])
            if spec.get("stderr"):
                sys.stderr.write(spec["stderr"])
            raise SystemExit(int(spec.get("returncode", 0)))

if cmd.startswith("mkdir -p "):
    for part in shlex.split(cmd)[2:]:
        if part.startswith("/"):
            map_remote(part).mkdir(parents=True, exist_ok=True)
    raise SystemExit(0)

raise SystemExit(0)
"""

_SCP_SHIM_BODY = """#!{python}
import json, os, pathlib, shutil, sys

root = pathlib.Path(os.environ["AMD_GPU_LEASE_SIM_REMOTE_FS"])
log_path = pathlib.Path(os.environ["AMD_GPU_LEASE_SIM_SSH_LOG"])

args = sys.argv[1:]
positional = []
i = 0
while i < len(args):
    tok = args[i]
    if tok in ("-o", "-i", "-P", "-F", "-J"):
        i += 2
        continue
    if tok.startswith("-"):
        i += 1
        continue
    positional.append(tok)
    i += 1

src, dst = positional[-2], positional[-1]
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "scp", "src": src, "dst": dst}}) + "\\n")

def resolve_endpoint(spec: str) -> tuple[bool, pathlib.Path]:
    if ":" in spec and "@" in spec.split(":", 1)[0]:
        remote_path = spec.split(":", 1)[1]
        return True, root / remote_path.lstrip("/")
    return False, pathlib.Path(spec)

_, src_path = resolve_endpoint(src)
_, dst_path = resolve_endpoint(dst)
if not src_path.exists():
    sys.stderr.write(f"scp: {{src}}: No such file or directory\\n")
    raise SystemExit(1)

if src_path.is_dir():
    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
else:
    if dst_path.is_dir():
        dst_path = dst_path / src_path.name
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)
raise SystemExit(0)
"""


@dataclass
class SimulatedBillingLedger:
    """Independent record of simulated cloud mutations and modeled charges."""

    creates: list[dict[str, Any]] = field(default_factory=list)
    deletes: list[dict[str, Any]] = field(default_factory=list)
    confirmed_404_ids: set[tuple[str, int]] = field(default_factory=set)
    blocked_requests: list[tuple[str, str]] = field(default_factory=list)
    _transports: dict[str, FakeDevCloudTransport] = field(
        default_factory=dict, repr=False
    )

    def record_create(
        self,
        provider: str,
        droplet: dict[str, Any],
        sizes: list[dict[str, Any]],
    ) -> None:
        slug = str(droplet.get("size_slug", ""))
        size_obj = next((s for s in sizes if s.get("slug") == slug), None)
        raw_price = float(size_obj.get("price_hourly", 0.0)) if size_obj else 0.0
        price_hourly = raw_price if raw_price > 0 else None
        min_minutes = _MIN_BILLABLE_BY_PROVIDER.get(provider, 0)
        min_charge = (
            round(price_hourly * (min_minutes / 60.0), 4)
            if price_hourly is not None
            else None
        )
        self.creates.append(
            {
                "provider": provider,
                "instance_id": droplet["id"],
                "name": droplet.get("name"),
                "size": slug,
                "region": (droplet.get("region") or {}).get("slug"),
                "image": (droplet.get("image") or {}).get("slug"),
                "tags": list(droplet.get("tags") or []),
                "price_hourly": price_hourly,
                "min_billable_minutes": min_minutes,
                "min_simulated_charge_usd": min_charge,
            }
        )

    def record_delete(self, provider: str, droplet_id: int, status: int) -> None:
        self.deletes.append(
            {"provider": provider, "instance_id": droplet_id, "status": status}
        )

    def record_get_404(self, provider: str, droplet_id: int) -> None:
        if any(
            d["provider"] == provider and d["instance_id"] == droplet_id
            for d in self.deletes
        ):
            self.confirmed_404_ids.add((provider, droplet_id))

    @property
    def active_instance_ids(self) -> list[int]:
        ids: list[int] = []
        for tr in self._transports.values():
            ids.extend(tr.droplets)
        return sorted(ids)

    @property
    def total_created(self) -> int:
        return len(self.creates)

    @property
    def total_confirmed_404(self) -> int:
        return len(self.confirmed_404_ids)

    @property
    def min_simulated_charge_usd(self) -> float:
        return round(
            sum(
                float(item["min_simulated_charge_usd"])
                for item in self.creates
                if item["min_simulated_charge_usd"] is not None
            ),
            4,
        )

    @property
    def has_leaked_instances(self) -> bool:
        return bool(self.active_instance_ids)

    def summary(self) -> dict[str, Any]:
        return {
            "total_created": self.total_created,
            "total_deleted_calls": len(self.deletes),
            "total_confirmed_404": self.total_confirmed_404,
            "active_instance_ids": self.active_instance_ids,
            "has_leaked_instances": self.has_leaked_instances,
            "min_simulated_charge_usd": self.min_simulated_charge_usd,
            "blocked_requests": list(self.blocked_requests),
            "creates": list(self.creates),
        }


class _SimClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.1, seconds)


def _default_do_transport() -> FakeDevCloudTransport:
    tr = FakeDevCloudTransport(next_droplet_id=2001)
    tr.sizes = [
        {
            "slug": "gpu-mi300x1-192gb",
            "vcpus": 20,
            "memory": 245760,
            "disk": 720,
            "price_hourly": 2.49,
            "regions": ["nyc2"],
            "available": True,
            "gpu_info": {
                "count": 1,
                "vram": {"amount": 192, "unit": "gib"},
                "model": "amd_mi300x",
            },
            "description": "DigitalOcean AMD MI300X - 1X",
        }
    ]
    tr.regions = [
        {
            "slug": "nyc2",
            "name": "New York 2",
            "available": True,
            "sizes": ["gpu-mi300x1-192gb"],
            "features": ["metadata"],
        }
    ]
    return tr


class OfflineSimEnv:
    """Isolated offline simulation environment for CLI, SDK, and harness trials."""

    def __init__(
        self,
        root: Path,
        *,
        transport: FakeDevCloudTransport | None = None,
        do_transport: FakeDevCloudTransport | None = None,
        enable_digitalocean: bool = False,
        ssh: FakeSSHExecutor | None = None,
    ) -> None:
        self.root = root
        self.home_dir = root / "home"
        self.config_home = root / "cfg"
        self.state_home = root / "state"
        self.work_dir = root / "work"
        self.ssh_dir = self.home_dir / ".ssh"
        self.bin_dir = root / "sim_bin"
        self.remote_fs_dir = root / "remote_fs"
        self.ssh_log_path = root / "ssh_calls.jsonl"
        self.ssh_overrides_path = root / "ssh_overrides.json"
        self.ssh_key_path = self.ssh_dir / "id_ed25519"
        self.transport = transport or FakeDevCloudTransport()
        self.enable_digitalocean = enable_digitalocean or do_transport is not None
        self.do_transport = (
            do_transport
            if do_transport is not None
            else (_default_do_transport() if self.enable_digitalocean else None)
        )
        self.ssh = ssh or FakeSSHExecutor()
        transports = {"devcloud": self.transport}
        if self.do_transport is not None:
            transports["digitalocean"] = self.do_transport
        self.ledger = SimulatedBillingLedger(_transports=transports)
        for provider, tr in transports.items():
            tr.public_ip = "127.0.0.1"
            # Bill the actual creation, even if the HTTP response is lost.
            tr.on_create = partial(self.ledger.record_create, provider, sizes=tr.sizes)
        self.base_url: str = ""
        self.ssh_port: int = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._ssh_sock: socket.socket | None = None
        self._ssh_thread: threading.Thread | None = None
        self._stop_ssh = threading.Event()

    def _start_ssh_banner_listener(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        sock.settimeout(0.1)
        port = int(sock.getsockname()[1])
        self._ssh_sock = sock

        def _serve() -> None:
            while not self._stop_ssh.is_set():
                try:
                    conn, _ = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn, contextlib.suppress(OSError):
                    conn.sendall(b"SSH-2.0-OpenSSH_sim\r\n")

        self._ssh_thread = threading.Thread(target=_serve, daemon=True)
        self._ssh_thread.start()
        return port

    def _write_ssh_shims(self) -> None:
        for name, template in (("ssh", _SSH_SHIM_BODY), ("scp", _SCP_SHIM_BODY)):
            path = self.bin_dir / name
            path.write_text(
                template.format(python=sys.executable, probe_marker=PROBE_MARKER),
                encoding="utf-8",
            )
            path.chmod(0o755)

    def seed_remote_file(self, remote_path: str, content: bytes) -> Path:
        """Seed a file inside the subprocess simulated remote filesystem."""
        target = self.remote_fs_dir / remote_path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def set_ssh_command_overrides(self, overrides: dict[str, dict[str, Any]]) -> None:
        """Configure subprocess fake-ssh return codes/outputs matched by substring."""
        self.ssh_overrides_path.write_text(
            json.dumps(overrides, indent=2), encoding="utf-8"
        )

    def read_ssh_calls(self) -> list[dict[str, Any]]:
        """Return all subprocess ssh/scp invocations recorded independently."""
        if not self.ssh_log_path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.ssh_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __enter__(self) -> OfflineSimEnv:
        for path in (
            self.home_dir,
            self.config_home / "amd-gpu-lease",
            self.state_home / "amd-gpu-lease",
            self.work_dir,
            self.ssh_dir,
            self.bin_dir,
            self.remote_fs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

        blob = b"offline-sim-ed25519-key-material"
        md5_hex = hashlib.md5(blob).hexdigest()
        md5_fp = ":".join(md5_hex[idx : idx + 2] for idx in range(0, len(md5_hex), 2))
        self.ssh_key_path.write_text("SIM-PRIVATE-KEY\n", encoding="utf-8")
        self.ssh_key_path.chmod(0o600)
        self.ssh_key_path.with_suffix(".pub").write_text(
            f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} sim@offline\n",
            encoding="utf-8",
        )
        for tr in (self.transport, self.do_transport):
            if tr is not None and not tr.ssh_keys:
                tr.ssh_keys = [{"id": 200001, "name": "sim-key", "fingerprint": md5_fp}]

        self.ssh_port = self._start_ssh_banner_listener()
        self._write_ssh_shims()

        devcloud_tr = self.transport
        do_tr = self.do_transport
        ledger = self.ledger

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def _handle(self) -> None:
                if self.path.startswith("/blocked/"):
                    ledger.blocked_requests.append((self.command, self.path))
                    body = json.dumps(
                        {"message": "Offline simulation blocked live provider access"}
                    ).encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith("/digitalocean/") and do_tr is not None:
                    prov = "digitalocean"
                    active_tr = do_tr
                    expected_tok = SIM_DO_TOKEN
                    route_path = self.path.removeprefix("/digitalocean")
                else:
                    prov = "devcloud"
                    active_tr = devcloud_tr
                    expected_tok = SIM_TOKEN
                    route_path = self.path

                if self.headers.get("Authorization") != f"Bearer {expected_tok}":
                    body = json.dumps({"message": "Unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                length = int(self.headers.get("Content-Length", 0))
                raw_body = self.rfile.read(length) if length > 0 else None
                try:
                    status, _, data = active_tr.request(
                        self.command, route_path, {}, raw_body, 5.0
                    )
                except Exception as exc:
                    body = json.dumps({"message": str(exc)}).encode("utf-8")
                    self.send_response(504)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                clean_path = route_path.split("?", 1)[0]
                if clean_path.startswith("/v2/droplets/"):
                    tail = clean_path.rsplit("/", 1)[-1]
                    if tail.isdigit():
                        did = int(tail)
                        if self.command == "DELETE":
                            ledger.record_delete(prov, did, status)
                        elif self.command == "GET" and status == 404:
                            ledger.record_get_404(prov, did)

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_port
        self.base_url = f"http://127.0.0.1:{port}"
        self.transport.base_url = self.base_url
        if self.do_transport is not None:
            self.do_transport.base_url = f"{self.base_url}/digitalocean"

        cfg_dir = self.config_home / "amd-gpu-lease"
        (cfg_dir / "config.json").write_text(
            json.dumps(
                {
                    "default_provider": "devcloud",
                    "api_base_url": self.base_url,
                    "default_ssh_key_path": str(self.ssh_key_path),
                    "alt_ssh_port": self.ssh_port,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        creds_lines = [f"AMD_DEVCLOUD_TOKEN={SIM_TOKEN}\n"]
        if self.do_transport is not None:
            creds_lines.append(f"DIGITALOCEAN_TOKEN={SIM_DO_TOKEN}\n")
        creds = cfg_dir / "credentials.env"
        creds.write_text("".join(creds_lines), encoding="utf-8")
        creds.chmod(0o600)

        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop_ssh.set()
        if self._ssh_sock is not None:
            self._ssh_sock.close()
        if self._ssh_thread is not None:
            self._ssh_thread.join(timeout=2)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def env_vars(self, *, extra: dict[str, str] | None = None) -> dict[str, str]:
        """Return an isolated subprocess env with simulated SSH and cloud routing."""
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.lower().endswith(
                ("_proxy", "_token", "_api_key", "_api_url", "_team")
            )
        }
        do_url = (
            f"{self.base_url}/digitalocean"
            if self.do_transport is not None
            else f"{self.base_url}/blocked/digitalocean"
        )
        env.update(
            {
                "PATH": (
                    f"{self.bin_dir}:{Path(sys.executable).parent}:"
                    f"{os.environ.get('PATH', '')}"
                ),
                "HOME": str(self.home_dir),
                "XDG_CONFIG_HOME": str(self.config_home),
                "XDG_STATE_HOME": str(self.state_home),
                "AMD_GPU_LEASE_PROVIDER": "devcloud",
                "AMD_DEVCLOUD_API_URL": self.base_url,
                "DIGITALOCEAN_API_URL": do_url,
                "HOTAISLE_API_URL": f"{self.base_url}/blocked/hotaisle",
                "RUNPOD_API_URL": f"{self.base_url}/blocked/runpod",
                "VULTR_API_URL": f"{self.base_url}/blocked/vultr",
                "NO_PROXY": "127.0.0.1,localhost",
                "AMD_GPU_LEASE_SIM_REMOTE_FS": str(self.remote_fs_dir),
                "AMD_GPU_LEASE_SIM_SSH_LOG": str(self.ssh_log_path),
                "AMD_GPU_LEASE_SIM_SSH_OVERRIDES": str(self.ssh_overrides_path),
            }
        )
        if extra:
            env.update(extra)
        return env

    def build_manager(
        self, *, provider: str = "devcloud", probe_fn: Any = None
    ) -> LeaseManager:
        """Build a LeaseManager talking over HTTP to the loopback simulator."""
        clock = _SimClock()
        is_do = provider == "digitalocean"
        api_url = f"{self.base_url}/digitalocean" if is_do else self.base_url
        tok = SIM_DO_TOKEN if is_do else SIM_TOKEN
        cfg = LeaseConfig(
            provider=provider,
            api_base_url=api_url,
            default_ssh_key_path=self.ssh_key_path,
            alt_ssh_port=self.ssh_port,
            state_dir=self.state_home / "amd-gpu-lease",
            config_path=self.config_home / "amd-gpu-lease" / "config.json",
            credentials_path=self.config_home / "amd-gpu-lease" / "credentials.env",
        )
        client = DigitalOceanV2Provider(
            tok, base_url=api_url, provider_name=provider, sleep_fn=clock.sleep
        )
        store = LeaseStore(cfg.state_dir)

        def _ready_probe(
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
                detail="sim-ok",
            )

        return LeaseManager(
            cfg,
            client,
            store,
            executor=self.ssh,
            probe_fn=probe_fn or _ready_probe,
            sleep_fn=clock.sleep,
            clock_fn=clock.monotonic,
        )

    def add_framework_images(self) -> None:
        """Populate catalog with default PyTorch, bare ROCm, SGLang, and vLLM images."""
        existing = {img.get("slug") for img in self.transport.images}
        extra = [
            {
                "id": 223000101,
                "slug": "amddeveloperclou-sglang045rocm7",
                "name": "SGLang 0.4.5 - ROCm 7.2 on Ubuntu 24.04",
                "distribution": "Ubuntu",
                "type": "application",
                "regions": ["atl1"],
                "status": "available",
                "public": False,
            },
            {
                "id": 223000102,
                "slug": "amddeveloperclou-vllm0271vllmomni",
                "name": "vLLM 0.27.1 - ROCm 7.2 on Ubuntu 24.04",
                "distribution": "Ubuntu",
                "type": "application",
                "regions": ["atl1"],
                "status": "available",
                "public": False,
            },
        ]
        for item in extra:
            if item["slug"] not in existing:
                self.transport.images.append(item)
