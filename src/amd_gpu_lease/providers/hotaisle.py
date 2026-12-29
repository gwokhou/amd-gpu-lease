# SPDX-License-Identifier: Apache-2.0

"""Hot Aisle REST provider (https://admin.hotaisle.app/api)."""

from __future__ import annotations

import json
import time
import urllib.parse
from collections.abc import Callable, Mapping
from typing import Any

from amd_gpu_lease.connectivity import parse_ssh_pub_line
from amd_gpu_lease.http_client import (
    HTTPTransport,
    JSONRestClient,
    ProviderAPIError,
    ProviderNotFoundError,
)
from amd_gpu_lease.models import (
    AccountInfo,
    BalanceInfo,
    GPUSize,
    ImageInfo,
    InstanceInfo,
    RegionInfo,
    SSHKeyInfo,
    infer_vram_per_gpu_gib,
    normalize_gpu_model,
    project_tag_matches,
)
from amd_gpu_lease.providers import get_provider_capability
from amd_gpu_lease.providers._catalog import (
    catalog_items,
    instance_items,
    parse_instances,
)

_GIB = 1024**3
_MIB = 1024**2


def _extract_items(body: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(body, list):
        return [item for item in body if isinstance(item, dict)]
    if isinstance(body, dict):
        for key in keys:
            raw = body.get(key)
            if isinstance(raw, list):
                return [item for item in raw if isinstance(item, dict)]
    return []


def _normalize_vm_status(raw_status: Any) -> str:
    lower = str(raw_status or "").strip().lower()
    if lower in {"running", "active", "ready", "started"}:
        return "active"
    if lower in {"failed", "error", "errored"}:
        return "errored"
    if lower in {"stopped", "off", "shutdown"}:
        return "off"
    if lower in {"deleted", "terminated"}:
        return "terminated"
    return lower or "new"


def _build_hotaisle_slug(
    gpu_model: str | None, gpu_count: int | None, cpus: int, ram_gb: int
) -> str:
    model_seg = (gpu_model or "gpu").lower().replace(" ", "-")
    count_seg = f"{gpu_count}x" if gpu_count else "1x"
    if cpus > 0:
        return f"hotaisle-{model_seg}-{count_seg}-{cpus}c-{ram_gb}g"
    return f"hotaisle-{model_seg}-{count_seg}"


class HotAisleProvider:
    """REST client for Hot Aisle on-demand AMD Instinct VMs (`admin.hotaisle.app`)."""

    def __init__(
        self,
        token: str,
        base_url: str | None = None,
        *,
        team: str | None = None,
        http_proxy: str | None = None,
        timeout_s: float = 20.0,
        transport: HTTPTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider_name = "hotaisle"
        self.capability = get_provider_capability("hotaisle")
        self._team: str | None = team.strip() if team and team.strip() else None
        self._http = JSONRestClient(
            token=token,
            base_url=base_url or self.capability.api_base_url,
            auth_header="Authorization",
            auth_scheme="Token",
            http_proxy=http_proxy,
            timeout_s=timeout_s,
            transport=transport,
            sleep_fn=sleep_fn,
        )
        self.base_url = self._http.base_url

    def resolve_team(self) -> str:
        """Return the configured or discovered team used for all VM requests."""
        if self._team:
            return self._team
        for endpoint in ("/teams/", "/user/teams/", "/user/"):
            try:
                _, body = self._http.request_json("GET", endpoint, retry_transient=True)
            except ProviderAPIError:
                continue
            teams = _extract_items(body, ("teams", "results", "data"))
            for item in teams:
                handle = item.get("handle") or item.get("slug") or item.get("name")
                if isinstance(handle, str) and handle.strip():
                    self._team = handle.strip()
                    return self._team
            if isinstance(body, dict):
                direct = (
                    body.get("team")
                    or body.get("default_team")
                    or body.get("team_handle")
                )
                if isinstance(direct, str) and direct.strip():
                    self._team = direct.strip()
                    return self._team
        raise ProviderAPIError(
            None,
            "Hot Aisle team handle could not be auto-discovered; "
            "set HOTAISLE_TEAM or providers.hotaisle.team in config.json",
        )

    def _team_prefix(self) -> str:
        return f"/teams/{urllib.parse.quote(self.resolve_team(), safe='')}"

    def lease_scope(self, run_id: str) -> str:
        return self._http.lease_scope(self.provider_name, run_id, self.resolve_team())

    def get_account(self) -> AccountInfo:
        team = self.resolve_team()
        return AccountInfo(
            instance_limit=8,
            status="active",
            email_verified=True,
            team=bool(team),
            provider=self.provider_name,
        )

    def get_balance(self) -> BalanceInfo | None:
        return None

    def list_sizes(self) -> list[GPUSize]:
        _, body = self._http.request_json(
            "GET",
            f"{self._team_prefix()}/virtual_machines/available/",
            retry_transient=True,
        )
        raw_items = catalog_items(
            body, "available", "items", "results", "data", allow_list=True
        )
        sizes: list[GPUSize] = []
        used_slugs: set[str] = set()
        for item in raw_items:
            specs = item.get("Specs") or item.get("specs")
            if not isinstance(specs, Mapping) or not specs:
                raise ProviderAPIError(None, "Invalid Hot Aisle catalog specs")
            cpus = int(specs.get("cpu_cores") or 0)
            ram_bytes = int(specs.get("ram_capacity") or 0)
            disk_bytes = int(specs.get("disk_capacity") or 0)
            ram_mb = ram_bytes // _MIB if ram_bytes > 1024 * 1024 else ram_bytes
            ram_gb = ram_bytes // _GIB if ram_bytes >= _GIB else max(0, ram_mb // 1024)
            disk_gb = disk_bytes // _GIB if disk_bytes >= _GIB else disk_bytes
            gpus_raw = specs.get("gpus", [])
            if not isinstance(gpus_raw, list):
                raise ProviderAPIError(None, "Invalid Hot Aisle catalog GPU list")
            gpu_count = 0
            gpu_model: str | None = None
            for gpu_entry in gpus_raw:
                if not isinstance(gpu_entry, Mapping):
                    raise ProviderAPIError(None, "Invalid Hot Aisle catalog GPU")
                gpu_count += int(gpu_entry.get("count") or 1)
                if gpu_model is None and gpu_entry.get("model"):
                    gpu_model = normalize_gpu_model(str(gpu_entry["model"]))
            price_cents = item.get("OnDemandPrice")
            if price_cents is None:
                price_cents = item.get("on_demand_price")
            price_hourly = (
                round(float(price_cents) / 100.0, 4) if price_cents is not None else 0.0
            )
            quantity = item.get("Quantity")
            available = True if quantity is None else int(quantity) > 0
            base_slug = _build_hotaisle_slug(gpu_model, gpu_count or None, cpus, ram_gb)
            slug = base_slug
            suffix = 2
            while slug in used_slugs:
                slug = f"{base_slug}-{suffix}"
                suffix += 1
            used_slugs.add(slug)
            vram_per_gpu = infer_vram_per_gpu_gib(gpu_model)
            desc = (
                f"Hot Aisle {gpu_count or 0}x {gpu_model or 'GPU'} VM "
                f"({cpus} vCPU, {ram_gb} GiB RAM, {disk_gb} GiB disk)"
            )
            sizes.append(
                GPUSize(
                    slug=slug,
                    vcpus=cpus,
                    memory_mb=ram_mb,
                    disk_gb=disk_gb,
                    price_hourly=price_hourly,
                    regions=("us-central",),
                    available=available,
                    description=desc,
                    gpu_count=gpu_count or None,
                    gpu_vram_gib=vram_per_gpu,
                    gpu_model=gpu_model,
                    provider=self.provider_name,
                    raw_spec_json=json.dumps(dict(specs), sort_keys=True),
                )
            )
        return sizes

    def list_regions(self) -> list[RegionInfo]:
        return [
            RegionInfo(
                slug="us-central",
                name="Hot Aisle US",
                available=True,
                sizes=(),
                features=("vm", "rocm"),
            )
        ]

    def list_images(self, *, image_type: str | None = None) -> list[ImageInfo]:
        del image_type
        return [
            ImageInfo(
                id="ubuntu-rocm",
                slug="ubuntu-rocm",
                name="Hot Aisle Ubuntu ROCm (default VM image)",
                distribution="Ubuntu",
                image_type="base",
                regions=("us-central",),
                status="available",
                public=True,
            )
        ]

    def list_ssh_keys(self) -> list[SSHKeyInfo]:
        _, body = self._http.request_json(
            "GET", "/user/ssh_keys/", retry_transient=True
        )
        raw_keys = _extract_items(body, ("ssh_keys", "keys", "results", "data"))
        keys: list[SSHKeyInfo] = []
        for idx, item in enumerate(raw_keys, start=1):
            pub = str(
                item.get("authorized_key")
                or item.get("public_key")
                or item.get("key")
                or ""
            ).strip()
            fp = str(item.get("fingerprint") or "").lower()
            comment = ""
            if pub:
                parsed = parse_ssh_pub_line(pub)
                if parsed is not None:
                    fp = fp or parsed[0]
                    comment = parsed[2]
            raw_id = item.get("id") or item.get("uuid") or idx
            key_id: int | str = (
                int(raw_id)
                if isinstance(raw_id, int) or str(raw_id).isdigit()
                else str(raw_id)
            )
            keys.append(
                SSHKeyInfo(
                    id=key_id,
                    name=str(item.get("name") or comment or f"key-{key_id}"),
                    fingerprint=fp,
                    public_key=pub or None,
                )
            )
        return keys

    def _parse_vm(self, data: Mapping[str, Any]) -> InstanceInfo:
        vm_id = str(
            data.get("deployment_id") or data.get("id") or data.get("name") or ""
        )
        name = str(data.get("name") or vm_id)
        specs = data.get("specs") or data.get("Specs") or {}
        gpu_model: str | None = None
        gpu_count: int | None = None
        if isinstance(specs, Mapping):
            gpus_raw = specs.get("gpus") or ()
            if isinstance(gpus_raw, list) and gpus_raw:
                first = gpus_raw[0]
                if isinstance(first, Mapping):
                    gpu_model = normalize_gpu_model(str(first.get("model") or ""))
                    gpu_count = sum(
                        int(g.get("count") or 1)
                        for g in gpus_raw
                        if isinstance(g, Mapping)
                    )
        size_slug = (
            f"hotaisle-{(gpu_model or 'gpu').lower()}-{gpu_count or 1}x"
            if gpu_model
            else "hotaisle-vm"
        )
        ip_raw = data.get("ip_address") or data.get("public_ip") or data.get("ip")
        ssh_user = str(data.get("username") or self.capability.default_ssh_user)
        ssh_port_raw = data.get("ssh_port")
        ssh_port = int(ssh_port_raw) if ssh_port_raw is not None else 22
        return InstanceInfo(
            id=vm_id,
            name=name,
            status=_normalize_vm_status(data.get("state") or data.get("status")),
            size_slug=size_slug,
            region_slug="us-central",
            image_slug="ubuntu-rocm",
            public_ipv4=str(ip_raw) if ip_raw else None,
            private_ipv4=None,
            tags=(),
            created_at=(str(data["created_at"]) if data.get("created_at") else None),
            provider=self.provider_name,
            ssh_port=ssh_port,
            ssh_user=ssh_user,
        )

    def list_instances(self, *, tag_name: str | None = None) -> list[InstanceInfo]:
        _, body = self._http.request_json(
            "GET", f"{self._team_prefix()}/virtual_machines/", retry_transient=True
        )
        items = instance_items(
            body,
            "virtual_machines",
            "vms",
            "instances",
            "items",
            "results",
            "data",
            allow_list=True,
            id_fields=("deployment_id", "id", "name"),
        )
        instances = parse_instances(items, self._parse_vm)
        if tag_name:
            proj_target = (
                tag_name.removeprefix("project:")
                if tag_name.startswith("project:")
                else None
            )
            instances = [
                inst
                for inst in instances
                if tag_name in inst.tags
                or (inst.run_tag and tag_name == f"run:{inst.run_tag}")
                or (
                    proj_target is not None
                    and project_tag_matches(inst.project_tag, proj_target)
                )
            ]
        return instances

    def get_instance(self, instance_id: int | str) -> InstanceInfo:
        encoded = urllib.parse.quote(str(instance_id), safe="")
        _, body = self._http.request_json(
            "GET",
            f"{self._team_prefix()}/virtual_machines/{encoded}/",
            retry_transient=True,
        )
        if not isinstance(body, Mapping):
            raise ProviderAPIError(
                None, f"Unexpected Hot Aisle VM payload for {instance_id}"
            )
        raw = body.get("virtual_machine") or body.get("vm") or body
        if not isinstance(raw, Mapping):
            raise ProviderAPIError(
                None, f"Unexpected Hot Aisle VM payload for {instance_id}"
            )
        inst = self._parse_vm(raw)
        if inst.status == "terminated":
            raise ProviderNotFoundError(404, f"Hot Aisle VM {instance_id} terminated")
        return inst

    def _resolve_size_specs(self, size: str) -> dict[str, Any]:
        available = self.list_sizes()
        match = next((s for s in available if s.slug == size), None)
        if match is None:
            match = next((s for s in available if s.slug.startswith(size)), None)
        if match is not None and match.raw_spec_json:
            loaded = json.loads(match.raw_spec_json)
            if isinstance(loaded, dict):
                return loaded
        raise ValueError(
            f"Hot Aisle size {size!r} not found in live available inventory"
        )

    def create_instance(
        self,
        *,
        name: str,
        region: str,
        size: str,
        image: str | int,
        ssh_keys: list[int | str],
        tags: list[str],
        user_data: str | None = None,
        public_key_text: str | None = None,
    ) -> InstanceInfo:
        del region, image, ssh_keys, public_key_text
        specs = self._resolve_size_specs(size)
        # Hot Aisle VM creation expects spec fields flattened at the top level.
        payload: dict[str, Any] = {
            **specs,
            "name": name,
            "description": " ".join(tags) if tags else name,
        }
        if user_data and (
            user_data.startswith("https://") or user_data.startswith("http://")
        ):
            payload["user_data_url"] = user_data
        _, body = self._http.request_json(
            "POST",
            f"{self._team_prefix()}/virtual_machines/",
            payload=payload,
            retry_transient=False,
        )
        raw = (
            body.get("virtual_machine") or body.get("vm") or body
            if isinstance(body, Mapping)
            else None
        )
        if not isinstance(raw, Mapping):
            raise ProviderAPIError(None, "Unexpected response from Hot Aisle VM POST")
        return self._parse_vm(raw)

    def delete_instance(self, instance_id: int | str) -> bool:
        encoded = urllib.parse.quote(str(instance_id), safe="")
        try:
            self._http.request_json(
                "DELETE",
                f"{self._team_prefix()}/virtual_machines/{encoded}/",
                retry_transient=True,
            )
            return True
        except ProviderNotFoundError:
            return True
