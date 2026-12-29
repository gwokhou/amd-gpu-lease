# SPDX-License-Identifier: Apache-2.0

"""RunPod REST API v2 provider (https://api.runpod.io/v2)."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping
from typing import Any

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
    is_amd_gpu_text,
    normalize_gpu_model,
    project_tag_matches,
)
from amd_gpu_lease.providers import get_provider_capability

_STANDARD_GPU_COUNTS = (1, 2, 4, 8)
_CURATED_ROCM_IMAGES: tuple[tuple[str, str], ...] = (
    ("rocm/pytorch:latest", "ROCm PyTorch (latest)"),
    ("rocm/vllm:latest", "ROCm vLLM (latest)"),
    ("rocm/sgl-dev:latest", "ROCm SGLang Dev (latest)"),
)


def _slugify_gpu(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-") or "gpu"


def _normalize_pod_status(raw_status: Any) -> str:
    upper = str(raw_status or "").strip().upper()
    if upper == "RUNNING":
        return "active"
    if upper in {"PROVISIONING", "CREATED", "STARTING", "INITIALIZING"}:
        return "new"
    if upper in {"EXITED", "STOPPED", "PAUSED"}:
        return "off"
    if upper in {"TERMINATED", "DELETED"}:
        return "terminated"
    if upper in {"ERROR", "FAILED"}:
        return "errored"
    return upper.lower() or "new"


def _extract_ssh_port(pod: Mapping[str, Any]) -> int | None:
    mappings = pod.get("portMappings")
    if isinstance(mappings, Mapping):
        raw = mappings.get("22") or mappings.get(22)
        if raw is not None:
            return int(raw)
    runtime = pod.get("runtime")
    if isinstance(runtime, Mapping):
        ports = runtime.get("ports")
        if isinstance(ports, list):
            for entry in ports:
                if (
                    isinstance(entry, Mapping)
                    and entry.get("privatePort") == 22
                    and entry.get("publicPort") is not None
                ):
                    return int(entry["publicPort"])
    return None


class RunPodProvider:
    """REST v2 client for RunPod GPU Pods (`https://api.runpod.io/v2`)."""

    def __init__(
        self,
        token: str,
        base_url: str | None = None,
        *,
        http_proxy: str | None = None,
        timeout_s: float = 20.0,
        transport: HTTPTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider_name = "runpod"
        self.capability = get_provider_capability("runpod")
        self._http = JSONRestClient(
            token=token,
            base_url=base_url or self.capability.api_base_url,
            auth_header="Authorization",
            auth_scheme="Bearer",
            http_proxy=http_proxy,
            timeout_s=timeout_s,
            transport=transport,
            sleep_fn=sleep_fn,
        )
        self.base_url = self._http.base_url

    def _fetch_catalog_gpus(self) -> list[dict[str, Any]]:
        _, body = self._http.request_json(
            "GET", "/catalog/gpus?product=POD", retry_transient=True
        )
        if isinstance(body, list):
            return [x for x in body if isinstance(x, dict)]
        if isinstance(body, dict):
            raw = body.get("gpus") or body.get("data") or []
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict)]
        return []

    def get_account(self) -> AccountInfo:
        # Validate token via lightweight catalog/pods call.
        self._http.request_json("GET", "/pods", retry_transient=True)
        return AccountInfo(
            instance_limit=10,
            status="active",
            email_verified=True,
            team=False,
            provider=self.provider_name,
        )

    def get_balance(self) -> BalanceInfo | None:
        return None

    def list_sizes(self) -> list[GPUSize]:
        gpus = self._fetch_catalog_gpus()
        sizes: list[GPUSize] = []
        for gpu in gpus:
            gpu_id = str(gpu.get("id") or gpu.get("name") or "").strip()
            if not gpu_id:
                continue
            display = str(gpu.get("displayName") or gpu.get("name") or gpu_id)
            manufacturer = str(gpu.get("manufacturer") or "")
            price_obj = gpu.get("price") or {}
            unit_price = (
                float(price_obj.get("secure") or 0.0)
                if isinstance(price_obj, Mapping)
                else 0.0
            )
            if unit_price <= 0.0 and isinstance(price_obj, Mapping):
                unit_price = float(price_obj.get("community") or 0.0)
            max_obj = gpu.get("maxCount") or {}
            max_count = (
                int(max_obj.get("secure") or max_obj.get("community") or 1)
                if isinstance(max_obj, Mapping)
                else 1
            )
            secure_ok = bool(gpu.get("secureCloud", True))
            avail_label = str(gpu.get("availability") or "").upper()
            dcs_raw = gpu.get("dataCenters") or ()
            dc_regions: list[str] = []
            for dc in dcs_raw:
                if not isinstance(dc, Mapping):
                    continue
                dc_id = dc.get("id")
                dc_avail = str(dc.get("availability") or "HIGH").upper()
                if dc_id and dc_avail not in {"NONE", "UNAVAILABLE"}:
                    dc_regions.append(str(dc_id))
            available = secure_ok and avail_label not in {"NONE", "UNAVAILABLE"}
            regions = ("any", *dict.fromkeys(dc_regions))
            norm_model = normalize_gpu_model(display, gpu_id)
            vram_raw = gpu.get("memoryInGb")
            vram_gib = infer_vram_per_gpu_gib(
                norm_model,
                explicit_per_gpu=int(vram_raw) if vram_raw is not None else None,
            )
            counts = [c for c in _STANDARD_GPU_COUNTS if c <= max(1, max_count)]
            if not counts:
                counts = [1]
            slug_base = _slugify_gpu(norm_model or display)
            is_amd = is_amd_gpu_text(manufacturer, gpu_id, display)
            desc_prefix = "RunPod AMD" if is_amd else "RunPod"
            for count in counts:
                slug = f"runpod-{slug_base}-{count}x"
                sizes.append(
                    GPUSize(
                        slug=slug,
                        vcpus=0,
                        memory_mb=0,
                        disk_gb=100,
                        price_hourly=round(unit_price * count, 4),
                        regions=regions,
                        available=available,
                        description=f"{desc_prefix} {count}x {display}",
                        gpu_count=count,
                        gpu_vram_gib=vram_gib,
                        gpu_model=norm_model or display,
                        provider=self.provider_name,
                        raw_spec_json=json.dumps(
                            {"gpu_id": gpu_id, "count": count}, sort_keys=True
                        ),
                    )
                )
        return sizes

    def list_regions(self) -> list[RegionInfo]:
        gpus = self._fetch_catalog_gpus()
        seen: dict[str, RegionInfo] = {
            "any": RegionInfo(
                slug="any",
                name="Any Available RunPod DataCenter",
                available=True,
                sizes=(),
                features=("container_pod",),
            )
        }
        for gpu in gpus:
            for dc in gpu.get("dataCenters") or ():
                if not isinstance(dc, Mapping) or not dc.get("id"):
                    continue
                dc_id = str(dc["id"])
                dc_avail = str(dc.get("availability") or "HIGH").upper()
                if dc_id not in seen:
                    seen[dc_id] = RegionInfo(
                        slug=dc_id,
                        name=str(dc.get("name") or dc_id),
                        available=dc_avail not in {"NONE", "UNAVAILABLE"},
                        sizes=(),
                        features=("container_pod",),
                    )
        return list(seen.values())

    def list_images(self, *, image_type: str | None = None) -> list[ImageInfo]:
        del image_type
        return [
            ImageInfo(
                id=slug,
                slug=slug,
                name=label,
                distribution="Docker",
                image_type="container",
                regions=(),
                status="available",
                public=True,
            )
            for slug, label in _CURATED_ROCM_IMAGES
        ]

    def list_ssh_keys(self) -> list[SSHKeyInfo]:
        # RunPod injects account SSH keys / PUBLIC_KEY env var when startSsh=True.
        return []

    def _parse_pod(self, data: Mapping[str, Any]) -> InstanceInfo:
        pod_id = str(data.get("id") or "")
        name = str(data.get("name") or pod_id)
        gpu_obj = data.get("gpu") or {}
        gpu_id = str(gpu_obj.get("id") or "") if isinstance(gpu_obj, Mapping) else ""
        gpu_count = (
            int(gpu_obj.get("count") or 1) if isinstance(gpu_obj, Mapping) else 1
        )
        norm_model = normalize_gpu_model(gpu_id)
        size_slug = f"runpod-{_slugify_gpu(norm_model or gpu_id or 'gpu')}-{gpu_count}x"
        ip_raw = data.get("publicIp") or (
            data.get("network", {}).get("publicIp")
            if isinstance(data.get("network"), Mapping)
            else None
        )
        return InstanceInfo(
            id=pod_id,
            name=name,
            status=_normalize_pod_status(
                data.get("status") or data.get("desiredStatus")
            ),
            size_slug=size_slug,
            region_slug=(
                str(data["dataCenterId"]) if data.get("dataCenterId") else "any"
            ),
            image_slug=(str(data["image"]) if data.get("image") else None),
            public_ipv4=str(ip_raw) if ip_raw else None,
            private_ipv4=None,
            tags=(),
            created_at=(str(data["createdAt"]) if data.get("createdAt") else None),
            provider=self.provider_name,
            ssh_port=_extract_ssh_port(data),
            ssh_user="root",
        )

    def list_instances(self, *, tag_name: str | None = None) -> list[InstanceInfo]:
        _, body = self._http.request_json("GET", "/pods", retry_transient=True)
        raw_pods: list[dict[str, Any]] = []
        if isinstance(body, list):
            raw_pods = [x for x in body if isinstance(x, dict)]
        elif isinstance(body, dict):
            seq = body.get("pods") or body.get("data") or []
            if isinstance(seq, list):
                raw_pods = [x for x in seq if isinstance(x, dict)]
        instances = [
            inst
            for item in raw_pods
            if (inst := self._parse_pod(item)).status != "terminated"
        ]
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
            "GET", f"/pods/{encoded}", retry_transient=True
        )
        raw = body.get("pod", body) if isinstance(body, Mapping) else None
        if not isinstance(raw, Mapping):
            raise ProviderAPIError(
                None, f"Unexpected RunPod pod payload for {instance_id}"
            )
        inst = self._parse_pod(raw)
        if inst.status == "terminated":
            raise ProviderNotFoundError(404, f"RunPod pod {instance_id} terminated")
        return inst

    def _resolve_gpu_spec(self, size: str) -> tuple[str, int]:
        for entry in self.list_sizes():
            if entry.slug == size and entry.raw_spec_json:
                loaded = json.loads(entry.raw_spec_json)
                return str(loaded["gpu_id"]), int(loaded["count"])
        # Allow passing a raw RunPod GPU ID directly (e.g. "AMD Instinct MI300X OAM").
        return size, 1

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
        del ssh_keys, tags, user_data
        gpu_id, gpu_count = self._resolve_gpu_spec(size)
        payload: dict[str, Any] = {
            "name": name,
            "image": str(image),
            "gpu": {"id": gpu_id, "count": gpu_count},
            "cloud": "SECURE",
            "disk": 100,
            "ports": ["22/tcp"],
            "startSsh": True,
        }
        if region and region != "any":
            payload["dataCenterId"] = region
        if public_key_text:
            payload["env"] = {"PUBLIC_KEY": public_key_text}
        _, body = self._http.request_json(
            "POST", "/pods", payload=payload, retry_transient=False
        )
        raw = body.get("pod", body) if isinstance(body, Mapping) else None
        if not isinstance(raw, Mapping):
            raise ProviderAPIError(None, "Unexpected response from POST /pods")
        return self._parse_pod(raw)

    def delete_instance(self, instance_id: int | str) -> bool:
        encoded = urllib.parse.quote(str(instance_id), safe="")
        try:
            self._http.request_json("DELETE", f"/pods/{encoded}", retry_transient=True)
            return True
        except ProviderNotFoundError:
            return True
