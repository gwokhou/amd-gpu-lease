# SPDX-License-Identifier: Apache-2.0

"""Vultr API v2 Bare Metal GPU provider (https://api.vultr.com/v2)."""

from __future__ import annotations

import base64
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
    USER_DATA_MAX_BYTES,
    AccountInfo,
    BalanceInfo,
    GPUSize,
    ImageInfo,
    InstanceInfo,
    RegionInfo,
    SSHKeyInfo,
    infer_gpu_count,
    infer_vram_per_gpu_gib,
    normalize_gpu_model,
)
from amd_gpu_lease.providers import get_provider_capability
from amd_gpu_lease.providers._catalog import (
    catalog_id,
    catalog_items,
    instance_items,
    parse_instances,
)

_HOURS_PER_MONTH = 730.0


def _normalize_vultr_status(raw_status: Any) -> str:
    lower = str(raw_status or "").strip().lower()
    if lower == "active":
        return "active"
    if lower in {"pending", "installing", "provisioning"}:
        return "new"
    if lower in {"suspended", "halted"}:
        return "off"
    return lower or "new"


class VultrProvider:
    """REST v2 client for Vultr Bare Metal AMD Instinct servers."""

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
        self.provider_name = "vultr"
        self.capability = get_provider_capability("vultr")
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

    def _get_cursor_paginated(
        self, path: str, item_key: str, *, max_pages: int = 10
    ) -> list[dict[str, Any]]:
        split = urllib.parse.urlsplit(path)
        base_params = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(split.query, keep_blank_values=True)
            if k != "cursor"
        ]
        items: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            params = list(base_params)
            if cursor:
                params.append(("cursor", cursor))
            query = urllib.parse.urlencode(params)
            req_path = f"{split.path}?{query}" if query else split.path
            _, body = self._http.request_json("GET", req_path, retry_transient=True)
            if item_key == "plans_metal":
                items.extend(catalog_items(body, item_key))
            elif item_key == "bare_metals":
                items.extend(instance_items(body, item_key))
            elif isinstance(body, dict):
                raw = body.get(item_key)
                if isinstance(raw, list):
                    items.extend(x for x in raw if isinstance(x, dict))
            else:
                return items
            meta = body.get("meta") or {}
            links = meta.get("links") if isinstance(meta, Mapping) else {}
            next_cursor = links.get("next") if isinstance(links, Mapping) else None
            if not next_cursor or not isinstance(next_cursor, str):
                return items
            cursor = next_cursor
        raise ProviderAPIError(
            None, f"Vultr pagination exceeded max_pages={max_pages} for {path}"
        )

    def lease_scope(self, run_id: str) -> str:
        return self._http.lease_scope(self.provider_name, run_id)

    def get_account(self) -> AccountInfo:
        _, body = self._http.request_json("GET", "/account", retry_transient=True)
        acct = body.get("account", body) if isinstance(body, dict) else {}
        acls = acct.get("acls") if isinstance(acct, Mapping) else ()
        return AccountInfo(
            instance_limit=8,
            status="active" if acct else "unknown",
            email_verified=True,
            team=bool(acls and "provisioning" in acls),
            provider=self.provider_name,
        )

    def get_balance(self) -> BalanceInfo | None:
        _, body = self._http.request_json("GET", "/account", retry_transient=True)
        acct = body.get("account", body) if isinstance(body, dict) else {}
        if not isinstance(acct, Mapping):
            return None
        return BalanceInfo(
            month_to_date_balance=str(acct.get("balance", "")),
            account_balance=str(acct.get("balance", "")),
            month_to_date_usage=str(acct.get("pending_charges", "")),
            balance_due=str(acct.get("pending_charges", "")),
        )

    def list_sizes(self) -> list[GPUSize]:
        raw = self._get_cursor_paginated("/plans-metal?per_page=100", "plans_metal")
        sizes: list[GPUSize] = []
        for item in raw:
            plan_id = catalog_id(item.get("id"))
            plan_type = str(item.get("type") or "")
            locations = tuple(str(loc) for loc in (item.get("locations") or ()))
            monthly = float(item.get("monthly_cost") or 0.0)
            hourly_raw = item.get("hourly_cost")
            price_hourly = (
                float(hourly_raw)
                if hourly_raw is not None
                else round(monthly / _HOURS_PER_MONTH, 4)
            )
            gpu_model = normalize_gpu_model(plan_id, plan_type)
            gpu_count = infer_gpu_count(plan_id, plan_type)
            vram_per_gpu = infer_vram_per_gpu_gib(gpu_model)
            disk_gb = int(item.get("disk") or 0) * max(
                1, int(item.get("disk_count") or 1)
            )
            sizes.append(
                GPUSize(
                    slug=plan_id,
                    vcpus=int(item.get("cpu_count") or item.get("cpu_threads") or 0),
                    memory_mb=int(item.get("ram") or 0),
                    disk_gb=disk_gb,
                    price_hourly=price_hourly,
                    regions=locations,
                    available=bool(locations),
                    description=f"Vultr Bare Metal {plan_id} ({plan_type})".strip(),
                    gpu_count=gpu_count,
                    gpu_vram_gib=vram_per_gpu,
                    gpu_model=gpu_model,
                    provider=self.provider_name,
                )
            )
        return sizes

    def list_regions(self) -> list[RegionInfo]:
        raw = self._get_cursor_paginated("/regions?per_page=100", "regions")
        return [
            RegionInfo(
                slug=str(item.get("id") or ""),
                name=f"{item.get('city', '')}, {item.get('country', '')}".strip(", "),
                available=True,
                sizes=(),
                features=tuple(str(o) for o in (item.get("options") or ())),
            )
            for item in raw
            if item.get("id")
        ]

    def list_images(self, *, image_type: str | None = None) -> list[ImageInfo]:
        del image_type
        raw = self._get_cursor_paginated("/os?per_page=200", "os")
        return [
            ImageInfo(
                id=int(item["id"]),
                slug=str(item["id"]),
                name=str(item.get("name") or item["id"]),
                distribution=str(item.get("family") or ""),
                image_type="os",
                regions=(),
                status="available",
                public=True,
            )
            for item in raw
            if item.get("id") is not None
        ]

    def list_ssh_keys(self) -> list[SSHKeyInfo]:
        raw = self._get_cursor_paginated("/ssh-keys?per_page=100", "ssh_keys")
        keys: list[SSHKeyInfo] = []
        for item in raw:
            key_id = str(item.get("id") or "")
            if not key_id:
                continue
            pub = str(item.get("ssh_key") or "").strip()
            fp = ""
            if pub:
                parsed = parse_ssh_pub_line(pub)
                if parsed is not None:
                    fp = parsed[0]
            keys.append(
                SSHKeyInfo(
                    id=key_id,
                    name=str(item.get("name") or key_id),
                    fingerprint=fp,
                    public_key=pub or None,
                )
            )
        return keys

    def _parse_bare_metal(self, data: Mapping[str, Any]) -> InstanceInfo:
        main_ip = str(data.get("main_ip") or "").strip()
        public_ip = main_ip if main_ip and main_ip != "0.0.0.0" else None
        internal_ip = str(data.get("internal_ip") or "").strip() or None
        return InstanceInfo(
            id=str(data["id"]),
            name=str(data.get("label") or data.get("hostname") or data["id"]),
            status=_normalize_vultr_status(data.get("status")),
            size_slug=str(data.get("plan") or ""),
            region_slug=str(data["region"]) if data.get("region") else None,
            image_slug=str(data["os_id"]) if data.get("os_id") is not None else None,
            public_ipv4=public_ip,
            private_ipv4=internal_ip,
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            created_at=(
                str(data["date_created"]) if data.get("date_created") else None
            ),
            provider=self.provider_name,
            ssh_user="root",
        )

    def list_instances(self, *, tag_name: str | None = None) -> list[InstanceInfo]:
        path = "/bare-metals?per_page=100"
        if tag_name:
            path += f"&tag={urllib.parse.quote(tag_name)}"
        raw = self._get_cursor_paginated(path, "bare_metals")
        return parse_instances(raw, self._parse_bare_metal)

    def get_instance(self, instance_id: int | str) -> InstanceInfo:
        encoded = urllib.parse.quote(str(instance_id), safe="")
        _, body = self._http.request_json(
            "GET", f"/bare-metals/{encoded}", retry_transient=True
        )
        bm = body.get("bare_metal") if isinstance(body, dict) else None
        if not isinstance(bm, Mapping):
            raise ProviderAPIError(
                None, f"Unexpected Vultr bare_metal payload for {instance_id}"
            )
        return self._parse_bare_metal(bm)

    def _resolve_os_id(self, image: str | int) -> int:
        if isinstance(image, int) and not isinstance(image, bool):
            return image
        cleaned = str(image).strip()
        if cleaned.isdigit():
            return int(cleaned)
        lowered = cleaned.lower()
        os_entries = self.list_images()
        for entry in os_entries:
            if entry.name.lower() == lowered or (
                entry.slug and entry.slug.lower() == lowered
            ):
                return int(entry.id)
        for entry in os_entries:
            if lowered and lowered in entry.name.lower():
                return int(entry.id)
        raise ValueError(
            f"Vultr OS image {image!r} not found in live /v2/os; run "
            "'amd-gpu-lease catalog --provider vultr --all-images' to list valid OS IDs"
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
        del public_key_text
        os_id = self._resolve_os_id(image)
        payload: dict[str, Any] = {
            "region": region,
            "plan": size,
            "os_id": os_id,
            "label": name,
            "hostname": name,
            "sshkey_id": [str(k) for k in ssh_keys],
            "enable_ipv6": False,
            "backups": "disabled",
            "tags": tags,
        }
        if user_data is not None:
            encoded_bytes = user_data.encode("utf-8")
            if len(encoded_bytes) > USER_DATA_MAX_BYTES:
                raise ValueError(
                    f"user_data size {len(encoded_bytes)} exceeds "
                    f"{USER_DATA_MAX_BYTES} bytes"
                )
            # Vultr API v2 requires base64-encoded user_data.
            payload["user_data"] = base64.b64encode(encoded_bytes).decode("ascii")
        _, body = self._http.request_json(
            "POST", "/bare-metals", payload=payload, retry_transient=False
        )
        bm = body.get("bare_metal") if isinstance(body, dict) else None
        if not isinstance(bm, Mapping):
            raise ProviderAPIError(None, "Unexpected response from POST /bare-metals")
        return self._parse_bare_metal(bm)

    def delete_instance(self, instance_id: int | str) -> bool:
        encoded = urllib.parse.quote(str(instance_id), safe="")
        try:
            self._http.request_json(
                "DELETE", f"/bare-metals/{encoded}", retry_transient=True
            )
            return True
        except ProviderNotFoundError:
            return True
