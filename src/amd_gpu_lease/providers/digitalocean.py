# SPDX-License-Identifier: Apache-2.0

"""DigitalOcean v2 REST provider (powers both AMD DevCloud and DigitalOcean)."""

from __future__ import annotations

import time
import urllib.parse
from collections.abc import Callable
from typing import Any

from amd_gpu_lease.http_client import (
    HTTPTransport,
    JSONRestClient,
    ProviderAPIError,
    ProviderAuthError,
    ProviderNotFoundError,
)
from amd_gpu_lease.models import (
    DEFAULT_PROVIDER,
    USER_DATA_MAX_BYTES,
    AccountInfo,
    BalanceInfo,
    GPUSize,
    ImageInfo,
    InstanceInfo,
    RegionInfo,
    SSHKeyInfo,
)
from amd_gpu_lease.providers import get_provider_capability
from amd_gpu_lease.providers._catalog import (
    catalog_items,
    instance_items,
    parse_instances,
)


class DigitalOceanV2Provider:
    """REST client for DigitalOcean `/v2/*` and AMD Developer Cloud."""

    def __init__(
        self,
        token: str,
        base_url: str | None = None,
        *,
        provider_name: str = DEFAULT_PROVIDER,
        http_proxy: str | None = None,
        timeout_s: float = 20.0,
        transport: HTTPTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider_name = provider_name.strip().lower()
        self.capability = get_provider_capability(self.provider_name)
        resolved_base = base_url or self.capability.api_base_url
        self._http = JSONRestClient(
            token=token,
            base_url=resolved_base,
            auth_header="Authorization",
            auth_scheme="Bearer",
            http_proxy=http_proxy,
            timeout_s=timeout_s,
            transport=transport,
            sleep_fn=sleep_fn,
        )
        self.base_url = self._http.base_url

    def _request_json(
        self,
        method: str,
        path_or_url: str,
        payload: dict[str, Any] | None = None,
        *,
        retry_transient: bool = False,
    ) -> tuple[int, Any]:
        return self._http.request_json(
            method, path_or_url, payload=payload, retry_transient=retry_transient
        )

    def _get_paginated(
        self,
        path: str,
        item_key: str,
        *,
        max_pages: int = 10,
    ) -> list[dict[str, Any]]:
        split = urllib.parse.urlsplit(path)
        base_params = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(split.query, keep_blank_values=True)
            if k != "page"
        ]
        items: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            query = urllib.parse.urlencode([*base_params, ("page", str(page))])
            page_path = f"{split.path}?{query}" if query else split.path
            _, body = self._http.request_json("GET", page_path, retry_transient=True)
            if item_key == "sizes":
                page_items = catalog_items(body, item_key)
            elif item_key == "droplets":
                page_items = instance_items(body, item_key)
            elif isinstance(body, dict):
                raw_page = body.get(item_key)
                page_items = (
                    [x for x in raw_page if isinstance(x, dict)]
                    if isinstance(raw_page, list)
                    else []
                )
            else:
                return items
            items.extend(page_items)
            pages = (body.get("links") or {}).get("pages") or {}
            has_next = bool(pages.get("next"))
            total = (body.get("meta") or {}).get("total")
            if item_key == "droplets" and (
                (has_next and not page_items)
                or (isinstance(total, int) and has_next != (len(items) < total))
            ):
                raise ProviderAPIError(None, "Inconsistent droplet pagination")
            if (
                not has_next
                or not page_items
                or (isinstance(total, int) and len(items) >= total)
            ):
                return items
        raise ProviderAPIError(
            None, f"Pagination exceeded max_pages={max_pages} for {path}"
        )

    def lease_scope(self, run_id: str) -> str:
        return self._http.lease_scope(self.provider_name, run_id)

    def get_account(self) -> AccountInfo:
        _, body = self._http.request_json("GET", "/v2/account", retry_transient=True)
        return AccountInfo.from_api(
            body if isinstance(body, dict) else {}, provider=self.provider_name
        )

    def get_balance(self) -> BalanceInfo | None:
        try:
            _, body = self._http.request_json(
                "GET", "/v2/customers/my/balance", retry_transient=True
            )
        except ProviderAuthError as exc:
            if exc.status_code == 403:
                return None
            raise
        return BalanceInfo.from_api(body if isinstance(body, dict) else {})

    def list_sizes(self) -> list[GPUSize]:
        raw = self._get_paginated("/v2/sizes?per_page=100", "sizes")
        for item in raw:
            slug = item.get("slug")
            if not isinstance(slug, str) or not slug.strip():
                raise ProviderAPIError(None, "Missing or invalid catalog size slug")
        return [GPUSize.from_api(item, provider=self.provider_name) for item in raw]

    def list_regions(self) -> list[RegionInfo]:
        raw = self._get_paginated("/v2/regions?per_page=100", "regions")
        return [RegionInfo.from_api(item) for item in raw]

    def list_images(self, *, image_type: str | None = None) -> list[ImageInfo]:
        path = "/v2/images?per_page=200"
        if image_type:
            path += f"&type={urllib.parse.quote(image_type)}"
        raw = self._get_paginated(path, "images", max_pages=20)
        return [ImageInfo.from_api(item) for item in raw]

    def list_ssh_keys(self) -> list[SSHKeyInfo]:
        raw = self._get_paginated("/v2/account/keys?per_page=100", "ssh_keys")
        return [SSHKeyInfo.from_api(item) for item in raw]

    def list_tags(self) -> list[str]:
        raw = self._get_paginated("/v2/tags?per_page=100", "tags")
        return [str(item["name"]) for item in raw if item.get("name")]

    def list_instances(self, *, tag_name: str | None = None) -> list[InstanceInfo]:
        path = "/v2/droplets?per_page=100"
        if tag_name:
            path += f"&tag_name={urllib.parse.quote(tag_name)}"
        raw = self._get_paginated(path, "droplets")
        return parse_instances(
            raw, lambda item: InstanceInfo.from_api(item, provider=self.provider_name)
        )

    def get_instance(self, instance_id: int | str) -> InstanceInfo:
        _, body = self._http.request_json(
            "GET", f"/v2/droplets/{instance_id}", retry_transient=True
        )
        droplet_raw = body.get("droplet") if isinstance(body, dict) else None
        if not isinstance(droplet_raw, dict):
            raise ProviderAPIError(
                None, f"Unexpected droplet payload for {instance_id}"
            )
        return InstanceInfo.from_api(droplet_raw, provider=self.provider_name)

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
        resolved_image: str | int = (
            int(image) if isinstance(image, str) and image.isdigit() else image
        )
        payload: dict[str, Any] = {
            "name": name,
            "region": region,
            "size": size,
            "image": resolved_image,
            "ssh_keys": ssh_keys,
            "backups": False,
            "ipv6": False,
            "monitoring": False,
            "tags": tags,
        }
        if user_data is not None:
            encoded = user_data.encode("utf-8")
            if len(encoded) > USER_DATA_MAX_BYTES:
                raise ValueError(
                    f"user_data size {len(encoded)} exceeds {USER_DATA_MAX_BYTES} bytes"
                )
            payload["user_data"] = user_data
        _, body = self._http.request_json(
            "POST", "/v2/droplets", payload=payload, retry_transient=False
        )
        droplet_raw = body.get("droplet") if isinstance(body, dict) else None
        if not isinstance(droplet_raw, dict):
            raise ProviderAPIError(None, "Unexpected response from POST /v2/droplets")
        return InstanceInfo.from_api(droplet_raw, provider=self.provider_name)

    def delete_instance(self, instance_id: int | str) -> bool:
        try:
            self._http.request_json(
                "DELETE", f"/v2/droplets/{instance_id}", retry_transient=True
            )
            return True
        except ProviderNotFoundError:
            return True
