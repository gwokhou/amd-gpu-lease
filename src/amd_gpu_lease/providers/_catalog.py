# SPDX-License-Identifier: Apache-2.0

"""Validate size catalogs and live instance inventories."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from amd_gpu_lease.http_client import ProviderAPIError
from amd_gpu_lease.models import InstanceInfo


def catalog_items(
    body: Any, *keys: str, allow_list: bool = False
) -> list[dict[str, Any]]:
    """Accept an empty collection only in a recognized response shape."""
    if isinstance(body, dict):
        rows = next((body[k] for k in keys if isinstance(body.get(k), list)), None)
    else:
        rows = body if allow_list else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ProviderAPIError(None, f"Invalid catalog response for {keys[0]}")
    return rows


def catalog_id(value: Any) -> str:
    """Reject missing or malformed identifiers without echoing the response."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    if type(value) is int and value > 0:
        return str(value)
    raise ProviderAPIError(None, "Missing or invalid catalog entry ID")


def instance_items(
    body: Any,
    *keys: str,
    allow_list: bool = False,
    id_fields: tuple[str, ...] = ("id",),
) -> list[dict[str, Any]]:
    """Reject conflicting lists and pages with unidentifiable instances."""
    try:
        rows = catalog_items(body, *keys, allow_list=allow_list)
        if isinstance(body, dict) and any(
            body[key] != rows for key in keys if key in body
        ):
            raise ProviderAPIError(None, "Conflicting instance lists")
        for row in rows:
            identity = next((row[k] for k in id_fields if row.get(k)), None)
            catalog_id(identity)
    except ProviderAPIError as exc:
        raise ProviderAPIError(None, f"Invalid instance list for {keys[0]}") from exc
    return rows


def parse_instances(
    rows: list[dict[str, Any]], parse: Callable[[dict[str, Any]], InstanceInfo]
) -> list[InstanceInfo]:
    """Keep malformed provider data distinct from invalid SDK arguments."""
    try:
        return [parse(row) for row in rows]
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ProviderAPIError(None, "Invalid instance data in provider list") from exc
