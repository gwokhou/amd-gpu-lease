# SPDX-License-Identifier: Apache-2.0

"""Validate size catalog responses before they can be cached as inventory."""

from __future__ import annotations

from typing import Any

from amd_gpu_lease.http_client import ProviderAPIError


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
