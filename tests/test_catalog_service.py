# SPDX-License-Identifier: Apache-2.0

"""Tests for real-time cross-provider CatalogService, HTTP server, and CLI."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from amd_gpu_lease.catalog_service import (
    CatalogService,
    OfferQuery,
    make_catalog_http_server,
)
from amd_gpu_lease.cli import main
from amd_gpu_lease.models import GPUSize
from amd_gpu_lease.providers import get_provider_capability


class _FakeCatalogClient:
    def __init__(
        self,
        provider_name: str,
        sizes: list[GPUSize],
        *,
        fail: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.capability = get_provider_capability(provider_name)
        self._sizes = sizes
        self._fail = fail
        self.calls = 0

    def list_sizes(self) -> list[GPUSize]:
        self.calls += 1
        if self._fail is not None:
            raise self._fail
        return list(self._sizes)


def _sample_clients() -> dict[str, _FakeCatalogClient]:
    return {
        "devcloud": _FakeCatalogClient(
            "devcloud",
            [
                GPUSize(
                    slug="gpu-mi300x1-192gb-devcloud",
                    vcpus=20,
                    memory_mb=245760,
                    disk_gb=720,
                    price_hourly=1.99,
                    regions=("atl1",),
                    available=True,
                    description="1x MI300X",
                    gpu_count=1,
                    gpu_vram_gib=192,
                    gpu_model="MI300X",
                    provider="devcloud",
                ),
            ],
        ),
        "digitalocean": _FakeCatalogClient(
            "digitalocean",
            [
                GPUSize(
                    slug="gpu-mi325x1-256gb",
                    vcpus=20,
                    memory_mb=163840,
                    disk_gb=720,
                    price_hourly=3.10,
                    regions=("atl1", "nyc2"),
                    available=True,
                    description="1x AMD MI325X",
                    gpu_count=1,
                    gpu_vram_gib=256,
                    gpu_model="MI325X",
                    provider="digitalocean",
                ),
                GPUSize(
                    slug="gpu-h100x1-80gb",
                    vcpus=20,
                    memory_mb=245760,
                    disk_gb=720,
                    price_hourly=3.39,
                    regions=("nyc2",),
                    available=True,
                    description="1x NVIDIA H100",
                    gpu_count=1,
                    gpu_vram_gib=80,
                    gpu_model="H100",
                    provider="digitalocean",
                ),
            ],
        ),
        "hotaisle": _FakeCatalogClient(
            "hotaisle",
            [
                GPUSize(
                    slug="hotaisle-mi300x-1x-16c-192g",
                    vcpus=16,
                    memory_mb=196608,
                    disk_gb=1000,
                    price_hourly=2.99,
                    regions=("us-central",),
                    available=True,
                    description="Hot Aisle 1x MI300X VM",
                    gpu_count=1,
                    gpu_vram_gib=192,
                    gpu_model="MI300X",
                    provider="hotaisle",
                ),
            ],
        ),
        "vultr": _FakeCatalogClient(
            "vultr",
            [
                GPUSize(
                    slug="vbm-256c-3072gb-8-mi355x-gpu",
                    vcpus=256,
                    memory_mb=3145728,
                    disk_gb=30720,
                    price_hourly=20.0,
                    regions=("ewr",),
                    available=True,
                    description="8x MI355X Bare Metal",
                    gpu_count=8,
                    gpu_vram_gib=288,
                    gpu_model="MI355X",
                    provider="vultr",
                ),
            ],
        ),
    }


def test_catalog_service_filters_sorts_caches_and_isolates_errors() -> None:
    clients = _sample_clients()
    clients["runpod"] = _FakeCatalogClient(
        "runpod", [], fail=RuntimeError("rate limited")
    )
    now = {"t": 100.0}

    def _resolve(name: str) -> Any:
        return clients.get(name)

    svc = CatalogService(
        cache_ttl_s=60.0,
        client_resolver=_resolve,
        clock_fn=lambda: now["t"],
    )

    # Default query: AMD only, sorted by hourly price, isolates RunPod error.
    res = svc.query_offers(OfferQuery())
    assert [o.size_slug for o in res.offers] == [
        "gpu-mi300x1-192gb-devcloud",
        "hotaisle-mi300x-1x-16c-192g",
        "gpu-mi325x1-256gb",
        "vbm-256c-3072gb-8-mi355x-gpu",
    ]
    assert res.summary["single_gpu_offers"] == 3
    assert res.summary["multi_gpu_offers"] == 1
    assert res.summary["cheapest_hourly"]["provider"] == "devcloud"
    status_by_prov = {p.provider: p for p in res.provider_status}
    assert status_by_prov["devcloud"].status == "live"
    assert status_by_prov["runpod"].status == "error"
    assert "rate limited" in (status_by_prov["runpod"].error or "")

    # Second query within TTL hits cache without re-calling healthy providers.
    res_single = svc.query_offers(OfferQuery(gpu_model="MI300X", topology="single"))
    assert len(res_single.offers) == 2
    assert all(o.gpu_model == "MI300X" and o.gpu_count == 1 for o in res_single.offers)
    assert clients["devcloud"].calls == 1
    assert {p.provider: p.status for p in res_single.provider_status}[
        "devcloud"
    ] == "cached"

    # Multi-GPU + sort by price_per_gpu + include non-AMD GPUs.
    res_multi = svc.query_offers(OfferQuery(topology="multi", sort_by="price_per_gpu"))
    assert [o.provider for o in res_multi.offers] == ["vultr"]
    assert res_multi.offers[0].price_per_gpu_hourly == 2.5

    res_all = svc.query_offers(OfferQuery(amd_only=False))
    assert any(o.gpu_model == "H100" for o in res_all.offers)

    # Refresh bypasses cache.
    now["t"] += 10.0
    svc.query_offers(OfferQuery(providers=("devcloud",), refresh=True))
    assert clients["devcloud"].calls == 2


def test_catalog_http_server_routes_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _sample_clients()
    svc = CatalogService(
        cache_ttl_s=60.0, client_resolver=lambda name: clients.get(name)
    )

    # Test CLI `providers` and `offers`.
    assert main(["providers", "--json"], catalog_service=svc) == 0
    prov_doc = json.loads(capsys.readouterr().out)
    assert len(prov_doc["providers"]) == 5
    by_name = {p["name"]: p for p in prov_doc["providers"]}
    assert by_name["devcloud"]["configured"] is True
    assert by_name["devcloud"]["verification_tier"] == "live_verified"
    assert by_name["runpod"]["configured"] is False

    assert (
        main(
            ["offers", "--gpu", "MI300X", "--single-gpu", "--json"],
            catalog_service=svc,
        )
        == 0
    )
    offers_doc = json.loads(capsys.readouterr().out)
    assert offers_doc["summary"]["total_offers"] == 2
    assert offers_doc["summary"]["single_gpu_offers"] == 2

    # Test live localhost HTTP JSON server (bypass host HTTP_PROXY for loopback).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    server = make_catalog_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True

        with opener.open(f"http://127.0.0.1:{port}/v1/providers", timeout=5) as r:
            p_resp = json.loads(r.read().decode("utf-8"))
        assert len(p_resp["providers"]) == 5

        with opener.open(
            f"http://127.0.0.1:{port}/v1/offers?gpu=MI355X&topology=multi",
            timeout=5,
        ) as r:
            o_resp = json.loads(r.read().decode("utf-8"))
        assert len(o_resp["offers"]) == 1
        assert o_resp["offers"][0]["provider"] == "vultr"
        assert o_resp["offers"][0]["gpu_count"] == 8

        with pytest.raises(urllib.error.HTTPError) as bad_req:
            opener.open(f"http://127.0.0.1:{port}/v1/offers?topology=bogus", timeout=5)
        assert bad_req.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as not_found:
            opener.open(f"http://127.0.0.1:{port}/nope", timeout=5)
        assert not_found.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def test_default_catalog_service_reports_file_and_env_token_sources(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_root = tmp_path / "xdg_cfg"
    creds = cfg_root / "amd-gpu-lease" / "credentials.env"
    creds.parent.mkdir(parents=True)
    creds.write_text('AMD_DEVCLOUD_TOKEN="secret_dev"\n', encoding="utf-8")
    creds.chmod(0o600)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
    for var in (
        "AMD_DEVCLOUD_TOKEN",
        "DIGITALOCEAN_ACCESS_TOKEN",
        "DIGITALOCEAN_TOKEN",
        "HOTAISLE_API_KEY",
        "RUNPOD_API_KEY",
        "VULTR_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_env_secret")

    svc = CatalogService()
    by_name = {p["name"]: p for p in svc.list_providers()}
    assert by_name["devcloud"]["configured"] is True
    assert by_name["devcloud"]["token_source"].startswith("file:")
    assert "AMD_DEVCLOUD_TOKEN" in by_name["devcloud"]["token_source"]
    assert "secret_dev" not in by_name["devcloud"]["token_source"]
    assert by_name["devcloud"]["warnings"] == []
    assert by_name["runpod"]["token_source"] == "env:RUNPOD_API_KEY"
    assert by_name["vultr"]["token_source"] is None

    # Loose 0644 permissions surface a warning in providers output.
    creds.chmod(0o644)
    loose_by_name = {p["name"]: p for p in svc.list_providers()}
    assert any("0600" in w for w in loose_by_name["devcloud"]["warnings"])
