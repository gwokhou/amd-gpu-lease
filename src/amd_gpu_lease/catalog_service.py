# SPDX-License-Identifier: Apache-2.0

"""Real-time cross-provider AMD GPU catalog aggregator and stdlib HTTP server."""

from __future__ import annotations

import json
import threading
import time
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from amd_gpu_lease.config import (
    LeaseConfig,
    inspect_token_source,
    load_config,
    try_load_token,
)
from amd_gpu_lease.http_client import redact_embedded_credentials
from amd_gpu_lease.models import (
    GPUOffer,
    GPUSize,
    format_utc,
    infer_vram_per_gpu_gib,
    normalize_gpu_model,
    utc_now,
)
from amd_gpu_lease.providers import (
    PROVIDER_CAPABILITIES,
    ProviderBackend,
    build_provider_client,
    get_provider_capability,
    list_provider_names,
)

_VALID_TOPOLOGIES = frozenset({"any", "single", "multi"})
_VALID_SORTS = frozenset({"price_hourly", "price_per_gpu", "vram", "gpu_count"})


@dataclass(frozen=True, slots=True)
class OfferQuery:
    """Filter and sort parameters for real-time cross-provider GPU offer queries."""

    providers: tuple[str, ...] = ()
    gpu_model: str | None = None
    topology: str = "any"  # "any" | "single" | "multi"
    min_gpus: int | None = None
    max_gpus: int | None = None
    region: str | None = None
    available_only: bool = True
    amd_only: bool = True
    max_price_hourly: float | None = None
    sort_by: str = "price_hourly"
    refresh: bool = False

    def validate(self) -> None:
        if self.topology not in _VALID_TOPOLOGIES:
            raise ValueError(
                f"Invalid topology {self.topology!r}; expected one of "
                f"{sorted(_VALID_TOPOLOGIES)}"
            )
        if self.sort_by not in _VALID_SORTS:
            raise ValueError(
                f"Invalid sort_by {self.sort_by!r}; expected one of "
                f"{sorted(_VALID_SORTS)}"
            )
        if self.min_gpus is not None and self.min_gpus < 1:
            raise ValueError("min_gpus must be >= 1")
        if self.max_gpus is not None and self.max_gpus < 1:
            raise ValueError("max_gpus must be >= 1")
        if (
            self.min_gpus is not None
            and self.max_gpus is not None
            and self.min_gpus > self.max_gpus
        ):
            raise ValueError("min_gpus must be <= max_gpus")
        if self.max_price_hourly is not None and self.max_price_hourly <= 0:
            raise ValueError("max_price_hourly must be > 0")
        for prov in self.providers:
            get_provider_capability(prov)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["providers"] = list(self.providers)
        return data


@dataclass(frozen=True, slots=True)
class ProviderQueryStatus:
    """Per-provider execution status during a real-time catalog fan-out."""

    provider: str
    status: str  # "live" | "cached" | "unconfigured" | "error"
    verification_tier: str
    provision_mode: str
    offer_count: int = 0
    latency_ms: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CatalogQueryResult:
    """Normalized response for a cross-provider real-time catalog query."""

    queried_at: str
    cache_ttl_s: float
    filters: OfferQuery
    offers: tuple[GPUOffer, ...]
    provider_status: tuple[ProviderQueryStatus, ...]
    summary: dict[str, Any]

    @property
    def query_complete(self) -> bool:
        """At least one source answered and every requested source succeeded."""
        targets = [
            p
            for p in self.provider_status
            if self.filters.providers or p.status != "unconfigured"
        ]
        return bool(targets) and all(p.status in {"live", "cached"} for p in targets)

    @property
    def ok(self) -> bool:
        """Strict query success, independent of provisioning readiness."""
        return self.query_complete and bool(self.offers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "query_complete": self.query_complete,
            "queried_at": self.queried_at,
            "cache_ttl_s": self.cache_ttl_s,
            "filters": self.filters.to_dict(),
            "summary": self.summary,
            "provider_status": [p.to_dict() for p in self.provider_status],
            "offers": [o.to_dict() for o in self.offers],
        }


@dataclass(slots=True)
class _CacheEntry:
    fetched_monotonic: float
    sizes: tuple[GPUSize, ...]


def _size_to_offer(size: GPUSize, *, provider: str) -> GPUOffer | None:
    if not size.is_gpu:
        return None
    cap = get_provider_capability(provider)
    gpu_count = size.effective_gpu_count or 1
    gpu_model = size.normalized_gpu_model or size.gpu_model or "Unknown GPU"
    vram_per_gpu = infer_vram_per_gpu_gib(
        gpu_model,
        explicit_per_gpu=size.gpu_vram_gib,
        gpu_count=gpu_count,
    )
    vram_total = vram_per_gpu * gpu_count if vram_per_gpu is not None else None
    price_hourly = size.price_hourly if size.price_hourly > 0 else None
    price_per_gpu = (
        round(price_hourly / gpu_count, 4) if price_hourly is not None else None
    )
    return GPUOffer(
        provider=provider,
        verification_tier=cap.verification_tier,
        provision_mode=cap.provision_mode,
        size_slug=size.slug,
        gpu_model=gpu_model,
        gpu_count=gpu_count,
        topology="single" if gpu_count == 1 else "multi",
        gpu_vram_gib_per_gpu=vram_per_gpu,
        gpu_vram_gib_total=vram_total,
        price_hourly=price_hourly,
        price_per_gpu_hourly=price_per_gpu,
        available=size.available and bool(size.regions),
        regions=size.regions,
        vcpus=size.vcpus,
        memory_gib=round(size.memory_mb / 1024.0, 1) if size.memory_mb else 0.0,
        disk_gb=size.disk_gb,
        description=size.description,
    )


def _matches_query(offer: GPUOffer, size: GPUSize, query: OfferQuery) -> bool:
    if query.amd_only and not size.is_amd_gpu:
        return False
    if query.available_only and not offer.available:
        return False
    if query.topology == "single" and offer.gpu_count != 1:
        return False
    if query.topology == "multi" and offer.gpu_count < 2:
        return False
    if query.min_gpus is not None and offer.gpu_count < query.min_gpus:
        return False
    if query.max_gpus is not None and offer.gpu_count > query.max_gpus:
        return False
    if query.gpu_model:
        target = (
            (normalize_gpu_model(query.gpu_model) or query.gpu_model).strip().lower()
        )
        haystack = f"{offer.gpu_model} {offer.size_slug} {offer.description}".lower()
        if target not in haystack:
            return False
    if query.region:
        reg_target = query.region.strip().lower()
        if reg_target not in {r.lower() for r in offer.regions}:
            return False
    return not (
        query.max_price_hourly is not None
        and (offer.price_hourly is None or offer.price_hourly > query.max_price_hourly)
    )


def _sort_key(offer: GPUOffer, sort_by: str) -> tuple[Any, ...]:
    inf = float("inf")
    if sort_by == "price_per_gpu":
        return (
            offer.price_per_gpu_hourly
            if offer.price_per_gpu_hourly is not None
            else inf,
            offer.price_hourly if offer.price_hourly is not None else inf,
            offer.provider,
            offer.size_slug,
        )
    if sort_by == "vram":
        return (
            -(offer.gpu_vram_gib_total or 0),
            offer.price_hourly if offer.price_hourly is not None else inf,
            offer.provider,
            offer.size_slug,
        )
    if sort_by == "gpu_count":
        return (
            offer.gpu_count,
            offer.price_hourly if offer.price_hourly is not None else inf,
            offer.provider,
            offer.size_slug,
        )
    return (
        offer.price_hourly if offer.price_hourly is not None else inf,
        offer.gpu_count,
        offer.provider,
        offer.size_slug,
    )


def _summarize_offers(offers: tuple[GPUOffer, ...]) -> dict[str, Any]:
    by_provider: dict[str, int] = {}
    by_model: dict[str, dict[str, int]] = {}
    single_count = 0
    multi_count = 0
    priced = [o for o in offers if o.price_hourly is not None]
    for offer in offers:
        by_provider[offer.provider] = by_provider.get(offer.provider, 0) + 1
        slot = by_model.setdefault(
            offer.gpu_model, {"total": 0, "single_gpu": 0, "multi_gpu": 0}
        )
        slot["total"] += 1
        if offer.topology == "single":
            single_count += 1
            slot["single_gpu"] += 1
        else:
            multi_count += 1
            slot["multi_gpu"] += 1
    cheapest = (
        min(priced, key=lambda o: o.price_hourly or float("inf")) if priced else None
    )
    return {
        "total_offers": len(offers),
        "single_gpu_offers": single_count,
        "multi_gpu_offers": multi_count,
        "by_provider": by_provider,
        "by_gpu_model": by_model,
        "cheapest_hourly": (
            {
                "provider": cheapest.provider,
                "size_slug": cheapest.size_slug,
                "gpu_model": cheapest.gpu_model,
                "gpu_count": cheapest.gpu_count,
                "price_hourly": cheapest.price_hourly,
            }
            if cheapest is not None
            else None
        ),
    }


class CatalogClient(Protocol):
    """Minimal catalog interface required by CatalogService."""

    def list_sizes(self) -> list[GPUSize]: ...


ClientResolver = Callable[[str], CatalogClient | None]


class CatalogService:
    """In-process real-time GPU inventory aggregator with per-provider TTL cache."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        credentials_path: Path | None = None,
        cache_ttl_s: float = 60.0,
        client_resolver: ClientResolver | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config_path = config_path
        self.credentials_path = credentials_path
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._has_custom_resolver = client_resolver is not None
        self._client_resolver = client_resolver or self._default_resolve_client
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._cache: dict[str, _CacheEntry] = {}

    def _default_resolve_client(self, provider: str) -> ProviderBackend | None:
        cfg: LeaseConfig = load_config(
            config_path=self.config_path,
            credentials_path=self.credentials_path,
            provider=provider,
        )
        token, _ = try_load_token(cfg.credentials_path, provider=provider)
        if not token:
            return None
        return build_provider_client(cfg, token)

    def _token_status(self, provider: str) -> tuple[bool, str | None, list[str]]:
        if self._has_custom_resolver:
            try:
                ok = self._client_resolver(provider) is not None
                return ok, ("custom" if ok else None), []
            except Exception:
                return False, None, []
        cfg = load_config(
            config_path=self.config_path,
            credentials_path=self.credentials_path,
            provider=provider,
        )
        source, warnings = inspect_token_source(cfg.credentials_path, provider=provider)
        return bool(source), source, warnings

    def list_providers(self) -> list[dict[str, Any]]:
        """Return static capability and local credential status for all providers."""
        entries: list[dict[str, Any]] = []
        for name in list_provider_names():
            cap = PROVIDER_CAPABILITIES[name]
            configured, source, warnings = self._token_status(name)
            entries.append(
                {
                    **cap.to_dict(),
                    "configured": configured,
                    "token_source": source,
                    "warnings": warnings,
                }
            )
        return entries

    def _fetch_provider(
        self, provider: str, *, refresh: bool
    ) -> tuple[ProviderQueryStatus, list[GPUSize]]:
        cap = get_provider_capability(provider)
        now = self._clock()
        if not refresh and self.cache_ttl_s > 0:
            with self._lock:
                cached = self._cache.get(provider)
                if (
                    cached is not None
                    and (now - cached.fetched_monotonic) < self.cache_ttl_s
                ):
                    return (
                        ProviderQueryStatus(
                            provider=provider,
                            status="cached",
                            verification_tier=cap.verification_tier,
                            provision_mode=cap.provision_mode,
                            offer_count=len(cached.sizes),
                            latency_ms=0.0,
                        ),
                        list(cached.sizes),
                    )
        started = self._clock()
        try:
            client = self._client_resolver(provider)
        except Exception as exc:
            return (
                ProviderQueryStatus(
                    provider=provider,
                    status="error",
                    verification_tier=cap.verification_tier,
                    provision_mode=cap.provision_mode,
                    latency_ms=round((self._clock() - started) * 1000.0, 2),
                    error=redact_embedded_credentials(str(exc) or type(exc).__name__),
                ),
                [],
            )
        if client is None:
            return (
                ProviderQueryStatus(
                    provider=provider,
                    status="unconfigured",
                    verification_tier=cap.verification_tier,
                    provision_mode=cap.provision_mode,
                ),
                [],
            )
        try:
            sizes = client.list_sizes()
        except Exception as exc:
            return (
                ProviderQueryStatus(
                    provider=provider,
                    status="error",
                    verification_tier=cap.verification_tier,
                    provision_mode=cap.provision_mode,
                    latency_ms=round((self._clock() - started) * 1000.0, 2),
                    error=redact_embedded_credentials(str(exc) or type(exc).__name__),
                ),
                [],
            )
        elapsed_ms = round((self._clock() - started) * 1000.0, 2)
        if self.cache_ttl_s > 0:
            with self._lock:
                self._cache[provider] = _CacheEntry(
                    fetched_monotonic=self._clock(),
                    sizes=tuple(sizes),
                )
        return (
            ProviderQueryStatus(
                provider=provider,
                status="live",
                verification_tier=cap.verification_tier,
                provision_mode=cap.provision_mode,
                offer_count=len(sizes),
                latency_ms=elapsed_ms,
            ),
            sizes,
        )

    def query_offers(self, query: OfferQuery | None = None) -> CatalogQueryResult:
        """Query configured providers concurrently and return normalized GPU offers."""
        eff_query = query or OfferQuery()
        eff_query.validate()
        targets = (
            tuple(dict.fromkeys(p.strip().lower() for p in eff_query.providers))
            if eff_query.providers
            else list_provider_names()
        )
        statuses: dict[str, ProviderQueryStatus] = {}
        matched_offers: list[GPUOffer] = []

        max_workers = max(1, min(len(targets), 8))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(self._fetch_provider, prov, refresh=eff_query.refresh): prov
                for prov in targets
            }
            for fut in as_completed(futs):
                prov = futs[fut]
                p_status, sizes = fut.result()
                kept_for_prov = 0
                for size in sizes:
                    offer = _size_to_offer(size, provider=prov)
                    if offer is not None and _matches_query(offer, size, eff_query):
                        matched_offers.append(offer)
                        kept_for_prov += 1
                statuses[prov] = ProviderQueryStatus(
                    provider=p_status.provider,
                    status=p_status.status,
                    verification_tier=p_status.verification_tier,
                    provision_mode=p_status.provision_mode,
                    offer_count=kept_for_prov,
                    latency_ms=p_status.latency_ms,
                    error=p_status.error,
                )

        matched_offers.sort(key=lambda o: _sort_key(o, eff_query.sort_by))
        ordered_statuses = tuple(statuses[p] for p in targets)
        offers_tuple = tuple(matched_offers)
        return CatalogQueryResult(
            queried_at=format_utc(utc_now()),
            cache_ttl_s=self.cache_ttl_s,
            filters=eff_query,
            offers=offers_tuple,
            provider_status=ordered_statuses,
            summary=_summarize_offers(offers_tuple),
        )


def _parse_bool_param(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lower = raw.strip().lower()
    if lower in {"1", "true", "yes", "on"}:
        return True
    if lower in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean parameter value: {raw!r}")


def _parse_offer_query_params(
    qs: dict[str, list[str]], *, default_providers: tuple[str, ...] = ()
) -> OfferQuery:
    def _one(key: str) -> str | None:
        vals = qs.get(key)
        return vals[-1].strip() if vals and vals[-1].strip() else None

    raw_providers = qs.get("provider") or qs.get("providers") or []
    prov_list: list[str] = []
    for entry in raw_providers:
        for piece in entry.split(","):
            if piece.strip():
                prov_list.append(piece.strip().lower())
    providers = tuple(prov_list) if prov_list else default_providers

    min_gpus_raw = _one("min_gpus")
    max_gpus_raw = _one("max_gpus")
    max_price_raw = _one("max_price") or _one("max_price_hourly")

    query = OfferQuery(
        providers=providers,
        gpu_model=_one("gpu") or _one("gpu_model"),
        topology=(_one("topology") or "any").lower(),
        min_gpus=int(min_gpus_raw) if min_gpus_raw is not None else None,
        max_gpus=int(max_gpus_raw) if max_gpus_raw is not None else None,
        region=_one("region"),
        available_only=_parse_bool_param(_one("available"), default=True),
        amd_only=_parse_bool_param(_one("amd_only"), default=True),
        max_price_hourly=float(max_price_raw) if max_price_raw is not None else None,
        sort_by=(_one("sort") or "price_hourly").lower(),
        refresh=_parse_bool_param(_one("refresh"), default=False),
    )
    query.validate()
    return query


def make_catalog_http_server(
    service: CatalogService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_providers: tuple[str, ...] = (),
) -> ThreadingHTTPServer:
    """Create a zero-dependency internal HTTP JSON server for real-time GPU lookup."""

    class _CatalogHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
                "utf-8"
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "amd-gpu-lease-catalog",
                        "cache_ttl_s": service.cache_ttl_s,
                        "providers": list(default_providers or list_provider_names()),
                    },
                )
                return
            if path == "/v1/providers":
                self._send_json(200, {"providers": service.list_providers()})
                return
            if path == "/v1/offers":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
                try:
                    query = _parse_offer_query_params(
                        qs, default_providers=default_providers
                    )
                    result = service.query_offers(query)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(
                        500,
                        {
                            "ok": False,
                            "error": redact_embedded_credentials(
                                str(exc) or type(exc).__name__
                            ),
                        },
                    )
                    return
                self._send_json(200, result.to_dict())
                return
            self._send_json(
                404,
                {
                    "ok": False,
                    "error": f"Unknown route {parsed.path!r}; try /health, "
                    "/v1/providers, or /v1/offers",
                },
            )

    return ThreadingHTTPServer((host, port), _CatalogHandler)
