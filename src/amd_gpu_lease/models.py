# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral domain models, GPU normalization, and state machine types."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

MANAGED_BY_TAG = "managed-by:amd-gpu-lease"
PROJECT_TAG_PREFIX = "project:"
RUN_TAG_PREFIX = "run:"

DEFAULT_PROVIDER = "devcloud"
DEFAULT_API_BASE_URL = "https://api.devcloud.amd.com"
DEFAULT_REGION = "atl1"
DEFAULT_SIZE = "gpu-mi300x1-192gb-devcloud"
DEFAULT_IMAGE = "amddeveloperclou-pytorch2100rocm7"
USER_DATA_MAX_BYTES = 65536

_LEASE_NAME_RE = re.compile(
    r"^lease-(?P<project>[a-z0-9-]+)-(?P<run_id>\d{8}t\d{6}z-[0-9a-f]{6})$",
    re.IGNORECASE,
)

_AMD_MODEL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmi355x\b|mi355x", re.IGNORECASE), "MI355X"),
    (re.compile(r"\bmi350x\b|mi350x", re.IGNORECASE), "MI350X"),
    (re.compile(r"\bmi325x\b|mi325x", re.IGNORECASE), "MI325X"),
    (re.compile(r"\bmi300x\b|mi300x", re.IGNORECASE), "MI300X"),
    (re.compile(r"\bmi300a\b|mi300a", re.IGNORECASE), "MI300A"),
    (re.compile(r"\bmi250x\b|mi250x", re.IGNORECASE), "MI250X"),
    (re.compile(r"\bmi250\b|mi250", re.IGNORECASE), "MI250"),
    (re.compile(r"\bmi210\b|mi210", re.IGNORECASE), "MI210"),
    (re.compile(r"\bmi100\b|mi100", re.IGNORECASE), "MI100"),
    (re.compile(r"w7900", re.IGNORECASE), "Radeon PRO W7900"),
    (re.compile(r"7900\s*xtx", re.IGNORECASE), "RX 7900 XTX"),
)

_GPU_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"mi\d{3}[xa]?(?P<count>[1-9]\d?)\b", re.IGNORECASE),
    re.compile(r"(?:^|[-_:\s])(?P<count>[1-9]\d?)x(?:$|[-_:\s])", re.IGNORECASE),
    re.compile(r"(?:^|[-_:\s])x(?P<count>[1-9]\d?)(?:$|[-_:\s])", re.IGNORECASE),
    re.compile(
        r"(?:^|[-_\s])(?P<count>[1-9]\d?)-mi\d{3}",
        re.IGNORECASE,
    ),
)

_AMD_KEYWORDS = (
    "amd",
    "instinct",
    "rocm",
    "mi300",
    "mi325",
    "mi350",
    "mi355",
    "mi250",
    "mi210",
    "mi100",
    "radeon",
    "w7900",
    "7900 xtx",
    "gfx942",
    "gfx950",
)

_KNOWN_VRAM_BY_MODEL: dict[str, int] = {
    "MI355X": 288,
    "MI350X": 288,
    "MI325X": 256,
    "MI300X": 192,
    "MI300A": 128,
    "MI250X": 128,
    "MI250": 128,
    "MI210": 64,
    "MI100": 32,
    "Radeon PRO W7900": 48,
    "RX 7900 XTX": 24,
}


@dataclass(frozen=True, slots=True)
class FailureGuidance:
    """Machine-readable recovery guidance for CLI/SDK failures."""

    error_code: str
    retryable: bool
    safe_to_provision: bool
    next_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GuidedError(Exception):
    """Mixin attaching structured FailureGuidance to standard exceptions."""

    guidance: FailureGuidance

    def __init__(self, message: str, *, guidance: FailureGuidance) -> None:
        super().__init__(message)
        self.guidance = guidance


class LeaseValueError(GuidedError, ValueError):
    """Validation or preflight error with structured guidance."""


class LeaseRuntimeError(GuidedError, RuntimeError):
    """Lifecycle, concurrency, or teardown error with structured guidance."""


class LeaseTimeoutError(GuidedError, TimeoutError):
    """Provisioning, SSH, or teardown confirmation timeout with guidance."""


class LeaseState(StrEnum):
    """Lifecycle states of a managed cloud GPU lease."""

    PREFLIGHT = "preflight"
    PROVISIONING = "provisioning"
    WAITING_ACTIVE = "waiting_active"
    PROBING = "probing"
    READY = "ready"
    RUNNING = "running"
    HARVESTING = "harvesting"
    DESTROYING = "destroying"
    DESTROYED = "destroyed"
    DESTROY_FAILED = "destroy_failed"
    FAILED = "failed"


class TeardownStatus(StrEnum):
    """Compact teardown classification for active and archived leases."""

    CLEAN = "clean"
    ACTIVE = "active"
    EXPIRED_ACTIVE = "expired_active"
    STALE_LOCAL = "stale_local"
    DESTROYING = "destroying"
    DESTROY_FAILED = "destroy_failed"
    CLEANUP_NEEDED = "cleanup_needed"
    DESTROYED_CONFIRMED = "destroyed_confirmed"
    FAILED_NO_INSTANCE = "failed_no_instance"
    ORPHAN_STILL_LIVE = "orphan_still_live"
    NOT_FOUND = "not_found"


class ConnectivityVerdict(StrEnum):
    """Classification of remote SSH vs HTTP port reachability."""

    SSH_READY = "ssh_ready"
    SSH_BANNER_BLOCKED_HTTP_OPEN = "ssh_banner_blocked_http_open"
    HTTP_ONLY = "http_only"
    UNREACHABLE = "unreachable"


class ArtifactItemStatus(StrEnum):
    """Per-artifact outcome during pre-destroy harvest or salvage."""

    PRESENT = "present"
    EMPTY = "empty"
    MISSING = "missing"
    PULL_FAILED = "pull_failed"
    UNREACHABLE = "unreachable"


class ArtifactAuditStatus(StrEnum):
    """Aggregate completeness status of declared task artifacts."""

    NOT_REQUESTED = "not_requested"
    COMPLETE = "complete"
    PARTIAL = "partial"
    VERIFY_FAILED = "verify_failed"
    NONE_SALVAGED = "none_salvaged"


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(UTC)


def format_utc(dt: datetime) -> str:
    """Format a datetime as an ISO-8601 UTC string."""
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def parse_utc(raw: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string."""
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def sanitize_tag_segment(raw: str) -> str:
    """Normalize arbitrary text to a valid tag segment."""
    lowered = raw.strip().lower()
    cleaned = re.sub(r"[^a-z0-9:_-]+", "-", lowered)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        return "default"
    return cleaned[:100].rstrip("-") or "default"


def sanitize_hostname_segment(raw: str, *, max_len: int = 20) -> str:
    """Normalize arbitrary text to an RFC-1123 DNS hostname label segment."""
    lowered = raw.strip().lower()
    cleaned = re.sub(r"[^a-z0-9-]+", "-", lowered)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        return "default"
    return cleaned[:max_len].rstrip("-") or "default"


def project_tag_matches(candidate_tag: str | None, project_filter: str) -> bool:
    """Match an instance project tag against full or hostname-truncated names."""
    if not candidate_tag:
        return False
    norm_filter = sanitize_tag_segment(project_filter)
    return candidate_tag == norm_filter or candidate_tag == sanitize_hostname_segment(
        norm_filter, max_len=20
    )


def default_remote_dir_for_user(ssh_user: str) -> str:
    """Return a writable default remote working directory for `ssh_user`."""
    cleaned = ssh_user.strip() or "root"
    if cleaned == "root":
        return "/root/lease_job"
    return f"/home/{cleaned}/lease_job"


def normalize_gpu_model(*candidates: str | None) -> str | None:
    """Extract a canonical AMD GPU model label (e.g. MI300X) when recognized."""
    joined = " ".join(c for c in candidates if c).strip()
    if not joined:
        return None
    for pattern, canonical in _AMD_MODEL_PATTERNS:
        if pattern.search(joined):
            return canonical
    for candidate in candidates:
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def is_amd_gpu_text(*candidates: str | None) -> bool:
    """Return True when any text snippet indicates an AMD GPU / Instinct SKU."""
    joined = " ".join(c for c in candidates if c).lower()
    return any(kw in joined for kw in _AMD_KEYWORDS)


def infer_gpu_count(*candidates: str | None, explicit: int | None = None) -> int | None:
    """Infer GPU count from explicit API metadata or standard size slug patterns."""
    if explicit is not None and explicit > 0:
        return explicit
    joined = " ".join(c for c in candidates if c)
    for pattern in _GPU_COUNT_PATTERNS:
        match = pattern.search(joined)
        if match:
            count = int(match.group("count"))
            if 1 <= count <= 64:
                return count
    return None


def infer_vram_per_gpu_gib(
    gpu_model: str | None,
    *,
    explicit_per_gpu: int | None = None,
    explicit_total: int | None = None,
    gpu_count: int | None = None,
) -> int | None:
    """Resolve per-GPU VRAM in GiB from API metadata or known AMD specs."""
    if explicit_per_gpu is not None and explicit_per_gpu > 0:
        return explicit_per_gpu
    if (
        explicit_total is not None
        and explicit_total > 0
        and gpu_count
        and gpu_count > 0
    ):
        if explicit_total % gpu_count == 0:
            return explicit_total // gpu_count
        return explicit_total
    if gpu_model and gpu_model in _KNOWN_VRAM_BY_MODEL:
        return _KNOWN_VRAM_BY_MODEL[gpu_model]
    return None


@dataclass(frozen=True, slots=True)
class ProviderCapability:
    """Static capability and verification metadata for a cloud GPU provider."""

    name: str
    display_name: str
    api_base_url: str
    provision_mode: str  # "vm" | "container_pod" | "bare_metal"
    verification_tier: str  # "live_verified" | "spec_implemented"
    known_gpu_models: tuple[str, ...]
    supports_single_gpu: bool
    supports_multi_gpu: bool
    supports_cloud_init: bool
    supports_alt_ssh_port: bool
    supports_tags: bool
    default_ssh_user: str
    auth_env_vars: tuple[str, ...]
    extra_config_env_vars: tuple[str, ...]
    billing_note: str
    default_region: str
    default_size: str
    default_image: str
    minimum_billable_minutes: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["known_gpu_models"] = list(self.known_gpu_models)
        data["auth_env_vars"] = list(self.auth_env_vars)
        data["extra_config_env_vars"] = list(self.extra_config_env_vars)
        return data


@dataclass(frozen=True, slots=True)
class AccountInfo:
    """Normalized cloud account summary."""

    instance_limit: int
    status: str
    email_verified: bool
    team: bool
    provider: str = DEFAULT_PROVIDER

    @classmethod
    def from_api(
        cls, payload: Mapping[str, Any], *, provider: str = DEFAULT_PROVIDER
    ) -> AccountInfo:
        account = payload.get("account", payload)
        limit_raw = account.get("instance_limit", account.get("droplet_limit", 0))
        return cls(
            instance_limit=int(limit_raw),
            status=str(account.get("status", "")),
            email_verified=bool(account.get("email_verified", False)),
            team=bool(account.get("team")),
            provider=provider,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BalanceInfo:
    """Normalized account balance / usage summary."""

    month_to_date_balance: str
    account_balance: str
    month_to_date_usage: str
    balance_due: str
    generated_at: str | None = None

    @classmethod
    def from_api(cls, payload: Mapping[str, Any]) -> BalanceInfo:
        return cls(
            month_to_date_balance=str(payload.get("month_to_date_balance", "")),
            account_balance=str(payload.get("account_balance", "")),
            month_to_date_usage=str(payload.get("month_to_date_usage", "")),
            balance_due=str(payload.get("balance_due", "")),
            generated_at=(
                str(payload["generated_at"])
                if payload.get("generated_at") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GPUSize:
    """Normalized GPU instance / plan entry from a provider catalog."""

    slug: str
    vcpus: int
    memory_mb: int
    disk_gb: int
    price_hourly: float
    regions: tuple[str, ...]
    available: bool
    description: str
    gpu_count: int | None = None
    gpu_vram_gib: int | None = None
    gpu_model: str | None = None
    provider: str = DEFAULT_PROVIDER
    raw_spec_json: str | None = None

    @property
    def is_gpu(self) -> bool:
        if self.gpu_count is not None and self.gpu_count > 0:
            return True
        haystack = f"{self.slug} {self.description} {self.gpu_model or ''}".lower()
        return "gpu" in haystack or is_amd_gpu_text(haystack)

    @property
    def is_amd_gpu(self) -> bool:
        return is_amd_gpu_text(self.gpu_model, self.slug, self.description)

    @property
    def normalized_gpu_model(self) -> str | None:
        return normalize_gpu_model(self.gpu_model, self.slug, self.description)

    @property
    def effective_gpu_count(self) -> int | None:
        return infer_gpu_count(self.slug, self.description, explicit=self.gpu_count)

    @property
    def topology(self) -> str:
        count = self.effective_gpu_count
        if count is None:
            return "unknown"
        return "single" if count == 1 else "multi"

    @property
    def price_per_gpu_hourly(self) -> float | None:
        count = self.effective_gpu_count
        if not count or self.price_hourly <= 0:
            return None
        return round(self.price_hourly / count, 4)

    def available_in(self, region: str) -> bool:
        return self.available and region in self.regions

    @classmethod
    def from_api(
        cls, data: Mapping[str, Any], *, provider: str = DEFAULT_PROVIDER
    ) -> GPUSize:
        gpu_info = data.get("gpu_info") or {}
        vram = gpu_info.get("vram") or {}
        slug = str(data.get("slug", ""))
        desc = str(data.get("description", ""))
        raw_model = (
            str(gpu_info["model"]) if gpu_info.get("model") is not None else None
        )
        raw_count = (
            int(gpu_info["count"]) if gpu_info.get("count") is not None else None
        )
        raw_vram = int(vram["amount"]) if vram.get("amount") is not None else None
        return cls(
            slug=slug,
            vcpus=int(data.get("vcpus", 0)),
            memory_mb=int(data.get("memory", 0)),
            disk_gb=int(data.get("disk", 0)),
            price_hourly=float(data.get("price_hourly", 0.0)),
            regions=tuple(str(r) for r in (data.get("regions") or ())),
            available=bool(data.get("available", False)),
            description=desc,
            gpu_count=infer_gpu_count(slug, desc, explicit=raw_count),
            gpu_vram_gib=raw_vram,
            gpu_model=normalize_gpu_model(raw_model, slug, desc),
            provider=provider,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("raw_spec_json", None)
        data["regions"] = list(self.regions)
        data["topology"] = self.topology
        data["price_per_gpu_hourly"] = self.price_per_gpu_hourly
        return data


@dataclass(frozen=True, slots=True)
class GPUOffer:
    """Unified real-time cross-provider GPU offer returned by CatalogService."""

    provider: str
    verification_tier: str
    provision_mode: str
    size_slug: str
    gpu_model: str
    gpu_count: int
    topology: str  # "single" | "multi"
    gpu_vram_gib_per_gpu: int | None
    gpu_vram_gib_total: int | None
    price_hourly: float | None
    price_per_gpu_hourly: float | None
    available: bool
    regions: tuple[str, ...]
    vcpus: int
    memory_gib: float
    disk_gb: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["regions"] = list(self.regions)
        return data


@dataclass(frozen=True, slots=True)
class RegionInfo:
    """Datacenter region entry from a provider catalog."""

    slug: str
    name: str
    available: bool
    sizes: tuple[str, ...]
    features: tuple[str, ...]

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> RegionInfo:
        return cls(
            slug=str(data.get("slug", "")),
            name=str(data.get("name", "")),
            available=bool(data.get("available", False)),
            sizes=tuple(str(s) for s in (data.get("sizes") or ())),
            features=tuple(str(f) for f in (data.get("features") or ())),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sizes"] = list(self.sizes)
        data["features"] = list(self.features)
        return data


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """OS, application, or container image entry."""

    id: int | str
    slug: str | None
    name: str
    distribution: str
    image_type: str
    regions: tuple[str, ...]
    status: str
    public: bool

    def available_in(self, region: str) -> bool:
        if self.status != "available":
            return False
        if not self.regions:
            return True
        return region in self.regions

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> ImageInfo:
        raw_id = data["id"]
        parsed_id: int | str = (
            int(raw_id)
            if isinstance(raw_id, int) or str(raw_id).isdigit()
            else str(raw_id)
        )
        slug_val = data.get("slug")
        return cls(
            id=parsed_id,
            slug=str(slug_val) if slug_val is not None else None,
            name=str(data.get("name", "")),
            distribution=str(data.get("distribution", "")),
            image_type=str(data.get("type", "")),
            regions=tuple(str(r) for r in (data.get("regions") or ())),
            status=str(data.get("status", "")),
            public=bool(data.get("public", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["regions"] = list(self.regions)
        return data


@dataclass(frozen=True, slots=True)
class SSHKeyInfo:
    """Registered SSH public key in a provider account."""

    id: int | str
    name: str
    fingerprint: str
    public_key: str | None = None

    @classmethod
    def from_api(cls, data: Mapping[str, Any]) -> SSHKeyInfo:
        raw_id = data["id"]
        parsed_id: int | str = (
            int(raw_id)
            if isinstance(raw_id, int) or str(raw_id).isdigit()
            else str(raw_id)
        )
        pub = data.get("public_key")
        return cls(
            id=parsed_id,
            name=str(data.get("name", "")),
            fingerprint=str(data.get("fingerprint", "")).lower(),
            public_key=str(pub) if pub is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_lease_name_tags(name: str) -> tuple[str | None, str | None]:
    """Extract (project, run_id) from deterministic `lease-<proj>-<run_id>` names."""
    match = _LEASE_NAME_RE.match(name.strip())
    if not match:
        return None, None
    raw_run = match.group("run_id")
    # Reconstruct canonical uppercase timestamp segment (`YYYYMMDDTHHMMSSZ-hex`).
    parts = raw_run.split("-", 1)
    norm_run = f"{parts[0].upper()}-{parts[1].lower()}" if len(parts) == 2 else raw_run
    return match.group("project").lower(), norm_run


@dataclass(frozen=True, slots=True)
class InstanceInfo:
    """Normalized cloud GPU instance state returned by a provider backend."""

    id: int | str
    name: str
    status: str
    size_slug: str
    region_slug: str | None
    image_slug: str | None
    public_ipv4: str | None
    private_ipv4: str | None
    tags: tuple[str, ...]
    created_at: str | None
    provider: str = DEFAULT_PROVIDER
    ssh_port: int | None = None
    ssh_user: str = "root"

    @property
    def is_managed(self) -> bool:
        if MANAGED_BY_TAG in self.tags:
            return True
        proj, run_id = parse_lease_name_tags(self.name)
        return proj is not None and run_id is not None

    @property
    def project_tag(self) -> str | None:
        for tag in self.tags:
            if tag.startswith(PROJECT_TAG_PREFIX):
                return tag.removeprefix(PROJECT_TAG_PREFIX)
        proj, _ = parse_lease_name_tags(self.name)
        return proj

    @property
    def run_tag(self) -> str | None:
        for tag in self.tags:
            if tag.startswith(RUN_TAG_PREFIX):
                return tag.removeprefix(RUN_TAG_PREFIX)
        _, run_id = parse_lease_name_tags(self.name)
        return run_id

    @classmethod
    def from_api(
        cls, data: Mapping[str, Any], *, provider: str = DEFAULT_PROVIDER
    ) -> InstanceInfo:
        v4_nets = (data.get("networks") or {}).get("v4") or ()
        public_ip: str | None = None
        private_ip: str | None = None
        for net in v4_nets:
            net_type = net.get("type")
            ip_addr = net.get("ip_address")
            if net_type == "public" and public_ip is None and ip_addr:
                public_ip = str(ip_addr)
            elif net_type == "private" and private_ip is None and ip_addr:
                private_ip = str(ip_addr)
        region_obj = data.get("region") or {}
        image_obj = data.get("image") or {}
        raw_id = data["id"]
        parsed_id: int | str = (
            int(raw_id)
            if isinstance(raw_id, int) or str(raw_id).isdigit()
            else str(raw_id)
        )
        return cls(
            id=parsed_id,
            name=str(data.get("name", "")),
            status=str(data.get("status", "")),
            size_slug=str(data.get("size_slug", "")),
            region_slug=(str(region_obj["slug"]) if region_obj.get("slug") else None),
            image_slug=(str(image_obj["slug"]) if image_obj.get("slug") else None),
            public_ipv4=public_ip,
            private_ipv4=private_ip,
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            created_at=(str(data["created_at"]) if data.get("created_at") else None),
            provider=provider,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        return data


@dataclass(frozen=True, slots=True)
class ConnectivityReport:
    """Result of pre-SSH connectivity probing."""

    host: str
    ssh_port: int
    http_port: int
    proxy: str | None
    verdict: ConnectivityVerdict
    ssh_tcp_connected: bool
    ssh_banner_received: bool
    http_reachable: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["verdict"] = self.verdict.value
        return data


@dataclass(frozen=True, slots=True)
class ExpectedArtifact:
    """Declared remote output artifact expected from a leased GPU task."""

    remote_path: str
    local_relpath: str
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExpectedArtifact:
        return cls(
            remote_path=str(data["remote_path"]),
            local_relpath=str(data["local_relpath"]),
            required=bool(data.get("required", True)),
        )


@dataclass(frozen=True, slots=True)
class ArtifactAuditEntry:
    """Per-artifact verification and salvage record."""

    remote_path: str
    local_path: str
    required: bool
    status: ArtifactItemStatus
    kind: str | None = None
    size_bytes: int | None = None
    file_count: int | None = None
    sha256: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactAuditEntry:
        size_raw = data.get("size_bytes")
        count_raw = data.get("file_count")
        return cls(
            remote_path=str(data["remote_path"]),
            local_path=str(data["local_path"]),
            required=bool(data.get("required", True)),
            status=ArtifactItemStatus(str(data["status"])),
            kind=str(data["kind"]) if data.get("kind") is not None else None,
            size_bytes=int(size_raw) if size_raw is not None else None,
            file_count=int(count_raw) if count_raw is not None else None,
            sha256=str(data["sha256"]) if data.get("sha256") is not None else None,
            error=str(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ArtifactAuditReport:
    """Structured completeness report across all declared task artifacts."""

    status: ArtifactAuditStatus
    harvested_at: str
    salvage_mode: bool
    items: tuple[ArtifactAuditEntry, ...]
    disclosure: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "harvested_at": self.harvested_at,
            "salvage_mode": self.salvage_mode,
            "items": [item.to_dict() for item in self.items],
            "disclosure": self.disclosure,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactAuditReport:
        raw_items = data.get("items") or ()
        return cls(
            status=ArtifactAuditStatus(str(data["status"])),
            harvested_at=str(data["harvested_at"]),
            salvage_mode=bool(data.get("salvage_mode", False)),
            items=tuple(ArtifactAuditEntry.from_dict(x) for x in raw_items),
            disclosure=str(data.get("disclosure", "")),
        )


def _parse_optional_id(raw: Any) -> int | str | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    return int(text) if text.isdigit() else text


@dataclass(frozen=True, slots=True)
class LeaseRecord:
    """Persisted local state of a cloud GPU lease."""

    run_id: str
    project: str
    state: LeaseState
    created_at: str
    ttl_minutes: int
    ttl_deadline: str
    region: str
    size: str
    image: str
    instance_name: str
    tags: tuple[str, ...]
    instance_id: int | str | None = None
    public_ip: str | None = None
    ssh_port: int = 22
    alt_ssh_port: int | None = 2222
    ssh_key_id: int | str | None = None
    ssh_key_path: str | None = None
    task_summary: str | None = None
    artifact_dir: str | None = None
    remote_dir: str = "/root/lease_job"
    expected_artifacts: tuple[ExpectedArtifact, ...] = ()
    artifact_audit: ArtifactAuditReport | None = None
    destroyed_at: str | None = None
    last_error: str | None = None
    updated_at: str | None = None
    in_container: str | None = None
    provider: str = DEFAULT_PROVIDER
    ssh_user: str = "root"
    price_hourly: float | None = None
    billable_minutes: int | None = None
    max_estimated_cost_usd: float | None = None
    account_scope: str | None = field(default=None, repr=False)

    def is_expired(self, now: datetime | None = None) -> bool:
        current = now or utc_now()
        return current >= parse_utc(self.ttl_deadline)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("account_scope")  # Only the active store needs the credential binding.
        data["state"] = self.state.value
        data["tags"] = list(self.tags)
        data["expected_artifacts"] = [
            item.to_dict() for item in self.expected_artifacts
        ]
        data["artifact_audit"] = (
            self.artifact_audit.to_dict() if self.artifact_audit is not None else None
        )
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseRecord:
        inst_id_raw = data.get("instance_id")
        alt_port_raw = data.get("alt_ssh_port")
        raw_expected = data.get("expected_artifacts") or ()
        raw_audit = data.get("artifact_audit")
        ssh_user = str(data.get("ssh_user") or "root")
        price_raw = data.get("price_hourly")
        billable_raw = data.get("billable_minutes")
        est_cost_raw = data.get("max_estimated_cost_usd")
        return cls(
            run_id=str(data["run_id"]),
            project=str(data["project"]),
            state=LeaseState(str(data["state"])),
            created_at=str(data["created_at"]),
            ttl_minutes=int(data["ttl_minutes"]),
            ttl_deadline=str(data["ttl_deadline"]),
            region=str(data["region"]),
            size=str(data["size"]),
            image=str(data["image"]),
            instance_name=str(data.get("instance_name") or ""),
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            instance_id=_parse_optional_id(inst_id_raw),
            public_ip=(
                str(data["public_ip"]) if data.get("public_ip") is not None else None
            ),
            ssh_port=int(data.get("ssh_port", 22)),
            alt_ssh_port=int(alt_port_raw) if alt_port_raw is not None else None,
            ssh_key_id=_parse_optional_id(data.get("ssh_key_id")),
            ssh_key_path=(
                str(data["ssh_key_path"])
                if data.get("ssh_key_path") is not None
                else None
            ),
            task_summary=(
                str(data["task_summary"])
                if data.get("task_summary") is not None
                else None
            ),
            artifact_dir=(
                str(data["artifact_dir"])
                if data.get("artifact_dir") is not None
                else None
            ),
            remote_dir=str(
                data.get("remote_dir") or default_remote_dir_for_user(ssh_user)
            ),
            expected_artifacts=tuple(
                ExpectedArtifact.from_dict(item) for item in raw_expected
            ),
            artifact_audit=(
                ArtifactAuditReport.from_dict(raw_audit)
                if isinstance(raw_audit, Mapping)
                else None
            ),
            destroyed_at=(
                str(data["destroyed_at"])
                if data.get("destroyed_at") is not None
                else None
            ),
            last_error=(
                str(data["last_error"]) if data.get("last_error") is not None else None
            ),
            updated_at=(
                str(data["updated_at"]) if data.get("updated_at") is not None else None
            ),
            in_container=(
                str(data["in_container"])
                if data.get("in_container") is not None
                else None
            ),
            provider=str(data.get("provider") or DEFAULT_PROVIDER),
            ssh_user=ssh_user,
            price_hourly=(float(price_raw) if price_raw is not None else None),
            billable_minutes=(int(billable_raw) if billable_raw is not None else None),
            max_estimated_cost_usd=(
                float(est_cost_raw) if est_cost_raw is not None else None
            ),
            account_scope=data.get("account_scope"),
        )


@dataclass(frozen=True, slots=True)
class RemoteRunResult:
    """Outcome of a bounded remote SSH command execution."""

    command: str
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    """Cross-check between local active leases and live cloud instances."""

    checked_at: str
    project_filter: str | None
    active_leases: tuple[LeaseRecord, ...]
    expired_run_ids: tuple[str, ...]
    stale_local_run_ids: tuple[str, ...]
    cloud_instances: tuple[InstanceInfo, ...]
    orphan_cloud_instance_ids: tuple[int | str, ...]
    unmanaged_cloud_instance_ids: tuple[int | str, ...]
    total_cloud_instances: int
    provider: str = DEFAULT_PROVIDER
    run_id_filter: str | None = None
    archived_leases: tuple[LeaseRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "checked_at": self.checked_at,
            "project_filter": self.project_filter,
            "active_leases": [lease.to_dict() for lease in self.active_leases],
            "expired_run_ids": list(self.expired_run_ids),
            "stale_local_run_ids": list(self.stale_local_run_ids),
            "cloud_instances": [d.to_dict() for d in self.cloud_instances],
            "orphan_cloud_instance_ids": list(self.orphan_cloud_instance_ids),
            "unmanaged_cloud_instance_ids": list(self.unmanaged_cloud_instance_ids),
            "total_cloud_instances": self.total_cloud_instances,
        }
        if self.run_id_filter is not None:
            payload["run_id_filter"] = self.run_id_filter
        if self.archived_leases:
            payload["archived_leases"] = [
                lease.to_dict() for lease in self.archived_leases
            ]
        return payload

    def to_compact_dict(self) -> dict[str, Any]:
        """Return a token-efficient resume summary for context-loss recovery."""
        checked_dt = parse_utc(self.checked_at)
        cloud_by_id = {str(d.id): d for d in self.cloud_instances}
        cloud_runs = {d.run_tag for d in self.cloud_instances if d.run_tag}
        stale_set = set(self.stale_local_run_ids)

        def _summarize_lease(lease: LeaseRecord, *, archived: bool) -> dict[str, Any]:
            live = (
                cloud_by_id.get(str(lease.instance_id))
                if lease.instance_id is not None
                else None
            )
            live_on_cloud = live is not None or lease.run_id in cloud_runs
            remaining_s = int(
                (parse_utc(lease.ttl_deadline) - checked_dt).total_seconds()
            )
            expired = remaining_s <= 0

            audit = lease.artifact_audit
            if audit is not None:
                art_status = audit.status.value
                art_present = sum(
                    1
                    for item in audit.items
                    if item.status == ArtifactItemStatus.PRESENT
                )
                art_missing_req = [
                    item.local_path
                    for item in audit.items
                    if item.required and item.status != ArtifactItemStatus.PRESENT
                ]
            else:
                art_status = "pending" if lease.expected_artifacts else "not_requested"
                art_present = 0
                art_missing_req = []

            if archived and lease.state in {LeaseState.DESTROYED, LeaseState.FAILED}:
                if live_on_cloud:
                    teardown_status = TeardownStatus.ORPHAN_STILL_LIVE
                    teardown_confirmed = False
                elif lease.state == LeaseState.FAILED:
                    teardown_status = TeardownStatus.FAILED_NO_INSTANCE
                    teardown_confirmed = True
                else:
                    teardown_status = TeardownStatus.DESTROYED_CONFIRMED
                    teardown_confirmed = True
            elif lease.run_id in stale_set:
                teardown_status = TeardownStatus.STALE_LOCAL
                teardown_confirmed = False
            elif lease.state == LeaseState.DESTROY_FAILED:
                teardown_status = TeardownStatus.DESTROY_FAILED
                teardown_confirmed = False
            elif lease.state == LeaseState.DESTROYING:
                teardown_status = TeardownStatus.DESTROYING
                teardown_confirmed = False
            elif lease.state == LeaseState.FAILED:
                teardown_status = TeardownStatus.CLEANUP_NEEDED
                teardown_confirmed = False
            elif expired:
                teardown_status = TeardownStatus.EXPIRED_ACTIVE
                teardown_confirmed = False
            else:
                teardown_status = TeardownStatus.ACTIVE
                teardown_confirmed = False

            entry: dict[str, Any] = {
                "run_id": lease.run_id,
                "project": lease.project,
                "provider": lease.provider,
                "state": lease.state.value,
                "instance_id": lease.instance_id,
                "size": lease.size,
                "region": lease.region,
                "image": lease.image,
                "ttl_minutes": lease.ttl_minutes,
                "ttl_deadline": lease.ttl_deadline,
                "remaining_ttl_seconds": (
                    None if archived and teardown_confirmed else remaining_s
                ),
                "expired": False if archived and teardown_confirmed else expired,
                "artifact_status": art_status,
                "artifacts_expected": len(lease.expected_artifacts),
                "artifacts_present": art_present,
                "artifacts_missing_required": art_missing_req,
                "teardown_status": teardown_status.value,
                "teardown_confirmed": teardown_confirmed,
                "archived": archived,
            }
            if not (archived and teardown_confirmed):
                # VMs may use a probed alternate port. RunPod requires a live mapping.
                port = live.ssh_port if live else None
                if live and port is None and lease.provider != "runpod":
                    port = lease.ssh_port
                entry.update(
                    {
                        "cloud_status": live.status if live else None,
                        "public_ip": live.public_ipv4 if live else None,
                        "ssh_user": lease.ssh_user,
                        "ssh_port": port,
                        "in_container": lease.in_container,
                        "remote_dir": lease.remote_dir,
                        "artifact_dir": lease.artifact_dir,
                    }
                )
            if lease.price_hourly is not None:
                entry["price_hourly"] = lease.price_hourly
            if lease.max_estimated_cost_usd is not None:
                entry["max_estimated_cost_usd"] = lease.max_estimated_cost_usd
            if lease.destroyed_at is not None:
                entry["destroyed_at"] = lease.destroyed_at
            if lease.last_error is not None:
                entry["last_error"] = lease.last_error
            return entry

        lease_summaries = [
            _summarize_lease(lease, archived=False) for lease in self.active_leases
        ] + [_summarize_lease(lease, archived=True) for lease in self.archived_leases]

        archived_live = any(
            item["archived"] and not item["teardown_confirmed"]
            for item in lease_summaries
        )
        active_states = {lease.state for lease in self.active_leases}
        if LeaseState.DESTROY_FAILED in active_states:
            overall_status = TeardownStatus.DESTROY_FAILED
            next_action = (
                "Retry targeted 'amd-gpu-lease destroy <run_id> --provider "
                f"{self.provider} --json' for failed teardown lease(s) or terminate "
                "in the provider console."
            )
        elif LeaseState.DESTROYING in active_states:
            overall_status = TeardownStatus.DESTROYING
            next_action = (
                "Deletion is in progress. Verify completion with "
                f"'amd-gpu-lease status --provider {self.provider} --compact --json' "
                "before provisioning again."
            )
        elif (
            archived_live
            or LeaseState.FAILED in active_states
            or self.expired_run_ids
            or self.stale_local_run_ids
            or self.orphan_cloud_instance_ids
        ):
            overall_status = TeardownStatus.CLEANUP_NEEDED
            # Unlike status, reap defaults to the current working directory.
            project = self.project_filter
            if not project:
                projects = {lease["project"] for lease in lease_summaries}
                orphan_ids = set(self.orphan_cloud_instance_ids)
                projects.update(
                    d.project_tag for d in self.cloud_instances if d.id in orphan_ids
                )
                if len(projects) == 1:
                    project = projects.pop()
            if project:
                next_action = (
                    f"Preview cleanup targets with 'amd-gpu-lease reap --provider "
                    f"{self.provider} --project {sanitize_tag_segment(project)} "
                    "--dry-run --json' before deleting."
                )
            else:
                next_action = (
                    f"Check project tags with 'amd-gpu-lease status --provider "
                    f"{self.provider} --json' and preview each project's cleanup "
                    "separately with reap --project <project> --dry-run --json."
                )
        elif self.active_leases:
            overall_status = TeardownStatus.ACTIVE
            first = self.active_leases[0]
            current = lease_summaries[0]
            if (
                first.state == LeaseState.READY
                and current["cloud_status"] == "active"
                and first.public_ip
                and current["public_ip"] == first.public_ip
                and current["ssh_port"] == first.ssh_port
                and 0 < first.ssh_port <= 65535
            ):
                next_action = (
                    f"Resume work on {first.run_id} or destroy when finished with "
                    f"'amd-gpu-lease destroy {first.run_id} --provider "
                    f"{self.provider} --json'."
                )
            else:
                next_action = (
                    f"Check {first.run_id} ({first.state.value}) with "
                    f"'amd-gpu-lease status --provider {self.provider} "
                    f"--run-id {first.run_id} --compact --json' before taking action."
                )
        elif self.run_id_filter is not None and self.archived_leases:
            if any(x.state == LeaseState.DESTROYED for x in self.archived_leases):
                overall_status = TeardownStatus.DESTROYED_CONFIRMED
                next_action = (
                    f"Teardown is confirmed for {self.run_id_filter}; no active cloud "
                    "instance remains."
                )
            else:
                overall_status = TeardownStatus.FAILED_NO_INSTANCE
                next_action = (
                    f"Run {self.run_id_filter} failed before leaving a live cloud "
                    "instance; inspect last_error before re-previewing."
                )
        elif self.run_id_filter is not None:
            overall_status = TeardownStatus.NOT_FOUND
            next_action = (
                f"No active or archived lease matches {self.run_id_filter} on "
                f"{self.provider}; verify the run_id or run 'amd-gpu-lease status "
                f"--provider {self.provider} --json'."
            )
        else:
            overall_status = TeardownStatus.CLEAN
            next_action = "No active or leaked managed leases on this provider."

        confirmed = overall_status in {
            TeardownStatus.CLEAN,
            TeardownStatus.DESTROYED_CONFIRMED,
            TeardownStatus.FAILED_NO_INSTANCE,
        }
        return {
            "provider": self.provider,
            "checked_at": self.checked_at,
            "project_filter": self.project_filter,
            "run_id_filter": self.run_id_filter,
            "teardown_status": overall_status.value,
            "teardown_confirmed": confirmed,
            "counts": {
                "active_leases": len(self.active_leases),
                "expired": len(self.expired_run_ids),
                "stale_local": len(self.stale_local_run_ids),
                "orphans": len(self.orphan_cloud_instance_ids),
                "unmanaged": len(self.unmanaged_cloud_instance_ids),
                "total_cloud": self.total_cloud_instances,
            },
            "leases": lease_summaries,
            "orphan_cloud_instance_ids": list(self.orphan_cloud_instance_ids),
            "next_action": next_action,
        }
