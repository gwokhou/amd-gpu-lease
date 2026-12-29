# SPDX-License-Identifier: Apache-2.0

"""Fail-closed multi-provider AMD GPU lease library, catalog service, and CLI."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("amd-gpu-lease")
except PackageNotFoundError:
    __version__ = "0.4.0"

from amd_gpu_lease.artifacts import parse_expect_spec
from amd_gpu_lease.catalog_service import (
    CatalogQueryResult,
    CatalogService,
    OfferQuery,
    ProviderQueryStatus,
    make_catalog_http_server,
)
from amd_gpu_lease.config import (
    ConfigError,
    LeaseConfig,
    inspect_token_source,
    load_config,
    load_token,
    try_load_token,
    upsert_credentials_env,
)
from amd_gpu_lease.http_client import (
    HTTPTransport,
    JSONRestClient,
    ProviderAPIError,
    ProviderAuthError,
    ProviderNotFoundError,
    UrllibTransport,
)
from amd_gpu_lease.models import (
    DEFAULT_API_BASE_URL,
    DEFAULT_IMAGE,
    DEFAULT_PROVIDER,
    DEFAULT_REGION,
    DEFAULT_SIZE,
    MANAGED_BY_TAG,
    AccountInfo,
    ArtifactAuditEntry,
    ArtifactAuditReport,
    ArtifactAuditStatus,
    ArtifactItemStatus,
    BalanceInfo,
    ConnectivityReport,
    ConnectivityVerdict,
    ExpectedArtifact,
    FailureGuidance,
    GPUOffer,
    GPUSize,
    GuidedError,
    ImageInfo,
    InstanceInfo,
    LeaseRecord,
    LeaseRuntimeError,
    LeaseState,
    LeaseTimeoutError,
    LeaseValueError,
    ProviderCapability,
    ReconcileReport,
    RegionInfo,
    RemoteRunResult,
    SSHKeyInfo,
    TeardownStatus,
    default_remote_dir_for_user,
    infer_gpu_count,
    is_amd_gpu_text,
    normalize_gpu_model,
    sanitize_hostname_segment,
    sanitize_tag_segment,
)
from amd_gpu_lease.providers import (
    PROVIDER_CAPABILITIES,
    PROVIDER_TOKEN_GUIDES,
    ProviderBackend,
    build_provider_client,
    get_provider_capability,
    list_provider_names,
)
from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
from amd_gpu_lease.providers.hotaisle import HotAisleProvider
from amd_gpu_lease.providers.runpod import RunPodProvider
from amd_gpu_lease.providers.vultr import VultrProvider
from amd_gpu_lease.runtime import load_manager
from amd_gpu_lease.state_machine import (
    UNSET,
    LeaseManager,
    ProvisionSpec,
    RunJobSpec,
    RunOutcome,
    classify_failure,
)
from amd_gpu_lease.store import LeaseStore

__all__ = [
    "__version__",
    "AccountInfo",
    "ArtifactAuditEntry",
    "ArtifactAuditReport",
    "ArtifactAuditStatus",
    "ArtifactItemStatus",
    "BalanceInfo",
    "CatalogQueryResult",
    "CatalogService",
    "ConfigError",
    "ConnectivityReport",
    "ConnectivityVerdict",
    "DEFAULT_API_BASE_URL",
    "DEFAULT_IMAGE",
    "DEFAULT_PROVIDER",
    "DEFAULT_REGION",
    "DEFAULT_SIZE",
    "DigitalOceanV2Provider",
    "ExpectedArtifact",
    "FailureGuidance",
    "GPUOffer",
    "GPUSize",
    "GuidedError",
    "HTTPTransport",
    "HotAisleProvider",
    "ImageInfo",
    "InstanceInfo",
    "JSONRestClient",
    "LeaseConfig",
    "LeaseManager",
    "LeaseRecord",
    "LeaseRuntimeError",
    "LeaseState",
    "LeaseStore",
    "LeaseTimeoutError",
    "LeaseValueError",
    "MANAGED_BY_TAG",
    "OfferQuery",
    "PROVIDER_CAPABILITIES",
    "PROVIDER_TOKEN_GUIDES",
    "ProviderAPIError",
    "ProviderAuthError",
    "ProviderBackend",
    "ProviderCapability",
    "ProviderNotFoundError",
    "ProviderQueryStatus",
    "ProvisionSpec",
    "ReconcileReport",
    "RegionInfo",
    "RemoteRunResult",
    "RunJobSpec",
    "RunOutcome",
    "RunPodProvider",
    "SSHKeyInfo",
    "TeardownStatus",
    "UNSET",
    "UrllibTransport",
    "VultrProvider",
    "build_provider_client",
    "classify_failure",
    "default_remote_dir_for_user",
    "get_provider_capability",
    "infer_gpu_count",
    "inspect_token_source",
    "is_amd_gpu_text",
    "list_provider_names",
    "load_config",
    "load_manager",
    "load_token",
    "make_catalog_http_server",
    "normalize_gpu_model",
    "parse_expect_spec",
    "sanitize_hostname_segment",
    "sanitize_tag_segment",
    "try_load_token",
    "upsert_credentials_env",
]
