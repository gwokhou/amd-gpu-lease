# SPDX-License-Identifier: Apache-2.0

"""ProviderBackend protocol, static capability table, and provider factory."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from amd_gpu_lease.http_client import HTTPTransport
from amd_gpu_lease.models import (
    DEFAULT_API_BASE_URL,
    DEFAULT_IMAGE,
    DEFAULT_REGION,
    DEFAULT_SIZE,
    AccountInfo,
    BalanceInfo,
    GPUSize,
    ImageInfo,
    InstanceInfo,
    ProviderCapability,
    RegionInfo,
    SSHKeyInfo,
)

if TYPE_CHECKING:
    from amd_gpu_lease.config import LeaseConfig


class ProviderBackend(Protocol):
    """Unified control-plane interface implemented by every GPU cloud provider."""

    provider_name: str
    capability: ProviderCapability

    def lease_scope(self, run_id: str) -> str: ...

    def get_account(self) -> AccountInfo: ...

    def get_balance(self) -> BalanceInfo | None: ...

    def list_sizes(self) -> list[GPUSize]: ...

    def list_regions(self) -> list[RegionInfo]: ...

    def list_images(self, *, image_type: str | None = None) -> list[ImageInfo]: ...

    def list_ssh_keys(self) -> list[SSHKeyInfo]: ...

    def list_instances(self, *, tag_name: str | None = None) -> list[InstanceInfo]: ...

    def get_instance(self, instance_id: int | str) -> InstanceInfo: ...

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
    ) -> InstanceInfo: ...

    def delete_instance(self, instance_id: int | str) -> bool: ...


PROVIDER_CAPABILITIES: dict[str, ProviderCapability] = {
    "devcloud": ProviderCapability(
        name="devcloud",
        display_name="AMD Developer Cloud",
        api_base_url=DEFAULT_API_BASE_URL,
        provision_mode="vm",
        verification_tier="live_verified",
        known_gpu_models=("MI300X", "MI325X", "MI355X"),
        supports_single_gpu=True,
        supports_multi_gpu=True,
        supports_cloud_init=True,
        supports_alt_ssh_port=True,
        supports_tags=True,
        default_ssh_user="root",
        auth_env_vars=("AMD_DEVCLOUD_TOKEN",),
        extra_config_env_vars=(),
        billing_note=(
            "5-min minimum billing; Power Off retains hourly billing — "
            "billing stops only on DELETE confirmed by HTTP 404."
        ),
        default_region=DEFAULT_REGION,
        default_size=DEFAULT_SIZE,
        default_image=DEFAULT_IMAGE,
        minimum_billable_minutes=5,
    ),
    "digitalocean": ProviderCapability(
        name="digitalocean",
        display_name="DigitalOcean GPU Droplets",
        api_base_url="https://api.digitalocean.com",
        provision_mode="vm",
        verification_tier="spec_implemented",
        known_gpu_models=("MI300X", "MI325X", "MI350X", "MI355X"),
        supports_single_gpu=True,
        supports_multi_gpu=True,
        supports_cloud_init=True,
        supports_alt_ssh_port=True,
        supports_tags=True,
        default_ssh_user="root",
        auth_env_vars=("DIGITALOCEAN_TOKEN", "DO_API_TOKEN"),
        extra_config_env_vars=(),
        billing_note=(
            "Shares /v2/droplets API with AMD DevCloud; Power Off retains "
            "hourly billing — always destroy to HTTP 404."
        ),
        default_region="atl1",
        default_size="gpu-mi300x1-192gb",
        default_image="ubuntu-24-04-x64",
    ),
    "hotaisle": ProviderCapability(
        name="hotaisle",
        display_name="Hot Aisle",
        api_base_url="https://admin.hotaisle.app/api",
        provision_mode="vm",
        verification_tier="spec_implemented",
        known_gpu_models=("MI300X", "MI355X"),
        supports_single_gpu=True,
        supports_multi_gpu=True,
        supports_cloud_init=True,
        supports_alt_ssh_port=False,
        supports_tags=False,
        default_ssh_user="hotaisle",
        auth_env_vars=("HOTAISLE_API_KEY", "HOTAISLE_TOKEN"),
        extra_config_env_vars=("HOTAISLE_TEAM",),
        billing_note=(
            "On-demand VMs bill per minute (1x/2x/4x/8x MI300X); register an "
            "SSH key on your team account first or provisioning returns HTTP 428."
        ),
        default_region="us-central",
        default_size="hotaisle-mi300x-1x",
        default_image="ubuntu-rocm",
    ),
    "runpod": ProviderCapability(
        name="runpod",
        display_name="RunPod (REST API v2)",
        api_base_url="https://api.runpod.io/v2",
        provision_mode="container_pod",
        verification_tier="spec_implemented",
        known_gpu_models=("MI300X",),
        supports_single_gpu=True,
        supports_multi_gpu=True,
        supports_cloud_init=False,
        supports_alt_ssh_port=False,
        supports_tags=False,
        default_ssh_user="root",
        auth_env_vars=("RUNPOD_API_KEY",),
        extra_config_env_vars=(),
        billing_note=(
            "Container-native pods billed per second/hour; stopped pods still "
            "charge volume storage — always terminate via DELETE /v2/pods/{id}."
        ),
        default_region="any",
        default_size="runpod-mi300x-1x",
        default_image="rocm/pytorch:latest",
    ),
    "vultr": ProviderCapability(
        name="vultr",
        display_name="Vultr Bare Metal GPU",
        api_base_url="https://api.vultr.com/v2",
        provision_mode="bare_metal",
        verification_tier="spec_implemented",
        known_gpu_models=("MI300X", "MI325X", "MI355X"),
        supports_single_gpu=False,
        supports_multi_gpu=True,
        supports_cloud_init=True,
        supports_alt_ssh_port=True,
        supports_tags=True,
        default_ssh_user="root",
        auth_env_vars=("VULTR_API_KEY",),
        extra_config_env_vars=(),
        billing_note=(
            "AMD Instinct plans are 8x single-tenant bare metal servers billed "
            "hourly until DELETE /v2/bare-metals/{id}."
        ),
        default_region="ewr",
        default_size="vbm-256c-2048gb-8-mi300x-gpu",
        default_image="Ubuntu 24.04 LTS x64",
    ),
}


PROVIDER_TOKEN_GUIDES: dict[str, dict[str, object]] = {
    "devcloud": {
        "portal_url": "https://devcloud.amd.com",
        "portal_steps": "Account -> API -> Generate New Token -> Custom Scopes",
        "required_scopes": [
            "droplet:create (auto-selects droplet:read, regions:read, "
            "sizes:read, image:read)",
            "droplet:delete",
            "account:read",
            "ssh_key:read",
            "tag:create",
            "tag:read",
        ],
        "optional_scopes": ["billing:read (optional; skipped gracefully on HTTP 403)"],
        "notes": (
            "Do not select Full Access; upload an SSH public key "
            "(e.g. ~/.ssh/id_ed25519.pub or ~/.ssh/id_rsa.pub) in the portal."
        ),
    },
    "digitalocean": {
        "portal_url": "https://cloud.digitalocean.com/account/api/tokens",
        "portal_steps": "API -> Generate New Token -> Custom Scopes",
        "required_scopes": [
            "droplet:create (auto-selects droplet:read, regions:read, "
            "sizes:read, image:read)",
            "droplet:delete",
            "account:read",
            "ssh_key:read",
            "tag:create",
            "tag:read",
        ],
        "optional_scopes": ["billing:read (optional; skipped gracefully on HTTP 403)"],
        "notes": (
            "Do not select Full Access; upload an SSH public key "
            "(e.g. ~/.ssh/id_ed25519.pub or ~/.ssh/id_rsa.pub) in Settings -> Security."
        ),
    },
    "hotaisle": {
        "portal_url": "https://admin.hotaisle.app/",
        "portal_steps": "User / Team Settings -> API Keys",
        "required_scopes": ["Team VM read/create/delete access"],
        "optional_scopes": [],
        "notes": (
            "Register an SSH public key on your Hot Aisle team first or VM "
            "provisioning returns HTTP 428."
        ),
    },
    "runpod": {
        "portal_url": "https://www.runpod.io/console/user/settings",
        "portal_steps": "Settings -> API Keys -> Read & Write (Pods)",
        "required_scopes": ["Pods Read & Write"],
        "optional_scopes": [],
        "notes": (
            "Add your SSH public key under Account Settings -> SSH Public "
            "Keys (also injected via PUBLIC_KEY)."
        ),
    },
    "vultr": {
        "portal_url": "https://my.vultr.com/settings/#settingsapi",
        "portal_steps": "Account -> API -> Enable API & allowlist your IP",
        "required_scopes": [
            "Account read",
            "Bare Metal read/create/delete",
            "SSH Keys read",
            "Plans/Regions/OS read",
        ],
        "optional_scopes": [],
        "notes": (
            "Upload your SSH public key under Account -> SSH Keys before provisioning."
        ),
    },
}


def list_provider_names() -> tuple[str, ...]:
    """Return canonical provider names in display order."""
    return tuple(PROVIDER_CAPABILITIES.keys())


def get_provider_capability(provider: str) -> ProviderCapability:
    """Return static ProviderCapability or raise ValueError for unknown names."""
    key = provider.strip().lower()
    if key not in PROVIDER_CAPABILITIES:
        known = ", ".join(PROVIDER_CAPABILITIES)
        raise ValueError(f"Unknown provider {provider!r}; supported: {known}")
    return PROVIDER_CAPABILITIES[key]


def build_provider_client(
    cfg: LeaseConfig,
    token: str,
    *,
    transport: HTTPTransport | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> ProviderBackend:
    """Instantiate the ProviderBackend matching `cfg.provider`."""
    import time

    from amd_gpu_lease.providers.digitalocean import DigitalOceanV2Provider
    from amd_gpu_lease.providers.hotaisle import HotAisleProvider
    from amd_gpu_lease.providers.runpod import RunPodProvider
    from amd_gpu_lease.providers.vultr import VultrProvider

    eff_sleep = sleep_fn or time.sleep
    name = cfg.provider.strip().lower()
    if name in {"devcloud", "digitalocean"}:
        return DigitalOceanV2Provider(
            token=token,
            base_url=cfg.api_base_url,
            provider_name=name,
            http_proxy=cfg.http_proxy,
            timeout_s=cfg.request_timeout_s,
            transport=transport,
            sleep_fn=eff_sleep,
        )
    if name == "hotaisle":
        return HotAisleProvider(
            token=token,
            base_url=cfg.api_base_url,
            team=cfg.provider_team,
            http_proxy=cfg.http_proxy,
            timeout_s=cfg.request_timeout_s,
            transport=transport,
            sleep_fn=eff_sleep,
        )
    if name == "runpod":
        return RunPodProvider(
            token=token,
            base_url=cfg.api_base_url,
            http_proxy=cfg.http_proxy,
            timeout_s=cfg.request_timeout_s,
            transport=transport,
            sleep_fn=eff_sleep,
        )
    if name == "vultr":
        return VultrProvider(
            token=token,
            base_url=cfg.api_base_url,
            http_proxy=cfg.http_proxy,
            timeout_s=cfg.request_timeout_s,
            transport=transport,
            sleep_fn=eff_sleep,
        )
    known = ", ".join(PROVIDER_CAPABILITIES)
    raise ValueError(f"Unknown provider {cfg.provider!r}; supported: {known}")


__all__ = [
    "PROVIDER_CAPABILITIES",
    "PROVIDER_TOKEN_GUIDES",
    "ProviderBackend",
    "build_provider_client",
    "get_provider_capability",
    "list_provider_names",
]
