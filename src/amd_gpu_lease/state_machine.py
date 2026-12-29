# SPDX-License-Identifier: Apache-2.0

"""Closed-loop multi-provider GPU lease state machine."""

from __future__ import annotations

import contextlib
import inspect
import re
import secrets
import shlex
import signal
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from amd_gpu_lease.artifacts import (
    apply_verification_failure,
    harvest_expected_artifacts,
    merge_expected_artifacts,
    normalize_expected_artifacts,
)
from amd_gpu_lease.config import (
    ConfigError,
    LeaseConfig,
    inspect_token_source,
    redact_proxy_url,
)
from amd_gpu_lease.connectivity import (
    build_user_data,
    local_ssh_pub_identities,
    probe_connectivity,
    resolve_local_pub_key,
    resolve_matching_local_ssh_key,
)
from amd_gpu_lease.http_client import (
    ProviderAPIError,
    ProviderAuthError,
    ProviderNotFoundError,
)
from amd_gpu_lease.models import (
    DEFAULT_PROVIDER,
    MANAGED_BY_TAG,
    PROJECT_TAG_PREFIX,
    RUN_TAG_PREFIX,
    ArtifactAuditReport,
    ArtifactAuditStatus,
    ArtifactItemStatus,
    ConnectivityReport,
    ConnectivityVerdict,
    ExpectedArtifact,
    FailureGuidance,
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
    RemoteRunResult,
    SSHKeyInfo,
    default_remote_dir_for_user,
    format_utc,
    parse_utc,
    project_tag_matches,
    sanitize_hostname_segment,
    sanitize_tag_segment,
    utc_now,
)
from amd_gpu_lease.providers import ProviderBackend
from amd_gpu_lease.ssh_runner import (
    RemoteExecutor,
    SubprocessSSHExecutor,
    run_process_bounded,
)
from amd_gpu_lease.store import LeaseStore


class _UnsetType:
    """Sentinel distinguishing omitted arguments from explicit None/0."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _UnsetType()


def _supports_user_kwarg(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "user" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


@dataclass(frozen=True, slots=True)
class ProvisionSpec:
    """Parameters controlling cloud GPU instance provisioning."""

    project: str
    region: str | None = None
    size: str | None = None
    image: str | None = None
    ttl_minutes: int | None = None
    ssh_key_id: int | str | None = None
    alt_ssh_port: int | None | _UnsetType = UNSET
    allow_multiple: bool = False
    wait: bool = True
    task_summary: str | None = None
    artifact_dir: Path | None = None
    expected_artifacts: tuple[ExpectedArtifact | str, ...] = ()
    remote_dir: str | None = None
    in_container: str | None = None


@dataclass(frozen=True, slots=True)
class RunJobSpec:
    """Parameters controlling an ephemeral remote GPU job."""

    command: str | None = None
    script_path: Path | None = None
    upload_path: Path | None = None
    remote_dir: str | None = None
    pull_remote: str | None = None
    pull_local: Path | None = None
    artifact_dir: Path | None = None
    expected_artifacts: tuple[ExpectedArtifact | str, ...] = ()
    task_summary: str | None = None
    verify_command: str | None = None
    keep_on_failure: bool = False
    in_container: str | None = None


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Structured result of a closed-loop ephemeral GPU job."""

    ok: bool
    lease: LeaseRecord
    remote_result: RemoteRunResult | None = None
    pulled_to: str | None = None
    artifact_status: ArtifactAuditStatus = ArtifactAuditStatus.NOT_REQUESTED
    artifact_audit: ArtifactAuditReport | None = None
    verify_returncode: int | None = None
    verify_stdout: str = ""
    verify_stderr: str = ""
    kept_for_debug: bool = False
    error: str | None = None
    failure: FailureGuidance | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "lease": self.lease.to_dict(),
            "remote_result": (
                self.remote_result.to_dict() if self.remote_result else None
            ),
            "pulled_to": self.pulled_to,
            "artifact_status": self.artifact_status.value,
            "artifact_audit": (
                self.artifact_audit.to_dict() if self.artifact_audit else None
            ),
            "verify_returncode": self.verify_returncode,
            "verify_stdout": self.verify_stdout,
            "verify_stderr": self.verify_stderr,
            "kept_for_debug": self.kept_for_debug,
            "error": self.error,
        }
        if self.failure is not None:
            payload.update(self.failure.to_dict())
        return payload


def _estimate_lease_cost(
    size_obj: GPUSize, ttl_minutes: int, min_billable_minutes: int
) -> tuple[float | None, int, float | None]:
    price_hourly = size_obj.price_hourly if size_obj.price_hourly > 0 else None
    billable_minutes = max(ttl_minutes, min_billable_minutes)
    max_cost = (
        round(price_hourly * (billable_minutes / 60.0), 4)
        if price_hourly is not None
        else None
    )
    return price_hourly, billable_minutes, max_cost


def classify_failure(
    exc: BaseException,
    *,
    provider: str | None = None,
    subcommand: str | None = None,
) -> FailureGuidance:
    """Return structured recovery guidance for an exception without guessing auth."""
    if isinstance(exc, GuidedError):
        return exc.guidance
    if isinstance(exc, ProviderAPIError) and exc.guidance is not None:
        return exc.guidance
    prov = provider or DEFAULT_PROVIDER
    # With no SDK call context this could be a failed cleanup or status check.
    safe_after_api_error = subcommand in {
        "providers",
        "init",
        "offers",
        "serve-catalog",
        "doctor",
        "catalog",
    }
    safe_after_input_error = safe_after_api_error or subcommand in {"up", "run"}
    if isinstance(exc, KeyboardInterrupt):
        return FailureGuidance(
            error_code="INTERRUPTED",
            retryable=False,
            safe_to_provision=False,
            next_action=(
                f"Run 'amd-gpu-lease status --provider {prov} --json' to verify "
                "whether any managed lease remains active before taking further action."
            ),
        )
    if isinstance(exc, ConfigError):
        check = "doctor" if safe_after_input_error else "status"
        return FailureGuidance(
            error_code="CONFIG_ERROR",
            retryable=False,
            safe_to_provision=safe_after_input_error,
            next_action=(
                f"Fix local configuration or run 'amd-gpu-lease init --provider "
                f"{prov}' and verify with 'amd-gpu-lease {check} --provider "
                f"{prov} --json'."
            ),
        )
    if isinstance(exc, ProviderAuthError):
        return FailureGuidance(
            error_code="AUTH_ERROR",
            retryable=False,
            safe_to_provision=False,
            next_action=(
                f"Check token validity and minimal scopes with "
                f"'amd-gpu-lease init --provider {prov} --print-scopes' and "
                f"'amd-gpu-lease doctor --provider {prov} --json'."
            ),
        )
    if isinstance(exc, ProviderNotFoundError):
        return FailureGuidance(
            error_code="PROVIDER_NOT_FOUND",
            retryable=False,
            safe_to_provision=safe_after_api_error,
            next_action=(
                f"Run 'amd-gpu-lease status --provider {prov} --json' to reconcile "
                "current cloud instances before retrying."
            ),
        )
    if isinstance(exc, ProviderAPIError):
        return FailureGuidance(
            error_code="PROVIDER_API_ERROR",
            retryable=_is_transient_api_error(exc),
            safe_to_provision=safe_after_api_error,
            next_action=(
                f"Run 'amd-gpu-lease status --provider {prov} --json' to verify "
                "provider state before deciding whether to retry."
            ),
        )
    if isinstance(exc, TimeoutError):
        return FailureGuidance(
            error_code="TIMEOUT",
            retryable=True,
            safe_to_provision=safe_after_api_error,
            next_action=(
                f"Run 'amd-gpu-lease status --provider {prov} --json' to verify "
                "instance and billing state before retrying."
            ),
        )
    if isinstance(exc, ValueError):
        return FailureGuidance(
            error_code="INVALID_REQUEST",
            retryable=False,
            safe_to_provision=safe_after_input_error,
            next_action=(
                "Correct the invalid parameter or spec and re-run with '--dry-run' "
                "before provisioning."
            ),
        )
    return FailureGuidance(
        error_code="INTERNAL_ERROR",
        retryable=False,
        safe_to_provision=False,
        next_action=(
            f"Inspect the error and run 'amd-gpu-lease status --provider {prov} "
            "--json' before taking further action."
        ),
    )


def _is_amd_gpu_image(image: ImageInfo) -> bool:
    haystack = " ".join([image.slug or "", image.name, image.distribution]).lower()
    keywords = (
        "amd",
        "rocm",
        "mi300",
        "mi325",
        "mi350",
        "mi355",
        "instinct",
        "pytorch",
        "vllm",
        "sglang",
        "jupyter",
    )
    return any(kw in haystack for kw in keywords)


def _orphan_instances(
    leases: Sequence[LeaseRecord], instances: Sequence[InstanceInfo]
) -> list[InstanceInfo]:
    """A visible instance may still be waiting for its ID to reach local storage."""
    local_ids = {
        str(lease.instance_id) for lease in leases if lease.instance_id is not None
    }
    provisioning_runs = {
        lease.run_id
        for lease in leases
        if lease.state == LeaseState.PROVISIONING and lease.instance_id is None
    }
    return [
        inst
        for inst in instances
        if inst.is_managed
        and str(inst.id) not in local_ids
        and inst.run_tag not in provisioning_runs
    ]


def _new_run_id() -> str:
    return f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def _remaining_ttl_seconds(record: LeaseRecord) -> float:
    return (parse_utc(record.ttl_deadline) - utc_now()).total_seconds()


def _resolve_alt_ssh_port(
    raw: int | None | _UnsetType, default: int | None, *, supported: bool
) -> int | None:
    if not supported:
        return None
    if isinstance(raw, _UnsetType):
        return default
    if raw is None or raw == 0:
        return None
    return raw


@contextmanager
def _interrupt_guard() -> Generator[dict[str, bool]]:
    state = {"interrupted": False}
    if threading.current_thread() is not threading.main_thread():
        yield state
        return

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _raise_interrupt(_signum: int, _frame: Any) -> None:
        state["interrupted"] = True
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _raise_interrupt)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        yield state
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


@contextmanager
def _defer_signals() -> Generator[None]:
    """Defer up to two SIGINT/SIGTERM signals so instance deletion completes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    received: list[int] = []
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)

    def _defer_or_abort(signum: int, _frame: Any) -> None:
        received.append(signum)
        if len(received) >= 3:
            raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _defer_or_abort)
    signal.signal(signal.SIGTERM, _defer_or_abort)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


def _is_transient_api_error(exc: ProviderAPIError) -> bool:
    """Transport failures, 429 and 5xx are retried while polling."""
    code = exc.status_code
    return code is None or code == 429 or code >= 500


_CONTAINER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_DOCKER_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{1,254}$")


def _salvage_note(exc: BaseException | None) -> str | None:
    if exc is None:
        return None
    return f"artifact salvage aborted: {str(exc) or type(exc).__name__}"


def _validate_container_target(in_container: str | None, remote_dir: str) -> None:
    if in_container is not None and not _CONTAINER_NAME_RE.fullmatch(in_container):
        raise ValueError(f"Invalid container name: {in_container!r}")
    if in_container is not None and not remote_dir.startswith("/"):
        raise ValueError("remote_dir must be absolute when in_container is set")


def _wrap_in_container(container: str, remote_dir: str, command: str) -> str:
    """Run `command` inside a Docker container, syncing remote_dir in and out."""
    name = shlex.quote(container)
    rdir = shlex.quote(remote_dir)
    inner = shlex.quote(command)
    return (
        "command -v docker >/dev/null 2>&1 || { "
        "echo 'error: docker not installed on host "
        "(omit --in-container on non-Docker images)' >&2; exit 127; }; "
        f"mkdir -p {rdir}; "
        f"for i in $(seq 1 60); do docker ps --format '{{{{.Names}}}}' "
        f"| grep -qx {name} && break; sleep 2; done; "
        f"docker ps --format '{{{{.Names}}}}' | grep -qx {name} || {{ "
        f"echo 'error: container '{name}' not running "
        "(omit --in-container on plain OS images)' >&2; exit 125; }; "
        f"docker exec {name} mkdir -p {rdir} && "
        f"docker cp {rdir}/. {name}:{rdir}; "
        f"ncpu=$(nproc 2>/dev/null || echo 1); "
        f'docker exec -e MAX_JOBS="$ncpu" -e CMAKE_BUILD_PARALLEL_LEVEL="$ncpu" '
        f"-w {rdir} {name} bash -lc {inner}; rc=$?; "
        f"docker cp {name}:{rdir}/. {rdir} 2>/dev/null; exit $rc"
    )


def _validate_run_job(
    provision: ProvisionSpec,
    job: RunJobSpec,
    *,
    default_remote_dir: str = "/root/lease_job",
) -> tuple[ProvisionSpec, RunJobSpec, Path | None, tuple[ExpectedArtifact, ...]]:
    if job.command is None and job.script_path is None:
        raise ValueError("Provide either --command or --script (command / script_path)")
    if job.script_path is not None and not job.script_path.is_file():
        raise FileNotFoundError(f"Missing local script: {job.script_path}")
    if job.upload_path is not None and not job.upload_path.exists():
        raise FileNotFoundError(f"Missing local upload path: {job.upload_path}")
    eff_in_container = (
        job.in_container if job.in_container is not None else provision.in_container
    )
    eff_remote_dir = job.remote_dir or provision.remote_dir or default_remote_dir
    _validate_container_target(eff_in_container, eff_remote_dir)

    combined_expected = (*provision.expected_artifacts, *job.expected_artifacts)
    art_dir, expected_items = normalize_expected_artifacts(
        pull_remote=job.pull_remote,
        pull_local=job.pull_local,
        artifact_dir=job.artifact_dir or provision.artifact_dir,
        expected=combined_expected,
        remote_dir=eff_remote_dir,
    )
    task_desc = (
        job.task_summary
        or provision.task_summary
        or (f"script:{job.script_path.name}" if job.script_path else job.command)
    )
    eff_provision = replace(
        provision,
        wait=True,
        task_summary=task_desc,
        artifact_dir=art_dir,
        expected_artifacts=expected_items,
        remote_dir=eff_remote_dir,
        in_container=eff_in_container,
    )
    eff_job = replace(
        job,
        remote_dir=eff_remote_dir,
        in_container=eff_in_container,
    )
    return eff_provision, eff_job, art_dir, expected_items


class LeaseManager:
    """Closed-loop lease state machine across supported AMD GPU cloud providers."""

    def __init__(
        self,
        config: LeaseConfig,
        client: ProviderBackend,
        store: LeaseStore | None = None,
        *,
        executor: RemoteExecutor | None = None,
        probe_fn: Callable[..., ConnectivityReport] = probe_connectivity,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        warnings: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.client: ProviderBackend = client
        self.provider_name: str = client.provider_name
        self.capability: ProviderCapability = client.capability
        self.store = store or LeaseStore(config.state_dir)
        default_user = config.ssh_user or self.capability.default_ssh_user
        self.executor = executor or SubprocessSSHExecutor(
            user=default_user,
            ssh_proxy=config.ssh_proxy,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        self._probe = probe_fn
        self._sleep = sleep_fn
        self._clock = clock_fn
        self.warnings = list(warnings)
        # A configured watchdog is mandatory. Notification hooks remain best effort.
        self.watchdog_launcher: Callable[[LeaseRecord], None] | None = None
        # Optional best-effort hook fired once the instance exists (e.g. a watchdog).
        self.on_provisioned: Callable[[LeaseRecord], None] | None = None

    def _default_ssh_user(self) -> str:
        return self.config.ssh_user or self.capability.default_ssh_user

    def _default_remote_dir(self) -> str:
        return default_remote_dir_for_user(self._default_ssh_user())

    def _run_ssh_cmd(
        self,
        host: str,
        port: int,
        command: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> RemoteRunResult:
        run_fn: Any = self.executor.run_command
        if user is not None and _supports_user_kwarg(run_fn):
            return run_fn(
                host, port, command, key_path=key_path, timeout_s=timeout_s, user=user
            )
        return self.executor.run_command(
            host, port, command, key_path=key_path, timeout_s=timeout_s
        )

    def _wait_for_ssh_exec(
        self,
        host: str,
        port: int,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> bool:
        wait_fn: Any = self.executor.wait_for_ssh
        if user is not None and _supports_user_kwarg(wait_fn):
            return bool(
                wait_fn(host, port, key_path=key_path, timeout_s=timeout_s, user=user)
            )
        return self.executor.wait_for_ssh(
            host, port, key_path=key_path, timeout_s=timeout_s
        )

    def _upload_exec(
        self,
        host: str,
        port: int,
        local_path: Path,
        remote_path: str,
        *,
        key_path: Path,
        timeout_s: float,
        user: str | None = None,
    ) -> None:
        up_fn: Any = self.executor.upload
        if user is not None and _supports_user_kwarg(up_fn):
            up_fn(
                host,
                port,
                local_path,
                remote_path,
                key_path=key_path,
                timeout_s=timeout_s,
                user=user,
            )
            return
        self.executor.upload(
            host, port, local_path, remote_path, key_path=key_path, timeout_s=timeout_s
        )

    def _update_lease(
        self,
        record: LeaseRecord,
        state: LeaseState,
        *,
        archive: bool = False,
        **changes: Any,
    ) -> LeaseRecord:
        updated = replace(
            record,
            state=state,
            updated_at=format_utc(utc_now()),
            **changes,
        )
        if archive:
            self.store.archive(updated)
        else:
            self.store.save(updated)
        return updated

    def _is_image_valid(
        self, image: str, region: str, images: Sequence[ImageInfo]
    ) -> tuple[bool, ImageInfo | None]:
        lowered = image.strip().lower()
        img_obj = next(
            (
                img
                for img in images
                if img.slug == image
                or str(img.id) == image
                or img.name.lower() == lowered
            ),
            None,
        )
        if img_obj is not None:
            return img_obj.available_in(region), img_obj
        if (
            self.capability.provision_mode == "container_pod"
            and ("/" in image or ":" in image)
            and _DOCKER_IMAGE_RE.fullmatch(image)
        ):
            return True, None
        return False, None

    def doctor(self) -> dict[str, Any]:
        """Verify credentials, endpoint, quota, default GPU catalog, and SSH keys."""
        account = self.client.get_account()
        balance = self.client.get_balance()
        sizes = self.client.list_sizes()
        regions = self.client.list_regions()
        images = self.client.list_images()
        cloud_keys = self.client.list_ssh_keys()
        cloud_instances = self.client.list_instances()
        local_keys = local_ssh_pub_identities(self.config.default_ssh_key_path.parent)
        matched_pair = resolve_matching_local_ssh_key(
            self.config.default_ssh_key_path, cloud_keys
        )
        matched_key = matched_pair[0] if matched_pair is not None else None
        matched_key_path = matched_pair[1] if matched_pair is not None else None
        local_pub_pair = resolve_local_pub_key(self.config.default_ssh_key_path)
        if matched_key_path is None and local_pub_pair is not None:
            matched_key_path = local_pub_pair[0]

        size_obj = next(
            (
                s
                for s in sizes
                if s.slug == self.config.default_size
                or (
                    self.provider_name == "hotaisle"
                    and s.slug.startswith(self.config.default_size)
                )
            ),
            None,
        )
        reg_obj = next(
            (r for r in regions if r.slug == self.config.default_region), None
        )
        img_ready, img_obj = self._is_image_valid(
            self.config.default_image, self.config.default_region, images
        )
        size_ready = bool(
            size_obj and size_obj.available_in(self.config.default_region)
        )
        reg_ready = bool(reg_obj and reg_obj.available)
        ssh_ready = (
            local_pub_pair is not None
            if self.capability.provision_mode == "container_pod"
            else matched_key is not None
        )
        defaults_ready = reg_ready and size_ready and img_ready
        ok = account.status == "active" and ssh_ready

        doctor_warnings = list(self.warnings)
        if not reg_ready:
            doctor_warnings.append(
                f"default region {self.config.default_region!r} is unavailable on "
                f"{self.provider_name}; run 'amd-gpu-lease catalog --provider "
                f"{self.provider_name}' or pass --region explicitly."
            )
        if not size_ready:
            doctor_warnings.append(
                f"default size {self.config.default_size!r} is currently unavailable "
                f"in region {self.config.default_region!r}; run 'amd-gpu-lease offers "
                f"--provider {self.provider_name}' or pass --size/--region explicitly."
            )
        if not img_ready:
            doctor_warnings.append(
                f"default image {self.config.default_image!r} is unavailable in "
                f"region {self.config.default_region!r}; run 'amd-gpu-lease catalog "
                f"--provider {self.provider_name}' and pass --image explicitly."
            )

        active_local = len(self.store.list_active(provider=self.provider_name))
        token_source, _ = inspect_token_source(
            self.config.credentials_path, provider=self.provider_name
        )
        result: dict[str, Any] = {
            "ok": ok,
            "defaults_ready": defaults_ready,
            "provider": self.provider_name,
            "verification_tier": self.capability.verification_tier,
            "provision_mode": self.capability.provision_mode,
            "endpoint": self.config.api_base_url,
            "token_source": token_source,
            "http_proxy": redact_proxy_url(self.config.http_proxy),
            "ssh_proxy": redact_proxy_url(self.config.ssh_proxy),
            "warnings": doctor_warnings,
            "account": account.to_dict(),
            "balance": balance.to_dict() if balance else None,
            "default_region": {
                "slug": self.config.default_region,
                "available": reg_ready,
            },
            "default_size": {
                "slug": self.config.default_size,
                "available_in_region": size_ready,
                "price_hourly": size_obj.price_hourly if size_obj else None,
            },
            "default_image": {
                "slug": self.config.default_image,
                "available_in_region": img_ready,
                "name": img_obj.name if img_obj else None,
            },
            "ssh_key_match": matched_key.to_dict() if matched_key else None,
            "matched_ssh_key_path": (
                str(matched_key_path) if matched_key_path is not None else None
            ),
            "default_ssh_key_path": str(self.config.default_ssh_key_path),
            "local_ssh_keys": local_keys,
            "cloud_ssh_keys_count": len(cloud_keys),
            "active_local_leases": active_local,
            "active_cloud_instances": len(cloud_instances),
        }
        if not ok:
            if account.status != "active":
                doc_guidance = FailureGuidance(
                    error_code="ACCOUNT_NOT_ACTIVE",
                    retryable=False,
                    safe_to_provision=False,
                    next_action=(
                        f"Verify account status ({account.status!r}) in the "
                        f"{self.provider_name} console before provisioning."
                    ),
                )
            else:
                doc_guidance = FailureGuidance(
                    error_code="SSH_KEY_NOT_FOUND",
                    retryable=False,
                    safe_to_provision=False,
                    next_action=(
                        f"Upload a local SSH public key to {self.provider_name} "
                        "or update default_ssh_key_path, then re-run "
                        f"'amd-gpu-lease doctor --provider {self.provider_name} "
                        "--json'."
                    ),
                )
            result.update(doc_guidance.to_dict())
        return result

    def catalog(self, *, include_all_images: bool = False) -> dict[str, Any]:
        """List available GPU sizes, regions, ROCm/AI images, and SSH keys."""
        sizes = self.client.list_sizes()
        regions = self.client.list_regions()
        images = self.client.list_images()
        cloud_keys = self.client.list_ssh_keys()
        local_md5s = {
            item["md5"].lower()
            for item in local_ssh_pub_identities(
                self.config.default_ssh_key_path.parent
            )
        }

        gpu_sizes_objs = [s for s in sizes if s.is_gpu]
        gpu_regions_set = {r for s in gpu_sizes_objs for r in s.regions}
        gpu_sizes = [s.to_dict() for s in gpu_sizes_objs]
        gpu_regions = [
            r.to_dict()
            for r in regions
            if r.slug in gpu_regions_set
            or any(
                "gpu" in sz.lower() or "mi300" in sz.lower() or "mi325" in sz.lower()
                for sz in r.sizes
            )
            or not r.sizes
        ]
        filtered_images = (
            images
            if include_all_images
            else [img for img in images if _is_amd_gpu_image(img)]
        )
        ssh_entries = [
            {**k.to_dict(), "matches_local": k.fingerprint.lower() in local_md5s}
            for k in cloud_keys
        ]
        return {
            "provider": self.provider_name,
            "verification_tier": self.capability.verification_tier,
            "provision_mode": self.capability.provision_mode,
            "gpu_sizes": gpu_sizes,
            "gpu_regions": gpu_regions,
            "images": [img.to_dict() for img in filtered_images],
            "total_images_count": len(images),
            "ssh_keys": ssh_entries,
        }

    def status(
        self, *, project: str | None = None, run_id: str | None = None
    ) -> ReconcileReport:
        """Reconcile active local leases against live cloud instances."""
        proj_filter = sanitize_tag_segment(project) if project else None
        cloud_instances = self.client.list_instances()
        # A concurrent POST may already be visible before its ID is saved.
        # Read reservations after the inventory and match those runs by tag.
        all_leases = self.store.list_active(provider=self.provider_name)
        cloud_by_id = {str(d.id): d for d in cloud_instances}

        scoped_leases = [
            lease
            for lease in all_leases
            if (proj_filter is None or lease.project == proj_filter)
            and (run_id is None or lease.run_id == run_id)
        ]
        archived_leases: list[LeaseRecord] = []
        if run_id is not None and not scoped_leases:
            archived = self.store.load_archived(run_id)
            if (
                archived is not None
                and archived.provider == self.provider_name
                and (proj_filter is None or archived.project == proj_filter)
            ):
                archived_leases.append(archived)

        now = utc_now()
        expired_ids = [lease.run_id for lease in scoped_leases if lease.is_expired(now)]
        stale_ids = [
            lease.run_id
            for lease in scoped_leases
            if lease.instance_id is not None
            and str(lease.instance_id) not in cloud_by_id
        ]
        orphan_ids = [
            d.id
            for d in _orphan_instances(all_leases, cloud_instances)
            if (proj_filter is None or project_tag_matches(d.project_tag, proj_filter))
            and (run_id is None or d.run_tag == run_id)
        ]
        unmanaged_ids = [d.id for d in cloud_instances if not d.is_managed]
        return ReconcileReport(
            checked_at=format_utc(now),
            project_filter=proj_filter,
            active_leases=tuple(scoped_leases),
            expired_run_ids=tuple(expired_ids),
            stale_local_run_ids=tuple(stale_ids),
            cloud_instances=tuple(cloud_instances),
            orphan_cloud_instance_ids=tuple(orphan_ids),
            unmanaged_cloud_instance_ids=tuple(unmanaged_ids),
            total_cloud_instances=len(cloud_instances),
            provider=self.provider_name,
            run_id_filter=run_id,
            archived_leases=tuple(archived_leases),
        )

    def _check_concurrency_locked(self, *, allow_multiple: bool) -> None:
        if allow_multiple:
            return
        cloud_instances = self.client.list_instances()
        managed = [d for d in cloud_instances if d.is_managed]
        managed_ids = {str(d.id) for d in managed}
        managed_runs = {d.run_tag for d in managed}
        active = [f"{self.provider_name}:{d.id}" for d in managed]
        # Only the target provider was queried. Other providers' local leases
        # (including unconfirmed failures) count until reconciled and archived.
        for lease in self.store.list_active():
            if lease.state == LeaseState.DESTROYED:
                continue
            if lease.provider == self.provider_name:
                if (
                    lease.instance_id is not None
                    and str(lease.instance_id) in managed_ids
                ):
                    continue
                if lease.instance_id is None and lease.run_id in managed_runs:
                    continue
            active.append(f"{lease.provider}:{lease.run_id}")
        if len(active) >= self.config.max_concurrent_instances:
            raise LeaseRuntimeError(
                f"Refusing to provision on {self.provider_name}: {len(active)} "
                f"managed lease(s) already active ({', '.join(active)}). "
                "Reconcile first or pass --allow-multiple",
                guidance=FailureGuidance(
                    error_code="CONCURRENCY_LIMIT_REACHED",
                    retryable=False,
                    safe_to_provision=False,
                    next_action=(
                        f"Run 'amd-gpu-lease status --provider {self.provider_name} "
                        "--json' to inspect active or stale leases; do not delete "
                        "pre-existing leases or pass --allow-multiple without "
                        "explicit user authorization."
                    ),
                ),
            )

    def _validate_preflight(
        self,
        *,
        region: str,
        size: str,
        image: str,
        ttl_minutes: int,
        ssh_key_id: int | str | None,
        allow_multiple: bool,
    ) -> tuple[SSHKeyInfo | None, Path, GPUSize]:
        if not (1 <= ttl_minutes <= self.config.max_ttl_minutes):
            raise LeaseValueError(
                f"ttl_minutes={ttl_minutes} outside [1, {self.config.max_ttl_minutes}]",
                guidance=FailureGuidance(
                    error_code="INVALID_TTL",
                    retryable=False,
                    safe_to_provision=True,
                    next_action=(
                        f"Set --ttl between 1 and {self.config.max_ttl_minutes} "
                        "minutes and re-run with '--dry-run'."
                    ),
                ),
            )
        self._check_concurrency_locked(allow_multiple=allow_multiple)

        reg_obj = next(
            (r for r in self.client.list_regions() if r.slug == region), None
        )
        if reg_obj is None or not reg_obj.available:
            raise LeaseValueError(
                f"Region {region!r} is unavailable or unknown on {self.provider_name}",
                guidance=FailureGuidance(
                    error_code="REGION_UNAVAILABLE",
                    retryable=False,
                    safe_to_provision=True,
                    next_action=(
                        f"Run 'amd-gpu-lease offers --provider {self.provider_name} "
                        "--refresh --strict --json' or 'amd-gpu-lease catalog "
                        f"--provider {self.provider_name} --json' to pick an "
                        "available region."
                    ),
                ),
            )

        sizes = self.client.list_sizes()
        size_obj = next(
            (
                s
                for s in sizes
                if s.slug == size
                or (self.provider_name == "hotaisle" and s.slug.startswith(size))
            ),
            None,
        )
        if size_obj is None or not size_obj.available_in(region):
            raise LeaseValueError(
                f"Size {size!r} is unavailable in region {region!r} on "
                f"{self.provider_name}",
                guidance=FailureGuidance(
                    error_code="SIZE_UNAVAILABLE",
                    retryable=False,
                    safe_to_provision=True,
                    next_action=(
                        f"Run 'amd-gpu-lease offers --provider {self.provider_name} "
                        "--refresh --strict --json' to check live stock and obtain "
                        "explicit approval before changing GPU count or SKU."
                    ),
                ),
            )

        img_ok, _ = self._is_image_valid(image, region, self.client.list_images())
        if not img_ok:
            raise LeaseValueError(
                f"Image {image!r} is unavailable in region {region!r} on "
                f"{self.provider_name}",
                guidance=FailureGuidance(
                    error_code="IMAGE_UNAVAILABLE",
                    retryable=False,
                    safe_to_provision=True,
                    next_action=(
                        f"Run 'amd-gpu-lease catalog --provider {self.provider_name} "
                        f"--all-images --json' to select an image available in "
                        f"region {region!r}."
                    ),
                ),
            )
        if self.capability.provision_mode == "container_pod":
            local_pair = resolve_local_pub_key(self.config.default_ssh_key_path)
            eff_path = (
                local_pair[0]
                if local_pair is not None
                else self.config.default_ssh_key_path
            )
            return None, eff_path, size_obj
        key, path = self._resolve_ssh_key(ssh_key_id)
        return key, path, size_obj

    def _resolve_ssh_key(self, ssh_key_id: int | str | None) -> tuple[SSHKeyInfo, Path]:
        cloud_keys = self.client.list_ssh_keys()
        if ssh_key_id is not None:
            found = next((k for k in cloud_keys if str(k.id) == str(ssh_key_id)), None)
            if found is None:
                raise LeaseValueError(
                    f"Cloud SSH key id={ssh_key_id} not found",
                    guidance=FailureGuidance(
                        error_code="SSH_KEY_NOT_FOUND",
                        retryable=False,
                        safe_to_provision=True,
                        next_action=(
                            f"Run 'amd-gpu-lease catalog --provider "
                            f"{self.provider_name} --json' to inspect registered "
                            "cloud SSH keys."
                        ),
                    ),
                )
            matched_pair = resolve_matching_local_ssh_key(
                self.config.default_ssh_key_path, [found]
            )
            eff_path = (
                matched_pair[1]
                if matched_pair is not None
                else self.config.default_ssh_key_path
            )
            return found, eff_path
        matched_pair = resolve_matching_local_ssh_key(
            self.config.default_ssh_key_path, cloud_keys
        )
        if matched_pair is None:
            raise LeaseRuntimeError(
                f"No cloud SSH key on {self.provider_name} matches any local key in "
                f"{self.config.default_ssh_key_path.parent} "
                f"(default: {self.config.default_ssh_key_path})",
                guidance=FailureGuidance(
                    error_code="SSH_KEY_NOT_FOUND",
                    retryable=False,
                    safe_to_provision=True,
                    next_action=(
                        f"Run 'amd-gpu-lease doctor --provider {self.provider_name} "
                        "--json' and upload a matching SSH public key before "
                        "provisioning."
                    ),
                ),
            )
        return matched_pair

    def _find_run_instance(self, run_id: str) -> InstanceInfo | None:
        matches = self.client.list_instances(tag_name=f"{RUN_TAG_PREFIX}{run_id}")
        if not matches:
            return None
        if len(matches) != 1 or matches[0].run_tag != run_id:
            raise ProviderAPIError(None, f"Ambiguous instance lookup for run {run_id}")
        return matches[0]

    def _require_cleanup_scope(
        self, lease: LeaseRecord, inventory: Sequence[InstanceInfo] | None = None
    ) -> None:
        """Only the original account can prove absence by a negative lookup."""
        if lease.account_scope and secrets.compare_digest(
            lease.account_scope, self.client.lease_scope(lease.run_id)
        ):
            return
        # Old records and rotated credentials need positive evidence of ownership.
        if lease.instance_id is not None:
            if inventory is None:
                inventory = self.client.list_instances()
            matches = [vm for vm in inventory if vm.run_tag == lease.run_id]
            if len(matches) == 1 and str(matches[0].id) == str(lease.instance_id):
                return
        raise LeaseRuntimeError(
            f"Cannot verify the original account for lease {lease.run_id}",
            guidance=FailureGuidance(
                error_code="LEASE_SCOPE_UNVERIFIED",
                retryable=False,
                safe_to_provision=False,
                next_action=(
                    f"Restore the original {self.provider_name} credentials, API "
                    "endpoint and team. Check the instance in the provider console "
                    f"and verify run {lease.run_id} before cleanup."
                ),
            ),
        )

    def _unconfirmed_guidance(self, run_id: str) -> FailureGuidance:
        destroy = f"amd-gpu-lease destroy {run_id} --provider {self.provider_name}"
        return FailureGuidance(
            error_code="PROVISION_UNCONFIRMED",
            retryable=False,
            safe_to_provision=False,
            next_action=(
                "Do NOT repeat creation. Check the provider console and run "
                f"'amd-gpu-lease status --provider {self.provider_name} "
                f"--run-id {run_id} --json'. If the instance exists, clean up "
                f"with '{destroy}'. Only after independently verifying that no "
                f"instance was created, run '{destroy} --confirm-absent'."
            ),
        )

    def _create_or_recover(
        self,
        record: LeaseRecord,
        *,
        image: str,
        ssh_key_id: int | str | None,
        user_data: str | None,
        public_key_text: str | None,
    ) -> InstanceInfo:
        ssh_keys = [ssh_key_id] if ssh_key_id is not None else []
        try:
            return self.client.create_instance(
                name=record.instance_name,
                region=record.region,
                size=record.size,
                image=image,
                ssh_keys=ssh_keys,
                tags=list(record.tags),
                user_data=user_data,
                public_key_text=public_key_text,
            )
        except ProviderAPIError as exc:
            if exc.status_code is not None and exc.status_code < 500:
                self._update_lease(
                    record,
                    LeaseState.FAILED,
                    archive=True,
                    last_error=str(exc),
                )
                if not isinstance(exc, ProviderAuthError):
                    exc.guidance = FailureGuidance(
                        error_code="PROVISION_REJECTED",
                        retryable=False,
                        safe_to_provision=True,
                        next_action=(
                            f"Inspect the provider error and run 'amd-gpu-lease "
                            f"doctor --provider {self.provider_name} --json' or "
                            "re-run with '--dry-run' before retrying."
                        ),
                    )
                raise
            try:
                match = self._find_run_instance(record.run_id)
            except ProviderAPIError:
                match = None
            if match is not None:
                return match
            # The list may lag a successful POST. Keep the concurrency slot.
            self._update_lease(record, LeaseState.FAILED, last_error=str(exc))
            exc.guidance = self._unconfirmed_guidance(record.run_id)
            raise

    def _poll_instance(
        self, instance_id: int | str, deadline: float
    ) -> tuple[InstanceInfo | None, str | None]:
        """Fetch instance state, tolerating transient API/transport errors."""
        try:
            return self.client.get_instance(instance_id), None
        except ProviderNotFoundError:
            raise
        except ProviderAPIError as exc:
            if not _is_transient_api_error(exc) or self._clock() >= deadline:
                raise
            return None, str(exc)

    def _wait_active(
        self, record: LeaseRecord, *, timeout_s: float = 300.0
    ) -> LeaseRecord:
        if record.instance_id is None:
            raise RuntimeError("Missing instance_id while waiting for active state")
        deadline = self._clock() + timeout_s
        while True:
            info, _transient = self._poll_instance(record.instance_id, deadline)
            if info is not None:
                port_ready = (
                    info.ssh_port is not None
                    if self.capability.provision_mode == "container_pod"
                    else True
                )
                if info.status == "active" and info.public_ipv4 and port_ready:
                    return self._update_lease(
                        record,
                        LeaseState.PROBING,
                        public_ip=info.public_ipv4,
                        ssh_port=info.ssh_port or record.ssh_port,
                        ssh_user=info.ssh_user or record.ssh_user,
                    )
                if info.status in {"errored", "archive", "off", "terminated"}:
                    raise RuntimeError(
                        f"Instance {record.instance_id} entered status {info.status!r}"
                    )
            if self._clock() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for instance {record.instance_id} active state"
                )
            self._sleep(min(4.0, max(0.5, deadline - self._clock())))

    def _probe_ssh_port(
        self, record: LeaseRecord, *, boot_wait_s: float = 240.0
    ) -> LeaseRecord:
        if not record.public_ip:
            raise RuntimeError("Missing public_ip before SSH probing")
        deadline = self._clock() + boot_wait_s
        primary_port = record.ssh_port or 22
        primary_blocked = False
        tcp_no_banner_primary = 0
        while True:
            if not primary_blocked:
                r_primary = self._probe(
                    record.public_ip,
                    ssh_port=primary_port,
                    proxy=self.config.ssh_proxy,
                    timeout_s=3.0,
                    check_http=(primary_port == 22),
                )
                if r_primary.verdict == ConnectivityVerdict.SSH_READY:
                    return self._update_lease(
                        record, LeaseState.READY, ssh_port=primary_port
                    )
                if (
                    primary_port == 22
                    and r_primary.verdict
                    == ConnectivityVerdict.SSH_BANNER_BLOCKED_HTTP_OPEN
                ):
                    primary_blocked = True
                elif (
                    primary_port == 22
                    and r_primary.ssh_tcp_connected
                    and not r_primary.ssh_banner_received
                ):
                    tcp_no_banner_primary += 1
                    if tcp_no_banner_primary >= 2:
                        primary_blocked = True

            if record.alt_ssh_port is not None and record.alt_ssh_port != primary_port:
                ralt = self._probe(
                    record.public_ip,
                    ssh_port=record.alt_ssh_port,
                    proxy=self.config.ssh_proxy,
                    timeout_s=3.0,
                    check_http=False,
                )
                if ralt.verdict == ConnectivityVerdict.SSH_READY:
                    return self._update_lease(
                        record, LeaseState.READY, ssh_port=record.alt_ssh_port
                    )

            if self._clock() >= deadline:
                raise TimeoutError(
                    f"Timed out probing SSH on {record.public_ip}:{primary_port} "
                    f"(primary_blocked={primary_blocked}, alt={record.alt_ssh_port})"
                )
            self._sleep(min(3.0, max(0.2, deadline - self._clock())))

    def _reserve_initial_lease(
        self,
        spec: ProvisionSpec,
        *,
        region: str,
        size: str,
        image: str,
        ttl_minutes: int,
        alt_ssh_port: int | None,
    ) -> tuple[LeaseRecord, SSHKeyInfo | None]:
        eff_remote_dir = spec.remote_dir or self._default_remote_dir()
        _validate_container_target(spec.in_container, eff_remote_dir)
        proj_tag = sanitize_tag_segment(spec.project)
        host_proj = sanitize_hostname_segment(proj_tag, max_len=20)
        art_dir, expected_items = normalize_expected_artifacts(
            artifact_dir=spec.artifact_dir,
            expected=spec.expected_artifacts,
            remote_dir=eff_remote_dir,
        )
        with self.store.locked():
            matched_key, effective_key_path, size_obj = self._validate_preflight(
                region=region,
                size=size,
                image=image,
                ttl_minutes=ttl_minutes,
                ssh_key_id=spec.ssh_key_id,
                allow_multiple=spec.allow_multiple,
            )
            price_hourly, billable_minutes, max_cost = _estimate_lease_cost(
                size_obj, ttl_minutes, self.capability.minimum_billable_minutes
            )
            now = utc_now()
            run_id = _new_run_id()
            ssh_user = self._default_ssh_user()
            record = LeaseRecord(
                run_id=run_id,
                account_scope=self.client.lease_scope(run_id),
                project=proj_tag,
                state=LeaseState.PROVISIONING,
                created_at=format_utc(now),
                ttl_minutes=ttl_minutes,
                ttl_deadline=format_utc(now + timedelta(minutes=ttl_minutes)),
                region=region,
                size=size,
                image=image,
                instance_name=f"lease-{host_proj}-{run_id.lower()}",
                tags=(
                    MANAGED_BY_TAG,
                    f"{PROJECT_TAG_PREFIX}{proj_tag}",
                    f"{RUN_TAG_PREFIX}{run_id}",
                ),
                alt_ssh_port=alt_ssh_port,
                ssh_key_id=matched_key.id if matched_key is not None else None,
                ssh_key_path=str(effective_key_path),
                task_summary=spec.task_summary,
                artifact_dir=str(art_dir) if art_dir is not None else None,
                remote_dir=eff_remote_dir,
                expected_artifacts=expected_items,
                updated_at=format_utc(now),
                in_container=spec.in_container,
                provider=self.provider_name,
                ssh_user=ssh_user,
                price_hourly=price_hourly,
                billable_minutes=billable_minutes,
                max_estimated_cost_usd=max_cost,
            )
            self.store.save(record)
            return record, matched_key

    def plan_provision(
        self,
        spec: ProvisionSpec,
        job: RunJobSpec | None = None,
        *,
        watchdog_enabled: bool = True,
    ) -> dict[str, Any]:
        """Run read-only preflight and estimate max spend with zero provisioning."""
        default_rdir = self._default_remote_dir()
        if job is not None:
            eff_spec, _, art_dir, expected_items = _validate_run_job(
                spec, job, default_remote_dir=default_rdir
            )
        else:
            eff_rdir = spec.remote_dir or default_rdir
            _validate_container_target(spec.in_container, eff_rdir)
            art_dir, expected_items = normalize_expected_artifacts(
                artifact_dir=spec.artifact_dir,
                expected=spec.expected_artifacts,
                remote_dir=eff_rdir,
            )
            eff_spec = replace(spec, remote_dir=eff_rdir)

        res_region = eff_spec.region or self.config.default_region
        res_size = eff_spec.size or self.config.default_size
        res_image = eff_spec.image or self.config.default_image
        res_ttl = (
            self.config.default_ttl_minutes
            if eff_spec.ttl_minutes is None
            else eff_spec.ttl_minutes
        )
        res_alt = _resolve_alt_ssh_port(
            eff_spec.alt_ssh_port,
            self.config.alt_ssh_port,
            supported=self.capability.supports_alt_ssh_port,
        )
        matched_key, effective_key_path, size_obj = self._validate_preflight(
            region=res_region,
            size=res_size,
            image=res_image,
            ttl_minutes=res_ttl,
            ssh_key_id=eff_spec.ssh_key_id,
            allow_multiple=eff_spec.allow_multiple,
        )
        price_hourly, billable_minutes, max_cost = _estimate_lease_cost(
            size_obj, res_ttl, self.capability.minimum_billable_minutes
        )
        return {
            "ok": True,
            "dry_run": True,
            "no_instance_created": True,
            "provider": self.provider_name,
            "verification_tier": self.capability.verification_tier,
            "provision_mode": self.capability.provision_mode,
            "project": sanitize_tag_segment(eff_spec.project),
            "region": res_region,
            "size": size_obj.slug,
            "gpu_model": size_obj.normalized_gpu_model,
            "gpu_count": size_obj.effective_gpu_count,
            "image": res_image,
            "ttl_minutes": res_ttl,
            "billable_minutes": billable_minutes,
            "price_hourly": price_hourly,
            "max_estimated_cost_usd": max_cost,
            "billing_note": self.capability.billing_note,
            "ssh_user": self._default_ssh_user(),
            "ssh_key_path": str(effective_key_path),
            "alt_ssh_port": res_alt,
            "ssh_key_match": matched_key.to_dict() if matched_key else None,
            "in_container": eff_spec.in_container,
            "remote_dir": eff_spec.remote_dir or default_rdir,
            "artifact_dir": str(art_dir) if art_dir is not None else None,
            "expected_artifacts": [item.to_dict() for item in expected_items],
            "watchdog_enabled": watchdog_enabled and self.watchdog_launcher is not None,
        }

    def up_spec(self, spec: ProvisionSpec) -> LeaseRecord:
        """Provision a GPU instance lease from a ProvisionSpec with rollback."""
        res_region = spec.region or self.config.default_region
        res_size = spec.size or self.config.default_size
        res_image = spec.image or self.config.default_image
        res_ttl = (
            self.config.default_ttl_minutes
            if spec.ttl_minutes is None
            else spec.ttl_minutes
        )
        res_alt = _resolve_alt_ssh_port(
            spec.alt_ssh_port,
            self.config.alt_ssh_port,
            supported=self.capability.supports_alt_ssh_port,
        )
        user_data = (
            build_user_data(alt_ssh_port=res_alt)
            if self.capability.supports_cloud_init
            and self.capability.supports_alt_ssh_port
            else None
        )

        record, matched_key = self._reserve_initial_lease(
            spec,
            region=res_region,
            size=res_size,
            image=res_image,
            ttl_minutes=res_ttl,
            alt_ssh_port=res_alt,
        )
        pub_pair = resolve_local_pub_key(
            Path(record.ssh_key_path or self.config.default_ssh_key_path)
        )
        pub_key_text = pub_pair[1] if pub_pair is not None else None
        try:
            with _interrupt_guard():
                instance = self._create_or_recover(
                    record,
                    image=res_image,
                    ssh_key_id=matched_key.id if matched_key is not None else None,
                    user_data=user_data,
                    public_key_text=pub_key_text,
                )
                record = self._update_lease(
                    record,
                    LeaseState.WAITING_ACTIVE,
                    instance_id=instance.id,
                    public_ip=instance.public_ipv4,
                    ssh_port=instance.ssh_port or record.ssh_port,
                    ssh_user=instance.ssh_user or record.ssh_user,
                )
                if self.watchdog_launcher is not None:
                    self.watchdog_launcher(record)
                self._notify_provisioned(record)
                if not spec.wait:
                    return record
                record = self._wait_active(record)
                return self._probe_ssh_port(record)
        except BaseException as exc:
            if (
                isinstance(exc, ProviderAPIError)
                and exc.guidance is not None
                and exc.guidance.error_code == "PROVISION_UNCONFIRMED"
            ):
                # No watchdog exists yet. Retry only the lookup for rollback,
                # never the POST. Keep the failed reservation if still uncertain.
                try:
                    match = self._find_run_instance(record.run_id)
                except ProviderAPIError:
                    raise exc from None
                if match is None:
                    raise
                record = replace(record, instance_id=match.id)
            if self.store.load(record.run_id) is not None:
                rb_err = self._rollback_destroy(record, str(exc) or type(exc).__name__)
                if rb_err is not None:
                    raise LeaseRuntimeError(
                        f"{exc}; ROLLBACK DESTROY FAILED: {rb_err}; "
                        f"run 'amd-gpu-lease destroy {record.run_id} "
                        f"--provider {self.provider_name}'",
                        guidance=FailureGuidance(
                            error_code="ROLLBACK_DESTROY_FAILED",
                            retryable=False,
                            safe_to_provision=False,
                            next_action=(
                                f"Billing risk remains for {record.run_id}. Do NOT "
                                "provision a replacement. Run 'amd-gpu-lease destroy "
                                f"{record.run_id} --provider {self.provider_name} "
                                "--json' and confirm absence in 'amd-gpu-lease "
                                f"status --provider {self.provider_name} --json' "
                                "(or terminate in the provider console)."
                            ),
                        ),
                    ) from exc
                if not isinstance(exc, (KeyboardInterrupt, ProviderAuthError)):
                    code = (
                        exc.guidance.error_code
                        if isinstance(exc, GuidedError)
                        else "PROVISION_ROLLED_BACK"
                    )
                    rb_guidance = FailureGuidance(
                        error_code=code,
                        retryable=True,
                        safe_to_provision=True,
                        next_action=(
                            f"Provisioning failed and {record.run_id} was rolled "
                            "back (404 confirmed). Verify with 'amd-gpu-lease "
                            f"status --provider {self.provider_name} --json' "
                            "before deciding whether to retry."
                        ),
                    )
                    if isinstance(exc, (GuidedError, ProviderAPIError)):
                        exc.guidance = rb_guidance
                    elif isinstance(exc, TimeoutError):
                        raise LeaseTimeoutError(str(exc), guidance=rb_guidance) from exc
                    elif isinstance(exc, RuntimeError):
                        raise LeaseRuntimeError(str(exc), guidance=rb_guidance) from exc
            raise

    def up(
        self,
        *,
        project: str,
        region: str | None = None,
        size: str | None = None,
        image: str | None = None,
        ttl_minutes: int | None = None,
        ssh_key_id: int | str | None = None,
        alt_ssh_port: int | None | _UnsetType = UNSET,
        allow_multiple: bool = False,
        wait: bool = True,
    ) -> LeaseRecord:
        """Provision a single GPU instance lease with fail-closed rollback."""
        return self.up_spec(
            ProvisionSpec(
                project=project,
                region=region,
                size=size,
                image=image,
                ttl_minutes=ttl_minutes,
                ssh_key_id=ssh_key_id,
                alt_ssh_port=alt_ssh_port,
                allow_multiple=allow_multiple,
                wait=wait,
            )
        )

    def _notify_provisioned(self, record: LeaseRecord) -> None:
        """Run the optional provisioned hook; it must never block provisioning."""
        if self.on_provisioned is None:
            return
        try:
            self.on_provisioned(record)
        except Exception as exc:
            self.warnings.append(f"on_provisioned hook failed: {exc}")

    def watchdog(self, run_id: str, *, poll_s: float = 30.0) -> str:
        """Destroy the lease once its TTL elapses; stop early if it is gone."""
        while True:
            lease = self.store.load(run_id)
            if lease is None:
                return "gone"
            remaining = _remaining_ttl_seconds(lease)
            if remaining <= 0:
                self.destroy(run_id)
                return "destroyed"
            self._sleep(min(poll_s, max(1.0, remaining)))

    def _rollback_destroy(self, record: LeaseRecord, reason: str) -> str | None:
        try:
            self._update_lease(record, LeaseState.FAILED, last_error=reason)
            self.destroy(record.run_id, skip_salvage=True)
            return None
        except BaseException as exc:
            return str(exc) or type(exc).__name__

    def _resolve_destroy_target(
        self, target: str | int
    ) -> tuple[LeaseRecord | None, int | str | None]:
        target_str = str(target)
        for lease in self.store.list_active(provider=self.provider_name):
            if lease.run_id == target_str or (
                lease.instance_id is not None and str(lease.instance_id) == target_str
            ):
                return lease, lease.instance_id
        if target_str.isdigit():
            return None, int(target_str)
        if (
            self.provider_name not in {"devcloud", "digitalocean"}
            and target_str.strip()
        ):
            return None, target_str.strip()
        raise LeaseValueError(
            f"No active lease or instance ID on {self.provider_name} "
            f"matches {target!r}",
            guidance=FailureGuidance(
                error_code="TARGET_NOT_FOUND",
                retryable=False,
                safe_to_provision=False,
                next_action=(
                    f"Run 'amd-gpu-lease status --provider {self.provider_name} "
                    "--json' to inspect exact run_id and instance_id values."
                ),
            ),
        )

    def _sync_container_to_host_best_effort(
        self,
        *,
        host: str | None,
        port: int,
        key_path: Path,
        container: str | None,
        remote_dir: str,
        user: str | None = None,
    ) -> None:
        """Pull incremental container outputs to host remote_dir on timeout/watchdog."""
        if not host or not container:
            return
        name = shlex.quote(container)
        rdir = shlex.quote(remote_dir)
        with contextlib.suppress(Exception):
            self._run_ssh_cmd(
                host,
                port,
                f"mkdir -p {rdir} && "
                f"docker cp {name}:{rdir}/. {rdir} 2>/dev/null || true",
                key_path=key_path,
                timeout_s=15.0,
                user=user,
            )

    def _salvage_before_delete(
        self,
        lease: LeaseRecord | None,
        instance_id: int | str,
        *,
        salvage_dir: Path | None,
        salvage_items: tuple[ExpectedArtifact, ...],
    ) -> tuple[LeaseRecord | None, ArtifactAuditReport | None]:
        if lease is not None:
            combined = merge_expected_artifacts(lease.expected_artifacts, salvage_items)
            if not combined or (lease.artifact_audit is not None and not salvage_items):
                return lease, lease.artifact_audit
            target_dir = salvage_dir or (
                Path(lease.artifact_dir) if lease.artifact_dir else None
            )
            if target_dir is None:
                return lease, lease.artifact_audit
            key_path = Path(lease.ssh_key_path or self.config.default_ssh_key_path)
            failed_state = lease.state in {LeaseState.FAILED, LeaseState.DESTROY_FAILED}
            is_salvage = failed_state or lease.is_expired()
            reason = lease.last_error or ("TTL expired" if lease.is_expired() else None)
            lease = self._update_lease(lease, LeaseState.HARVESTING)
            self._sync_container_to_host_best_effort(
                host=lease.public_ip,
                port=lease.ssh_port,
                key_path=key_path,
                container=lease.in_container,
                remote_dir=lease.remote_dir,
                user=lease.ssh_user,
            )
            audit = harvest_expected_artifacts(
                self.executor,
                host=lease.public_ip,
                port=lease.ssh_port,
                key_path=key_path,
                artifact_dir=target_dir,
                expected=combined,
                salvage_mode=is_salvage,
                job_failed_reason=reason,
                per_item_timeout_s=30.0,
                user=lease.ssh_user,
            )
            lease = self._update_lease(
                lease, LeaseState.DESTROYING, artifact_audit=audit
            )
            return lease, audit

        if not salvage_items or salvage_dir is None:
            return None, None
        host: str | None = None
        ssh_port = 22
        ssh_user = self.config.ssh_user or self.capability.default_ssh_user
        try:
            inst = self.client.get_instance(instance_id)
            host = inst.public_ipv4
            ssh_port = inst.ssh_port or 22
            ssh_user = inst.ssh_user or ssh_user
            if host and self.config.alt_ssh_port and ssh_port == 22:
                r22 = self._probe(
                    host,
                    ssh_port=22,
                    proxy=self.config.ssh_proxy,
                    timeout_s=2.0,
                    check_http=False,
                )
                if r22.verdict != ConnectivityVerdict.SSH_READY:
                    ssh_port = self.config.alt_ssh_port
        except ProviderAPIError:
            host = None
        audit = harvest_expected_artifacts(
            self.executor,
            host=host,
            port=ssh_port,
            key_path=self.config.default_ssh_key_path,
            artifact_dir=salvage_dir,
            expected=salvage_items,
            salvage_mode=True,
            per_item_timeout_s=30.0,
            user=ssh_user,
        )
        return None, audit

    def _safe_salvage(
        self,
        lease: LeaseRecord | None,
        instance_id: int | str,
        *,
        salvage_dir: Path | None,
        salvage_items: tuple[ExpectedArtifact, ...],
    ) -> tuple[LeaseRecord | None, ArtifactAuditReport | None, BaseException | None]:
        """Run salvage but never let it block deletion; return any deferred error."""
        try:
            new_lease, audit = self._salvage_before_delete(
                lease,
                instance_id,
                salvage_dir=salvage_dir,
                salvage_items=salvage_items,
            )
        except (Exception, KeyboardInterrupt) as exc:
            return lease, None, exc
        return new_lease, audit, None

    def _delete_and_confirm(
        self, lease: LeaseRecord | None, instance_id: int | str, timeout_s: float
    ) -> None:
        with _defer_signals():
            try:
                self.client.delete_instance(instance_id)
                self._confirm_instance_404(instance_id, timeout_s=timeout_s)
            except BaseException as exc:
                if lease is not None:
                    self._update_lease(
                        lease,
                        LeaseState.DESTROY_FAILED,
                        last_error=str(exc) or type(exc).__name__,
                    )
                if isinstance(exc, KeyboardInterrupt):
                    raise
                target_ref = lease.run_id if lease is not None else str(instance_id)
                retryable = isinstance(exc, TimeoutError) or (
                    isinstance(exc, ProviderAPIError) and _is_transient_api_error(exc)
                )
                if isinstance(exc, ProviderAPIError) and exc.status_code in {401, 403}:
                    recovery = "Restore credentials and read/delete permissions before"
                elif retryable:
                    recovery = "Retry"
                else:
                    recovery = "Resolve the provider error before"
                raise LeaseRuntimeError(
                    f"Failed to confirm 404 destruction of instance "
                    f"{instance_id} on {self.provider_name}: {exc}",
                    guidance=FailureGuidance(
                        error_code="DESTROY_UNCONFIRMED",
                        retryable=retryable,
                        safe_to_provision=False,
                        next_action=(
                            f"Billing risk remains for {target_ref}. {recovery} "
                            f"'amd-gpu-lease destroy {target_ref} --provider "
                            f"{self.provider_name} --json' and confirm absence in "
                            f"'amd-gpu-lease status --provider {self.provider_name} "
                            "--json' (or terminate in the provider console)."
                        ),
                    ),
                ) from exc

    def destroy(
        self,
        target: str | int,
        *,
        confirm_timeout_s: float = 90.0,
        salvage_dir: Path | None = None,
        salvage_artifacts: Sequence[ExpectedArtifact | str] = (),
        skip_salvage: bool = False,
        confirm_absent: bool = False,
    ) -> LeaseRecord | dict[str, Any]:
        """Destroy and confirm 404, or attest an unresolved run created no instance."""
        lease, instance_id = self._resolve_destroy_target(target)
        if confirm_absent and (
            lease is None
            or instance_id is not None
            or not (
                lease.state == LeaseState.FAILED
                or (lease.state == LeaseState.PROVISIONING and lease.is_expired())
            )
        ):
            raise ValueError(
                "--confirm-absent requires a failed or expired provisioning run "
                "with no instance ID"
            )
        if lease is not None and (instance_id is not None or confirm_absent):
            self._require_cleanup_scope(lease)
        eff_salvage_dir = salvage_dir or (
            Path(lease.artifact_dir) if lease and lease.artifact_dir else None
        )
        _, parsed_salvage = normalize_expected_artifacts(
            artifact_dir=eff_salvage_dir,
            expected=salvage_artifacts,
            remote_dir=(
                lease.remote_dir if lease is not None else self._default_remote_dir()
            ),
        )
        if lease is not None and instance_id is None:
            match = self._find_run_instance(lease.run_id)
            if match is None:
                if confirm_absent:
                    return self._update_lease(lease, LeaseState.FAILED, archive=True)
                # Only suggest --confirm-absent if it could verify this account.
                self._require_cleanup_scope(lease)
            if confirm_absent or match is None:
                reason = "an instance was found" if match else "no instance visible yet"
                raise LeaseRuntimeError(
                    f"Creation unconfirmed for {lease.run_id}: {reason}",
                    guidance=self._unconfirmed_guidance(lease.run_id),
                )
            instance_id = match.id
            lease = self._update_lease(
                lease, LeaseState.DESTROYING, instance_id=instance_id
            )
        if instance_id is None:
            raise RuntimeError(f"Unable to resolve instance_id for {target!r}")

        audit_report: ArtifactAuditReport | None = None
        salvage_exc: BaseException | None = None
        if not skip_salvage:
            with _interrupt_guard():
                lease, audit_report, salvage_exc = self._safe_salvage(
                    lease,
                    instance_id,
                    salvage_dir=eff_salvage_dir,
                    salvage_items=parsed_salvage,
                )
        salvage_note = _salvage_note(salvage_exc)
        if lease is not None:
            lease = (
                self._update_lease(
                    lease, LeaseState.DESTROYING, last_error=salvage_note
                )
                if salvage_note
                else self._update_lease(lease, LeaseState.DESTROYING)
            )

        self._delete_and_confirm(lease, instance_id, confirm_timeout_s)
        final = (
            self._update_lease(
                lease,
                LeaseState.DESTROYED,
                archive=True,
                destroyed_at=format_utc(utc_now()),
            )
            if lease is not None
            else None
        )
        if isinstance(salvage_exc, KeyboardInterrupt):
            raise salvage_exc
        if final is not None:
            return final
        return {
            "provider": self.provider_name,
            "instance_id": instance_id,
            "state": LeaseState.DESTROYED.value,
            "confirmed_404": True,
            "artifact_audit": audit_report.to_dict() if audit_report else None,
            "salvage_error": salvage_note,
        }

    def _confirm_instance_404(
        self, instance_id: int | str, *, timeout_s: float
    ) -> None:
        deadline = self._clock() + timeout_s
        last_error: str | None = None
        while True:
            try:
                info, last_error = self._poll_instance(instance_id, deadline)
            except ProviderNotFoundError:
                return
            del info
            if self._clock() >= deadline:
                suffix = f" (last error: {last_error})" if last_error else ""
                raise TimeoutError(
                    f"Instance {instance_id} still exists after {timeout_s}s{suffix}"
                )
            self._sleep(min(2.0, max(0.2, deadline - self._clock())))

    def _classify_reap_targets(
        self, report: ReconcileReport, *, include_active: bool
    ) -> tuple[list[LeaseRecord], list[str | int], list[str]]:
        stale_set = set(report.stale_local_run_ids)
        stale_leases: list[LeaseRecord] = []
        destroy_targets: list[str | int] = []
        skipped_active: list[str] = []

        for lease in report.active_leases:
            if lease.instance_id is not None:
                self._require_cleanup_scope(lease, report.cloud_instances)
            if lease.run_id in stale_set and lease.instance_id is not None:
                # A list omission can be temporary. Only a direct lookup can
                # confirm absence. Finish all lookups before mutating any lease.
                try:
                    live = self.client.get_instance(lease.instance_id)
                except ProviderNotFoundError:
                    stale_leases.append(lease)
                    continue
                if str(live.id) != str(lease.instance_id):
                    raise ProviderAPIError(None, "Unexpected instance ID during reap")
            if (
                include_active
                or lease.is_expired()
                or lease.state
                in {LeaseState.FAILED, LeaseState.DESTROY_FAILED, LeaseState.DESTROYING}
            ):
                destroy_targets.append(lease.run_id)
            else:
                skipped_active.append(lease.run_id)

        targeted_runs = {str(t) for t in destroy_targets}
        cloud_by_id = {str(d.id): d for d in report.cloud_instances}
        for orphan_id in report.orphan_cloud_instance_ids:
            inst = cloud_by_id.get(str(orphan_id))
            if inst is not None and inst.run_tag in targeted_runs:
                continue
            destroy_targets.append(orphan_id)
        return stale_leases, destroy_targets, skipped_active

    def _other_project_reapables(
        self, report: ReconcileReport, scope_project: str
    ) -> tuple[int, list[str]]:
        all_leases = self.store.list_active(provider=self.provider_name)
        cloud_ids = {str(d.id) for d in report.cloud_instances}
        now = utc_now()
        projects: set[str] = set()
        count = 0
        for lease in all_leases:
            if lease.project == scope_project:
                continue
            if (lease.instance_id is None or str(lease.instance_id) in cloud_ids) and (
                lease.is_expired(now)
                or lease.state
                in {
                    LeaseState.FAILED,
                    LeaseState.DESTROY_FAILED,
                    LeaseState.DESTROYING,
                }
            ):
                count += 1
                projects.add(lease.project)
        for inst in _orphan_instances(all_leases, report.cloud_instances):
            if not project_tag_matches(inst.project_tag, scope_project):
                count += 1
                projects.add(inst.project_tag or "unknown")
        return count, sorted(projects)

    def reap(
        self,
        *,
        project: str | None = None,
        all_projects: bool = False,
        include_active: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Destroy expired, failed, or orphaned managed leases and instances."""
        scope_project = None if all_projects else project
        report = self.status(project=scope_project)
        stale_leases, destroy_targets, skipped_active = self._classify_reap_targets(
            report, include_active=include_active
        )
        other_count = 0
        other_projects: list[str] = []
        if report.project_filter is not None:
            other_count, other_projects = self._other_project_reapables(
                report, report.project_filter
            )
        destroyed: list[str | int] = []
        errors: list[dict[str, Any]] = []
        if not dry_run:
            for lease in stale_leases:
                self._update_lease(
                    lease,
                    LeaseState.DESTROYED,
                    archive=True,
                    destroyed_at=format_utc(utc_now()),
                )
            for target in destroy_targets:
                try:
                    self.destroy(target)
                    destroyed.append(target)
                except Exception as exc:
                    g = classify_failure(
                        exc, provider=self.provider_name, subcommand="reap"
                    )
                    errors.append(
                        {"target": str(target), "error": str(exc), **g.to_dict()}
                    )
        payload: dict[str, Any] = {
            "ok": not errors,
            "provider": self.provider_name,
            "dry_run": dry_run,
            "scope_project": report.project_filter,
            "stale_archived": [lease.run_id for lease in stale_leases],
            "destroy_targets": [str(t) for t in destroy_targets],
            "destroyed": [str(t) for t in destroyed],
            "skipped_active": skipped_active,
            "other_projects_reapable_count": other_count,
            "other_projects_with_reapable": other_projects,
            "errors": errors,
        }
        if errors:
            retry_targets = [e["target"] for e in errors if e["retryable"]]
            if len(errors) == 1:
                next_action = errors[0]["next_action"]
            else:
                next_action = "Billing risk remains. Follow each errors[].next_action."
                if retry_targets:
                    next_action += (
                        f" Retry only {', '.join(retry_targets)} using "
                        "'amd-gpu-lease destroy <target> "
                        f"--provider {self.provider_name} --json' for each target."
                    )
                next_action += (
                    f" Verify with 'amd-gpu-lease status --provider "
                    f"{self.provider_name} --json'."
                )
            reap_guidance = FailureGuidance(
                error_code=(
                    errors[0]["error_code"]
                    if len(errors) == 1
                    else "REAP_PARTIAL_FAILURE"
                ),
                retryable=len(retry_targets) == len(errors),
                safe_to_provision=False,
                next_action=next_action,
            )
            payload.update(reap_guidance.to_dict())
        return payload

    @contextmanager
    def lease(self, provision: ProvisionSpec) -> Generator[LeaseRecord]:
        """Context manager guaranteeing pre-destroy salvage and 404 destruction."""
        record = self.up_spec(replace(provision, wait=True))
        try:
            with _interrupt_guard():
                yield record
        except BaseException as exc:
            latest = self.store.load(record.run_id) or record
            record = self._update_lease(
                latest,
                LeaseState.FAILED,
                last_error=str(exc) or type(exc).__name__,
            )
            raise
        finally:
            self.destroy(record.run_id)

    def _wait_ssh_auth(self, record: LeaseRecord) -> LeaseRecord:
        if not record.public_ip:
            raise RuntimeError("Missing public_ip for SSH connection")
        key_path = Path(record.ssh_key_path or self.config.default_ssh_key_path)
        remaining = _remaining_ttl_seconds(record)
        if remaining <= 0:
            raise TimeoutError("Lease TTL expired before SSH authentication")
        wait_budget = max(15.0, min(120.0, remaining))
        if self._wait_for_ssh_exec(
            record.public_ip,
            record.ssh_port,
            key_path=key_path,
            timeout_s=wait_budget,
            user=record.ssh_user,
        ):
            return record
        if (
            record.alt_ssh_port
            and record.ssh_port != record.alt_ssh_port
            and self._wait_for_ssh_exec(
                record.public_ip,
                record.alt_ssh_port,
                key_path=key_path,
                timeout_s=min(60.0, wait_budget),
                user=record.ssh_user,
            )
        ):
            return self._update_lease(
                record, LeaseState.RUNNING, ssh_port=record.alt_ssh_port
            )
        raise TimeoutError(f"SSH auth failed on {record.public_ip}:{record.ssh_port}")

    def _prepare_remote_command(
        self, public_ip: str, record: LeaseRecord, job: RunJobSpec, key_path: Path
    ) -> str:
        eff_remote_dir = job.remote_dir or record.remote_dir
        if job.upload_path is not None or job.script_path is not None:
            mk_res = self._run_ssh_cmd(
                public_ip,
                record.ssh_port,
                f"mkdir -p {shlex.quote(eff_remote_dir)}",
                key_path=key_path,
                timeout_s=30.0,
                user=record.ssh_user,
            )
            if mk_res.returncode != 0:
                raise RuntimeError(f"Failed creating remote_dir: {mk_res.stderr}")
        if job.upload_path is not None:
            self._upload_exec(
                public_ip,
                record.ssh_port,
                job.upload_path,
                eff_remote_dir,
                key_path=key_path,
                timeout_s=120.0,
                user=record.ssh_user,
            )

        remote_cmd = job.command or ""
        if job.script_path is not None:
            remote_script = f"{eff_remote_dir.rstrip('/')}/{job.script_path.name}"
            self._upload_exec(
                public_ip,
                record.ssh_port,
                job.script_path,
                remote_script,
                key_path=key_path,
                timeout_s=60.0,
                user=record.ssh_user,
            )
            quoted = shlex.quote(remote_script)
            run_script = f"chmod +x {quoted} && bash {quoted}"
            remote_cmd = f"{run_script} && {job.command}" if job.command else run_script
        eff_in_container = job.in_container or record.in_container
        if eff_in_container is not None:
            remote_cmd = _wrap_in_container(
                eff_in_container, eff_remote_dir, remote_cmd
            )
        return remote_cmd

    def _execute_remote_job(
        self, record: LeaseRecord, job: RunJobSpec
    ) -> tuple[LeaseRecord, RemoteRunResult]:
        record = self._update_lease(record, LeaseState.RUNNING)
        record = self._wait_ssh_auth(record)
        public_ip = record.public_ip
        if not public_ip:
            raise RuntimeError("Missing public_ip after SSH wait")
        key_path = Path(record.ssh_key_path or self.config.default_ssh_key_path)

        remote_cmd = self._prepare_remote_command(public_ip, record, job, key_path)
        remaining = _remaining_ttl_seconds(record)
        if remaining <= 0:
            raise TimeoutError("Lease TTL expired before remote command execution")
        exec_timeout = max(10.0, remaining - 60.0) if remaining > 70.0 else remaining
        remote_res = self._run_ssh_cmd(
            public_ip,
            record.ssh_port,
            remote_cmd,
            key_path=key_path,
            timeout_s=exec_timeout,
            user=record.ssh_user,
        )
        return record, remote_res

    def _harvest_job_outputs(
        self,
        record: LeaseRecord,
        job: RunJobSpec,
        art_dir: Path | None,
        expected_items: tuple[ExpectedArtifact, ...],
        job_failed_reason: str | None,
    ) -> tuple[LeaseRecord, ArtifactAuditReport | None, str | None]:
        if not expected_items or art_dir is None:
            return record, None, None
        record = self._update_lease(record, LeaseState.HARVESTING)
        key_path = Path(record.ssh_key_path or self.config.default_ssh_key_path)
        eff_in_container = job.in_container or record.in_container
        if eff_in_container and job_failed_reason is not None:
            self._sync_container_to_host_best_effort(
                host=record.public_ip,
                port=record.ssh_port,
                key_path=key_path,
                container=eff_in_container,
                remote_dir=job.remote_dir or record.remote_dir,
                user=record.ssh_user,
            )
        audit = harvest_expected_artifacts(
            self.executor,
            host=record.public_ip,
            port=record.ssh_port,
            key_path=key_path,
            artifact_dir=art_dir,
            expected=expected_items,
            salvage_mode=(job_failed_reason is not None),
            job_failed_reason=job_failed_reason,
            per_item_timeout_s=60.0 if job_failed_reason is None else 30.0,
            user=record.ssh_user,
        )
        record = self._update_lease(record, LeaseState.HARVESTING, artifact_audit=audit)
        pull_target = job.pull_local.resolve() if job.pull_local else None
        pull_ok = pull_target is not None and any(
            item.status == ArtifactItemStatus.PRESENT
            and Path(item.local_path).resolve() == pull_target
            for item in audit.items
        )
        has_present = any(
            item.status == ArtifactItemStatus.PRESENT for item in audit.items
        )
        pulled_to = (
            str(job.pull_local)
            if pull_ok and job.pull_local is not None
            else (str(art_dir) if has_present else None)
        )
        return record, audit, pulled_to

    def _run_local_verify(
        self,
        verify_cmd: str,
        record: LeaseRecord,
        audit: ArtifactAuditReport | None,
    ) -> tuple[
        bool, int, str, str, str | None, LeaseRecord, ArtifactAuditReport | None
    ]:
        rc, out, err, timed_out = run_process_bounded(
            ["/bin/sh", "-c", verify_cmd],
            timeout_s=120.0,
        )
        if rc == 0 and not timed_out:
            return True, rc, out, err, None, record, audit
        reason = (
            "Local verify timed out (rc=124)" if timed_out else f"Local verify rc={rc}"
        )
        if audit is not None:
            audit = apply_verification_failure(audit, reason)
            record = self._update_lease(record, record.state, artifact_audit=audit)
        return False, rc, out, err, reason, record, audit

    def run_ephemeral(self, provision: ProvisionSpec, job: RunJobSpec) -> RunOutcome:
        """Run a full closed-loop ephemeral GPU job and guarantee cleanup."""
        eff_provision, eff_job, art_dir, expected_items = _validate_run_job(
            provision, job, default_remote_dir=self._default_remote_dir()
        )
        record = self.up_spec(eff_provision)
        remote_res: RemoteRunResult | None = None
        pulled_to: str | None = None
        audit: ArtifactAuditReport | None = None
        verify_rc: int | None = None
        verify_out = ""
        verify_err = ""
        job_ok = False
        err_msg: str | None = None
        kept = False
        interrupted = False

        try:
            with _interrupt_guard() as sig_state:
                try:
                    record, remote_res = self._execute_remote_job(record, eff_job)
                    if remote_res.timed_out:
                        err_msg = "Remote command timed out (rc=124)"
                    elif remote_res.returncode != 0:
                        err_msg = f"Remote rc={remote_res.returncode}"
                    else:
                        job_ok = True
                    interrupted = sig_state["interrupted"]
                except BaseException as exc:
                    err_msg = str(exc) or type(exc).__name__
                    if isinstance(exc, KeyboardInterrupt):
                        interrupted = True

                try:
                    record, audit, pulled_to = self._harvest_job_outputs(
                        record, eff_job, art_dir, expected_items, err_msg
                    )
                    if (
                        job_ok
                        and audit is not None
                        and audit.status != ArtifactAuditStatus.COMPLETE
                    ):
                        job_ok = False
                        err_msg = audit.disclosure
                    if job_ok and eff_job.verify_command:
                        (
                            job_ok,
                            verify_rc,
                            verify_out,
                            verify_err,
                            err_msg,
                            record,
                            audit,
                        ) = self._run_local_verify(
                            eff_job.verify_command, record, audit
                        )
                except KeyboardInterrupt:
                    interrupted = True
                    job_ok = False
                    if not err_msg:
                        err_msg = "Interrupted during harvest/verify"
        finally:
            should_keep = eff_job.keep_on_failure and not job_ok and not interrupted
            if should_keep:
                kept = True
            else:
                destroyed = self.destroy(record.run_id, skip_salvage=True)
                if isinstance(destroyed, LeaseRecord):
                    record = destroyed

        failure: FailureGuidance | None = None
        if not job_ok:
            if kept:
                failure = FailureGuidance(
                    error_code="JOB_FAILED_KEPT_FOR_DEBUG",
                    retryable=False,
                    safe_to_provision=False,
                    next_action=(
                        f"Debug lease {record.run_id} remains active until "
                        f"{record.ttl_deadline}. Inspect via SSH and run "
                        f"'amd-gpu-lease destroy {record.run_id} --provider "
                        f"{self.provider_name} --json' when finished."
                    ),
                )
            elif record.state != LeaseState.DESTROYED:
                failure = FailureGuidance(
                    error_code="DESTROY_UNCONFIRMED",
                    retryable=True,
                    safe_to_provision=False,
                    next_action=(
                        f"Teardown is unconfirmed for {record.run_id}. Run "
                        f"'amd-gpu-lease destroy {record.run_id} --provider "
                        f"{self.provider_name} --json' and check 'amd-gpu-lease "
                        f"status --provider {self.provider_name} --json'."
                    ),
                )
            else:
                if interrupted:
                    code, retryable = "INTERRUPTED", False
                elif remote_res is not None and remote_res.timed_out:
                    code, retryable = "REMOTE_TIMEOUT", True
                elif remote_res is not None and remote_res.returncode != 0:
                    code, retryable = "REMOTE_COMMAND_FAILED", False
                elif verify_rc is not None and verify_rc != 0:
                    code, retryable = "LOCAL_VERIFY_FAILED", False
                elif audit is not None and audit.status != ArtifactAuditStatus.COMPLETE:
                    code, retryable = "ARTIFACT_INCOMPLETE", False
                else:
                    code, retryable = "JOB_FAILED", False
                failure = FailureGuidance(
                    error_code=code,
                    retryable=retryable,
                    safe_to_provision=True,
                    next_action=(
                        f"Lease {record.run_id} was destroyed (confirmed 404). "
                        "Inspect remote output and salvaged artifacts, fix the "
                        "workload, and re-preview with '--dry-run' before "
                        "starting another paid run."
                    ),
                )

        return RunOutcome(
            ok=job_ok,
            lease=record,
            remote_result=remote_res,
            pulled_to=pulled_to,
            artifact_status=audit.status
            if audit
            else ArtifactAuditStatus.NOT_REQUESTED,
            artifact_audit=audit,
            verify_returncode=verify_rc,
            verify_stdout=verify_out,
            verify_stderr=verify_err,
            kept_for_debug=kept,
            error=err_msg,
            failure=failure,
        )
