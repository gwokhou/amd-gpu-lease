# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for amd-gpu-lease (multi-provider AMD GPU lease CLI)."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from collections.abc import Callable, Sequence
from copy import copy
from importlib.resources import files
from pathlib import Path
from typing import Any

from amd_gpu_lease import __version__
from amd_gpu_lease.catalog_service import (
    CatalogService,
    OfferQuery,
    make_catalog_http_server,
)
from amd_gpu_lease.config import (
    load_config,
    load_token,
    upsert_credentials_env,
)
from amd_gpu_lease.http_client import ProviderAuthError, redact_diagnostics
from amd_gpu_lease.models import (
    DEFAULT_PROVIDER,
    FailureGuidance,
    sanitize_tag_segment,
)
from amd_gpu_lease.providers import (
    PROVIDER_TOKEN_GUIDES,
    build_provider_client,
    get_provider_capability,
    list_provider_names,
)
from amd_gpu_lease.runtime import build_manager as _build_manager
from amd_gpu_lease.state_machine import (
    UNSET,
    LeaseManager,
    ProvisionSpec,
    RunJobSpec,
    classify_failure,
)
from amd_gpu_lease.store import LeaseStore


def default_project_name(cwd: Path | None = None) -> str:
    """Derive a sanitized project tag from git root or current directory."""
    start = (cwd or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return sanitize_tag_segment(candidate.name)
    return sanitize_tag_segment(start.name)


def _add_provider_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default=None,
        choices=list_provider_names(),
        help="Cloud GPU provider backend (defaults to config/env or devcloud)",
    )


def _add_provision_flags(parser: argparse.ArgumentParser) -> None:
    _add_provider_flag(parser)
    parser.add_argument("--project", default=None, help="Project tag name")
    parser.add_argument("--region", default=None, help="Provider region/DC slug")
    parser.add_argument("--size", default=None, help="GPU instance/plan slug")
    parser.add_argument("--image", default=None, help="OS/container image slug or ID")
    parser.add_argument("--ttl", type=int, default=None, help="Lease TTL in minutes")
    parser.add_argument(
        "--ssh-key-id", default=None, help="Cloud SSH key ID (integer or UUID)"
    )
    parser.add_argument(
        "--alt-ssh-port",
        type=int,
        default=None,
        help="Alternate SSH port opened via cloud-init (0 to disable)",
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Allow provisioning even if another managed instance is active",
    )
    parser.add_argument(
        "--no-watchdog",
        action="store_true",
        help="Do not start the detached TTL-expiry destroy watchdog",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate preflight and estimate max spend without creating an instance",
    )


def _add_manifest_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task",
        default=None,
        help="Auditable description of the cloud GPU task intent",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Local directory for expected and salvaged artifacts",
    )
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        help=(
            "Expected artifact ([local_rel=]remote_path[:optional]); repeatable "
            "(requires --artifact-dir)"
        ),
    )


def build_parser(*, prog: str = "amd-gpu-lease") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Fail-closed multi-provider AMD GPU lease manager, real-time catalog "
            "service, and CLI"
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_skill = sub.add_parser("skill", help="Read this CLI's agent guides offline")
    p_skill.add_argument(
        "topic",
        nargs="?",
        choices=("discovery", "run", "interactive", "sdk", "recovery", "providers"),
        help="Show a workflow guide (default: overview and safety checks)",
    )

    p_prov = sub.add_parser(
        "providers",
        help="List supported AMD GPU cloud providers, GPU families, and config status",
    )
    p_prov.add_argument("--json", action="store_true", help="Emit JSON output")

    p_init = sub.add_parser(
        "init",
        help="Show minimal token scopes, save credentials (0600), and verify scopes",
    )
    _add_provider_flag(p_init)
    p_init.add_argument(
        "--print-scopes",
        action="store_true",
        help="Print portal URL and minimal token scope checklist without prompting",
    )
    p_init.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip read-only API verification after saving credentials",
    )
    p_init.add_argument("--json", action="store_true", help="Emit JSON output")

    p_off = sub.add_parser(
        "offers",
        help="Query live AMD GPU offers across configured providers in real time",
    )
    p_off.add_argument(
        "--provider",
        action="append",
        default=[],
        help="Provider name(s) to query (repeatable or comma-separated)",
    )
    p_off.add_argument(
        "--gpu", default=None, help="Filter by GPU model (e.g. MI300X, MI325X, MI355X)"
    )
    topo_group = p_off.add_mutually_exclusive_group()
    topo_group.add_argument(
        "--single-gpu", action="store_true", help="Return only single-GPU (1x) offers"
    )
    topo_group.add_argument(
        "--multi-gpu", action="store_true", help="Return only multi-GPU (>=2x) offers"
    )
    p_off.add_argument(
        "--min-gpus", type=int, default=None, help="Minimum GPU count per instance"
    )
    p_off.add_argument(
        "--max-gpus", type=int, default=None, help="Maximum GPU count per instance"
    )
    p_off.add_argument("--region", default=None, help="Filter by region/DC slug")
    p_off.add_argument(
        "--max-price",
        type=float,
        default=None,
        help="Maximum total hourly price in USD",
    )
    p_off.add_argument(
        "--all-gpus",
        action="store_true",
        help="Include non-AMD GPUs from multi-vendor clouds",
    )
    p_off.add_argument(
        "--include-unavailable",
        action="store_true",
        help="Include currently out-of-stock plans",
    )
    p_off.add_argument(
        "--sort",
        default="price_hourly",
        choices=("price_hourly", "price_per_gpu", "vram", "gpu_count"),
        help="Sort order for matching offers (default: price_hourly)",
    )
    p_off.add_argument(
        "--cache-ttl",
        type=float,
        default=60.0,
        help="In-process cache TTL in seconds (default: 60)",
    )
    p_off.add_argument(
        "--refresh", action="store_true", help="Bypass cache and query provider APIs"
    )
    p_off.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 for an incomplete query or no matches, preserving partial results",
    )
    p_off.add_argument("--json", action="store_true", help="Emit JSON output")

    p_srv = sub.add_parser(
        "serve-catalog",
        help="Run a zero-dependency local HTTP JSON server for live GPU queries",
    )
    p_srv.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind interface (default: 127.0.0.1 loopback only)",
    )
    p_srv.add_argument(
        "--port", type=int, default=8765, help="HTTP listen port (default: 8765)"
    )
    p_srv.add_argument(
        "--cache-ttl",
        type=float,
        default=60.0,
        help="Per-provider inventory cache TTL in seconds (default: 60)",
    )
    p_srv.add_argument(
        "--provider",
        action="append",
        default=[],
        help="Default provider(s) served by /v1/offers (repeatable or comma-separated)",
    )
    p_srv.add_argument(
        "--json",
        action="store_true",
        help="Emit startup banner as JSON (default for serve-catalog)",
    )

    p_doc = sub.add_parser("doctor", help="Verify token, endpoint, quota, and SSH key")
    _add_provider_flag(p_doc)
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_cat = sub.add_parser("catalog", help="List GPU sizes, regions, images, and keys")
    _add_provider_flag(p_cat)
    p_cat.add_argument(
        "--all-images",
        action="store_true",
        help="Show all provider images instead of filtering to ROCm/AI images",
    )
    p_cat.add_argument("--json", action="store_true", help="Emit JSON output")

    p_stat = sub.add_parser("status", help="Reconcile local leases and cloud instances")
    _add_provider_flag(p_stat)
    p_stat.add_argument(
        "--project", default=None, help="Filter active leases to a single project tag"
    )
    p_stat.add_argument(
        "--run-id",
        default=None,
        help="Inspect a single active or archived lease run_id",
    )
    p_stat.add_argument(
        "--compact",
        action="store_true",
        help=(
            "Emit a compact resume summary "
            "(identity, remaining TTL, artifacts, teardown)"
        ),
    )
    p_stat.add_argument("--json", action="store_true", help="Emit JSON output")

    p_up = sub.add_parser("up", help="Provision a GPU instance lease")
    _add_provision_flags(p_up)
    _add_manifest_flags(p_up)
    p_up.add_argument(
        "--remote-dir",
        default=None,
        help=(
            "Remote working directory "
            "(default: /root/lease_job or /home/<user>/lease_job)"
        ),
    )
    p_up.add_argument(
        "--in-container",
        default=None,
        help="Docker container name for pre-destroy artifact sync (e.g. rocm)",
    )
    p_up.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after POST without waiting for active IP and SSH",
    )
    p_up.add_argument("--json", action="store_true", help="Emit JSON output")

    p_dest = sub.add_parser("destroy", help="Destroy instance and confirm HTTP 404")
    _add_provider_flag(p_dest)
    p_dest.add_argument("target", help="Lease run_id or provider instance ID")
    p_dest.add_argument(
        "--confirm-absent",
        action="store_true",
        help="Release an unconfirmed run only after verifying in the provider "
        "console that no instance was created. Never deletes an instance.",
    )
    p_dest.add_argument(
        "--salvage-dir",
        type=Path,
        default=None,
        help="Override or ad-hoc local directory for pre-destroy artifact salvage",
    )
    p_dest.add_argument(
        "--expect",
        action="append",
        default=[],
        help="Additional remote artifact path to salvage before deletion",
    )
    p_dest.add_argument(
        "--no-salvage",
        action="store_true",
        help="Skip pre-destroy SSH artifact salvage",
    )
    p_dest.add_argument("--json", action="store_true", help="Emit JSON output")

    p_reap = sub.add_parser("reap", help="Clean up expired, failed, or orphaned leases")
    _add_provider_flag(p_reap)
    p_reap.add_argument(
        "--project",
        default=None,
        help="Project tag to reap (defaults to current git repo / directory name)",
    )
    p_reap.add_argument(
        "--all-projects",
        action="store_true",
        help="Reap managed leases across all projects for this provider",
    )
    p_reap.add_argument(
        "--include-active",
        action="store_true",
        help="Also destroy non-expired active managed leases in scope (destructive)",
    )
    p_reap.add_argument(
        "--dry-run",
        action="store_true",
        help="List targets without archiving or destroying any cloud instances",
    )
    p_reap.add_argument("--json", action="store_true", help="Emit JSON output")

    p_run = sub.add_parser("run", help="Run a closed-loop ephemeral GPU job")
    _add_provision_flags(p_run)
    _add_manifest_flags(p_run)
    p_run.add_argument("--script", type=Path, default=None, help="Local script to run")
    p_run.add_argument("--command", default=None, help="Remote shell command")
    p_run.add_argument(
        "--upload",
        type=Path,
        default=None,
        help="Local file/dir copied as-is into --remote-dir (archives not extracted)",
    )
    p_run.add_argument(
        "--remote-dir",
        default=None,
        help=(
            "Remote working directory "
            "(default: /root/lease_job or /home/<user>/lease_job)"
        ),
    )
    p_run.add_argument(
        "--pull-remote",
        default=None,
        help="Single-artifact shorthand (must pair with --pull-local; prefer --expect)",
    )
    p_run.add_argument(
        "--pull-local",
        type=Path,
        default=None,
        help="Local destination for --pull-remote",
    )
    p_run.add_argument(
        "--verify",
        default=None,
        help="Local shell command run via /bin/sh -c after artifacts are harvested",
    )
    p_run.add_argument(
        "--keep-on-failure",
        action="store_true",
        help="Keep the paid instance alive for debugging if the job fails (until TTL)",
    )
    p_run.add_argument(
        "--in-container",
        default=None,
        help="Run the script/command inside this Docker container (e.g. rocm)",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output")

    p_wd = sub.add_parser(
        "watchdog", help="Internal: destroy a lease when its TTL elapses"
    )
    _add_provider_flag(p_wd)
    p_wd.add_argument("run_id", help="Lease run_id to monitor")
    p_wd.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def _parse_provider_list(raw: list[str]) -> tuple[str, ...]:
    items: list[str] = []
    for entry in raw:
        for piece in entry.split(","):
            if piece.strip():
                items.append(piece.strip().lower())
    return tuple(dict.fromkeys(items))


def _emit(payload: Any, *, as_json: bool, text_lines: list[str] | None = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if text_lines is not None:
        print("\n".join(text_lines))
        return
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = "  "
    lines = [
        sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip(),
        sep.join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append(
            sep.join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        )
    return lines


def _format_providers_text(providers: Sequence[dict[str, Any]]) -> list[str]:
    rows: list[list[str]] = []
    for p in providers:
        topo_parts = []
        if p.get("supports_single_gpu"):
            topo_parts.append("1x")
        if p.get("supports_multi_gpu"):
            topo_parts.append("multi")
        rows.append(
            [
                str(p["name"]),
                ",".join(p.get("known_gpu_models") or ()),
                "/".join(topo_parts) or "-",
                str(p.get("provision_mode", "")),
                str(p.get("verification_tier", "")),
                str(p.get("token_source") or "unconfigured"),
            ]
        )
    lines = _format_table(
        ("PROVIDER", "GPUS", "TOPOLOGY", "MODE", "VERIFICATION", "TOKEN_SOURCE"),
        rows,
    )
    seen_warnings = list(
        dict.fromkeys(w for p in providers for w in (p.get("warnings") or ()))
    )
    if seen_warnings:
        lines.append("")
        for warn in seen_warnings:
            lines.append(f"warning: {warn}")
    return lines


def _format_offers_text(doc: dict[str, Any]) -> list[str]:
    offers = doc.get("offers") or []
    lines: list[str] = []
    if offers:
        rows: list[list[str]] = []
        for o in offers:
            vram = (
                f"{o['gpu_vram_gib_per_gpu']}G"
                if o.get("gpu_vram_gib_per_gpu") is not None
                else "-"
            )
            hr = (
                f"${o['price_hourly']:.2f}"
                if o.get("price_hourly") is not None
                else "-"
            )
            per = (
                f"${o['price_per_gpu_hourly']:.2f}"
                if o.get("price_per_gpu_hourly") is not None
                else "-"
            )
            regs = ",".join((o.get("regions") or ())[:3])
            if len(o.get("regions") or ()) > 3:
                regs += ",..."
            rows.append(
                [
                    str(o["provider"]),
                    str(o["gpu_model"]),
                    f"{o['gpu_count']}x",
                    vram,
                    hr,
                    per,
                    regs or "-",
                    str(o["size_slug"]),
                ]
            )
        lines.extend(
            _format_table(
                (
                    "PROVIDER",
                    "GPU",
                    "COUNT",
                    "VRAM",
                    "$/HR",
                    "$/GPU-HR",
                    "REGIONS",
                    "SIZE_SLUG",
                ),
                rows,
            )
        )
    else:
        lines.append("No matching GPU offers found.")
    summary = doc.get("summary") or {}
    lines.append(
        f"\nSummary: {summary.get('total_offers', 0)} offer(s) "
        f"(single={summary.get('single_gpu_offers', 0)}, "
        f"multi={summary.get('multi_gpu_offers', 0)})"
    )
    statuses = [
        f"{p['provider']}={p['status']}" + (f"({p['error']})" if p.get("error") else "")
        for p in (doc.get("provider_status") or [])
    ]
    if statuses:
        lines.append("Providers: " + ", ".join(statuses))
    if (
        not offers
        and (doc.get("provider_status") or [])
        and all(
            p.get("status") == "unconfigured"
            for p in (doc.get("provider_status") or [])
        )
    ):
        lines.append(
            "Hint: no providers are configured yet; run "
            "'amd-gpu-lease init --provider devcloud' to get started."
        )
    return lines


def _format_doctor_text(data: dict[str, Any]) -> list[str]:
    reg = data.get("default_region") or {}
    sz = data.get("default_size") or {}
    img = data.get("default_image") or {}
    ssh = data.get("ssh_key_match")
    key_path = data.get("default_ssh_key_path") or "~/.ssh/id_ed25519"
    matched_path = data.get("matched_ssh_key_path")
    ok_line = f"{data.get('ok')}"
    if data.get("ok") and data.get("defaults_ready") is False:
        ok_line += " (account + SSH ready; default SKU/region/image needs override)"
    if isinstance(ssh, dict):
        ssh_display = (
            f"{ssh.get('name')} ({matched_path})"
            if matched_path
            else str(ssh.get("name"))
        )
    elif data.get("provision_mode") == "container_pod" and matched_path:
        ssh_display = f"local pubkey ({matched_path})"
    else:
        ssh_display = "none"
    lines = [
        f"ok:            {ok_line}",
        f"provider:      {data.get('provider')} ({data.get('verification_tier')}, "
        f"{data.get('provision_mode')})",
        f"endpoint:      {data.get('endpoint')}",
        f"token_source:  {data.get('token_source') or 'unknown'}",
        f"region:        {reg.get('slug')} (available={reg.get('available')})",
        f"size:          {sz.get('slug')} (available={sz.get('available_in_region')}, "
        f"price_hourly={sz.get('price_hourly')})",
        f"image:         {img.get('slug')} "
        f"(available={img.get('available_in_region')})",
        f"ssh_key_match: {ssh_display}",
        f"active_leases: local={data.get('active_local_leases', 0)}, "
        f"cloud={data.get('active_cloud_instances', 0)}",
    ]
    if not isinstance(ssh, dict) and data.get("provision_mode") != "container_pod":
        pub_hint = key_path if str(key_path).endswith(".pub") else f"{key_path}.pub"
        lines.append(
            f"ssh_hint:      upload {pub_hint} in the provider portal, or set "
            "default_ssh_key_path in ~/.config/amd-gpu-lease/config.json"
        )
    for warn in data.get("warnings") or ():
        lines.append(f"warning:       {warn}")
    return lines


def _format_catalog_text(data: dict[str, Any]) -> list[str]:
    lines = [
        f"Catalog for {data.get('provider')} "
        f"({data.get('verification_tier')}, {data.get('provision_mode')})"
    ]
    sizes = data.get("gpu_sizes") or []
    lines.append("\nGPU SIZES")
    if sizes:
        size_rows = [
            [
                str(s.get("slug", "")),
                str(s.get("gpu_model") or "-"),
                f"{s['gpu_count']}x" if s.get("gpu_count") else "-",
                f"${s['price_hourly']:.2f}" if s.get("price_hourly") else "-",
                ",".join((s.get("regions") or ())[:3]) or "-",
                "yes" if s.get("available") else "no",
            ]
            for s in sizes
        ]
        lines.extend(
            _format_table(
                ("SLUG", "GPU", "COUNT", "$/HR", "REGIONS", "AVAILABLE"),
                size_rows,
            )
        )
    else:
        lines.append("  (none)")

    images = data.get("images") or []
    total_imgs = data.get("total_images_count", len(images))
    lines.append(
        f"\nIMAGES (showing {len(images)} of {total_imgs}; "
        "pass --all-images for full list)"
    )
    if images:
        img_rows = [
            [
                str(img.get("slug") or img.get("id") or ""),
                str(img.get("name", ""))[:48],
                ",".join((img.get("regions") or ())[:3]) or "all",
            ]
            for img in images
        ]
        lines.extend(_format_table(("SLUG_OR_ID", "NAME", "REGIONS"), img_rows))
    else:
        lines.append("  (none)")

    keys = data.get("ssh_keys") or []
    lines.append("\nSSH KEYS")
    if keys:
        key_rows = [
            [
                str(k.get("id", "")),
                str(k.get("name", "")),
                "yes" if k.get("matches_local") else "no",
            ]
            for k in keys
        ]
        lines.extend(_format_table(("ID", "NAME", "MATCHES_LOCAL"), key_rows))
    else:
        lines.append("  (none)")
    return lines


def _format_status_text(doc: dict[str, Any]) -> list[str]:
    leases = doc.get("active_leases") or []
    lines = [
        f"provider: {doc.get('provider')}  "
        f"local_leases={len(leases)}  "
        f"cloud_instances={doc.get('total_cloud_instances', 0)}  "
        f"expired={len(doc.get('expired_run_ids') or ())}  "
        f"orphans={len(doc.get('orphan_cloud_instance_ids') or ())}  "
        f"unmanaged={len(doc.get('unmanaged_cloud_instance_ids') or ())}"
    ]
    if leases:
        rows = [
            [
                str(x.get("run_id", "")),
                str(x.get("state", "")),
                str(x.get("project", "")),
                str(x.get("instance_id") or "-"),
                f"{x.get('ssh_user', 'root')}@{x.get('public_ip') or '-'}:"
                f"{x.get('ssh_port', 22)}",
                str(x.get("ttl_deadline", "")),
            ]
            for x in leases
        ]
        lines.append("")
        lines.extend(
            _format_table(
                ("RUN_ID", "STATE", "PROJECT", "INSTANCE_ID", "SSH", "TTL_DEADLINE"),
                rows,
            )
        )
    elif doc.get("archived_leases"):
        for lease in doc["archived_leases"]:
            lines.append(
                f"archived: {lease['run_id']}  state={lease['state']}  "
                f"project={lease['project']}  instance_id={lease['instance_id'] or '-'}"
            )
    elif doc.get("run_id_filter") is not None:
        lines.append(f"Local lease {doc['run_id_filter']} not found in this scope.")
    return lines


def _format_status_compact_text(doc: dict[str, Any]) -> list[str]:
    counts = doc.get("counts") or {}
    lines = [
        f"provider: {doc.get('provider')}  "
        f"teardown={doc.get('teardown_status')} "
        f"(confirmed={doc.get('teardown_confirmed')})  "
        f"active={counts.get('active_leases', 0)}  "
        f"expired={counts.get('expired', 0)}  "
        f"orphans={counts.get('orphans', 0)}"
    ]
    leases = doc.get("leases") or []
    if leases:
        rows = [
            [
                str(x.get("run_id", "")),
                str(x.get("state", "")),
                (
                    f"{x['remaining_ttl_seconds']}s"
                    if x.get("remaining_ttl_seconds") is not None
                    else "-"
                ),
                f"{x.get('artifact_status', '-')} "
                f"({x.get('artifacts_present', 0)}/{x.get('artifacts_expected', 0)})",
                str(x.get("teardown_status", "")),
            ]
            for x in leases
        ]
        lines.append("")
        lines.extend(
            _format_table(
                ("RUN_ID", "STATE", "REM_TTL", "ARTIFACTS", "TEARDOWN"),
                rows,
            )
        )
    if doc.get("next_action"):
        lines.append(f"next_action: {doc['next_action']}")
    return lines


def _format_reap_text(data: dict[str, Any]) -> list[str]:
    mode = "DRY-RUN" if data.get("dry_run") else "EXECUTED"
    lines = [
        f"reap ({mode}) provider={data.get('provider')} "
        f"scope={data.get('scope_project') or 'all'}",
        f"  stale_archived:  {len(data.get('stale_archived') or ())}",
        f"  destroy_targets: {len(data.get('destroy_targets') or ())}",
        f"  destroyed:       {len(data.get('destroyed') or ())}",
        f"  skipped_active:  {len(data.get('skipped_active') or ())}",
        f"  errors:          {len(data.get('errors') or ())}",
    ]
    for err in data.get("errors") or ():
        lines.append(f"  error [{err.get('target')}]: {err.get('error')}")
    other_cnt = int(data.get("other_projects_reapable_count") or 0)
    if other_cnt > 0:
        other_projs = ", ".join(data.get("other_projects_with_reapable") or ())
        lines.append(
            f"  hint:            {other_cnt} expired/orphan lease(s) in other "
            f"project(s) ({other_projs}); pass --project <name> or --all-projects"
        )
    return lines


def _format_dry_run_text(plan: dict[str, Any]) -> list[str]:
    hr = (
        f"${plan['price_hourly']:.2f}/hr"
        if plan.get("price_hourly") is not None
        else "unknown"
    )
    est = (
        f"${plan['max_estimated_cost_usd']:.2f}"
        if plan.get("max_estimated_cost_usd") is not None
        else "unknown"
    )
    gpu_desc = (
        f"{plan.get('gpu_count') or '?'}x {plan.get('gpu_model') or 'GPU'}"
        if plan.get("gpu_model")
        else "-"
    )
    return [
        "DRY-RUN PREFLIGHT PASSED (no instance created; $0.00 billed)",
        f"  provider:        {plan['provider']} ({plan['verification_tier']}, "
        f"{plan['provision_mode']})",
        f"  project:         {plan['project']}",
        f"  size / gpu:      {plan['size']} ({gpu_desc})",
        f"  region / image:  {plan['region']} / {plan['image']}",
        f"  ssh / container: {plan['ssh_user']} (alt_port={plan['alt_ssh_port']}), "
        f"in_container={plan['in_container'] or 'none'}",
        f"  remote_dir:      {plan['remote_dir']}",
        f"  ttl / estimate:  {plan['ttl_minutes']} min ({plan['billable_minutes']} "
        f"billable) @ {hr} "
        f"(est. max {est}, watchdog={plan['watchdog_enabled']})",
        f"  billing_note:    {plan['billing_note']}",
    ]


def _format_up_text(lease: dict[str, Any]) -> list[str]:
    lines = [
        f"LEASE {str(lease.get('state', '')).upper()} "
        f"({lease.get('provider')}: {lease.get('size')} in {lease.get('region')})",
        f"  run_id:       {lease.get('run_id')}",
        f"  instance_id:  {lease.get('instance_id') or '-'}",
        f"  image:        {lease.get('image')}",
        f"  ttl_deadline: {lease.get('ttl_deadline')}",
    ]
    if lease.get("public_ip"):
        user = lease.get("ssh_user") or "root"
        port = lease.get("ssh_port") or 22
        key_part = f"-i {lease['ssh_key_path']} " if lease.get("ssh_key_path") else ""
        lines.append(
            f"  ssh:          ssh {key_part}-p {port} {user}@{lease['public_ip']}"
        )
    lines.append(
        f"  destroy:      amd-gpu-lease destroy {lease.get('run_id')} "
        f"--provider {lease.get('provider')}"
    )
    return lines


def _format_destroy_text(payload: dict[str, Any]) -> list[str]:
    title = "ABSENCE CONFIRMED" if payload.get("state") == "failed" else "DESTROYED"
    lines = [
        f"{title} ({payload.get('provider')})",
        f"  state:        {payload.get('state')}",
        f"  instance_id:  {payload.get('instance_id') or '-'}",
    ]
    if payload.get("run_id"):
        lines.insert(1, f"  run_id:       {payload['run_id']}")
    audit = payload.get("artifact_audit")
    if isinstance(audit, dict) and audit.get("disclosure"):
        lines.append(f"  artifacts:    {audit.get('status')} — {audit['disclosure']}")
    if payload.get("salvage_error"):
        lines.append(f"  salvage_err:  {payload['salvage_error']}")
    return lines


def _format_run_text(outcome: dict[str, Any]) -> list[str]:
    lease = outcome.get("lease") or {}
    remote = outcome.get("remote_result") or {}
    audit = outcome.get("artifact_audit") or {}
    verdict = "OK" if outcome.get("ok") else "FAILED"
    lines = [
        f"RUN {verdict} ({lease.get('provider')}: {lease.get('size')})",
        f"  run_id:       {lease.get('run_id')}",
        f"  lease_state:  {lease.get('state')}"
        + (" (kept_for_debug)" if outcome.get("kept_for_debug") else ""),
    ]
    if remote:
        lines.append(
            f"  remote:       rc={remote.get('returncode')} "
            f"duration={remote.get('duration_s')}s"
            + (" (timed_out)" if remote.get("timed_out") else "")
        )
    if outcome.get("artifact_status") and outcome["artifact_status"] != "not_requested":
        disc = audit.get("disclosure") if isinstance(audit, dict) else ""
        lines.append(
            f"  artifacts:    {outcome['artifact_status']}"
            + (f" — {disc}" if disc else "")
        )
    if outcome.get("pulled_to"):
        lines.append(f"  pulled_to:    {outcome['pulled_to']}")
    if outcome.get("verify_returncode") is not None:
        lines.append(f"  verify_rc:    {outcome['verify_returncode']}")
    if outcome.get("error"):
        lines.append(f"  error:        {outcome['error']}")
    if outcome.get("error_code"):
        lines.append(
            f"  guidance:     code={outcome['error_code']} "
            f"retryable={outcome.get('retryable')} "
            f"safe_to_provision={outcome.get('safe_to_provision')}"
        )
    if outcome.get("next_action"):
        lines.append(f"  next_action:  {outcome['next_action']}")
    for stream_name in ("stdout", "stderr"):
        text = str(remote.get(stream_name) or "").strip() if remote else ""
        if text:
            tail = text.splitlines()[-20:]
            lines.append(f"\n--- remote {stream_name} (tail) ---")
            lines.extend(tail)
    return lines


def _format_scopes_text(provider: str, guide: dict[str, Any]) -> list[str]:
    cap = get_provider_capability(provider)
    lines = [
        f"Provider:    {cap.display_name} ({provider})",
        f"Portal:      {guide['portal_url']}",
        f"Where:       {guide['portal_steps']}",
        f"Env var:     {cap.auth_env_vars[0]}",
        "Required minimal scopes:",
    ]
    for scope in guide.get("required_scopes") or ():
        lines.append(f"  [x] {scope}")
    optional = guide.get("optional_scopes") or ()
    if optional:
        lines.append("Optional scopes:")
        for scope in optional:
            lines.append(f"  [ ] {scope}")
    if guide.get("notes"):
        lines.append(f"Note:        {guide['notes']}")
    return lines


def _provider_read_probes(
    provider: str, client: Any
) -> tuple[tuple[str, str, Callable[[], Any], bool], ...]:
    if provider in {"devcloud", "digitalocean"}:
        probes: list[tuple[str, str, Callable[[], Any], bool]] = [
            ("account:read", "get_account", client.get_account, True),
            ("sizes:read", "list_sizes", client.list_sizes, True),
            ("regions:read", "list_regions", client.list_regions, True),
            ("image:read", "list_images", client.list_images, True),
            ("ssh_key:read", "list_ssh_keys", client.list_ssh_keys, True),
            ("droplet:read", "list_instances", client.list_instances, True),
        ]
        if hasattr(client, "list_tags"):
            probes.append(("tag:read", "list_tags", client.list_tags, True))
        probes.append(("billing:read", "get_balance", client.get_balance, False))
        return tuple(probes)
    if provider == "hotaisle":
        return (
            ("team:read", "get_account", client.get_account, True),
            ("available_vms:read", "list_sizes", client.list_sizes, True),
            ("ssh_keys:read", "list_ssh_keys", client.list_ssh_keys, True),
            ("virtual_machines:read", "list_instances", client.list_instances, True),
        )
    if provider == "runpod":
        return (
            ("pods:read", "list_instances", client.list_instances, True),
            ("catalog:read", "list_sizes", client.list_sizes, True),
        )
    return (
        ("account:read", "get_account", client.get_account, True),
        ("plans_metal:read", "list_sizes", client.list_sizes, True),
        ("regions:read", "list_regions", client.list_regions, True),
        ("os:read", "list_images", client.list_images, True),
        ("ssh_keys:read", "list_ssh_keys", client.list_ssh_keys, True),
        ("bare_metals:read", "list_instances", client.list_instances, True),
    )


def _probe_read_scopes(provider: str, client: Any) -> tuple[bool, list[dict[str, Any]]]:
    """Run read-only API checks to pinpoint any missing token scope on HTTP 403."""
    probes = _provider_read_probes(provider, client)
    results: list[dict[str, Any]] = []
    all_required_ok = True
    for scope_label, op_name, fn, required in probes:
        try:
            res = fn()
            if op_name == "get_balance" and res is None:
                results.append(
                    {
                        "scope": scope_label,
                        "required": required,
                        "ok": True,
                        "detail": "optional (unavailable or 403)",
                    }
                )
            else:
                results.append({"scope": scope_label, "required": required, "ok": True})
        except ProviderAuthError as exc:
            if required:
                all_required_ok = False
            results.append(
                {
                    "scope": scope_label,
                    "required": required,
                    "ok": False,
                    "status_code": exc.status_code,
                    "error": str(exc),
                }
            )
    return all_required_ok, results


def _run_init_command(args: argparse.Namespace) -> int:
    resolved_provider = (args.provider or DEFAULT_PROVIDER).lower()
    cap = get_provider_capability(resolved_provider)
    guide = PROVIDER_TOKEN_GUIDES[resolved_provider]
    guide_payload = {
        "provider": resolved_provider,
        "display_name": cap.display_name,
        "env_var": cap.auth_env_vars[0],
        **guide,
    }
    if args.print_scopes:
        _emit(
            guide_payload,
            as_json=args.json,
            text_lines=_format_scopes_text(resolved_provider, guide),
        )
        return 0

    if not args.json:
        print("\n".join(_format_scopes_text(resolved_provider, guide)))
        print()
    env_var = cap.auth_env_vars[0]
    token = getpass.getpass(f"Paste {env_var} (input hidden): ").strip()
    if not token:
        raise ValueError(f"Aborted: {env_var} must not be empty")
    updates: dict[str, str] = {env_var: token}
    for extra_var in cap.extra_config_env_vars:
        extra_val = input(
            f"Optional {extra_var} (press Enter to auto-discover/skip): "
        ).strip()
        if extra_val:
            updates[extra_var] = extra_val

    try:
        saved_path = upsert_credentials_env(updates)
        payload: dict[str, Any] = {
            "ok": True,
            "provider": resolved_provider,
            "credentials_path": str(saved_path),
            "saved_keys": list(updates.keys()),
            "verified": False,
        }
        text_lines = [f"Saved {', '.join(updates)} to {saved_path} (mode 0600)."]

        if not args.no_verify:
            cfg = load_config(provider=resolved_provider, credentials_path=saved_path)
            client = build_provider_client(cfg, token)
            scopes_ok, scope_checks = _probe_read_scopes(resolved_provider, client)
            payload["verified"] = True
            payload["ok"] = scopes_ok
            payload["scope_checks"] = scope_checks
            missing = [
                c["scope"] for c in scope_checks if c["required"] and not c["ok"]
            ]
            write_hint = (
                "write scopes (droplet:create, droplet:delete, tag:create)"
                if resolved_provider in {"devcloud", "digitalocean"}
                else "write permissions (instance create/delete)"
            )
            if missing:
                payload["missing_scopes"] = missing
                payload.update(
                    FailureGuidance(
                        error_code="MISSING_TOKEN_SCOPES",
                        retryable=False,
                        safe_to_provision=False,
                        next_action=(
                            f"Regenerate the {resolved_provider} token with required "
                            f"scopes ({', '.join(missing)}) and re-run 'amd-gpu-lease "
                            f"init --provider {resolved_provider}'."
                        ),
                    ).to_dict()
                )
                text_lines.append(
                    f"Scope check FAILED; missing or unauthorized: {', '.join(missing)}"
                )
                text_lines.append(
                    f"Note: {write_hint} cannot be verified without creating an "
                    "instance. Re-run 'amd-gpu-lease init --provider "
                    f"{resolved_provider}' after updating your token."
                )
            else:
                text_lines.append(
                    f"Read-only check passed ({write_hint} are verified on first run)."
                )
    except Exception as exc:
        raise RuntimeError(
            redact_diagnostics(str(exc) or type(exc).__name__, token)
        ) from None

    _emit(payload, as_json=args.json, text_lines=text_lines)
    return 0 if payload["ok"] else 1


def _dispatch_catalog_commands(
    args: argparse.Namespace,
    *,
    catalog_service: CatalogService | None = None,
) -> int | None:
    cmd = args.subcommand
    if cmd == "init":
        return _run_init_command(args)
    if cmd == "providers":
        svc = catalog_service or CatalogService()
        providers = svc.list_providers()
        _emit(
            {"providers": providers},
            as_json=args.json,
            text_lines=_format_providers_text(providers),
        )
        return 0
    if cmd == "offers":
        svc = catalog_service or CatalogService(cache_ttl_s=args.cache_ttl)
        topology = (
            "single" if args.single_gpu else ("multi" if args.multi_gpu else "any")
        )
        query = OfferQuery(
            providers=_parse_provider_list(args.provider),
            gpu_model=args.gpu,
            topology=topology,
            min_gpus=args.min_gpus,
            max_gpus=args.max_gpus,
            region=args.region,
            available_only=not args.include_unavailable,
            amd_only=not args.all_gpus,
            max_price_hourly=args.max_price,
            sort_by=args.sort,
            refresh=args.refresh,
        )
        result = svc.query_offers(query)
        doc = result.to_dict()
        if args.strict and not result.ok:
            if not result.query_complete:
                strict_guidance = FailureGuidance(
                    error_code="CATALOG_INCOMPLETE",
                    retryable=True,
                    safe_to_provision=False,
                    next_action=(
                        "Inspect provider_status for API errors or unconfigured "
                        "providers before selecting an offer; do not claim zero "
                        "stock from an incomplete query."
                    ),
                )
            else:
                strict_guidance = FailureGuidance(
                    error_code="NO_MATCHING_OFFERS",
                    retryable=False,
                    safe_to_provision=False,
                    next_action=(
                        "Report that no offers matched the requested GPU, topology, "
                        "or region filters and confirm any change with the user "
                        "before provisioning."
                    ),
                )
            doc.update(strict_guidance.to_dict())
        _emit(doc, as_json=args.json, text_lines=_format_offers_text(doc))
        return 1 if args.strict and not result.ok else 0
    if cmd == "serve-catalog":
        svc = catalog_service or CatalogService(cache_ttl_s=args.cache_ttl)
        defaults = _parse_provider_list(args.provider)
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            print(
                f"warning: serve-catalog is unauthenticated and bound to non-loopback "
                f"host {args.host!r}; no tokens are exposed, but account provider "
                "status and catalog metadata will be accessible on that interface.",
                file=sys.stderr,
                flush=True,
            )
        server = make_catalog_http_server(
            svc, host=args.host, port=args.port, default_providers=defaults
        )
        bound_host, bound_port = server.server_address[:2]
        print(
            json.dumps(
                {
                    "ok": True,
                    "listening": f"http://{bound_host}:{bound_port}",
                    "routes": ["/health", "/v1/providers", "/v1/offers"],
                    "cache_ttl_s": svc.cache_ttl_s,
                },
                indent=2,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    return None


def _dispatch(manager: LeaseManager, args: argparse.Namespace) -> int:
    cmd = args.subcommand
    if cmd == "doctor":
        data = manager.doctor()
        _emit(data, as_json=args.json, text_lines=_format_doctor_text(data))
        return 0 if data["ok"] else 1
    if cmd == "catalog":
        data = manager.catalog(include_all_images=args.all_images)
        _emit(data, as_json=args.json, text_lines=_format_catalog_text(data))
        return 0
    if cmd == "status":
        report = manager.status(project=args.project, run_id=args.run_id)
        if args.compact:
            doc = report.to_compact_dict()
            _emit(doc, as_json=args.json, text_lines=_format_status_compact_text(doc))
        else:
            doc = report.to_dict()
            _emit(doc, as_json=args.json, text_lines=_format_status_text(doc))
        return 0
    if cmd == "destroy":
        res = manager.destroy(
            args.target,
            salvage_dir=args.salvage_dir,
            salvage_artifacts=tuple(args.expect or ()),
            skip_salvage=args.no_salvage,
            confirm_absent=args.confirm_absent,
        )
        payload = res if isinstance(res, dict) else res.to_dict()
        _emit(payload, as_json=args.json, text_lines=_format_destroy_text(payload))
        return 0
    if cmd == "reap":
        proj = None if args.all_projects else (args.project or default_project_name())
        data = manager.reap(
            project=proj,
            all_projects=args.all_projects,
            include_active=args.include_active,
            dry_run=args.dry_run,
        )
        _emit(data, as_json=args.json, text_lines=_format_reap_text(data))
        return 1 if data["errors"] else 0
    if cmd == "watchdog":
        outcome = manager.watchdog(args.run_id)
        _emit({"run_id": args.run_id, "watchdog": outcome}, as_json=args.json)
        return 0
    return _dispatch_provision(manager, args)


def _dispatch_provision(manager: LeaseManager, args: argparse.Namespace) -> int:
    if args.no_watchdog:
        manager = copy(manager)
        manager.watchdog_launcher = None
        manager.on_provisioned = None
    proj = args.project or default_project_name()
    if args.alt_ssh_port is None:
        alt_port: int | None | Any = UNSET
    elif args.alt_ssh_port == 0:
        alt_port = None
    else:
        alt_port = args.alt_ssh_port
    raw_key_id = args.ssh_key_id
    ssh_key_id: int | str | None = (
        int(raw_key_id)
        if isinstance(raw_key_id, str) and raw_key_id.isdigit()
        else raw_key_id
    )
    provision = ProvisionSpec(
        project=proj,
        region=args.region,
        size=args.size,
        image=args.image,
        ttl_minutes=args.ttl,
        ssh_key_id=ssh_key_id,
        alt_ssh_port=alt_port,
        allow_multiple=args.allow_multiple,
        wait=(not args.no_wait) if args.subcommand == "up" else True,
        task_summary=args.task,
        artifact_dir=args.artifact_dir,
        expected_artifacts=tuple(args.expect or ()),
        remote_dir=args.remote_dir,
        in_container=args.in_container,
    )
    if args.subcommand == "up":
        if args.dry_run:
            plan = manager.plan_provision(
                provision, watchdog_enabled=not args.no_watchdog
            )
            _emit(plan, as_json=args.json, text_lines=_format_dry_run_text(plan))
            return 0
        lease = manager.up_spec(provision)
        lease_dict = lease.to_dict()
        _emit(lease_dict, as_json=args.json, text_lines=_format_up_text(lease_dict))
        return 0
    job = RunJobSpec(
        command=args.command,
        script_path=args.script,
        upload_path=args.upload,
        pull_remote=args.pull_remote,
        pull_local=args.pull_local,
        verify_command=args.verify,
        keep_on_failure=args.keep_on_failure,
    )
    if args.dry_run:
        plan = manager.plan_provision(
            provision, job, watchdog_enabled=not args.no_watchdog
        )
        _emit(plan, as_json=args.json, text_lines=_format_dry_run_text(plan))
        return 0
    outcome = manager.run_ephemeral(provision, job)
    outcome_dict = outcome.to_dict()
    _emit(outcome_dict, as_json=args.json, text_lines=_format_run_text(outcome_dict))
    return 0 if outcome.ok else 1


def _infer_provider_from_lease(args: argparse.Namespace) -> str | None:
    if getattr(args, "provider", None):
        return str(args.provider)
    lookup: str | None = None
    if args.subcommand in {"destroy", "watchdog"}:
        lookup = str(args.target if args.subcommand == "destroy" else args.run_id)
    elif args.subcommand == "status" and getattr(args, "run_id", None):
        lookup = str(args.run_id)
    if lookup is not None:
        base_cfg = load_config()
        store = LeaseStore(base_cfg.state_dir)
        for lease in store.list_active():
            if lease.run_id == lookup or (
                lease.instance_id is not None and str(lease.instance_id) == lookup
            ):
                return lease.provider
        if args.subcommand == "status":
            archived = store.load_archived(lookup)
            if archived is not None:
                return archived.provider
    return None


def _emit_error(
    exc: BaseException,
    *,
    message: str,
    provider: str | None,
    subcommand: str | None,
    as_json: bool,
    token: str | None,
) -> None:
    guidance = classify_failure(exc, provider=provider, subcommand=subcommand)
    payload = {
        "ok": False,
        "error": redact_diagnostics(message, token),
        **guidance.to_dict(),
    }
    payload["next_action"] = redact_diagnostics(str(payload["next_action"]), token)
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    prefix = (
        "error"
        if isinstance(exc, KeyboardInterrupt)
        else f"error [{payload['error_code']}]"
    )
    print(f"{prefix}: {payload['error']}", file=sys.stderr)
    print(f"next_action: {payload['next_action']}", file=sys.stderr)


def main(
    argv: list[str] | None = None,
    *,
    manager: LeaseManager | None = None,
    catalog_service: CatalogService | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    token: str | None = None
    err_provider: str | None = (
        manager.provider_name
        if manager is not None
        else (
            args.provider
            if isinstance(getattr(args, "provider", None), str)
            else DEFAULT_PROVIDER
        )
    )
    try:
        if args.subcommand == "skill":
            topic = args.topic or "overview"
            guide = files("amd_gpu_lease") / "guides" / f"{topic}.md"
            content = guide.read_text(encoding="utf-8")
            print(f"amd-gpu-lease {__version__}\n\n{content}", end="")
            return 0
        cat_rc = _dispatch_catalog_commands(args, catalog_service=catalog_service)
        if cat_rc is not None:
            return cat_rc
        active_manager = manager
        if active_manager is None:
            resolved_provider = _infer_provider_from_lease(args)
            cfg = load_config(provider=resolved_provider)
            err_provider = cfg.provider
            token, warnings = load_token(cfg.credentials_path, provider=cfg.provider)
            active_manager = _build_manager(cfg, token, warnings)
        return _dispatch(active_manager, args)
    except KeyboardInterrupt as exc:
        _emit_error(
            exc,
            message="Interrupted",
            provider=err_provider,
            subcommand=args.subcommand,
            as_json=getattr(args, "json", False),
            token=token,
        )
        return 130
    except Exception as exc:
        _emit_error(
            exc,
            message=str(exc) or type(exc).__name__,
            provider=err_provider,
            subcommand=args.subcommand,
            as_json=getattr(args, "json", False),
            token=token,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
