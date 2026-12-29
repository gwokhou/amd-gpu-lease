# SPDX-License-Identifier: Apache-2.0

"""Manifest-driven remote artifact probing, salvage, and SHA256 accounting."""

from __future__ import annotations

import hashlib
import inspect
import json
import posixpath
import re
import shlex
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from amd_gpu_lease.models import (
    ArtifactAuditEntry,
    ArtifactAuditReport,
    ArtifactAuditStatus,
    ArtifactItemStatus,
    ExpectedArtifact,
    format_utc,
    utc_now,
)
from amd_gpu_lease.ssh_runner import RemoteExecutor

PROBE_MARKER = "AMD_LEASE_ARTIFACT_PROBE:"
MAX_EXPECTED_ARTIFACTS = 64
_LOCAL_SPEC_RE = re.compile(r"[A-Za-z0-9_.][A-Za-z0-9_./-]*")
_NO_SUCH_FILE = "No such file or directory"
_MAX_HASHED_FILES = 10000
_HASH_CHUNK_BYTES = 65536

_REMOTE_PROBE_PY = (
    "import json, os, sys; out = {};\n"
    "for p in sys.argv[1:]:\n"
    "    if not os.path.lexists(p):\n"
    "        out[p] = {'exists': False}\n"
    "    elif os.path.isdir(p) and not os.path.islink(p):\n"
    "        fc = 0; sz = 0\n"
    "        for r, _, fs in os.walk(p):\n"
    "            for f in fs:\n"
    "                fp = os.path.join(r, f)\n"
    "                if os.path.isfile(fp) and not os.path.islink(fp):\n"
    "                    fc += 1; sz += os.path.getsize(fp)\n"
    "        out[p] = {'exists': True, 'kind': 'dir', 'size': sz, 'files': fc}\n"
    "    else:\n"
    "        st = os.stat(p)\n"
    "        out[p] = {\n"
    "            'exists': True, 'kind': 'file', 'size': st.st_size, 'files': 1\n"
    "        }\n"
    f"print({PROBE_MARKER!r} + json.dumps(out, separators=(',', ':')))"
)


def _supports_user_kwarg(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "user" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def validate_remote_path(
    remote_path: str, *, remote_dir: str = "/root/lease_job"
) -> str:
    """Normalize and validate an expected remote artifact path."""
    cleaned = remote_path.strip()
    if not cleaned or any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ValueError(f"Invalid remote artifact path: {remote_path!r}")
    if not cleaned.startswith("/"):
        base = remote_dir.strip() or "/root/lease_job"
        if not base.startswith("/"):
            raise ValueError(f"remote_dir must be absolute, got {remote_dir!r}")
        cleaned = f"{base.rstrip('/')}/{cleaned}"
    normalized = posixpath.normpath(cleaned)
    if normalized == "/":
        raise ValueError("Refusing root '/' as an expected artifact path")
    return normalized


def validate_local_relpath(relpath: str) -> str:
    """Validate that a local relative artifact path cannot escape artifact_dir."""
    cleaned = relpath.strip()
    if (
        not cleaned
        or cleaned.startswith("/")
        or "\\" in cleaned
        or ":" in cleaned
        or any(ch in cleaned for ch in ("\x00", "\r", "\n"))
    ):
        raise ValueError(f"Invalid local relative artifact path: {relpath!r}")
    pure = PurePosixPath(cleaned)
    parts = pure.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe local relative artifact path: {relpath!r}")
    return "/".join(parts)


def _derive_unique_relpath(remote_path: str, used: set[str]) -> str:
    pure = PurePosixPath(remote_path)
    candidate = validate_local_relpath(pure.name)
    if candidate not in used:
        return candidate
    parent_parts = [p for p in pure.parts if p not in {"/", ""}]
    if len(parent_parts) >= 2:
        prefixed = validate_local_relpath(f"{parent_parts[-2]}_{parent_parts[-1]}")
        if prefixed not in used:
            return prefixed
    idx = 2
    while f"{idx}_{candidate}" in used:
        idx += 1
    return f"{idx}_{candidate}"


def parse_expect_spec(
    raw: str,
    *,
    remote_dir: str = "/root/lease_job",
    used_relpaths: set[str] | None = None,
) -> ExpectedArtifact:
    """Parse `[local_rel=]remote_path[:optional|:required]` into ExpectedArtifact."""
    spec = raw.strip()
    if not spec:
        raise ValueError("Empty --expect artifact specification")
    required = True
    if spec.endswith(":optional"):
        required = False
        spec = spec.removesuffix(":optional").strip()
    elif spec.endswith(":required"):
        spec = spec.removesuffix(":required").strip()

    explicit_local: str | None = None
    if "=" in spec:
        left, right = spec.split("=", 1)
        if left and right and _LOCAL_SPEC_RE.fullmatch(left):
            explicit_local = validate_local_relpath(left)
            spec = right

    norm_remote = validate_remote_path(spec, remote_dir=remote_dir)
    taken = used_relpaths if used_relpaths is not None else set()
    local_rel = (
        explicit_local
        if explicit_local is not None
        else _derive_unique_relpath(norm_remote, taken)
    )
    if local_rel in taken:
        raise ValueError(f"Duplicate local artifact path {local_rel!r}")
    taken.add(local_rel)
    return ExpectedArtifact(
        remote_path=norm_remote,
        local_relpath=local_rel,
        required=required,
    )


def normalize_expected_artifacts(
    *,
    pull_remote: str | None = None,
    pull_local: Path | None = None,
    artifact_dir: Path | None = None,
    expected: Sequence[ExpectedArtifact | str] = (),
    remote_dir: str = "/root/lease_job",
) -> tuple[Path | None, tuple[ExpectedArtifact, ...]]:
    """Unify pull flags and manifest specs into validated ExpectedArtifact items."""
    if bool(pull_remote) != bool(pull_local):
        raise ValueError("pull_remote and pull_local must both be set")
    if expected and artifact_dir is None and pull_local is None:
        raise ValueError(
            "artifact_dir is required when expected_artifacts are set "
            "(pass --artifact-dir alongside --expect)"
        )

    resolved_dir = artifact_dir
    if resolved_dir is None and pull_local is not None:
        resolved_dir = pull_local.parent

    used_rel: set[str] = set()
    seen_remote: set[str] = set()
    items: list[ExpectedArtifact] = []

    if pull_remote is not None and pull_local is not None and resolved_dir is not None:
        base_resolved = resolved_dir.resolve()
        target_resolved = pull_local.resolve()
        if (
            not target_resolved.is_relative_to(base_resolved)
            or target_resolved == base_resolved
        ):
            raise ValueError(
                f"pull_local {pull_local} must be inside artifact_dir {resolved_dir}"
            )
        rel_str = validate_local_relpath(
            target_resolved.relative_to(base_resolved).as_posix()
        )
        norm_rem = validate_remote_path(pull_remote, remote_dir=remote_dir)
        used_rel.add(rel_str)
        seen_remote.add(norm_rem)
        items.append(
            ExpectedArtifact(remote_path=norm_rem, local_relpath=rel_str, required=True)
        )

    for entry in expected:
        parsed = (
            parse_expect_spec(entry, remote_dir=remote_dir, used_relpaths=used_rel)
            if isinstance(entry, str)
            else ExpectedArtifact(
                remote_path=validate_remote_path(
                    entry.remote_path, remote_dir=remote_dir
                ),
                local_relpath=validate_local_relpath(entry.local_relpath),
                required=entry.required,
            )
        )
        if parsed.remote_path in seen_remote:
            continue
        if not isinstance(entry, str):
            if parsed.local_relpath in used_rel:
                raise ValueError(f"Duplicate local_relpath {parsed.local_relpath!r}")
            used_rel.add(parsed.local_relpath)
        seen_remote.add(parsed.remote_path)
        items.append(parsed)

    if len(items) > MAX_EXPECTED_ARTIFACTS:
        raise ValueError(
            f"Expected artifact count {len(items)} > {MAX_EXPECTED_ARTIFACTS}"
        )
    if resolved_dir is not None:
        root_resolved = resolved_dir.resolve()
        for item in items:
            candidate = (root_resolved / item.local_relpath).resolve()
            if not candidate.is_relative_to(root_resolved):
                raise ValueError(
                    f"Artifact path escapes artifact_dir: {item.local_relpath!r}"
                )
    return (resolved_dir if items else None), tuple(items)


def _hash_file_sha256(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


def hash_local_artifact(target: Path, *, root_dir: Path) -> tuple[str, int, int, str]:
    """Compute bounded (kind, size_bytes, file_count, sha256) with symlink checks."""
    root_resolved = root_dir.resolve()
    if target.is_symlink():
        raise ValueError(f"Refusing symlink artifact at {target}")
    resolved = target.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Artifact {target} escaped root {root_dir}")
    if resolved.is_file():
        size_b, digest = _hash_file_sha256(resolved)
        return "file", size_b, 1, digest
    if not resolved.is_dir():
        raise FileNotFoundError(f"Downloaded artifact missing at {target}")

    manifest_hasher = hashlib.sha256()
    total_bytes = 0
    file_count = 0
    all_paths = sorted(resolved.rglob("*"))
    for child in all_paths:
        if child.is_symlink():
            raise ValueError(f"Refusing symlink inside downloaded directory: {child}")
        if not child.is_file():
            continue
        file_count += 1
        if file_count > _MAX_HASHED_FILES:
            raise ValueError(f"Directory exceeded {_MAX_HASHED_FILES} file audit cap")
        f_size, f_sha = _hash_file_sha256(child)
        total_bytes += f_size
        rel_posix = child.relative_to(resolved).as_posix()
        manifest_hasher.update(f"{rel_posix}\x00{f_sha}\n".encode())
    return "dir", total_bytes, file_count, manifest_hasher.hexdigest()


def probe_remote_artifacts(
    executor: RemoteExecutor,
    host: str,
    port: int,
    remote_paths: Sequence[str],
    *,
    key_path: Path,
    timeout_s: float = 20.0,
    user: str | None = None,
) -> tuple[bool, dict[str, dict[str, Any]] | None, str | None]:
    """Run a single bounded SSH stat pass over all expected remote paths."""
    quoted_paths = " ".join(shlex.quote(p) for p in remote_paths)
    cmd = f"python3 -c {shlex.quote(_REMOTE_PROBE_PY)} {quoted_paths}"
    try:
        run_fn: Any = executor.run_command
        if user is not None and _supports_user_kwarg(run_fn):
            res = run_fn(
                host, port, cmd, key_path=key_path, timeout_s=timeout_s, user=user
            )
        else:
            res = executor.run_command(
                host, port, cmd, key_path=key_path, timeout_s=timeout_s
            )
    except KeyboardInterrupt:
        return False, None, "Salvage interrupted"
    except Exception as exc:
        return False, None, str(exc) or type(exc).__name__
    if res.timed_out or res.returncode == 255:
        detail = (res.stderr or res.stdout or f"ssh rc={res.returncode}").strip()
        return False, None, detail
    for line in res.stdout.splitlines():
        if line.startswith(PROBE_MARKER):
            try:
                parsed = json.loads(line.removeprefix(PROBE_MARKER))
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return True, parsed, None
    return True, None, None


def merge_expected_artifacts(
    existing: Sequence[ExpectedArtifact], extra: Sequence[ExpectedArtifact]
) -> tuple[ExpectedArtifact, ...]:
    """Append extra items, dropping duplicate remotes and renaming local collisions."""
    seen_remote = {item.remote_path for item in existing}
    used = {item.local_relpath for item in existing}
    merged = list(existing)
    for item in extra:
        if item.remote_path in seen_remote:
            continue
        rel = item.local_relpath
        idx = 2
        while rel in used:
            rel = validate_local_relpath(f"extra{idx}_{item.local_relpath}")
            idx += 1
        used.add(rel)
        seen_remote.add(item.remote_path)
        merged.append(replace(item, local_relpath=rel))
    return tuple(merged[:MAX_EXPECTED_ARTIFACTS])


def _clear_local_target(target: Path, *, root_dir: Path) -> None:
    root_resolved = root_dir.resolve()
    parent_resolved = target.parent.resolve()
    if not parent_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Refusing to clear path outside artifact_dir: {target}")
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)


def _download_single_artifact(
    executor: RemoteExecutor,
    *,
    host: str,
    port: int,
    key_path: Path,
    artifact_dir: Path,
    item: ExpectedArtifact,
    probe_info: dict[str, Any] | None,
    timeout_s: float,
    user: str | None = None,
) -> ArtifactAuditEntry:
    local_target = artifact_dir / item.local_relpath
    if probe_info is not None and not probe_info.get("exists", False):
        return ArtifactAuditEntry(
            remote_path=item.remote_path,
            local_path=str(local_target),
            required=item.required,
            status=ArtifactItemStatus.MISSING,
        )
    _clear_local_target(local_target, root_dir=artifact_dir)
    dl_fn: Any = executor.download
    if user is not None and _supports_user_kwarg(dl_fn):
        dl_fn(
            host,
            port,
            item.remote_path,
            local_target,
            key_path=key_path,
            timeout_s=timeout_s,
            user=user,
        )
    else:
        executor.download(
            host,
            port,
            item.remote_path,
            local_target,
            key_path=key_path,
            timeout_s=timeout_s,
        )
    kind, size_b, f_count, sha = hash_local_artifact(
        local_target, root_dir=artifact_dir
    )
    is_empty = (kind == "file" and size_b == 0) or (kind == "dir" and f_count == 0)
    return ArtifactAuditEntry(
        remote_path=item.remote_path,
        local_path=str(local_target),
        required=item.required,
        status=ArtifactItemStatus.EMPTY if is_empty else ArtifactItemStatus.PRESENT,
        kind=kind,
        size_bytes=size_b,
        file_count=f_count,
        sha256=sha,
    )


def summarize_artifact_audit(
    entries: Sequence[ArtifactAuditEntry],
    *,
    salvage_mode: bool,
    job_failed_reason: str | None = None,
) -> ArtifactAuditReport:
    """Compute deterministic completeness status and disclosure message."""
    now_str = format_utc(utc_now())
    if not entries:
        return ArtifactAuditReport(
            status=ArtifactAuditStatus.NOT_REQUESTED,
            harvested_at=now_str,
            salvage_mode=salvage_mode,
            items=(),
            disclosure="No expected artifacts declared.",
        )

    present = [e for e in entries if e.status == ArtifactItemStatus.PRESENT]
    empty = [e for e in entries if e.status == ArtifactItemStatus.EMPTY]
    missing = [e for e in entries if e.status == ArtifactItemStatus.MISSING]
    failed = [e for e in entries if e.status == ArtifactItemStatus.PULL_FAILED]
    unreach = [e for e in entries if e.status == ArtifactItemStatus.UNREACHABLE]
    req = [e for e in entries if e.required]
    req_ok = all(e.status == ArtifactItemStatus.PRESENT for e in req)

    if (
        req_ok
        and job_failed_reason is None
        and not salvage_mode
        and not empty
        and not failed
        and not unreach
    ):
        opt_note = (
            f" ({len(entries) - len(present)} optional not present)"
            if len(present) < len(entries)
            else ""
        )
        return ArtifactAuditReport(
            status=ArtifactAuditStatus.COMPLETE,
            harvested_at=now_str,
            salvage_mode=False,
            items=tuple(entries),
            disclosure=(
                f"COMPLETE: {len(present)}/{len(entries)} expected artifact(s) "
                f"harvested and SHA256-verified{opt_note}."
            ),
        )

    if not present and not empty:
        reason = f" ({job_failed_reason})" if job_failed_reason else ""
        detail = (
            f"{len(missing)} missing, {len(failed)} pull_failed, "
            f"{len(unreach)} unreachable"
        )
        return ArtifactAuditReport(
            status=ArtifactAuditStatus.NONE_SALVAGED,
            harvested_at=now_str,
            salvage_mode=True,
            items=tuple(entries),
            disclosure=f"NO ARTIFACTS SALVAGED{reason}: {detail}.",
        )

    gaps: list[str] = []
    if job_failed_reason:
        gaps.append(f"job={job_failed_reason}")
    if empty:
        gaps.append(f"empty={[Path(e.local_path).name for e in empty]}")
    if missing:
        gaps.append(f"missing={[Path(e.local_path).name for e in missing]}")
    if failed:
        gaps.append(f"pull_failed={[Path(e.local_path).name for e in failed]}")
    if unreach:
        gaps.append(f"unreachable={len(unreach)}")
    return ArtifactAuditReport(
        status=ArtifactAuditStatus.PARTIAL,
        harvested_at=now_str,
        salvage_mode=True,
        items=tuple(entries),
        disclosure=(
            f"INCOMPLETE/SALVAGED ARTIFACTS: {len(present)}/{len(entries)} present "
            f"({'; '.join(gaps)})."
        ),
    )


def apply_verification_failure(
    report: ArtifactAuditReport, reason: str
) -> ArtifactAuditReport:
    """Downgrade a complete artifact report when local --verify rejects outputs."""
    new_status = (
        ArtifactAuditStatus.VERIFY_FAILED
        if report.status == ArtifactAuditStatus.COMPLETE
        else report.status
    )
    return replace(
        report,
        status=new_status,
        salvage_mode=True,
        disclosure=f"VERIFY FAILED ({reason}); prior audit: {report.disclosure}",
    )


def _unreachable_entries(
    expected: Sequence[ExpectedArtifact], artifact_dir: Path, error: str
) -> list[ArtifactAuditEntry]:
    return [
        ArtifactAuditEntry(
            remote_path=item.remote_path,
            local_path=str(artifact_dir / item.local_relpath),
            required=item.required,
            status=ArtifactItemStatus.UNREACHABLE,
            error=error,
        )
        for item in expected
    ]


def _collect_artifact_entries(
    executor: RemoteExecutor,
    *,
    host: str,
    port: int,
    key_path: Path,
    artifact_dir: Path,
    expected: Sequence[ExpectedArtifact],
    probe_map: dict[str, dict[str, Any]] | None,
    timeout_s: float,
    user: str | None = None,
) -> list[ArtifactAuditEntry]:
    entries: list[ArtifactAuditEntry] = []
    for idx, item in enumerate(expected):
        p_info = probe_map.get(item.remote_path) if probe_map is not None else None
        try:
            entries.append(
                _download_single_artifact(
                    executor,
                    host=host,
                    port=port,
                    key_path=key_path,
                    artifact_dir=artifact_dir,
                    item=item,
                    probe_info=p_info,
                    timeout_s=timeout_s,
                    user=user,
                )
            )
        except KeyboardInterrupt:
            entries.extend(
                _unreachable_entries(
                    expected[idx:], artifact_dir, "Salvage interrupted"
                )
            )
            break
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            missing_without_probe = probe_map is None and _NO_SUCH_FILE in message
            entries.append(
                ArtifactAuditEntry(
                    remote_path=item.remote_path,
                    local_path=str(artifact_dir / item.local_relpath),
                    required=item.required,
                    status=(
                        ArtifactItemStatus.MISSING
                        if missing_without_probe
                        else ArtifactItemStatus.PULL_FAILED
                    ),
                    error=None if missing_without_probe else message,
                )
            )
    return entries


def harvest_expected_artifacts(
    executor: RemoteExecutor,
    *,
    host: str | None,
    port: int,
    key_path: Path,
    artifact_dir: Path,
    expected: Sequence[ExpectedArtifact],
    salvage_mode: bool = False,
    job_failed_reason: str | None = None,
    per_item_timeout_s: float = 60.0,
    user: str | None = None,
) -> ArtifactAuditReport:
    """Best-effort precision harvest/salvage that never raises to block teardown."""
    if not expected:
        return summarize_artifact_audit(
            (), salvage_mode=salvage_mode, job_failed_reason=job_failed_reason
        )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if not host:
        return summarize_artifact_audit(
            _unreachable_entries(expected, artifact_dir, "Instance has no public IP"),
            salvage_mode=True,
            job_failed_reason=job_failed_reason,
        )

    reachable, probe_map, probe_err = probe_remote_artifacts(
        executor,
        host,
        port,
        [item.remote_path for item in expected],
        key_path=key_path,
        timeout_s=min(20.0, per_item_timeout_s),
        user=user,
    )
    if not reachable:
        return summarize_artifact_audit(
            _unreachable_entries(
                expected,
                artifact_dir,
                probe_err or "SSH unreachable during artifact harvest",
            ),
            salvage_mode=True,
            job_failed_reason=job_failed_reason,
        )

    entries = _collect_artifact_entries(
        executor,
        host=host,
        port=port,
        key_path=key_path,
        artifact_dir=artifact_dir,
        expected=expected,
        probe_map=probe_map,
        timeout_s=per_item_timeout_s,
        user=user,
    )
    return summarize_artifact_audit(
        entries, salvage_mode=salvage_mode, job_failed_reason=job_failed_reason
    )
