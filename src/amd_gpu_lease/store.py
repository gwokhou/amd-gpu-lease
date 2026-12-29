# SPDX-License-Identifier: Apache-2.0

"""Atomic local lease state store with cross-process file locking."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from amd_gpu_lease.models import LeaseRecord


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class LeaseStore:
    """Persistent cross-project lease store under XDG state directory."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.leases_dir = state_dir / "leases"
        self.archive_dir = state_dir / "archive"
        self.lock_path = state_dir / "state.lock"

    def ensure_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.leases_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def locked(self) -> Generator[None]:
        """Acquire exclusive flock around multi-step state mutations."""
        self.ensure_dirs()
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _lease_path(self, run_id: str) -> Path:
        safe_id = Path(run_id).name
        if not safe_id or safe_id != run_id or safe_id in {".", ".."}:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.leases_dir / f"{safe_id}.json"

    def _archive_path(self, run_id: str) -> Path:
        safe_id = Path(run_id).name
        if not safe_id or safe_id != run_id or safe_id in {".", ".."}:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.archive_dir / f"{safe_id}.json"

    def save(self, record: LeaseRecord) -> Path:
        self.ensure_dirs()
        target = self._lease_path(record.run_id)
        _atomic_write_json(
            target, {**record.to_dict(), "account_scope": record.account_scope}
        )
        return target

    def load(self, run_id: str) -> LeaseRecord | None:
        target = self._lease_path(run_id)
        if not target.is_file():
            return None
        data = json.loads(target.read_text(encoding="utf-8"))
        return LeaseRecord.from_dict(data)

    def load_archived(self, run_id: str) -> LeaseRecord | None:
        target = self._archive_path(run_id)
        if not target.is_file():
            return None
        data = json.loads(target.read_text(encoding="utf-8"))
        return LeaseRecord.from_dict(data)

    def list_active(self, *, provider: str | None = None) -> list[LeaseRecord]:
        if not self.leases_dir.is_dir():
            return []
        records: list[LeaseRecord] = []
        for path in sorted(self.leases_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rec = LeaseRecord.from_dict(data)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            if provider is None or rec.provider == provider:
                records.append(rec)
        records.sort(key=lambda item: item.created_at)
        return records

    def archive(self, record: LeaseRecord) -> Path:
        self.ensure_dirs()
        archive_target = self._archive_path(record.run_id)
        _atomic_write_json(archive_target, record.to_dict())
        self._lease_path(record.run_id).unlink(missing_ok=True)
        return archive_target
