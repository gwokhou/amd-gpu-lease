# SPDX-License-Identifier: Apache-2.0

"""Unit tests for atomic LeaseStore persistence and archiving."""

from __future__ import annotations

from pathlib import Path

import pytest

from amd_gpu_lease.models import LeaseRecord, LeaseState
from amd_gpu_lease.store import LeaseStore


def _sample_lease(run_id: str = "20261120T150000Z-abc123") -> LeaseRecord:
    return LeaseRecord(
        run_id=run_id,
        project="demo-rocm-bench",
        state=LeaseState.READY,
        created_at="2026-11-20T15:00:00Z",
        ttl_minutes=30,
        ttl_deadline="2026-11-20T15:30:00Z",
        region="atl1",
        size="gpu-mi300x1-192gb-devcloud",
        image="amddeveloperclou-pytorch2100rocm7",
        instance_name="lease-demo-test",
        tags=("managed-by:amd-gpu-lease", "project:demo-rocm-bench"),
        instance_id=1001,
        public_ip="198.51.100.42",
    )


def test_store_save_load_archive_and_corrupt_tolerance(tmp_path: Path) -> None:
    store = LeaseStore(tmp_path / "state")
    rec = _sample_lease()
    with store.locked():
        saved = store.save(rec)
    assert (saved.stat().st_mode & 0o777) == 0o600
    loaded = store.load(rec.run_id)
    assert loaded == rec

    # Corrupt file in leases/ should not crash list_active()
    (store.leases_dir / "broken.json").write_text("{bad json", encoding="utf-8")
    assert store.list_active() == [rec]

    archived = store.archive(rec)
    assert archived.is_file()
    assert not saved.exists()
    assert store.load(rec.run_id) is None


def test_store_rejects_path_traversal_run_id(tmp_path: Path) -> None:
    store = LeaseStore(tmp_path / "state")
    with pytest.raises(ValueError, match="Invalid run_id"):
        store.load("../escape")
