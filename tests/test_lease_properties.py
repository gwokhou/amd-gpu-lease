# SPDX-License-Identifier: Apache-2.0

"""Generate offline lease histories against the real manager and temporary store."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

from amd_gpu_lease import (
    LeaseRecord,
    LeaseRuntimeError,
    LeaseState,
    ProviderAPIError,
    ProvisionSpec,
)
from tests.test_state_machine import _setup_manager

MANUAL_VM = 42
LOOKUP_ERRORS = {"malformed_lookup": 200, "denied_lookup": 403}
CREATE_OUTCOMES = st.sampled_from(
    ["success", "lost_response", "gateway_timeout", *LOOKUP_ERRORS]
)


class LeaseProperties(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.resources = ExitStack()
        self.root = Path(self.resources.enter_context(TemporaryDirectory()))
        self.manager, self.cloud, _, _ = _setup_manager(self.root)
        self.cloud.droplets[MANUAL_VM] = {"id": MANUAL_VM, "name": "unmanaged"}
        self.now = datetime(2030, 1, 1, tzinfo=UTC)
        # Reservation timestamps and LeaseRecord.is_expired read UTC separately.
        for module in ("state_machine", "models"):
            self.resources.enter_context(
                patch(f"amd_gpu_lease.{module}.utc_now", new=lambda: self.now)
            )
        self.reap_after = self.now
        self.run_id: str | None = None
        self.unconfirmed = False
        self.instance_id: int | None = None
        # Record actual allocations, including those with no client response.
        self.created: list[int] = []
        self.cloud.on_create = lambda vm: self.created.append(vm["id"])
        self.expected_creates = 0
        self.request_offset = 0
        self.allowed_delete: int | None = None

    def teardown(self) -> None:
        self.resources.close()

    @initialize(
        outcome=CREATE_OUTCOMES, hidden=st.booleans(), delay=st.sampled_from([0, 2])
    )
    def first_lease(self, outcome: str, hidden: bool, delay: int) -> None:
        # Give every history a live instance or an uncertain reservation to protect.
        self.cloud.hide_droplet_list = hidden
        self.cloud.delete_404_delay_polls = delay
        self.up(outcome)

    @rule(outcome=CREATE_OUTCOMES)
    def up(self, outcome: str) -> None:
        if self.run_id is not None:
            with self.read_only(), pytest.raises(LeaseRuntimeError) as refused:
                self.manager.up(project="demo")
            assert refused.value.guidance.error_code == "CONCURRENCY_LIMIT_REACHED"
            assert not refused.value.guidance.safe_to_provision
            return
        # The gateway can fail before creation, or the response can be lost
        # after allocation. Both are uncertain when the list reveals nothing.
        allocated = outcome != "gateway_timeout"
        if allocated:
            self.expected_creates += 1
        else:
            self.cloud.transient_errors[("POST", "/v2/droplets")] = [504]
        lookup_error = LOOKUP_ERRORS.get(outcome)
        self.cloud.ambiguous_create_timeout = (
            outcome == "lost_response" or lookup_error is not None
        )
        self.unconfirmed = (
            not allocated
            or lookup_error is not None
            or (outcome == "lost_response" and self.cloud.hide_droplet_list)
        )
        if self.unconfirmed:
            with (
                patch.object(self.cloud, "run_lookup_error", lookup_error),
                pytest.raises(ProviderAPIError) as failed,
            ):
                self.manager.up(project="demo", ttl_minutes=1)
            guidance = failed.value.guidance
            assert guidance and guidance.error_code == "PROVISION_UNCONFIRMED"
            assert not guidance.safe_to_provision and not guidance.retryable
            (lease,) = self.manager.store.list_active()
            assert lease.state == LeaseState.FAILED and lease.instance_id is None
            self.reap_after = self.now
        else:
            lease = self.manager.up(project="demo", ttl_minutes=1)
            assert lease.instance_id == self.created[-1]
            self.reap_after = self.now + timedelta(minutes=1)
        self.run_id = lease.run_id
        self.instance_id = self.created[-1] if allocated else None

    @rule(seconds=st.sampled_from([1, 59, 60, 61]))
    def advance_time(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)

    @rule(hidden=st.booleans())
    def set_inventory_visibility(self, hidden: bool) -> None:
        # An empty list says nothing about the instances still being billed.
        self.cloud.hide_droplet_list = hidden

    @precondition(
        lambda self: self.instance_id is not None and not self.cloud.hide_droplet_list
    )
    @rule()
    def up_from_empty_store(self) -> None:
        # A different workspace sees the billed VM only through the provider.
        with TemporaryDirectory() as directory:
            other, _, _, _ = _setup_manager(Path(directory), transport=self.cloud)
            with self.read_only(), pytest.raises(LeaseRuntimeError) as refused:
                other.up(project="other")
            assert refused.value.guidance.error_code == "CONCURRENCY_LIMIT_REACHED"
            assert not other.store.list_active()

    def released(self) -> None:
        if self.instance_id is not None:
            assert self.instance_id not in self.cloud.droplets
        with self.read_only():
            status = self.manager.status(run_id=self.run_id).to_compact_dict()
        expected = (
            "destroyed_confirmed"
            if self.instance_id is not None
            else "failed_no_instance"
        )
        (row,) = status["leases"]
        assert row["run_id"] == self.run_id and row["archived"]
        for item in (row, status):
            assert item["teardown_confirmed"] and item["teardown_status"] == expected
        self.run_id = None
        self.instance_id = None
        self.unconfirmed = False

    @precondition(lambda self: self.run_id is not None and self.instance_id is None)
    @rule()
    def confirm_absent(self) -> None:
        # An explicit attestation is allowed only when no allocation occurred.
        assert self.run_id is not None and set(self.cloud.droplets) == {MANUAL_VM}
        offset = len(self.cloud.requests_log)
        result = self.manager.destroy(self.run_id, confirm_absent=True)
        assert isinstance(result, LeaseRecord) and result.state == LeaseState.FAILED
        assert all(method == "GET" for method, _, _ in self.cloud.requests_log[offset:])
        self.released()

    @property
    def missing_match(self) -> bool:
        return self.unconfirmed and (
            self.instance_id is None or self.cloud.hide_droplet_list
        )

    @precondition(lambda self: self.run_id is not None)
    @rule(error=st.sampled_from([None, 403, 503, "stuck"]))
    def destroy(self, error: int | str | None) -> None:
        assert self.run_id is not None
        if self.missing_match:
            with pytest.raises(LeaseRuntimeError) as missing:
                self.manager.destroy(self.run_id)
            assert missing.value.guidance.error_code == "PROVISION_UNCONFIRMED"
            return
        self.allowed_delete = self.instance_id
        if error is not None:
            with (
                patch.multiple(
                    self.cloud,
                    delete_error=error if isinstance(error, int) else None,
                    never_404_on_delete=error == "stuck",
                ),
                pytest.raises(LeaseRuntimeError) as failed,
            ):
                self.manager.destroy(self.run_id, confirm_timeout_s=1)
            guidance = failed.value.guidance
            assert guidance.error_code == "DESTROY_UNCONFIRMED"
            assert guidance.retryable == (error != 403)
            assert not guidance.safe_to_provision
            saved = self.manager.store.load(self.run_id)
            assert saved is not None and saved.state == LeaseState.DESTROY_FAILED
            self.unconfirmed = False
            self.reap_after = self.now
            return
        result = self.manager.destroy(self.run_id)
        assert isinstance(result, LeaseRecord) and result.state == LeaseState.DESTROYED
        self.released()

    @rule(project=st.sampled_from(["demo", "other"]))
    def reap(self, project: str) -> None:
        eligible = (
            self.run_id is not None
            and project == "demo"
            and self.now >= self.reap_after
        )
        if eligible and not self.missing_match:
            self.allowed_delete = self.instance_id
        report = self.manager.reap(project=project)
        assert report["destroy_targets"] == ([self.run_id] if eligible else [])
        if eligible and self.missing_match:
            assert report["error_code"] == "PROVISION_UNCONFIRMED"
            assert not report["destroyed"] and not report["safe_to_provision"]
            return
        assert report["ok"] and report["destroyed"] == report["destroy_targets"]
        if eligible:
            self.released()

    @rule()
    def restart(self) -> None:
        self.manager, _, _, _ = _setup_manager(self.root, transport=self.cloud)

    @contextmanager
    def read_only(self) -> Generator[None]:
        store = self.manager.store

        def snapshot() -> dict[Path, bytes]:
            return {
                path: path.read_bytes()
                for folder in (store.leases_dir, store.archive_dir)
                for path in folder.glob("*.json")
            }

        before = snapshot()
        offset = len(self.cloud.requests_log)
        yield
        assert before == snapshot()
        assert all(method == "GET" for method, _, _ in self.cloud.requests_log[offset:])

    @rule()
    def preview(self) -> None:
        with self.read_only():
            self.manager.reap(project="demo", dry_run=True)
            plan = ProvisionSpec(project="demo")
            if self.run_id is None:
                self.manager.plan_provision(plan)
            else:
                with pytest.raises(LeaseRuntimeError) as refused:
                    self.manager.plan_provision(plan)
                assert refused.value.guidance.error_code == "CONCURRENCY_LIMIT_REACHED"

    @invariant()
    def protected_and_managed_instances(self) -> None:
        # An accepted DELETE can leave the VM visible until a later poll.
        for method, path, _ in self.cloud.requests_log[self.request_offset :]:
            if method == "DELETE":
                assert self.allowed_delete is not None
                assert path == f"/v2/droplets/{self.allowed_delete}"
        self.request_offset = len(self.cloud.requests_log)
        self.allowed_delete = None
        expected = {MANUAL_VM}
        if self.instance_id is not None:
            expected.add(self.instance_id)
        assert set(self.cloud.droplets) == expected
        assert len(self.created) == self.expected_creates

    @invariant()
    def reservation_survives_until_release(self) -> None:
        slots = [lease.run_id for lease in self.manager.store.list_active()]
        assert slots == ([self.run_id] if self.run_id else [])

    @invariant()
    def no_false_teardown(self) -> None:
        with self.read_only():
            status = self.manager.status(run_id=self.run_id).to_compact_dict()
        if self.run_id is None:
            assert status["teardown_confirmed"] and status["teardown_status"] == "clean"
            return
        (row,) = status["leases"]
        assert row["run_id"] == self.run_id and not row["archived"]
        for item in (row, status):
            assert not item["teardown_confirmed"]
            assert item["teardown_status"] not in {
                "clean",
                "destroyed_confirmed",
                "failed_no_instance",
            }


TestLeaseProperties = LeaseProperties.TestCase
TestLeaseProperties.settings = settings(
    max_examples=50, stateful_step_count=20, deadline=None
)
