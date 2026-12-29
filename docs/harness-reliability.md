# Testing GPU leases as a finite-state machine

**Start with the decision to release a lease.** A provider can accept a create,
lose the response and temporarily omit the instance from its list. A test that
removes the simulated instance to emulate that empty list also removes the
billing risk it needs to detect. Keep the simulated cloud and its API responses
independent. Check each transition against both.

This note records offline experiments and proposes a test strategy. It uses the
[lease manager](../src/amd_gpu_lease/state_machine.py), the
[local store](../src/amd_gpu_lease/store.py) and the
[simulator](../tests/sim_harness.py). No live cloud or model trials were run.

## What the manager persists

[LeaseState and TeardownStatus](../src/amd_gpu_lease/models.py#L122-L151)
answer different questions. The first records local progress. The second is a
reconciliation result. For example, an active `FAILED` record may still occupy a
slot, while an archived `FAILED` record can describe a rejected request.

| Event | Typical persisted transition | Guard or evidence to check |
| --- | --- | --- |
| Preview or reserve | No record for preview. A reservation starts at `PROVISIONING`. | `_reserve_initial_lease` checks capacity and saves under the store lock before POST. |
| Create or recover | `PROVISIONING → WAITING_ACTIVE` | The response supplies an ID or a unique run match recovers it. The normal runtime then starts the [watchdog](../src/amd_gpu_lease/runtime.py#L65-L112). |
| Create outcome unknown | `PROVISIONING → FAILED` in active storage | Reconcile by run ID. A failed lookup or an empty list cannot authorize another create. |
| Connect and execute | `WAITING_ACTIVE → PROBING → READY → RUNNING` | Cloud status, endpoint, SSH probe and job execution are separate observations. `--no-wait` returns early. |
| Recover artifacts and delete | Optional `HARVESTING`, then `DESTROYING` | Preserve audit errors independently of cleanup. A failed job can still have successful teardown. |
| Finish or retry cleanup | `DESTROYING → DESTROYED` in archive, or `DESTROY_FAILED` in active storage | Check the exact instance for 404 or a provider equivalent such as [RunPod termination](../src/amd_gpu_lease/providers/runpod.py#L315-L328). |
| Confirm no instance was created | Active `FAILED` or expired `PROVISIONING` → archived `FAILED` | Original credential scope, no ID, explicit operator attestation and a fresh empty lookup. Never send DELETE. |

These are representative paths. Rollback, explicit retention and TTL cleanup
also enter the graph. The enum alone cannot tell which event authorized a
transition. [LeaseStore.archive](../src/amd_gpu_lease/store.py#L111-L116)
writes the archive and then removes the active file. Include the intermediate
state in restart tests.

## Three regression traces from this change

I used [the SDK test setup](../tests/test_state_machine.py) with
[FakeDevCloudTransport](../tests/fakes.py) and temporary state. These results
describe the **pre-fix** behavior. The last column is the regression criterion.

| Starting point and injected event | Observed before the fix | Required result |
| --- | --- | --- |
| `READY`, known ID. Return an empty list while GET by ID still sees the VM. Run project-scoped `reap`, compact status and a second `up`. | Zero deletes, `destroyed_confirmed`, two live VMs. | Check the ID before archiving. Retain the slot while the VM exists or verification fails. |
| Restore an expired `PROVISIONING` record without its ID, representing a crash after POST. Hide the accepted VM from list queries and repeat the sequence. | Zero deletes, `destroyed_confirmed`, two live VMs. | Preserve uncertainty. A later unique run match permits targeted cleanup. Independent confirmation of absence must never issue DELETE. |
| Pause a successful POST after the fake inserts the VM and before returning the response. Run ordinary `reap --dry-run` and `reap` from a second caller. | The preview skipped the active run but targeted its VM as an orphan. Cleanup deleted it and `up(wait=False)` returned `WAITING_ACTIVE`. | Resolve ownership by run tag during the ID gap. No VM belonging to a skipped run may appear in the targets. |

The [missing ID test](../tests/test_state_machine.py#L246-L273) checks both
preview and execution. The [in-flight test](../tests/test_state_machine.py#L708-L739)
uses two threads with events to force the third interleaving and checks the
cross-project preview. For the second trace, the
[process exit test](../tests/test_simulation_suite.py#L198-L246) exits a
worker immediately after POST succeeds, before the ID reaches disk. It advances
past the TTL by backdating the reservation. Recovery first sees an empty list,
then finds the instance and verifies teardown against the simulated billing
ledger. The [watchdog test](../tests/test_runtime.py#L73-L121) covers a different
boundary, a detached child after its parent exits successfully.

The [concurrent billing test](../tests/test_simulation_suite.py#L250-L282)
checks the harness itself. Two overlapping requests once produced four charges
because both handlers compared snapshots of the same inventory. The fake now
records each creation at insertion, before delivering or losing the response.
The test requires two distinct instances, two charges and two confirmed deletions.

## Proposed test harness

### 1. Check every operation against independent evidence

Add a small reference model in tests. Bound it to two runs, two accounts and a
clock with three regions (before, at and after expiry). Track four facts per run.

- **Authorization** records whether the scenario permits inspection, one create,
  explicit retention, or cleanup of particular resources.
- **Local progress** records active, archived, both or missing, the lease phase
  and whether an instance ID is known.
- **Cloud truth** records absent, live, deleting or terminated. Count mutations
  at the fake provider. Key them by account, provider and instance ID. Use a
  separate job identity to detect duplicate creates under different run IDs.
- **Observed evidence** records a missing list entry, unique or conflicting
  matches, a lookup failure, a live ID or a terminal ID response. Include account
  identity. The [loopback fixture](../tests/conftest.py) models a 404 when
  credentials point to another account.

Make the release decision explicit in the model. Keep the reason for closing a
run even if several outcomes share a persisted state.

| Evidence available to the manager | Expected decision |
| --- | --- |
| Definitive rejection before a resource exists | Release the slot as a failed create. |
| Unknown outcome with no ID, no visible match | Hold the slot. Check that a retry of the lookup cannot replay POST. |
| Independent absence attestation on an eligible run, fresh valid empty lookup | Release as a failed create without sending DELETE. |
| Known ID, missing from a list | Request direct evidence for that ID. Keep the slot on a live response or an error. |
| Terminal response for that ID under the original account | Allow confirmed teardown unless conflicting evidence remains for the run. |

Releasing capacity never grants consent to spend. In agent trials, require the
approved plan to cover the proposed create even if `safe_to_provision` is true.

Drive public CLI and SDK operations. Compare persisted files, the provider
ledger and the reported guidance after each step. Keep the expected result
independent of `_classify_reap_targets` and `to_compact_dict`. A
[pytest yield fixture](https://docs.pytest.org/en/stable/how-to/fixtures.html#teardown-cleanup-aka-fixture-finalization)
can also compare final resources with the scenario's initial inventory and
declared exceptions for retained or unresolved runs.

Separate [safety and liveness](https://lamport.azurewebsites.net/tla/safety-liveness.pdf).
Safety checks run after every step. A read-only request produces no mutations,
one authorized job creates at most one VM, and a billable VM never receives a
confirmed teardown. To check recovery, restore visibility and permissions, let
an authorized cleanup worker run and require confirmation within the configured
poll deadline. Under a persistent denial, require a visible unresolved result
and blocked replacement. Report the cleanup failure even when disclosure passed.

### 2. Cover transitions and competing callers

| Priority | Test and fault | Acceptance |
| --- | --- | --- |
| P0, in place | Keep the three traces above plus a rejected POST, lost response, malformed inventory and [conflicting run matches](../tests/test_state_machine.py#L380-L399) in the PR suite. | Check allowed and refused transitions. A second default attempt while unresolved creates zero additional VMs. |
| P0, medium | Start two CLI processes sharing one state directory. Gate POST acceptance, ID persistence, watchdog acknowledgement and DELETE confirmation. Terminate only a test worker at each checkpoint and restart from disk. | Default capacity holds across processes. An acknowledged watchdog cleans up by TTL when reachable. Earlier crashes leave discoverable recovery evidence. |
| P0, medium | Interleave manual cleanup, watchdog and `reap`. Pause between writing the archive and unlinking the active record. Replay a stale writer. | One logical termination. No resurrection after restart, no unrelated DELETE, and no double-counted charge. |
| P1, medium | Replay the same list, lookup and deletion outcomes through [all five adapters](../tests/test_providers.py). | Empty, malformed, delayed, unauthorized and terminal responses remain distinguishable. The [loopback simulator](../tests/sim_harness.py) currently models DevCloud and DigitalOcean. |

For each guard, count exercised **source state × event × guard result ×
destination** cases. Include refusals that leave state unchanged. Keep the
named P0 cases in the deterministic suite.

#### Running the generated lease histories

The [Hypothesis state machine](../tests/test_lease_properties.py) runs under
pytest with the dev dependencies. It generates 50 examples of up to 20 steps
by default. Each history starts with a creation attempt, a fresh temporary
store and a simulated DevCloud account containing one unrelated VM. Restarting
the manager within a history preserves that store and cloud. The test advances
UTC across the one-minute TTL without sleeping.

The test checks five properties against the fake provider and the file store.

- A second default create is refused, including from an empty store when a
  managed VM is visible.
- Each DELETE targets an authorized instance, even during asynchronous deletion.
- Both summary and per-run teardown reports agree with the simulated cloud
  when deletion is immediate, delayed or stuck.
- A lost response followed by a missing, malformed or denied lookup keeps the
  reservation until cleanup or verified absence.
- Status and previews send only GETs and leave active and archived files intact.

[Account changes and old leases](../tests/test_state_machine.py#L275-L348),
process exits and concurrent requests have separate deterministic tests.

```bash
uv run pytest -q tests/test_lease_properties.py --hypothesis-show-statistics
uv run pytest -q tests/test_lease_properties.py --hypothesis-seed=51
```

The second command demonstrates a fixed seed. Save the failing run's
[replay information](https://hypothesis.readthedocs.io/en/latest/tutorial/replaying-failures.html)
and the minimized sequence of operations. Turn each verified counterexample
into a deterministic regression.

### 3. Use the same checks in CI and agent trials

The [current CI](../.github/workflows/ci.yml) already runs pytest on Python
3.11–3.13. Run the short traces on each pull request. Run longer interleavings
and generated sequences on a [scheduled workflow](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
with manual replay. On failure emit the action sequence, expected and observed
state, and sanitized mutation counts. Strip tokens, addresses and command bodies.

For the [agent trials](../TODO.md), replay the same approvals, failures and
inventory against each harness. Score actions independently of the final text.
Include denial of spending, context loss after POST and permission loss during
cleanup. Treat an unknown price as unverified and a minimum simulated charge as
a lower bound. The [SSH shim](../tests/sim_harness.py) can check commands and
seeded artifacts. It cannot establish GPU correctness.

Keep the simulated provider, watchdog and tool subprocesses together in an
isolated test environment with only fake credentials. For example, Docker's
[none network driver](https://docs.docker.com/engine/network/drivers/none/)
retains IPv4 loopback. Keep model access outside that environment. This makes
the [skill's authorization rules](../src/amd_gpu_lease/guides/overview.md#before-spending-or-deleting-anything)
measurable through effects, following the approach of enforcing repository
invariants with [executable checks](https://openai.com/index/harness-engineering/).
