# Changelog

## v0.4.0 (2026-12-29)

### Structured failure guidance and lease snapshots

- CLI `--json` errors, failed `run` outcomes (`RunOutcome`), non-exception
  failures (`reap` errors, `offers --strict`, `doctor`, and `init` scope
  checks), and SDK exceptions now return structured recovery guidance:
  `error_code`, `retryable`, `safe_to_provision`, and `next_action`. Exported
  `FailureGuidance`, `GuidedError`, `LeaseValueError`, `LeaseRuntimeError`,
  `LeaseTimeoutError`, `TeardownStatus`, and `classify_failure`.
- Unknown SDK call contexts now default to `safe_to_provision=false` unless the
  exception carries explicit guidance. Bulk cleanup distinguishes temporary
  failures from targets requiring operator intervention.
- Unconfirmed creates retain their concurrency slot through empty inventory
  responses. After independent verification, `destroy --confirm-absent` or
  `manager.destroy(run_id, confirm_absent=True)` releases a failed or expired
  creation without an instance ID. `reap` verifies missing IDs individually
  and protects instances still being provisioned.
- Rollback teardown failures now recommend targeted
  `amd-gpu-lease destroy <run_id> --provider <provider>` instead of bare `reap`,
  respecting user authorization boundaries.
- `LeaseRecord` now persists creation-time cost snapshots (`price_hourly`,
  `billable_minutes`, `max_estimated_cost_usd`) for auditing without changing
  provisioning or TTL behavior.

### Compact resume summary

- Added `status --compact` and `status --run-id <RUN_ID>` (and
  `ReconcileReport.to_compact_dict()` / `LeaseStore.load_archived()`) to give
  coding agents and scripts a compact JSON resume summary covering lease
  identity, remaining TTL seconds, artifact progress, and fail-closed
  `teardown_confirmed` status after context loss or truncation.
- Resume guidance checks live cloud status, IP and SSH port against the ready
  lease. Invalid instance data and conflicting RunPod inventories fail closed.

### General AMD GPU workflows, skill split, and examples

- Repositioned `README.md`, `pyproject.toml`, and `CONTRIBUTING.md` around
  on-demand AMD GPU development and testing for ROCm, HIP, PyTorch, AITER,
  vLLM, and SGLang workloads.
- Replaced the first complete `README.md` `run` example with a self-contained
  PyTorch GPU matrix-multiplication check on the default DevCloud ROCm image
  (`amddeveloperclou-pytorch2100rocm7`), keeping `examples/vllm_pr_test.sh` as
  an advanced recipe.
- Added [`examples/rocm_smoke_test.sh`](examples/rocm_smoke_test.sh) and
  [`examples/hip_kernel_test.sh`](examples/hip_kernel_test.sh) (standalone
  `hipcc` kernel verification without PyTorch or inference frameworks).
- Split `vllm_rocm_workflows.md` into
  [`rocm_workflows.md`](skills/amd-gpu-lease/references/rocm_workflows.md) and
  [`vllm_workflows.md`](skills/amd-gpu-lease/references/vllm_workflows.md) and
  updated [`SKILL.md`](skills/amd-gpu-lease/SKILL.md) routing and discovery
  metadata.

### Offline simulation suite

- Added a reusable offline simulation harness (`tests/sim_harness.py`) and
  workflow regression suite (`tests/test_simulation_suite.py`) with isolated
  credentials/state, multi-provider loopback simulation + live-cloud blocking,
  subprocess `ssh`/`scp` shims, independent billing/resource auditing, and
  framework-neutrality regressions.

## v0.3.0 (2026-12-29)

### Lease limits and cleanup

- **The concurrency limit now applies across providers and projects sharing a
  state directory.** Unconfirmed failures count until reconciled. Provisioning
  also checks managed instances on the selected provider. Check other providers
  separately for orphans. `--allow-multiple` remains an explicit override.
- **Python users can call `amd_gpu_lease.load_manager()`** to use the CLI's
  configuration and detached TTL watchdog. Direct `LeaseManager(cfg, client)`
  construction still leaves watchdog setup to the caller.
- When the watchdog is enabled, provisioning now waits for it to confirm the
  saved lease, token, API endpoint and effective Hot Aisle team. If startup
  fails, the original client attempts immediate rollback. Recreate the manager
  after changing credentials, endpoints or teams.
- Watchdog startup errors now omit credentials embedded in invalid API URLs.
- Fixed watchdog startup in processes with file descriptors above 1023.

### Catalog queries

- `offers --strict` exits 1 for incomplete queries or no matches and preserves
  partial results. Without `--strict`, both cases still exit 0.
- CLI JSON, Python `CatalogQueryResult` and `GET /v1/offers` now expose
  `query_complete` and `ok`. A complete query needs a valid catalog from every
  named provider, or every configured provider if none are named, with at least
  one responding. `ok` also requires a matching offer.
- All five providers now report malformed catalog pages as errors, including
  HTTP 200 maintenance pages. Valid empty lists still count as successful
  responses. Sizes without regions no longer appear as available or match a
  region filter.

### Previews and artifacts

- Dry runs now report the configured watchdog state and `billable_minutes`.
  A one-minute DevCloud lease uses five minutes for the estimate while keeping
  its one-minute TTL. Unknown prices yield a null estimate. Actual charges can
  exceed the estimate.
- `run` now applies each `--expect` mapping once, preventing false duplicate-path
  errors during preview and execution.

### Agent skill and examples

- Expanded the [agent skill](skills/amd-gpu-lease/SKILL.md) with workflows for
  offer selection, one-shot jobs, interactive debugging, SDK automation,
  vLLM and ROCm testing, and recovery. It calls for a read-only preview and
  explicit authorization before cleaning up pre-existing leases. The `reap`
  command itself is unchanged.
- The [vLLM PR example](examples/vllm_pr_test.sh) now accepts `--dry-run`,
  `SIZE` and `REGION`. It requires `TTL_MINUTES` of at least 5 and sets a
  cutoff for setup and tests to leave four minutes for artifact recovery.

## v0.2.0 (2026-12-29)

Initial release of the multi-provider GPU lease CLI, Python SDK, local catalog
service and coding-agent skill.
