# Changelog

## v0.5.0 (2026-12-29)

### Coding-agent skill

- `amd-gpu-lease skill` shows the installed CLI version, safety checks and available workflows. Read a specific guide with `amd-gpu-lease skill recovery` or `amd-gpu-lease skill run`. All guides work offline without credentials.
- **Upgrading from v0.4.0 or earlier?** Upgrade the CLI first, then [replace the old skill once](README.md#upgrading-the-skill). The agent now reads guides from the CLI it runs, so the guides follow future CLI upgrades and rollbacks. CLI-only users need no extra installation.

## v0.4.0 (2026-12-29)

### Upgrading from v0.3.0

- **Review active leases before upgrading.** For v0.3.0 leases and after token rotation, cleanup requires exactly one live instance matching the run ID and, if recorded, the instance ID. If the instance is already gone, a v0.3.0 reservation stays active even after a 404. `--confirm-absent` cannot release these older reservations.
- New leases store a per-run HMAC covering the provider, API endpoint and effective Hot Aisle team, keyed by the token. The token stays out of the lease file. If you see `LEASE_SCOPE_UNVERIFIED`, check the original account in the provider console and restore its settings before retrying.
- Custom backends must implement `ProviderBackend.lease_scope(run_id)`. All five built-in providers support it.

### Safer provisioning and cleanup

- **Do not repeat a timed-out create.** `PROVISION_UNCONFIRMED` keeps the concurrency slot even when the instance list is empty or a lookup fails. If the instance appears, use `destroy <RUN_ID>` to clean it up.
- Only after independently verifying that no instance was created, use `destroy <RUN_ID> --confirm-absent` or `manager.destroy(run_id, confirm_absent=True)`. This releases a failed or expired provisioning attempt with no instance ID after a fresh, valid lookup finds no match. It never sends DELETE.
- `reap` checks missing instances by ID before archiving. It also uses the run tag to protect a newly created instance until its ID reaches disk.
- All five providers reject malformed instance lists. Hot Aisle and RunPod also reject conflicting lists in the same response.

### CLI and Python SDK

- `status --run-id <RUN_ID> --compact --json` summarizes an active or archived run, including remaining TTL, artifact progress and `teardown_confirmed`. Resume guidance checks live status, IP and SSH port. Python callers can use `ReconcileReport.to_compact_dict()` and `LeaseStore.load_archived()`.
- CLI JSON failures and SDK recovery guidance now include `error_code`, `retryable`, `safe_to_provision` and `next_action`. `classify_failure()` defaults to `safe_to_provision=false` when the SDK lacks context.
- If rollback fails, the error names the run to clean up with `destroy`. After a partial `reap`, guidance identifies which targets can be retried.
- `LeaseRecord` saves `price_hourly`, `billable_minutes` and `max_estimated_cost_usd` at creation time. Actual charges can exceed the estimate.

### Examples and offline testing

- Added a [PyTorch ROCm smoke test](examples/rocm_smoke_test.sh) and a [standalone HIP kernel check](examples/hip_kernel_test.sh). Both support `--dry-run`. The agent skill now separates [general ROCm workflows](https://github.com/gwokhou/amd-gpu-lease/blob/v0.4.0/skills/amd-gpu-lease/references/rocm_workflows.md) from [vLLM workflows](https://github.com/gwokhou/amd-gpu-lease/blob/v0.4.0/skills/amd-gpu-lease/references/vllm_workflows.md).
- Added an [offline simulator](tests/sim_harness.py) that tracks instance lifetimes and simulated charges across CLI and SDK calls. [Hypothesis state machine tests](tests/test_lease_properties.py) check concurrency limits, authorized deletion, teardown reports, uncertain creates and read-only status and previews. Hypothesis is a development dependency only.

### Live verification on AMD Developer Cloud

- `amd-gpu-lease run` provisioned a single AMD Instinct MI300X in `atl1`, ran the [PyTorch ROCm example](examples/rocm_smoke_test.sh), downloaded the results and automatically deleted the instance. A separate check confirmed that no cloud instances remained.

## v0.3.0 (2026-12-29)

### Lease limits and cleanup

- **The concurrency limit now applies across providers and projects sharing a state directory.** Unconfirmed failures count until reconciled. Provisioning also checks managed instances on the selected provider. Check other providers separately for orphans. `--allow-multiple` remains an explicit override.
- **Python users can call `amd_gpu_lease.load_manager()` to use the CLI's configuration and detached TTL watchdog.** Direct `LeaseManager(cfg, client)` construction still leaves watchdog setup to the caller.
- When the watchdog is enabled, provisioning now waits for it to confirm the saved lease, token, API endpoint and effective Hot Aisle team. If startup fails, the original client attempts immediate rollback. Recreate the manager after changing credentials, endpoints or teams.
- Watchdog startup errors now omit credentials embedded in invalid API URLs.
- Fixed watchdog startup in processes with file descriptors above 1023.

### Catalog queries

- `offers --strict` exits 1 for incomplete queries or no matches and preserves partial results. Without `--strict`, both cases still exit 0.
- CLI JSON, Python `CatalogQueryResult` and `GET /v1/offers` now expose `query_complete` and `ok`. A complete query needs a valid catalog from every named provider, or every configured provider if none are named, with at least one responding. `ok` also requires a matching offer.
- All five providers now report malformed catalog pages as errors, including HTTP 200 maintenance pages. Valid empty lists still count as successful responses. Sizes without regions no longer appear as available or match a region filter.

### Previews and artifacts

- Dry runs now report the configured watchdog state and `billable_minutes`. A one-minute DevCloud lease uses five minutes for the estimate while keeping its one-minute TTL. Unknown prices yield a null estimate. Actual charges can exceed the estimate.
- `run` now applies each `--expect` mapping once, preventing false duplicate-path errors during preview and execution.

### Agent skill and examples

- Expanded the [agent skill](skills/amd-gpu-lease/SKILL.md) with workflows for offer selection, one-shot jobs, interactive debugging, SDK automation, vLLM and ROCm testing, and recovery. It calls for a read-only preview and explicit authorization before cleaning up pre-existing leases. The `reap` command itself is unchanged.
- The [vLLM PR example](examples/vllm_pr_test.sh) now accepts `--dry-run`, `SIZE` and `REGION`. It requires `TTL_MINUTES` of at least 5 and sets a cutoff for setup and tests to leave four minutes for artifact recovery.

## v0.2.0 (2026-12-29)

### Core features

- Initial release of the multi-provider GPU lease CLI, Python SDK, local catalog service and coding-agent skill.
