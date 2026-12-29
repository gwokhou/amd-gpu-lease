# Changelog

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
