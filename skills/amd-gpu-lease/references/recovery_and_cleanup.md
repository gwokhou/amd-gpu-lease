# Recovery and cleanup

## Read-only investigation

Use the exact project tag from the lease. The CLI otherwise derives a tag from
the current repository or directory. Check each configured provider separately.

```bash
amd-gpu-lease status --provider "$PROVIDER" --json
amd-gpu-lease reap --provider "$PROVIDER" --project "$PROJECT" --dry-run --json
```

After context loss or output truncation, use
`amd-gpu-lease status --provider "$PROVIDER" --compact --json` (optionally with
`--run-id "$RUN_ID"`) to verify lease identity, remaining TTL, artifact
progress and `teardown_confirmed` in one short JSON summary.

- Match `active_leases` by project, `run_id` and `instance_id`. Review
  `expired_run_ids`, `stale_local_run_ids`, `orphan_cloud_instance_ids` and
  `unmanaged_cloud_instance_ids`. A missing local lease can mean another host
  owns the instance. Never assume an orphan is idle.
- Review `scope_project`, `destroy_targets`, `stale_archived`, `skipped_active`
  and `other_projects_with_reapable`. During preview these are proposed changes.
  A bare `reap` can archive local records and delete managed instances.
- If creation timed out, check the recorded run tag and cloud inventory before
  considering another job. Never repeat a create request to discover whether
  the first one succeeded. If the API is unavailable, disclose the uncertainty
  and use the provider console to verify the ID and billing state.
- On `LEASE_SCOPE_UNVERIFIED`, restore the original credentials, endpoint and
  Hot Aisle team. Older leases and rotated credentials require a unique live
  run match with the recorded instance ID, if known. Keep the reservation
  when ownership cannot be verified. Do not use `--confirm-absent` to bypass
  this check.

## Unconfirmed creation

`PROVISION_UNCONFIRMED` keeps the local concurrency slot. A crash before saving
the instance ID can also leave a `provisioning` reservation. An empty list
alone cannot release either reservation. If the instance appears, use the
authorized targeted teardown below. For known IDs missing from inventory,
`reap` checks each ID directly before proposing or performing archival.

Only after the operator verifies in the original provider account that no
instance was created, use
`amd-gpu-lease destroy "$RUN_ID" --provider "$PROVIDER" --confirm-absent --json`
or `manager.destroy(run_id, confirm_absent=True)`. This requires a failed create
or an expired `provisioning` reservation without an ID and a fresh, valid lookup
with no match. It sends no DELETE. The archived state is `failed` and compact
status reports `failed_no_instance`. If the lookup fails, keep the reservation.

## Authorized teardown

For the current job or an individually authorized target, use the confirmed
provider and run ID. Prefer the run ID to a numeric ID shared across clouds.
Keep the working directory stable or use absolute artifact paths.

```bash
amd-gpu-lease destroy "$RUN_ID" --provider "$PROVIDER" --json
amd-gpu-lease status --provider "$PROVIDER" --json
```

For bulk cleanup require authorization for the previewed provider, project and
IDs. Recheck the preview immediately. If targets changed, stop. To limit deletion
to a fixed set, destroy each authorized target individually. Bulk `reap`
recomputes its targets when `--dry-run` is removed. Require separate explicit
permission for `--all-projects` or `--include-active`. Check `errors`, `destroyed`
and status again. When failures differ, follow each entry's `next_action` and
retry only the targets marked `retryable`. Leave unmanaged resources untouched.

## Failure handling

- On SSH timeouts use the recorded user and port, check key and proxy settings,
  then retry within the remaining TTL. After two unclear failures stop the job.
  Preserve available output using `destroy` with the manifest. For additional
  paths use `--salvage-dir` and `--expect`. Do not defer cleanup for perfect logs.
- `run` returns `lease.state`. A direct `destroy` returns `state`. Require
  `destroyed` and confirm this run and instance are absent from status.
  The adapters accept provider-confirmed HTTP 404 or equivalent termination.
  Unrelated active instances do not change this specific outcome.
- A nonzero command may still have destroyed its lease. Inspect the JSON even
  after failure. A failed delete or confirmation can leave `destroy_failed`.
  Inspect status, retry targeted cleanup of the authorized lease, then escalate
  to the console if unresolved. Report provider, project, IDs, deadline,
  remaining billing risk, last error and next command. Do not start a replacement
  until the earlier lease is accounted for. The watchdog is a fallback.
