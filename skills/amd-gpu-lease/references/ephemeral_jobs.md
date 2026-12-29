# Mode A · one-shot jobs

Use one `run` for a bounded script. Inspect the [provider](./provider_specifics.md)
and [select a plan](./discovery_and_selection.md) first. Use a fresh output
directory per attempt. Stage only reviewed files and exclude secrets.

The example targets a DevCloud Docker VM. Set `SIZE`, `REGION` and `IMAGE` to
the chosen catalog entries. Prepare `bench.sh` and `bundle.tar.gz` locally.
`--upload` copies without extraction. Use the absolute work directory on
non-Docker hosts, since the SSH login directory can differ.

```bash
set -euo pipefail
bash -n ./bench.sh
tar -tzf ./bundle.tar.gz >/dev/null
ARTIFACTS=$(mktemp -d "$PWD/bench.XXXXXXXX")
job=(run --provider devcloud --project kernel-bench --task "measure kernel latency"
     --size "$SIZE" --region "$REGION" --image "$IMAGE" --in-container rocm
     --upload ./bundle.tar.gz --script ./bench.sh --remote-dir /root/lease_job
     --artifact-dir "$ARTIFACTS" --expect summary.json=out/summary.json
     --expect out/results.tar.gz --expect out/bench.log:optional
     --verify "test -s '$ARTIFACTS/summary.json'" --ttl 30 --json)
amd-gpu-lease "${job[@]}" --dry-run
```

In the same Bash session, only after paid authorization and successful preflight,
run `amd-gpu-lease "${job[@]}"`. Capture JSON even on nonzero exit. For host or
pod execution remove `--in-container` and adjust the work directory.

## Remote script contract

- Start with `set -euo pipefail`, create `out/`, set up a `pack_outputs` function
  and install `trap pack_outputs EXIT` before risky operations. Extract the
  uploaded archive explicitly. Write results incrementally. The trap cannot run
  after an abrupt host loss.
- Budget startup, JIT, compilation and tests. Calculate an absolute UTC
  `SOFT_CUTOFF` just before launching from the local time plus TTL minus four
  minutes. Pass it in the staged script or job inputs. Bound each long command
  with the remaining time and stop when no time remains. The CLI's remote timeout
  alone reserves less time. Check for early service process exit while waiting
  for HTTP readiness.
- Reduce large traces remotely. Keep `summary.json`, small logs and compact
  archives under `--remote-dir`. Map different remote basenames explicitly when
  needed. Mark supporting logs optional, keep the primary result required.
  Local `--verify` runs on the user's machine. Use only trusted, locally
  prepared checks. Validate metrics and the identity of the tested build.

## Read the outcome

Check `ok`, `remote_result.returncode`, `timed_out`, `verify_returncode`,
`lease.state` and `artifact_audit.items`. Require `present` with nonempty
data for every required item. `complete` allows missing optional files.
Report `artifact_audit.disclosure` and item errors verbatim after redacting
sensitive values for `partial`, `verify_failed` or `none_salvaged`.
`not_requested` means no artifact evidence. Never report a benchmark success
based on cleanup alone. Follow [recovery](./recovery_and_cleanup.md) for
a missing result or unconfirmed teardown.
