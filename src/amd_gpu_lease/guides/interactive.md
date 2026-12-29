# Mode B · multiple rounds on one lease

Use a single short lease for rapid edits. Stage the first iteration and review
the exact plan (`amd-gpu-lease skill discovery`) before provisioning. These
examples target a DevCloud VM with Docker, a verified `rocm` image and
direct SSH. Run from a stable local directory in one Bash session.

```bash
umask 077
OUT=$(mktemp -d "$PWD/tune.XXXXXXXX")
up=(up --provider devcloud --project kernel-tune --task "tune kernel"
    --size "$SIZE" --region "$REGION" --image "$IMAGE" --in-container rocm
    --artifact-dir "$OUT" --expect out/best_result.json --ttl 45 --json)
amd-gpu-lease "${up[@]}" --dry-run
```

Only after authorization run `amd-gpu-lease "${up[@]}" >"$OUT/lease.json"`.
Check the exit code and JSON immediately. If unsuccessful or missing an ID,
go to recovery (`amd-gpu-lease skill recovery`). Record the destroy command before
connecting. `ready` indicates the SSH banner was detected. Authentication,
Docker readiness and the GPU still need checking.

## Connect, bound each round and copy changes

```bash
field() {
  python3 -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1" <"$OUT/lease.json"
}
RUN_ID=$(field run_id)
PROVIDER=$(field provider)
DEST="$(field ssh_user)@$(field public_ip)"
PORT=$(field ssh_port)
KEY=$(field ssh_key_path)
DEADLINE=$(field ttl_deadline)
ssh_opts=(-o BatchMode=yes -o IdentitiesOnly=yes -o ForwardAgent=no
          -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=6
          -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$OUT/known_hosts" -i "$KEY")
remaining() {
  python3 -c 'import datetime as d,sys,time; print(int(d.datetime.fromisoformat(sys.argv[1]).timestamp()-time.time())-240)' "$DEADLINE"
}
remote() {
  local seconds
  seconds=$(remaining) && (( seconds > 0 )) || return 124
  timeout "$seconds" ssh "${ssh_opts[@]}" -p "$PORT" "$DEST" "$@"
}
tune_round() {
  local seconds
  bash -n ./iterate.sh || return
  remote 'docker exec rocm mkdir -p /root/lease_job/out' || return
  seconds=$(remaining) && (( seconds > 0 )) || return 124
  timeout "$seconds" scp "${ssh_opts[@]}" -P "$PORT" ./iterate.sh "$DEST:/root/iterate.sh" || return
  remote 'docker cp /root/iterate.sh rocm:/root/lease_job/iterate.sh &&
          docker exec -w /root/lease_job rocm bash ./iterate.sh'
}
```

Use `tune_round` after each local edit. This example needs local GNU `timeout`.
Stop before the four-minute reserve or after two unclear failures. Upload only
changed sources with the same SCP options. The observed DevCloud `/shared-docker`
mount can avoid copying large inputs twice. Verify the mount inside and outside
the container before relying on it. Write checkpoints to
`/root/lease_job/out/best_result.json` inside `rocm` for final salvage.

For a native pod or a host with ROCm, replace Docker steps with a direct
remote `mkdir`, upload and `cd` into the lease's actual `remote_dir`. When the
configured SSH proxy is required, prefer `load_manager(PROVIDER).executor`.
Its `wait_for_ssh`, `upload` and `run_command` take host, port, `key_path=Path(KEY)`,
`user=` and a bounded `timeout_s=`. Never paste proxy secrets into logs.

## Finish even on failure

Put cleanup in the controlling harness's `finally` or an exit trap as soon as
the lease is ready. Do not rely on a sequence connected only with `&&`.
Always attempt both commands and preserve both exit codes.

```bash
destroy_rc=0
amd-gpu-lease destroy "$RUN_ID" --provider "$PROVIDER" --json >"$OUT/destroy.json" || destroy_rc=$?
status_rc=0
amd-gpu-lease status --provider "$PROVIDER" --json || status_rc=$?
printf 'destroy exit %s, status exit %s\n' "$destroy_rc" "$status_rc"
```

Check `state` and `artifact_audit` in `destroy.json` and confirm the target
is absent from status (or run
`amd-gpu-lease status --provider "$PROVIDER" --run-id "$RUN_ID" --compact --json`
after context loss to confirm `teardown_confirmed=true`). Use
recovery (`amd-gpu-lease skill recovery`) on uncertainty.
