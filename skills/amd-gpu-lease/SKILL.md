---
name: amd-gpu-lease
description: >-
  Use this skill whenever the user asks to query live AMD GPU availability/pricing,
  rent, provision, benchmark, profile, debug, tune kernels on, build automation
  for, or clean up cloud AMD Instinct GPUs (MI300X, MI325X, MI350X, MI355X) across
  AMD Developer Cloud, DigitalOcean, Hot Aisle, RunPod, or Vultr—including prompts
  like "find the cheapest 1x MI300X right now", "test/benchmark this on MI300X",
  "spin up a cloud AMD GPU to debug/tune", or "check if any cloud GPU is still running".
---

# Multi-Provider AMD GPU Lease Runbook (`amd-gpu-lease`)

Use the `amd-gpu-lease` CLI (installed on `PATH`) or the `amd_gpu_lease` Python package to discover account-live AMD Instinct GPU offers and manage cloud GPUs as a fail-closed lease state machine across projects.

For verified MI300X remote container layout details (TheRock, SSH `2222`, `/shared-docker`, execution traps), provider-specific notes, and Mode C Python SDK / `CatalogService` examples, see [references/python_sdk_and_env.md](./references/python_sdk_and_env.md).

## Supported Providers

| Provider (`--provider`) | GPU Families | Topology | Mode | Verification | Auth Env Var(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `devcloud` (default) | MI300X, MI325X, MI355X | 1x / 8x | VM (`rocm` container) | `live_verified` | `AMD_DEVCLOUD_TOKEN` |
| `digitalocean` | MI300X, MI325X, MI350X, MI355X | 1x / 8x | VM | `spec_implemented` | `DIGITALOCEAN_TOKEN` / `DO_API_TOKEN` |
| `hotaisle` | MI300X, MI355X | 1x / 2x / 4x / 8x | VM (`ssh_user=hotaisle`) | `spec_implemented` | `HOTAISLE_API_KEY` (+ `HOTAISLE_TEAM`) |
| `runpod` | MI300X | 1x / multi | Container Pod (NAT SSH) | `spec_implemented` | `RUNPOD_API_KEY` |
| `vultr` | MI300X, MI325X, MI355X | 8x | Bare Metal | `spec_implemented` | `VULTR_API_KEY` |

## Guardrails (Non-Negotiable)

- **No unsolicited billing:** Only provision a paid instance when explicitly requested; stay in Mode 0 (`init --print-scopes`, `providers`, `offers`, `doctor`, `status`, `catalog`, `reap`, or `run/up --dry-run`) for exploratory or preflight checks.
- **Query live account inventory & preview cost before booting:** Run `amd-gpu-lease providers --json` (checks `token_source`) and `amd-gpu-lease offers --gpu MI300X --single-gpu --json` (zero billing) to confirm real-time stock, pricing, and region availability on the user's configured accounts; use `run --dry-run` / `up --dry-run` when previewing max estimated spend before provisioning.
- **Guide minimal token setup if unconfigured:** If a target provider has `token_source == null`, direct the user to run `amd-gpu-lease init --provider <p>` (or `init --provider <p> --print-scopes`) for least-privilege Custom Scopes—never ask for Full Access tokens.
- **Stage locally first, boot GPU last:** Complete all local edits, lint/tests, syntax checks, and upload bundle staging *before* creating an instance. Never run untested inline post-processing at the tail of a paid job; flush compact checkpoints incrementally and wrap Mode A scripts in `trap pack_outputs EXIT`.
- **Destroy, never just Power Off / Stop:** On AMD DevCloud & DigitalOcean, `Power Off` retains full hourly GPU billing; on RunPod, stopped pods still charge storage. Lifecycle ends only on confirmed `DELETE` -> HTTP `404` (`state == "destroyed"`).
- **Zero-idle-VM across turns:** Never end a turn with an active instance unless the user explicitly asks to keep it alive (cap `--ttl <= 45` min and report `provider`, `run_id`, `public_ip`, `ssh_port`, `ttl_deadline`, and `destroy` command).
- **Zero-secret remote rule:** Keep provider tokens strictly in `~/.config/amd-gpu-lease/credentials.env` (`0600`); never embed tokens in `user_data`, scripts, or git.
- **Single-instance safety cap:** Respect `max_concurrent_instances=1` unless the user explicitly authorizes `--allow-multiple`.
- **Project naming:** Pass a concise `--project <slug>` (instance hostnames are automatically normalized to RFC-1123 DNS labels).
- **Declare expected artifacts & disclose completeness:** Always pass `--task`, `--artifact-dir`, and `--expect [local_rel=]remote_path[:optional]` under `--remote-dir` (defaults to `/root/lease_job` for `root` providers or `/home/hotaisle/lease_job` for `hotaisle`; relative `--expect` paths resolve under `--remote-dir`). Inspect `artifact_status`/`artifact_audit` and disclose any `partial`, `verify_failed`, or `none_salvaged` items verbatim.
- **Billing, circuit breaker & WAN efficiency:** Batch checks into one script (Mode A) or reuse one short lease (Mode B). **Circuit breaker:** stop and report after 2 consecutive unclear failures. Use server CPUs (`MAX_JOBS`/`CMAKE_BUILD_PARALLEL_LEVEL`) for heavy reduction and pull back only compact `.tar.gz` / `KB`-scale `.json`/`.md` summaries. Budget first-boot JIT warm-up into `--ttl` and enforce a `SOFT_CUTOFF` 3–4 min before `--ttl`.
- **Match container vs. VM execution:** Use `--in-container rocm` on VM images that package ROCm inside Docker (e.g., AMD DevCloud pre-baked images). Omit `--in-container` on container-native providers (`--provider runpod`) where SSH lands directly inside the ROCm container.

## Execution Mode Routing

| Intent | Mode | Lifecycle |
| :--- | :--- | :--- |
| Compare live GPU offers, quota, images, or leaked instances | **Mode 0: Inspect / Query / Reap** (`providers`, `offers`, `doctor`, `status`, `catalog`, `reap`) | Zero provisioning; zero billing |
| Bounded remote run/benchmark/tune | **Mode A: `run` (Default)** | One-shot closed loop; auto-destroys to `404` in `finally` |
| `>= 2` rapid SSH edit-compile-run iterations in one turn | **Mode B: Intra-Turn Short Lease** (`up` -> SSH -> `destroy`) | Reuse one instance; **must `destroy` + verify `status` before replying** |
| Reusable Python harness or local real-time catalog API | **Mode C: Python Library / `serve-catalog`** (`LeaseManager`, `CatalogService`) | Typed API ([python_sdk_and_env.md](./references/python_sdk_and_env.md)) |

## Standard Workflows (always pass `--json`)

### 1. Live Offer Discovery & Pre-Flight Check (Mode 0)

```bash
amd-gpu-lease providers --json
amd-gpu-lease offers --gpu MI300X --single-gpu --json
amd-gpu-lease doctor --provider devcloud --json
amd-gpu-lease status --provider devcloud --json
```

Confirm `"ok": true` and `active_cloud_instances == 0`. Use `catalog --provider <p> --json` to inspect current sizes, regions, and image slugs for a specific provider.

### 2. Mode A — Ephemeral Closed-Loop Job (Default)

```bash
amd-gpu-lease run \
  --provider devcloud \
  --project my-project \
  --task "benchmark mi300x kernel" \
  --image <vllm-or-rocm-image-slug> \
  --in-container rocm \
  --upload ./bundle.tar.gz \
  --script ./bench.sh \
  --artifact-dir ./data/run_out \
  --expect /root/lease_job/out/summary.json \
  --expect /root/lease_job/out/results.tar.gz \
  --expect /root/lease_job/out/bench.log:optional \
  --verify "test -s ./data/run_out/summary.json" \
  --ttl 30 \
  --json
```

### 3. Mode B — Intra-Turn Multi-Round Debug / Tuning

```bash
amd-gpu-lease up \
  --provider devcloud \
  --project my-project \
  --task "multi-round kernel tuning" \
  --in-container rocm \
  --artifact-dir ./data/tune_out \
  --expect /root/lease_job/out/best_result.json \
  --ttl 45 \
  --json
# Iterate via mgr.executor or ssh (check ssh_user & ssh_port in the JSON response)
amd-gpu-lease destroy <run_id> --json
amd-gpu-lease status --provider devcloud --json
```

### 4. Crash Recovery & Orphan Cleanup

```bash
amd-gpu-lease status --provider <p> --json
amd-gpu-lease reap --provider <p> --dry-run --json
amd-gpu-lease reap --provider <p> --json
```

Add `--all-projects` only when intentionally reaping across multiple repositories.
