# amd-gpu-lease

[![CI](https://github.com/gwokhou/amd-gpu-lease/actions/workflows/ci.yml/badge.svg)](https://github.com/gwokhou/amd-gpu-lease/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/runtime%20deps-0%20stdlib-brightgreen.svg)](pyproject.toml)

Rent an AMD GPU (`MI300X`, `MI325X`, `MI350X`, `MI355X`), run a quick test or kernel build, grab your results, and make sure the machine is actually deleted when you're done.

`amd-gpu-lease` is a local CLI, Python library, and coding-agent skill for short on-demand **ROCm, HIP, PyTorch, AITER, vLLM, and SGLang** jobs. It uses your own cloud API keys directly (no proxy server, no database, no markup, and zero third-party Python dependencies).

[Quick Start](#quick-start) · [First GPU Run](#run-your-first-gpu-job) · [How Cleanup Works](#how-cleanup-works) · [Providers](#supported-providers) · [CLI Reference](#cli-reference) · [Python SDK](#python-sdk) · [Agent Skill](#coding-agent-skill)

> [!NOTE]
> - **Status:** Unofficial community tool. Tested on **Linux** with **AMD Developer Cloud (`devcloud`)**. The other four cloud adapters are written from their API specs and welcome community testing ([CONTRIBUTING.md](CONTRIBUTING.md)).
> - **Billing gotcha:** On AMD Developer Cloud and DigitalOcean, **powering off a VM does not stop billing** — only deleting it does (DevCloud also has a 5-minute minimum charge). On RunPod, stopped pods still bill storage. See [SECURITY.md](SECURITY.md) for details.

## Quick Start

Already using the agent skill? See [Upgrading the skill](#upgrading-the-skill) before replacing an older installation.

You need **Python 3.11+** and **`ssh`/`scp`** on `PATH` (Linux tested; macOS/WSL2 untested; native Windows unsupported). Your local `~/.ssh/*.pub` key is matched automatically against the public keys in your cloud account.

```bash
# 1. Install the CLI (pipx / pip also work)
uv tool install git+https://github.com/gwokhou/amd-gpu-lease

# Optional: also install the skill for coding agents (Codex, Antigravity, OpenCode, Pi, Claude Code)
npx skills add gwokhou/amd-gpu-lease -g

# 2. Save a least-privilege API token (prints required scopes, saves 0600 file, checks read access)
amd-gpu-lease init --provider devcloud

# 3. Check live 1x MI300X stock, verify SSH/account, and preview cost ($0.00)
amd-gpu-lease offers --gpu MI300X --single-gpu
amd-gpu-lease doctor --provider devcloud
amd-gpu-lease up --dry-run --provider devcloud --project demo --ttl 20
```

Preview output from `up --dry-run` (add `--json` for scripts or agents):

```text
DRY-RUN PREFLIGHT PASSED (no instance created; $0.00 billed)
  provider:        devcloud (live_verified, vm)
  project:         demo
  size / gpu:      gpu-mi300x1-192gb-devcloud (1x MI300X)
  region / image:  atl1 / amddeveloperclou-pytorch2100rocm7
  ssh / container: root (alt_port=2222), in_container=none
  remote_dir:      /root/lease_job
  ttl / estimate:  20 min (20 billable) @ $1.99/hr (est. max $0.66, watchdog=True)
  billing_note:    5-min minimum billing; Power Off retains hourly billing — billing stops only on DELETE confirmed by HTTP 404.
```

## Run Your First GPU Job

### 1. Basic PyTorch ROCm Check (Default Image)

This runs a small matrix multiplication on the default DevCloud image (`amddeveloperclou-pytorch2100rocm7` — no extra image lookup needed), checks GPU output against CPU, downloads `summary.json`, verifies it locally, and confirms the VM returns HTTP `404` after deletion:

```bash
cat > check_gpu.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /root/lease_job/out
python3 - <<'PY'
import json, torch
assert torch.cuda.is_available()
torch.manual_seed(0)
a, b = torch.randn(512, 512), torch.randn(512, 512)
err = float(((a.cuda() @ b.cuda()).cpu() - (a @ b)).abs().max().item())
assert err < 1e-3, f"max_abs_err={err}"
with open("/root/lease_job/out/summary.json", "w") as f:
    json.dump({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "max_abs_err": round(err, 8),
        "passed": True,
    }, f, indent=2)
PY
EOF

# Preview first ($0.00); drop --dry-run when you're ready to run it
amd-gpu-lease run \
  --provider devcloud \
  --project rocm-smoke \
  --task "verify PyTorch ROCm GPU computation" \
  --in-container rocm \
  --script ./check_gpu.sh \
  --artifact-dir ./data/rocm_smoke \
  --expect /root/lease_job/out/summary.json \
  --verify 'python3 -c "import json, sys; assert json.load(open(sys.argv[1]))[sys.argv[2]]" ./data/rocm_smoke/summary.json passed' \
  --ttl 15 \
  --dry-run
```

When run without `--dry-run`, output looks like:

```text
RUN OK (devcloud: gpu-mi300x1-192gb-devcloud)
  run_id:       20261229T090000Z-a1b2c3
  lease_state:  destroyed
  remote:       rc=0 duration=14.2s
  artifacts:    complete — COMPLETE: 1/1 expected artifact(s) harvested and SHA256-verified.
  pulled_to:    ./data/rocm_smoke
  verify_rc:    0
```

We also ship ready-to-run scripts in `examples/` (all support `--dry-run`, `SIZE`, `REGION`, `IMAGE`, and `TTL_MINUTES`):

- [`examples/rocm_smoke_test.sh`](examples/rocm_smoke_test.sh) — packaged version of the PyTorch check above with an `EXIT` trap so `summary.json` is still written on failure.
- [`examples/hip_kernel_test.sh`](examples/hip_kernel_test.sh) — compiles and verifies a standalone HIP C++ SAXPY kernel with `hipcc` (no PyTorch or inference framework needed).

See [ROCm workflows](src/amd_gpu_lease/guides/run.md#rocm-workflows) for profiling (`rocprofv3`), HIP/AITER builds, and 8-GPU collective tests.

### 2. Advanced Recipe: Testing a vLLM PR

[`examples/vllm_pr_test.sh`](examples/vllm_pr_test.sh) clones a vLLM PR onto an MI300X, reuses the container's pre-built `.so` extensions for fast Python PR checks, runs a targeted `pytest`, saves `summary.json` and `pytest.log` even if tests fail, and deletes the VM. Pick an image with `vllm` installed from `amd-gpu-lease catalog` (the default PyTorch image does not include `vllm`):

```bash
amd-gpu-lease catalog --provider devcloud
VLLM_IMAGE=<vllm-image-slug> \
  ./examples/vllm_pr_test.sh --dry-run 12345 tests/kernels/core/test_rmsnorm.py
```

Remove `--dry-run` to run the paid check. For C++/HIP changes, rebuild the affected extensions instead of copying `.so` files. See [vLLM workflows](src/amd_gpu_lease/guides/run.md#vllm-workflows).

<details>
<summary><strong>Notes on <code>--in-container rocm</code>, <code>--upload</code>, and <code>--expect</code></strong></summary>

- **Why `--in-container rocm`?** DevCloud's prebuilt PyTorch/vLLM VM images put ROCm and Python inside a running Docker container named `rocm`, not on the host OS. Passing `--in-container rocm` copies `--remote-dir` into the container before your command runs and copies it back out afterward. Skip `--in-container` on plain Ubuntu VMs or native container pods (`--provider runpod`).
- **Where to write output files:** Write `--expect` outputs inside `--remote-dir` (default `/root/lease_job`, or `/home/hotaisle/lease_job` on Hot Aisle) so `--in-container` syncs them back before teardown.
- **`--upload` does not auto-extract:** If you upload a `.tar.gz`, extract it in your script (`tar -xzf ...`).

</details>

## How Cleanup Works

If you only need a GPU for 15 minutes — say, to test a PR, profile a kernel, or let a coding agent iterate — heavy cluster tools (`SkyPilot`, `dstack`) are overkill, while clicking around cloud consoles makes it way too easy to forget a running VM.

Here is what `amd-gpu-lease` does to keep short runs safe:

- **Waits for a real `404` on delete:** `run` catches `Ctrl+C` / `SIGTERM`, deletes the VM, and polls until the cloud confirms it no longer exists.
- **Runs a detached TTL timer by default:** Both the CLI (`up` / `run`) and `load_manager()` spawn a background watchdog process. If your terminal closes or your script crashes, it still tears down the VM when the TTL expires. If the watchdog fails to start, provisioning rolls back immediately. *(Your local machine, network, and token still need to stay reachable for the watchdog to run — don't run `up` inside a short-lived container/PID namespace that gets killed on exit.)*
- **Salvages files before deleting:** Even if your script fails, times out, or hits TTL, any `--expect` files that were written are copied back and SHA256-checked before the VM is destroyed.
- **One active lease at a time by default:** A local file lock plus live cloud check stops accidental double-spawns across projects (override explicitly with `--allow-multiple`).
- **Clear failure & resume JSON for scripts and agents:** Errors return `error_code`, `retryable`, `safe_to_provision`, and `next_action`. If a coding agent loses context mid-session, `status --compact --json` returns a short summary with lease ID, remaining TTL, artifact progress, and whether teardown is confirmed.

```mermaid
flowchart TD
    PRE["PREFLIGHT (Quota, SKU, SSH Key)"] --> PROV["PROVISIONING (POST, No Retry)"]
    PROV --> WAIT["WAITING_ACTIVE & SSH Probe"]
    WAIT --> RUN["RUNNING (Host or --in-container rocm)"]
    RUN -->|"Done / Error / Ctrl+C"| HARV["HARVESTING (Salvage + SHA256)"]
    WD["Detached TTL Watchdog"] -.->|"TTL Expired"| HARV
    HARV --> DEL["DESTROYING (DELETE -> Poll 404)"]
    DEL -->|"HTTP 404"| DONE["DESTROYED (Archived)"]
    DEL -->|"Error"| FAIL["DESTROY_FAILED (Kept for reap)"]
```

## Supported Providers

| Provider (`--provider`) | AMD GPUs | Topology | Mode | Status | Auth Env Var(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`devcloud`** *(default)* | `MI300X`, `MI325X`, `MI355X` | `1x` / `8x` | VM (`rocm` container) | **Live-verified (MI300X)** | `AMD_DEVCLOUD_TOKEN` |
| **`digitalocean`** | `MI300X`, `MI325X`, `MI350X`, `MI355X` | `1x` / `8x` | VM | Spec-implemented | `DIGITALOCEAN_TOKEN` / `DO_API_TOKEN` |
| **`hotaisle`** | `MI300X`, `MI355X` | `1x` / `2x` / `4x` / `8x` | VM (`hotaisle` user) | Spec-implemented | `HOTAISLE_API_KEY` (+ `HOTAISLE_TEAM`) |
| **`runpod`** | `MI300X` | `1x` / multi | Container Pod (NAT SSH) | Spec-implemented | `RUNPOD_API_KEY` |
| **`vultr`** | `MI300X`, `MI325X`, `MI355X` | `8x` | Bare Metal | Spec-implemented | `VULTR_API_KEY` |

The core state machine and catalog code are hardware-agnostic (`offers --all-gpus` also shows non-AMD SKUs on multi-vendor clouds).

## Finding Live Stock & Checking for Leaks

```bash
# See which providers have tokens configured ($0.00)
amd-gpu-lease providers

# Find the cheapest live 1x MI300X across configured providers ($0.00)
amd-gpu-lease offers --gpu MI300X --single-gpu

# Compare multi-GPU nodes by price per GPU
amd-gpu-lease offers --multi-gpu --sort price_per_gpu

# Optional local HTTP JSON mirror (loopback only, 60s cache)
amd-gpu-lease serve-catalog --host 127.0.0.1 --port 8765
# GET /health | /v1/providers | /v1/offers?gpu=MI300X&topology=single&refresh=true
```

For scripts and agents, pass `offers --strict --refresh --json`: it still prints partial results if one provider fails, but exits `1` whenever `query_complete` is `false` or no offers match (`ok: false`).

### Checking and Cleaning Up Stuck Instances

```bash
# Compact resume view (great after terminal disconnects or agent context loss)
amd-gpu-lease status --provider devcloud --compact --json

# Always preview reap targets before deleting anything
amd-gpu-lease reap --provider devcloud --project demo --dry-run --json

# Prefer targeted deletion for a specific lease
amd-gpu-lease destroy <RUN_ID> --provider devcloud --json
```

> [!WARNING]
> `reap --dry-run` is read-only, while bare `reap` deletes expired, failed, or orphaned managed instances in scope. Always inspect targets first, and see [recovery and cleanup](src/amd_gpu_lease/guides/recovery.md) if a delete ever fails to confirm `404`.

If a create times out, **do not repeat it**. A missing list entry can be temporary.
Check the run ID in the original provider account. If the instance appears, use
normal targeted `destroy`. Only after independently verifying that no instance
was created, release the reservation with
`amd-gpu-lease destroy <RUN_ID> --provider <PROVIDER> --confirm-absent`
or `manager.destroy(run_id, confirm_absent=True)`. This never deletes an instance.

Active leases store a per-run HMAC of the credential scope (provider, API
endpoint and effective Hot Aisle team). The token stays out of the lease.
After token rotation or for older leases without this binding, cleanup requires
one visible match for the run ID and the saved instance ID, if known.
An empty list or a 404 cannot establish ownership. If you see
`LEASE_SCOPE_UNVERIFIED`, the reservation stays active. Restore the original
account settings and check the provider console before retrying cleanup.

## Credentials & Configuration

Run `amd-gpu-lease init --provider devcloud` to walk through token setup. It prints the minimal scopes to select, writes `~/.config/amd-gpu-lease/credentials.env` with `0600` permissions, and tests read access without creating anything.

For **AMD Developer Cloud** and **DigitalOcean** (`Account -> API -> Generate New Token -> Custom Scopes`), avoid Full Access and select only:

| Scope | Why it's needed | Required? |
| :--- | :--- | :--- |
| `droplet:create` | Create VMs *(automatically includes read scopes for droplets, regions, sizes, images)* | Yes |
| `droplet:delete` | Delete VMs and confirm `404` | Yes |
| `account:read` | Quota and account status in `doctor` | Yes |
| `ssh_key:read` | Match your local `~/.ssh/*.pub` key | Yes |
| `tag:create`, `tag:read` | Tag managed VMs so `reap` never touches your other instances | Yes |
| `billing:read` | Show account balance in `doctor` *(skipped cleanly if omitted)* | No |

<details>
<summary><strong>Manual <code>credentials.env</code>, <code>config.json</code>, fallback SSH port 2222, and proxy env vars</strong></summary>

**`~/.config/amd-gpu-lease/credentials.env` (`0600`):**

```bash
mkdir -p ~/.config/amd-gpu-lease && chmod 700 ~/.config/amd-gpu-lease
cat > ~/.config/amd-gpu-lease/credentials.env <<'EOF'
AMD_DEVCLOUD_TOKEN="..."
# DIGITALOCEAN_TOKEN="..."
# HOTAISLE_API_KEY="..."
# HOTAISLE_TEAM="your-team-handle"
# RUNPOD_API_KEY="..."
# VULTR_API_KEY="..."
EOF
chmod 600 ~/.config/amd-gpu-lease/credentials.env
```

**`~/.config/amd-gpu-lease/config.json` (non-secret defaults):**

```json
{
  "default_provider": "devcloud",
  "default_ssh_key_path": "~/.ssh/id_ed25519",
  "default_ttl_minutes": 30,
  "max_ttl_minutes": 240,
  "max_concurrent_instances": 1,
  "alt_ssh_port": 2222,
  "providers": {
    "hotaisle": { "team": "your-team-handle" },
    "vultr": { "default_region": "ewr" }
  }
}
```

- **State directory:** `~/.local/state/amd-gpu-lease/` (`leases/`, `archive/`, `watchdog/`, `state.lock`).
- **Port 2222 fallback (`alt_ssh_port`):** On VM/bare-metal providers that support cloud-init, `amd-gpu-lease` opens a second SSH listener on port `2222` in case a VPN or corporate firewall silently blocks outbound port `22`. Turn it off anytime with `--alt-ssh-port 0` or `"alt_ssh_port": 0`.
- **Proxies:** Set `AMD_GPU_LEASE_PROXY` / `HTTPS_PROXY` (`http://` or `https://` for API calls) and `AMD_GPU_LEASE_SSH_PROXY` / `ALL_PROXY` (`socks5://` or `http://` CONNECT for SSH).

</details>

## CLI Reference

Use `--json` for machine-readable cloud operations. The offline `skill` command prints Markdown.

| Command | What it does | Costs money? |
| :--- | :--- | :--- |
| `skill [topic]` | Read the [agent guides](#coding-agent-skill) bundled with this CLI offline | No |
| `init` | Show minimal scopes, save `0600` token file, check read scopes | No |
| `providers` | Show all 5 providers, GPU models, and whether a token is configured | No |
| `offers` | Search live GPU availability and hourly prices across configured clouds | No |
| `serve-catalog` | Serve live offers over a local loopback HTTP JSON API | No |
| `doctor` | Check API auth, account status, default SKU/image, and SSH key match | No |
| `catalog` | List GPU sizes, regions, ROCm/AI images (`--all-images`), and SSH keys | No |
| `status` | Compare local lease records with live cloud VMs (`--compact`, `--run-id`) | No |
| `run` | Boot VM -> run script/command -> download & verify outputs -> confirm `404` delete (`--dry-run`, `--keep-on-failure`) | Yes (auto-deleted) |
| `up` | Start a short-lived interactive GPU lease (`--dry-run`, `--in-container`) | Yes (until `destroy` / TTL) |
| `destroy <id>` | Salvage expected files, delete the VM, confirm `404` | Stops billing |
| `reap` | Clean up expired, failed, or orphaned managed VMs (`--dry-run`, `--all-projects`) | Stops leaked billing |

## Python SDK

Use `load_manager()` whenever you want the same config, credentials, and background TTL watchdog as the CLI:

```python
from amd_gpu_lease import CatalogService, OfferQuery, ProvisionSpec, load_manager

result = CatalogService().query_offers(
    OfferQuery(
        providers=("devcloud",), gpu_model="MI300X", topology="single", refresh=True
    )
)
if not result.ok:
    raise SystemExit(f"Catalog check failed: {result.provider_status}")

offer = next(
    (o for o in result.offers if o.price_hourly is not None and o.regions), None
)
if offer is None:
    raise SystemExit("No priced offer available")

manager = load_manager(offer.provider)
plan = manager.plan_provision(
    ProvisionSpec(
        project="rocm-check",
        size=offer.size_slug,
        region=offer.regions[0],
        ttl_minutes=15,
    )
)
print(plan)
```

Direct `LeaseManager(cfg, client)` construction is for custom/test setups and does not start a watchdog automatically. If you rotate tokens or change endpoints, call `load_manager()` again. See [the SDK guide](src/amd_gpu_lease/guides/sdk.md) for a full paid `run_ephemeral` pattern.

## Coding-Agent Skill

The CLI includes its own [workflow guides](src/amd_gpu_lease/guides/). Run `amd-gpu-lease skill` to see the CLI version, safety checks and available topics. Use `amd-gpu-lease skill recovery` for a specific guide. Both work offline without credentials.

**CLI-only users can skip this step.** For Codex, Antigravity, OpenCode, Pi or Claude Code, install the optional [skill entry point](skills/amd-gpu-lease/SKILL.md) once. It tells the agent to read the guides from the executable it will use.

```bash
npx skills add gwokhou/amd-gpu-lease -g
```

Or without Node.js, clone and symlink:

```bash
git clone https://github.com/gwokhou/amd-gpu-lease.git
mkdir -p ~/.agents/skills
ln -s "$(pwd)/amd-gpu-lease/skills/amd-gpu-lease" ~/.agents/skills/amd-gpu-lease
# Agent-specific paths:
#   Codex:       ~/.codex/skills/amd-gpu-lease
#   Antigravity: ~/.gemini/config/skills/amd-gpu-lease
#   OpenCode:    ~/.config/opencode/skills/amd-gpu-lease
#   Pi:          ~/.pi/agent/skills/amd-gpu-lease
#   Claude Code: ~/.claude/skills/amd-gpu-lease
```

The skill gives the agent instructions. The CLI independently enforces its lease checks.

### Upgrading the skill

**From v0.4.0 or earlier**, review [active leases](#checking-and-cleaning-up-stuck-instances) first. The old CLI lacks the `skill` command, and the old entry point reads a separate copy of the guides. To switch to the default branch with `uv`, replace the CLI first, verify the command, then replace the old skill once. Select the same agents as before. Omit `-g` for a project-local skill.

```bash
uv tool install --reinstall git+https://github.com/gwokhou/amd-gpu-lease &&
  amd-gpu-lease skill &&
  npx skills add gwokhou/amd-gpu-lease -g
```

If you installed by symlink, update the linked checkout instead of running `npx`. Check that the link still points to `skills/amd-gpu-lease` if you moved the checkout. Start a fresh agent session. If the agent still reads `references/`, check for an older project or user copy of `SKILL.md`.

**Future upgrades** only need `uv tool upgrade amd-gpu-lease` when tracking the default branch. For a pinned release, explicitly install the desired tag or wheel. The active CLI supplies the matching guides on both upgrades and rollbacks.

If `amd-gpu-lease skill` fails, check `command -v amd-gpu-lease` and `amd-gpu-lease --version` in the agent's environment. If you stay on an older CLI without this command, use the skill from that same tag, for example `npx skills add https://github.com/gwokhou/amd-gpu-lease/tree/v0.4.0/skills/amd-gpu-lease -g` for v0.4.0.

## Development

```bash
git clone https://github.com/gwokhou/amd-gpu-lease.git
cd amd-gpu-lease
uv sync --group dev
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run ty check
for script in examples/*.sh; do bash -n "$script"; done
```

See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to verify one of the other 4 cloud adapters on live hardware or add a new provider.

## License

Apache License 2.0. See [LICENSE](LICENSE).
