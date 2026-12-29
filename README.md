# amd-gpu-lease

[![CI](https://github.com/gwokhou/amd-gpu-lease/actions/workflows/ci.yml/badge.svg)](https://github.com/gwokhou/amd-gpu-lease/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/runtime%20deps-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)

Zero-dependency, fail-closed **multi-provider AMD GPU lease manager**, **real-time account-live catalog service**, CLI, Python SDK, and coding-agent skill (`SKILL.md`).

Turn finite AMD Instinct capacity (`MI300X`, `MI325X`, `MI350X`, `MI355X`) and **AMD Developer Cloud (`devcloud.amd.com`)** credits into safe, short **"query → rent → test → salvage → 404-destroy"** runs—pure Python 3.11+ stdlib, BYO-key with 0% markup, zero daemon, zero DB.

[Quick Start](#60-second-quick-start) · [Why `amd-gpu-lease`?](#why-amd-gpu-lease) · [Lifecycle](#fail-closed-lifecycle) · [Providers](#supported-providers) · [vLLM / ROCm Example](#ephemeral-vllm--rocm-workflow) · [Credentials & Config](#credentials--least-privilege-scopes) · [CLI Reference](#cli-reference) · [Python SDK](#python-sdk) · [Agent Skill](#coding-agent-skill-skillmd)

> [!IMPORTANT]
> **Verification Scope & Billing Notice:** Independent, unofficial community tool—not affiliated with or endorsed by AMD, DigitalOcean, Hot Aisle, RunPod, or Vultr. Currently **Linux** is the only verified host OS and **`devcloud` (AMD Developer Cloud)** is the only live-verified cloud provider (other POSIX hosts and the remaining 4 providers are spec-implemented and welcome community verification—see [CONTRIBUTING.md](CONTRIBUTING.md)). On AMD Developer Cloud and DigitalOcean, **Power Off retains full hourly GPU billing** (and DevCloud applies a **5-minute minimum billing** per instance); on RunPod, stopped pods still charge storage. See [SECURITY.md](SECURITY.md) for the full threat model.

## 60-Second Quick Start

**Prerequisites:** Python 3.11+ and OpenSSH (`ssh`/`scp`) on `PATH` (**verified on Linux only**; macOS / WSL2 untested; native Windows unsupported due to `fcntl` and POSIX shells). Local `~/.ssh/*.pub` keys (`id_ed25519`, `id_rsa`, etc.) are matched automatically against keys uploaded to your cloud portal.

```bash
# 1. Install CLI directly from GitHub (no clone needed; pipx / pip also work)
uv tool install git+https://github.com/gwokhou/amd-gpu-lease
# Or: pipx install git+https://github.com/gwokhou/amd-gpu-lease
# Or: pip install git+https://github.com/gwokhou/amd-gpu-lease

# 2. Guided least-privilege token setup (prints Custom Scopes -> 0600 file -> checks read scopes)
amd-gpu-lease init --provider devcloud

# 3. Inspect configured providers & live 1x MI300X inventory (zero billing)
amd-gpu-lease providers
amd-gpu-lease offers --gpu MI300X --single-gpu

# 4. Verify account & SSH key, list image slugs, then preview max cost ($0.00)
amd-gpu-lease doctor --provider devcloud
amd-gpu-lease catalog --provider devcloud
amd-gpu-lease up --dry-run --provider devcloud --project demo --ttl 20
```

Example `amd-gpu-lease providers` output (append `--json` to any command for scripts & coding agents):

```text
PROVIDER      GPUS                         TOPOLOGY  MODE           VERIFICATION      TOKEN_SOURCE
------------  ---------------------------  --------  -------------  ----------------  ----------------------------------------------------------------
devcloud      MI300X,MI325X,MI355X         1x/multi  vm             live_verified     file:~/.config/amd-gpu-lease/credentials.env(AMD_DEVCLOUD_TOKEN)
digitalocean  MI300X,MI325X,MI350X,MI355X  1x/multi  vm             spec_implemented  unconfigured
hotaisle      MI300X,MI355X                1x/multi  vm             spec_implemented  unconfigured
runpod        MI300X                       1x/multi  container_pod  spec_implemented  unconfigured
vultr         MI300X,MI325X,MI355X         multi     bare_metal     spec_implemented  unconfigured
```

## Why `amd-gpu-lease`?

| Tool Category | Examples | Control Plane | Best For |
| :--- | :--- | :--- | :--- |
| Public price trackers | `gpufinder.dev` | Read-only reference listings | Market price comparison |
| Fleet orchestrators | `dstack`, `SkyPilot` | Persistent server / DB / fleet state | Long-lived clusters & multi-node training |
| **`amd-gpu-lease`** | **This repo** | **Zero-dep local CLI + file lock + TTL watchdog** | **15-minute auditable MI300X PR checks, kernel tuning & coding agents (BYO-key, 0% markup)** |

Key engineering guarantees:

- **Fail-closed `404` destruction:** Every `run` and `LeaseManager.lease(...)` handles `SIGINT`/`SIGTERM` and deletes instances until the provider confirms HTTP `404` / `TERMINATED`.
- **Detached TTL watchdog:** `up` and `run` spawn a background watchdog bound to `--ttl` so a killed terminal or crashed coding agent cannot leak a billed instance past its deadline.
- **Pre-destroy artifact salvage & SHA256 audit:** Declare `--expect` outputs; even on script failure, timeout, or watchdog expiry, surviving files are harvested individually and recorded in `artifact_audit` (`complete` | `partial` | `verify_failed` | `none_salvaged`).
- **Real-time account-live catalog (`offers` + `serve-catalog`):** Concurrently queries your configured providers in real time, normalizes `MI300X`/`MI325X`/`MI350X`/`MI355X` + single/multi-GPU topology + hourly pricing, and serves a zero-dep loopback HTTP JSON API (`GET /v1/offers`).
- **Zero runtime dependencies + bundled Agent Skill:** Pure Python 3.11+ stdlib + system `ssh`/`scp` (`ForwardAgent=no`), plus a ready-to-install skill at [`skills/amd-gpu-lease/`](skills/amd-gpu-lease/SKILL.md).

## Fail-Closed Lifecycle

```mermaid
flowchart LR
    PRE["PREFLIGHT (Quota, SKU, SSH Key)"] --> PROV["PROVISIONING (POST, No Retry)"]
    PROV --> WAIT["WAITING_ACTIVE & SSH Probe"]
    WAIT --> RUN["RUNNING (Host or --in-container rocm)"]
    RUN -->|"Success / Error / Ctrl+C"| HARV["HARVESTING (Pre-Destroy Salvage + SHA256)"]
    WD["Detached TTL Watchdog"] -.->|"TTL Expired"| HARV
    HARV --> DEL["DESTROYING (DELETE -> Poll Until HTTP 404)"]
    DEL -->|"HTTP 404 Confirmed"| DONE["DESTROYED (Archived)"]
    DEL -->|"Delete / Poll Error"| FAIL["DESTROY_FAILED (Kept for reap)"]
```

## Supported Providers

| Provider (`--provider`) | AMD GPU Families | Single / Multi-GPU | Provision Mode | Status | Auth Env Var(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`devcloud`** *(default)* | `MI300X`, `MI325X`, `MI355X` | `1x` / `8x` | VM (`rocm` container) | **Verified on live MI300X** | `AMD_DEVCLOUD_TOKEN` |
| **`digitalocean`** | `MI300X`, `MI325X`, `MI350X`, `MI355X` | `1x` / `8x` | VM (same `/v2/droplets` API) | Spec-implemented *(community testing welcome)* | `DIGITALOCEAN_TOKEN` / `DO_API_TOKEN` |
| **`hotaisle`** | `MI300X`, `MI355X` | `1x` / `2x` / `4x` / `8x` | VM (`ssh_user=hotaisle`) | Spec-implemented *(community testing welcome)* | `HOTAISLE_API_KEY` (+ `HOTAISLE_TEAM`) |
| **`runpod`** | `MI300X` | `1x` / multi | Container Pod (NAT SSH) | Spec-implemented *(community testing welcome)* | `RUNPOD_API_KEY` |
| **`vultr`** | `MI300X`, `MI325X`, `MI355X` | `8x` | Bare Metal | Spec-implemented *(community testing welcome)* | `VULTR_API_KEY` |

## Ephemeral vLLM / ROCm Workflow

### Turn-Key vLLM PR Verification Recipe

Use [`examples/vllm_pr_test.sh`](examples/vllm_pr_test.sh) to fetch any vLLM PR onto an ephemeral MI300X instance, reuse pre-built C++/HIP extensions for fast Python PR checks, run a targeted `pytest` file inside `rocm`, pull back `summary.json` + `pytest.log` (even on test failure via `trap`), and confirm `404` teardown automatically *(pick an image with `vllm` pre-installed from `amd-gpu-lease catalog`; the default PyTorch image does not bundle `vllm`)*:

```bash
VLLM_IMAGE=<vllm-image-slug-from-catalog> \
  ./examples/vllm_pr_test.sh 12345 tests/kernels/core/test_rmsnorm.py
```

### Direct Closed-Loop `run` Example

```bash
# Step A (optional, $0.00): validate preflight & estimate max cost
amd-gpu-lease run --dry-run \
  --provider devcloud \
  --project vllm-rocm-check \
  --image <vllm-image-slug-from-catalog> \
  --in-container rocm \
  --command "true" \
  --ttl 25

# Step B: execute on MI300X, salvage /root/lease_job/out/env.json, confirm 404 destroy
amd-gpu-lease run \
  --provider devcloud \
  --project vllm-rocm-check \
  --task "verify mi300x vllm and rocm environment" \
  --image <vllm-image-slug-from-catalog> \
  --in-container rocm \
  --command 'mkdir -p /root/lease_job/out && python3 - <<PY
import json, torch, vllm
info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "vllm": vllm.__version__}
open("/root/lease_job/out/env.json", "w").write(json.dumps(info, indent=2) + "\n")
PY' \
  --artifact-dir ./data/vllm_check \
  --expect /root/lease_job/out/env.json \
  --verify "test -s ./data/vllm_check/env.json" \
  --ttl 25 \
  --json
```

<details>
<summary><strong>Example closed-loop JSON outcome & how <code>--in-container rocm</code>, <code>--upload</code>, and <code>--expect</code> work</strong></summary>

```json
{
  "ok": true,
  "artifact_status": "complete",
  "lease": {
    "provider": "devcloud",
    "state": "destroyed",
    "size": "gpu-mi300x1-192gb-devcloud",
    "ttl_minutes": 30
  },
  "artifact_audit": {
    "status": "complete",
    "disclosure": "COMPLETE: 2/2 expected artifact(s) harvested and SHA256-verified."
  }
}
```

- **Why `--in-container rocm`?** AMD Developer Cloud's pre-baked PyTorch/vLLM VM images install PyTorch, ROCm, and vLLM inside a pre-started Docker container named `rocm` (not directly on the host OS). Passing `--in-container rocm` syncs `--remote-dir` into the container before running and back out afterward. **Omit `--in-container`** on plain Ubuntu images, container-native RunPod (`--provider runpod`, pass `--image rocm/vllm:latest` directly), or non-Docker hosts.
- **Writable `--remote-dir` & `--expect` paths:** `--remote-dir` defaults to `/root/lease_job` for `root` providers (`devcloud`, `digitalocean`, `runpod`, `vultr`) and `/home/hotaisle/lease_job` for `hotaisle`. When using `--in-container`, write all `--expect` outputs inside `--remote-dir` (e.g., `/root/lease_job/out/...`), because only `--remote-dir` is synced out of the container before teardown.
- **`--upload` copies as-is:** Uploading a `.tar.gz` or directory copies it into `--remote-dir` without auto-extracting; extract archives explicitly in your script (`tar -xzf ...`).

</details>

## Real-Time Multi-Provider Discovery (`offers` & `serve-catalog`)

```bash
# Cheapest live 1x MI300X across all configured providers (zero billing)
amd-gpu-lease offers --gpu MI300X --single-gpu

# Multi-GPU AMD Instinct nodes sorted by $/GPU-hr
amd-gpu-lease offers --multi-gpu --sort price_per_gpu

# Filter to specific providers and model (add --json for scripts/agents)
amd-gpu-lease offers --provider digitalocean,vultr --gpu MI325X --json

# Optional zero-dependency local HTTP JSON server (loopback only, 60s TTL cache)
amd-gpu-lease serve-catalog --host 127.0.0.1 --port 8765 --cache-ttl 60
# GET /health
# GET /v1/providers
# GET /v1/offers?gpu=MI300X&topology=single&sort=price_hourly&available=true&amd_only=true&refresh=false
```

## Credentials & Least-Privilege Scopes

Use `init` to print minimal scopes, save credentials to a `0600` file, and run read-only scope checks immediately (zero billing):

```bash
amd-gpu-lease init --provider devcloud --print-scopes
amd-gpu-lease init --provider devcloud
```

### Minimal Token Scopes (AMD Developer Cloud & DigitalOcean)

Personal Access Tokens must be created manually in the web console (`Account -> API -> Generate New Token -> Custom Scopes`). **Do not select Full Access**—only select these minimal scopes:

| Scope | Used For | Required? |
| :--- | :--- | :--- |
| `droplet:create` | Provision GPU instance *(auto-selects `droplet:read`, `regions:read`, `sizes:read`, `image:read`)* | Required |
| `droplet:delete` | Confirmed HTTP `404` teardown | Required |
| `account:read` | `doctor` quota & account status check | Required |
| `ssh_key:read` | Match local `~/.ssh/*.pub` fingerprint | Required |
| `tag:create`, `tag:read` | Scope `managed-by:amd-gpu-lease` / `project:` / `run:` tags so `reap` never touches unmanaged VMs | Required |
| `billing:read` | Display balance in `doctor` *(skipped gracefully on HTTP 403)* | Optional |

<details>
<summary><strong>Manual <code>credentials.env</code>, <code>config.json</code> schema, <code>alt_ssh_port=2222</code>, and Proxy settings</strong></summary>

#### Manual `~/.config/amd-gpu-lease/credentials.env` (`0600`)

```bash
mkdir -p ~/.config/amd-gpu-lease && chmod 700 ~/.config/amd-gpu-lease
cat > ~/.config/amd-gpu-lease/credentials.env <<'EOF'
AMD_DEVCLOUD_TOKEN="..."
# Optional additional providers:
# DIGITALOCEAN_TOKEN="..."
# HOTAISLE_API_KEY="..."
# HOTAISLE_TEAM="your-team-handle"
# RUNPOD_API_KEY="..."
# VULTR_API_KEY="..."
EOF
chmod 600 ~/.config/amd-gpu-lease/credentials.env
```

#### Non-Secret Defaults (`~/.config/amd-gpu-lease/config.json`)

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

- **Cross-project lease state & lock:** `~/.local/state/amd-gpu-lease/` (`leases/`, `archive/`, `watchdog/`, `state.lock`).
- **Alternate SSH port (`alt_ssh_port=2222`):** On cloud-init VM/bare-metal providers (`devcloud`, `digitalocean`, `vultr`), `amd-gpu-lease` injects a secret-free `user_data` script that opens an additional SSH listener on port `2222` (and allows `2222/tcp` in `ufw` if active) as a fallback for VPNs/corporate firewalls that silently break outbound port `22`. Disable anytime with `--alt-ssh-port 0` or `"alt_ssh_port": 0` in `config.json`.
- **Proxy environment variables:** `AMD_GPU_LEASE_PROXY` / `HTTPS_PROXY` (`http://` or `https://` only for stdlib `urllib`; ambient `HTTPS_PROXY=socks5://...` is ignored safely) and `AMD_GPU_LEASE_SSH_PROXY` / `ALL_PROXY` (supports `socks5://` and `http://` CONNECT, including `user:pass@host:port`).

</details>

## CLI Reference

Every subcommand supports `--json` (human-readable tables/summaries are shown by default):

| Subcommand | Purpose | Billing |
| :--- | :--- | :--- |
| `init` | Show least-privilege token scopes, write `0600` credentials, verify read scopes | None |
| `providers` | List all 5 providers, GPU families, verification status, and token source | None |
| `offers` | Query live AMD GPU availability & pricing across configured providers | None |
| `serve-catalog` | Run zero-dependency internal HTTP JSON server (`/v1/providers`, `/v1/offers`) | None |
| `doctor` | Verify token, endpoint, quota, default SKU, and SSH key for `--provider` | None |
| `catalog` | List GPU sizes, regions, images (`--all-images`), and SSH keys for `--provider` | None |
| `status` | Reconcile local leases against live instances for `--provider` | None |
| `run` | One-shot closed-loop job (`--dry-run`, optional `--keep-on-failure` debug override): boot -> run -> harvest -> `404` destroy | Paid (auto-destroyed) |
| `up` | Provision a short-lived interactive lease (`--dry-run`, `--in-container` supported) | Paid until `destroy` / TTL |
| `destroy <id>` | Best-effort salvage expected artifacts, delete instance, confirm `404` | Stops billing |
| `reap` | Clean up expired, failed, or orphaned leases (`--dry-run`, `--all-projects`) | Stops leaked billing |

## Python SDK

```python
from pathlib import Path

from amd_gpu_lease import (
    CatalogService,
    LeaseManager,
    OfferQuery,
    ProvisionSpec,
    RunJobSpec,
    build_provider_client,
    load_config,
    load_token,
)

# Real-time cross-provider discovery
svc = CatalogService(cache_ttl_s=60.0)
offers = svc.query_offers(OfferQuery(gpu_model="MI300X", topology="single"))
assert offers.offers, "Configure at least one provider via 'amd-gpu-lease init'"
best = offers.offers[0]

# Fail-closed ephemeral execution on the chosen provider
cfg = load_config(provider=best.provider)
token, warnings = load_token(cfg.credentials_path, provider=best.provider)
mgr = LeaseManager(cfg, build_provider_client(cfg, token), warnings=warnings)

outcome = mgr.run_ephemeral(
    ProvisionSpec(
        project="vllm-rocm-check",
        region=best.regions[0] if best.regions else None,
        size=best.size_slug,
        ttl_minutes=30,
    ),
    RunJobSpec(
        command="python3 -c 'import torch; print(torch.cuda.get_device_name(0))'",
        in_container="rocm" if best.provider == "devcloud" else None,
        artifact_dir=Path("./data/run_out"),
        expected_artifacts=("out/summary.json:optional",),
    ),
)
```

## Coding-Agent Skill (`SKILL.md`)

Install the bundled skill at [`skills/amd-gpu-lease/`](skills/amd-gpu-lease/) into your coding agent (**Claude Code**, **Codex**, **Antigravity**, **OpenCode**, **Pi**, or any `SKILL.md`-compatible agent) to enforce strict no-unsolicited-billing guardrails, live offer preflight, and verified MI300X/ROCm container rules:

```bash
# One-command install via the open Agent Skills CLI (auto-detects installed agents)
npx skills add gwokhou/amd-gpu-lease -g
```

Without Node.js, clone the repo and symlink into your agent's global skills directory:

```bash
git clone https://github.com/gwokhou/amd-gpu-lease.git
ln -s "$(pwd)/amd-gpu-lease/skills/amd-gpu-lease" ~/.agents/skills/amd-gpu-lease      # Codex / Antigravity / OpenCode
# Or agent-specific paths:
#   Claude Code: ~/.claude/skills/amd-gpu-lease
#   Codex:       ~/.codex/skills/amd-gpu-lease
#   Antigravity: ~/.gemini/config/skills/amd-gpu-lease
#   OpenCode:    ~/.config/opencode/skills/amd-gpu-lease
#   Pi:          ~/.pi/agent/skills/amd-gpu-lease
```

## Extensibility & Development

Although built first to solve acute ROCm / AMD Instinct workflow gaps (`MI300X`/`MI325X`/`MI350X`/`MI355X`), the core state machine, detached TTL watchdog, SHA256 artifact audit, `CatalogService`, and `ProviderBackend` protocol are **hardware-agnostic** (`amd-gpu-lease offers --all-gpus` already surfaces non-AMD SKUs on multi-vendor clouds). See [CONTRIBUTING.md](CONTRIBUTING.md) to live-verify a provider adapter or add a new backend.

```bash
git clone https://github.com/gwokhou/amd-gpu-lease.git
cd amd-gpu-lease
uv sync --group dev
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run ty check
bash -n examples/vllm_pr_test.sh
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
