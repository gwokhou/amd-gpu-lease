# Remote Environment Details, Provider Notes & Python SDK (Mode C)

## Remote Environment Details (verified on real AMD DevCloud MI300X droplets)

- **SSH goes through port `2222` on DevCloud/DigitalOcean/Vultr:** Some VPN/proxy exits (including TUN mode) silently break outbound port 22 (TCP connects, no SSH banner). The built-in `alt_ssh_port=2222` cloud-init bootstrap is the primary fallback channel. Never clear `ListenStream=` in `ssh.socket` overrides; only append `ListenStream=0.0.0.0:2222` and `ListenStream=[::]:2222`. Host UFW allows `2222/tcp` via `user_data`.
- **Example MI300X (`gfx942`) container images on AMD DevCloud** *(observed Dec 2026 on live droplets; run `amd-gpu-lease catalog --provider devcloud --json` to confirm current slugs)*: PyTorch and ROCm live inside the `rocm` Docker container (not on host):
  - `amddeveloperclou-pytorch2100rocm7` (**DevCloud default**): `PyTorch 2.10.0+rocm7.2.0` (`AMD Instinct MI300X VF`); **does not ship `vLLM` or `AITER`**.
  - `amddeveloperclou-vllm0271vllmomni` (**inference / vendor-kernel stack**): `Python 3.12.16`, `torch 2.13.0+rocm10.0.0` (`hip 7.15`), `triton 3.8.0`, `vllm 0.34.0`, `aiter` (wheel without `csrc/`), and `rocprofv3`. ROCm 10.0 uses **TheRock wheel layout** under `dist-packages/_rocm_sdk_devel` (not `/opt/rocm`), presets `PYTORCH_ROCM_ARCH` to 9 archs (override `PYTORCH_ROCM_ARCH=gfx942` before building custom HIP ops), and requires `rm -f` on any pre-symlinked `.so` before `cmake --install`.
- **`--in-container rocm` sync boundaries:** Waits for `rocm`, exports `MAX_JOBS` and `CMAKE_BUILD_PARALLEL_LEVEL` from `nproc`, copies `--remote-dir` (default `/root/lease_job`) in and out on exit, and runs best-effort `docker cp` before timeout/watchdog salvage. Write **all** `--expect` outputs under `--remote-dir` (e.g., `/root/lease_job/out/...`), never `/tmp/...`.
- **Host `/shared-docker` bind-mount:** Bind-mounted inside `rocm` at `/shared-docker` to avoid manual `docker cp` round-trips during Mode B multi-step sessions on DevCloud.
- **Built-in SSH keepalive & transient retry:** `SubprocessSSHExecutor` (`run`, `up`, `destroy`, `mgr.executor`) sets `ServerAliveInterval=5`, `ServerAliveCountMax=6`, and retries pre-exec SOCKS5/SSH resets (`rc=255`) and `scp` drops.
- **Provider-specific execution notes:**
  - **`digitalocean`:** Uses the same `/v2/droplets` API as `devcloud`; confirm ROCm/AI image slug via `amd-gpu-lease catalog --provider digitalocean --json`.
  - **`hotaisle`:** VMs connect as `hotaisle@<ip>` (stored in `lease.ssh_user`), and `--remote-dir` defaults to `/home/hotaisle/lease_job`. Register an SSH key on your Hot Aisle team account first or provisioning returns `HTTP 428`.
  - **`runpod`:** Container-native Pods expose SSH on a dynamic NAT port (`portMappings["22"]`, persisted in `lease.ssh_port`). Do **not** pass `--in-container` on RunPod—commands already run inside the ROCm container image (`--image rocm/vllm:latest` or `rocm/pytorch:latest`).
  - **`vultr`:** AMD Instinct plans (`vbm-256c-2048gb-8-mi300x-gpu`, `vbm-256c-3072gb-8-mi325x-gpu`, MI355X) are 8x bare-metal servers; `user_data` is automatically base64-encoded, and `--image` resolves dynamically against `/v2/os` (numeric OS ID or OS name such as `Ubuntu 24.04 LTS x64`).
- **Execution traps:**
  - `--upload <bundle>.tar.gz` copies without extracting; remote scripts must `tar -xzf` explicitly.
  - Inspect Python/C++ op signatures (`inspect.signature` / `torch.ops`) before GPU probing to avoid uncatchable `HSA_STATUS_ERROR_MEMORY_FAULT` (`SIGABRT 134`).
  - Watch for `ninja -j 1` inside Python multi-process kernel tuners (e.g., AITER `mp_tuner`); build `.so` directly with `ninja -j $(nproc)` if needed.
  - Wrap Mode A scripts in `trap pack_outputs EXIT` and check `proc.poll() is not None` in HTTP health-wait loops.

## Mode C — Python Library & Real-Time Catalog Service

Install `amd-gpu-lease` into your Python environment (`uv pip install -e .` or `pip install .`):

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

# 1. Real-time account-live GPU offer discovery across configured providers:
catalog = CatalogService(cache_ttl_s=60.0)
result = catalog.query_offers(
    OfferQuery(gpu_model="MI300X", topology="single", sort_by="price_hourly")
)
best = result.offers[0]

# 2. Provision and run a fail-closed ephemeral job on the selected provider:
cfg = load_config(provider=best.provider)
token, warnings = load_token(cfg.credentials_path, provider=best.provider)
client = build_provider_client(cfg, token)
mgr = LeaseManager(cfg, client, warnings=warnings)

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

For an internal HTTP JSON query service (zero dependencies):

```bash
amd-gpu-lease serve-catalog --host 127.0.0.1 --port 8765 --cache-ttl 60
# GET http://127.0.0.1:8765/v1/providers
# GET http://127.0.0.1:8765/v1/offers?gpu=MI300X&topology=single&sort=price_hourly
```
