# Contributing to `amd-gpu-lease`

Contributions are welcome—especially **live-hardware verification reports** for spec-implemented providers (`digitalocean`, `hotaisle`, `runpod`, `vultr`), non-Linux POSIX host reports (macOS / WSL2), AMD GPU workflow recipes (ROCm, HIP, PyTorch, AITER, vLLM, SGLang), and new AMD GPU cloud adapters.

## Development Setup

```bash
uv sync --group dev
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run ty check
for script in examples/*.sh; do bash -n "$script"; done
```

Please keep runtime dependencies at **zero** (`dependencies = []`, Python 3.11+ standard library only) and sign off commits (`git commit -s`).

## Live-Verifying a Provider Adapter

If you have an account on `digitalocean`, `hotaisle`, `runpod`, or `vultr`, you can verify the read-only catalog path at **zero billing cost**:

```bash
# 1. Confirm your provider token is detected (zero network, zero billing)
amd-gpu-lease providers

# 2. Live inventory & preflight checks (zero billing)
amd-gpu-lease offers --provider <provider> --json
amd-gpu-lease doctor --provider <provider> --json
amd-gpu-lease status --provider <provider> --json
```

If you also test a short paid lifecycle (`run --ttl 15`), please verify `state == "destroyed"` and `active_cloud_instances == 0` afterward, redact any tokens/IPs, and share the sanitized output (plus any API schema quirks) in an Issue or PR so we can promote the provider's `verification_tier` to `live_verified`.

## Adding a New Provider Backend

1. Implement the [`ProviderBackend`](src/amd_gpu_lease/providers/__init__.py) protocol under `src/amd_gpu_lease/providers/<name>.py` using [`JSONRestClient`](src/amd_gpu_lease/http_client.py).
2. Register its static [`ProviderCapability`](src/amd_gpu_lease/models.py) entry in `PROVIDER_CAPABILITIES` and wire it in `build_provider_client()` (`src/amd_gpu_lease/providers/__init__.py`) and `_PROVIDER_API_URL_ENVS` (`src/amd_gpu_lease/config.py`).
3. Ensure `delete_instance()` + `get_instance()` confirms permanent deletion (raising `ProviderNotFoundError` on HTTP `404` or terminal `TERMINATED` state).
4. Add full HTTP-mocked unit tests in `tests/test_providers.py` covering catalog discovery, provisioning, SSH port/user handling, and `404` teardown.
