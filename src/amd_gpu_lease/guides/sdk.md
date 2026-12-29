# Mode C · Python SDK and loopback catalog

Install the same project revision into the Python environment using
`uv pip install -e .` from a checkout. See provider differences (`amd-gpu-lease skill providers`)
for image selection and ROCm workflows (`amd-gpu-lease skill run`) for the verified
DevCloud container layout.

## Read-only preview

This example targets a DevCloud MI300X and its default prebuilt PyTorch image.
Run the account checks (`amd-gpu-lease skill discovery`) first. For another provider
or image choose the container setting from its actual execution environment.
For a cross-cloud ranking omit the provider filter and examine every provider
status before selecting a compatible offer. Pin the region if the user specified one.

```python
import json
from pathlib import Path
from amd_gpu_lease import (
    CatalogService,
    OfferQuery,
    ProvisionSpec,
    RunJobSpec,
    load_manager,
)

query = OfferQuery(
    providers=("devcloud",),
    gpu_model="MI300X",
    topology="single",
    sort_by="price_hourly",
    refresh=True,
)
result = CatalogService().query_offers(query)
if not result.ok:
    raise SystemExit(f"No complete offer result: {result.provider_status}")
offer = next(
    (o for o in result.offers if o.price_hourly is not None and o.regions), None
)
if offer is None:
    raise SystemExit("No priced offer with a usable region")
mgr = load_manager(offer.provider)
if not mgr.doctor()["ok"]:
    raise SystemExit("Check account and SSH key")
report = mgr.status()
if report.active_leases or report.orphan_cloud_instance_ids:
    raise SystemExit("Reconcile managed leases first")
spec = ProvisionSpec(
    project="rocm-check",
    region=query.region or offer.regions[0],
    size=offer.size_slug,
    image=mgr.config.default_image,
    ttl_minutes=15,
)
job = RunJobSpec(
    task_summary="Check PyTorch GPU visibility",
    in_container="rocm",
    command="""mkdir -p out && python3 - <<'PY'
import json, torch
assert torch.cuda.device_count() == 1
with open("out/summary.json", "w") as out:
    json.dump({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}, out)
PY""",
    artifact_dir=Path("data/rocm-check").resolve(),
    expected_artifacts=("summary.json=out/summary.json",),
)
plan = mgr.plan_provision(spec, job)
if not plan["watchdog_enabled"] or plan["max_estimated_cost_usd"] is None:
    raise SystemExit("Cannot verify watchdog or estimate")
print(json.dumps(plan, indent=2))
```

## Paid execution

Review the printed plan, choose a fresh output directory and obtain explicit
authorization. Only then execute the next block in the same environment.
Set `approved_budget_usd` to the remaining approved amount. The estimate is
a preflight check, not a spending limit guaranteed by the cloud.

```python
fresh = mgr.plan_provision(spec, job)
if fresh != plan or fresh["max_estimated_cost_usd"] > approved_budget_usd:
    raise SystemExit("Plan changed or over budget")
try:
    outcome = mgr.run_ephemeral(spec, job)
    print(json.dumps(outcome.to_dict(), indent=2))
finally:
    print(json.dumps(mgr.status().to_dict(), indent=2))
if not outcome.ok or outcome.lease.state != "destroyed":
    raise SystemExit("Check job, artifacts and teardown")
```

Inspect the required summary and audit as in Mode A (`amd-gpu-lease skill run`).
An exception during teardown requires recovery (`amd-gpu-lease skill recovery`).
`load_manager` accepts optional `config_path`, `credentials_path` and `state_dir`
paths. Its detached worker checks the token, API endpoint and effective Hot
Aisle team before acknowledging startup. On mismatch the original client
attempts rollback. Confirm teardown before retrying. Keep credentials valid
through teardown and call `load_manager()` again after rotating credentials
or switching endpoints or teams. The low-level `LeaseManager(cfg, client)`
constructor and `load_manager(watchdog=False)` have no detached protection.
`on_provisioned` is only a notification hook. Neither it nor a Python
`finally` block can recover from a killed process by itself.

## Local HTTP query service

```bash
amd-gpu-lease serve-catalog --host 127.0.0.1 --port 8765 --cache-ttl 60
```

Query `GET /health`, `GET /v1/providers` or
`GET /v1/offers?gpu=MI300X&topology=single&sort=price_hourly&refresh=true`.
The service has no authentication. Keep it on loopback. Inspect `ok`,
`query_complete` and `provider_status` even on HTTP 200. Refresh before
selecting a plan and stop the local service when no longer needed.
