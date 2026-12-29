# Discovery and selection

## Inspect before ranking

```bash
amd-gpu-lease providers --json
amd-gpu-lease offers --gpu MI300X --single-gpu --refresh --strict --json
amd-gpu-lease offers --gpu MI355X --min-gpus 8 --max-gpus 8 --sort price_per_gpu --refresh --strict --json
```

Use the requested model and topology. `--multi-gpu` means two or more. To
constrain the search add `--provider digitalocean,vultr`, `--region` or
`--max-price` (total USD/hour for one node). Compare total hourly price for
a fixed node shape. For throughput per GPU compare `price_per_gpu_hourly` and
still report node cost. `--include-unavailable` is for diagnosis.

- `providers[].configured` and `token_source` describe local credentials.
  No token means no account query. Offer `init --provider NAME --print-scopes`
  and let the user enter credentials privately using `init --provider NAME`.
- Inspect `provider_status[]` for `live`, `cached`, `error` or `unconfigured`.
  Without a provider filter the query covers configured providers. An explicitly
  requested provider must answer. `query_complete=false` means failed coverage
  or no responding source. Report partial prices with their coverage. Avoid
  claiming a global minimum. A malformed catalog page counts as an error even
  on HTTP 200. Only report zero matches when the query was complete.
- `ok` requires a complete query and at least one match. `--strict` exits 1 on
  either failure and still prints JSON. Without it a partial or empty query can
  exit 0. If the complete result is empty, report no match for these filters.
  Never index an empty list. Unknown prices are null. Do not rank them as free.
- Refresh before spending. Check `available`, model, `gpu_count`, `regions`,
  VRAM, image, and the provider verification tier. Select an explicit
  `size_slug` and one supported region matching the request. Respect a requested
  region even if it is not first in the list. See provider details (`amd-gpu-lease skill providers`).

## Reconcile and price the exact plan

For **each configured provider**, set `PROVIDER` from the provider list and inspect
its state. Do this even when the default provider is DevCloud.

```bash
amd-gpu-lease status --provider "$PROVIDER" --json
```

Review `active_leases`, `orphan_cloud_instance_ids` and expired or stale records.
`total_cloud_instances` counts all returned instances, including unmanaged ones.
Leave unrelated instances alone. Stop on unresolved managed leases or failed
checks and follow recovery (`amd-gpu-lease skill recovery`).

For the selected provider, set `PROJECT`, `SIZE`, `REGION`, `IMAGE` and `TTL` from
the agreed plan. Check the account, local key and selected image.

```bash
amd-gpu-lease doctor --provider "$PROVIDER" --json
amd-gpu-lease catalog --provider "$PROVIDER" --all-images --json
amd-gpu-lease up --dry-run --provider "$PROVIDER" --project "$PROJECT" \
  --size "$SIZE" --region "$REGION" --image "$IMAGE" --ttl "$TTL" --json
```

`doctor.ok` checks account status and SSH readiness. `defaults_ready` covers
only the configured default size, region and image. If false, choose explicit
overrides from the catalog and preview them. `active_cloud_instances` is a
doctor field. Compare it with `account.instance_limit` only when the backend
reports real quota. Hot Aisle, RunPod and Vultr use placeholder limits. Confirm
actual quota in the provider console when needed.

Repeat dry-run with **the exact final command**, including task, container,
paths and artifacts. Check `no_instance_created`, `watchdog_enabled`, SKU,
count, image, region, `price_hourly`, `billable_minutes`, `billing_note` and
`max_estimated_cost_usd`. The estimate uses the TTL or the modeled minimum,
whichever is longer (five minutes on DevCloud). It cannot cap an invoice.
Allow for rounding, storage, transfer, startup and delayed teardown. Subtract
prior attempts from the authorized total. Stop if cost is unknown, the estimate
exceeds the remaining budget, or the requested hard limit cannot be guaranteed.
A dry-run does not reserve capacity.
