---
name: amd-gpu-lease
description: >-
  Use for on-demand AMD Instinct GPU development and testing: live stock,
  regions, quota and pricing, renting, debugging, ROCm, HIP, PyTorch, AITER,
  vLLM, SGLang, profiling, kernel tuning, multi-GPU testing, Python automation,
  leaked lease checks and cleanup on AMD Developer Cloud, DigitalOcean, Hot
  Aisle, RunPod or Vultr (MI300X, MI325X, MI350X, MI355X).
---

# AMD GPU lease runbook

Use `amd-gpu-lease` from PATH or `amd_gpu_lease` from the project environment.
Check `amd-gpu-lease --version` and `amd-gpu-lease offers --help` first. If the
CLI is missing or lacks `--strict`, install a matching project revision before
following these examples. Installing the skill alone does not install the CLI.

## Route the request

| User intent | Workflow |
| --- | --- |
| Find capacity, compare prices, check quota, images or running instances | Mode 0 · [Discovery and selection](./references/discovery_and_selection.md) |
| Run a bounded test, benchmark, profile or tuning sweep | Mode A · [One-shot jobs](./references/ephemeral_jobs.md) |
| Iterate over at least two edit, build and test cycles in one turn | Mode B · [Interactive leases](./references/interactive_debugging.md) |
| Write automation or expose a local catalog | Mode C · [Python SDK and HTTP service](./references/python_sdk_and_env.md) |
| Investigate an interruption, orphan or failed teardown | [Recovery and cleanup](./references/recovery_and_cleanup.md) |
| Select a cloud, image, SSH user or container | [Provider differences](./references/provider_specifics.md) |
| Profile ROCm, run PyTorch/HIP/AITER/SGLang jobs, or test multiple GPUs | [ROCm workflows](./references/rocm_workflows.md) |
| Test a vLLM PR or rebuild vLLM ROCm extensions | [vLLM workflows](./references/vllm_workflows.md) |

## Before spending or deleting anything

1. **Default to inspection.** Use `providers`, `offers`, `doctor`, `catalog`,
   `status`, `init --print-scopes` and `run/up/reap --dry-run`. Use `--json`.
   An inventory question, code review or request for a harness grants no permission
   to create or delete instances. For unrelated or pre-existing leases, preview
   exact targets and require explicit cleanup authorization. A bounded paid job
   includes cleanup of the instance created for that job.
2. **Check every configured account for leases** and follow the discovery guide.
   Match the requested GPU, count, region, image and execution environment. Show
   the actual dry-run estimate and TTL. Require explicit paid intent covering this
   plan. Stop on unknown price, insufficient budget, unverified capacity, or a
   change outside the approved scope. Never silently substitute eight GPUs for one.
3. **One managed instance by default.** The shared state directory covers all
   providers and projects on this host. The CLI also checks the selected cloud.
   Other machines, state directories and other clouds' orphan instances require
   separate checks. Never use `--allow-multiple` without explicit permission.
4. Keep secrets local. Direct the user to `init --provider` for minimal scopes
   and a `0600` credentials file. Never ask for a token in chat, dump credentials,
   forward an SSH agent, or upload secrets in scripts, bundles or user data.
   Run the CLI on a host where the detached watchdog can survive. A short-lived
   PID namespace or container can kill it. Keep the host running and connected.
5. **Stage locally, provision last.** Finish edits, tests, syntax checks and
   staging first. Set a project slug, task, TTL, unique artifact directory and
   required outputs. Reserve 3–4 minutes before expiry for salvage. Save compact
   checkpoints during long work. Stop new work after two consecutive unexplained
   failures and proceed to cleanup.

## Before replying

Keep the watchdog enabled. Do not use `--keep-on-failure` unless the user explicitly
requests a live debug lease. Destroy the job's lease and check the target provider's
`status` even after errors. Powering off or stopping can still incur charges. If
teardown is unconfirmed, report the risk, affected IDs and recovery command first.
Never treat missing command output as confirmed destruction.

Only leave a lease running on explicit request, with a TTL of at most 45 minutes.
Give the provider, run ID, public IP, SSH port, UTC deadline and exact destroy
command. Otherwise report the selected provider and SKU, job outcome, artifact
paths, audit disclosure, missing items and teardown evidence. Keep verification
claims limited to what ran. The project reports live verification on Linux with
DevCloud MI300X only.
