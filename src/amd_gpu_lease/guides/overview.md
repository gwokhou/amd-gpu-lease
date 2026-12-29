# AMD GPU lease runbook

Read the relevant guide below with this same CLI before following a workflow. For Python automation, use the matching SDK in the project environment.

## Route the request

| User intent | Workflow |
| --- | --- |
| Find capacity, compare prices, check quota, images or running instances | Mode 0 · `amd-gpu-lease skill discovery` |
| Run a bounded test, benchmark, profile or tuning sweep | Mode A · `amd-gpu-lease skill run` |
| Test ROCm, PyTorch, HIP, AITER or SGLang, or verify multiple GPUs | ROCm workflows in `amd-gpu-lease skill run` |
| Test a vLLM PR or rebuild vLLM ROCm extensions | vLLM workflows in `amd-gpu-lease skill run` |
| Iterate over at least two edit, build and test cycles in one turn | Mode B · `amd-gpu-lease skill interactive` |
| Write automation or expose a local catalog | Mode C · `amd-gpu-lease skill sdk` |
| Investigate an interruption, orphan or failed teardown | `amd-gpu-lease skill recovery` |
| Select a cloud, image, SSH user or container | `amd-gpu-lease skill providers` |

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
