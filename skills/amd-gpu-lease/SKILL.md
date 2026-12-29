---
name: amd-gpu-lease
description: >-
  Use for on-demand AMD Instinct GPU development and testing: live stock,
  regions, quota and pricing, renting, debugging, ROCm, HIP, PyTorch, AITER,
  vLLM, SGLang, profiling, kernel tuning, multi-GPU testing, Python automation,
  leaked lease checks and cleanup on AMD Developer Cloud, DigitalOcean, Hot
  Aisle, RunPod or Vultr (MI300X, MI325X, MI350X, MI355X).
---

# AMD GPU lease

Run `amd-gpu-lease skill` first. Read the returned safety checks and use the same executable to load the relevant workflow and run commands. Reload the guide if the CLI version or environment changes.

If the CLI is missing or cannot serve the guide, report the mismatch and ask the user to upgrade the CLI or restore the skill from its matching release. Pause provisioning and deletion. Flag any unresolved billing risk immediately and help the user inspect existing leases with the installed CLI's help or the provider console.

Default to read-only inspection. Require explicit approval for the previewed paid job or cleanup of existing resources. Keep credentials local. Confirm teardown of the job's lease even after errors.
