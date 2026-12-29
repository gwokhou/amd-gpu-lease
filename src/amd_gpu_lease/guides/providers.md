# Provider differences

Confirm the account's catalog on every run. The model lists are adapter
capabilities. Only Linux and DevCloud MI300X have project-reported live
verification. The other four adapters are `spec_implemented`. Disclose that
before spending and obtain approval for the selected provider.

| Provider | AMD models and shapes | Image and connection | Credential names |
| --- | --- | --- | --- |
| `devcloud` | MI300X, MI325X, MI355X · 1 or 8 | VM, usually root. Use `--in-container rocm` for prebuilt Docker images. | `AMD_DEVCLOUD_TOKEN` |
| `digitalocean` | MI300X, MI325X, MI350X, MI355X · 1 or 8 | VM, root. Check the image for ROCm, PyTorch and Docker. Plain Ubuntu needs provisioning of the software stack. | `DIGITALOCEAN_TOKEN` / `DO_API_TOKEN` |
| `hotaisle` | MI300X, MI355X · 1, 2, 4 or 8 | VM, `hotaisle` user, `/home/hotaisle/lease_job`. Match the full CPU/RAM SKU and register the team key first to avoid 428. | `HOTAISLE_API_KEY` / `HOTAISLE_TOKEN` and `HOTAISLE_TEAM` when needed |
| `runpod` | MI300X · 1 or more | Native pod. Use the selected ROCm container image directly, omit `--in-container`, and use the assigned SSH port. Region `any` permits placement in any data center. | `RUNPOD_API_KEY` |
| `vultr` | MI300X, MI325X, MI355X · 8 | Bare metal. Resolve an OS ID or name via `catalog --all-images`. Check ROCm setup time and total node cost. | `VULTR_API_KEY` |

Default root work directory is `/root/lease_job`. Use the actual `ssh_user`,
`ssh_key_path`, `ssh_port` and `remote_dir` from the lease. On DevCloud,
DigitalOcean and Vultr the default extra SSH listener is 2222. The probe checks
the primary port first. A VPN can accept TCP on 22 yet block the SSH banner.
Keep the existing listener if adjusting cloud-init. RunPod's dynamic NAT port
takes precedence over assumptions about port 22.

On Docker VMs `run --in-container rocm` waits for the container, copies
`--remote-dir` in and back out, and sets `MAX_JOBS` and
`CMAKE_BUILD_PARALLEL_LEVEL` from host `nproc`. On timeout or watchdog recovery
the copy back is best effort. Put expected artifacts under the synced directory.
`up` only records the container for salvage. Follow the
interactive guide (`amd-gpu-lease skill interactive`) for commands and uploads.
