# ROCm workflows

Shared guidance for generic AMD GPU workloads: ROCm, HIP, PyTorch, AITER,
profiling, kernel benchmarking, and multi-GPU verification. Keep framework
dependencies inside the remote workload environment and do not add vLLM
requirements to generic ROCm, HIP, PyTorch, AITER, or SGLang jobs.

## Pick an image deliberately

Run `catalog --provider devcloud --json` and confirm the image is available
in the target region. The project recorded these MI300X (`gfx942`) examples
in December 2026. Verify actual package versions inside the execution
environment before interpreting results.

- `amddeveloperclou-pytorch2100rocm7` (the default DevCloud image) shipped
  PyTorch 2.10.0 with ROCm 7.2 and no vLLM or AITER.
- `amddevelopercloud-rocm72software` provides a base ROCm software stack for
  standalone HIP or C++ builds without inference frameworks.
- Check whether ROCm headers and tools live under `/opt/rocm` or a TheRock
  layout such as `dist-packages/_rocm_sdk_devel` before hardcoding paths.
  Inspect pre-existing symlinks before installing compiled libraries in a
  disposable build tree.

For a vLLM-specific image or PR check, see [vLLM workflows](./vllm_workflows.md).

## Ready-to-use ROCm and HIP recipes

From a matching project checkout, preview before running:

```bash
bash -n examples/rocm_smoke_test.sh
bash examples/rocm_smoke_test.sh --dry-run

bash -n examples/hip_kernel_test.sh
bash examples/hip_kernel_test.sh --dry-run
```

Pin `PROVIDER`, `SIZE`, `REGION`, `IMAGE` and `TTL_MINUTES` (greater than 4)
from [selection](./discovery_and_selection.md). Remove `--dry-run` only after
explicit paid authorization. Both scripts write `summary.json` via an `EXIT`
trap, verify `"passed": true` locally, and confirm HTTP 404 teardown.

## Benchmark, profile and scale out

1. Probe `torch.version.hip`, `hipcc --version`, PyTorch/AITER versions (when
   relevant), device count, GPU model, VRAM and architecture (`gcnArchName`)
   inside the **execution environment**. Run a small correctness check first.
2. Warm up JIT and kernel caches separately. Fix seeds, shapes, dtype and
   parallelism. Synchronize before timing, repeat measurements and report
   latency and throughput with units. Set `PYTORCH_ROCM_ARCH` to the verified
   architecture (for example `gfx942` on MI300X) to avoid multi-arch builds.
   Inspect `MAX_JOBS`, `CMAKE_BUILD_PARALLEL_LEVEL` and Ninja parallelism when
   profiling compilation.
3. Check `rocprofv3 --help` in the selected image and profile a short
   representative interval. Aggregate large traces remotely and bring back
   compact JSON summaries under `--remote-dir`.
4. For eight GPUs first select `--min-gpus 8 --max-gpus 8`. Confirm the
   dry-run shows one eight-GPU node, expected total price and region. Check
   device visibility and links with the installed ROCm topology tool
   (`rocm-smi --showtopo` or `amd-smi`). Require the expected count from
   `torch.cuda.device_count()` or `hipGetDeviceCount()` and fail early on a
   mismatch.
5. Run a short collective smoke test with the intended world size before a
   full multi-GPU run. On a single node, a reviewed distributed script can use
   `torchrun --standalone --nproc-per-node=8 smoke.py` with PyTorch's `nccl`
   backend on ROCm. Check all ranks, timeouts, numerical agreement and RCCL
   logs. Multiple nodes need explicit separate approval and networking setup.
6. Use [Mode A](./ephemeral_jobs.md) for a fixed matrix or
   [Mode B](./interactive_debugging.md) for edit/build/test cycles. Collect
   compact summaries after each step, note any partial results, and always
   verify teardown.
