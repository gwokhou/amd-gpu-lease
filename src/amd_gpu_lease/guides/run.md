# Mode A · one-shot jobs

Use one `run` for a bounded script. Inspect the provider (`amd-gpu-lease skill providers`)
and select a plan (`amd-gpu-lease skill discovery`) first. Use a fresh output
directory per attempt. Stage only reviewed files and exclude secrets.

The example targets a DevCloud Docker VM. Set `SIZE`, `REGION` and `IMAGE` to
the chosen catalog entries. Prepare `bench.sh` and `bundle.tar.gz` locally.
`--upload` copies without extraction. Use the absolute work directory on
non-Docker hosts, since the SSH login directory can differ.

```bash
set -euo pipefail
bash -n ./bench.sh
tar -tzf ./bundle.tar.gz >/dev/null
ARTIFACTS=$(mktemp -d "$PWD/bench.XXXXXXXX")
job=(run --provider devcloud --project kernel-bench --task "measure kernel latency"
     --size "$SIZE" --region "$REGION" --image "$IMAGE" --in-container rocm
     --upload ./bundle.tar.gz --script ./bench.sh --remote-dir /root/lease_job
     --artifact-dir "$ARTIFACTS" --expect summary.json=out/summary.json
     --expect out/results.tar.gz --expect out/bench.log:optional
     --verify "test -s '$ARTIFACTS/summary.json'" --ttl 30 --json)
amd-gpu-lease "${job[@]}" --dry-run
```

In the same Bash session, only after paid authorization and successful preflight,
run `amd-gpu-lease "${job[@]}"`. Capture JSON even on nonzero exit. For host or
pod execution remove `--in-container` and adjust the work directory.

## Remote script contract

- Start with `set -euo pipefail`, create `out/`, set up a `pack_outputs` function
  and install `trap pack_outputs EXIT` before risky operations. Extract the
  uploaded archive explicitly. Write results incrementally. The trap cannot run
  after an abrupt host loss.
- Budget startup, JIT, compilation and tests. Calculate an absolute UTC
  `SOFT_CUTOFF` just before launching from the local time plus TTL minus four
  minutes. Pass it in the staged script or job inputs. Bound each long command
  with the remaining time and stop when no time remains. The CLI's remote timeout
  alone reserves less time. Check for early service process exit while waiting
  for HTTP readiness.
- Reduce large traces remotely. Keep `summary.json`, small logs and compact
  archives under `--remote-dir`. Map different remote basenames explicitly when
  needed. Mark supporting logs optional, keep the primary result required.
  Local `--verify` runs on the user's machine. Use only trusted, locally
  prepared checks. Validate metrics and the identity of the tested build.

## Read the outcome

Check `ok`, `remote_result.returncode`, `timed_out`, `verify_returncode`,
`lease.state` and `artifact_audit.items`. Require `present` with nonempty
data for every required item. `complete` allows missing optional files.
Report `artifact_audit.disclosure` and item errors verbatim after redacting
sensitive values for `partial`, `verify_failed` or `none_salvaged`.
`not_requested` means no artifact evidence. Never report a benchmark success
based on cleanup alone. Follow recovery (`amd-gpu-lease skill recovery`) for
a missing result or unconfirmed teardown.

## ROCm workflows

Shared guidance for generic AMD GPU workloads: ROCm, HIP, PyTorch, AITER,
profiling, kernel benchmarking, and multi-GPU verification. Keep framework
dependencies inside the remote workload environment and do not add vLLM
requirements to generic ROCm, HIP, PyTorch, AITER, or SGLang jobs.

### Pick an image deliberately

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

For a vLLM-specific image or PR check, see the vLLM workflows section below.

### Ready-to-use ROCm and HIP recipes

From a matching project checkout, preview before running:

```bash
bash -n examples/rocm_smoke_test.sh
bash examples/rocm_smoke_test.sh --dry-run

bash -n examples/hip_kernel_test.sh
bash examples/hip_kernel_test.sh --dry-run
```

Pin `PROVIDER`, `SIZE`, `REGION`, `IMAGE` and `TTL_MINUTES` (greater than 4)
from selection (`amd-gpu-lease skill discovery`). Remove `--dry-run` only after
explicit paid authorization. Both scripts write `summary.json` via an `EXIT`
trap, verify `"passed": true` locally, and confirm HTTP 404 teardown.

### Benchmark, profile and scale out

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
6. Use Mode A above for a fixed matrix or
   Mode B (`amd-gpu-lease skill interactive`) for edit/build/test cycles. Collect
   compact summaries after each step, note any partial results, and always
   verify teardown.

## vLLM workflows

Use this guide only for vLLM PR verification, vLLM kernel checks, or vLLM
ROCm extension rebuilds. For shared image probing, profiling, HIP builds, and
multi-GPU guidance, see the ROCm workflows section above.

### Pick a vLLM image deliberately

The default DevCloud PyTorch image (`amddeveloperclou-pytorch2100rocm7`) does
not bundle `vllm`. Run `catalog --provider devcloud --json` and confirm a
vLLM-enabled image is available in the target region.

- `amddeveloperclou-vllm0271vllmomni` (recorded on MI300X `gfx942` in
  December 2026) shipped Python 3.12.16, PyTorch 2.13.0+rocm10.0.0, HIP 7.15,
  Triton 3.8.0, vLLM 0.34.0, AITER and `rocprofv3`. The AITER wheel lacked
  `csrc/`, and TheRock used `dist-packages/_rocm_sdk_devel`. Verify actual
  versions inside the container before interpreting test results.

### Check a vLLM PR

Use `examples/vllm_pr_test.sh` from the matching project checkout. Review the
script and PR before running remote code. Set the image, region, size, PR number
and pytest target after selection (`amd-gpu-lease skill discovery`).

```bash
export PROVIDER=devcloud TTL_MINUTES=30
export VLLM_IMAGE="$IMAGE" SIZE REGION
bash -n examples/vllm_pr_test.sh
bash examples/vllm_pr_test.sh --dry-run "$PR" "$TARGET"
```

Only after paid authorization run the same command without `--dry-run`.
Retain `data/vllm_pr_<number>/summary.json` and `pytest.log`, check pytest's
exit status, the build under test, artifact audit and confirmed teardown.
Archive older output first. The script reserves four minutes for recovery.
It fetches the PR head at execution time. Verify the commit if a specific
revision matters.

### Python-only vs C++/HIP vLLM changes

- The recipe reuses preinstalled native `.so` extensions for **Python-only**
  changes so checks finish within a short TTL.
- For HIP/C++ changes, stage a reviewed build script and rebuild affected
  extensions against matching headers and ABI before testing. Confirm loaded
  module paths and record the commit and build flags.
- Set `PYTORCH_ROCM_ARCH` to the verified architecture and match vLLM tensor
  parallelism to the GPU topology verified in the ROCm workflows section above.
