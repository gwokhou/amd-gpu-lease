# vLLM and ROCm workflows

## Pick an image deliberately

Run `catalog --provider devcloud --json` and confirm the image is available
in the target region. The project recorded these MI300X (`gfx942`) examples
in December 2026. Verify versions in the actual container before interpreting
test results.

- `amddeveloperclou-pytorch2100rocm7` shipped PyTorch 2.10.0 with ROCm 7.2
  and no vLLM or AITER.
- `amddeveloperclou-vllm0271vllmomni` shipped Python 3.12.16, PyTorch
  2.13.0+rocm10.0.0, HIP 7.15, Triton 3.8.0, vLLM 0.34.0, AITER and
  `rocprofv3`. The AITER wheel lacked `csrc/`. TheRock used
  `dist-packages/_rocm_sdk_devel`. Inspect SDK and library paths before
  assuming `/opt/rocm`. Check for pre-existing symlinks before installing
  a compiled library in a disposable build tree.

## Check a vLLM PR

Use `examples/vllm_pr_test.sh` from the matching project checkout. A skills-only
installation may omit it. Get the matching source revision and review the
script and PR before running remote code. Set the image, region, size, PR number
and pytest target after [selection](./discovery_and_selection.md).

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

The recipe reuses preinstalled native extensions for **Python-only** changes.
For HIP/C++ changes stage a reviewed build script and rebuild affected
extensions against matching headers and ABI before testing. Confirm loaded
module paths and record the commit and build flags. Set `PYTORCH_ROCM_ARCH`
to the verified architecture to avoid multi-architecture builds. Inspect
`MAX_JOBS`, `CMAKE_BUILD_PARALLEL_LEVEL` and actual Ninja parallelism when
profiling compilation.

## Benchmark, profile and scale out

1. Probe `torch.version.hip`, PyTorch, AITER and vLLM versions, device count,
   model, memory and architecture inside the **execution environment**.
   Inspect operator signatures and run a small correctness check first.
2. Warm up JIT compilation separately. Fix seeds, shapes, dtype and parallelism.
   Synchronize before timing, repeat measurements and report latency and
   throughput with units. Check `rocprofv3 --help` in the selected image and
   profile a short representative interval. Aggregate large traces remotely.
3. For eight GPUs first select `--min-gpus 8 --max-gpus 8`. Confirm the dry-run
   shows one eight-GPU node, expected total price and region. Check visibility
   and links with the installed ROCm topology tool. Require the expected count
   from `torch.cuda.device_count()`. Fail early on a mismatch.
4. Run a short collective smoke test with the intended world size before a
   full test. For a single node, a reviewed distributed script can use
   `torchrun --standalone --nproc-per-node=8 smoke.py` with PyTorch's `nccl`
   backend on ROCm. Check all ranks, timeouts, numerical agreement and RCCL
   logs. Match vLLM tensor parallelism to the tested topology. Multiple nodes
   need explicit separate approval and networking setup.
5. Use [Mode A](./ephemeral_jobs.md) for a fixed matrix or
   [Mode B](./interactive_debugging.md) for edit/build/test cycles. Collect
   compact summaries after each step, note any partial results, and always
   verify teardown.
