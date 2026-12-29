# vLLM workflows

Use this guide only for vLLM PR verification, vLLM kernel checks, or vLLM
ROCm extension rebuilds. For shared image probing, profiling, HIP builds, and
multi-GPU guidance, see [ROCm workflows](./rocm_workflows.md).

## Pick a vLLM image deliberately

The default DevCloud PyTorch image (`amddeveloperclou-pytorch2100rocm7`) does
not bundle `vllm`. Run `catalog --provider devcloud --json` and confirm a
vLLM-enabled image is available in the target region.

- `amddeveloperclou-vllm0271vllmomni` (recorded on MI300X `gfx942` in
  December 2026) shipped Python 3.12.16, PyTorch 2.13.0+rocm10.0.0, HIP 7.15,
  Triton 3.8.0, vLLM 0.34.0, AITER and `rocprofv3`. The AITER wheel lacked
  `csrc/`, and TheRock used `dist-packages/_rocm_sdk_devel`. Verify actual
  versions inside the container before interpreting test results.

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

## Python-only vs C++/HIP vLLM changes

- The recipe reuses preinstalled native `.so` extensions for **Python-only**
  changes so checks finish within a short TTL.
- For HIP/C++ changes, stage a reviewed build script and rebuild affected
  extensions against matching headers and ABI before testing. Confirm loaded
  module paths and record the commit and build flags.
- Set `PYTORCH_ROCM_ARCH` to the verified architecture and match vLLM tensor
  parallelism to the verified GPU topology from
  [ROCm workflows](./rocm_workflows.md).
