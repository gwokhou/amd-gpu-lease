#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compile and verify a standalone HIP C++ kernel on an on-demand AMD GPU
# without requiring PyTorch or an inference framework.
#
# Usage:
#   ./examples/hip_kernel_test.sh [--dry-run]
#   Optional env overrides: PROVIDER, SIZE, REGION, IMAGE, TTL_MINUTES, OUT_DIR,
#   REMOTE_DIR, IN_CONTAINER.
#
# Examples:
#   # 1) Preview the standalone HIP kernel check ($0.00):
#   ./examples/hip_kernel_test.sh --dry-run
#
#   # 2) Run on a bare ROCm software image or the default DevCloud image:
#   IMAGE=amddevelopercloud-rocm72software ./examples/hip_kernel_test.sh

set -euo pipefail

EXTRA_ARGS=()
if [[ "${1:-}" == "--dry-run" ]]; then
  EXTRA_ARGS+=(--dry-run)
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

PROVIDER="${PROVIDER:-devcloud}"
TTL_MINUTES="${TTL_MINUTES:-15}"
OUT_DIR="${OUT_DIR:-./data/hip_kernel_test}"
DEFAULT_REMOTE_DIR="/root/lease_job"
if [[ "${PROVIDER}" == "hotaisle" ]]; then
  DEFAULT_REMOTE_DIR="/home/hotaisle/lease_job"
fi
REMOTE_DIR="${REMOTE_DIR:-${DEFAULT_REMOTE_DIR}}"

if [[ ! "${TTL_MINUTES}" =~ ^[1-9][0-9]*$ ]] || (( TTL_MINUTES <= 4 )); then
  echo "error: TTL_MINUTES must leave four minutes for artifact recovery" >&2
  exit 2
fi
SOFT_CUTOFF=$(( $(date +%s) + (TTL_MINUTES - 4) * 60 ))

TMP_SCRIPT="$(mktemp -t hip_kernel_runner.XXXXXX.sh)"
trap 'rm -f "${TMP_SCRIPT}"' EXIT

cat >"${TMP_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

OUT="${REMOTE_DIR}/out"
LOG="\${OUT}/hip_build.log"
RAW="\${OUT}/kernel_raw.json"
mkdir -p "\${OUT}"
RUN_RC=1
HIPCC_BIN=""

pack_outputs() {
  local passed="false"
  if [[ "\${RUN_RC}" -eq 0 && -s "\${RAW}" ]]; then
    cp "\${RAW}" "\${OUT}/summary.json"
    return 0
  fi
  printf '{\n  "passed": %s,\n  "returncode": %s,\n  "hipcc": "%s"\n}\n' \
    "\${passed}" "\${RUN_RC}" "\${HIPCC_BIN}" >"\${OUT}/summary.json"
}
trap pack_outputs EXIT

before_cutoff() {
  local remaining=\$(( ${SOFT_CUTOFF} - \$(date +%s) ))
  (( remaining > 0 )) || return 124
  timeout -k 10s "\${remaining}s" "\$@"
}

find_hipcc() {
  if command -v hipcc >/dev/null 2>&1; then
    command -v hipcc
    return 0
  fi
  for cand in /opt/rocm/bin/hipcc /usr/local/lib/python*/dist-packages/_rocm_sdk_devel/bin/hipcc; do
    if [[ -x "\${cand}" ]]; then
      printf '%s\n' "\${cand}"
      return 0
    fi
  done
  return 1
}

HIPCC_BIN="\$(find_hipcc)" || {
  echo "error: hipcc not found on PATH, /opt/rocm/bin, or _rocm_sdk_devel/bin" | tee "\${LOG}" >&2
  exit 127
}

WORK="/tmp/hip-saxpy-check"
rm -rf "\${WORK}"
mkdir -p "\${WORK}"

cat >"\${WORK}/saxpy.cpp" <<'CPP'
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(expr)                                                    \
  do {                                                                     \
    hipError_t err__ = (expr);                                             \
    if (err__ != hipSuccess) {                                             \
      std::fprintf(stderr, "HIP error %d: %s\n", int(err__),               \
                   hipGetErrorString(err__));                              \
      return 1;                                                            \
    }                                                                      \
  } while (0)

__global__ void saxpy_kernel(int n, float alpha, const float* x, float* y) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = alpha * x[idx] + y[idx];
  }
}

int main(int argc, char** argv) {
  const char* out_path = argc > 1 ? argv[1] : "kernel_raw.json";
  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count <= 0) {
    std::fprintf(stderr, "No HIP devices found\n");
    return 1;
  }
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));

  constexpr int N = 4096;
  constexpr float alpha = 2.5f;
  std::vector<float> hx(N), hy(N);
  for (int i = 0; i < N; ++i) {
    hx[i] = float(i % 97) * 0.25f;
    hy[i] = float((i * 3) % 89) * 0.5f;
  }

  float *dx = nullptr, *dy = nullptr;
  HIP_CHECK(hipMalloc(&dx, N * sizeof(float)));
  HIP_CHECK(hipMalloc(&dy, N * sizeof(float)));
  HIP_CHECK(hipMemcpy(dx, hx.data(), N * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dy, hy.data(), N * sizeof(float), hipMemcpyHostToDevice));

  hipLaunchKernelGGL(saxpy_kernel, dim3((N + 255) / 256), dim3(256), 0, 0, N,
                     alpha, dx, dy);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> out(N);
  HIP_CHECK(hipMemcpy(out.data(), dy, N * sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dy));

  float max_err = 0.0f;
  for (int i = 0; i < N; ++i) {
    float expected = alpha * hx[i] + hy[i];
    float err = std::fabs(out[i] - expected);
    if (!std::isfinite(err)) {
      std::fprintf(stderr, "Non-finite SAXPY error at index %d\n", i);
      return 1;
    }
    if (err > max_err) max_err = err;
  }
  bool passed = max_err < 1e-5f;

  FILE* fh = std::fopen(out_path, "w");
  if (!fh) {
    std::perror("fopen");
    return 1;
  }
  std::fprintf(
      fh,
      "{\n"
      "  \"passed\": %s,\n"
      "  \"returncode\": %d,\n"
      "  \"device_count\": %d,\n"
      "  \"gpu\": \"%s\",\n"
      "  \"gcn_arch\": \"%s\",\n"
      "  \"elements\": %d,\n"
      "  \"max_abs_err\": %.8f\n"
      "}\n",
      passed ? "true" : "false", passed ? 0 : 1, device_count, prop.name,
      prop.gcnArchName, N, max_err);
  std::fclose(fh);
  return passed ? 0 : 1;
}
CPP

set +e
{
  "\${HIPCC_BIN}" --version
  before_cutoff "\${HIPCC_BIN}" -O2 "\${WORK}/saxpy.cpp" -o "\${WORK}/saxpy"
  before_cutoff "\${WORK}/saxpy" "\${RAW}"
} >"\${LOG}" 2>&1
RUN_RC=\$?
set -e
cat "\${LOG}"
exit "\${RUN_RC}"
EOF

bash -n "${TMP_SCRIPT}"
if [[ -n "${REGION:-}" ]]; then EXTRA_ARGS+=(--region "${REGION}"); fi
if [[ -n "${SIZE:-}" ]]; then EXTRA_ARGS+=(--size "${SIZE}"); fi
if [[ -n "${IMAGE:-}" ]]; then EXTRA_ARGS+=(--image "${IMAGE}"); fi
if [[ "${IN_CONTAINER+set}" == "set" ]]; then
  if [[ -n "${IN_CONTAINER}" ]]; then EXTRA_ARGS+=(--in-container "${IN_CONTAINER}"); fi
elif [[ "${PROVIDER}" == "devcloud" ]]; then
  EXTRA_ARGS+=(--in-container rocm)
fi

amd-gpu-lease run \
  --provider "${PROVIDER}" \
  --project "hip-kernel-test" \
  --task "Compile and verify standalone HIP SAXPY kernel" \
  "${EXTRA_ARGS[@]}" \
  --script "${TMP_SCRIPT}" \
  --remote-dir "${REMOTE_DIR}" \
  --artifact-dir "${OUT_DIR}" \
  --expect "${REMOTE_DIR}/out/summary.json" \
  --expect "${REMOTE_DIR}/out/hip_build.log:optional" \
  --verify "grep -q '\"passed\": true' '${OUT_DIR}/summary.json'" \
  --ttl "${TTL_MINUTES}" \
  --json
