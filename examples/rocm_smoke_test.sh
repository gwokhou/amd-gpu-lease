#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ephemeral PyTorch ROCm GPU smoke test on an on-demand AMD Instinct GPU.
#
# Usage:
#   ./examples/rocm_smoke_test.sh [--dry-run]
#   Optional env overrides: PROVIDER, SIZE, REGION, IMAGE, TTL_MINUTES, OUT_DIR,
#   REMOTE_DIR, IN_CONTAINER.
#
# Examples:
#   # 1) Preview the job on the default DevCloud PyTorch ROCm image ($0.00):
#   ./examples/rocm_smoke_test.sh --dry-run
#
#   # 2) Run the closed-loop GPU computation and confirm 404 teardown:
#   ./examples/rocm_smoke_test.sh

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
OUT_DIR="${OUT_DIR:-./data/rocm_smoke}"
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

TMP_SCRIPT="$(mktemp -t rocm_smoke_runner.XXXXXX.sh)"
trap 'rm -f "${TMP_SCRIPT}"' EXIT

cat >"${TMP_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

OUT="${REMOTE_DIR}/out"
mkdir -p "\${OUT}"
TEST_RC=1
RESULT_FILE="\${OUT}/result.json"

pack_outputs() {
  python3 - "\${TEST_RC}" "\${RESULT_FILE}" "\${OUT}/summary.json" <<'PY'
import json, pathlib, sys
rc = int(sys.argv[1])
result_path = pathlib.Path(sys.argv[2])
summary_path = pathlib.Path(sys.argv[3])
data = {"returncode": rc, "passed": False}
if result_path.is_file():
    try:
        data.update(json.loads(result_path.read_text(encoding="utf-8")))
    except Exception as exc:
        data["parse_error"] = str(exc)
data["returncode"] = rc
data["passed"] = rc == 0 and bool(data.get("passed", False))
summary_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
}
trap pack_outputs EXIT

remaining=\$(( ${SOFT_CUTOFF} - \$(date +%s) ))
(( remaining > 0 )) || exit 124

set +e
timeout -k 10s "\${remaining}s" python3 - "\${RESULT_FILE}" <<'PY'
import json, pathlib, sys, torch

out_path = pathlib.Path(sys.argv[1])
assert torch.cuda.is_available(), "CUDA/ROCm device unavailable"
device = torch.device("cuda:0")
torch.manual_seed(0)
a_cpu = torch.randn(512, 512, dtype=torch.float32)
b_cpu = torch.randn(512, 512, dtype=torch.float32)
ref = a_cpu @ b_cpu

c_gpu = (a_cpu.to(device) @ b_cpu.to(device)).cpu()
torch.cuda.synchronize()
max_abs_err = float((c_gpu - ref).abs().max().item())
passed = max_abs_err < 1e-3

payload = {
    "gpu": torch.cuda.get_device_name(0),
    "device_count": torch.cuda.device_count(),
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "shape": [512, 512],
    "max_abs_err": round(max_abs_err, 8),
    "passed": passed,
}
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
assert passed, f"GPU matmul mismatch: max_abs_err={max_abs_err}"
PY
TEST_RC=\$?
set -e
exit "\${TEST_RC}"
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
  --project "rocm-smoke" \
  --task "Verify PyTorch ROCm GPU computation" \
  "${EXTRA_ARGS[@]}" \
  --script "${TMP_SCRIPT}" \
  --remote-dir "${REMOTE_DIR}" \
  --artifact-dir "${OUT_DIR}" \
  --expect "${REMOTE_DIR}/out/summary.json" \
  --verify "python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d[\"passed\"] is True' '${OUT_DIR}/summary.json'" \
  --ttl "${TTL_MINUTES}" \
  --json
