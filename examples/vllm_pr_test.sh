#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Ephemeral vLLM ROCm PR verification on an on-demand AMD Instinct GPU.
#
# Usage:
#   VLLM_IMAGE=<slug> ./examples/vllm_pr_test.sh [--dry-run] <pr-number> [pytest-target]
#   Pin the selected offer using PROVIDER, SIZE, REGION and TTL_MINUTES.
#
# Examples:
#   # 1) Find the latest vLLM/ROCm image slug on AMD Developer Cloud (zero billing):
#   amd-gpu-lease catalog --provider devcloud
#
#   # 2) Run a targeted pytest file against vLLM PR #12345 on 1x MI300X:
#   VLLM_IMAGE=amddeveloperclou-vllm0271vllmomni \
#     ./examples/vllm_pr_test.sh 12345 tests/kernels/core/test_rmsnorm.py
#
#   # 3) Or run on container-native RunPod (omit --in-container automatically):
#   PROVIDER=runpod VLLM_IMAGE=rocm/vllm:latest \
#     ./examples/vllm_pr_test.sh 12345 tests/kernels/core/test_rmsnorm.py

set -euo pipefail

EXTRA_ARGS=()
if [[ "${1:-}" == "--dry-run" ]]; then
  EXTRA_ARGS+=(--dry-run)
  shift
fi
if [[ $# -lt 1 || $# -gt 2 || "${2:-}" == -* ]]; then
  echo "Usage: VLLM_IMAGE=<image-slug> $0 [--dry-run] <vllm-pr-number> [pytest-target]" >&2
  exit 2
fi

PR_NUM="$1"
TEST_TARGET="${2:-tests/kernels/core/test_rmsnorm.py}"
PROVIDER="${PROVIDER:-devcloud}"
VLLM_IMAGE="${VLLM_IMAGE:?Set VLLM_IMAGE (check with: amd-gpu-lease catalog --provider ${PROVIDER})}"
TTL_MINUTES="${TTL_MINUTES:-30}"
OUT_DIR="./data/vllm_pr_${PR_NUM}"
DEFAULT_REMOTE_DIR="/root/lease_job"
if [[ "${PROVIDER}" == "hotaisle" ]]; then
  DEFAULT_REMOTE_DIR="/home/hotaisle/lease_job"
fi
REMOTE_DIR="${REMOTE_DIR:-${DEFAULT_REMOTE_DIR}}"
ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx942}"

if [[ ! "${PR_NUM}" =~ ^[0-9]+$ ]]; then
  echo "error: pr-number must be numeric, got: ${PR_NUM}" >&2
  exit 2
fi
if [[ ! "${TTL_MINUTES}" =~ ^[1-9][0-9]*$ ]] || (( TTL_MINUTES <= 4 )); then
  echo "error: TTL_MINUTES must leave four minutes for artifact recovery" >&2
  exit 2
fi
SOFT_CUTOFF=$(( $(date +%s) + (TTL_MINUTES - 4) * 60 ))

QUOTED_TARGET="$(printf '%q' "${TEST_TARGET}")"
TMP_SCRIPT="$(mktemp -t vllm_pr_runner.XXXXXX.sh)"
trap 'rm -f "${TMP_SCRIPT}"' EXIT

cat >"${TMP_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail

OUT="${REMOTE_DIR}/out"
mkdir -p "\${OUT}"
PYTEST_RC=1
TEST_TARGET=${QUOTED_TARGET}

pack_outputs() {
  python3 - "\${PYTEST_RC}" "${PR_NUM}" "\${TEST_TARGET}" "\${OUT}/summary.json" <<'PY'
import json, sys, torch
rc, pr, target, out_path = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
try:
    import vllm
    vllm_ver = getattr(vllm, "__version__", "unknown")
except Exception as exc:
    vllm_ver = f"import-error: {exc}"
summary = {
    "pr": int(pr),
    "pytest_target": target,
    "pytest_returncode": rc,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "torch": torch.__version__,
    "vllm": vllm_ver,
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
    fh.write("\n")
PY
}
trap pack_outputs EXIT

before_cutoff() {
  local remaining=\$(( ${SOFT_CUTOFF} - \$(date +%s) ))
  (( remaining > 0 )) || return 124
  timeout -k 10s "\${remaining}s" "\$@"
}

export PYTORCH_ROCM_ARCH="${ROCM_ARCH}"
WORK="/tmp/vllm-pr-${PR_NUM}"
rm -rf "\${WORK}"
before_cutoff git clone --depth 1 https://github.com/vllm-project/vllm.git "\${WORK}"
cd "\${WORK}"
before_cutoff git fetch --depth 1 origin "pull/${PR_NUM}/head:pr-${PR_NUM}"
git checkout "pr-${PR_NUM}"

# Reuse pre-built C++/HIP extensions from the container image for fast Python PR checks.
# For C++/HIP kernel edits, replace with: pip install --no-build-isolation --no-deps -e .
python3 - "\${WORK}/vllm" <<'PY'
import pathlib, shutil, sys
dst = pathlib.Path(sys.argv[1]).resolve()
work_root = str(dst.parent)
# Exclude the cloned repo from sys.path so `import vllm` loads the container's
# pre-installed wheel rather than shadowing it with the fresh clone.
sys.path = [p for p in sys.path if p not in ("", ".") and pathlib.Path(p).resolve() != dst.parent]
import vllm
src = pathlib.Path(vllm.__file__).resolve().parent
if src == dst:
    raise SystemExit(f"error: imported cloned vllm from {work_root} instead of pre-installed wheel")
for so in src.rglob("*.so"):
    target = dst / so.relative_to(src)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(so, target)
PY

command -v pytest >/dev/null 2>&1 || before_cutoff python3 -m pip install -q pytest

set +e
before_cutoff pytest -v "\${TEST_TARGET}" 2>&1 | tee "\${OUT}/pytest.log"
PYTEST_RC=\${PIPESTATUS[0]}
set -e
exit "\${PYTEST_RC}"
EOF

bash -n "${TMP_SCRIPT}"
if [[ -n "${REGION:-}" ]]; then EXTRA_ARGS+=(--region "${REGION}"); fi
if [[ -n "${SIZE:-}" ]]; then EXTRA_ARGS+=(--size "${SIZE}"); fi
if [[ "${PROVIDER}" == "devcloud" ]]; then
  EXTRA_ARGS+=(--in-container rocm)
fi

amd-gpu-lease run \
  --provider "${PROVIDER}" \
  --project "vllm-pr-${PR_NUM}" \
  --task "Verify vLLM PR #${PR_NUM}: ${TEST_TARGET}" \
  --image "${VLLM_IMAGE}" \
  "${EXTRA_ARGS[@]}" \
  --script "${TMP_SCRIPT}" \
  --remote-dir "${REMOTE_DIR}" \
  --artifact-dir "${OUT_DIR}" \
  --expect "${REMOTE_DIR}/out/summary.json" \
  --expect "${REMOTE_DIR}/out/pytest.log:optional" \
  --verify "test -s ${OUT_DIR}/summary.json" \
  --ttl "${TTL_MINUTES}" \
  --json
