#!/usr/bin/env bash
# Master Linux server launcher for IBS-CABC v2.5 (default workers=32).
# All sub-experiments support atomic JSONL checkpointing and auto-resume:
# simply re-run the exact same command after any interruption.
#
# Usage:
#   chmod +x run_all_server32.sh
#   ./run_all_server32.sh --mode dry-run --repo-root /path/to/IBS-CABC-public --out-root /path/to/outputs_v25
#   nohup ./run_all_server32.sh --mode recommended --repo-root /path/to/IBS-CABC-public --out-root /path/to/outputs_v25 > run_v25.log 2>&1 &
#
# Available --mode values:
#   dry-run       : Print exact task counts and estimated hours for all stages (no compute)
#   ablation      : 9,680-run standard ablation study (~4.27h on 32 workers)
#   fixed-ibs     : 2,000-run J100-J1000 main benchmark for IBS-CABC v2.5 only (~15.76h on 32 workers)
#   fixed-all     : 8,000-run J100-J1000 main benchmark for all 4 algorithms at clean 32 workers (~63.05h)
#   dbd-ibs       :   910-run 91-day DBD case study for IBS-CABC v2.5 only (~5.03h on 32 workers)
#   dbd-all       : 3,640-run 91-day DBD case study for all 4 stochastic algorithms (~20.13h on 32 workers)
#   recommended   : ablation + fixed-ibs + dbd-ibs sequentially (~25.06h on 32 workers)
#   full-clean-32 : ablation + fixed-all + dbd-all sequentially (~87.45h, 100% same-hardware workers=32 parity)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORKERS="${WORKERS:-32}"
MODE="dry-run"
REPO_ROOT=""
DATA_ROOT=""
OUT_ROOT="${SCRIPT_DIR}/server32_outputs_v25"
EXTRA_ABLATION_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)        MODE="$2"; shift 2 ;;
    --workers)     WORKERS="$2"; shift 2 ;;
    --python)      PYTHON_BIN="$2"; shift 2 ;;
    --repo-root)   REPO_ROOT="$2"; shift 2 ;;
    --data-root)   DATA_ROOT="$2"; shift 2 ;;
    --out-root)    OUT_ROOT="$2"; shift 2 ;;
    --exclude-v1)  EXTRA_ABLATION_ARGS="${EXTRA_ABLATION_ARGS} --exclude-v1"; shift 1 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

# Strict single-thread-per-worker enforcement (zero BLAS/OMP oversubscription)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0

COMMON_ARGS=(--workers "${WORKERS}")
if [[ -n "${REPO_ROOT}" ]]; then
  COMMON_ARGS+=(--repo-root "${REPO_ROOT}")
fi
if [[ -n "${DATA_ROOT}" ]]; then
  COMMON_ARGS+=(--data-root "${DATA_ROOT}")
fi

echo "=================================================================="
echo " IBS-CABC v2.5 Linux Server Runner"
echo " Mode      : ${MODE}"
echo " Workers   : ${WORKERS} (1 internal thread/worker)"
echo " Python    : $(command -v "${PYTHON_BIN}" || echo "${PYTHON_BIN}")"
echo " ScriptDir : ${SCRIPT_DIR}"
echo " RepoRoot  : ${REPO_ROOT:-<auto-detect>}"
echo " OutRoot   : ${OUT_ROOT}"
echo " Started   : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "=================================================================="

# Quick dependency check
"${PYTHON_BIN}" -c "import numpy, scipy, ortools, matplotlib; print('[env ok] numpy=%s scipy=%s ortools=%s matplotlib=%s' % (numpy.__version__, scipy.__version__, ortools.__version__, matplotlib.__version__))"

mkdir -p "${OUT_ROOT}"

run_ablation() {
  echo -e "\n>>> [STAGE 1] Standard Ablation Campaign (9,680 runs) <<<"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_full_campaign.py" \
    --profile standard \
    "${COMMON_ARGS[@]}" \
    ${EXTRA_ABLATION_ARGS} \
    --out "${OUT_ROOT}/ablation_standard_v25" "$@"
}

run_fixed_ibs() {
  echo -e "\n>>> [STAGE 2] Fixed-Scale J100-J1000 Main Benchmark (IBS-CABC v2.5, 2,000 runs) <<<"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_fixed_v2.py" \
    --algorithms ibscabc \
    "${COMMON_ARGS[@]}" \
    --out "${OUT_ROOT}/fixed_j100_1000_ibs_v25" "$@"
}

run_fixed_all() {
  echo -e "\n>>> [STAGE 2] Fixed-Scale J100-J1000 Main Benchmark (All 4 Algorithms, 8,000 runs) <<<"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_fixed_v2.py" \
    --algorithms all \
    "${COMMON_ARGS[@]}" \
    --out "${OUT_ROOT}/fixed_j100_1000_all4_v25" "$@"
}

run_dbd_ibs() {
  echo -e "\n>>> [STAGE 3] 91-Day Real-World DBD Case Study (IBS-CABC v2.5, 910 runs) <<<"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_dbd_v2.py" \
    --algorithms ibscabc \
    "${COMMON_ARGS[@]}" \
    --out "${OUT_ROOT}/dbd_91days_ibs_v25" "$@"
}

run_dbd_all() {
  echo -e "\n>>> [STAGE 3] 91-Day Real-World DBD Case Study (All 4 Stochastic Algorithms, 3,640 runs) <<<"
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_dbd_v2.py" \
    --algorithms all \
    "${COMMON_ARGS[@]}" \
    --out "${OUT_ROOT}/dbd_91days_all4_v25" "$@"
}

case "${MODE}" in
  dry-run)
    run_ablation --dry-run
    run_fixed_ibs --dry-run
    run_fixed_all --dry-run
    run_dbd_ibs --dry-run
    run_dbd_all --dry-run
    ;;
  ablation)
    run_ablation
    ;;
  fixed-ibs)
    run_fixed_ibs
    ;;
  fixed-all)
    run_fixed_all
    ;;
  dbd-ibs)
    run_dbd_ibs
    ;;
  dbd-all)
    run_dbd_all
    ;;
  recommended)
    run_ablation
    run_fixed_ibs
    run_dbd_ibs
    ;;
  full-clean-32)
    run_ablation
    run_fixed_all
    run_dbd_all
    ;;
  *)
    echo "Invalid --mode: ${MODE}" >&2
    exit 1
    ;;
esac

echo -e "\n=================================================================="
echo " ALL SELECTED STAGES FINISHED: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo " Outputs saved under: ${OUT_ROOT}"
echo "=================================================================="
