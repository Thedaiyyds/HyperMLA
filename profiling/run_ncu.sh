#!/usr/bin/env bash
# Curated Nsight Compute (NCU) profiling script for HyperMLA Sparse MLA Decode.
# Uses NVTX range filtering (`hypermla_profile/`) so JIT compilation, warmup,
# and L2 flush kernels are excluded from NCU reports.
#
# Usage:
#   bash profiling/run_ncu.sh <out_dir> [--mode summary|full] [--backend sm80_orig] \
#        [--cases fp8_h64_t16_k512,v41_h8_t4_k640,v41_h16_t16_k640,v41_h64_t32_k2176] \
#        [--splits auto] [--flush-l2]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
NCU_BIN="${NCU_BIN:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <out_dir> [--mode summary|full] [--backend sm80_orig] [--cases ...] [--splits auto] [--flush-l2]" >&2
  exit 2
fi

OUT_DIR="$1"
shift

MODE="summary"
BACKEND="sm80_orig"
CASES="fp8_h64_t16_k512,v41_h8_t4_k640,v41_h8_t32_k640,v41_h16_t16_k640,v41_h64_t32_k2176"
SPLITS="auto"
FLUSH_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    --splits) SPLITS="$2"; shift 2 ;;
    --flush-l2) FLUSH_FLAG="--flush-l2"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${OUT_DIR}"

# Curated diagnostic metrics tailored to SparseMlaPartial & SparseMlaMerge:
METRICS=(
  "gpu__time_duration.sum"
  "launch__grid_size"
  "launch__block_size"
  "launch__shared_mem_per_block_allocated"
  "launch__registers_per_thread"
  "launch__occupancy_limit_shared_mem"
  "launch__occupancy_limit_registers"
  "sm__warps_active.avg.pct_of_peak_sustained_active"
  "smsp__warps_eligible.avg.per_cycle_active"
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_fp16.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active"
  "dram__throughput.avg.pct_of_peak_sustained_elapsed"
  "dram__bytes_read.sum"
  "lts__throughput.avg.pct_of_peak_sustained_elapsed"
  "lts__t_sector_hit_rate.pct"
  "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
  "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"
  "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
  "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
  "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
  "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"
  "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
  "smsp__warp_issue_stalled_wait_per_warp_active.pct"
)
METRICS_CSV="$(IFS=,; echo "${METRICS[*]}")"

IFS=',' read -r -a CASE_ARR <<< "${CASES}"

for case_id in "${CASE_ARR[@]}"; do
  tag="${case_id}_${BACKEND}_s${SPLITS}"
  echo "=== [NCU ${MODE}] ${tag} ==="
  TARGET_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/profiling/profile_target.py"
    --backend "${BACKEND}"
    --case "${case_id}"
    --splits "${SPLITS}"
    --warmup 2
    --iters 1
    --nvtx
  )
  if [[ -n "${FLUSH_FLAG}" ]]; then
    TARGET_CMD+=("${FLUSH_FLAG}")
  fi

  if [[ "${MODE}" == "summary" ]]; then
    "${NCU_BIN}" \
      --target-processes all \
      --nvtx --nvtx-include "hypermla_profile/" \
      --metrics "${METRICS_CSV}" \
      --csv \
      --log-file "${OUT_DIR}/${tag}_metrics.csv" \
      "${TARGET_CMD[@]}"
    if grep -q "==ERROR==" "${OUT_DIR}/${tag}_metrics.csv"; then
      echo "[NCU] ERROR detected in ${OUT_DIR}/${tag}_metrics.csv:" >&2
      grep "==ERROR==" "${OUT_DIR}/${tag}_metrics.csv" >&2
      exit 1
    fi
    echo "[NCU] Wrote ${OUT_DIR}/${tag}_metrics.csv"
  elif [[ "${MODE}" == "full" ]]; then
    "${NCU_BIN}" \
      --target-processes all \
      --nvtx --nvtx-include "hypermla_profile/" \
      --set detailed \
      --import-source yes \
      -f -o "${OUT_DIR}/${tag}" \
      "${TARGET_CMD[@]}"
    echo "[NCU] Wrote ${OUT_DIR}/${tag}.ncu-rep"
  else
    echo "Unsupported --mode: ${MODE}" >&2
    exit 2
  fi
done
