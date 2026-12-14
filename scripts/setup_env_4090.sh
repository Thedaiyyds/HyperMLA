#!/usr/bin/env bash
# Auditable environment setup script for a rented RTX 4090 (SM89) Linux instance.
# Does NOT overwrite system Python; creates or reuses `.venv` inside the repo.
#
# Usage:
#   bash scripts/setup_env_4090.sh [--skip-pip] [--build-m1]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_PIP=0
BUILD_M1=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-pip) SKIP_PIP=1; shift ;;
    --no-build-m1) BUILD_M1=0; shift ;;
    --build-m1) BUILD_M1=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== [1/5] Hardware & CUDA Toolkit Check ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version || { echo "ERROR: nvcc not found in PATH" >&2; exit 1; }

echo "=== [2/5] Prepare Virtual Environment (.venv) ==="
VENV_DIR="${REPO_ROOT}/.venv"
if [[ ! -d "${VENV_DIR}" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "${VENV_DIR}"
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi
PYTHON_BIN="${VENV_DIR}/bin/python"
echo "Using Python: $(${PYTHON_BIN} --version)"

if [[ "${SKIP_PIP}" -eq 0 ]]; then
  echo "=== [3/5] Install / Verify Dependencies ==="
  # Detect installed torch CUDA major version (12 vs 13) so nvidia-cutlass-dsl extra matches.
  if ! "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
    echo "ERROR: Please install PyTorch >= 2.7 (recommended 2.14+/cu128 or cu130+) into ${VENV_DIR} matching the instance CUDA version, then re-run." >&2
    exit 1
  fi
  TORCH_CU="$("${PYTHON_BIN}" -c "import torch; print((torch.version.cuda or '').split('.')[0])")"
  if [[ "${TORCH_CU}" == "13" ]]; then
    DSL_PKG="nvidia-cutlass-dsl[cu13]==4.8.0"
  else
    DSL_PKG="nvidia-cutlass-dsl[cu12]==4.8.0"
  fi
  echo "Detected torch CUDA major=${TORCH_CU} -> installing ${DSL_PKG}"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${PYTHON_BIN}" "${DSL_PKG}" cuda-bindings pytest numpy ninja setuptools wheel
  else
    "${PYTHON_BIN}" -m pip install "${DSL_PKG}" cuda-bindings pytest numpy ninja setuptools wheel
  fi
else
  echo "=== [3/5] Skipping pip install (--skip-pip) ==="
fi

if [[ "${BUILD_M1}" -eq 1 ]]; then
  echo "=== [4/5] Build M1 Native CUDA Extension (TORCH_CUDA_ARCH_LIST=8.9) ==="
  cd "${REPO_ROOT}"
  if command -v uv >/dev/null 2>&1; then
    TORCH_CUDA_ARCH_LIST="8.9" uv pip install --python "${PYTHON_BIN}" --no-build-isolation --no-deps -e .
  else
    TORCH_CUDA_ARCH_LIST="8.9" "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps -e .
  fi
else
  echo "=== [4/5] Skipping M1 extension build (--no-build-m1) ==="
fi

echo "=== [5/5] Run Environment Health Check ==="
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/check_env.py" --check-ncu-perm
