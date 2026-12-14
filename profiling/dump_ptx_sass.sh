#!/usr/bin/env bash
# Dump PTX, CUBIN, and SASS for each core `sm80_orig` Sparse MLA variant into
# separate subdirectories (avoiding filename collisions), then summarize
# register/SMEM/spill usage via `cuobjdump --dump-resource-usage` and static
# SASS instruction mix via `cuobjdump --dump-sass`.
#
# Uses `CUTE_DSL_KEEP=ptx,cubin` + `cuobjdump --dump-sass` instead of
# `CUTE_DSL_KEEP=sass` so it works cleanly across CUDA 12.8+ / 13.1+ toolkits
# without requiring nvdisasm >= 13.4.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/results/asm_dump}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
CUOBJDUMP_BIN="${CUOBJDUMP_BIN:-$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)}"

mkdir -p "${OUT_DIR}"

VARIANTS=(fp8_only_h8 fp8_only_h16 fp8_fp4_h8 fp8_fp4_h16 merge)

echo "[dump_ptx_sass] Output directory: ${OUT_DIR}"
echo "[dump_ptx_sass] Python: ${PYTHON_BIN}"
echo "[dump_ptx_sass] cuobjdump: ${CUOBJDUMP_BIN}"

RESOURCE_FILE="${OUT_DIR}/resource_summary.txt"
SASS_FILE="${OUT_DIR}/sass_inst_summary.txt"
: > "${RESOURCE_FILE}"

shopt -s nullglob
for variant in "${VARIANTS[@]}"; do
  vdir="${OUT_DIR}/${variant}"
  mkdir -p "${vdir}"
  rm -f "${vdir}"/*.ptx "${vdir}"/*.cubin "${vdir}"/*.sass
  CUTE_DSL_KEEP="ptx,cubin" \
  CUTE_DSL_DUMP_DIR="${vdir}" \
    "${PYTHON_BIN}" "${REPO_ROOT}/profiling/profile_target.py" --compile-variant "${variant}"

  CUBINS=("${vdir}"/*.cubin)
  echo "=== ${variant} ===" | tee -a "${RESOURCE_FILE}"
  if [[ ${#CUBINS[@]} -eq 0 ]]; then
    echo "WARNING: No .cubin generated for ${variant}" | tee -a "${RESOURCE_FILE}"
    continue
  fi
  for cubin in "${CUBINS[@]}"; do
    "${CUOBJDUMP_BIN}" --dump-resource-usage "${cubin}" | tee -a "${RESOURCE_FILE}"
    sass_out="${cubin%.cubin}.sass"
    "${CUOBJDUMP_BIN}" --dump-sass "${cubin}" > "${sass_out}"
  done
done

"${PYTHON_BIN}" - "${OUT_DIR}" "${SASS_FILE}" <<'PY'
import pathlib, re, sys

out_dir = pathlib.Path(sys.argv[1])
sass_summary = pathlib.Path(sys.argv[2])

patterns = {
    "HMMA": re.compile(r"\bHMMA\b"),
    "LDSM": re.compile(r"\bLDSM\b"),
    "LDG": re.compile(r"\bLDG\b"),
    "LDGSTS": re.compile(r"\bLDGSTS\b"),
    "STS": re.compile(r"\bSTS\b"),
    "LDS": re.compile(r"\bLDS\b"),
    "LDL_STL_SPILL": re.compile(r"\b(LDL|STL)\b"),
    "HMUL2_HFMA2": re.compile(r"\b(HMUL2|HFMA2)\b"),
    "LOP3": re.compile(r"\bLOP3\b"),
    "PRMT": re.compile(r"\bPRMT\b"),
    "MUFU_EX2": re.compile(r"\bMUFU\.EX2\b"),
    "BAR": re.compile(r"\bBAR\b"),
}

lines = ["# SASS Static Instruction Counts (per variant)", ""]
sass_files = sorted(out_dir.glob("*/*.sass"))
if not sass_files:
    lines.append("No .sass files generated.")
else:
    header = "| Variant | TotalInsts | " + " | ".join(patterns.keys()) + " |"
    sep = "| --- | ---: | " + " | ".join(["---:"] * len(patterns)) + " |"
    lines.extend([header, sep])
    for sf in sass_files:
        txt = sf.read_text(errors="ignore")
        inst_lines = [ln for ln in txt.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
        counts = {k: sum(1 for ln in inst_lines if pat.search(ln)) for k, pat in patterns.items()}
        row = f"| {sf.parent.name} | {len(inst_lines)} | " + " | ".join(str(counts[k]) for k in patterns.keys()) + " |"
        lines.append(row)

content = "\n".join(lines) + "\n"
sass_summary.write_text(content)
print(content)
PY

echo "[dump_ptx_sass] Saved resource summary to ${RESOURCE_FILE}"
echo "[dump_ptx_sass] Saved SASS instruction summary to ${SASS_FILE}"
