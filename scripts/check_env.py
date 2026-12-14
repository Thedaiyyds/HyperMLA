"""Environment & hardware health-check script for HyperMLA (local SM120 dev & RTX 4090 SM89 target).

Usage:
  .venv/bin/python scripts/check_env.py [--check-ncu-perm] [--save results/.../env.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

import torch


def _run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return 0, out.strip()
    except FileNotFoundError:
        return 127, "not found"
    except subprocess.CalledProcessError as exc:
        return exc.returncode, (exc.output or "").strip()


def _parse_nvcc_version(text: str) -> tuple[int, int] | None:
    m = re.search(r"release\s+(\d+)\.(\d+)", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HyperMLA environment health check")
    parser.add_argument("--check-ncu-perm", action="store_true", help="Probe NCU counter permission")
    parser.add_argument("--save", type=Path, default=None, help="Save JSON report to path")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    report: dict[str, object] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_has_accelerator_device_index": hasattr(torch, "accelerator")
        and hasattr(torch.accelerator, "device_index"),
        "torch_has_float8_e8m0fnu": hasattr(torch, "float8_e8m0fnu"),
        "vllm_installed": importlib.util.find_spec("vllm") is not None,
    }

    try:
        import cutlass

        report["cutlass_dsl"] = getattr(cutlass, "__version__", "unknown")
    except Exception as exc:
        report["cutlass_dsl"] = f"MISSING ({exc})"

    try:
        import cuda.bindings.driver  # noqa: F401

        report["cuda_bindings"] = "ok"
    except Exception as exc:
        report["cuda_bindings"] = f"MISSING ({exc})"

    rc_nvcc, nvcc_out = _run_cmd(["nvcc", "--version"])
    nvcc_ver = _parse_nvcc_version(nvcc_out) if rc_nvcc == 0 else None
    report["nvcc_version"] = f"{nvcc_ver[0]}.{nvcc_ver[1]}" if nvcc_ver else "unavailable"
    report["nvcc_supports_m1_e8m0"] = bool(nvcc_ver and nvcc_ver >= (12, 8))

    tools = {}
    for t in ("nvidia-smi", "nvcc", "ncu", "nsys", "cuobjdump", "nvdisasm"):
        tools[t] = shutil.which(t)
    report["tools"] = tools

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cc = f"{props.major}.{props.minor}"
        report["gpu"] = {
            "name": props.name,
            "compute_capability": cc,
            "is_target_sm89": (props.major, props.minor) == (8, 9),
            "sm_count": props.multi_processor_count,
            "l2_cache_mib": round(props.L2_cache_size / (1024 * 1024), 2),
            "smem_per_block_optin_bytes": props.shared_memory_per_block_optin,
            "smem_per_sm_bytes": props.shared_memory_per_multiprocessor,
            "total_memory_gib": round(props.total_memory / (1024**3), 2),
        }
    else:
        report["gpu"] = None

    # Check compiled hypermla._C extension architectures
    so_files = list((repo_root / "hypermla").glob("_C*.so"))
    if so_files and tools["cuobjdump"]:
        rc_elf, elf_out = _run_cmd([tools["cuobjdump"], "--list-elf", str(so_files[0])])
        report["native_cuda_ext"] = {
            "path": str(so_files[0]),
            "elfs": elf_out.splitlines() if rc_elf == 0 else [elf_out],
        }
    else:
        report["native_cuda_ext"] = {"path": str(so_files[0]) if so_files else None, "elfs": []}

    if args.check_ncu_perm and tools["ncu"] and torch.cuda.is_available():
        rc_ncu, ncu_out = _run_cmd(
            [
                tools["ncu"],
                "--metrics",
                "gpu__time_duration.sum",
                "--launch-count",
                "1",
                sys.executable,
                "-c",
                "import torch; x = torch.ones(1024, device='cuda'); y = x + 1; torch.cuda.synchronize()",
            ]
        )
        if "ERR_NVGPUCTRPERM" in ncu_out:
            report["ncu_permission"] = "DENIED (ERR_NVGPUCTRPERM - need sudo or NVreg_RestrictProfilingToAdminUsers=0)"
        elif rc_ncu == 0:
            report["ncu_permission"] = "OK"
        else:
            report["ncu_permission"] = f"ERROR (rc={rc_ncu}): {ncu_out.splitlines()[-1] if ncu_out else ''}"

    print(json.dumps(report, indent=2))

    # Human-readable warnings
    warnings: list[str] = []
    gpu = report.get("gpu")
    if not isinstance(gpu, dict):
        warnings.append("No CUDA GPU detected.")
    elif not gpu["is_target_sm89"]:
        warnings.append(
            f"Current GPU is {gpu['name']} (CC {gpu['compute_capability']}), NOT target RTX 4090 (SM89). "
            "Use for functional/tooling verification only; do not treat performance as SM89 baseline."
        )
    if not report["nvcc_supports_m1_e8m0"]:
        warnings.append("nvcc < 12.8 or unavailable: M1 csrc/sm89/sparse_decode.cu (__nv_fp8_e8m0) will fail to compile.")
    ext = report.get("native_cuda_ext", {})
    if isinstance(gpu, dict) and gpu["is_target_sm89"] and isinstance(ext, dict):
        if not any("sm_89" in line for line in ext.get("elfs", [])):
            warnings.append("hypermla._C does not contain sm_89 cubin! Rebuild with TORCH_CUDA_ARCH_LIST=8.9.")

    if warnings:
        print("\n[WARNINGS]", file=sys.stderr)
        for w in warnings:
            print(f"  - {w}", file=sys.stderr)

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved environment report to {args.save}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
