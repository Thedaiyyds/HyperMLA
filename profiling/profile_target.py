"""Single-workload target runner for Nsight Compute (NCU) and PTX/CUBIN/SASS dumps.

Reuses `benchmarks/workloads.py` so NCU profiling matches benchmark inputs exactly.
Use `--nvtx` with `ncu --nvtx --nvtx-include "hypermla_profile/"` to profile only
steady-state kernel launches (excluding JIT compilation, warmup, and L2 flush).
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from benchmarks.workloads import SUITES, WORKLOADS, build_workload_inputs
from hypermla.api import (
    BackendName,
    check_backend_support,
    effective_sm80_splits,
    prepare_for_backend,
    run_sparse_mla,
)

sm80_mod = importlib.import_module("hypermla.backends.sm80_orig.sparse_mla")


_COMPILE_VARIANTS = {
    "fp8_only_h8": ("partial", False, 8, False, True),
    "fp8_only_h16": ("partial", False, 16, False, True),
    "fp8_fp4_h8": ("partial", True, 8, False, True),
    "fp8_fp4_h16": ("partial", True, 16, False, True),
    "merge": ("merge", False, 0, False, True),
}


def _compile_sm80_variant(variant: str) -> None:
    """Trigger CuTe DSL compilation of one or all core `sm80_orig` variants."""
    dev_idx = torch.cuda.current_device()
    targets = list(_COMPILE_VARIANTS.keys()) if variant == "all" else [variant]
    for name in targets:
        kind, has_cmp, head_rows, v4_records, inv_rope = _COMPILE_VARIANTS[name]
        if kind == "partial":
            print(
                f"[compile] {name}: SparseMlaPartial(has_cmp={has_cmp}, head_rows={head_rows}, inv_rope={inv_rope})"
            )
            sm80_mod._partial_kernel(dev_idx, has_cmp, head_rows, v4_records, inv_rope)
        else:
            print(f"[compile] {name}: SparseMlaMerge(inv_rope={inv_rope})")
            sm80_mod._merge_kernel(dev_idx, inv_rope)
    torch.cuda.synchronize()


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HyperMLA profiling target runner")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument(
        "--compile-variant",
        default=None,
        choices=["all", *sorted(_COMPILE_VARIANTS.keys())],
        help="Compile one or all core sm80_orig variants and exit (for PTX/CUBIN dumps)",
    )
    parser.add_argument("--backend", default="sm80_orig", choices=["sm80_orig", "native_cuda"])
    parser.add_argument("--case", default="v41_h64_t32_k2176")
    parser.add_argument("--splits", default="auto", help="'auto' or positive integer")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--flush-l2", action="store_true")
    args = parser.parse_args(argv)

    if args.list_cases:
        print("Suites:", {k: len(v) for k, v in SUITES.items()})
        for cid, spec in WORKLOADS.items():
            print(f"  {cid:<22} T={spec.tokens:<4} H={spec.heads:<3} SWA={spec.swa_k:<4} CMP={spec.cmp_k:<4} | {spec.notes}")
        return 0

    if not torch.cuda.is_available():
        print("CUDA unavailable.", file=sys.stderr)
        return 1

    if args.compile_variant is not None:
        _compile_sm80_variant(args.compile_variant)
        return 0

    if args.case not in WORKLOADS:
        print(f"Unknown case {args.case!r}. Use --list-cases.", file=sys.stderr)
        return 2

    spec = WORKLOADS[args.case]
    backend: BackendName = args.backend  # type: ignore[assignment]
    req_splits = None if args.splits == "auto" else int(args.splits)

    raw_inputs = build_workload_inputs(spec, device="cuda", seed=0)
    ok, reason = check_backend_support(backend, raw_inputs, splits=req_splits)
    if not ok:
        print(f"Unsupported combination ({backend}, {spec.case_id}, splits={req_splits}): {reason}", file=sys.stderr)
        return 3

    inputs = prepare_for_backend(backend, raw_inputs)
    out = torch.empty_like(inputs.q)

    if backend == "sm80_orig":
        eff_splits, chunks, cps, head_rows = effective_sm80_splits(inputs, splits=req_splits)
        print(
            f"[target] backend={backend} case={spec.case_id} T={spec.tokens} H={spec.heads} "
            f"SWA={spec.swa_k} CMP={spec.cmp_k} splits={eff_splits} (chunks={chunks}, cps={cps}, head_rows={head_rows})"
        )
    else:
        print(
            f"[target] backend={backend} case={spec.case_id} T={spec.tokens} H={spec.heads} SWA={spec.swa_k}"
        )

    flush_buf = None
    if args.flush_l2:
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        flush_buf = torch.empty(max(2 * l2, 64 * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")

    for _ in range(args.warmup):
        run_sparse_mla(backend, inputs, out=out, splits=req_splits)
    torch.cuda.synchronize()

    for _ in range(args.iters):
        if flush_buf is not None:
            flush_buf.zero_()
            torch.cuda.synchronize()
        if args.nvtx:
            torch.cuda.nvtx.range_push("hypermla_profile")
        run_sparse_mla(backend, inputs, out=out, splits=req_splits)
        if args.nvtx:
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
