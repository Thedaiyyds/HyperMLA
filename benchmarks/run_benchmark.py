"""Unified reproducible benchmark runner for HyperMLA Sparse MLA Decode.

Measures and separates:
  - Cold JIT compile time (for `sm80_orig`)
  - Eager end-to-end op latency (Python wrapper + workspace + kernels)
  - CUDA Graph Warm-L2 latency (kernel-only, cached)
  - CUDA Graph Cold-L2 latency (L2 flushed before each replay, outside timed window)
  - Partial vs Merge kernel breakdown when `splits > 1` (`sm80_orig`)

Usage example:
  .venv/bin/python benchmarks/run_benchmark.py \
      --backends native_cuda,sm80_orig \
      --suite quick \
      --modes eager,cudagraph_warm,cudagraph_cold_l2 \
      --out-dir results/m3_sm120_verify
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import datetime as dt
import importlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from benchmarks.workloads import SUITES, WORKLOADS, WorkloadSpec, build_workload_inputs
from hypermla.api import (
    BackendName,
    SparseMlaInputs,
    check_backend_support,
    effective_sm80_splits,
    prepare_for_backend,
    run_sparse_mla,
)

sm80_mod = importlib.import_module("hypermla.backends.sm80_orig.sparse_mla")


@dataclass
class BenchRecord:
    case_id: str
    category: str
    backend: str
    mode: str
    tokens: int
    heads: int
    swa_k: int
    cmp_k: int
    requested_splits: int | None
    effective_splits: int
    chunks: int
    chunks_per_split: int
    head_rows: int
    grid_partial: str
    block_partial: int
    grid_merge: str
    block_merge: int
    smem_bytes: int
    jit_ms: float | None
    median_us: float
    p90_us: float
    partial_median_us: float | None
    merge_median_us: float | None
    effective_kv_gbps: float
    attn_tflops: float


def _git_info() -> dict[str, str | bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": "unknown", "git_dirty": True}


def collect_env_metadata() -> dict[str, object]:
    meta: dict[str, object] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        **_git_info(),
    }
    try:
        import cutlass

        meta["cutlass_dsl"] = getattr(cutlass, "__version__", "unknown")
    except Exception:
        meta["cutlass_dsl"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta.update(
            {
                "gpu_name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "sm_count": props.multi_processor_count,
                "l2_cache_bytes": props.L2_cache_size,
                "smem_per_block_optin": props.shared_memory_per_block_optin,
                "smem_per_sm": props.shared_memory_per_multiprocessor,
                "total_memory_bytes": props.total_memory,
            }
        )
    return meta


def _estimate_sm80_smem_bytes(head_rows: int, v4_records: bool = False) -> int:
    # Matches SparseMlaPartial.Storage field sizes & 1024B/16B alignments.
    def align(offset: int, a: int) -> int:
        return (offset + a - 1) // a * a

    off = 0
    off = align(off, 1024) + head_rows * sm80_mod.DIM * 2  # q (BF16)
    off = align(off, 1024) + sm80_mod.KEYS * sm80_mod.DIM * 2  # k (BF16)
    off = align(off, 1024) + head_rows * sm80_mod.KEYS * 2  # p (BF16)
    off = align(off, 16) + 2 * head_rows * (sm80_mod.KEYS + 4) * 4  # s (FP32)
    off = align(off, 16) + 2 * sm80_mod.KEYS * 8  # record (Int64)
    off += 2 * sm80_mod.KEYS * 4  # kind (Int32)
    off += (2 * sm80_mod.KEYS if v4_records else 1) * 4  # scale_offset
    off += 3 * sm80_mod.HEADS * 4  # row_max, row_sum, factor
    return off


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _time_eager(fn, *, warmup: int, repeat: int, rounds: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        end.synchronize()
        samples_us.append((start.elapsed_time(end) * 1000.0) / repeat)
    return statistics.median(samples_us), _percentile(samples_us, 90.0)


def _time_cudagraph(
    fn,
    *,
    warmup: int,
    repeat: int,
    rounds: int,
    flush_buf: torch.Tensor | None,
) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    if flush_buf is None:
        samples_us: list[float] = []
        for _ in range(rounds):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):
                graph.replay()
            end.record()
            end.synchronize()
            samples_us.append((start.elapsed_time(end) * 1000.0) / repeat)
        return statistics.median(samples_us), _percentile(samples_us, 90.0)

    # Cold-L2: flush L2 before every single replay, outside the timed [start, end] pair.
    total_iters = max(20, min(repeat, 50))
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(total_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(total_iters)]
    for i in range(total_iters):
        flush_buf.zero_()
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    per_iter_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
    return statistics.median(per_iter_us), _percentile(per_iter_us, 90.0)


def _time_sm80_partial_merge_breakdown(
    prepared: SparseMlaInputs,
    out: torch.Tensor,
    *,
    eff_splits: int,
    chunks_per_split: int,
    head_rows: int,
    warmup: int,
    repeat: int,
    rounds: int,
    flush_buf: torch.Tensor | None,
) -> tuple[float, float]:
    """Measure `SparseMlaPartial` and `SparseMlaMerge` separately without altering
    `sm80_orig` kernel logic."""
    assert eff_splits > 1 and prepared.sink is not None
    tokens, heads, _ = prepared.q.shape
    has_cmp = prepared.compressed_cache is not None
    inv_rope = prepared.cos_sin_cache is not None
    device = prepared.q.device.index

    if inv_rope:
        assert prepared.positions is not None and prepared.cos_sin_cache is not None
        pos_ptr = sm80_mod._pointer(sm80_mod.cutlass.Int64, prepared.positions, 8)
        cs_ptr = sm80_mod._pointer(sm80_mod.Float32, prepared.cos_sin_cache, 4)
        cs_stride = prepared.cos_sin_cache.stride(0)
    else:
        pos_ptr = sm80_mod._pointer(sm80_mod.cutlass.Int64, prepared.q, 8)
        cs_ptr = sm80_mod._pointer(sm80_mod.Float32, prepared.q, 4)
        cs_stride = 0

    swa_blk_sz, swa_blk_bytes = sm80_mod._block_bytes(
        prepared.swa_cache, sm80_mod.SWA_RECORD
    )
    cmp_blk_sz, cmp_blk_bytes = 1, 0
    cmp_ptr = cmp_idx_ptr = cmp_len_ptr = cmp_idx_stride = 0
    if has_cmp:
        assert prepared.compressed_cache is not None
        assert prepared.compressed_indices is not None
        assert prepared.compressed_lens is not None
        cmp_blk_sz, cmp_blk_bytes = sm80_mod._block_bytes(
            prepared.compressed_cache, sm80_mod.NVFP4_RECORD
        )
        cmp_ptr = prepared.compressed_cache.data_ptr()
        cmp_idx_ptr = prepared.compressed_indices.data_ptr()
        cmp_len_ptr = prepared.compressed_lens.data_ptr()
        cmp_idx_stride = prepared.compressed_indices.stride(0)

    work = tokens * eff_splits * heads
    part = torch.empty((work, sm80_mod.DIM), dtype=torch.float32, device=prepared.q.device)
    stats = torch.empty((work, 2), dtype=torch.float32, device=prepared.q.device)

    partial_fn = sm80_mod._partial_kernel(device, has_cmp, head_rows, False, inv_rope)
    merge_fn = sm80_mod._merge_kernel(device, inv_rope)

    def run_partial():
        stream = sm80_mod.current_cu_stream()
        partial_fn(
            sm80_mod._pointer(sm80_mod.BFloat16, prepared.q, 16),
            sm80_mod._pointer(sm80_mod.Float32, part, 16),
            sm80_mod._pointer(sm80_mod.Float32, stats, 8),
            sm80_mod._pointer(sm80_mod.Float32, prepared.sink, 4),
            pos_ptr,
            cs_ptr,
            sm80_mod._pointer(sm80_mod.BFloat16, out, 4),
            sm80_mod.Int64(prepared.swa_cache.data_ptr()),
            sm80_mod.Int64(prepared.swa_indices.data_ptr()),
            sm80_mod.Int64(prepared.swa_lens.data_ptr()),
            sm80_mod.Int64(cmp_ptr),
            sm80_mod.Int64(cmp_idx_ptr),
            sm80_mod.Int64(cmp_len_ptr),
            sm80_mod.Int32(tokens),
            sm80_mod.Int32(heads),
            sm80_mod.Int32(prepared.q.stride(0)),
            sm80_mod.Int32(prepared.swa_indices.stride(0)),
            sm80_mod.Int32(cmp_idx_stride),
            sm80_mod.Int32(swa_blk_sz),
            sm80_mod.Int64(swa_blk_bytes),
            sm80_mod.Int32(cmp_blk_sz),
            sm80_mod.Int64(cmp_blk_bytes),
            sm80_mod.Int32(eff_splits),
            sm80_mod.Int32(chunks_per_split),
            sm80_mod.Float32(prepared.scale * sm80_mod.LOG2E),
            sm80_mod.Int32(out.stride(0)),
            sm80_mod.Int32(cs_stride),
            stream,
        )

    def run_merge():
        stream = sm80_mod.current_cu_stream()
        merge_fn(
            sm80_mod._pointer(sm80_mod.Float32, part, 16),
            sm80_mod._pointer(sm80_mod.Float32, stats, 8),
            sm80_mod._pointer(sm80_mod.Float32, prepared.sink, 4),
            pos_ptr,
            cs_ptr,
            sm80_mod._pointer(sm80_mod.BFloat16, out, 8),
            sm80_mod.Int32(tokens),
            sm80_mod.Int32(heads),
            sm80_mod.Int32(eff_splits),
            sm80_mod.Int32(out.stride(0)),
            sm80_mod.Int32(cs_stride),
            stream,
        )

    p_med, _ = _time_cudagraph(
        run_partial, warmup=warmup, repeat=repeat, rounds=rounds, flush_buf=flush_buf
    )
    # In real execution Merge runs immediately after Partial, reading `part`/`stats`
    # freshly produced into L2 (<= 8 MiB under default_splits on SM89). Do not flush
    # L2 before standalone Merge so Partial + Merge matches the real Cold-L2 boundary.
    m_med, _ = _time_cudagraph(
        run_merge, warmup=warmup, repeat=repeat, rounds=rounds, flush_buf=None
    )
    return p_med, m_med


def _format_markdown_table(records: list[BenchRecord], env: dict[str, object]) -> str:
    lines = [
        "# HyperMLA Benchmark Summary",
        "",
        f"- GPU: `{env.get('gpu_name', 'N/A')}` (CC `{env.get('compute_capability', 'N/A')}`, SMs=`{env.get('sm_count', 'N/A')}`, L2=`{env.get('l2_cache_bytes', 0) // (1024 * 1024)} MiB`)",
        f"- PyTorch: `{env.get('torch')}` (CUDA `{env.get('torch_cuda')}`), CUTLASS DSL: `{env.get('cutlass_dsl')}`",
        f"- Git: `{env.get('git_sha')}` (dirty=`{env.get('git_dirty')}`)",
        "- Note: `Eff KV GB/s` is logical effective KV bytes / latency; actual DRAM bandwidth must be read from NCU.",
        "",
        "| Case | Backend | Mode | Splits | Grid(P) | SMEM(B) | JIT(ms) | Med(us) | P90(us) | Partial(us) | Merge(us) | Eff KV GB/s | TFLOPS |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        jit_s = f"{r.jit_ms:.1f}" if r.jit_ms is not None else "-"
        p_s = f"{r.partial_median_us:.2f}" if r.partial_median_us is not None else "-"
        m_s = f"{r.merge_median_us:.2f}" if r.merge_median_us is not None else "-"
        split_s = (
            f"auto({r.effective_splits})"
            if r.requested_splits is None
            else str(r.effective_splits)
        )
        lines.append(
            f"| {r.case_id} | {r.backend} | {r.mode} | {split_s} | "
            f"{r.grid_partial} | {r.smem_bytes} | {jit_s} | {r.median_us:.2f} | "
            f"{r.p90_us:.2f} | {p_s} | {m_s} | {r.effective_kv_gbps:.1f} | {r.attn_tflops:.2f} |"
        )
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HyperMLA unified Sparse MLA benchmark")
    parser.add_argument("--backends", default="native_cuda,sm80_orig")
    parser.add_argument("--suite", default="m3_baseline", choices=sorted(SUITES.keys()))
    parser.add_argument("--cases", default=None, help="Comma-separated case IDs (overrides --suite)")
    parser.add_argument("--modes", default="eager,cudagraph_warm,cudagraph_cold_l2")
    parser.add_argument(
        "--splits",
        default="auto",
        help="Comma-separated splits list (e.g. 'auto' or '1,2,4,8,auto')",
    )
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    backends: list[BackendName] = [b.strip() for b in args.backends.split(",") if b.strip()]  # type: ignore[misc]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    case_ids = (
        [c.strip() for c in args.cases.split(",") if c.strip()]
        if args.cases
        else SUITES[args.suite]
    )
    split_list: list[int | None] = [
        None if s.strip() == "auto" else int(s.strip())
        for s in args.splits.split(",")
        if s.strip()
    ]

    specs = [WORKLOADS[cid] for cid in case_ids]
    env = collect_env_metadata()

    if args.dry_run:
        print(f"[DRY-RUN] GPU={env.get('gpu_name', 'CPU')} cases={len(specs)} backends={backends} modes={modes} splits={split_list}")
        for spec in specs:
            print(
                f"  {spec.case_id:<22} T={spec.tokens:<4} H={spec.heads:<3} "
                f"SWA={spec.swa_k:<4} CMP={spec.cmp_k:<4} "
                f"eff_kv_MB={spec.effective_kv_bytes / 1e6:7.3f} "
                f"GFLOPs={spec.attn_flops / 1e9:7.3f}"
            )
        return 0

    if not torch.cuda.is_available():
        print("CUDA is unavailable; use --dry-run on CPU-only machines.", file=sys.stderr)
        return 1

    l2_bytes = int(env.get("l2_cache_bytes") or 0)
    flush_bytes = max(2 * l2_bytes, 64 * 1024 * 1024)
    flush_buf = (
        torch.empty(flush_bytes // 4, dtype=torch.int32, device="cuda")
        if "cudagraph_cold_l2" in modes
        else None
    )

    records: list[BenchRecord] = []
    seen_jit_keys: set[tuple] = set()

    for spec in specs:
        raw_inputs = build_workload_inputs(spec, device="cuda", seed=0)
        for backend in backends:
            for req_splits in split_list:
                # For native_cuda, avoid repeating identical runs across split sweeps
                if backend == "native_cuda" and req_splits is not None and req_splits != 1:
                    continue
                ok, reason = check_backend_support(backend, raw_inputs, splits=req_splits)
                if not ok:
                    print(f"[SKIP] {spec.case_id} | {backend} | splits={req_splits}: {reason}")
                    continue

                prepared = prepare_for_backend(backend, raw_inputs)
                out = torch.empty_like(prepared.q)

                jit_ms: float | None = None
                if backend == "sm80_orig":
                    eff_splits, chunks, chunks_per_split, head_rows = effective_sm80_splits(
                        prepared, splits=req_splits
                    )
                    head_groups = (spec.heads + head_rows - 1) // head_rows
                    grid_p = f"({eff_splits},{spec.tokens},{head_groups})"
                    block_p = sm80_mod.THREADS
                    grid_m = f"({spec.tokens},{spec.heads},1)" if eff_splits > 1 else "-"
                    block_m = sm80_mod.DIM // 4 if eff_splits > 1 else 0
                    smem_bytes = _estimate_sm80_smem_bytes(head_rows)

                    partial_key = (
                        "partial",
                        prepared.q.device.index,
                        prepared.compressed_cache is not None,
                        head_rows,
                        prepared.cos_sin_cache is not None,
                    )
                    merge_key = (
                        ("merge", prepared.q.device.index, prepared.cos_sin_cache is not None)
                        if eff_splits > 1
                        else None
                    )
                    needs_jit = partial_key not in seen_jit_keys or (
                        merge_key is not None and merge_key not in seen_jit_keys
                    )
                    if needs_jit:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        run_sparse_mla(backend, prepared, out=out, splits=req_splits)
                        torch.cuda.synchronize()
                        jit_ms = (time.perf_counter() - t0) * 1000.0
                        seen_jit_keys.add(partial_key)
                        if merge_key is not None:
                            seen_jit_keys.add(merge_key)
                else:
                    eff_splits, chunks, chunks_per_split, head_rows = 1, (spec.swa_k + 15) // 16, (spec.swa_k + 15) // 16, 4
                    grid_p = f"(16,{spec.seq_len_q},{spec.batch_size or spec.tokens})"
                    block_p = 128
                    grid_m = "-"
                    block_m = 0
                    smem_bytes = 16 * 512 * 2 + 16 * 4 + 16  # s_kv + s_indices + s_valid

                def call_fn():
                    run_sparse_mla(backend, prepared, out=out, splits=req_splits)

                for mode in modes:
                    if mode == "eager":
                        med_us, p90_us = _time_eager(
                            call_fn, warmup=args.warmup, repeat=args.repeat, rounds=args.rounds
                        )
                        p_us = m_us = None
                    elif mode == "cudagraph_warm":
                        med_us, p90_us = _time_cudagraph(
                            call_fn,
                            warmup=args.warmup,
                            repeat=args.repeat,
                            rounds=args.rounds,
                            flush_buf=None,
                        )
                        if backend == "sm80_orig" and eff_splits > 1:
                            p_us, m_us = _time_sm80_partial_merge_breakdown(
                                prepared,
                                out,
                                eff_splits=eff_splits,
                                chunks_per_split=chunks_per_split,
                                head_rows=head_rows,
                                warmup=args.warmup,
                                repeat=args.repeat,
                                rounds=args.rounds,
                                flush_buf=None,
                            )
                        else:
                            p_us = m_us = None
                    elif mode == "cudagraph_cold_l2":
                        med_us, p90_us = _time_cudagraph(
                            call_fn,
                            warmup=args.warmup,
                            repeat=args.repeat,
                            rounds=args.rounds,
                            flush_buf=flush_buf,
                        )
                        if backend == "sm80_orig" and eff_splits > 1:
                            p_us, m_us = _time_sm80_partial_merge_breakdown(
                                prepared,
                                out,
                                eff_splits=eff_splits,
                                chunks_per_split=chunks_per_split,
                                head_rows=head_rows,
                                warmup=args.warmup,
                                repeat=args.repeat,
                                rounds=args.rounds,
                                flush_buf=flush_buf,
                            )
                        else:
                            p_us = m_us = None
                    else:
                        raise ValueError(f"unsupported mode: {mode!r}")

                    lat_s = med_us * 1e-6
                    eff_gbps = spec.effective_kv_bytes / lat_s / 1e9
                    tflops = spec.attn_flops / lat_s / 1e12
                    rec = BenchRecord(
                        case_id=spec.case_id,
                        category=spec.category,
                        backend=backend,
                        mode=mode,
                        tokens=spec.tokens,
                        heads=spec.heads,
                        swa_k=spec.swa_k,
                        cmp_k=spec.cmp_k,
                        requested_splits=req_splits,
                        effective_splits=eff_splits,
                        chunks=chunks,
                        chunks_per_split=chunks_per_split,
                        head_rows=head_rows,
                        grid_partial=grid_p,
                        block_partial=block_p,
                        grid_merge=grid_m,
                        block_merge=block_m,
                        smem_bytes=smem_bytes,
                        jit_ms=jit_ms if mode == modes[0] else None,
                        median_us=med_us,
                        p90_us=p90_us,
                        partial_median_us=p_us,
                        merge_median_us=m_us,
                        effective_kv_gbps=eff_gbps,
                        attn_tflops=tflops,
                    )
                    records.append(rec)

        del raw_inputs
        torch.cuda.empty_cache()

    md = _format_markdown_table(records, env)
    print(md)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n")
        (args.out_dir / "results.json").write_text(
            json.dumps([asdict(r) for r in records], indent=2) + "\n"
        )
        with (args.out_dir / "results.csv").open("w", newline="") as f:
            if records:
                writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
                writer.writeheader()
                for r in records:
                    writer.writerow(asdict(r))
        (args.out_dir / "summary.md").write_text(md)
        print(f"Saved benchmark results to {args.out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
