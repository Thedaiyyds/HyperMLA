"""Standardized Sparse MLA decode benchmark and profiling workloads.

Shared by `benchmarks/run_benchmark.py` and `profiling/profile_target.py` so
benchmark numbers and NCU profiling use identical deterministic inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hypermla.api import SparseMlaInputs
from hypermla.backends.sm80_orig.sparse_mla import DIM, NVFP4_RECORD, SWA_RECORD
from hypermla.reference import ampere_ref


@dataclass(frozen=True)
class WorkloadSpec:
    case_id: str
    category: str
    tokens: int
    heads: int
    swa_k: int
    cmp_k: int
    swa_block_size: int = 32
    cmp_block_size: int = 64
    use_sink: bool = True
    use_inverse_rope: bool = True
    batch_size: int | None = None
    seq_len_q: int = 1
    notes: str = ""

    @property
    def total_k(self) -> int:
        return self.swa_k + self.cmp_k

    @property
    def effective_kv_bytes(self) -> int:
        """Logical effective KV record bytes read by all tokens (NOT actual DRAM traffic)."""
        return self.tokens * (self.swa_k * SWA_RECORD + self.cmp_k * NVFP4_RECORD)

    @property
    def attn_flops(self) -> int:
        """Useful QK + PV multiply-add FLOPs (2 * 2 * T * H * K * D)."""
        return 4 * self.tokens * self.heads * self.total_k * DIM


WORKLOAD_LIST: list[WorkloadSpec] = [
    # --- A. Common subset: native_cuda vs sm80_orig (H=64, FP8-only, no sink/RoPE) ---
    WorkloadSpec(
        case_id="fp8_h64_t1_k512",
        category="common_fp8",
        tokens=1,
        heads=64,
        swa_k=512,
        cmp_k=0,
        swa_block_size=64,
        use_sink=False,
        use_inverse_rope=False,
        batch_size=1,
        seq_len_q=1,
        notes="Low-concurrency FP8-only common subset (native_cuda vs sm80_orig)",
    ),
    WorkloadSpec(
        case_id="fp8_h64_t16_k512",
        category="common_fp8",
        tokens=16,
        heads=64,
        swa_k=512,
        cmp_k=0,
        swa_block_size=64,
        use_sink=False,
        use_inverse_rope=False,
        batch_size=16,
        seq_len_q=1,
        notes="Mid-concurrency FP8-only common subset & MXFP8 decode isolation",
    ),
    WorkloadSpec(
        case_id="fp8_h64_t64_k2048",
        category="common_fp8",
        tokens=64,
        heads=64,
        swa_k=2048,
        cmp_k=0,
        swa_block_size=64,
        use_sink=False,
        use_inverse_rope=False,
        batch_size=64,
        seq_len_q=1,
        notes="High-concurrency long-TopK FP8-only common subset",
    ),
    # --- B. DeepSeek-V4.1 TP8 decode (H=8, head_rows=8, SWA=128 + CMP=512) ---
    # Includes T=16, 32, 64, 128 to expose default_splits heuristic behavior across SM counts.
    WorkloadSpec(
        case_id="v41_h8_t1_k640",
        category="v41_tp8",
        tokens=1,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 single-token decode (chunks=10)",
    ),
    WorkloadSpec(
        case_id="v41_h8_t4_k640",
        category="v41_tp8",
        tokens=4,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 MTP-4 / small batch (chunks=10)",
    ),
    WorkloadSpec(
        case_id="v41_h8_t16_k640",
        category="v41_tp8",
        tokens=16,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 T=16 (exposes resident CTA estimate in default_splits)",
    ),
    WorkloadSpec(
        case_id="v41_h8_t32_k640",
        category="v41_tp8",
        tokens=32,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 T=32 (exposes resident CTA estimate in default_splits)",
    ),
    WorkloadSpec(
        case_id="v41_h8_t64_k640",
        category="v41_tp8",
        tokens=64,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 T=64 (exposes split=2 vs split=4 transition on SM89)",
    ),
    WorkloadSpec(
        case_id="v41_h8_t128_k640",
        category="v41_tp8",
        tokens=128,
        heads=8,
        swa_k=128,
        cmp_k=512,
        notes="TP8 T=128 (exposes split=1 vs split=2 transition on SM89)",
    ),
    # --- C. DeepSeek-V4.1 TP4 / Single-GPU decode (H=16, 64; head_rows=16) ---
    WorkloadSpec(
        case_id="v41_h16_t1_k640",
        category="v41_h16_h64",
        tokens=1,
        heads=16,
        swa_k=128,
        cmp_k=512,
        notes="TP4 single-token decode (head_rows=16, ~92.2 KB SMEM)",
    ),
    WorkloadSpec(
        case_id="v41_h16_t16_k640",
        category="v41_h16_h64",
        tokens=16,
        heads=16,
        swa_k=128,
        cmp_k=512,
        notes="TP4 mid-batch decode (head_rows=16)",
    ),
    WorkloadSpec(
        case_id="v41_h16_t64_k640",
        category="v41_h16_h64",
        tokens=64,
        heads=16,
        swa_k=128,
        cmp_k=512,
        notes="TP4 wide-batch decode (head_rows=16)",
    ),
    WorkloadSpec(
        case_id="v41_h64_t4_k640",
        category="v41_h16_h64",
        tokens=4,
        heads=64,
        swa_k=128,
        cmp_k=512,
        notes="H=64 (4 head groups) small-batch V4.1 decode",
    ),
    WorkloadSpec(
        case_id="v41_h64_t32_k2176",
        category="v41_h16_h64",
        tokens=32,
        heads=64,
        swa_k=128,
        cmp_k=2048,
        notes="Long NVFP4 compressed KV (2048) amplifying FP4 gather & decode",
    ),
]

WORKLOADS: dict[str, WorkloadSpec] = {w.case_id: w for w in WORKLOAD_LIST}

SUITES: dict[str, list[str]] = {
    "m3_baseline": [w.case_id for w in WORKLOAD_LIST],
    "quick": [
        "fp8_h64_t16_k512",
        "v41_h8_t4_k640",
        "v41_h16_t16_k640",
        "v41_h64_t32_k2176",
    ],
    "split_sweep": [
        "v41_h8_t16_k640",
        "v41_h8_t32_k640",
        "v41_h8_t64_k640",
        "v41_h8_t128_k640",
        "v41_h16_t16_k640",
    ],
    "profile_core": [
        "fp8_h64_t16_k512",
        "v41_h8_t4_k640",
        "v41_h8_t32_k640",
        "v41_h16_t16_k640",
        "v41_h64_t32_k2176",
    ],
}


def build_workload_inputs(
    spec: WorkloadSpec,
    *,
    device: str = "cuda",
    seed: int = 0,
) -> SparseMlaInputs:
    """Construct deterministic V4.1 quantized inputs for `spec` outside timing."""
    torch.manual_seed(seed)

    # Size KV pools realistically without exceeding 16 GB consumer GPUs.
    swa_target = max(2048, min(65536, spec.tokens * max(spec.swa_k, 1) * 2))
    swa_blocks = (swa_target + spec.swa_block_size - 1) // spec.swa_block_size
    swa_total = swa_blocks * spec.swa_block_size
    swa_cache = torch.empty(
        (swa_blocks, spec.swa_block_size, SWA_RECORD), dtype=torch.uint8, device=device
    )
    # Fill MXFP8 records cleanly in chunks to avoid peak FP32 memory spikes.
    chunk_tokens = 4096
    for s0 in range(0, swa_total, chunk_tokens):
        s1 = min(s0 + chunk_tokens, swa_total)
        n = s1 - s0
        x = torch.randn(n, DIM, device=device)
        blocks = x.unflatten(-1, (16, 32))
        amax = blocks.abs().amax(-1).clamp_min(1e-30)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
        vals = (blocks / torch.exp2(exp)[..., None]).to(torch.float8_e4m3fn)
        rec = torch.cat([vals.view(torch.uint8).flatten(-2), (exp + 127).to(torch.uint8)], -1)
        swa_cache.view(swa_total, SWA_RECORD)[s0:s1] = rec

    q = torch.randn((spec.tokens, spec.heads, DIM), dtype=torch.bfloat16, device=device)
    swa_indices = torch.randint(
        0, swa_total, (spec.tokens, spec.swa_k), dtype=torch.int32, device=device
    )
    swa_lens = torch.full(
        (spec.tokens,), spec.swa_k, dtype=torch.int32, device=device
    )

    cos_sin = torch.randn((4096, 64), dtype=torch.float32, device=device) if spec.use_inverse_rope else None
    positions = (
        torch.randint(0, 4096, (spec.tokens,), dtype=torch.int64, device=device)
        if spec.use_inverse_rope
        else None
    )

    cmp_cache = None
    cmp_indices = None
    cmp_lens = None
    if spec.cmp_k > 0:
        cmp_target = max(2048, min(131072, spec.tokens * spec.cmp_k * 2))
        cmp_blocks = (cmp_target + spec.cmp_block_size - 1) // spec.cmp_block_size
        cmp_total = cmp_blocks * spec.cmp_block_size
        cmp_cache = torch.empty(
            (cmp_blocks, spec.cmp_block_size, NVFP4_RECORD),
            dtype=torch.uint8,
            device=device,
        )
        rope_tbl = (
            cos_sin
            if cos_sin is not None
            else torch.randn((4096, 64), dtype=torch.float32, device=device)
        )
        for s0 in range(0, cmp_total, chunk_tokens):
            s1 = min(s0 + chunk_tokens, cmp_total)
            lat = torch.randn((s1 - s0, DIM), dtype=torch.bfloat16, device=device)
            pos = torch.arange(s0, s1, device=device) % 4096
            cmp_cache.view(cmp_total, NVFP4_RECORD)[s0:s1] = ampere_ref.nvfp4_kv_record(
                lat, pos, rope_tbl, 1
            )
        cmp_indices = torch.randint(
            0, cmp_total, (spec.tokens, spec.cmp_k), dtype=torch.int32, device=device
        )
        cmp_lens = torch.full(
            (spec.tokens,), spec.cmp_k, dtype=torch.int32, device=device
        )

    sink = (
        torch.randn((spec.heads,), dtype=torch.float32, device=device)
        if spec.use_sink
        else None
    )

    return SparseMlaInputs(
        q=q,
        swa_cache=swa_cache,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        scale=DIM**-0.5,
        sink=sink,
        compressed_cache=cmp_cache,
        compressed_indices=cmp_indices,
        compressed_lens=cmp_lens,
        positions=positions,
        cos_sin_cache=cos_sin,
        has_varlen_swa_lens=False,
        batch_size=spec.batch_size if spec.batch_size is not None else spec.tokens,
        seq_len_q=spec.seq_len_q,
    )
