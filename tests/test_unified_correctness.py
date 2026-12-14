"""Unified correctness tests for HyperMLA across CPU reference checks,
`sm80_orig`, `native_cuda`, FlashMLA dual-reference validation, boundary cases,
and CUDA Graph compatibility.
"""

from __future__ import annotations

import pytest
import torch

from hypermla.api import (
    SparseMlaInputs,
    check_backend_support,
    from_flashmla_testcase,
    prepare_for_backend,
    run_sparse_mla,
)
from hypermla.reference import ampere_ref
from tests.upstream import kernelkit as kk
from tests.upstream import lib, quant, ref


def _has_sm80_or_newer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


requires_sm80 = pytest.mark.skipif(
    not _has_sm80_or_newer(),
    reason="needs an SM80-or-newer CUDA GPU",
)


def _generate_flashmla(raw: lib.RawTestParamForDecode, device: str):
    p = raw.to_test_param()
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device), torch.inference_mode():
            t = lib.generate_testcase_for_decode(p)
    finally:
        torch.set_default_dtype(default_dtype)
    return p, t


def _make_v41_inputs(
    *,
    tokens: int,
    heads: int,
    swa_k: int,
    cmp_k: int,
    swa_block_size: int = 32,
    cmp_block_size: int = 64,
    empty_row0: bool = False,
    all_invalid: bool = False,
    sink_mode: str = "random",
    inverse_rope: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> SparseMlaInputs:
    torch.manual_seed(seed)
    swa_blocks = max(4, (max(swa_k, 1) * 2 + swa_block_size - 1) // swa_block_size)
    swa_total = swa_blocks * swa_block_size
    swa = torch.zeros(swa_blocks, swa_block_size, 528, dtype=torch.uint8, device=device)
    x = torch.randn(swa_total, 512, device=device) * 2
    x[:, :8] *= 1e-3
    blocks = x.unflatten(-1, (16, 32))
    amax = blocks.abs().amax(-1).clamp_min(1e-30)
    exponent = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn)
    records = torch.cat(
        [values.view(torch.uint8).flatten(-2), (exponent + 127).to(torch.uint8)], -1
    )
    swa.copy_(records.view(swa_blocks, swa_block_size, 528))

    q = torch.randn(tokens, heads, 512, device=device).bfloat16()
    if all_invalid:
        swa_indices = torch.full((tokens, swa_k), -1, dtype=torch.int32, device=device)
    else:
        swa_indices = torch.randint(
            0, swa_total, (tokens, swa_k), dtype=torch.int32, device=device
        )
        if swa_k >= 8:
            swa_indices[:, 3::17] = -1
    swa_lens = torch.full((tokens,), swa_k, dtype=torch.int32, device=device)
    if empty_row0:
        swa_lens[0] = 0

    cmp_cache = None
    cmp_indices = None
    cmp_lens = None
    cos_sin = torch.randn(4096, 64, device=device) if inverse_rope else None
    positions = (
        torch.randint(0, 4096, (tokens,), dtype=torch.int64, device=device)
        if inverse_rope
        else None
    )

    if cmp_k > 0:
        cmp_blocks = max(4, (cmp_k * 2 + cmp_block_size - 1) // cmp_block_size)
        cmp_total = cmp_blocks * cmp_block_size
        cmp_cache = torch.zeros(
            cmp_blocks, cmp_block_size, 288, dtype=torch.uint8, device=device
        )
        latents = torch.randn(cmp_total, 512, device=device).bfloat16()
        idx = torch.arange(cmp_total, device=device)
        rope_tbl = cos_sin if cos_sin is not None else torch.randn(4096, 64, device=device)
        cmp_records = ampere_ref.nvfp4_kv_record(latents, idx % 4096, rope_tbl, 1)
        cmp_cache.copy_(cmp_records.view(cmp_blocks, cmp_block_size, 288))
        if all_invalid:
            cmp_indices = torch.full(
                (tokens, cmp_k), -1, dtype=torch.int32, device=device
            )
        else:
            cmp_indices = torch.randint(
                0, cmp_total, (tokens, cmp_k), dtype=torch.int32, device=device
            )
            if cmp_k >= 8:
                cmp_indices[:, 5::23] = -1
        cmp_lens = torch.full((tokens,), cmp_k, dtype=torch.int32, device=device)
        if empty_row0:
            cmp_lens[0] = 0

    if sink_mode == "none":
        sink = None
    elif sink_mode == "neginf":
        sink = torch.full((heads,), float("-inf"), dtype=torch.float32, device=device)
    elif sink_mode == "posinf":
        sink = torch.full((heads,), float("inf"), dtype=torch.float32, device=device)
    elif sink_mode == "random":
        sink = torch.randn(heads, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"unknown sink_mode: {sink_mode}")

    return SparseMlaInputs(
        q=q,
        swa_cache=swa,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        scale=512**-0.5,
        sink=sink,
        compressed_cache=cmp_cache,
        compressed_indices=cmp_indices,
        compressed_lens=cmp_lens,
        positions=positions,
        cos_sin_cache=cos_sin,
        has_varlen_swa_lens=empty_row0,
    )


# ---------------------------------------------------------------------------
# CPU tests: capability checks, adapter, and dual-reference consistency
# ---------------------------------------------------------------------------


def test_capability_checks_cpu():
    base = _make_v41_inputs(
        tokens=2,
        heads=64,
        swa_k=16,
        cmp_k=0,
        sink_mode="none",
        inverse_rope=False,
        device="cpu",
    )
    ok, _ = check_backend_support("native_cuda", base, verify_values=True)
    assert ok
    ok, _ = check_backend_support("sm80_orig", base, verify_values=True)
    assert ok

    # native_cuda rejects H!=64, FP4, sink, inverse RoPE, splits>1, varlen lens
    h8 = _make_v41_inputs(
        tokens=2, heads=8, swa_k=16, cmp_k=0, sink_mode="none", inverse_rope=False, device="cpu"
    )
    assert not check_backend_support("native_cuda", h8)[0]
    assert check_backend_support("sm80_orig", h8)[0]

    fp4 = _make_v41_inputs(
        tokens=2, heads=64, swa_k=16, cmp_k=16, sink_mode="none", inverse_rope=False, device="cpu"
    )
    assert not check_backend_support("native_cuda", fp4)[0]
    assert check_backend_support("sm80_orig", fp4)[0]

    with_sink = _make_v41_inputs(
        tokens=2, heads=64, swa_k=16, cmp_k=0, sink_mode="random", inverse_rope=False, device="cpu"
    )
    assert not check_backend_support("native_cuda", with_sink)[0]
    assert check_backend_support("sm80_orig", with_sink)[0]

    with_rope = _make_v41_inputs(
        tokens=2, heads=64, swa_k=16, cmp_k=0, sink_mode="none", inverse_rope=True, device="cpu"
    )
    assert not check_backend_support("native_cuda", with_rope)[0]
    assert check_backend_support("sm80_orig", with_rope)[0]

    assert not check_backend_support("native_cuda", base, splits=2)[0]
    assert check_backend_support("sm80_orig", base, splits=2)[0]

    # sm80_orig rejects LSE request and FP8+FP8 dual pool
    assert not check_backend_support("sm80_orig", base, require_lse=True)[0]
    assert check_backend_support("native_cuda", base, require_lse=True)[0]

    p_dual_fp8, t_dual_fp8 = _generate_flashmla(
        lib.RawTestParamForDecode(
            b=1,
            h_q=64,
            s_q=1,
            h_kv=1,
            s_kv=64,
            is_varlen=False,
            topk=16,
            extra_s_k=64,
            extra_topk=16,
            enable_attn_sink=False,
            kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
            extra_kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
            seed=0,
        ),
        device="cpu",
    )
    dual_fp8_inputs = from_flashmla_testcase(p_dual_fp8, t_dual_fp8)
    assert not check_backend_support("sm80_orig", dual_fp8_inputs)[0]


@pytest.mark.parametrize(
    "case_id,extra_topk,have_topk_len,all_invalid,finite_sink",
    [
        ("fp8_only", None, False, False, False),
        ("fp8_fp4_mixed", 32, True, False, False),
        ("fp8_fp4_finite_sink", 32, False, False, True),
        ("fp8_fp4_all_invalid", 32, False, True, False),
    ],
)
def test_dual_reference_consistency_cpu(
    case_id, extra_topk, have_topk_len, all_invalid, finite_sink
):
    """Verify FlashMLA `ref_sparse_attn_decode` and vLLM `ampere_ref.sparse_mla`
    agree mathematically on identical V4.1 quantized inputs."""
    raw = lib.RawTestParamForDecode(
        b=2,
        h_q=64,
        s_q=2,
        h_kv=1,
        s_kv=128,
        is_varlen=True,
        topk=32,
        block_size=16,
        is_all_indices_invalid=all_invalid,
        have_topk_length=have_topk_len,
        enable_attn_sink=False,
        extra_s_k=128 if extra_topk is not None else None,
        extra_topk=extra_topk,
        extra_block_size=16 if extra_topk is not None else None,
        have_extra_topk_length=have_topk_len if extra_topk is not None else False,
        kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
        extra_kvcache_layout=(
            quant.KVCacheLayout.V41_FP4Sparse if extra_topk is not None else None
        ),
        seed=0,
    )
    p, t = _generate_flashmla(raw, device="cpu")
    if finite_sink:
        torch.manual_seed(123)
        t.attn_sink = torch.randn((p.h_q,), dtype=torch.float32)

    out_flashmla, _ = ref.ref_sparse_attn_decode(p, t)
    inputs = prepare_for_backend("sm80_orig", from_flashmla_testcase(p, t))
    assert inputs.sink is not None
    # FlashMLA's `lib.py` intentionally poisons unused KV slots with NaN.
    # `ampere_ref.sparse_mla` maps invalid slots to slot 0 before `einsum(p, k)`,
    # so a NaN at slot 0 produces `0.0 * NaN = NaN` in the PyTorch reference
    # (the actual `sm80_orig` CUDA kernel zeroes `sK` for invalid keys and is
    # tested directly against unsanitized FlashMLA caches on GPU).
    # Zero only unused slot 0 in a copy of the cache when comparing the two
    # PyTorch references on valid keys.
    swa_ref_cache = inputs.swa_cache.clone()
    if t.kv_scope.blocked_k[0, 0].isnan().any():
        swa_ref_cache[0, 0].zero_()
    cmp_ref_cache = (
        inputs.compressed_cache.clone() if inputs.compressed_cache is not None else None
    )
    if cmp_ref_cache is not None and t.extra_kv_scope.blocked_k[0, 0].isnan().any():
        cmp_ref_cache[0, 0].zero_()
    out_ampere = ampere_ref.sparse_mla(
        inputs.q,
        swa_ref_cache,
        inputs.swa_indices,
        inputs.swa_lens,
        cmp_ref_cache,
        inputs.compressed_indices,
        inputs.compressed_lens,
        inputs.sink,
        inputs.scale,
        inputs.positions,
        inputs.cos_sin_cache,
    ).view_as(out_flashmla)

    assert kk.check_is_allclose(
        f"ref_cross_{case_id}",
        out_ampere,
        out_flashmla,
        abs_tol=1e-3,
        rel_tol=2.01 / 128,
        cos_diff_tol=5e-6,
    )


def test_ampere_ref_posinf_sink_edge_case_cpu():
    """Explicitly document the `+inf` sink edge case in upstream `ampere_ref.sparse_mla`:
    `torch.maximum(scores, +inf)` produces `exp(+inf - +inf) = NaN` in `ampere_ref`,
    whereas FlashMLA `ref.py` defines `+inf` sink to yield zero output."""
    inputs = _make_v41_inputs(
        tokens=1,
        heads=8,
        swa_k=8,
        cmp_k=0,
        sink_mode="posinf",
        inverse_rope=False,
        device="cpu",
    )
    assert inputs.sink is not None
    out_ampere = ampere_ref.sparse_mla(
        inputs.q,
        inputs.swa_cache,
        inputs.swa_indices,
        inputs.swa_lens,
        None,
        None,
        None,
        inputs.sink,
        inputs.scale,
        None,
        None,
    )
    assert out_ampere.isnan().all(), (
        "Expected ampere_ref to produce NaN on +inf sink (inf - inf)"
    )


# ---------------------------------------------------------------------------
# GPU tests: boundaries, FlashMLA dual-ref, common-subset parity, CUDA Graph
# ---------------------------------------------------------------------------


@requires_sm80
@pytest.mark.parametrize(
    "tokens,heads,swa_k,cmp_k,swa_blk,cmp_blk,splits,empty_row0,all_invalid,sink_mode,inv_rope",
    [
        pytest.param(2, 8, 1, 0, 1, 64, 1, False, False, "neginf", False, id="chunk_1_blk1"),
        pytest.param(2, 8, 63, 0, 5, 64, 1, False, False, "random", True, id="chunk_63_blk5"),
        pytest.param(2, 8, 64, 0, 32, 64, 1, False, False, "random", True, id="chunk_64_exact"),
        pytest.param(2, 8, 65, 0, 64, 64, 2, False, False, "random", True, id="chunk_65_split2"),
        pytest.param(2, 16, 129, 0, 32, 64, 4, True, False, "random", True, id="chunk_129_split4_empty"),
        pytest.param(2, 8, 64, 64, 16, 16, 1, False, True, "random", True, id="all_invalid_split1"),
        pytest.param(2, 8, 64, 64, 16, 16, 2, False, True, "random", True, id="all_invalid_split2"),
        pytest.param(4, 64, 128, 512, 32, 64, None, False, False, "random", True, id="h64_mixed_auto"),
        pytest.param(2, 128, 128, 256, 32, 64, 4, False, False, "random", True, id="h128_mixed_split4"),
        pytest.param(64, 8, 128, 512, 32, 64, None, False, False, "random", True, id="t64_h8_auto"),
        pytest.param(16, 16, 128, 512, 32, 64, 8, False, False, "neginf", False, id="t16_h16_split8_norope"),
    ],
)
def test_sm80_orig_boundary_matrix_gpu(
    tokens,
    heads,
    swa_k,
    cmp_k,
    swa_blk,
    cmp_blk,
    splits,
    empty_row0,
    all_invalid,
    sink_mode,
    inv_rope,
):
    inputs = prepare_for_backend(
        "sm80_orig",
        _make_v41_inputs(
            tokens=tokens,
            heads=heads,
            swa_k=swa_k,
            cmp_k=cmp_k,
            swa_block_size=swa_blk,
            cmp_block_size=cmp_blk,
            empty_row0=empty_row0,
            all_invalid=all_invalid,
            sink_mode=sink_mode,
            inverse_rope=inv_rope,
            seed=42,
            device="cuda",
        ),
    )
    assert inputs.sink is not None
    want = ampere_ref.sparse_mla(
        inputs.q,
        inputs.swa_cache,
        inputs.swa_indices,
        inputs.swa_lens,
        inputs.compressed_cache,
        inputs.compressed_indices,
        inputs.compressed_lens,
        inputs.sink,
        inputs.scale,
        inputs.positions,
        inputs.cos_sin_cache,
    )
    got = torch.full_like(inputs.q, float("nan"))
    run_sparse_mla("sm80_orig", inputs, out=got, splits=splits)
    torch.cuda.synchronize()
    assert not got.isnan().any()
    if all_invalid:
        assert torch.count_nonzero(got) == 0
    else:
        scale_ref = max(want.float().abs().max().item(), 1e-6)
        assert (got.float() - want.float()).abs().max().item() < 2e-2 * scale_ref


@requires_sm80
@pytest.mark.parametrize("splits", [1, 2])
def test_sm80_orig_posinf_sink_gpu(splits):
    """Verify `sm80_orig` kernel behavior when `sink=+inf` (matches FlashMLA spec:
    output is 0 with no NaNs, because `denominator = sum + exp2(+inf - top) = +inf`)."""
    inputs = prepare_for_backend(
        "sm80_orig",
        _make_v41_inputs(
            tokens=2,
            heads=8,
            swa_k=128,
            cmp_k=0,
            sink_mode="posinf",
            inverse_rope=False,
            device="cuda",
        ),
    )
    got = torch.full_like(inputs.q, float("nan"))
    run_sparse_mla("sm80_orig", inputs, out=got, splits=splits)
    torch.cuda.synchronize()
    assert not got.isnan().any()
    assert torch.count_nonzero(got) == 0


@requires_sm80
@pytest.mark.parametrize(
    "case_id,b,s_q,h_q,s_kv,topk,extra_topk,blk,have_topk_len,enable_sink,all_invalid",
    [
        ("common_fp8_h64_b1", 1, 1, 64, 512, 128, None, 64, False, False, False),
        ("common_fp8_h64_b4_sq3", 4, 3, 64, 512, 128, None, 61, False, False, False),
        ("common_fp8_h64_all_invalid", 2, 2, 64, 128, 64, None, 64, False, False, True),
        ("fp8_h64_varlen_sink", 4, 2, 64, 512, 128, None, 64, True, True, False),
        ("fp8_fp4_h64_mixed", 4, 2, 64, 512, 128, 256, 64, True, True, False),
        ("fp8_fp4_h128_mixed", 2, 3, 128, 512, 128, 256, 32, False, False, False),
        ("fp8_fp4_h128_partial_extra", 2, 2, 128, 512, 128, 100, 64, False, False, False),
    ],
)
def test_flashmla_cross_validation_gpu(
    case_id,
    b,
    s_q,
    h_q,
    s_kv,
    topk,
    extra_topk,
    blk,
    have_topk_len,
    enable_sink,
    all_invalid,
):
    """Cross-validate `sm80_orig` (and `native_cuda` on its supported common subset)
    against FlashMLA `ref_sparse_attn_decode` on identical quantized V4.1 inputs."""
    raw = lib.RawTestParamForDecode(
        b=b,
        h_q=h_q,
        s_q=s_q,
        h_kv=1,
        s_kv=s_kv,
        is_varlen=True,
        topk=topk,
        block_size=blk,
        is_all_indices_invalid=all_invalid,
        have_topk_length=have_topk_len,
        enable_attn_sink=enable_sink,
        extra_s_k=s_kv if extra_topk is not None else None,
        extra_topk=extra_topk,
        extra_block_size=blk if extra_topk is not None else None,
        have_extra_topk_length=have_topk_len if extra_topk is not None else False,
        kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
        extra_kvcache_layout=(
            quant.KVCacheLayout.V41_FP4Sparse if extra_topk is not None else None
        ),
        seed=0,
    )
    p, t = _generate_flashmla(raw, device="cuda:0")
    with torch.device("cuda:0"), torch.inference_mode():
        out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)

    raw_inputs = from_flashmla_testcase(p, t)

    # 1. Verify sm80_orig against FlashMLA reference
    sm80_inputs = prepare_for_backend("sm80_orig", raw_inputs)
    out_sm80 = run_sparse_mla("sm80_orig", sm80_inputs).view_as(out_ref)
    torch.cuda.synchronize()
    assert not out_sm80.isnan().any()
    assert kk.check_is_allclose(
        f"sm80_orig_{case_id}_out",
        out_sm80,
        out_ref,
        abs_tol=1e-3,
        rel_tol=2.01 / 128,
        cos_diff_tol=5e-6,
    )

    # 2. On the common supported subset, also verify native_cuda (out + lse)
    can_native, _ = check_backend_support(
        "native_cuda", raw_inputs, require_lse=True, verify_values=True
    )
    if can_native:
        out_native, lse_native = run_sparse_mla(
            "native_cuda", raw_inputs, return_lse=True
        )
        torch.cuda.synchronize()
        out_native = out_native.view_as(out_ref)
        assert kk.check_is_allclose(
            f"native_cuda_{case_id}_out",
            out_native,
            out_ref,
            abs_tol=1e-3,
            rel_tol=2.01 / 128,
            cos_diff_tol=5e-6,
        )
        assert kk.check_is_allclose(
            f"native_cuda_{case_id}_lse",
            lse_native,
            lse_ref,
            abs_tol=1e-6,
            rel_tol=8.01 / 65536,
        )


@requires_sm80
@pytest.mark.parametrize("splits", [1, 4])
def test_sm80_orig_cudagraph_compatibility_gpu(splits):
    """Verify `sm80_orig` (both single-split and multi-split with internal
    workspace allocation) captures and replays cleanly under CUDA Graph."""
    inputs = prepare_for_backend(
        "sm80_orig",
        _make_v41_inputs(
            tokens=4,
            heads=8,
            swa_k=128,
            cmp_k=512,
            sink_mode="random",
            inverse_rope=True,
            seed=7,
            device="cuda",
        ),
    )
    out_eager = torch.empty_like(inputs.q)
    out_graph = torch.empty_like(inputs.q)

    # Warmup / JIT compile outside CUDA Graph capture
    run_sparse_mla("sm80_orig", inputs, out=out_eager, splits=splits)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_sparse_mla("sm80_orig", inputs, out=out_graph, splits=splits)

    # Mutate Q in place and verify replayed graph matches fresh eager run
    inputs.q.copy_(torch.randn_like(inputs.q))
    g.replay()
    run_sparse_mla("sm80_orig", inputs, out=out_eager, splits=splits)
    torch.cuda.synchronize()

    assert torch.equal(out_graph, out_eager)
