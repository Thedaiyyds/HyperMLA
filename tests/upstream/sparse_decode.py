import dataclasses
import random
from typing import Callable, List, Tuple

import torch

from . import kernelkit as kk
from . import lib, quant, ref
from .lib import RawTestParamForDecode as RawTestParam

"""
Generate testcase for unit test
"""

def gen_testcase() -> List[RawTestParam]:
    kk.set_random_seed(0)

    correctness_cases = []
    corner_cases = []
    for have_extra_k in [False, True]:
        for kvcache_layout, extra_kvcache_layout in [
            (quant.KVCacheLayout.V41_FP8Sparse, None),
            (quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),   # fp4 extra_kv_cache
        ]:
            if extra_kvcache_layout is not None and not have_extra_k:
                continue    # The extra layout is meaningless without an extra cache
            for h_q in [64, 128]:
                have_topk_len = random.choice([False, True])
                have_extra_topk_len = random.choice([False, True, True]) if have_extra_k else False
                cur_correctness_cases = [
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                have_topk_length=have_topk_len,
                                enable_attn_sink=random.randint(0, 1) == 1,
                                extra_s_k=extra_s_k,
                                extra_topk=extra_topk,
                                block_size=block_size,
                                extra_block_size=extra_block_size,
                                have_extra_topk_length=have_extra_topk_len,
                                d_qk=512,
                                kvcache_layout=kvcache_layout,
                                extra_kvcache_layout=extra_kvcache_layout,
                                check_correctness=True,
                                num_runs=0)
                    for (s_k, topk, block_size) in [
                        (512, 64, 5),
                        (512, 64, 69),
                        (1024, 576, 2),
                        (1024, 576, 61),
                        (2046, 2048, 1),
                        (2046, 2048, 64),
                        (2046, 2048, 576)
                    ]
                    for (extra_s_k, extra_topk, extra_block_size) in ([
                        (512, 64, 5),
                        (512, 64, 69),
                        (1024, 576, 2),
                        (1024, 576, 123),
                        (2046, 2048, 1),
                        (2046, 2048, 576)
                    ] if have_extra_k else [(None, None, None)])
                    for b in [4, 74, 321]
                    for s_q in [1, 3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])    # With b=74 and no varlen/topk_len/extra_topk_len, no request should be split-kv
                ]
                correctness_cases.extend(cur_correctness_cases)

                cur_corner_cases = [
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                is_all_indices_invalid=is_all_indices_invalid,
                                have_zero_seqlen_k=have_zero_seqlen_k,
                                have_topk_length=have_topk_len,
                                enable_attn_sink=enable_attn_sink,
                                extra_s_k=extra_s_k,
                                extra_topk=extra_topk,
                                block_size=block_size,
                                extra_block_size=extra_block_size,
                                have_extra_topk_length=have_extra_topk_len,
                                d_qk=512,
                                kvcache_layout=kvcache_layout,
                                extra_kvcache_layout=extra_kvcache_layout,
                                check_correctness=True,
                                num_runs=0,
                    )
                    for (s_k, topk, block_size) in [
                        (512, 64, 61),
                        (650, 576, 53),
                    ]
                    for (extra_s_k, extra_topk, extra_block_size) in ([
                        (512, 64, 61),
                        (650, 576, 53),
                    ] if have_extra_k else [(None, None, None)])
                    for b in [1, 74, 321]
                    for s_q in [3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                    for is_all_indices_invalid in [True, False]
                    for have_zero_seqlen_k in [True, False]
                    for enable_attn_sink in [True, False]
                    if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
                ]
                corner_cases.extend(cur_corner_cases)

    # head128 with extra_topk not a multiple of B_TOPK (64): the partial extra block goes through the ceil + mask
    # scheduling of phase1 (h_q == 64 takes the head64 kernel, which requires the multiple)
    partial_extra_block_cases = [
        RawTestParam(4, 128, 3, 1, 512, True, 128,
                    extra_s_k=512, extra_topk=100, block_size=64, extra_block_size=64,
                    d_qk=512,
                    kvcache_layout=kvcache_layout,
                    extra_kvcache_layout=extra_kvcache_layout,
                    check_correctness=True, num_runs=0)
        for kvcache_layout, extra_kvcache_layout in [
            (quant.KVCacheLayout.V41_FP8Sparse, None),
            (quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),
        ]
    ]

    base_and_bszs = [
        (RawTestParam(0, 64, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse), [64, 128, 256, 512]),
        (RawTestParam(0, 128, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse), [64, 128, 256, 512]),
        (RawTestParam(0, 64, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4Sparse), [64, 128, 256, 512]),
        (RawTestParam(0, 128, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4Sparse), [64, 128, 256, 512]),
    ]
    performance_cases = [
        # Production cases
        dataclasses.replace(base, b=b)
        for base, bszs in base_and_bszs
        for b in bszs
    ]
    performance_cases_prefill_as_decode = [
        RawTestParam(1, h_q, 4096, 1, 4096, False, 128, extra_s_k=4096, extra_topk=512, extra_block_size=64, d_qk=512, kvcache_layout=kvcache_layout, extra_kvcache_layout=extra_kvcache_layout)
        for h_q in [64, 128]
        for kvcache_layout, extra_kvcache_layout in [
            (quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP8Sparse),
            (quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4Sparse),
        ]
    ]

    return correctness_cases + corner_cases + partial_extra_block_cases + performance_cases + performance_cases_prefill_as_decode


_counter = kk.Counter()


@torch.inference_mode()
def check_sparse_decode(
    p: lib.TestParam,
    kernel: Callable[[lib.TestParam, lib.TestcaseForDecode], Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device | str = "cuda:0",
) -> bool:
    """Generate one upstream case and compare the supplied kernel's output with the reference."""
    if not p.check_correctness:
        raise ValueError("Expected a case with check_correctness=True")
    if p.seed == -1:
        p = dataclasses.replace(p, seed=_counter.next())

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            t = lib.generate_testcase_for_decode(p)
            if t.q.is_cuda:
                torch.cuda.synchronize(t.q.device)
            # Run the kernel before allocating the reference outputs, as upstream does.
            out_ans, lse_ans = kernel(p, t)
            if t.q.is_cuda:
                torch.cuda.synchronize(t.q.device)
            out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)

            is_out_correct = kk.check_is_allclose("out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=5e-6)
            is_lse_correct = kk.check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01/65536)
            return is_out_correct and is_lse_correct
    finally:
        torch.set_default_dtype(default_dtype)
