# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Smoke test adapted from vllm/tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_kernels.py
# at commit aa151b40925e42a20c79475660c3d84555687af9.
"""Minimal GPU smoke tests for the frozen upstream SM80 Sparse MLA baseline.

Covers FP8-only, FP8 + FP4, single-split (partial kernel finish path), and
multi-split (partial + merge kernel path) using upstream test inputs and
reference implementation.
"""

import pytest
import torch

from hypermla.backends.sm80_orig import default_splits, sparse_mla
from hypermla.reference import ampere_ref

DEVICE = "cuda"


def _has_sm80_or_newer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


pytestmark = pytest.mark.skipif(
    not _has_sm80_or_newer(),
    reason="needs an SM80-or-newer CUDA GPU",
)


def _paged(blocks: int, block_size: int, record: int, pad: int) -> torch.Tensor:
    """A zeroed uint8 cache `[blocks, block_size, record]` whose pages are
    `pad` bytes longer than their records."""
    raw = torch.zeros(
        blocks, block_size * record + pad, dtype=torch.uint8, device=DEVICE
    )
    return raw[:, : block_size * record].view(blocks, block_size, record)


def _fill_window_cache(cache: torch.Tensor) -> None:
    """Random MXFP8 window records, some values E4M3 subnormals."""
    tokens = cache.shape[0] * cache.shape[1]
    x = torch.randn(tokens, 512, device=DEVICE) * 2
    x[:, :8] *= 1e-3
    blocks = x.unflatten(-1, (16, 32))
    amax = blocks.abs().amax(-1).clamp_min(1e-30)
    exponent = torch.ceil(torch.log2(amax / 448)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn)
    records = torch.cat(
        [values.view(torch.uint8).flatten(-2), (exponent + 127).to(torch.uint8)], -1
    )
    index = torch.arange(tokens, device=DEVICE)
    cache[index // cache.shape[1], index % cache.shape[1]] = records


@pytest.fixture
def cos_sin() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(4096, 64, device=DEVICE)


@pytest.mark.parametrize(
    "tokens,heads,splits,empty,window_only,expect_multi_split",
    [
        pytest.param(4, 8, 1, False, True, False, id="fp8_only_single_split"),
        pytest.param(4, 8, 2, True, True, True, id="fp8_only_multi_split"),
        pytest.param(4, 8, 1, False, False, False, id="fp8_fp4_single_split"),
        pytest.param(4, 8, None, False, False, True, id="fp8_fp4_multi_split_h8_auto"),
        pytest.param(3, 16, None, True, False, True, id="fp8_fp4_multi_split_h16_auto"),
    ],
)
def test_sm80_orig_sparse_mla_smoke(
    cos_sin, tokens, heads, splits, empty, window_only, expect_multi_split
):
    torch.manual_seed(0)
    window, top_k = 128, 512
    swa = _paged(40, 32, 528, 512 - (32 * 528) % 512)
    _fill_window_cache(swa)
    compressed = _paged(20, 64, 288, 64)
    latents = torch.randn(20 * 64, 512, device=DEVICE).bfloat16()
    index = torch.arange(20 * 64, device=DEVICE)
    compressed[index // 64, index % 64] = ampere_ref.nvfp4_kv_record(
        latents, index, cos_sin, 1
    )
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    swa_indices = torch.randint(
        0, 40 * 32, (tokens, window), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        0 if empty else window // 2,
        window + 1,
        (tokens,),
        device=DEVICE,
        dtype=torch.int32,
    )
    compressed_indices = torch.randint(
        0, 20 * 64, (tokens, top_k), device=DEVICE, dtype=torch.int32
    )
    compressed_lens = torch.randint(
        0, top_k + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    if empty:
        swa_lens[0] = 0
        compressed_lens[0] = 0
    compressed_indices[:, 7::50] = -1
    sink = torch.randn(heads, device=DEVICE)
    positions = torch.randint(0, 4096, (tokens,), device=DEVICE)

    max_keys = window if window_only else window + top_k
    chunks = (max_keys + 63) // 64
    head_rows = 8 if heads <= 8 else 16
    head_groups = (heads + head_rows - 1) // head_rows
    eff_splits = (
        default_splits(tokens * head_groups, chunks, head_rows, q.device)
        if splits is None
        else splits
    )
    chunks_per_split = (chunks + eff_splits - 1) // eff_splits
    eff_splits = (chunks + chunks_per_split - 1) // chunks_per_split
    if expect_multi_split:
        assert eff_splits > 1, f"expected multi-split, got eff_splits={eff_splits}"
    else:
        assert eff_splits == 1, f"expected single-split, got eff_splits={eff_splits}"

    args = (
        q,
        swa,
        swa_indices,
        swa_lens,
        None if window_only else compressed,
        None if window_only else compressed_indices,
        None if window_only else compressed_lens,
        sink,
        512**-0.5,
        positions,
        cos_sin,
    )
    want = ampere_ref.sparse_mla(*args)
    got = torch.full_like(q, float("nan"))
    sparse_mla(*args, got, splits=splits)
    assert not got.isnan().any()
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()
