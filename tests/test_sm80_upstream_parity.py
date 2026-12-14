# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from vllm/tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_kernels.py
# at commit aa151b40925e42a20c79475660c3d84555687af9 without vLLM package dependency.
"""Upstream parity tests for the frozen vLLM SM80 Sparse MLA baseline.

Includes:
  - test_bf16x2_decoders (bitwise exact E4M3/E2M1 BF16x2 decoder verification)
  - test_sparse_mla (all 9 upstream V4.1 MXFP8 + NVFP4 cases)
  - test_sparse_mla_v4_records (all 5 upstream V4 584-byte record cases)
"""

import pytest
import torch

from hypermla.backends.sm80_orig import codecs, sparse_mla
from hypermla.reference import ampere_ref as reference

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


@pytest.fixture
def cos_sin() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(4096, 64, device=DEVICE)


def test_bf16x2_decoders():
    """The pair decoders bitwise against the FP32 reference decoders rounded
    to BF16, over every E4M3/E2M1 code and scales down to ones whose products
    are subnormal or zero."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    @cute.kernel
    def kernel(words: Int64, codes: Int64, out: Int64):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        item = Int64(block * 128 + tid)
        word = codecs.load_u32(words + item * 4)
        code = codecs.load_u32(codes + item * 4) & 0xFF
        row = out + item * 24
        ue8m0 = codecs.ue8m0_bf16x2(code)
        e4m3 = codecs.e4m3_bf16x2(code)
        for i in cutlass.range_constexpr(2):
            codecs.store_u32(row + 4 * i, codecs.e4m3x2_bf16(word, i, ue8m0))
        for i in cutlass.range_constexpr(4):
            codecs.store_u32(row + 8 + 4 * i, codecs.e2m1x2_bf16(word, i, e4m3))

    @cute.jit
    def launch(words: Int64, codes: Int64, out: Int64, blocks: Int32):
        kernel(words, codes, out).launch(grid=(blocks, 1, 1), block=[128, 1, 1])

    torch.manual_seed(0)
    # Every byte value at every position of a word; NaN E4M3 codes excluded.
    values = torch.arange(256, device=DEVICE, dtype=torch.int32)
    values = values[(values & 0x7F) != 0x7F]
    words = values[torch.randint(0, values.numel(), (128 * 64, 4), device=DEVICE)]
    words[: values.numel(), 0] = values
    words = words.to(torch.uint8).view(torch.int32).flatten()
    # Codes 0..126: UE8M0 scales 2^-127..2^-1 and positive E4M3 scales (not
    # NaN); most rows use 2^-27..2^-1.
    codes = torch.randint(100, 127, (words.numel(),), device=DEVICE, dtype=torch.int32)
    codes[: values.numel() // 2] = values[: values.numel() // 2]
    out = torch.zeros(words.numel(), 6, dtype=torch.int32, device=DEVICE)
    launch(
        Int64(words.data_ptr()),
        Int64(codes.data_ptr()),
        Int64(out.data_ptr()),
        Int32(words.numel() // 128),
    )
    torch.cuda.synchronize()
    data = words.view(torch.uint8).view(-1, 4)
    want_e4m3 = reference.e4m3_to_f32(data) * reference.ue8m0_to_f32(codes)[:, None]
    nibbles = torch.stack((data & 0xF, data >> 4), dim=-1).flatten(-2)
    want_e2m1 = (
        reference.e2m1_to_f32(nibbles)
        * reference.e4m3_to_f32(codes.to(torch.uint8))[:, None]
    )
    got = out.view(torch.int16).view(-1, 12)
    assert torch.equal(got[:, :4], want_e4m3.bfloat16().view(torch.int16))
    assert torch.equal(got[:, 4:], want_e2m1.bfloat16().view(torch.int16))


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


@pytest.mark.parametrize(
    "tokens,heads,splits,empty,window_only",
    [
        (4, 8, None, False, False),
        (4, 8, 1, False, False),
        (3, 16, None, True, False),
        (70, 8, None, False, False),
        (5, 20, None, False, False),
        (5, 20, 1, False, False),
        (6, 4, 3, False, False),
        (6, 8, None, True, True),
        (40, 8, 1, False, True),
    ],
)
def test_sparse_mla(cos_sin, tokens, heads, splits, empty, window_only):
    torch.manual_seed(0)
    window, top_k = 128, 512
    swa = _paged(40, 32, 528, 512 - (32 * 528) % 512)
    _fill_window_cache(swa)
    compressed = _paged(20, 64, 288, 64)
    latents = torch.randn(20 * 64, 512, device=DEVICE).bfloat16()
    index = torch.arange(20 * 64, device=DEVICE)
    compressed[index // 64, index % 64] = reference.nvfp4_kv_record(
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
    # Unselected entries inside a row's length are -1 and skipped.
    compressed_indices[:, 7::50] = -1
    sink = torch.randn(heads, device=DEVICE)
    positions = torch.randint(0, 4096, (tokens,), device=DEVICE)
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
    want = reference.sparse_mla(*args)
    got = torch.full_like(q, float("nan"))
    sparse_mla(*args, got, splits=splits)
    assert not got.isnan().any()
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()


def _v4_cache(blocks: int, block_size: int) -> torch.Tensor:
    """A V4-record cache of random keys, each 64-dim block at its own power
    of two (so every scale byte matters; some values E4M3 subnormals), its
    pages padded to a multiple of 576 bytes as vLLM allocates them."""
    cache = _paged(blocks, block_size, 584, -(block_size * 584) % 576)
    x = torch.randn(blocks * block_size, 8, 64, device=DEVICE)
    x *= torch.exp2(torch.randint(-3, 4, (len(x), 8, 1), device=DEVICE))
    x = x.flatten(1)
    x[:, :8] *= 1e-3
    reference.store_v4_records(cache, torch.arange(len(x), device=DEVICE), x)
    return cache


@pytest.mark.parametrize(
    "tokens,heads,splits,empty,window_only",
    [
        (6, 8, None, False, False),
        (6, 8, 1, True, False),
        (48, 8, None, False, False),
        (5, 20, None, False, False),
        (6, 8, None, True, True),
    ],
)
def test_sparse_mla_v4_records(tokens, heads, splits, empty, window_only):
    """The V4-record variant without the inverse RoPE, as SM90 runs it."""
    torch.manual_seed(0)
    window, top_k = 128, 512
    swa, compressed = _v4_cache(24, 64), _v4_cache(40, 32)
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    swa_indices = torch.randint(
        0, 24 * 64, (tokens, window), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        window // 2, window + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    compressed_indices = torch.randint(
        0, 40 * 32, (tokens, top_k), device=DEVICE, dtype=torch.int32
    )
    compressed_lens = torch.randint(
        0, top_k + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    if empty:
        swa_lens[0] = 0
        compressed_lens[0] = 0
    compressed_indices[:, 7::50] = -1
    sink = torch.randn(heads, device=DEVICE)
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
        None,
        None,
    )
    want = reference.sparse_mla(*args, v4_records=True)
    got = torch.full_like(q, float("nan"))
    sparse_mla(*args, got, splits=splits, v4_records=True)
    assert not got.isnan().any()
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()
