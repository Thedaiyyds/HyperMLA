"""Minimal unified Sparse MLA invocation interface, capability checks, and
FlashMLA testcase adapter.

This module intentionally avoids heavy registries or abstract class hierarchies:
it provides a thin, explicit contract for testing and fair benchmarking across
`native_cuda` (M1) and `sm80_orig` (frozen vLLM SM80 baseline).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Literal

import torch

from hypermla.backends.sm80_orig import default_splits as _sm80_default_splits
from hypermla.backends.sm80_orig import sparse_mla as _sm80_sparse_mla
from hypermla.backends.sm80_orig.sparse_mla import (
    DIM,
    HEADS,
    KEYS,
    NVFP4_RECORD,
    SWA_RECORD,
)
from hypermla.interface import sparse_decode as _native_sparse_decode

BackendName = Literal["native_cuda", "sm80_orig"]


@dataclass(frozen=True)
class BackendCapabilities:
    name: BackendName
    supports_fp8_swa: bool
    supports_fp4_compressed: bool
    supports_fp8_dual_pool: bool
    supports_attn_sink: bool
    supports_inverse_rope: bool
    supports_varlen_lens: bool
    supports_arbitrary_heads: bool
    supported_heads: tuple[int, ...] | None  # None means any positive head count
    supports_splits: bool
    returns_lse: bool


BACKEND_CAPABILITIES: dict[BackendName, BackendCapabilities] = {
    "native_cuda": BackendCapabilities(
        name="native_cuda",
        supports_fp8_swa=True,
        supports_fp4_compressed=False,
        supports_fp8_dual_pool=False,
        supports_attn_sink=False,
        supports_inverse_rope=False,
        supports_varlen_lens=False,
        supports_arbitrary_heads=False,
        supported_heads=(64,),
        supports_splits=False,
        returns_lse=True,
    ),
    "sm80_orig": BackendCapabilities(
        name="sm80_orig",
        supports_fp8_swa=True,
        supports_fp4_compressed=True,
        supports_fp8_dual_pool=False,
        supports_attn_sink=True,
        supports_inverse_rope=True,
        supports_varlen_lens=True,
        supports_arbitrary_heads=True,
        supported_heads=None,
        supports_splits=True,
        returns_lse=False,
    ),
}


@dataclass
class SparseMlaInputs:
    """Unified 3D Sparse MLA decode inputs aligned with the DeepSeek-V4.1 contract.

    Shapes:
      - q: [T, H, 512], bfloat16
      - swa_cache: [num_blocks, block_size, 528], uint8 (MXFP8 records)
      - swa_indices: [T, W_swa], int32 (physical slots, <0 invalid)
      - swa_lens: [T], int32 (valid prefix length per row in swa_indices)
      - compressed_cache: optional [num_blocks, block_size, 288], uint8 (NVFP4 records)
      - compressed_indices: optional [T, W_cmp], int32
      - compressed_lens: optional [T], int32
      - sink: optional [H], float32 (None means no attention sink)
      - positions: optional [T], int64
      - cos_sin_cache: optional [max_pos, 64], float32
    """

    q: torch.Tensor
    swa_cache: torch.Tensor
    swa_indices: torch.Tensor
    swa_lens: torch.Tensor
    scale: float
    sink: torch.Tensor | None = None
    compressed_cache: torch.Tensor | None = None
    compressed_indices: torch.Tensor | None = None
    compressed_lens: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    cos_sin_cache: torch.Tensor | None = None
    # Explicit metadata for capability checks without forcing GPU->CPU syncs.
    has_varlen_swa_lens: bool = False
    extra_cache_record_bytes: int | None = None
    batch_size: int | None = None
    seq_len_q: int | None = None

    @property
    def tokens(self) -> int:
        return int(self.q.shape[0])

    @property
    def heads(self) -> int:
        return int(self.q.shape[1])

    @property
    def max_keys(self) -> int:
        total = int(self.swa_indices.shape[1])
        if self.compressed_indices is not None:
            total += int(self.compressed_indices.shape[1])
        return total


def check_backend_support(
    backend: BackendName,
    inputs: SparseMlaInputs,
    *,
    splits: int | None = None,
    require_lse: bool = False,
    verify_values: bool = False,
) -> tuple[bool, str]:
    """Check whether `backend` supports `inputs` and requested options.

    Returns `(is_supported, reason)`. When `verify_values=True` (intended for
    tests, not timed loops), also inspects tensor values (e.g., `swa_lens`).
    """
    if backend not in BACKEND_CAPABILITIES:
        return False, f"unknown backend: {backend!r}"
    cap = BACKEND_CAPABILITIES[backend]

    if inputs.q.ndim != 3 or inputs.q.shape[2] != DIM:
        return False, f"q must have shape [T, H, {DIM}], got {tuple(inputs.q.shape)}"
    if inputs.swa_cache.ndim != 3 or inputs.swa_cache.shape[2] != SWA_RECORD:
        return (
            False,
            f"swa_cache must have shape [N, B, {SWA_RECORD}], got {tuple(inputs.swa_cache.shape)}",
        )
    if (inputs.positions is None) != (inputs.cos_sin_cache is None):
        return False, "positions and cos_sin_cache must both be None or both provided"

    cmp_present = [
        inputs.compressed_cache is not None,
        inputs.compressed_indices is not None,
        inputs.compressed_lens is not None,
    ]
    if any(cmp_present) and not all(cmp_present):
        return (
            False,
            "compressed_cache, compressed_indices and compressed_lens must be provided together",
        )

    if require_lse and not cap.returns_lse:
        return False, f"{backend} does not return lse"

    if inputs.extra_cache_record_bytes is not None:
        if (
            inputs.extra_cache_record_bytes == SWA_RECORD
            and not cap.supports_fp8_dual_pool
        ):
            return (
                False,
                f"{backend} does not support a second 528-byte FP8 KV cache pool",
            )
        if inputs.extra_cache_record_bytes not in (SWA_RECORD, NVFP4_RECORD):
            return (
                False,
                f"unsupported extra cache record size: {inputs.extra_cache_record_bytes}",
            )

    if inputs.compressed_cache is not None:
        if not cap.supports_fp4_compressed:
            return False, f"{backend} does not support NVFP4 compressed KV cache"
        if (
            inputs.compressed_cache.ndim != 3
            or inputs.compressed_cache.shape[2] != NVFP4_RECORD
        ):
            return (
                False,
                f"compressed_cache must have shape [N, B, {NVFP4_RECORD}], "
                f"got {tuple(inputs.compressed_cache.shape)}",
            )

    if cap.supported_heads is not None and inputs.heads not in cap.supported_heads:
        return (
            False,
            f"{backend} only supports heads in {cap.supported_heads}, got {inputs.heads}",
        )

    if inputs.sink is not None and not cap.supports_attn_sink:
        if not verify_values or not torch.isneginf(inputs.sink).all().item():
            return False, f"{backend} does not support attention sink"

    if inputs.cos_sin_cache is not None and not cap.supports_inverse_rope:
        return False, f"{backend} does not support inverse RoPE"

    if splits is not None and splits != 1 and not cap.supports_splits:
        return False, f"{backend} does not support split-K (splits={splits})"

    if not cap.supports_varlen_lens:
        if inputs.has_varlen_swa_lens:
            return False, f"{backend} does not support variable swa_lens / topk_length"
        if verify_values and not torch.all(
            inputs.swa_lens == inputs.swa_indices.shape[1]
        ).item():
            return (
                False,
                f"{backend} requires swa_lens == swa_indices.shape[1] for all rows",
            )

    if inputs.max_keys == 0:
        return False, f"{backend} requires max_keys >= 1 (use lens=0 for empty rows)"

    if backend == "native_cuda" and inputs.swa_indices.shape[1] == 0:
        return False, "native_cuda requires swa_indices.shape[1] >= 1"

    return True, "ok"


def prepare_for_backend(
    backend: BackendName,
    inputs: SparseMlaInputs,
) -> SparseMlaInputs:
    """Prepare layout/default tensors for `backend` outside timed regions.

    - For `sm80_orig`: ensures contiguous `q` / `swa_indices` / `compressed_indices`
      and materializes a `-inf` sink tensor when `inputs.sink is None`.
    - For `native_cuda`: keeps inputs minimal without altering values.
    """
    if backend == "sm80_orig":
        q = inputs.q
        if (
            q.stride(2) != 1
            or q.stride(1) != DIM
            or q.stride(0) % 8 != 0
            or q.data_ptr() % 16 != 0
        ):
            q = q.contiguous()
        swa_indices = (
            inputs.swa_indices
            if inputs.swa_indices.stride(1) == 1
            else inputs.swa_indices.contiguous()
        )
        swa_lens = inputs.swa_lens.contiguous()
        swa_cache = inputs.swa_cache.view(torch.uint8)
        if swa_cache.stride(2) != 1 or swa_cache.stride(1) != SWA_RECORD:
            swa_cache = swa_cache.contiguous()

        cmp_cache = inputs.compressed_cache
        cmp_indices = inputs.compressed_indices
        cmp_lens = inputs.compressed_lens
        if cmp_cache is not None:
            cmp_cache = cmp_cache.view(torch.uint8)
            if cmp_cache.stride(2) != 1 or cmp_cache.stride(1) != NVFP4_RECORD:
                cmp_cache = cmp_cache.contiguous()
            assert cmp_indices is not None and cmp_lens is not None
            if cmp_indices.stride(1) != 1:
                cmp_indices = cmp_indices.contiguous()
            cmp_lens = cmp_lens.contiguous()

        sink = inputs.sink
        if sink is None:
            sink = torch.full(
                (inputs.heads,),
                float("-inf"),
                dtype=torch.float32,
                device=q.device,
            )
        else:
            sink = sink.contiguous()

        positions = inputs.positions.contiguous() if inputs.positions is not None else None
        cos_sin = inputs.cos_sin_cache
        if cos_sin is not None and cos_sin.stride(1) != 1:
            cos_sin = cos_sin.contiguous()

        return replace(
            inputs,
            q=q,
            swa_cache=swa_cache,
            swa_indices=swa_indices,
            swa_lens=swa_lens,
            sink=sink,
            compressed_cache=cmp_cache,
            compressed_indices=cmp_indices,
            compressed_lens=cmp_lens,
            positions=positions,
            cos_sin_cache=cos_sin,
        )

    return inputs


def effective_sm80_splits(
    inputs: SparseMlaInputs,
    splits: int | None = None,
) -> tuple[int, int, int, int]:
    """Compute `(effective_splits, chunks, chunks_per_split, head_rows)` using
    the exact normalization logic of `sm80_orig.sparse_mla`."""
    chunks = (inputs.max_keys + KEYS - 1) // KEYS
    head_rows = 8 if inputs.heads <= 8 else HEADS
    head_groups = (inputs.heads + head_rows - 1) // head_rows
    if splits is None:
        splits = _sm80_default_splits(
            inputs.tokens * head_groups, chunks, head_rows, inputs.q.device
        )
    chunks_per_split = (chunks + splits - 1) // splits
    eff_splits = (chunks + chunks_per_split - 1) // chunks_per_split
    return eff_splits, chunks, chunks_per_split, head_rows


def run_sparse_mla(
    backend: BackendName,
    inputs: SparseMlaInputs,
    *,
    out: torch.Tensor | None = None,
    splits: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute Sparse MLA decode on `backend`.

    - Returns `out` (`[T, H, 512]` BF16) when `return_lse=False`.
    - Returns `(out, lse)` when `return_lse=True` (only supported by `native_cuda`).
    """
    ok, reason = check_backend_support(
        backend, inputs, splits=splits, require_lse=return_lse
    )
    if not ok:
        raise NotImplementedError(reason)

    if backend == "sm80_orig":
        prepared = inputs
        if prepared.sink is None:
            prepared = prepare_for_backend("sm80_orig", inputs)
        assert prepared.sink is not None
        if out is None:
            out = torch.empty_like(prepared.q)
        _sm80_sparse_mla(
            prepared.q,
            prepared.swa_cache,
            prepared.swa_indices,
            prepared.swa_lens,
            prepared.compressed_cache,
            prepared.compressed_indices,
            prepared.compressed_lens,
            prepared.sink,
            prepared.scale,
            prepared.positions,
            prepared.cos_sin_cache,
            out,
            splits=splits,
        )
        return out

    if backend == "native_cuda":
        b = inputs.batch_size if inputs.batch_size is not None else inputs.tokens
        s_q = inputs.seq_len_q if inputs.seq_len_q is not None else 1
        if b * s_q != inputs.tokens:
            b, s_q = inputs.tokens, 1
        q_4d = inputs.q.reshape(b, s_q, inputs.heads, DIM)
        kv_4d = inputs.swa_cache.unsqueeze(2)
        idx_3d = inputs.swa_indices.reshape(b, s_q, inputs.swa_indices.shape[1])
        out_4d, lse = _native_sparse_decode(q_4d, kv_4d, idx_3d, inputs.scale)
        out_3d = out_4d.reshape(inputs.tokens, inputs.heads, DIM)
        if out is not None:
            out.copy_(out_3d)
            out_3d = out
        if return_lse:
            return out_3d, lse
        return out_3d

    raise ValueError(f"unknown backend: {backend!r}")


def from_flashmla_testcase(
    p,
    t,
    *,
    contiguous: bool = True,
) -> SparseMlaInputs:
    """Adapt a FlashMLA `(TestParam, TestcaseForDecode)` to `SparseMlaInputs`.

    Preserves exact V4.1 MXFP8 (528B) and NVFP4 (288B) quantized bytes and
    physical indices without modifying mathematical semantics.
    """
    b = p.decode.b
    s_q = p.s_q
    h_q = p.h_q
    tokens = b * s_q

    q = t.q.contiguous().view(tokens, h_q, p.d_qk) if contiguous else t.q.reshape(tokens, h_q, p.d_qk)

    swa_raw = t.kv_scope.get_kvcache_for_flash_mla()
    swa_cache = swa_raw.view(torch.uint8).squeeze(2)
    swa_idx_raw = t.kv_scope.indices_in_kvcache
    swa_topk = int(swa_idx_raw.shape[-1])
    swa_indices = (
        swa_idx_raw.contiguous().view(tokens, swa_topk)
        if contiguous
        else swa_idx_raw.reshape(tokens, swa_topk)
    )
    if t.kv_scope.topk_length is None:
        swa_lens = torch.full((tokens,), swa_topk, dtype=torch.int32, device=q.device)
        has_varlen_swa_lens = False
    else:
        swa_lens = t.kv_scope.topk_length.repeat_interleave(s_q).contiguous()
        has_varlen_swa_lens = True

    cmp_cache = None
    cmp_indices = None
    cmp_lens = None
    extra_record_bytes = None
    if t.extra_kv_scope is not None:
        extra_raw = t.extra_kv_scope.get_kvcache_for_flash_mla()
        extra_record_bytes = int(extra_raw.shape[-1])
        if extra_record_bytes == NVFP4_RECORD:
            cmp_cache = extra_raw.view(torch.uint8).squeeze(2)
            cmp_idx_raw = t.extra_kv_scope.indices_in_kvcache
            cmp_topk = int(cmp_idx_raw.shape[-1])
            cmp_indices = (
                cmp_idx_raw.contiguous().view(tokens, cmp_topk)
                if contiguous
                else cmp_idx_raw.reshape(tokens, cmp_topk)
            )
            if t.extra_kv_scope.topk_length is None:
                cmp_lens = torch.full(
                    (tokens,), cmp_topk, dtype=torch.int32, device=q.device
                )
            else:
                cmp_lens = (
                    t.extra_kv_scope.topk_length.repeat_interleave(s_q).contiguous()
                )

    sink = t.attn_sink.contiguous() if t.attn_sink is not None else None

    return SparseMlaInputs(
        q=q,
        swa_cache=swa_cache,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        scale=float(t.sm_scale) if t.sm_scale is not None else 1.0 / math.sqrt(DIM),
        sink=sink,
        compressed_cache=cmp_cache,
        compressed_indices=cmp_indices,
        compressed_lens=cmp_lens,
        positions=None,
        cos_sin_cache=None,
        has_varlen_swa_lens=has_varlen_swa_lens,
        extra_cache_record_bytes=extra_record_bytes,
        batch_size=b,
        seq_len_q=s_q,
    )
