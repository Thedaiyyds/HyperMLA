import torch
import math


def sparse_decode_ref(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float | None = None,
    extra_kv_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    '''
    参数	Shape	dtype
    q	[B, S_q, H_q, D]	BF16
    kv_cache	[N_blocks, P, 1, D]	BF16
    indices	[B, S_q, topk]	INT32
    extra_kv_cache	[N_extra_blocks, P_extra, 1, D]	BF16
    extra_indices	[B, S_q, extra_topk]	INT32
    topk_length	[B]	INT32
    extra_topk_length	[B]	INT32
    attn_sink	[H_q]	FP32

    符号	含义
    B	    Batch Size
    S_q	    Query Token 数量
    H_q	    Query Head 数量，当前为 64
    D	    Head Dimension，当前为 512
    N_blocks	KV Cache 物理 Block 数量
    P	    Page Block Size
    topk	每个 Query Token 对应的 KV 索引数量
    '''
    # 1. Extract dimensions and check input shapes
    B,S_q,H_q,D = q.shape
    topk = indices.shape[-1]
    assert kv_cache.shape[-2] == 1 and extra_kv_cache.shape[-2] == 1
    
    # 2. Initialize softmax scale
    def process_kv_scope(kv, indices, topk_length):
            # Sparse Gather
            # Generate Invalid Mask
            return gathered_kv, invalid_mask
    # 3. Process SWA KV

    # 4. Process Extra KV (optional)

    # 5. Concatenate KV and Mask

    # 6. Reshape and convert to FP32

    # 7. QK + Scaling

    # 8. Apply Mask

    # 9. LSE + Softmax

    # 10. PV

    # 11. Attention Sink (optional)

    # 12. Handle all-invalid KV cases

    # 13. Restore output shapes and dtypes

    return output, lse