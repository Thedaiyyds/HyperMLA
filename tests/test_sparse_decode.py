import pytest
import torch

from tests.upstream import lib, sparse_decode


def hypermla_kernel(p, t):
    import hypermla

    # 1. Extract q
    q = t.q
    # 2. Extract packed kv_cache
    kv_cache = t.kv_scope.get_kvcache_for_flash_mla()
    # 3. Extract indices
    indices = t.kv_scope.indices_in_kvcache
    # 4. Extract softmax_scale
    softmax_scale = t.sm_scale
    # 5. Call HyperMLA and return results
    return hypermla.sparse_decode(
        q,
        kv_cache,
        indices,
        softmax_scale
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize(
    "b,s_q,s_kv,topk,block_size,is_varlen,all_invalid",
    [
        pytest.param(1, 1, 1,    1,   64, False, False, id="basic"),
        pytest.param(1, 1, 64,   15,  64, False, False, id="tile_15"),
        pytest.param(1, 1, 64,   16,  64, False, False, id="tile_16"),
        pytest.param(1, 1, 64,   17,  64, False, False, id="tile_17"),
        pytest.param(1, 1, 128,  33,  64, False, False, id="multi_tile"),
        pytest.param(1, 1, 512,  128, 5,  False, False, id="multi_block"),
        pytest.param(4, 1, 512,  128, 64, False, False, id="multi_batch"),
        pytest.param(2, 3, 512,  128, 64, False, False, id="multi_query"),
        pytest.param(2, 3, 19,   64,  64, False, False, id="partial_invalid"),
        pytest.param(2, 3, 128,  64,  64, False, True,  id="all_invalid"),
        pytest.param(4, 3, 512,  128, 61, True,  False, id="varlen"),
        pytest.param(2, 3, 1024, 512, 64, False, False, id="large_topk"),
    ],
)
def test_fp8_sparse_decode(
    b,
    s_q,
    s_kv,
    topk,
    block_size,
    is_varlen,
    all_invalid,
    seed
):
    p = lib.RawTestParamForDecode(
        b=b,
        h_q=64,
        s_q=s_q,
        h_kv=1,
        s_kv=s_kv,
        is_varlen=is_varlen,
        topk=topk,
        block_size=block_size,
        is_all_indices_invalid=all_invalid,
        enable_attn_sink=False,
        have_topk_length=False,
        seed=seed,
    ).to_test_param()

    assert sparse_decode.check_sparse_decode(
        p,
        hypermla_kernel,
        device="cuda:0",
    )

@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_non_contiguous_kv_cache():

    def kernel(p, t):
        import hypermla

        kv = t.kv_scope.get_kvcache_for_flash_mla()
        kv = kv.view(torch.uint8)

        n, page_size, _, entry_size = kv.shape

        storage = torch.empty(
            (2 * n + 1, 2 * page_size + 1, 1, entry_size + 16),
            dtype=torch.uint8,
            device=kv.device,
        )

        padded_kv = storage[1::2, 1::2, :, :entry_size]
        padded_kv.copy_(kv)

        assert padded_kv.shape == kv.shape
        assert not padded_kv.is_contiguous()
        assert padded_kv.stride(3) == 1
        assert padded_kv.storage_offset() > 0

        return hypermla.sparse_decode(
            t.q,
            padded_kv,
            t.kv_scope.indices_in_kvcache,
            t.sm_scale,
        )

    p = lib.RawTestParamForDecode(
        b=2,
        h_q=64,
        s_q=3,
        h_kv=1,
        s_kv=128,
        is_varlen=False,
        topk=33,
        block_size=5,
        enable_attn_sink=False,
        seed=0,
    ).to_test_param()

    assert sparse_decode.check_sparse_decode(
        p, kernel, device="cuda:0"
    )

@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_non_default_stream():

    def kernel(p, t):
        import hypermla

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            q = t.q.clone()

            out, lse = hypermla.sparse_decode(
                q,
                t.kv_scope.get_kvcache_for_flash_mla(),
                t.kv_scope.indices_in_kvcache,
                t.sm_scale,
            )

            out = out.clone()
            lse = lse.clone()

        stream.synchronize()

        return out, lse

    p = lib.RawTestParamForDecode(
        b=2,
        h_q=64,
        s_q=3,
        h_kv=1,
        s_kv=512,
        is_varlen=False,
        topk=128,
        enable_attn_sink=False,
        seed=0,
    ).to_test_param()

    assert sparse_decode.check_sparse_decode(
        p, kernel, device="cuda:0"
    )

@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
@pytest.mark.parametrize(
    "invalid_case",
    ["q_dtype", "indices_dtype", "kv_stride", "scale"],
)
def test_invalid_input(invalid_case):
    import hypermla

    q = torch.zeros(
        (1, 1, 64, 512),
        dtype=torch.bfloat16,
        device="cuda",
    )

    kv = torch.zeros(
        (1, 1, 1, 528),
        dtype=torch.uint8,
        device="cuda",
    )

    indices = torch.zeros(
        (1, 1, 1),
        dtype=torch.int32,
        device="cuda",
    )

    scale = 512 ** -0.5

    if invalid_case == "q_dtype":
        q = q.float()
        message = "q must be BF16"

    elif invalid_case == "indices_dtype":
        indices = indices.long()
        message = "indices must be int_32"

    elif invalid_case == "kv_stride":
        kv = torch.empty(
            (1, 1, 1, 1056),
            dtype=torch.uint8,
            device="cuda",
        )[..., ::2]
        message = "kv_cache entries must be contiguous"

    else:
        scale = float("inf")
        message = "softmax_scale must be finite"

    with pytest.raises(RuntimeError, match=message):
        hypermla.sparse_decode(q, kv, indices, scale)