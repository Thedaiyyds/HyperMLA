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