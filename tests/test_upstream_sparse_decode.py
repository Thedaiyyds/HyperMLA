import pytest
import torch

from tests.upstream import lib, quant, ref, sparse_decode


@pytest.fixture(params=[
    'cpu',
    pytest.param('cuda:0', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')),
])
def device(request):
    return request.param


@pytest.mark.parametrize(
    ('layout', 'value', 'data_bytes', 'scale_byte', 'row_bytes'),
    [
        (quant.KVCacheLayout.V41_FP8Sparse, 1.0, [0x78, 0xF8], 119, 528),
        (quant.KVCacheLayout.V41_FP4Sparse, 3.0, [0xF7], 0x30, 288),
    ],
)
def test_upstream_quantization(device, layout, value, data_bytes, scale_byte, row_bytes):
    kv = torch.tensor([value, -value], dtype=torch.bfloat16, device=device).repeat(256).view(1, 1, 1, 512)
    packed = quant.quantize_k_cache(kv, layout)
    assert packed.shape == (1, 1, 1, row_bytes)
    row = packed.view(torch.uint8).flatten()
    assert row[:len(data_bytes)].tolist() == data_bytes
    assert row[-1].item() == scale_byte
    torch.testing.assert_close(quant.dequantize_k_cache(packed, layout), kv, rtol=0, atol=0)


@pytest.mark.parametrize('case', ['fp8', 'mixed', 'all_invalid'])
def test_upstream_decode_data_and_reference(device, case):
    cases = sparse_decode.gen_testcase()
    if case == 'fp8':
        raw = cases[0]
    elif case == 'mixed':
        raw = next(p for p in cases if p.extra_topk == 100 and p.extra_kvcache_layout == quant.KVCacheLayout.V41_FP4Sparse)
    else:
        raw = next(p for p in cases if p.b == 1 and p.is_all_indices_invalid and p.extra_topk is None)
    p = raw.to_test_param()
    p.seed = 0

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device), torch.inference_mode():
            t = lib.generate_testcase_for_decode(p)
            out, lse = ref.ref_sparse_attn_decode(p, t)
    finally:
        torch.set_default_dtype(default_dtype)

    assert t.q.dtype == torch.bfloat16 and not t.q.is_contiguous()
    assert t.kv_scope.cache_seqlens.device == t.q.device
    assert t.kv_scope.get_kvcache_for_flash_mla().shape[-1] == 528
    assert t.kv_scope.indices_in_kvcache.dtype == torch.int32
    if case == 'mixed':
        assert t.extra_kv_scope.get_kvcache_for_flash_mla().shape[-1] == 288
    assert out.shape == (raw.b, raw.s_q, raw.h_q, raw.d_v)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert lse.shape == (raw.b, raw.h_q, raw.s_q)
    assert lse.dtype == torch.float32 and not torch.isnan(lse).any()
    if case == 'all_invalid':
        assert torch.count_nonzero(out) == 0 and torch.isposinf(lse).all()
    else:
        assert torch.isfinite(lse).any()


@pytest.mark.parametrize('corrupt', [None, 'out', 'lse'])
def test_decode_checker_with_python_outputs(device, corrupt):
    p = lib.RawTestParamForDecode(1, 64, 1, 1, 1, False, 1, enable_attn_sink=False).to_test_param()
    default_dtype = torch.get_default_dtype()

    def python_output(p, t):
        out, lse = ref.ref_sparse_attn_decode(p, t)
        if corrupt == 'out':
            out = out + 1
        if corrupt == 'lse':
            lse = lse + 1
        return out, lse

    assert sparse_decode.check_sparse_decode(p, python_output, device=device) == (corrupt is None)
    assert torch.get_default_dtype() == default_dtype
