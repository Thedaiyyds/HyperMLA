#pragma once

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace hypermla {

void launch_sparse_decode(
    const __nv_bfloat16* q,
    const uint8_t* kv_cache,
    const int32_t* indices,

    __nv_bfloat16* out,
    float* lse,

    int batch_size,
    int seq_len_q,
    int page_block_size,
    int topk,
    float softmax_scale,

    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t q_stride_d,

    int64_t kv_stride_block,
    int64_t kv_stride_token,

    int64_t indices_stride_b,
    int64_t indices_stride_s,
    int64_t indices_stride_k,

    cudaStream_t stream
);

} // namespace hypermla