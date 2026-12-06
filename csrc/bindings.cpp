#include <torch/extension.h>
#include <tuple>
#include <cstdint>
#include <limits>
#include <cmath>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "sparse_decode.h"
namespace hypermla {

// Caller must ensure that each index is either -1
// or a valid physical token index in kv_cache.
std::tuple<torch::Tensor, torch::Tensor> sparse_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& indices,
    double softmax_scale
) {
    // 1. Check device and layout
    TORCH_CHECK(q.is_cuda(),"q is not in GPU");
    TORCH_CHECK(kv_cache.is_cuda(),"kv_cache is not in GPU");
    TORCH_CHECK(indices.is_cuda(),"indices is not in GPU");
    TORCH_CHECK(
        q.device() == kv_cache.device() &&
        q.device() == indices.device(),
        "All tensors must be on the same CUDA device"
    );
    TORCH_CHECK(
        q.layout() == torch::kStrided &&
        kv_cache.layout() == torch::kStrided &&
        indices.layout() == torch::kStrided,
        "All tensors must have strided layout"
    );
    // 2. Check dtype
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16,"q must be BF16");
    auto kv_dtype = kv_cache.scalar_type();
    TORCH_CHECK(
        kv_dtype == torch::kFloat8_e4m3fn ||
        kv_dtype == torch::kInt8 ||
        kv_dtype == torch::kUInt8,
        "kv_cache must be float8_e4m3fn, int8 or uint8"
    );
    TORCH_CHECK(indices.scalar_type() == torch::kInt32,"indices must be int_32");
    // 3. Check tensor dimensions
    TORCH_CHECK(q.dim() == 4,"q must be 4D");
    TORCH_CHECK(kv_cache.dim() == 4,"kv_cache must be 4D");
    TORCH_CHECK(indices.dim() == 3,"indices must be 3D");
    // 4. Check tensor shapes and parameter ranges
    TORCH_CHECK(q.size(0) > 0 && 
        q.size(1) > 0 && 
        q.size(2) == 64 && 
        q.size(3) == 512,
        "q's shape is wrong");
    TORCH_CHECK(kv_cache.size(0) > 0 && 
        kv_cache.size(1) > 0 && 
        kv_cache.size(2) == 1 && 
        kv_cache.size(3) == 528,
        "kv_cache's shape is wrong");
    TORCH_CHECK(
        indices.size(0) == q.size(0) &&
        indices.size(1) == q.size(1) &&
        indices.size(2) > 0,
        "indices shape must match q in batch and query dimensions"
    );
    TORCH_CHECK(
        q.size(0) <= 65535 &&
        q.size(1) <= 65535,
        "Batch size or query length exceeds CUDA grid limits"
    );
    TORCH_CHECK(
        kv_cache.size(1) <= std::numeric_limits<int>::max(),
        "Page block size exceeds int range"
    );

    TORCH_CHECK(
        indices.size(2) <= std::numeric_limits<int>::max() - 15,
        "TopK exceeds supported range"
    );
    TORCH_CHECK(
        std::isfinite(softmax_scale) &&
        std::abs(softmax_scale) <=
            std::numeric_limits<float>::max(),
        "softmax_scale must be finite and within FP32 range"
    );
    // 5. Check tensor strides
    TORCH_CHECK(
        kv_cache.stride(3) == 1,
        "kv_cache entries must be contiguous"
    );
    // 6. Extract kernel parameters
    int batch_size = static_cast<int>(q.size(0));
    int seq_len_q = static_cast<int>(q.size(1));
    int page_block_size = static_cast<int>(kv_cache.size(1));
    int topk = static_cast<int>(indices.size(2));
    
    int64_t q_stride_b = q.stride(0);
    int64_t q_stride_s = q.stride(1);
    int64_t q_stride_h = q.stride(2);
    int64_t q_stride_d = q.stride(3);

    int64_t kv_stride_block = kv_cache.stride(0);
    int64_t kv_stride_token = kv_cache.stride(1);

    int64_t indices_stride_b = indices.stride(0);
    int64_t indices_stride_s = indices.stride(1);
    int64_t indices_stride_k = indices.stride(2);
    // 7. Allocate output tensors
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto out = torch::empty(
        {batch_size, seq_len_q, 64, 512},
        q.options()
    );
    auto lse = torch::empty(
        {batch_size, 64, seq_len_q},
        q.options().dtype(torch::kFloat32)
    );
    // 8. Get data pointers
    const __nv_bfloat16* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<c10::BFloat16>());
    const uint8_t* kv_cache_ptr = reinterpret_cast<const uint8_t*>(kv_cache.data_ptr());
    const int32_t* indices_ptr = indices.data_ptr<int32_t>();
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<c10::BFloat16>());
    float* lse_ptr = lse.data_ptr<float>();
    // 9. Get CUDA stream and CUDA Device Guard
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    // 10. Launch kernel
    launch_sparse_decode(
        q_ptr,
        kv_cache_ptr,
        indices_ptr,
        out_ptr,
        lse_ptr,
        batch_size,
        seq_len_q,
        page_block_size,
        topk,
        static_cast<float>(softmax_scale),
        q_stride_b,
        q_stride_s,
        q_stride_h,
        q_stride_d,
        kv_stride_block,
        kv_stride_token,
        indices_stride_b,
        indices_stride_s,
        indices_stride_k,
        stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // 11. Return results
    return std::make_tuple(out, lse);
}

} // namespace hypermla

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "sparse_decode",
        &hypermla::sparse_decode,
        "FP8 sparse decode attention"
    );
}