#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cstdint>
#include "../sparse_decode.h"
namespace hypermla {

// ==================== Kernel Configuration ====================

constexpr int HEAD_DIM = 512;
constexpr int NUM_HEADS = 64;

constexpr int WARP_SIZE = 32;
constexpr int HEADS_PER_CTA = 4;
constexpr int NUM_WARPS = HEADS_PER_CTA;
constexpr int NUM_THREADS = NUM_WARPS * WARP_SIZE;

constexpr int KV_TILE_SIZE = 16;

constexpr int FP8_DATA_BYTES = 512;
constexpr int SCALE_BYTES = 16;
constexpr int KV_ENTRY_BYTES = FP8_DATA_BYTES + SCALE_BYTES;

constexpr int SCALE_GROUP_SIZE = 32;
constexpr int ELEMENTS_PER_LANE = HEAD_DIM / WARP_SIZE;


// ==================== Sparse Decode Kernel ====================

__global__ void sparse_decode_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ indices,

    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,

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
    int64_t indices_stride_k
) {
    // ==================== Thread Mapping ====================

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const int b = blockIdx.z;
    const int s = blockIdx.y;

    const int head_base = blockIdx.x * HEADS_PER_CTA;
    const int h = head_base + warp_id;


    // ==================== Shared Memory ====================

    __shared__ __nv_bfloat16 s_kv[KV_TILE_SIZE][HEAD_DIM];

    __shared__ int32_t s_indices[KV_TILE_SIZE];
    __shared__ bool s_valid[KV_TILE_SIZE];


    // ==================== Registers ====================

    float q_reg[ELEMENTS_PER_LANE];

    float acc[ELEMENTS_PER_LANE] = {};

    float m = -CUDART_INF_F;
    float l = 0.0f;

    // ==================== Load Query ====================

    // TODO:
    // Each warp loads one query head.
    // Each lane loads ELEMENTS_PER_LANE elements.
    const __nv_bfloat16* q_ptr =
        q + b * q_stride_b
        + s * q_stride_s
        + h * q_stride_h;
    const int32_t* indices_ptr =
        indices + b * indices_stride_b
        + s * indices_stride_s;
    #pragma unroll
    for(int i = 0;i < ELEMENTS_PER_LANE;i++){
        q_reg[i] = __bfloat162float(q_ptr[(lane_id + WARP_SIZE * i) * q_stride_d]);
    }

    // ==================== KV Tile Loop ====================

    for (int start = 0; start < topk; start += KV_TILE_SIZE) {

        // 1. Load Sparse Indices
        // TODO
        if (tid < KV_TILE_SIZE) {
            const int pos = start + tid;

            s_indices[tid] = pos < topk
                ? indices_ptr[pos * indices_stride_k]
                : -1;

            s_valid[tid] = (s_indices[tid] >= 0);
        }

        __syncthreads();
        // 2. Sparse Gather + FP8 Dequantization
        // TODO

        #pragma unroll
        for(int i = 0;i < KV_TILE_SIZE;i++){
            int cur_indice = s_indices[i];
            if(s_valid[i]){
                const uint8_t* k_ptr = kv_cache + cur_indice / page_block_size * kv_stride_block + 
                    cur_indice % page_block_size * kv_stride_token;
                const auto* fp8_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(k_ptr);

                const auto* scale_ptr = reinterpret_cast<const __nv_fp8_e8m0*>(k_ptr + FP8_DATA_BYTES);
                for(int j = tid;j < FP8_DATA_BYTES;j += NUM_THREADS){
                    float value = static_cast<float>(fp8_ptr[j]) * static_cast<float>(scale_ptr[j / SCALE_GROUP_SIZE]);
                    s_kv[i][j] = __float2bfloat16_rn(
                        isnan(value) ? 0.0f : value
                    );
                }
            }else{
                for(int j = tid;j < FP8_DATA_BYTES;j += NUM_THREADS){
                    s_kv[i][j] =  __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();


        // 3. Compute QK
        // TODO
        float scores[KV_TILE_SIZE];

        #pragma unroll
        for (int k = 0; k < KV_TILE_SIZE; k++) {
            if (s_valid[k]) {
                float partial_sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < ELEMENTS_PER_LANE; i++) {
                    int d = lane_id + i * WARP_SIZE;

                    partial_sum += q_reg[i] *
                        __bfloat162float(s_kv[k][d]);
                }
                #pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    partial_sum += __shfl_xor_sync(
                        0xffffffff, partial_sum, offset
                    );
                }
                scores[k] = partial_sum * softmax_scale;
            }else{
                scores[k] = -CUDART_INF_F;
            }
        }
        // 4. Online Softmax + PV
        float m_new = m;
        #pragma unroll
        for (int i = 0; i < KV_TILE_SIZE; i++) {
            m_new = fmaxf(m_new, scores[i]);
        }
        if(m_new != -CUDART_INF_F){
            float a = expf(m - m_new);
            l *= a;
            #pragma unroll
            for(int j = 0;j < ELEMENTS_PER_LANE;j++){
                acc[j] *= a;
            }
            #pragma unroll
            for(int i = 0;i < KV_TILE_SIZE;i++){
                float temp = expf(scores[i] - m_new);
                l += temp;
                #pragma unroll
                for(int j = 0;j < ELEMENTS_PER_LANE;j++){
                    int pos = lane_id + j * WARP_SIZE;
                    acc[j] += temp * __bfloat162float(s_kv[i][pos]);
                }
            }
            m = m_new;
        }
        __syncthreads();
    }


    // ==================== Final Normalization & Store Output ====================

    // TODO:
    // out = acc / l
    // lse = m + log(l)
    // Handle all-invalid KV entries.
    __nv_bfloat16* out_ptr = out + ((static_cast<int64_t>(b) * seq_len_q + s) * NUM_HEADS + h) * HEAD_DIM;
    float* lse_ptr = lse + (static_cast<int64_t>(b) * NUM_HEADS + h) * seq_len_q + s;
    if(l != 0){
        #pragma unroll
        for(int i = 0;i < ELEMENTS_PER_LANE;i++){
            int pos = lane_id + i * WARP_SIZE;
            out_ptr[pos] = __float2bfloat16(acc[i] / l);
        }
        if(lane_id == 0){
            *lse_ptr = m + logf(l);
        }
    }else{
        #pragma unroll
        for(int i = 0;i < ELEMENTS_PER_LANE;i++){
            int pos = lane_id + i * WARP_SIZE;
            out_ptr[pos] = __float2bfloat16(0.0f);
        }
        if(lane_id == 0){
            *lse_ptr = CUDART_INF_F;
        }
    }
}


// ==================== CUDA Launcher ====================

// TODO:
// Implement launcher after completing the kernel.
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
) {
    dim3 grid(
        NUM_HEADS / HEADS_PER_CTA,
        seq_len_q,
        batch_size
    );

    dim3 block(NUM_THREADS, 1, 1);

    sparse_decode_kernel<<<grid, block, 0, stream>>>(
        q,
        kv_cache,
        indices,
        out,
        lse,

        batch_size,
        seq_len_q,
        page_block_size,
        topk,
        softmax_scale,

        q_stride_b,
        q_stride_s,
        q_stride_h,
        q_stride_d,

        kv_stride_block,
        kv_stride_token,

        indices_stride_b,
        indices_stride_s,
        indices_stride_k
    );
}

} // namespace hypermla