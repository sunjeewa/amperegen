#include "kernels/muse_glimmer_vision.cuh"
#include "runtime/cuda_utils.cuh"

#include <cmath>
#include <stdexcept>

namespace amperegen {

namespace {

__device__ __forceinline__ float fp8_e4m3_to_f32_vis(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7) << 31;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 0) {
        if (man == 0) return __uint_as_float(sign);
        return __uint_as_float(sign | 0x3F800000u) * ((float)man * (1.0f / 512.0f));
    }
    if (exp == 15 && man == 7) return 0.0f;
    uint32_t f32_exp = (exp + 120u) << 23;
    uint32_t f32_man = man << 20;
    return __uint_as_float(sign | f32_exp | f32_man);
}

__device__ __forceinline__ float e8m0_to_f32_vis(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u)   return 5.877471754111438e-39f; // 2^-127
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float e2m1_nibble_to_f32_vis(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

__device__ __forceinline__ float warp_sum_vis(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    return v;
}

// ============================================================================
// 1. MXFP8 (group=32, E8M0 scale_inv) -> BF16 dequantization
//    Each thread processes one 32-element MXFP8 group (8x uint32 loads -> 4x uint4 BF16 stores).
// ============================================================================
__global__ void muse_vis_dequant_mxfp8_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_e8m0,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K32
) {
    const size_t total_groups = (size_t)N * (size_t)K32;
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const float sc = e8m0_to_f32_vis(scale_e8m0[gid]);
    const uint4* src = reinterpret_cast<const uint4*>(w_fp8 + gid * 32);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + gid * 32);

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint4 v = src[half];
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = ws[i];
            float f0 = fp8_e4m3_to_f32_vis((uint8_t)(w & 0xFFu)) * sc;
            float f1 = fp8_e4m3_to_f32_vis((uint8_t)((w >> 8) & 0xFFu)) * sc;
            float f2 = fp8_e4m3_to_f32_vis((uint8_t)((w >> 16) & 0xFFu)) * sc;
            float f3 = fp8_e4m3_to_f32_vis((uint8_t)((w >> 24) & 0xFFu)) * sc;
            dst2[half * 8 + i * 2 + 0] = __floats2bfloat162_rn(f0, f1);
            dst2[half * 8 + i * 2 + 1] = __floats2bfloat162_rn(f2, f3);
        }
    }
}

// ============================================================================
// 2. Row-major ModelOpt NVFP4 (group=16, F8_E4M3 scale, scalar scale2) -> BF16
//    Each thread processes one 16-element NVFP4 group (8 bytes -> 16 BF16).
// ============================================================================
__global__ void muse_vis_dequant_nvfp4_bf16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale_fp8,
    float scale2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K16
) {
    const size_t total_groups = (size_t)N * (size_t)K16;
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    const float sc = fp8_e4m3_to_f32_vis(w_scale_fp8[gid]) * scale2;
    const uint2 b = *reinterpret_cast<const uint2*>(w_u8 + gid * 8);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + gid * 16);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t by0 = (b.x >> (i * 8)) & 0xFFu;
        const uint32_t by1 = (b.y >> (i * 8)) & 0xFFu;
        float f0 = e2m1_nibble_to_f32_vis(by0 & 0xFu) * sc;
        float f1 = e2m1_nibble_to_f32_vis(by0 >> 4)   * sc;
        float f2 = e2m1_nibble_to_f32_vis(by1 & 0xFu) * sc;
        float f3 = e2m1_nibble_to_f32_vis(by1 >> 4)   * sc;
        dst2[i]     = __floats2bfloat162_rn(f0, f1);
        dst2[4 + i] = __floats2bfloat162_rn(f2, f3);
    }
}

// ============================================================================
// 3. Vectorized Row Gather (window_index / reverse_index)
// ============================================================================
__global__ void muse_vis_gather_rows_kernel(
    const uint4* __restrict__ src,
    const int32_t* __restrict__ indices,
    uint4* __restrict__ dst,
    int N,
    int D_vec8
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int s = indices[n];
    const uint4* sp = src + (size_t)s * D_vec8;
    uint4* dp = dst + (size_t)n * D_vec8;
    for (int i = threadIdx.x; i < D_vec8; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

// ============================================================================
// 4. Fused Pixel Shuffle Downsample (merge_size=2):
//    dst[o, c * 4 + s] = src[shuffle_index[o * 4 + s], c]
//    Grid: (num_out_tokens), Block: 256
// ============================================================================
__global__ void muse_vis_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ shuffle_index,
    __nv_bfloat16* __restrict__ dst,
    int num_out_tokens,
    int D
) {
    int o = blockIdx.x;
    if (o >= num_out_tokens) return;
    int idx0 = shuffle_index[(size_t)o * 4 + 0];
    int idx1 = shuffle_index[(size_t)o * 4 + 1];
    int idx2 = shuffle_index[(size_t)o * 4 + 2];
    int idx3 = shuffle_index[(size_t)o * 4 + 3];

    const __nv_bfloat16* p0 = src + (size_t)idx0 * D;
    const __nv_bfloat16* p1 = src + (size_t)idx1 * D;
    const __nv_bfloat16* p2 = src + (size_t)idx2 * D;
    const __nv_bfloat16* p3 = src + (size_t)idx3 * D;
    uint2* out4 = reinterpret_cast<uint2*>(dst + (size_t)o * (4 * D));

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        __nv_bfloat162 lo(p0[c], p1[c]);
        __nv_bfloat162 hi(p2[c], p3[c]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&lo);
        packed.y = *reinterpret_cast<const uint32_t*>(&hi);
        out4[c] = packed;
    }
}

// ============================================================================
// 5. In-Place Weightless RMSNorm (perception_emb_norm)
//    Grid: (N), Block: 256
// ============================================================================
__global__ void muse_vis_weightless_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ x,
    int N,
    int D,
    float eps
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __nv_bfloat16* row = x + (size_t)n * D;
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(row[d]);
        sum_sq += v * v;
    }
    __shared__ float s_red[8];
    __shared__ float s_inv_rms;
    float ws = warp_sum_vis(sum_sq);
    if (lane == 0) s_red[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) s_inv_rms = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv = s_inv_rms;
    for (int d = tid; d < D; d += 256) {
        row[d] = __float2bfloat16(__bfloat162float(row[d]) * inv);
    }
}

// ============================================================================
// 6. Scatter Visual Embeddings [K, H] into Text Residual [total_T, H]
//    Grid: (K), Block: 256
// ============================================================================
__global__ void muse_vis_scatter_embeds_kernel(
    const uint4* __restrict__ vis_embeds,
    const int32_t* __restrict__ tok_indices,
    uint4* __restrict__ residual,
    int K,
    int H_vec8
) {
    int k = blockIdx.x;
    if (k >= K) return;
    int tok = tok_indices[k];
    if (tok < 0) return;
    const uint4* src = vis_embeds + (size_t)k * H_vec8;
    uint4* dst = residual + (size_t)tok * H_vec8;
    for (int i = threadIdx.x; i < H_vec8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

} // namespace

void launch_muse_vis_dequant_mxfp8_bf16(
    const uint8_t* w_fp8,
    const uint8_t* scale_e8m0,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return;
    if ((K % 32) != 0) throw std::runtime_error("launch_muse_vis_dequant_mxfp8_bf16: K must be multiple of 32");
    int K32 = K / 32;
    size_t total_groups = (size_t)N * (size_t)K32;
    int blocks = (int)((total_groups + 255) / 256);
    muse_vis_dequant_mxfp8_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w_fp8, scale_e8m0, out_bf16, N, K32);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_vis_dequant_nvfp4_bf16(
    const uint8_t* w_u8,
    const uint8_t* w_scale_fp8,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0) return;
    if ((K % 16) != 0) throw std::runtime_error("launch_muse_vis_dequant_nvfp4_bf16: K must be multiple of 16");
    int K16 = K / 16;
    size_t total_groups = (size_t)N * (size_t)K16;
    int blocks = (int)((total_groups + 255) / 256);
    muse_vis_dequant_nvfp4_bf16_kernel<<<blocks, 256, 0, stream>>>(
        w_u8, w_scale_fp8, scale2, out_bf16, N, K16);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_vis_gather_rows(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int N,
    int D,
    cudaStream_t stream
) {
    if (N <= 0 || D <= 0) return;
    if ((D % 8) != 0) throw std::runtime_error("launch_muse_vis_gather_rows: D must be multiple of 8");
    muse_vis_gather_rows_kernel<<<N, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src),
        indices,
        reinterpret_cast<uint4*>(dst),
        N, D >> 3);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_vis_pixel_shuffle(
    const __nv_bfloat16* src,
    const int32_t* shuffle_index,
    __nv_bfloat16* dst,
    int num_out_tokens,
    int D,
    cudaStream_t stream
) {
    if (num_out_tokens <= 0 || D <= 0) return;
    muse_vis_pixel_shuffle_kernel<<<num_out_tokens, 256, 0, stream>>>(
        src, shuffle_index, dst, num_out_tokens, D);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_vis_weightless_rmsnorm(
    __nv_bfloat16* x,
    int N,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (N <= 0 || D <= 0) return;
    muse_vis_weightless_rmsnorm_kernel<<<N, 256, 0, stream>>>(x, N, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_vis_scatter_embeds(
    const __nv_bfloat16* vis_embeds,
    const int32_t* tok_indices,
    __nv_bfloat16* residual,
    int K,
    int H,
    cudaStream_t stream
) {
    if (K <= 0 || H <= 0) return;
    if ((H % 8) != 0) throw std::runtime_error("launch_muse_vis_scatter_embeds: H must be multiple of 8");
    muse_vis_scatter_embeds_kernel<<<K, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(vis_embeds),
        tok_indices,
        reinterpret_cast<uint4*>(residual),
        K, H >> 3);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace amperegen
