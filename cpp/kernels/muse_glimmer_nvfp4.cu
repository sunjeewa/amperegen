// ============================================================================
// Muse Glimmer NVFP4 (modelopt g16) dense kernels — Phase 2 packed-weight path.
//
// Weights stay packed on GPU in the warp-MMA tile layout produced by
// qwen4_pack_nvfp4_u8_mma_launch / qwen4_pack_nvfp4_scale_mma_launch:
//   w_u8:    uint4[N/16, K/64, 32]   (tile_idx = n_tile * KT + k64)
//   w_scale: uint2[N/16, K/64, 8]    (uint2[g] = {row g 4 group scales, row g+8})
//
// The GEMM reuses the Qwen4 MoE NVFP4 math verbatim (nvfp4_mma_common.cuh):
// power-of-2 folded E2M1 unpack (x2^-14) * E4M3 scale (x2^7) * activation
// (x2^3) = true product * 2^-4, cancelled exactly by the epilogue's
// tile_scale2 * 16.0f. Unlike the MoE kernels there is no expert indirection:
// this is a plain dense TN GEMM  out[T,N] = x[T,K] @ W[N,K]^T.
//
// Decode-shaped launches (T small) stream W tiles with __ldcg and read the
// B-operand (activations) straight from L1/L2 — no smem staging, so occupancy
// is independent of K and CUDA-graph safe (zero syncs, zero allocations).
// Large-T prefill instead dequantizes per layer into a BF16 scratch with
// qwen4_dequant_nvfp4_matrix_launch and reuses the existing gemm_bf16_tn.
// ============================================================================
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/nvfp4_mma_common.cuh"
#include "runtime/cuda_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace amperegen {

using namespace nvfp4;

namespace {

// Exact E2M1 nibble decode, mirrors loader/nvfp4_dequant.hpp (host) bit-for-bit:
// magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} with an optional sign bit.
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float v = (mag < 4u)
        ? (float)mag * 0.5f
        : ((mag < 6u) ? 2.0f : 4.0f) * (1.0f + (float)(mag & 1u) * 0.5f);
    return (nib & 8u) ? -v : v;
}

// B-operand fragment for one k16 slice: lane (g,t) needs
//   .x = half2(x[slice*16 + 2t]     * 8, x[slice*16 + 2t + 1] * 8)
//   .y = half2(x[slice*16 + 8 + 2t] * 8, x[slice*16 + 8 + 2t + 1] * 8)
// (identical pairing to load_bf16_to_mma_u2_smem_x16, but read straight from
// L1/L2 instead of smem — the activation row is tiny and hot).
__device__ __forceinline__ uint2 load_nvfp4_b_frag(const __nv_bfloat16* p, int t) {
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(p + 2 * t);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(p + 8 + 2 * t);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const __half2 h0 = __floats2half2_rn(f0.x * 8.0f, f0.y * 8.0f);
    const __half2 h1 = __floats2half2_rn(f1.x * 8.0f, f1.y * 8.0f);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    return u;
}

// Dense NVFP4 TN GEMM. Grid: (N/64, ceil(T/8)); block: 128 (4 warps).
// Each warp owns 16 output rows and sweeps the full K; C-fragment mapping
// (verified against qwen4_nvfp4_w2_tc_kernel): c0=C[g][2t], c1=C[g][2t+1],
// c2=C[g+8][2t], c3=C[g+8][2t+1] where rows g/g+8 are weight rows and columns
// 2t/2t+1 are token indices within the CTA's 8-token group.
template <bool ALL_NORMAL_SCALES>
__global__ void __launch_bounds__(128)
muse_nvfp4_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, K]
    const uint8_t* __restrict__ w_u8,           // packed uint4[N/16, K/64, 32]
    const uint8_t* __restrict__ w_scale,        // packed uint2[N/16, K/64, 8]
    const float* __restrict__ tile_scale2,      // [N/16] per-tile global scale
    __nv_bfloat16* __restrict__ out,            // [T, N]
    int T, int N, int K)
{
    constexpr int TPC = 8; // tokens per CTA (mma B operand = 8 columns)
    const int KT = K >> 6;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;        // 0..7: B column = token within group
    const int t = lane & 3;

    const int tok0 = blockIdx.y * TPC;
    const int cnt = (T - tok0 < TPC) ? (T - tok0) : TPC;
    const int nt = blockIdx.x * 4 + wid;  // this warp's n16 tile
    const int nb = nt * 16;               // its first output row

    // Lane group g supplies activation column g (token tok0+g), or zeros.
    const __nv_bfloat16* xr = (g < cnt) ? (x + (size_t)(tok0 + g) * K) : nullptr;

    const uint4* w_base = reinterpret_cast<const uint4*>(w_u8) + (size_t)nt * KT * 32 + lane;
    const uint2* s_base = reinterpret_cast<const uint2*>(w_scale) + (size_t)nt * KT * 8 + g;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    uint4 w = __ldcg(w_base);
    uint2 s = __ldcg(s_base);

    for (int j = 0; j < KT; ++j) {
        uint4 w_n;
        uint2 s_n;
        if (j + 1 < KT) {
            w_n = __ldcg(w_base + (size_t)(j + 1) * 32);
            s_n = __ldcg(s_base + (size_t)(j + 1) * 8);
            if (j + 2 < KT) {
                if ((lane & 7) == 0) prefetch_l2(w_base + (size_t)(j + 2) * 32);
                if (lane == 0) prefetch_l2(s_base + (size_t)(j + 2) * 8);
            }
        }

        uint2 xv0, xv1, xv2, xv3;
        if (xr != nullptr) {
            const __nv_bfloat16* kbase = xr + (size_t)j * 64;
            xv0 = load_nvfp4_b_frag(kbase, t);
            xv1 = load_nvfp4_b_frag(kbase + 16, t);
            xv2 = load_nvfp4_b_frag(kbase + 32, t);
            xv3 = load_nvfp4_b_frag(kbase + 48, t);
        } else {
            xv0 = make_uint2(0, 0);
            xv1 = make_uint2(0, 0);
            xv2 = make_uint2(0, 0);
            xv3 = make_uint2(0, 0);
        }

        __half2 sl0, sl1, sl2, sl3, sh0, sh1, sh2, sh3;
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.x, sl0, sl1, sl2, sl3);
        decode_fp8x4_to_h2x4_x128<ALL_NORMAL_SCALES>(s.y, sh0, sh1, sh2, sh3);
        mma_nvfp4_block16_hmul2(w.x, xv0, sl0, sh0, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.y, xv1, sl1, sh1, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.z, xv2, sl2, sh2, c0, c1, c2, c3);
        mma_nvfp4_block16_hmul2(w.w, xv3, sl3, sh3, c0, c1, c2, c3);

        if (j + 1 < KT) {
            w = w_n;
            s = s_n;
        }
    }

    const float outer = tile_scale2[nt] * 16.0f;
    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    if (col0 < cnt) {
        const size_t row = (size_t)(tok0 + col0) * N;
        out[row + nb + g]     = __float2bfloat16_rn(c0 * outer);
        out[row + nb + g + 8] = __float2bfloat16_rn(c2 * outer);
    }
    if (col1 < cnt) {
        const size_t row = (size_t)(tok0 + col1) * N;
        out[row + nb + g]     = __float2bfloat16_rn(c1 * outer);
        out[row + nb + g + 8] = __float2bfloat16_rn(c3 * outer);
    }
}

// Row-major NVFP4 embedding gather: out[t,:] = dequant(embed[ids[t]]) * scale2.
// The embedding stays UNPACKED (row-major U8 [V, K/2] + E4M3 [V, K/16]) because
// it is only ever read as whole rows — no MMA tiles needed. Low nibble = even
// column (validated against the BF16 reference checkpoint in Phase 1).
__global__ void muse_nvfp4_embed_gather_kernel(
    const int32_t* __restrict__ ids,         // [T]
    const uint8_t* __restrict__ embed_u8,    // [V, K/2]
    const uint8_t* __restrict__ embed_scale, // [V, K/16] E4M3
    float scale2,
    __nv_bfloat16* __restrict__ out,         // [T, K]
    int K)
{
    const int tok = blockIdx.x;
    const int64_t vid = (int64_t)ids[tok];
    const int KB = K >> 4; // groups of 16 per row
    const uint8_t* prow = embed_u8 + vid * (size_t)(K >> 1);
    const uint8_t* srow = embed_scale + vid * (size_t)KB;
    __nv_bfloat16* orow = out + (size_t)tok * K;

    for (int g16 = threadIdx.x; g16 < KB; g16 += blockDim.x) {
        const uint2 b = *reinterpret_cast<const uint2*>(prow + (size_t)g16 * 8);
        const float sc = fp8_e4m3_to_f32(srow[g16]) * scale2;
        __nv_bfloat16* dst = orow + (size_t)g16 * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t by0 = (b.x >> (i * 8)) & 0xFFu;
            const uint32_t by1 = (b.y >> (i * 8)) & 0xFFu;
            dst[i * 2]     = __float2bfloat16_rn(e2m1_nibble_to_f32(by0 & 0xFu) * sc);
            dst[i * 2 + 1] = __float2bfloat16_rn(e2m1_nibble_to_f32(by0 >> 4) * sc);
            dst[8 + i * 2]     = __float2bfloat16_rn(e2m1_nibble_to_f32(by1 & 0xFu) * sc);
            dst[8 + i * 2 + 1] = __float2bfloat16_rn(e2m1_nibble_to_f32(by1 >> 4) * sc);
        }
    }
}

} // namespace

void launch_muse_nvfp4_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    const float* tile_scale2,
    __nv_bfloat16* out,
    int T, int N, int K,
    bool all_normal_scales,
    cudaStream_t stream)
{
    if (T <= 0 || N <= 0 || K <= 0) return;
    // Tile layout requires N % 16 == 0 and K % 64 == 0; the CTA tiling uses N % 64 == 0.
    // All Muse Glimmer matrices satisfy this (H=6656, Q=4096, INTER=19968, V=202048).
    if ((N % 64) != 0 || (K % 64) != 0) {
        throw std::runtime_error("launch_muse_nvfp4_gemm: N and K must be multiples of 64");
    }
    dim3 grid((unsigned)(N / 64), (unsigned)((T + 7) / 8));
    if (all_normal_scales) {
        muse_nvfp4_gemm_kernel<true><<<grid, 128, 0, stream>>>(x, w_u8, w_scale, tile_scale2, out, T, N, K);
    } else {
        muse_nvfp4_gemm_kernel<false><<<grid, 128, 0, stream>>>(x, w_u8, w_scale, tile_scale2, out, T, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_muse_nvfp4_embed_gather(
    const int32_t* ids,
    const uint8_t* embed_u8,
    const uint8_t* embed_scale,
    float scale2,
    __nv_bfloat16* out,
    int T, int K,
    cudaStream_t stream)
{
    if (T <= 0) return;
    muse_nvfp4_embed_gather_kernel<<<T, 256, 0, stream>>>(ids, embed_u8, embed_scale, scale2, out, K);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace amperegen