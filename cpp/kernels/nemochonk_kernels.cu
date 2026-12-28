// Custom sm_80+ CUDA kernels for Mistral 5 Nano ("NemoChonk-Nano-95B-A7B-Preview").
// Math verified against official Mistral 5 / vLLM Apache-2.0 reference implementation.
#include "kernels/nemochonk_kernels.cuh"
#include "kernels/bf16_gemm.cuh"
#include "runtime/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <mutex>

namespace amperegen {

namespace {

constexpr int NC_GDP_CHUNK_TOKS  = 16;
constexpr int NC_GDP_CHUNK_STEPS = 48; // 16 tokens * 3 Householder updates

__device__ __forceinline__ int nc_swz256(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int nc_swz128(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int nc_swz64(int row, int ch8) {
    return (ch8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ uint32_t nc_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void nc_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void nc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void nc_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// C[16, 48] = A[a_row_base..+15, 128] @ B[0..47, 128]^T (sm_80+ ldmatrix + mma.m16n8k16)
__device__ __forceinline__ void nc_tc_gemm_16x48x128_nt(
    const __nv_bfloat16 (*sA)[128], int a_row_base,
    const __nv_bfloat16 (*sB)[128],
    float acc[6][4], int lane
) {
    #pragma unroll
    for (int nt = 0; nt < 6; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    int ld_a_row  = a_row_base + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;
    int ld_b_row  = lane & 7;
    int ld_b_half = (lane >> 3) & 1;
    int ld_b_nt   = lane >> 4;

    #pragma unroll 4
    for (int kk = 0; kk < 128; kk += 16) {
        int ch_base = kk >> 3;
        uint32_t a0, a1, a2, a3;
        uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz128(ld_a_row, ch_base + ld_a_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));

        #pragma unroll
        for (int bgrp = 0; bgrp < 3; ++bgrp) {
            int br = bgrp * 16 + ld_b_nt * 8 + ld_b_row;
            uint32_t b0, b1, b2, b3;
            uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br][nc_swz128(br, ch_base + ld_b_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b_addr));
            int n0 = bgrp * 2;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[n0][0]), "+f"(acc[n0][1]), "+f"(acc[n0][2]), "+f"(acc[n0][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(acc[n0 + 1][0]), "+f"(acc[n0 + 1][1]), "+f"(acc[n0 + 1][2]), "+f"(acc[n0 + 1][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
    }
}

// acc[16, 128] += A[a_row_base..+15, 48] @ B[0..47, 128] (sA padded to [..][64] with nc_swz64)
__device__ __forceinline__ void nc_tc_gemm_16x128x48_nn_acc(
    const __nv_bfloat16 (*sA)[64], int a_row_base,
    const __nv_bfloat16 (*sB)[128],
    float acc[16][4], int lane
) {
    int ld_a_row  = a_row_base + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;

    uint32_t a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11;
    uint32_t a0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 0 + ld_a_half)]));
    uint32_t a1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 2 + ld_a_half)]));
    uint32_t a2_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 4 + ld_a_half)]));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7) : "r"(a1_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a8), "=r"(a9), "=r"(a10), "=r"(a11) : "r"(a2_addr));

    int br0 = lane;               // 0..31 for x4.trans
    int br1 = 32 + (lane & 15);   // 32..47 for x2.trans
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        uint32_t b0, b1, b2, b3, b4, b5;
        uint32_t b0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br0][nc_swz128(br0, nt)]));
        uint32_t b1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br1][nc_swz128(br1, nt)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b0_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b4), "=r"(b5) : "r"(b1_addr));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b2), "r"(b3));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a8), "r"(a9), "r"(a10), "r"(a11), "r"(b4), "r"(b5));
    }
}

// acc[16, 64] += A[a_row_base..+15, 48] @ B[0..47, 64] (both nc_swz64)
__device__ __forceinline__ void nc_tc_gemm_16x64x48_nn_acc(
    const __nv_bfloat16 (*sA)[64], int a_row_base,
    const __nv_bfloat16 (*sB)[64],
    float acc[8][4], int lane
) {
    int ld_a_row  = a_row_base + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;

    uint32_t a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11;
    uint32_t a0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 0 + ld_a_half)]));
    uint32_t a1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 2 + ld_a_half)]));
    uint32_t a2_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[ld_a_row][nc_swz64(ld_a_row, 4 + ld_a_half)]));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7) : "r"(a1_addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a8), "=r"(a9), "=r"(a10), "=r"(a11) : "r"(a2_addr));

    int br0 = lane;
    int br1 = 32 + (lane & 15);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        uint32_t b0, b1, b2, b3, b4, b5;
        uint32_t b0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br0][nc_swz64(br0, nt)]));
        uint32_t b1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[br1][nc_swz64(br1, nt)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b0_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b4), "=r"(b5) : "r"(b1_addr));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b2), "r"(b3));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                     : "r"(a8), "r"(a9), "r"(a10), "r"(a11), "r"(b4), "r"(b5));
    }
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float clamped_relu2_f(float x, float scale, float inv_scale) {
    float c = scale * tanhf(x * inv_scale);
    float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Branchless exact UE8M0 scale byte -> float: exp == 0 ? 2^-127 : 2^(exp - 127)
__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp) {
    uint32_t bits = exp ? (static_cast<uint32_t>(exp) << 23) : 0x00400000u;
    return __uint_as_float(bits);
}

// Exact FP8 E4M3FN byte -> float
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0) {
        float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// Parallel 8-nibble E2M1 -> 4x exact IEEE FP16 __half2: pairs (0,4), (1,5), (2,6), (3,7)
__device__ __forceinline__ void unpack_e2m1x8_to_h2x4(
    uint32_t w, __half2& h04, __half2& h15, __half2& h26, __half2& h37
) {
    constexpr uint32_t S2P14 = 0x74007400u; // __half2(16384.0, 16384.0)
    const __half2 sc = *reinterpret_cast<const __half2*>(&S2P14);

    uint32_t m0 = w << 9;
    uint32_t u0 = ((m0 << 3) & 0x80008000u) | (m0 & 0x0E000E00u);
    h04 = __hmul2(*reinterpret_cast<const __half2*>(&u0), sc);

    uint32_t m1 = w << 5;
    uint32_t u1 = ((m1 << 3) & 0x80008000u) | (m1 & 0x0E000E00u);
    h15 = __hmul2(*reinterpret_cast<const __half2*>(&u1), sc);

    uint32_t m2 = w << 1;
    uint32_t u2 = ((m2 << 3) & 0x80008000u) | (m2 & 0x0E000E00u);
    h26 = __hmul2(*reinterpret_cast<const __half2*>(&u2), sc);

    uint32_t u3 = (w & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    h37 = __hmul2(*reinterpret_cast<const __half2*>(&u3), sc);
}

// Load K BF16 elements (K % 8 == 0) via uint4 into permuted __half2 SMEM
__device__ __forceinline__ void load_bf16_to_perm_h2_smem(
    const __nv_bfloat16* __restrict__ src,
    __half2* __restrict__ dst,
    int K,
    int tid,
    int stride
) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    int n8 = K >> 3;
    for (int i = tid; i < n8; i += stride) {
        uint4 v = __ldg(src4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f01 = __bfloat1622float2(b2[0]);
        float2 f23 = __bfloat1622float2(b2[1]);
        float2 f45 = __bfloat1622float2(b2[2]);
        float2 f67 = __bfloat1622float2(b2[3]);
        auto cl = [](float x) { return fminf(fmaxf(x, -65504.0f), 65504.0f); };
        dst[i * 4 + 0] = __floats2half2_rn(cl(f01.x), cl(f45.x));
        dst[i * 4 + 1] = __floats2half2_rn(cl(f01.y), cl(f45.y));
        dst[i * 4 + 2] = __floats2half2_rn(cl(f23.x), cl(f67.x));
        dst[i * 4 + 3] = __floats2half2_rn(cl(f23.y), cl(f67.y));
    }
}

// 32-element MXFP4 block (16 bytes = uint4) dot product against permuted __half2 SMEM
__device__ __forceinline__ float dot_e2m1_block32_h2(uint4 p, const __half2* __restrict__ sx2) {
    __half2 h0, h1, h2, h3;
    unpack_e2m1x8_to_h2x4(p.x, h0, h1, h2, h3);
    __half2 acc0 = __hmul2(h0, sx2[0]);
    __half2 acc1 = __hmul2(h1, sx2[1]);
    acc0 = __hfma2(h2, sx2[2], acc0);
    acc1 = __hfma2(h3, sx2[3], acc1);

    unpack_e2m1x8_to_h2x4(p.y, h0, h1, h2, h3);
    acc0 = __hfma2(h0, sx2[4], acc0);
    acc1 = __hfma2(h1, sx2[5], acc1);
    acc0 = __hfma2(h2, sx2[6], acc0);
    acc1 = __hfma2(h3, sx2[7], acc1);

    unpack_e2m1x8_to_h2x4(p.z, h0, h1, h2, h3);
    acc0 = __hfma2(h0, sx2[8], acc0);
    acc1 = __hfma2(h1, sx2[9], acc1);
    acc0 = __hfma2(h2, sx2[10], acc0);
    acc1 = __hfma2(h3, sx2[11], acc1);

    unpack_e2m1x8_to_h2x4(p.w, h0, h1, h2, h3);
    acc0 = __hfma2(h0, sx2[12], acc0);
    acc1 = __hfma2(h1, sx2[13], acc1);
    acc0 = __hfma2(h2, sx2[14], acc0);
    acc1 = __hfma2(h3, sx2[15], acc1);

    float2 f = __half22float2(__hadd2(acc0, acc1));
    return f.x + f.y;
}

// ============================================================================
// 1. Wide Residual, Embed, RMSNorm, LayerNorm, Clamped ReLU2, Concat
// ============================================================================

__global__ void nemochonk_embed_init_streams_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    __nv_bfloat16* __restrict__ streams_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = token_ids[t];
    if (id < 0 || id >= NemoChonkConfig::VOCAB_SIZE) id = 0;
    const __nv_bfloat16* src = embed_weight + static_cast<size_t>(id) * NemoChonkConfig::HIDDEN_SIZE;
    __nv_bfloat16* dst = streams_out + static_cast<size_t>(t) * NemoChonkConfig::WIDE_HIDDEN_SIZE;
    for (int d = threadIdx.x; d < NemoChonkConfig::HIDDEN_SIZE; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        dst[0 * NemoChonkConfig::HIDDEN_SIZE + d] = v;
        dst[1 * NemoChonkConfig::HIDDEN_SIZE + d] = v;
        dst[2 * NemoChonkConfig::HIDDEN_SIZE + d] = v;
    }
}

__global__ void nemochonk_embed_single_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t id = token_ids[t];
    if (id < 0 || id >= NemoChonkConfig::VOCAB_SIZE) id = 0;
    const __nv_bfloat16* src = embed_weight + static_cast<size_t>(id) * NemoChonkConfig::HIDDEN_SIZE;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * NemoChonkConfig::HIDDEN_SIZE;
    for (int d = threadIdx.x; d < NemoChonkConfig::HIDDEN_SIZE; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void nemochonk_wide_read_norm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int T,
    int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* row = streams + static_cast<size_t>(t) * (3 * D);

    float f10 = sigmoid_f(read_logit1[0]);
    float f11 = sigmoid_f(read_logit1[1]);
    float f12 = sigmoid_f(read_logit1[2]);
    const bool do2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);
    float f20 = do2 ? sigmoid_f(read_logit2[0]) : 0.0f;
    float f21 = do2 ? sigmoid_f(read_logit2[1]) : 0.0f;
    float f22 = do2 ? sigmoid_f(read_logit2[2]) : 0.0f;

    float sum1 = 0.0f;
    float sum2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s0 = __bfloat162float(row[0 * D + d]);
        float s1 = __bfloat162float(row[1 * D + d]);
        float s2 = __bfloat162float(row[2 * D + d]);
        float m1 = __bfloat162float(__float2bfloat16(f10 * s0 + f11 * s1 + f12 * s2));
        sum1 += m1 * m1;
        if (do2) {
            float m2 = __bfloat162float(__float2bfloat16(f20 * s0 + f21 * s1 + f22 * s2));
            sum2 += m2 * m2;
        }
    }

    __shared__ float sm1[8];
    __shared__ float sm2[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    sum1 = warp_sum(sum1);
    if (do2) sum2 = warp_sum(sum2);
    if (lane == 0) {
        sm1[wid] = sum1;
        if (do2) sm2[wid] = sum2;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v1 = (lane < nwarps) ? sm1[lane] : 0.0f;
        v1 = warp_sum(v1);
        if (lane == 0) sm1[0] = rsqrtf(v1 / static_cast<float>(D) + NemoChonkConfig::RMS_EPS);
        if (do2) {
            float v2 = (lane < nwarps) ? sm2[lane] : 0.0f;
            v2 = warp_sum(v2);
            if (lane == 0) sm2[0] = rsqrtf(v2 / static_cast<float>(D) + NemoChonkConfig::RMS_EPS);
        }
    }
    __syncthreads();

    float rstd1 = sm1[0];
    float rstd2 = do2 ? sm2[0] : 0.0f;
    __nv_bfloat16* dst1 = out1 + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst2 = do2 ? (out2 + static_cast<size_t>(t) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s0 = __bfloat162float(row[0 * D + d]);
        float s1 = __bfloat162float(row[1 * D + d]);
        float s2 = __bfloat162float(row[2 * D + d]);
        float m1 = __bfloat162float(__float2bfloat16(f10 * s0 + f11 * s1 + f12 * s2));
        dst1[d] = __float2bfloat16(m1 * rstd1 * __bfloat162float(norm_w1[d]));
        if (do2) {
            float m2 = __bfloat162float(__float2bfloat16(f20 * s0 + f21 * s1 + f22 * s2));
            dst2[d] = __float2bfloat16(m2 * rstd2 * __bfloat162float(norm_w2[d]));
        }
    }
}

__global__ void nemochonk_wide_write_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    int T,
    int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    __nv_bfloat16* row = streams + static_cast<size_t>(t) * (3 * D);
    const __nv_bfloat16* u1 = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* u2 = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;

    float w0 = 2.0f * sigmoid_f(write_logit[0]);
    float w1 = 2.0f * sigmoid_f(write_logit[1]);
    float w2 = 2.0f * sigmoid_f(write_logit[2]);
    float r0 = 1.0f - NemoChonkConfig::WIDE_MAX_FORGET * sigmoid_f(-retention_logit[0]);
    float r1 = 1.0f - NemoChonkConfig::WIDE_MAX_FORGET * sigmoid_f(-retention_logit[1]);
    float r2 = 1.0f - NemoChonkConfig::WIDE_MAX_FORGET * sigmoid_f(-retention_logit[2]);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float upd = __bfloat162float(u1[d]) + (u2 ? __bfloat162float(u2[d]) : 0.0f);
        row[0 * D + d] = __float2bfloat16(__bfloat162float(row[0 * D + d]) * r0 + upd * w0);
        row[1 * D + d] = __float2bfloat16(__bfloat162float(row[1 * D + d]) * r1 + upd * w1);
        row[2 * D + d] = __float2bfloat16(__bfloat162float(row[2 * D + d]) * r2 + upd * w2);
    }
}

__global__ void nemochonk_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* rr = residual_inout ? (residual_inout + static_cast<size_t>(t) * D) : nullptr;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        if (rr) {
            v += __bfloat162float(rr[d]);
            rr[d] = __float2bfloat16(v);
            v = __bfloat162float(rr[d]);
        }
        sum += v * v;
    }

    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    sum = warp_sum(sum);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = rr ? __bfloat162float(rr[d]) : __bfloat162float(xr[d]);
        dst[d] = __float2bfloat16(v * rstd * __bfloat162float(weight[d]));
    }
}

__global__ void nemochonk_rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x_f32 + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16(xr[d]));
        sum += v * v;
    }
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    sum = warp_sum(sum);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16(xr[d]));
        dst[d] = __float2bfloat16(v * rstd * __bfloat162float(weight[d]));
    }
}

__global__ void nemochonk_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    size_t numel,
    float scale,
    float inv_scale
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    out[i] = __float2bfloat16(clamped_relu2_f(__bfloat162float(x[i]), scale, inv_scale));
}

__global__ void nemochonk_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += __bfloat162float(xr[d]);
    }
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    sum = warp_sum(sum);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    float mean = sm[0];

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xr[d]) - mean;
        var += diff * diff;
    }
    var = warp_sum(var);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rstd = sm[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = (__bfloat162float(xr[d]) - mean) * rstd * __bfloat162float(weight[d]);
        if (bias) y += __bfloat162float(bias[d]);
        dst[d] = __float2bfloat16(y);
    }
}

__global__ void nemochonk_concat2_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* ar = a + static_cast<size_t>(t) * D;
    const __nv_bfloat16* br = b + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * (2 * D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = ar[d];
        dst[D + d] = br[d];
    }
}

// ============================================================================
// 2. MXFP8 Block-32 Quantize / Dequant / Fused Small-M GEMV
// ============================================================================

__global__ void nemochonk_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ qscale_f32,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    int N,
    int K
) {
    int k_blocks = K >> 5;
    size_t blk_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_blks = static_cast<size_t>(N) * k_blocks;
    if (blk_idx >= total_blks) return;

    float s = qscale_f32[blk_idx];
    uint32_t bits = __float_as_uint(s);
    uint8_t exp = static_cast<uint8_t>((bits >> 23) & 0xFFu);
    out_ue8m0[blk_idx] = exp;
    float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

    const __nv_bfloat16* src = w_bf16 + blk_idx * 32;
    __nv_fp8_e4m3* dst = out_fp8 + blk_idx * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = __bfloat162float(src[i]) * inv_s;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        dst[i] = __nv_fp8_e4m3(v);
    }
}

__global__ void nemochonk_dequant_mxfp8_to_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_ue8m0,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K
) {
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = (static_cast<size_t>(N) * K) >> 2;
    if (idx4 >= total4) return;

    const uint32_t w4 = reinterpret_cast<const uint32_t*>(w_fp8)[idx4];
    size_t elem0 = idx4 << 2;
    float s = ue8m0_to_f32(w_ue8m0[elem0 >> 5]);

    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(w4 & 0xFFu)) * s;
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 8) & 0xFFu)) * s;
    float f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 16) & 0xFFu)) * s;
    float f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((w4 >> 24) & 0xFFu)) * s;

    uint2 out2;
    __nv_bfloat162 b01 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(f2, f3);
    out2.x = *reinterpret_cast<uint32_t*>(&b01);
    out2.y = *reinterpret_cast<uint32_t*>(&b23);
    reinterpret_cast<uint2*>(out_bf16)[idx4] = out2;
}

// Fast small-M MXFP8 GEMV: 8 warps/block = 8 output rows/block, grid = (ceil(N/8), M)
__global__ void nemochonk_mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_ue8m0,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K,
    bool accumulate
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    int m = blockIdx.y;
    if (m >= M || row >= N) return;

    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * K;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(W_fp8) + static_cast<size_t>(row) * K;
    const uint8_t* sr = W_ue8m0 + static_cast<size_t>(row) * (K >> 5);

    int k_blocks = K >> 5;
    float acc = 0.0f;
    for (int blk = lane; blk < k_blocks; blk += 32) {
        float sc = ue8m0_to_f32(__ldg(sr + blk));
        const uint4* w4 = reinterpret_cast<const uint4*>(wr + blk * 32);
        uint4 w_lo = __ldg(w4 + 0);
        uint4 w_hi = __ldg(w4 + 1);
        float bsum = 0.0f;

        auto accum16 = [&](uint4 wv, int xoff) {
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint2 x2 = __ldg(reinterpret_cast<const uint2*>(xr + blk * 32 + xoff + g * 4));
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x2);
                float2 xf0 = __bfloat1622float2(xb[0]);
                float2 xf1 = __bfloat1622float2(xb[1]);
                uint32_t ww = ws[g];
                bsum += xf0.x * fp8_e4m3_to_f32(static_cast<uint8_t>(ww & 0xFFu));
                bsum += xf0.y * fp8_e4m3_to_f32(static_cast<uint8_t>((ww >> 8) & 0xFFu));
                bsum += xf1.x * fp8_e4m3_to_f32(static_cast<uint8_t>((ww >> 16) & 0xFFu));
                bsum += xf1.y * fp8_e4m3_to_f32(static_cast<uint8_t>((ww >> 24) & 0xFFu));
            }
        };
        accum16(w_lo, 0);
        accum16(w_hi, 16);
        acc += bsum * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        size_t idx = static_cast<size_t>(m) * N + row;
        if (accumulate) acc += __bfloat162float(Y[idx]);
        Y[idx] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 3. GDP (Gated DeltaProduct: 24 heads, K=128, V=64, H=3, conv_k=4, Mamba2 norm)
// ============================================================================

__global__ void nemochonk_gdp_conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ conv_out,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= NemoChonkConfig::GDP_CONV_DIM) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int slot = state_slots[b];
    __nv_bfloat16* st = conv_states + (static_cast<size_t>(slot) * NemoChonkConfig::GDP_CONV_DIM + c) * 3;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = __bfloat162float(qkv_gate[static_cast<size_t>(bos + t) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[static_cast<size_t>(bos + t) * NemoChonkConfig::GDP_CONV_DIM + c] = __float2bfloat16(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// 2D-parallel causal depthwise Conv1D prefill (T_TILE=16 tokens/block across both C and T -> full SM saturation!)
__global__ void nemochonk_gdp_conv1d_prefill_parallel_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ conv_out,
    int B
) {
    constexpr int T_TILE = 16;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * T_TILE;
    int b = blockIdx.z;
    if (b >= B || c >= NemoChonkConfig::GDP_CONV_DIM) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (t0 >= T) return;
    int t1 = min(T, t0 + T_TILE);

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s0, s1, s2;
    if (t0 == 0) {
        int slot = state_slots[b];
        const __nv_bfloat16* st = conv_states + (static_cast<size_t>(slot) * NemoChonkConfig::GDP_CONV_DIM + c) * 3;
        s0 = __bfloat162float(st[0]);
        s1 = __bfloat162float(st[1]);
        s2 = __bfloat162float(st[2]);
    } else {
        s0 = __bfloat162float(qkv_gate[static_cast<size_t>(bos + t0 - 3) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
        s1 = __bfloat162float(qkv_gate[static_cast<size_t>(bos + t0 - 2) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
        s2 = __bfloat162float(qkv_gate[static_cast<size_t>(bos + t0 - 1) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
    }

    for (int t = t0; t < t1; ++t) {
        float x = __bfloat162float(qkv_gate[static_cast<size_t>(bos + t) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[static_cast<size_t>(bos + t) * NemoChonkConfig::GDP_CONV_DIM + c] = __float2bfloat16(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

__global__ void nemochonk_gdp_conv1d_save_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_states,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= NemoChonkConfig::GDP_CONV_DIM) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int slot = state_slots[b];
    __nv_bfloat16* st = conv_states + (static_cast<size_t>(slot) * NemoChonkConfig::GDP_CONV_DIM + c) * 3;
    if (T >= 3) {
        st[0] = qkv_gate[static_cast<size_t>(eos - 3) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
        st[1] = qkv_gate[static_cast<size_t>(eos - 2) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
        st[2] = qkv_gate[static_cast<size_t>(eos - 1) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
    } else if (T == 2) {
        st[0] = st[2];
        st[1] = qkv_gate[static_cast<size_t>(eos - 2) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
        st[2] = qkv_gate[static_cast<size_t>(eos - 1) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
    } else {
        st[0] = st[1];
        st[1] = st[2];
        st[2] = qkv_gate[static_cast<size_t>(eos - 1) * NemoChonkConfig::GDP_QKV_GATE_DIM + c];
    }
}

__global__ void nemochonk_gdp_conv1d_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_states,
    __nv_bfloat16* __restrict__ conv_inter,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ conv_out,
    int B,
    int q_len,
    bool commit_inplace
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= NemoChonkConfig::GDP_CONV_DIM) return;

    int slot = state_slots[b];
    __nv_bfloat16* st = conv_states + (static_cast<size_t>(slot) * NemoChonkConfig::GDP_CONV_DIM + c) * 3;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        float x = __bfloat162float(qkv_gate[static_cast<size_t>(tok) * NemoChonkConfig::GDP_QKV_GATE_DIM + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[static_cast<size_t>(tok) * NemoChonkConfig::GDP_CONV_DIM + c] = __float2bfloat16(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (!commit_inplace && conv_inter != nullptr) {
            __nv_bfloat16* dst = conv_inter + ((static_cast<size_t>(b) * q_len + qi) * NemoChonkConfig::GDP_CONV_DIM + c) * 3;
            dst[0] = __float2bfloat16(s0);
            dst[1] = __float2bfloat16(s1);
            dst[2] = __float2bfloat16(s2);
        }
    }
    if (commit_inplace) {
        st[0] = __float2bfloat16(s0);
        st[1] = __float2bfloat16(s1);
        st[2] = __float2bfloat16(s2);
    }
}

// Register-resident 4-warp Gated DeltaProduct recurrence (H=3 Householder updates per token).
// Grid: (GDP_HEADS=24, B), Block: 128 threads (4 warps).
// Split V=64 into V_TILES=8 tiles (grid: 24 heads x 8 tiles x B = 192*B blocks -> 100% SM saturation!).
// Each block has 4 warps; each warp owns 2 V-rows (8 FP32 state regs/thread -> ZERO register spilling!).
// Zero __syncthreads() inside Householder updates!
template <bool IS_PREFILL>
__global__ void nemochonk_gdp_recurrence_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_states,
    float* __restrict__ ssm_inter,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int B,
    int q_len,
    bool commit_inplace
) {
    constexpr int V_TILES = 8;
    constexpr int ROWS_PER_WARP = 2; // 4 warps * 2 = 8 V-rows/block * 8 tiles = 64 V-rows
    int h = blockIdx.x;
    int v_tile = blockIdx.y;
    int b = blockIdx.z;
    if (b >= B || h >= NemoChonkConfig::GDP_HEADS || v_tile >= V_TILES) return;

    int bos = IS_PREFILL ? cu_seqlens[b] : (b * q_len);
    int T   = IS_PREFILL ? (cu_seqlens[b + 1] - bos) : q_len;
    if (T <= 0) return;

    int wid = threadIdx.x >> 5;   // 0..3
    int lane = threadIdx.x & 31;  // 0..31
    int v_base = v_tile * 8 + wid * ROWS_PER_WARP;
    int d_base = lane * 4;        // 4 K-cols per lane (32 * 4 = 128)

    int slot = state_slots[b];
    constexpr size_t HEAD_STATE_ELEMS = static_cast<size_t>(NemoChonkConfig::GDP_V_DIM_PER_HEAD) * NemoChonkConfig::GDP_K_DIM_PER_HEAD; // 64 * 128 = 8192
    float* st_ptr = ssm_states + (static_cast<size_t>(slot) * NemoChonkConfig::GDP_HEADS + h) * HEAD_STATE_ELEMS;

    // Load 2x4 sub-tile of S[64, 128] into registers (only 8 FP32 state regs/thread!)
    float s[ROWS_PER_WARP][4];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float4 f4 = *reinterpret_cast<const float4*>(st_ptr + (v_base + r) * 128 + d_base);
        s[r][0] = f4.x;
        s[r][1] = f4.y;
        s[r][2] = f4.z;
        s[r][3] = f4.w;
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b = dt_bias[h];
    constexpr float Q_SCALE = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    __shared__ float sm_k[3][128];
    __shared__ float sm_v[3][8]; // only the 8 V-rows owned by this v_tile!
    __shared__ float sm_q[128];
    __shared__ float sm_beta[3];
    __shared__ float sm_exp_g;

    for (int ti = 0; ti < T; ++ti) {
        int tok = bos + ti;
        const __nv_bfloat16* c_row = conv_out + static_cast<size_t>(tok) * NemoChonkConfig::GDP_CONV_DIM;
        const __nv_bfloat16* db_row = decay_beta + static_cast<size_t>(tok) * NemoChonkConfig::GDP_DECAY_BETA_DIM;

        // Cooperative load + L2-normalize Q and 3 Householder K's, plus tile's 8 V's, beta, exp(g)
        if (wid == 0) {
            const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(c_row + h * 128 + d_base));
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&q2);
            float2 q01 = __bfloat1622float2(qb[0]);
            float2 q23 = __bfloat1622float2(qb[1]);
            float nsq = warp_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
            float inv = rsqrtf(nsq + 1e-6f) * Q_SCALE;
            sm_q[d_base + 0] = q01.x * inv;
            sm_q[d_base + 1] = q01.y * inv;
            sm_q[d_base + 2] = q23.x * inv;
            sm_q[d_base + 3] = q23.y * inv;
            if (lane == 0) {
                float dec = __bfloat162float(__ldg(db_row + h));
                float g = neg_exp_a * softplus_f(dec + dt_b);
                sm_exp_g = expf(g);
                #pragma unroll
                for (int hh = 0; hh < 3; ++hh) {
                    float bl = __bfloat162float(__ldg(db_row + NemoChonkConfig::GDP_DECAY_DIM + h * 3 + hh));
                    sm_beta[hh] = sigmoid_f(bl);
                }
            }
        } else {
            int hh = wid - 1; // 0, 1, 2
            const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(c_row + NemoChonkConfig::GDP_Q_DIM + (h * 3 + hh) * 128 + d_base));
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 k01 = __bfloat1622float2(kb[0]);
            float2 k23 = __bfloat1622float2(kb[1]);
            float nsq = warp_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            float inv = rsqrtf(nsq + 1e-6f);
            sm_k[hh][d_base + 0] = k01.x * inv;
            sm_k[hh][d_base + 1] = k01.y * inv;
            sm_k[hh][d_base + 2] = k23.x * inv;
            sm_k[hh][d_base + 3] = k23.y * inv;

            if (lane < 8) {
                const __nv_bfloat16* v_ptr = c_row + NemoChonkConfig::GDP_Q_DIM + NemoChonkConfig::GDP_K_DIM + (h * 3 + hh) * 64 + v_tile * 8;
                sm_v[hh][lane] = __bfloat162float(__ldg(v_ptr + lane));
            }
        }
        __syncthreads();

        float eg = sm_exp_g;
        #pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float k0 = sm_k[hh][d_base + 0];
            float k1 = sm_k[hh][d_base + 1];
            float k2 = sm_k[hh][d_base + 2];
            float k3 = sm_k[hh][d_base + 3];
            float beta = sm_beta[hh];

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (hh == 0) {
                    s[r][0] *= eg;
                    s[r][1] *= eg;
                    s[r][2] *= eg;
                    s[r][3] *= eg;
                }
                float pred = warp_sum(s[r][0] * k0 + s[r][1] * k1 + s[r][2] * k2 + s[r][3] * k3);
                float delta = beta * (sm_v[hh][wid * ROWS_PER_WARP + r] - pred);
                s[r][0] += delta * k0;
                s[r][1] += delta * k1;
                s[r][2] += delta * k2;
                s[r][3] += delta * k3;
            }
        }

        // Read output y = S @ q
        float q0 = sm_q[d_base + 0];
        float q1 = sm_q[d_base + 1];
        float q2 = sm_q[d_base + 2];
        float q3 = sm_q[d_base + 3];
        __nv_bfloat16* out_ptr = out + static_cast<size_t>(tok) * NemoChonkConfig::GDP_OUT_DIM + h * 64;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float y = warp_sum(s[r][0] * q0 + s[r][1] * q1 + s[r][2] * q2 + s[r][3] * q3);
            if (lane == 0) {
                out_ptr[v_base + r] = __float2bfloat16(y);
            }
        }

        if (!IS_PREFILL && !commit_inplace && ssm_inter != nullptr) {
            float* dst = ssm_inter + ((static_cast<size_t>(b) * q_len + ti) * NemoChonkConfig::GDP_HEADS + h) * HEAD_STATE_ELEMS;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float4 f4 = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                *reinterpret_cast<float4*>(dst + (v_base + r) * 128 + d_base) = f4;
            }
        }
        __syncthreads();
    }

    if (IS_PREFILL || commit_inplace) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float4 f4 = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            *reinterpret_cast<float4*>(st_ptr + (v_base + r) * 128 + d_base) = f4;
        }
    }
}

// ============================================================================
// 3b. Chunked Parallel Tensor-Core WY Gated DeltaProduct Prefill (16 tok = 48 steps)
//     H=3 Householder updates per token unrolled into 48-step WY chunks!
//     - Kernel 1 (intra_prep): L2 norm Q/K, KK^T TC GEMM, exact 48x48 block-16 triangular
//       inversion, W = T @ (beta*exp(g)*K), U = T @ (beta*V)
//     - Kernel 2 (inter_state): 2-half V=32 warp-specialized cp.async pipelined state scan
//     - Kernel 3 (output): parallel intra S @ V_new + inter exp(g)*(Q @ H^T) via Tensor Cores
// ============================================================================

__global__ void nemochonk_gdp_compute_cu_chunks_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ cu_chunks,
    int B
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int acc = 0;
    cu_chunks[0] = 0;
    for (int i = 0; i < B; ++i) {
        int len = cu_seqlens[i + 1] - cu_seqlens[i];
        acc += (len + NC_GDP_CHUNK_TOKS - 1) / NC_GDP_CHUNK_TOKS;
        cu_chunks[i + 1] = acc;
    }
}

// Note: "cutlass" in symbol name enables ptxas's deeper MMA scheduling pass on sm_80+
// (eliminates 4B spill in intra_prep, 141->137 regs in inter_state; A-B-B-A verified +22.3% at T=4096).
__global__ void __launch_bounds__(128)
nemochonk_gdp_cutlass_chunk_intra_prep_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ g_cum_out,
    __nv_bfloat16* __restrict__ q_norm_out,
    __nv_bfloat16* __restrict__ k_norm_out,
    __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ u_out,
    int B
) {
    int c_idx = blockIdx.x;
    int h = blockIdx.y; // 0..23
    int b = blockIdx.z;
    if (b >= B || h >= NemoChonkConfig::GDP_HEADS) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    int t0 = c_idx * NC_GDP_CHUNK_TOKS;
    if (t0 >= seq_len) return;
    int C = min(NC_GDP_CHUNK_TOKS, seq_len - t0);
    int S_LEN = C * 3; // 3..48 virtual Householder steps

    int tid = threadIdx.x;
    int wid = tid >> 5;  // 0..3
    int lane = tid & 31; // 0..31
    int g = lane >> 2;
    int t = lane & 3;

    __shared__ float s_g[NC_GDP_CHUNK_TOKS];
    __shared__ float s_g_step[NC_GDP_CHUNK_STEPS];
    __shared__ float s_beta[NC_GDP_CHUNK_STEPS];
    __shared__ __align__(16) __nv_bfloat16 s_kv[NC_GDP_CHUNK_STEPS][128]; // 12 KB
    __shared__ __align__(16) float s_A[NC_GDP_CHUNK_STEPS][NC_GDP_CHUNK_STEPS]; // 9 KB
    __shared__ __align__(16) __nv_bfloat16 s_T[NC_GDP_CHUNK_STEPS][64]; // 6 KB

    if (tid < C) {
        int tok = bos + t0 + tid;
        float dec = __bfloat162float(decay_beta[static_cast<size_t>(tok) * NemoChonkConfig::GDP_DECAY_BETA_DIM + h]);
        s_g[tid] = -expf(A_log[h]) * softplus_f(dec + dt_bias[h]);
    } else if (tid < NC_GDP_CHUNK_TOKS) {
        s_g[tid] = 0.0f;
    }
    if (tid < S_LEN) {
        int ti = tid / 3;
        int hh = tid - ti * 3;
        int tok = bos + t0 + ti;
        float bl = __bfloat162float(decay_beta[static_cast<size_t>(tok) * NemoChonkConfig::GDP_DECAY_BETA_DIM
                                               + NemoChonkConfig::GDP_DECAY_DIM + h * 3 + hh]);
        s_beta[tid] = sigmoid_f(bl);
    } else if (tid < NC_GDP_CHUNK_STEPS) {
        s_beta[tid] = 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            g_cum_out[static_cast<size_t>(bos + t0 + i) * NemoChonkConfig::GDP_HEADS + h] = acc;
            s_g_step[i * 3 + 0] = acc;
            s_g_step[i * 3 + 1] = acc;
            s_g_step[i * 3 + 2] = acc;
        }
        for (int u = S_LEN; u < NC_GDP_CHUNK_STEPS; ++u) s_g_step[u] = 0.0f;
    }
    __syncthreads();

    // L2-normalize Q[0..C-1] -> q_norm_out
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    for (int i = wid; i < C; i += 4) {
        int tok = bos + t0 + i;
        const __nv_bfloat16* qp = conv_out + static_cast<size_t>(tok) * NemoChonkConfig::GDP_CONV_DIM + h * 128;
        uint2 q2 = __ldg(reinterpret_cast<const uint2*>(qp + lane * 4));
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&q2);
        float2 f0 = __bfloat1622float2(qb[0]);
        float2 f1 = __bfloat1622float2(qb[1]);
        float q_inv = rsqrtf(warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y) + 1e-6f) * Q_SCALE;
        uint2 qo;
        __nv_bfloat162* qob = reinterpret_cast<__nv_bfloat162*>(&qo);
        qob[0] = __floats2bfloat162_rn(f0.x * q_inv, f0.y * q_inv);
        qob[1] = __floats2bfloat162_rn(f1.x * q_inv, f1.y * q_inv);
        *reinterpret_cast<uint2*>(q_norm_out + (static_cast<size_t>(tok) * NemoChonkConfig::GDP_HEADS + h) * 128 + lane * 4) = qo;
    }

    // L2-normalize K[0..S_LEN-1] -> s_kv (swizzled) & k_norm_out
    int ch = lane >> 1;
    int sub = (lane & 1) * 4;
    for (int u = wid; u < NC_GDP_CHUNK_STEPS; u += 4) {
        int sw_col = nc_swz128(u, ch) + sub;
        if (u < S_LEN) {
            int ti = u / 3;
            int hh = u - ti * 3;
            int tok = bos + t0 + ti;
            size_t g_step = static_cast<size_t>(tok) * 3 + hh;
            const __nv_bfloat16* kp = conv_out + static_cast<size_t>(tok) * NemoChonkConfig::GDP_CONV_DIM
                                    + NemoChonkConfig::GDP_Q_DIM + (h * 3 + hh) * 128;
            uint2 k2 = __ldg(reinterpret_cast<const uint2*>(kp + lane * 4));
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 f0 = __bfloat1622float2(kb[0]);
            float2 f1 = __bfloat1622float2(kb[1]);
            float k_inv = rsqrtf(warp_sum(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y) + 1e-6f);
            uint2 ko;
            __nv_bfloat162* kob = reinterpret_cast<__nv_bfloat162*>(&ko);
            kob[0] = __floats2bfloat162_rn(f0.x * k_inv, f0.y * k_inv);
            kob[1] = __floats2bfloat162_rn(f1.x * k_inv, f1.y * k_inv);
            *reinterpret_cast<uint2*>(&s_kv[u][sw_col]) = ko;
            *reinterpret_cast<uint2*>(k_norm_out + (g_step * NemoChonkConfig::GDP_HEADS + h) * 128 + lane * 4) = ko;
        } else {
            *reinterpret_cast<uint2*>(&s_kv[u][sw_col]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    // 1) KK^T [48, 48] via 3 warps of 16x48x128 Tensor Core GEMM -> build unit lower-triangular I + A
    if (wid < 3) {
        float kk_acc[6][4];
        nc_tc_gemm_16x48x128_nt(s_kv, wid * 16, s_kv, kk_acc, lane);
        int r0 = wid * 16 + g, r1 = r0 + 8;
        float b0 = s_beta[r0], g0 = s_g_step[r0];
        float b1 = s_beta[r1], g1 = s_g_step[r1];
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
            int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            auto setA = [&](int r, int c, float br, float gr, float dot) {
                if (r < S_LEN && c < r) s_A[r][c] = br * expf(fminf(gr - s_g_step[c], 0.0f)) * dot;
                else s_A[r][c] = (r == c) ? 1.0f : 0.0f;
            };
            setA(r0, c0, b0, g0, kk_acc[nt][0]);
            setA(r0, c1, b0, g0, kk_acc[nt][1]);
            setA(r1, c0, b1, g1, kk_acc[nt][2]);
            setA(r1, c1, b1, g1, kk_acc[nt][3]);
        }
    }
    __syncthreads();

    // 2) Exact 3-stage parallel Block-16 inversion of 48x48 unit lower-triangular (I + A) -> T in-place
    {
        // Step 1: Warps 0,1,2 invert diagonal 16x16 blocks A_00, A_11, A_22 in parallel
        if (wid < 3 && lane < 16) {
            int b_off = wid * 16;
            int j = b_off + lane;
            for (int ii = 1; ii < 16; ++ii) {
                int i = b_off + ii;
                float val = 0.0f;
                if (lane < ii) {
                    float acc = -s_A[i][j];
                    for (int mm = lane + 1; mm < ii; ++mm) {
                        acc -= s_A[i][b_off + mm] * s_A[b_off + mm][j];
                    }
                    val = acc;
                }
                __syncwarp(0x0000FFFFu);
                if (lane < ii) s_A[i][j] = val;
                __syncwarp(0x0000FFFFu);
            }
        }
        __syncthreads();

        // Step 2a: M_10 = -T_11 * A_10 -> s_A[0..15][16..31], M_21 = -T_22 * A_21 -> s_A[16..31][32..47]
        int pair = wid >> 1;
        int p_tid = tid & 63;
        int c_base = pair * 16;
        int r_base = c_base + 16;
        #pragma unroll
        for (int idx = p_tid; idx < 256; idx += 64) {
            int lr = idx >> 4, lc = idx & 15;
            float sum = 0.0f;
            for (int m = 0; m <= lr; ++m) sum = fmaf(s_A[r_base + lr][r_base + m], s_A[r_base + m][c_base + lc], sum);
            s_A[c_base + lr][r_base + lc] = -sum;
        }
        __syncthreads();

        // Step 2b: T_10 = M_10 * T_00 -> s_A[16..31][0..15], T_21 = M_21 * T_11 -> s_A[32..47][16..31]
        #pragma unroll
        for (int idx = p_tid; idx < 256; idx += 64) {
            int lr = idx >> 4, lc = idx & 15;
            float sum = 0.0f;
            for (int m = lc; m < 16; ++m) sum = fmaf(s_A[c_base + lr][r_base + m], s_A[c_base + m][c_base + lc], sum);
            s_A[r_base + lr][c_base + lc] = sum;
        }
        __syncthreads();

        // Step 3a: M_20 = -T_22 * A_20 -> s_A[0..15][32..47]
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int lr = idx >> 4, lc = idx & 15;
            float sum = 0.0f;
            for (int m = 0; m <= lr; ++m) sum = fmaf(s_A[32 + lr][32 + m], s_A[32 + m][lc], sum);
            s_A[lr][32 + lc] = -sum;
        }
        __syncthreads();

        // Step 3b: T_20 = M_20 * T_00 + M_21 * T_10 -> s_A[32..47][0..15] (M_21 untouched in s_A[16..31][32..47])
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            int lr = idx >> 4, lc = idx & 15;
            float sum = 0.0f;
            for (int m = lc; m < 16; ++m) sum = fmaf(s_A[lr][32 + m], s_A[m][lc], sum);
            for (int m = 0; m < 16; ++m) sum = fmaf(s_A[16 + lr][32 + m], s_A[16 + m][lc], sum);
            s_A[32 + lr][lc] = sum;
        }
        __syncthreads();
    }

    // 3) Pack lower-triangular T [48, 48] into swizzled BF16 s_T[48][64] & scale s_kv by beta * exp(g_cum)
    for (int idx = tid; idx < NC_GDP_CHUNK_STEPS * 6; idx += 128) {
        int r = idx / 6;
        int c_ch = idx - r * 6;
        int c8 = c_ch << 3;
        uint4 tv;
        __nv_bfloat162* tp = reinterpret_cast<__nv_bfloat162*>(&tv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col0 = c8 + 2 * j;
            int col1 = col0 + 1;
            float a0 = (col0 <= r) ? s_A[r][col0] : 0.0f;
            float a1 = (col1 <= r) ? s_A[r][col1] : 0.0f;
            tp[j] = __floats2bfloat162_rn(a0, a1);
        }
        *reinterpret_cast<uint4*>(&s_T[r][nc_swz64(r, c_ch)]) = tv;
    }
    for (int idx = tid; idx < NC_GDP_CHUNK_STEPS * 16; idx += 128) {
        int r = idx >> 4;
        int c_ch = idx & 15;
        float sc = (r < S_LEN) ? (s_beta[r] * expf(s_g_step[r])) : 0.0f;
        uint4 kv = *reinterpret_cast<const uint4*>(&s_kv[r][nc_swz128(r, c_ch)]);
        __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&kv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(kp[j]);
            kp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        }
        *reinterpret_cast<uint4*>(&s_kv[r][nc_swz128(r, c_ch)]) = kv;
    }
    __syncthreads();

    // 4) W[48, 128] = T[48, 48] @ (beta*exp(g)*K)[48, 128] -> w_out
    float acc128[16][4];
    if (wid < 3) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) acc128[nt][0] = acc128[nt][1] = acc128[nt][2] = acc128[nt][3] = 0.0f;
        nc_tc_gemm_16x128x48_nn_acc(s_T, wid * 16, s_kv, acc128, lane);
    }
    __syncthreads();
    if (wid < 3) {
        int r0 = wid * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c0 = nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&s_kv[r0][c0]) = __floats2bfloat162_rn(acc128[nt][0], acc128[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_kv[r1][c0]) = __floats2bfloat162_rn(acc128[nt][2], acc128[nt][3]);
        }
    }
    __syncthreads();
    size_t step_base = static_cast<size_t>(bos + t0) * 3;
    for (int idx = tid; idx < S_LEN * 16; idx += 128) {
        int r = idx >> 4, c_ch = idx & 15;
        *reinterpret_cast<uint4*>(w_out + ((step_base + r) * NemoChonkConfig::GDP_HEADS + h) * 128 + (c_ch << 3)) =
            *reinterpret_cast<const uint4*>(&s_kv[r][c_ch << 3]);
    }
    __syncthreads();

    // 5) Load (beta * V)[48, 64] into swizzled alias s_v[48][64] (reusing s_kv storage) -> U = T @ (beta*V)
    __nv_bfloat16 (*s_v)[64] = reinterpret_cast<__nv_bfloat16 (*)[64]>(&s_kv[0][0]);
    for (int idx = tid; idx < NC_GDP_CHUNK_STEPS * 8; idx += 128) {
        int r = idx >> 3, c_ch = idx & 7;
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (r < S_LEN) {
            int ti = r / 3;
            int hh = r - ti * 3;
            int tok = bos + t0 + ti;
            float sc = s_beta[r];
            vv = __ldg(reinterpret_cast<const uint4*>(
                conv_out + static_cast<size_t>(tok) * NemoChonkConfig::GDP_CONV_DIM
                + NemoChonkConfig::GDP_Q_DIM + NemoChonkConfig::GDP_K_DIM
                + (h * 3 + hh) * 64 + (c_ch << 3)));
            __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&vv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(vp[j]);
                vp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            }
        }
        *reinterpret_cast<uint4*>(&s_v[r][nc_swz64(r, c_ch)]) = vv;
    }
    __syncthreads();

    float acc64[8][4];
    if (wid < 3) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) acc64[nt][0] = acc64[nt][1] = acc64[nt][2] = acc64[nt][3] = 0.0f;
        nc_tc_gemm_16x64x48_nn_acc(s_T, wid * 16, s_v, acc64, lane);
    }
    __syncthreads();
    if (wid < 3) {
        int r0 = wid * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&s_v[r0][c0]) = __floats2bfloat162_rn(acc64[nt][0], acc64[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_v[r1][c0]) = __floats2bfloat162_rn(acc64[nt][2], acc64[nt][3]);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < S_LEN * 8; idx += 128) {
        int r = idx >> 3, c_ch = idx & 7;
        *reinterpret_cast<uint4*>(u_out + ((step_base + r) * NemoChonkConfig::GDP_HEADS + h) * 64 + (c_ch << 3)) =
            *reinterpret_cast<const uint4*>(&s_v[r][c_ch << 3]);
    }
}

struct GdpInterSmem {
    __nv_bfloat16 sH[32][128];                    // 8 KB
    __nv_bfloat16 sW[2][NC_GDP_CHUNK_STEPS][128]; // 24 KB
    __nv_bfloat16 sK[NC_GDP_CHUNK_STEPS][128];    // 12 KB
    __nv_bfloat16 sU[2][NC_GDP_CHUNK_STEPS][40];  // 7.68 KB (16B aligned stride=40)
    __nv_bfloat16 sVN[32][64];                    // 4 KB
    float sG[2][NC_GDP_CHUNK_TOKS];               // 128 B
};

// Warp-specialized 4-warp (2 compute + 2 DMA) cp.async pipelined GDP inter-chunk state scan
// Grid: (48 = 24 heads * 2 V-halves, B), Block: 128 threads
__global__ void __launch_bounds__(128)
nemochonk_gdp_cutlass_chunk_inter_state_kernel(
    const __nv_bfloat16* __restrict__ k_norm,    // [total_T * 3, 24, 128]
    const __nv_bfloat16* __restrict__ w_in,      // [total_T * 3, 24, 128]
    const __nv_bfloat16* __restrict__ u_in,      // [total_T * 3, 24, 64]
    const float* __restrict__ g_cum,             // [total_T, 24]
    float* __restrict__ ssm_states,              // [max_slots, 24, 64, 128] FP32
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cu_chunks,
    __nv_bfloat16* __restrict__ h_chunks_out,    // [total_chunks, 24, 64, 128]
    __nv_bfloat16* __restrict__ v_new_out,       // [total_T * 3, 24, 64]
    int B
) {
    int h = blockIdx.x >> 1;      // 0..23
    int v_half = blockIdx.x & 1;  // 0..1
    int v_base = v_half * 32;
    int b = blockIdx.y;
    if (b >= B || h >= NemoChonkConfig::GDP_HEADS) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    if (seq_len <= 0) return;

    int chunk_base = cu_chunks[b];
    int num_chunks = cu_chunks[b + 1] - chunk_base;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..1 = compute, 2..3 = DMA/prep
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int slot = state_slots[b];
    float* st_base = ssm_states + ((static_cast<size_t>(slot) * NemoChonkConfig::GDP_HEADS + h) * 64 + v_base) * 128;

    extern __shared__ __align__(16) uint8_t smem_bytes[];
    GdpInterSmem& sh = *reinterpret_cast<GdpInterSmem*>(smem_bytes);

    auto issue_wu_prefetch = [&](int stage, int c_idx, int mtid) {
        int ct0 = c_idx * NC_GDP_CHUNK_TOKS;
        int cC = min(NC_GDP_CHUNK_TOKS, seq_len - ct0);
        int cS = cC * 3;
        size_t s_base = static_cast<size_t>(bos + ct0) * 3;
        if (mtid < NC_GDP_CHUNK_TOKS) {
            sh.sG[stage][mtid] = (mtid < cC)
                ? g_cum[static_cast<size_t>(bos + ct0 + mtid) * NemoChonkConfig::GDP_HEADS + h]
                : 0.0f;
        }
        #pragma unroll
        for (int idx = mtid; idx < NC_GDP_CHUNK_STEPS * 16; idx += 64) {
            int r = idx >> 4, ch = idx & 15;
            int safe_r = (r < cS) ? r : 0;
            const void* src = w_in + ((s_base + safe_r) * NemoChonkConfig::GDP_HEADS + h) * 128 + (ch << 3);
            nc_cp_async_ca_16(&sh.sW[stage][r][nc_swz128(r, ch)], src, r < cS);
        }
        #pragma unroll
        for (int idx = mtid; idx < NC_GDP_CHUNK_STEPS * 4; idx += 64) {
            int r = idx >> 2, ch = idx & 3;
            int safe_r = (r < cS) ? r : 0;
            const void* src = u_in + ((s_base + safe_r) * NemoChonkConfig::GDP_HEADS + h) * 64 + v_base + (ch << 3);
            nc_cp_async_ca_16(&sh.sU[stage][r][ch << 3], src, r < cS);
        }
        nc_cp_async_commit();
    };

    float h_acc[16][4];
    const int r0 = wid * 16 + g;
    const int r1 = r0 + 8;

    if (wid < 2) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + 2 * t;
            float2 f0 = *reinterpret_cast<const float2*>(st_base + static_cast<size_t>(r0) * 128 + col);
            float2 f1 = *reinterpret_cast<const float2*>(st_base + static_cast<size_t>(r1) * 128 + col);
            h_acc[nt][0] = f0.x; h_acc[nt][1] = f0.y;
            h_acc[nt][2] = f1.x; h_acc[nt][3] = f1.y;
            *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r0][nc_swz128(r0, nt) + 2 * t]) = __floats2bfloat162_rn(f0.x, f0.y);
            *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r1][nc_swz128(r1, nt) + 2 * t]) = __floats2bfloat162_rn(f1.x, f1.y);
        }
    } else {
        issue_wu_prefetch(0, 0, tid - 64);
        nc_cp_async_wait_all();
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        const int t0 = c * NC_GDP_CHUNK_TOKS;
        const int C = min(NC_GDP_CHUNK_TOKS, seq_len - t0);
        const int S_LEN = C * 3;
        const size_t s_base = static_cast<size_t>(bos + t0) * 3;

        // --- PHASE 1 ---
        if (wid < 2) {
            float hw[6][4];
            nc_tc_gemm_16x48x128_nt(sh.sH, wid * 16, sh.sW[cur], hw, lane);
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                float vn00 = (c0 < S_LEN) ? (__bfloat162float(sh.sU[cur][c0][r0]) - hw[nt][0]) : 0.0f;
                float vn10 = (c0 < S_LEN) ? (__bfloat162float(sh.sU[cur][c0][r1]) - hw[nt][2]) : 0.0f;
                float vn01 = (c1 < S_LEN) ? (__bfloat162float(sh.sU[cur][c1][r0]) - hw[nt][1]) : 0.0f;
                float vn11 = (c1 < S_LEN) ? (__bfloat162float(sh.sU[cur][c1][r1]) - hw[nt][3]) : 0.0f;
                sh.sU[cur][c0][r0] = __float2bfloat16(vn00);
                sh.sU[cur][c0][r1] = __float2bfloat16(vn10);
                sh.sU[cur][c1][r0] = __float2bfloat16(vn01);
                sh.sU[cur][c1][r1] = __float2bfloat16(vn11);
                *reinterpret_cast<__nv_bfloat162*>(&sh.sVN[r0][nc_swz64(r0, nt) + 2 * t]) = __floats2bfloat162_rn(vn00, vn01);
                *reinterpret_cast<__nv_bfloat162*>(&sh.sVN[r1][nc_swz64(r1, nt) + 2 * t]) = __floats2bfloat162_rn(vn10, vn11);
            }
        } else {
            int mtid = tid - 64;
            // 1) Flush sH -> h_chunks_out[c] concurrently with GEMM 1
            __nv_bfloat16* hc_base = h_chunks_out + (((static_cast<size_t>(chunk_base + c) * NemoChonkConfig::GDP_HEADS + h) * 64 + v_base) * 128);
            #pragma unroll
            for (int idx = mtid; idx < 32 * 16; idx += 64) {
                int r = idx >> 4, ch = idx & 15;
                *reinterpret_cast<uint4*>(hc_base + static_cast<size_t>(r) * 128 + (ch << 3)) =
                    *reinterpret_cast<const uint4*>(&sh.sH[r][nc_swz128(r, ch)]);
            }
            // 2) Load & expf-scale k_norm[c] -> sh.sK concurrently with GEMM 1
            float g_last = sh.sG[cur][C - 1];
            #pragma unroll
            for (int idx = mtid; idx < NC_GDP_CHUNK_STEPS * 16; idx += 64) {
                int r = idx >> 4, ch = idx & 15;
                uint4 kv = make_uint4(0, 0, 0, 0);
                if (r < S_LEN) {
                    float sc = expf(fminf(g_last - sh.sG[cur][r / 3], 0.0f));
                    kv = __ldg(reinterpret_cast<const uint4*>(k_norm + ((s_base + r) * NemoChonkConfig::GDP_HEADS + h) * 128 + (ch << 3)));
                    __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(kp[j]);
                        kp[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                    }
                }
                *reinterpret_cast<uint4*>(&sh.sK[r][nc_swz128(r, ch)]) = kv;
            }
            // 3) Launch async prefetch of chunk c+1's W & U into nxt stage
            if (c + 1 < num_chunks) issue_wu_prefetch(nxt, c + 1, mtid);
        }
        __syncthreads();

        // --- PHASE 2 ---
        if (wid < 2) {
            float decay_last = expf(sh.sG[cur][C - 1]);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                h_acc[nt][0] *= decay_last; h_acc[nt][1] *= decay_last;
                h_acc[nt][2] *= decay_last; h_acc[nt][3] *= decay_last;
            }
            nc_tc_gemm_16x128x48_nn_acc(sh.sVN, wid * 16, sh.sK, h_acc, lane);
            if (c + 1 < num_chunks) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r0][nc_swz128(r0, nt) + 2 * t]) =
                        __floats2bfloat162_rn(h_acc[nt][0], h_acc[nt][1]);
                    *reinterpret_cast<__nv_bfloat162*>(&sh.sH[r1][nc_swz128(r1, nt) + 2 * t]) =
                        __floats2bfloat162_rn(h_acc[nt][2], h_acc[nt][3]);
                }
            }
        } else {
            int mtid = tid - 64;
            for (int idx = mtid; idx < S_LEN * 4; idx += 64) {
                int r = idx >> 2, ch = idx & 3;
                *reinterpret_cast<uint4*>(v_new_out + ((s_base + r) * NemoChonkConfig::GDP_HEADS + h) * 64 + v_base + (ch << 3)) =
                    *reinterpret_cast<const uint4*>(&sh.sU[cur][r][ch << 3]);
            }
            if (c + 1 < num_chunks) nc_cp_async_wait_all();
        }
        __syncthreads();
    }

    if (wid < 2) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col = nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(st_base + static_cast<size_t>(r0) * 128 + col) = make_float2(h_acc[nt][0], h_acc[nt][1]);
            *reinterpret_cast<float2*>(st_base + static_cast<size_t>(r1) * 128 + col) = make_float2(h_acc[nt][2], h_acc[nt][3]);
        }
    }
}

// Chunked GDP Output: y[i] = exp(g_cum[i]) * (H_chunk @ q[i]) + sum_{j<=3i+2} exp(g_cum[i]-g_cum[j/3]) * (q[i].k[j]) * v_new[j]
// Grid: (num_chunks, 24, B), Block: 128 threads (4 warps split V=64 -> 16 cols/warp, 40 KB static SMEM, 2 syncs!)
__global__ void __launch_bounds__(128)
nemochonk_gdp_cutlass_chunk_output_kernel(
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ v_new,
    const __nv_bfloat16* __restrict__ h_chunks,
    const float* __restrict__ g_cum,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cu_chunks,
    __nv_bfloat16* __restrict__ out,
    int B
) {
    int c_idx = blockIdx.x;
    int h = blockIdx.y; // 0..23
    int b = blockIdx.z;
    if (b >= B || h >= NemoChonkConfig::GDP_HEADS) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int seq_len = eos - bos;
    int t0 = c_idx * NC_GDP_CHUNK_TOKS;
    if (t0 >= seq_len) return;
    int C = min(NC_GDP_CHUNK_TOKS, seq_len - t0);
    int S_LEN = C * 3;
    int chunk_id = cu_chunks[b] + c_idx;
    size_t s_base = static_cast<size_t>(bos + t0) * 3;

    int tid = threadIdx.x;
    int wid = tid >> 5;  // 0..3 -> owns V cols [wid*16 .. wid*16+15]
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = g, r1 = g + 8;

    __shared__ __align__(16) __nv_bfloat16 sQ[16][128];                 // 4 KB
    __shared__ __align__(16) __nv_bfloat16 sK[NC_GDP_CHUNK_STEPS][128]; // 12 KB
    __shared__ __align__(16) __nv_bfloat16 sV[NC_GDP_CHUNK_STEPS][64];  // 6 KB
    __shared__ __align__(16) __nv_bfloat16 sH[64][128];                 // 16 KB
    __shared__ __align__(16) __nv_bfloat16 sS[16][64];                  // 2 KB
    __shared__ float sG[16];

    if (tid < NC_GDP_CHUNK_TOKS) {
        sG[tid] = (tid < C) ? g_cum[static_cast<size_t>(bos + t0 + tid) * NemoChonkConfig::GDP_HEADS + h] : 0.0f;
    }
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        uint4 qv = (r < C)
            ? __ldg(reinterpret_cast<const uint4*>(q_norm + (static_cast<size_t>(bos + t0 + r) * NemoChonkConfig::GDP_HEADS + h) * 128 + (ch << 3)))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][nc_swz128(r, ch)]) = qv;
    }
    for (int idx = tid; idx < NC_GDP_CHUNK_STEPS * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        uint4 kv = (r < S_LEN)
            ? __ldg(reinterpret_cast<const uint4*>(k_norm + ((s_base + r) * NemoChonkConfig::GDP_HEADS + h) * 128 + (ch << 3)))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sK[r][nc_swz128(r, ch)]) = kv;
    }
    for (int idx = tid; idx < NC_GDP_CHUNK_STEPS * 8; idx += 128) {
        int r = idx >> 3, ch = idx & 7;
        uint4 vv = (r < S_LEN)
            ? __ldg(reinterpret_cast<const uint4*>(v_new + ((s_base + r) * NemoChonkConfig::GDP_HEADS + h) * 64 + (ch << 3)))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sV[r][nc_swz64(r, ch)]) = vv;
    }
    const __nv_bfloat16* hp = h_chunks + (static_cast<size_t>(chunk_id) * NemoChonkConfig::GDP_HEADS + h) * 64 * 128;
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4, ch = idx & 15;
        *reinterpret_cast<uint4*>(&sH[r][nc_swz128(r, ch)]) =
            __ldg(reinterpret_cast<const uint4*>(hp + static_cast<size_t>(r) * 128 + (ch << 3)));
    }
    __syncthreads();

    // 1) All 4 warps compute their 16-col slice of inter-chunk output: exp(g[i]) * (Q[16, 128] @ H[wid*16..+15, 128]^T)
    float o_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    {
        int ld_a_row  = lane & 15;
        int ld_a_half = (lane >> 4) & 1;
        int ld_b_row  = lane & 7;
        int ld_b_half = (lane >> 3) & 1;
        int ld_b_nt   = lane >> 4;
        int h_row_base = wid * 16;

        #pragma unroll 4
        for (int kk = 0; kk < 128; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_a_row][nc_swz128(ld_a_row, ch_base + ld_a_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
            int br = h_row_base + ld_b_nt * 8 + ld_b_row;
            uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sH[br][nc_swz128(br, ch_base + ld_b_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[0][0]), "+f"(o_acc[0][1]), "+f"(o_acc[0][2]), "+f"(o_acc[0][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[1][0]), "+f"(o_acc[1][1]), "+f"(o_acc[1][2]), "+f"(o_acc[1][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        float eg0 = expf(sG[r0]);
        float eg1 = expf(sG[r1]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            o_acc[nt][0] *= eg0; o_acc[nt][1] *= eg0;
            o_acc[nt][2] *= eg1; o_acc[nt][3] *= eg1;
        }
    }

    // 2) Warp 0 computes causal decayed intra-chunk attention matrix sS[16, 48] = causal_exp(Q @ K^T)
    if (wid == 0) {
        float qk[6][4];
        nc_tc_gemm_16x48x128_nt(sQ, 0, sK, qk, lane);
        float g0 = sG[r0], g1 = sG[r1];
        int lim0 = r0 * 3 + 2;
        int lim1 = r1 * 3 + 2;
        #pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
            int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            float gc0 = sG[c0 / 3], gc1 = sG[c1 / 3];
            float v00 = (r0 < C && c0 <= lim0) ? (qk[nt][0] * expf(fminf(g0 - gc0, 0.0f))) : 0.0f;
            float v01 = (r0 < C && c1 <= lim0) ? (qk[nt][1] * expf(fminf(g0 - gc1, 0.0f))) : 0.0f;
            float v10 = (r1 < C && c0 <= lim1) ? (qk[nt][2] * expf(fminf(g1 - gc0, 0.0f))) : 0.0f;
            float v11 = (r1 < C && c1 <= lim1) ? (qk[nt][3] * expf(fminf(g1 - gc1, 0.0f))) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(&sS[r0][nc_swz64(r0, nt) + 2 * t]) = __floats2bfloat162_rn(v00, v01);
            *reinterpret_cast<__nv_bfloat162*>(&sS[r1][nc_swz64(r1, nt) + 2 * t]) = __floats2bfloat162_rn(v10, v11);
        }
    }
    __syncthreads();

    // 3) All 4 warps accumulate their 16-col slice of intra-chunk output: o_acc += sS[16, 48] @ sV[48, wid*16..+15]
    {
        int ld_a_row  = lane & 15;
        int ld_a_half = (lane >> 4) & 1;
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11;
        uint32_t a0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sS[ld_a_row][nc_swz64(ld_a_row, 0 + ld_a_half)]));
        uint32_t a1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sS[ld_a_row][nc_swz64(ld_a_row, 2 + ld_a_half)]));
        uint32_t a2_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sS[ld_a_row][nc_swz64(ld_a_row, 4 + ld_a_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a0_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a4), "=r"(a5), "=r"(a6), "=r"(a7) : "r"(a1_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a8), "=r"(a9), "=r"(a10), "=r"(a11) : "r"(a2_addr));

        int br0 = lane;
        int br1 = 32 + (lane & 15);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int v_ch = wid * 2 + nt;
            uint32_t b0, b1, b2, b3, b4, b5;
            uint32_t b0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[br0][nc_swz64(br0, v_ch)]));
            uint32_t b1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[br1][nc_swz64(br1, v_ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(b0_addr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b4), "=r"(b5) : "r"(b1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(a4), "r"(a5), "r"(a6), "r"(a7), "r"(b2), "r"(b3));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(a8), "r"(a9), "r"(a10), "r"(a11), "r"(b4), "r"(b5));
        }
    }

    // 4) Direct coalesced BF16x2 store to out[bos + t0 + r, h * 64 + wid * 16 + nt * 8 + 2 * t]
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        int col = h * 64 + wid * 16 + nt * 8 + 2 * t;
        if (r0 < C) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(bos + t0 + r0) * NemoChonkConfig::GDP_OUT_DIM + col) =
                __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
        }
        if (r1 < C) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(bos + t0 + r1) * NemoChonkConfig::GDP_OUT_DIM + col) =
                __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
        }
    }
}

// Mamba2-style grouped RMSNorm: RMSNorm(x * silu(gate), eps=1e-5) * w, group_size=64
__global__ void nemochonk_gdp_mamba2_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T || h >= NemoChonkConfig::GDP_HEADS) return;

    int d = threadIdx.x; // 0..63 (2 warps)
    int col = h * 64 + d;
    float xv = __bfloat162float(x[static_cast<size_t>(t) * NemoChonkConfig::GDP_OUT_DIM + col]);
    float gv = __bfloat162float(qkv_gate[static_cast<size_t>(t) * NemoChonkConfig::GDP_QKV_GATE_DIM + NemoChonkConfig::GDP_CONV_DIM + col]);
    float val = xv * silu_f(gv);

    __shared__ float sm[2];
    int wid = d >> 5;
    int lane = d & 31;
    float s = warp_sum(val * val);
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    float rstd = rsqrtf((sm[0] + sm[1]) * (1.0f / 64.0f) + NemoChonkConfig::RMS_EPS);
    out[static_cast<size_t>(t) * NemoChonkConfig::GDP_OUT_DIM + col] =
        __float2bfloat16(val * rstd * __bfloat162float(weight[col]));
}

__global__ void nemochonk_gdp_commit_conv_kernel(
    __nv_bfloat16* const* __restrict__ conv_states_ptrs,
    const __nv_bfloat16* const* __restrict__ conv_inter_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int l = blockIdx.y;
    int b = blockIdx.z;
    if (l >= NemoChonkConfig::NUM_GDP_LAYERS || b >= B) return;
    int cl = commit_lens[b];
    if (cl <= 0) return;
    if (cl > q_len) cl = q_len;
    int qi = cl - 1;
    int slot = state_slots[b];

    constexpr size_t ELEMS = static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * 3;
    __nv_bfloat16* dst = conv_states_ptrs[l] + static_cast<size_t>(slot) * ELEMS;
    const __nv_bfloat16* src = conv_inter_ptrs[l] + (static_cast<size_t>(b) * q_len + qi) * ELEMS;

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ELEMS) dst[idx] = src[idx];
}

__global__ void nemochonk_gdp_commit_ssm_kernel(
    float* const* __restrict__ ssm_states_ptrs,
    const float* const* __restrict__ ssm_inter_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int l = blockIdx.y;
    int b = blockIdx.z;
    if (l >= NemoChonkConfig::NUM_GDP_LAYERS || b >= B) return;
    int cl = commit_lens[b];
    if (cl <= 0) return;
    if (cl > q_len) cl = q_len;
    int qi = cl - 1;
    int slot = state_slots[b];

    constexpr size_t ELEMS4 = (static_cast<size_t>(NemoChonkConfig::GDP_HEADS) *
                               NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                               NemoChonkConfig::GDP_K_DIM_PER_HEAD) / 4;
    float4* dst = reinterpret_cast<float4*>(ssm_states_ptrs[l]) + static_cast<size_t>(slot) * ELEMS4;
    const float4* src = reinterpret_cast<const float4*>(ssm_inter_ptrs[l]) + (static_cast<size_t>(b) * q_len + qi) * ELEMS4;

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < ELEMS4) dst[idx] = src[idx];
}

// ============================================================================
// 4. DSA Sparse MQA Attention (16 Q / 1 KV, head_dim=256, NoPE, Top-2048 Indexer)
// ============================================================================

__global__ void nemochonk_dsa_kv_and_indexer_write_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ idx_kw,
    const __nv_bfloat16* __restrict__ idx_k_norm_w,
    const __nv_bfloat16* __restrict__ idx_k_norm_b,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_fp8_e4m3* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    const int32_t* __restrict__ slot_mapping,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t phys = slot_mapping[t];
    if (phys < 0) return;

    int d = threadIdx.x; // 0..255
    // 1) Write KV (256 BF16 each)
    const __nv_bfloat16* qkv_row = qkv + static_cast<size_t>(t) * NemoChonkConfig::DSA_QKV_DIM;
    k_cache[static_cast<size_t>(phys) * NemoChonkConfig::DSA_HEAD_DIM + d] = qkv_row[NemoChonkConfig::DSA_Q_DIM + d];
    v_cache[static_cast<size_t>(phys) * NemoChonkConfig::DSA_HEAD_DIM + d] = qkv_row[NemoChonkConfig::DSA_Q_DIM + NemoChonkConfig::DSA_KV_DIM + d];

    // 2) Indexer K LayerNorm(128, eps=1e-6) + FP8 E4M3 quantization with UE8M0 upward pow2 scale
    if (d < 128) {
        const __nv_bfloat16* k_row = idx_kw + static_cast<size_t>(t) * (NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS);
        float kv = __bfloat162float(k_row[d]);
        __shared__ float sm[4];
        int wid = d >> 5;
        int lane = d & 31;

        float s = warp_sum(kv);
        if (lane == 0) sm[wid] = s;
        __syncthreads();
        float mean = (sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f);

        float diff = kv - mean;
        float v = warp_sum(diff * diff);
        if (lane == 0) sm[wid] = v;
        __syncthreads();
        float rstd = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + NemoChonkConfig::INDEXER_NORM_EPS);

        float normed = __bfloat162float(__float2bfloat16(
            diff * rstd * __bfloat162float(idx_k_norm_w[d]) + __bfloat162float(idx_k_norm_b[d])));
        float am = warp_max(fabsf(normed));
        if (lane == 0) sm[wid] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        amax = fmaxf(amax, 1e-10f);
        float raw_scale = amax * (1.0f / 448.0f);
        uint32_t sbits = (__float_as_uint(raw_scale) + 0x007FFFFFu) & 0x7F800000u;
        float scale = __uint_as_float(sbits);
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float qf = fminf(fmaxf(normed * inv_scale, -448.0f), 448.0f);
        idx_k_cache[static_cast<size_t>(phys) * 128 + d] = __nv_fp8_e4m3(qf);
        if (d == 0) idx_k_scale[phys] = scale;
    }
}

// Compute lightning indexer scores for token chunk [t0, t0 + chunk_T)
// 100% coalesced 1-warp-per-key: 4 warps (128 threads) per block handle 4 keys;
// each lane loads uint32_t (4 contiguous FP8 bytes -> 1 single 128-byte cache line per warp!).
// Grid: (ceil(score_stride / 4), chunk_T), Block: 128 threads
__global__ void nemochonk_dsa_score_kernel(
    const __nv_bfloat16* __restrict__ idx_q,   // [T, 4, 128]
    const __nv_bfloat16* __restrict__ idx_kw,  // [T, 132]
    const __nv_fp8_e4m3* __restrict__ idx_k_cache,
    const float* __restrict__ idx_k_scale,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ q_seq_ids,
    const int32_t* __restrict__ q_positions,
    float* __restrict__ score_scratch, // [chunk_T, score_stride]
    int t0,
    int chunk_T,
    int max_blocks_per_seq,
    int score_stride
) {
    int ct = blockIdx.y;
    if (ct >= chunk_T) return;
    int t = t0 + ct;
    int qpos = q_positions[t];
    // topk2048 outputs 0..qpos directly when qpos < 2048 and never reads j > qpos
    if (qpos < NemoChonkConfig::DSA_INDEX_TOPK) return;
    if (blockIdx.x * 4 > qpos) return;

    __shared__ float sm_q[4][128];
    __shared__ float sm_w[4];
    constexpr float W_SCALE = 0.04419417382415922f; // 1.0f / sqrtf(4 * 128) = 1/sqrt(512)
    const __nv_bfloat16* q_row = idx_q + static_cast<size_t>(t) * 512;
    const __nv_bfloat16* kw_row = idx_kw + static_cast<size_t>(t) * 132;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        sm_q[i >> 7][i & 127] = __bfloat162float(q_row[i]);
    }
    if (threadIdx.x < 4) {
        sm_w[threadIdx.x] = __bfloat162float(kw_row[128 + threadIdx.x]) * W_SCALE;
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + wid;
    if (j >= score_stride) return;
    if (j > qpos) {
        if (lane == 0) score_scratch[static_cast<size_t>(ct) * score_stride + j] = -FLT_MAX;
        return;
    }

    int seq = q_seq_ids[t];
    int blk = block_tables[static_cast<size_t>(seq) * max_blocks_per_seq + (j >> 4)];
    int phys = blk * 16 + (j & 15);
    const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(idx_k_cache) + static_cast<size_t>(phys) * 32;
    float ks = __ldg(idx_k_scale + phys);
    uint32_t packed = __ldg(kp32 + lane);

    float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFu)) * ks;
    float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFu)) * ks;
    float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFu)) * ks;
    float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFu)) * ks;

    int d0 = lane * 4;
    float s0 = sm_q[0][d0] * k0 + sm_q[0][d0 + 1] * k1 + sm_q[0][d0 + 2] * k2 + sm_q[0][d0 + 3] * k3;
    float s1 = sm_q[1][d0] * k0 + sm_q[1][d0 + 1] * k1 + sm_q[1][d0 + 2] * k2 + sm_q[1][d0 + 3] * k3;
    float s2 = sm_q[2][d0] * k0 + sm_q[2][d0 + 1] * k1 + sm_q[2][d0 + 2] * k2 + sm_q[2][d0 + 3] * k3;
    float s3 = sm_q[3][d0] * k0 + sm_q[3][d0 + 1] * k1 + sm_q[3][d0 + 2] * k2 + sm_q[3][d0 + 3] * k3;

    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    s3 = warp_sum(s3);

    if (lane == 0) {
        float sc = sm_w[0] * fmaxf(s0, 0.0f) +
                   sm_w[1] * fmaxf(s1, 0.0f) +
                   sm_w[2] * fmaxf(s2, 0.0f) +
                   sm_w[3] * fmaxf(s3, 0.0f);
        score_scratch[static_cast<size_t>(ct) * score_stride + j] = sc;
    }
}

// Fast exact threshold-binary-search Top-2048 selector per query token
// Grid: chunk_T, Block: 512 threads (16 warps for higher memory-latency hiding on 75K-256K ctx)
__global__ void nemochonk_dsa_topk2048_kernel(
    const float* __restrict__ score_scratch, // [chunk_T, score_stride]
    const int32_t* __restrict__ q_positions,
    int32_t* __restrict__ topk_positions,    // [T, 2048]
    int t0,
    int chunk_T,
    int score_stride
) {
    int ct = blockIdx.x;
    if (ct >= chunk_T) return;
    int t = t0 + ct;
    int n_valid = q_positions[t] + 1;
    int32_t* out = topk_positions + static_cast<size_t>(t) * NemoChonkConfig::DSA_INDEX_TOPK;

    if (n_valid <= NemoChonkConfig::DSA_INDEX_TOPK) {
        for (int i = threadIdx.x; i < NemoChonkConfig::DSA_INDEX_TOPK; i += blockDim.x) {
            out[i] = (i < n_valid) ? i : -1;
        }
        return;
    }

    const float* sc = score_scratch + static_cast<size_t>(ct) * score_stride;
    __shared__ float sm_min[16];
    __shared__ float sm_max[16];
    __shared__ int32_t sm_cnt;

    float lo_l = FLT_MAX, hi_l = -FLT_MAX;
    for (int j = threadIdx.x; j < n_valid; j += blockDim.x) {
        float v = __ldg(sc + j);
        lo_l = fminf(lo_l, v);
        hi_l = fmaxf(hi_l, v);
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float wmin = lo_l, wmax = hi_l;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    }
    if (lane == 0) { sm_min[wid] = wmin; sm_max[wid] = wmax; }
    __syncthreads();
    if (wid == 0) {
        float mn = (lane < 16) ? sm_min[lane] : FLT_MAX;
        float mx = (lane < 16) ? sm_max[lane] : -FLT_MAX;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (lane == 0) { sm_min[0] = mn; sm_max[0] = mx; }
    }
    __syncthreads();

    float lo = sm_min[0];
    float hi = sm_max[0];
    // 24 iterations of binary search for the exact 2048th largest threshold
    for (int iter = 0; iter < 24; ++iter) {
        float mid = 0.5f * (lo + hi);
        int local_gt = 0;
        for (int j = threadIdx.x; j < n_valid; j += blockDim.x) {
            if (__ldg(sc + j) > mid) ++local_gt;
        }
        int wgt = local_gt;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) wgt += __shfl_xor_sync(0xffffffffu, wgt, o);
        if (threadIdx.x == 0) sm_cnt = 0;
        __syncthreads();
        if (lane == 0) atomicAdd(&sm_cnt, wgt);
        __syncthreads();
        if (sm_cnt > NemoChonkConfig::DSA_INDEX_TOPK) lo = mid;
        else hi = mid;
    }

    float thresh = hi;
    if (threadIdx.x == 0) sm_cnt = 0;
    __syncthreads();
    // Pass 1: collect strictly > thresh
    for (int j = threadIdx.x; j < n_valid; j += blockDim.x) {
        if (__ldg(sc + j) > thresh) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < NemoChonkConfig::DSA_INDEX_TOPK) out[pos] = j;
        }
    }
    __syncthreads();
    // Pass 2: fill remaining ties == thresh (or >= lo) up to 2048
    for (int j = threadIdx.x; j < n_valid; j += blockDim.x) {
        if (sm_cnt >= NemoChonkConfig::DSA_INDEX_TOPK) break;
        float v = __ldg(sc + j);
        if (v <= thresh && v >= lo) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < NemoChonkConfig::DSA_INDEX_TOPK) out[pos] = j;
        }
    }
    __syncthreads();
    int filled = sm_cnt;
    for (int i = filled + threadIdx.x; i < NemoChonkConfig::DSA_INDEX_TOPK; i += blockDim.x) {
        out[i] = -1;
    }
}

// Split-K FlashDecoding NoPE MQA Attention Pass 1 (SPLITS = 8)
// Grid: (16, T, 8), Block: 128 threads -> 128*T blocks saturating all SMs!
__global__ void nemochonk_dsa_mqa_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ q_seq_ids,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ topk_positions,
    float* __restrict__ splitk_m,
    float* __restrict__ splitk_l,
    float* __restrict__ splitk_acc,
    int T,
    int max_blocks_per_seq
) {
    constexpr int SPLITS = 8;
    int h = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (t >= T || h >= NemoChonkConfig::DSA_Q_HEADS || s >= SPLITS) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;
    int lane = tid & 31;

    constexpr float SCALE = 0.0625f; // 1.0f / sqrtf(256.0f)
    const __nv_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * NemoChonkConfig::DSA_QKV_DIM + h * 256;
    float q0 = __bfloat162float(q_ptr[tid]) * SCALE;
    float q1 = __bfloat162float(q_ptr[tid + 128]) * SCALE;

    int seq = q_seq_ids[t];
    int qpos = q_positions[t];
    const int32_t* bt = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* topk = topk_positions ? (topk_positions + static_cast<size_t>(t) * NemoChonkConfig::DSA_INDEX_TOPK) : nullptr;
    int n_steps = topk ? NemoChonkConfig::DSA_INDEX_TOPK : (qpos + 1);

    int chunk = (n_steps + SPLITS - 1) / SPLITS;
    int step_lo = s * chunk;
    int step_hi = min(step_lo + chunk, n_steps);

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    __shared__ float sm_red[4];

    for (int step = step_lo; step < step_hi; ++step) {
        int j = topk ? __ldg(topk + step) : step;
        if (j < 0 || j > qpos) continue;
        int blk = __ldg(bt + (j >> 4));
        int phys = blk * 16 + (j & 15);
        const __nv_bfloat16* kp = k_cache + static_cast<size_t>(phys) * 256;
        const __nv_bfloat16* vp = v_cache + static_cast<size_t>(phys) * 256;

        float part = q0 * __bfloat162float(__ldg(kp + tid)) + q1 * __bfloat162float(__ldg(kp + tid + 128));
        part = warp_sum(part);
        if (lane == 0) sm_red[wid] = part;
        __syncthreads();
        float score = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
        __syncthreads();

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc0 = acc0 * alpha + p * __bfloat162float(__ldg(vp + tid));
        acc1 = acc1 * alpha + p * __bfloat162float(__ldg(vp + tid + 128));
        m_i = m_new;
    }

    size_t sl_idx = (static_cast<size_t>(t) * NemoChonkConfig::DSA_Q_HEADS + h) * SPLITS + s;
    if (tid == 0) {
        splitk_m[sl_idx] = m_i;
        splitk_l[sl_idx] = l_i;
    }
    float* out_acc = splitk_acc + sl_idx * 256;
    out_acc[tid]       = acc0;
    out_acc[tid + 128] = acc1;
}

// Split-K FlashDecoding NoPE MQA Attention Pass 2 Reduce
// Grid: (16, T), Block: 128 threads
__global__ void nemochonk_dsa_mqa_reduce_kernel(
    const float* __restrict__ splitk_m,
    const float* __restrict__ splitk_l,
    const float* __restrict__ splitk_acc,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int SPLITS = 8;
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T || h >= NemoChonkConfig::DSA_Q_HEADS) return;
    int tid = threadIdx.x;

    size_t base = (static_cast<size_t>(t) * NemoChonkConfig::DSA_Q_HEADS + h) * SPLITS;
    float m_max = -FLT_MAX;
    float ms[SPLITS], ls[SPLITS];
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        ms[s] = splitk_m[base + s];
        ls[s] = splitk_l[base + s];
        if (ls[s] > 0.0f) m_max = fmaxf(m_max, ms[s]);
    }
    float l_tot = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        if (ls[s] > 0.0f) {
            float w = expf(ms[s] - m_max);
            l_tot += ls[s] * w;
            const float* sa = splitk_acc + (base + s) * 256;
            acc0 += sa[tid] * w;
            acc1 += sa[tid + 128] * w;
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __nv_bfloat16* o_ptr = out + static_cast<size_t>(t) * NemoChonkConfig::DSA_Q_DIM + h * 256;
    o_ptr[tid]       = __float2bfloat16(acc0 * inv_l);
    o_ptr[tid + 128] = __float2bfloat16(acc1 * inv_l);
}

// 16-Head Tensor Core Fused NoPE MQA Attention (16 Q / 1 KV, head_dim=256, scale=1/16)
// Uses sm_80+ ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16 + XOR-swizzled 40 KB SMEM + exp2f!
// Grid: T blocks, Block: 128 threads (4 warps split D=256 -> 64 cols/warp, BK=32 keys/tile).
__global__ void __launch_bounds__(128)
nemochonk_dsa_mqa_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ q_seq_ids,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ topk_positions,
    __nv_bfloat16* __restrict__ out,
    int T,
    int max_blocks_per_seq
) {
    constexpr int BK = 32;
    constexpr int N8_TILES = 8; // 8 * 8 = 64 output cols per warp (4 warps = 256)
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f; // (1 / sqrt(256)) * log2(e)

    int tok = blockIdx.x;
    if (tok >= T) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;  // 0..31
    int g = lane >> 2;    // 0..7
    int t_l = lane & 3;   // 0..3
    int d_base = wid * 64;

    __shared__ __align__(16) __nv_bfloat16 sQ[16][256]; // 8 KB
    __shared__ __align__(16) __nv_bfloat16 sK[BK][256]; // 16 KB
    __shared__ __align__(16) __nv_bfloat16 sV[BK][256]; // 16 KB
    __shared__ int32_t sm_phys[BK];

    // Load Q[16, 256] pre-scaled by SCALE_LOG2E into XOR-swizzled sQ
    const __nv_bfloat16* q_base = qkv + static_cast<size_t>(tok) * NemoChonkConfig::DSA_QKV_DIM;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int ch = idx & 31;
        uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_base + r * 256 + (ch << 3)));
        __nv_bfloat162* qb = reinterpret_cast<__nv_bfloat162*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(qb[j]);
            qb[j] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
        }
        *reinterpret_cast<uint4*>(&sQ[r][nc_swz256(r, ch)]) = qv;
    }

    int seq = q_seq_ids[tok];
    int qpos = q_positions[tok];
    const int32_t* bt = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* topk = topk_positions ? (topk_positions + static_cast<size_t>(tok) * NemoChonkConfig::DSA_INDEX_TOPK) : nullptr;
    int n_steps = topk ? NemoChonkConfig::DSA_INDEX_TOPK : (qpos + 1);

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[N8_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N8_TILES; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    int ld_q_row  = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row  = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt   = lane >> 4;

    for (int base = 0; base < n_steps; base += BK) {
        if (tid < BK) {
            int step = base + tid;
            int j = (step < n_steps) ? (topk ? __ldg(topk + step) : step) : -1;
            sm_phys[tid] = (j >= 0 && j <= qpos) ? (__ldg(bt + (j >> 4)) * 16 + (j & 15)) : -1;
        }
        __syncthreads();

        // Cooperative 16B coalesced load of K & V into XOR-swizzled SMEM
        for (int idx = tid; idx < BK * 32; idx += 128) {
            int r = idx >> 5;
            int ch = idx & 31;
            int phys = sm_phys[r];
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (phys >= 0) {
                size_t off = static_cast<size_t>(phys) * 256 + (ch << 3);
                kv = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                vv = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
            }
            *reinterpret_cast<uint4*>(&sK[r][nc_swz256(r, ch)]) = kv;
            *reinterpret_cast<uint4*>(&sV[r][nc_swz256(r, ch)]) = vv;
        }
        __syncthreads();

        // 1) S[16, 32] = sQ @ sK^T via ldmatrix.x4 + mma.m16n8k16
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};
        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_q_row][nc_swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][nc_swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][nc_swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        // 2) Register-resident validity mask + online softmax via single-cycle exp2f
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + 2 * t_l;
            int c1 = c0 + 1;
            if (sm_phys[c0] < 0) { s0[nt] = -FLT_MAX; s2[nt] = -FLT_MAX; }
            if (sm_phys[c1] < 0) { s1[nt] = -FLT_MAX; s3[nt] = -FLT_MAX; }
            rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
            rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

        float m_new_lo = fmaxf(m_lo, rmax_lo);
        float m_new_hi = fmaxf(m_hi, rmax_hi);
        float alpha_lo = (rmax_lo == -FLT_MAX) ? 1.0f : ((m_lo == -FLT_MAX) ? 0.0f : exp2f(m_lo - m_new_lo));
        float alpha_hi = (rmax_hi == -FLT_MAX) ? 1.0f : ((m_hi == -FLT_MAX) ? 0.0f : exp2f(m_hi - m_new_hi));

        float p0[4], p1[4], p2[4], p3[4];
        float rsum_lo = 0.0f, rsum_hi = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p0[nt] = (s0[nt] == -FLT_MAX) ? 0.0f : exp2f(s0[nt] - m_new_lo);
            p1[nt] = (s1[nt] == -FLT_MAX) ? 0.0f : exp2f(s1[nt] - m_new_lo);
            p2[nt] = (s2[nt] == -FLT_MAX) ? 0.0f : exp2f(s2[nt] - m_new_hi);
            p3[nt] = (s3[nt] == -FLT_MAX) ? 0.0f : exp2f(s3[nt] - m_new_hi);
            rsum_lo += p0[nt] + p1[nt];
            rsum_hi += p2[nt] + p3[nt];
        }
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O[16, 64] += P[16, 32] @ sV[32, 64] via ldmatrix.x4.trans + mma.m16n8k16
        uint32_t pa0 = nc_pack_bf16x2(p0[0], p1[0]), pa1 = nc_pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = nc_pack_bf16x2(p0[1], p1[1]), pa3 = nc_pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = nc_pack_bf16x2(p0[2], p1[2]), pb1 = nc_pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = nc_pack_bf16x2(p0[3], p1[3]), pb3 = nc_pack_bf16x2(p2[3], p3[3]);

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][nc_swz256(lane, v_ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vb_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pb0), "r"(pb1), "r"(pb2), "r"(pb3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    __nv_bfloat16* o_lo = out + static_cast<size_t>(tok) * NemoChonkConfig::DSA_Q_DIM + g * 256;
    __nv_bfloat16* o_hi = out + static_cast<size_t>(tok) * NemoChonkConfig::DSA_Q_DIM + (g + 8) * 256;
    #pragma unroll
    for (int nt = 0; nt < N8_TILES; ++nt) {
        int c0 = d_base + nt * 8 + 2 * t_l;
        *reinterpret_cast<__nv_bfloat162*>(o_lo + c0) = __floats2bfloat162_rn(o_acc[nt][0] * inv_lo, o_acc[nt][1] * inv_lo);
        *reinterpret_cast<__nv_bfloat162*>(o_hi + c0) = __floats2bfloat162_rn(o_acc[nt][2] * inv_hi, o_acc[nt][3] * inv_hi);
    }
}

// ============================================================================
// 5. Latent MXFP4 MoE (512E, Top-10, latent=768, inter=4096, clamped ReLU2)
// ============================================================================

// Router Top-10: 1 block (128 threads = 4 warps) per token; 4 experts/thread -> 512 experts
__global__ void nemochonk_moe_route_topk10_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;

    const float* lr = logits + static_cast<size_t>(t) * NemoChonkConfig::NUM_EXPERTS;
    __shared__ float sm_keys[NemoChonkConfig::NUM_EXPERTS];
    __shared__ float sm_scores[NemoChonkConfig::NUM_EXPERTS];
    __shared__ float sm_best_val[4];
    __shared__ int32_t sm_best_id[4];
    __shared__ int32_t sm_ids[NemoChonkConfig::TOP_K];
    __shared__ float sm_w[NemoChonkConfig::TOP_K];

    for (int e = threadIdx.x; e < NemoChonkConfig::NUM_EXPERTS; e += blockDim.x) {
        float sc = sigmoid_f(lr[e]);
        sm_scores[e] = sc;
        sm_keys[e] = sc + (router_biases ? router_biases[e] : 0.0f);
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < NemoChonkConfig::TOP_K; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = NemoChonkConfig::NUM_EXPERTS;
        for (int e = threadIdx.x; e < NemoChonkConfig::NUM_EXPERTS; e += blockDim.x) {
            float v = sm_keys[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_best_val[wid] = bv;
            sm_best_id[wid] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float fv = sm_best_val[0];
            int32_t fi = sm_best_id[0];
            for (int w = 1; w < 4; ++w) {
                if (sm_best_val[w] > fv || (sm_best_val[w] == fv && sm_best_id[w] < fi)) {
                    fv = sm_best_val[w];
                    fi = sm_best_id[w];
                }
            }
            sm_ids[k] = fi;
            sm_w[k] = sm_scores[fi];
            sm_keys[fi] = -FLT_MAX;
        }
        __syncthreads();
    }

    if (threadIdx.x < NemoChonkConfig::TOP_K) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < NemoChonkConfig::TOP_K; ++k) sum += sm_w[k];
        float norm_scale = (sum > 0.0f) ? (NemoChonkConfig::ROUTED_SCALE / sum) : 0.0f;
        topk_ids[static_cast<size_t>(t) * NemoChonkConfig::TOP_K + threadIdx.x] = sm_ids[threadIdx.x];
        topk_weights[static_cast<size_t>(t) * NemoChonkConfig::TOP_K + threadIdx.x] = sm_w[threadIdx.x] * norm_scale;
    }
}

// MXFP4 W1 [512, 4096, 384] + UE8M0 [512, 4096, 24] + clamped_relu2(16.0)
// Grid: (4096/8 = 512, T * 10), Block: 256 threads (8 warps, 1 warp per output row)
__global__ void nemochonk_moe_mxfp4_w1_kernel(
    const __nv_bfloat16* __restrict__ latent_in, // [T, 768]
    const uint8_t* __restrict__ w1_mxfp4,        // [512, 4096, 384]
    const uint8_t* __restrict__ w1_scale,        // [512, 4096, 24]
    const int32_t* __restrict__ topk_ids,        // [T * 10]
    __nv_bfloat16* __restrict__ mid_out,         // [T * 10, 4096]
    int T
) {
    int tk = blockIdx.y;
    if (tk >= T * NemoChonkConfig::TOP_K) return;
    int t = tk / NemoChonkConfig::TOP_K;
    int eid = topk_ids[tk];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ __half2 sm_x[NemoChonkConfig::LATENT_DIM / 2]; // 384 half2 = 1.5 KB
    load_bf16_to_perm_h2_smem(latent_in + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM,
                              sm_x, NemoChonkConfig::LATENT_DIM, threadIdx.x, blockDim.x);
    __syncthreads();

    if (row >= NemoChonkConfig::MOE_INTER || eid < 0 || eid >= NemoChonkConfig::NUM_EXPERTS) return;

    const size_t row_idx = static_cast<size_t>(eid) * NemoChonkConfig::MOE_INTER + row;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_mxfp4 + row_idx * NemoChonkConfig::MOE_W1_PACKED_COLS);
    const uint8_t* sp = w1_scale + row_idx * NemoChonkConfig::MOE_W1_SCALE_COLS;

    float acc = 0.0f;
    // 24 blocks of 32 along K=768 -> lanes 0..23 each handle 1 block!
    if (lane < NemoChonkConfig::MOE_W1_SCALE_COLS) {
        uint4 p = __ldg(wp + lane);
        float sc = ue8m0_to_f32(__ldg(sp + lane));
        acc = dot_e2m1_block32_h2(p, sm_x + lane * 16) * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float y = clamped_relu2_f(acc, NemoChonkConfig::CLAMP_RELU2_SCALE,
                                  1.0f / NemoChonkConfig::CLAMP_RELU2_SCALE);
        mid_out[static_cast<size_t>(tk) * NemoChonkConfig::MOE_INTER + row] = __float2bfloat16(y);
    }
}

// MXFP4 W2 [512, 768, 2048] + UE8M0 [512, 768, 128] -> exact FP32 [T * 10, 768] (ZERO atomics, deterministic!)
// Grid: (768/8 = 96, T * 10), Block: 256 threads (8 warps, 1 warp per output row)
__global__ void nemochonk_moe_mxfp4_w2_f32_kernel(
    const __nv_bfloat16* __restrict__ mid_in, // [T * 10, 4096]
    const uint8_t* __restrict__ w2_mxfp4,     // [512, 768, 2048]
    const uint8_t* __restrict__ w2_scale,     // [512, 768, 128]
    const int32_t* __restrict__ topk_ids,     // [T * 10]
    float* __restrict__ w2_out_f32,           // [T * 10, 768]
    int T
) {
    int tk = blockIdx.y;
    if (tk >= T * NemoChonkConfig::TOP_K) return;
    int eid = topk_ids[tk];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ __half2 sm_x[NemoChonkConfig::MOE_INTER / 2]; // 8 KB
    load_bf16_to_perm_h2_smem(mid_in + static_cast<size_t>(tk) * NemoChonkConfig::MOE_INTER,
                              sm_x, NemoChonkConfig::MOE_INTER, threadIdx.x, blockDim.x);
    __syncthreads();

    if (row >= NemoChonkConfig::LATENT_DIM || eid < 0 || eid >= NemoChonkConfig::NUM_EXPERTS) return;

    const size_t row_idx = static_cast<size_t>(eid) * NemoChonkConfig::LATENT_DIM + row;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_mxfp4 + row_idx * NemoChonkConfig::MOE_W2_PACKED_COLS);
    const uint8_t* sp = w2_scale + row_idx * NemoChonkConfig::MOE_W2_SCALE_COLS;

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int blk = it * 32 + lane;
        uint4 p = __ldg(wp + blk);
        float sc = ue8m0_to_f32(__ldg(sp + blk));
        acc += dot_e2m1_block32_h2(p, sm_x + blk * 16) * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        w2_out_f32[static_cast<size_t>(tk) * NemoChonkConfig::LATENT_DIM + row] = acc;
    }
}

// Deterministic zero-atomic Top-10 FP32 weighted reduce (strict order k=0..9) + fused RMSNorm -> BF16 [T, 768]
// Grid: T blocks, Block: 256 threads
__global__ void nemochonk_moe_reduce_f32_norm_kernel(
    const float* __restrict__ w2_out_f32,     // [T * 10, 768]
    const float* __restrict__ topk_weights,   // [T * 10]
    const __nv_bfloat16* __restrict__ norm_w, // [768]
    __nv_bfloat16* __restrict__ latent_out,   // [T, 768]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255

    __shared__ float sm_w[NemoChonkConfig::TOP_K];
    __shared__ float sm_ss[8];
    if (tid < NemoChonkConfig::TOP_K) sm_w[tid] = topk_weights[t * NemoChonkConfig::TOP_K + tid];
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < NemoChonkConfig::TOP_K; ++k) {
        const float* row = w2_out_f32 + static_cast<size_t>(t * NemoChonkConfig::TOP_K + k) * NemoChonkConfig::LATENT_DIM;
        float w = sm_w[k];
        a0 += __ldg(row + tid)       * w;
        a1 += __ldg(row + tid + 256) * w;
        a2 += __ldg(row + tid + 512) * w;
    }

    int wid = tid >> 5;
    int lane = tid & 31;
    float ss = warp_sum(a0 * a0 + a1 * a1 + a2 * a2);
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sm_ss[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sm_ss[0] = rsqrtf(tot * (1.0f / static_cast<float>(NemoChonkConfig::LATENT_DIM)) + NemoChonkConfig::RMS_EPS);
    }
    __syncthreads();
    float rstd = sm_ss[0];

    __nv_bfloat16* dst = latent_out + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM;
    dst[tid]       = __float2bfloat16(a0 * rstd * __bfloat162float(__ldg(norm_w + tid)));
    dst[tid + 256] = __float2bfloat16(a1 * rstd * __bfloat162float(__ldg(norm_w + tid + 256)));
    dst[tid + 512] = __float2bfloat16(a2 * rstd * __bfloat162float(__ldg(norm_w + tid + 512)));
}

// MXFP4 W2 [512, 768, 2048] + UE8M0 [512, 768, 128] -> weighted atomicAdd into accum_f32 [T, 768]
// Grid: (768/8 = 96, T * 10), Block: 256 threads (8 warps, 1 warp per output row)
__global__ void nemochonk_moe_mxfp4_w2_kernel(
    const __nv_bfloat16* __restrict__ mid_in, // [T * 10, 4096]
    const uint8_t* __restrict__ w2_mxfp4,     // [512, 768, 2048]
    const uint8_t* __restrict__ w2_scale,     // [512, 768, 128]
    const int32_t* __restrict__ topk_ids,     // [T * 10]
    const float* __restrict__ topk_weights,   // [T * 10]
    float* __restrict__ accum_f32,            // [T, 768]
    int T
) {
    int tk = blockIdx.y;
    if (tk >= T * NemoChonkConfig::TOP_K) return;
    int t = tk / NemoChonkConfig::TOP_K;
    int eid = topk_ids[tk];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ __half2 sm_x[NemoChonkConfig::MOE_INTER / 2]; // 2048 half2 = 8 KB
    load_bf16_to_perm_h2_smem(mid_in + static_cast<size_t>(tk) * NemoChonkConfig::MOE_INTER,
                              sm_x, NemoChonkConfig::MOE_INTER, threadIdx.x, blockDim.x);
    __syncthreads();

    if (row >= NemoChonkConfig::LATENT_DIM || eid < 0 || eid >= NemoChonkConfig::NUM_EXPERTS) return;

    const size_t row_idx = static_cast<size_t>(eid) * NemoChonkConfig::LATENT_DIM + row;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_mxfp4 + row_idx * NemoChonkConfig::MOE_W2_PACKED_COLS);
    const uint8_t* sp = w2_scale + row_idx * NemoChonkConfig::MOE_W2_SCALE_COLS;

    float acc = 0.0f;
    // 128 blocks of 32 along K=4096 -> 4 blocks per lane!
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int blk = it * 32 + lane;
        uint4 p = __ldg(wp + blk);
        float sc = ue8m0_to_f32(__ldg(sp + blk));
        acc += dot_e2m1_block32_h2(p, sm_x + blk * 16) * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float w = topk_weights[tk];
        atomicAdd(accum_f32 + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM + row, acc * w);
    }
}

// ============================================================================
// 5b. High-Speed Grouped MXFP4 MoE (Prefill TC GEMM + Zero-Sync Grouped Decode)
// ============================================================================

__global__ void nemochonk_moe_count_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int n_pairs
) {
    __shared__ int32_t sm_c[NemoChonkConfig::NUM_EXPERTS];
    for (int e = threadIdx.x; e < NemoChonkConfig::NUM_EXPERTS; e += blockDim.x) sm_c[e] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pairs; i += gridDim.x * blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < NemoChonkConfig::NUM_EXPERTS) atomicAdd(&sm_c[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NemoChonkConfig::NUM_EXPERTS; e += blockDim.x) {
        int c = sm_c[e];
        if (c > 0) atomicAdd(&expert_counts[e], c);
    }
}

__global__ void nemochonk_moe_prefix_sum_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_write_pos,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ num_active
) {
    if (threadIdx.x != 0) return;
    int off = 0;
    int na = 0;
    for (int e = 0; e < NemoChonkConfig::NUM_EXPERTS; ++e) {
        int c = expert_counts[e];
        expert_offsets[e] = off;
        expert_write_pos[e] = off;
        if (c > 0) active_experts[na++] = e;
        off += c;
    }
    expert_offsets[NemoChonkConfig::NUM_EXPERTS] = off;
    num_active[0] = na;
}

__global__ void nemochonk_moe_scatter_indices_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_write_pos,
    int32_t* __restrict__ sorted_tk,
    int32_t* __restrict__ sorted_t,
    int32_t* __restrict__ inv_perm,
    int n_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    int e = topk_ids[i];
    if (e < 0 || e >= NemoChonkConfig::NUM_EXPERTS) return;
    int dst = atomicAdd(&expert_write_pos[e], 1);
    sorted_tk[dst] = i;
    sorted_t[dst] = i / NemoChonkConfig::TOP_K;
    if (inv_perm != nullptr) inv_perm[i] = dst;
}

__global__ void nemochonk_moe_gather_latent_kernel(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ sorted_t,
    __nv_bfloat16* __restrict__ grouped_in,
    int n_pairs
) {
    int pos = blockIdx.x;
    if (pos >= n_pairs) return;
    int t = sorted_t[pos];
    const uint4* src4 = reinterpret_cast<const uint4*>(latent_in + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM);
    uint4* dst4 = reinterpret_cast<uint4*>(grouped_in + static_cast<size_t>(pos) * NemoChonkConfig::LATENT_DIM);
    constexpr int N4 = NemoChonkConfig::LATENT_DIM / 8; // 96
    for (int i = threadIdx.x; i < N4; i += blockDim.x) {
        dst4[i] = __ldg(src4 + i);
    }
}

// Batch-dequantize up to 16 active MXFP4 experts [rows, K] -> BF16 [n_batch, rows, K] in 1 launch!
// 1 thread handles 1 block of 32 weights (uint4 packed + 1 UE8M0 scale -> 4x uint4 BF16 stores).
__global__ void nemochonk_dequant_mxfp4_batch_kernel(
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ batch_eids,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_batch,
    int rows,
    int K
) {
    int k_blocks = K >> 5;
    size_t blks_per_expert = static_cast<size_t>(rows) * k_blocks;
    size_t total_blks = static_cast<size_t>(n_batch) * blks_per_expert;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blks) return;

    int bi = static_cast<int>(idx / blks_per_expert);
    size_t rem = idx - static_cast<size_t>(bi) * blks_per_expert;
    int eid = batch_eids[bi];

    size_t src_blk = static_cast<size_t>(eid) * blks_per_expert + rem;
    uint4 p = __ldg(reinterpret_cast<const uint4*>(w_mxfp4) + src_blk);
    float sc = ue8m0_to_f32(__ldg(w_scale + src_blk));

    auto store8 = [&](uint32_t wv, uint4* dst4) {
        __half2 h04, h15, h26, h37;
        unpack_e2m1x8_to_h2x4(wv, h04, h15, h26, h37);
        float2 f04 = __half22float2(h04);
        float2 f15 = __half22float2(h15);
        float2 f26 = __half22float2(h26);
        float2 f37 = __half22float2(h37);
        __nv_bfloat162 b[4];
        b[0] = __floats2bfloat162_rn(f04.x * sc, f15.x * sc);
        b[1] = __floats2bfloat162_rn(f26.x * sc, f37.x * sc);
        b[2] = __floats2bfloat162_rn(f04.y * sc, f15.y * sc);
        b[3] = __floats2bfloat162_rn(f26.y * sc, f37.y * sc);
        *dst4 = *reinterpret_cast<const uint4*>(b);
    };

    uint4* dst_base = reinterpret_cast<uint4*>(out_bf16) + idx * 4;
    store8(p.x, dst_base + 0);
    store8(p.y, dst_base + 1);
    store8(p.z, dst_base + 2);
    store8(p.w, dst_base + 3);
}

__global__ void nemochonk_moe_scatter_accum_kernel(
    const __nv_bfloat16* __restrict__ grouped_out, // [n_pairs, 768]
    const int32_t* __restrict__ sorted_tk,         // [n_pairs]
    const float* __restrict__ topk_weights,        // [n_pairs]
    float* __restrict__ accum_f32,                 // [T, 768]
    int n_pairs
) {
    int pos = blockIdx.x;
    if (pos >= n_pairs) return;
    int tk = sorted_tk[pos];
    int t = tk / NemoChonkConfig::TOP_K;
    float w = topk_weights[tk];
    const __nv_bfloat16* src = grouped_out + static_cast<size_t>(pos) * NemoChonkConfig::LATENT_DIM;
    float* dst = accum_f32 + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM;
    for (int d = threadIdx.x; d < NemoChonkConfig::LATENT_DIM; d += blockDim.x) {
        atomicAdd(dst + d, __bfloat162float(src[d]) * w);
    }
}

// Zero-atomic fused Top-10 weighted gather-reduce + RMSNorm(768) -> latent_out[T, 768] BF16!
// Grid: T blocks, Block: 256 threads (each thread handles 3 dims: d, d+256, d+512)
__global__ void nemochonk_moe_reduce_norm_kernel(
    const __nv_bfloat16* __restrict__ grouped_out, // [T * 10, 768]
    const int32_t* __restrict__ inv_perm,          // [T * 10] tk -> sorted pos
    const float* __restrict__ topk_weights,        // [T * 10]
    const __nv_bfloat16* __restrict__ norm_w,      // [768]
    __nv_bfloat16* __restrict__ latent_out,        // [T, 768]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255

    __shared__ int32_t sm_pos[NemoChonkConfig::TOP_K];
    __shared__ float sm_w[NemoChonkConfig::TOP_K];
    __shared__ float sm_ss[8];
    if (tid < NemoChonkConfig::TOP_K) {
        int tk = t * NemoChonkConfig::TOP_K + tid;
        sm_pos[tid] = inv_perm[tk];
        sm_w[tid] = topk_weights[tk];
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < NemoChonkConfig::TOP_K; ++k) {
        const __nv_bfloat16* row = grouped_out + static_cast<size_t>(sm_pos[k]) * NemoChonkConfig::LATENT_DIM;
        float w = sm_w[k];
        a0 += __bfloat162float(__ldg(row + tid))       * w;
        a1 += __bfloat162float(__ldg(row + tid + 256)) * w;
        a2 += __bfloat162float(__ldg(row + tid + 512)) * w;
    }

    int wid = tid >> 5;
    int lane = tid & 31;
    float ss = warp_sum(a0 * a0 + a1 * a1 + a2 * a2);
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sm_ss[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sm_ss[0] = rsqrtf(tot * (1.0f / static_cast<float>(NemoChonkConfig::LATENT_DIM)) + NemoChonkConfig::RMS_EPS);
    }
    __syncthreads();
    float rstd = sm_ss[0];

    __nv_bfloat16* dst = latent_out + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM;
    dst[tid]       = __float2bfloat16(a0 * rstd * __bfloat162float(__ldg(norm_w + tid)));
    dst[tid + 256] = __float2bfloat16(a1 * rstd * __bfloat162float(__ldg(norm_w + tid + 256)));
    dst[tid + 512] = __float2bfloat16(a2 * rstd * __bfloat162float(__ldg(norm_w + tid + 512)));
}

// Zero-sync CUDA-graph-safe Grouped MXFP4 W1 for decode/verify (T >= 2):
// Reads W1 row ONCE per active expert and dots against chunks of up to 4 sharing tokens!
// Grid: (MOE_INTER/8 = 512, min(512, T * 10)), Block: 256 threads
__global__ void nemochonk_moe_mxfp4_w1_grouped_decode_kernel(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* __restrict__ w1_mxfp4,
    const uint8_t* __restrict__ w1_scale,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ sorted_t,
    __nv_bfloat16* __restrict__ mid_out
) {
    constexpr int M_CHUNK = 4;
    int a = blockIdx.y;
    if (a >= num_active[0]) return;
    int eid = active_experts[a];
    int off = expert_offsets[eid];
    int end = expert_offsets[eid + 1];
    int cnt = end - off;
    if (cnt <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ __half2 sm_x[M_CHUNK][NemoChonkConfig::LATENT_DIM / 2]; // 4 * 1.5 KB = 6 KB
    const size_t row_idx = static_cast<size_t>(eid) * NemoChonkConfig::MOE_INTER + row;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_mxfp4 + row_idx * NemoChonkConfig::MOE_W1_PACKED_COLS);
    const uint8_t* sp = w1_scale + row_idx * NemoChonkConfig::MOE_W1_SCALE_COLS;

    // Load weight block ONCE into registers across all token chunks for this expert!
    uint4 w_blk{};
    float w_sc = 0.0f;
    if (row < NemoChonkConfig::MOE_INTER && lane < NemoChonkConfig::MOE_W1_SCALE_COLS) {
        w_blk = __ldg(wp + lane);
        w_sc = ue8m0_to_f32(__ldg(sp + lane));
    }

    for (int c0 = 0; c0 < cnt; c0 += M_CHUNK) {
        int mc = min(M_CHUNK, cnt - c0);
        for (int m = 0; m < mc; ++m) {
            int t = sorted_t[off + c0 + m];
            load_bf16_to_perm_h2_smem(latent_in + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM,
                                      sm_x[m], NemoChonkConfig::LATENT_DIM, threadIdx.x, blockDim.x);
        }
        __syncthreads();

        if (row < NemoChonkConfig::MOE_INTER) {
            #pragma unroll
            for (int m = 0; m < M_CHUNK; ++m) {
                if (m >= mc) break;
                float acc = (lane < NemoChonkConfig::MOE_W1_SCALE_COLS)
                    ? (dot_e2m1_block32_h2(w_blk, sm_x[m] + lane * 16) * w_sc)
                    : 0.0f;
                acc = warp_sum(acc);
                if (lane == 0) {
                    int tk = sorted_tk[off + c0 + m];
                    float y = clamped_relu2_f(acc, NemoChonkConfig::CLAMP_RELU2_SCALE,
                                              1.0f / NemoChonkConfig::CLAMP_RELU2_SCALE);
                    mid_out[static_cast<size_t>(tk) * NemoChonkConfig::MOE_INTER + row] = __float2bfloat16(y);
                }
            }
        }
        __syncthreads();
    }
}

// Zero-sync CUDA-graph-safe Grouped MXFP4 W2 for decode/verify (T >= 2):
// Reads W2 row ONCE per active expert and dots against chunks of up to 2 sharing tokens (16 KB SMEM)!
// Writes exact FP32 into w2_out_f32[tk, row] when provided (zero atomics, bit-exact T=1==T=q!),
// else falls back to weighted atomicAdd into accum_f32.
// Grid: (LATENT_DIM/8 = 96, min(512, T * 10)), Block: 256 threads
__global__ void nemochonk_moe_mxfp4_w2_grouped_decode_kernel(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_mxfp4,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ sorted_t,
    const float* __restrict__ topk_weights,
    float* __restrict__ accum_f32,
    float* __restrict__ w2_out_f32
) {
    constexpr int M_CHUNK = 2;
    int a = blockIdx.y;
    if (a >= num_active[0]) return;
    int eid = active_experts[a];
    int off = expert_offsets[eid];
    int end = expert_offsets[eid + 1];
    int cnt = end - off;
    if (cnt <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;

    __shared__ __half2 sm_x[M_CHUNK][NemoChonkConfig::MOE_INTER / 2]; // 2 * 8 KB = 16 KB
    const size_t row_idx = static_cast<size_t>(eid) * NemoChonkConfig::LATENT_DIM + row;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_mxfp4 + row_idx * NemoChonkConfig::MOE_W2_PACKED_COLS);
    const uint8_t* sp = w2_scale + row_idx * NemoChonkConfig::MOE_W2_SCALE_COLS;

    uint4 w_blk[4];
    float w_sc[4];
    if (row < NemoChonkConfig::LATENT_DIM) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int blk = it * 32 + lane;
            w_blk[it] = __ldg(wp + blk);
            w_sc[it] = ue8m0_to_f32(__ldg(sp + blk));
        }
    }

    for (int c0 = 0; c0 < cnt; c0 += M_CHUNK) {
        int mc = min(M_CHUNK, cnt - c0);
        for (int m = 0; m < mc; ++m) {
            int tk = sorted_tk[off + c0 + m];
            load_bf16_to_perm_h2_smem(mid_in + static_cast<size_t>(tk) * NemoChonkConfig::MOE_INTER,
                                      sm_x[m], NemoChonkConfig::MOE_INTER, threadIdx.x, blockDim.x);
        }
        __syncthreads();

        if (row < NemoChonkConfig::LATENT_DIM) {
            #pragma unroll
            for (int m = 0; m < M_CHUNK; ++m) {
                if (m >= mc) break;
                float acc = 0.0f;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int blk = it * 32 + lane;
                    acc += dot_e2m1_block32_h2(w_blk[it], sm_x[m] + blk * 16) * w_sc[it];
                }
                acc = warp_sum(acc);
                if (lane == 0) {
                    int tk = sorted_tk[off + c0 + m];
                    if (w2_out_f32 != nullptr) {
                        w2_out_f32[static_cast<size_t>(tk) * NemoChonkConfig::LATENT_DIM + row] = acc;
                    } else {
                        int t = sorted_t[off + c0 + m];
                        float w = topk_weights[tk];
                        atomicAdd(accum_f32 + static_cast<size_t>(t) * NemoChonkConfig::LATENT_DIM + row, acc * w);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void build_q_seq_ids_prefill_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ q_seq_ids,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    for (int t = bos + threadIdx.x; t < eos; t += blockDim.x) q_seq_ids[t] = b;
}

__global__ void build_q_seq_ids_decode_kernel(int32_t* __restrict__ q_seq_ids, int B, int q_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < B * q_len) q_seq_ids[idx] = idx / q_len;
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst,
    int B,
    int D
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int row = indices[b];
    const __nv_bfloat16* s = src + static_cast<size_t>(row) * D;
    __nv_bfloat16* d = dst + static_cast<size_t>(b) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

__global__ void mtp_gather_slot_h_kernel(
    const __nv_bfloat16* __restrict__ pool,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ out,
    int B,
    int D
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int slot = state_slots[b];
    const __nv_bfloat16* s = pool + static_cast<size_t>(slot) * D;
    __nv_bfloat16* d = out + static_cast<size_t>(b) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

__global__ void mtp_save_verified_h_kernel(
    const __nv_bfloat16* __restrict__ target_h,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ pool,
    int B,
    int block_size,
    int D
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int cl = commit_lens[b];
    if (cl < 1) cl = 1;
    if (cl > block_size) cl = block_size;
    int src_row = b * block_size + (cl - 1);
    int slot = state_slots[b];
    const __nv_bfloat16* s = target_h + static_cast<size_t>(src_row) * D;
    __nv_bfloat16* d = pool + static_cast<size_t>(slot) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
}

__global__ void mtp_init_step0_kernel(
    const int32_t* __restrict__ anchor_tokens,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ candidates_out,
    int32_t* __restrict__ step_tok,
    int32_t* __restrict__ step_pos,
    int32_t* __restrict__ step_slot,
    int B,
    int block_size,
    int max_blocks_per_seq
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int32_t tok = anchor_tokens[b];
    int32_t pos = prefix_lens[b];
    candidates_out[b * block_size + 0] = tok;
    step_tok[b] = tok;
    step_pos[b] = pos;
    int blk = block_tables[b * max_blocks_per_seq + (pos >> 4)];
    step_slot[b] = blk * 16 + (pos & 15);
}

__global__ void mtp_advance_step_kernel(
    const int32_t* __restrict__ next_toks,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ candidates_out,
    int32_t* __restrict__ step_tok,
    int32_t* __restrict__ step_pos,
    int32_t* __restrict__ step_slot,
    int B,
    int block_size,
    int draft_idx,
    int max_blocks_per_seq
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int32_t tok = next_toks[b];
    candidates_out[b * block_size + draft_idx] = tok;
    step_tok[b] = tok;
    int32_t pos = prefix_lens[b] + draft_idx;
    step_pos[b] = pos;
    int blk = block_tables[b * max_blocks_per_seq + (pos >> 4)];
    step_slot[b] = blk * 16 + (pos & 15);
}

__global__ void mtp_build_commit_slots_kernel(
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ slot_mapping,
    int B,
    int block_size,
    int max_blocks_per_seq
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * block_size) return;
    int b = idx / block_size;
    int qi = idx % block_size;
    int cl = commit_lens[b];
    if (qi >= cl - 1) {
        slot_mapping[idx] = -1;
        return;
    }
    int pos = prefix_lens[b] + qi;
    int blk = block_tables[b * max_blocks_per_seq + (pos >> 4)];
    slot_mapping[idx] = blk * 16 + (pos & 15);
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void nemochonk_embed_init_streams_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* streams_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_embed_init_streams_kernel<<<T, 256, 0, stream>>>(token_ids, embed_weight, streams_out, T);
}

void nemochonk_embed_single_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_embed_single_kernel<<<T, 256, 0, stream>>>(token_ids, embed_weight, out, T);
}

void nemochonk_wide_read_norm_launch(
    const __nv_bfloat16* streams,
    const float* read_logit1,
    const __nv_bfloat16* norm_w1,
    __nv_bfloat16* out1,
    const float* read_logit2,
    const __nv_bfloat16* norm_w2,
    __nv_bfloat16* out2,
    int T,
    int D,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_wide_read_norm_kernel<<<T, 256, 0, stream>>>(
        streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, T, D);
}

void nemochonk_wide_write_launch(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    int T,
    int D,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_wide_write_kernel<<<T, 256, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, T, D);
}

void nemochonk_rmsnorm_launch(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual_inout,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_rmsnorm_kernel<<<T, 256, 0, stream>>>(x, residual_inout, weight, out, T, D, eps);
}

void nemochonk_clamped_relu2_launch(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    size_t numel,
    float clamp_scale,
    cudaStream_t stream
) {
    if (numel == 0) return;
    int blocks = static_cast<int>((numel + 255) / 256);
    nemochonk_clamped_relu2_kernel<<<blocks, 256, 0, stream>>>(x, out, numel, clamp_scale, 1.0f / clamp_scale);
}

void nemochonk_layernorm_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int threads = (D <= 128) ? 128 : 256;
    nemochonk_layernorm_kernel<<<T, threads, 0, stream>>>(x, weight, bias, out, T, D, eps);
}

void nemochonk_concat2_bf16_launch(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int T,
    int D,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_concat2_bf16_kernel<<<T, 256, 0, stream>>>(a, b, out, T, D);
}

void nemochonk_quantize_bf16_to_mxfp8_launch(
    const __nv_bfloat16* w_bf16,
    const float* qscale_f32,
    __nv_fp8_e4m3* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total_blks = static_cast<size_t>(N) * (K >> 5);
    if (total_blks == 0) return;
    int blocks = static_cast<int>((total_blks + 255) / 256);
    nemochonk_quantize_bf16_to_mxfp8_kernel<<<blocks, 256, 0, stream>>>(
        w_bf16, qscale_f32, out_fp8, out_ue8m0, N, K);
}

void nemochonk_dequant_mxfp8_to_bf16_launch(
    const __nv_fp8_e4m3* w_fp8,
    const uint8_t* w_ue8m0,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total4 = (static_cast<size_t>(N) * K) >> 2;
    if (total4 == 0) return;
    int blocks = static_cast<int>((total4 + 255) / 256);
    nemochonk_dequant_mxfp8_to_bf16_kernel<<<blocks, 256, 0, stream>>>(w_fp8, w_ue8m0, out_bf16, N, K);
}

void nemochonk_linear_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const NemoChonkLinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* dequant_scratch,
    size_t dequant_scratch_elems,
    int M,
    cudaStream_t stream,
    bool accumulate
) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;

    if (!W.is_mxfp8) {
        if (M <= 16 && (W.cols & 63) == 0) {
            bf16_tc_gemm_tn_launch(X, W.bf16, Y, nullptr, M, W.rows, W.cols, stream, accumulate);
            return;
        }
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            W.rows, M, W.cols,
            &alpha,
            W.bf16, CUDA_R_16BF, W.cols,
            X, CUDA_R_16BF, W.cols,
            &beta,
            Y, CUDA_R_16BF, W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return;
    }

    if (M <= 8) {
        dim3 grid((W.rows + 7) / 8, M);
        nemochonk_mxfp8_gemv_kernel<<<grid, 256, 0, stream>>>(
            X, W.fp8, W.scale, Y, M, W.rows, W.cols, accumulate);
        return;
    }

    int max_rows = static_cast<int>(dequant_scratch_elems / static_cast<size_t>(W.cols));
    if (max_rows <= 0) max_rows = 1;
    for (int r0 = 0; r0 < W.rows; r0 += max_rows) {
        int rn = std::min(max_rows, W.rows - r0);
        nemochonk_dequant_mxfp8_to_bf16_launch(
            W.fp8 + static_cast<size_t>(r0) * W.cols,
            W.scale + static_cast<size_t>(r0) * (W.cols >> 5),
            dequant_scratch, rn, W.cols, stream);
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            rn, M, W.cols,
            &alpha,
            dequant_scratch, CUDA_R_16BF, W.cols,
            X, CUDA_R_16BF, W.cols,
            &beta,
            Y + r0, CUDA_R_16BF, W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void nemochonk_router_gemm_f32_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* logits_f32,
    int T,
    int N,
    int K,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (T <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(X, W, nullptr, logits_f32, T, N, K, stream);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        logits_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void nemochonk_gdp_conv1d_prefill_launch(
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_states,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* conv_out,
    int B,
    cudaStream_t stream,
    int max_q_len
) {
    if (B <= 0) return;
    if (max_q_len > 32) {
        constexpr int T_TILE = 16;
        dim3 grid_p((NemoChonkConfig::GDP_CONV_DIM + 255) / 256, (max_q_len + T_TILE - 1) / T_TILE, B);
        nemochonk_gdp_conv1d_prefill_parallel_kernel<<<grid_p, 256, 0, stream>>>(
            qkv_gate, conv_w, conv_states, state_slots, cu_seqlens, conv_out, B);
        dim3 grid_s((NemoChonkConfig::GDP_CONV_DIM + 255) / 256, B);
        nemochonk_gdp_conv1d_save_state_kernel<<<grid_s, 256, 0, stream>>>(
            qkv_gate, conv_states, state_slots, cu_seqlens, B);
        return;
    }
    dim3 grid((NemoChonkConfig::GDP_CONV_DIM + 255) / 256, B);
    nemochonk_gdp_conv1d_prefill_kernel<<<grid, 256, 0, stream>>>(
        qkv_gate, conv_w, conv_states, state_slots, cu_seqlens, conv_out, B);
}

void nemochonk_gdp_conv1d_decode_verify_launch(
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_states,
    __nv_bfloat16* conv_inter,
    const int32_t* state_slots,
    __nv_bfloat16* conv_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((NemoChonkConfig::GDP_CONV_DIM + 255) / 256, B);
    nemochonk_gdp_conv1d_decode_verify_kernel<<<grid, 256, 0, stream>>>(
        qkv_gate, conv_w, conv_states, conv_inter, state_slots, conv_out, B, q_len, commit_inplace);
}

void nemochonk_gdp_recurrence_prefill_launch(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* decay_beta,
    const float* A_log,
    const float* dt_bias,
    float* ssm_states,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* out,
    int B,
    cudaStream_t stream,
    const NemoChonkGdpChunkScratch* chunk_sc,
    int max_q_len
) {
    if (B <= 0) return;
    if (chunk_sc != nullptr && chunk_sc->h_chunks != nullptr && max_q_len >= 32) {
        static std::once_flag s_gdp_smem_once;
        std::call_once(s_gdp_smem_once, []() {
            cudaFuncSetAttribute(
                nemochonk_gdp_cutlass_chunk_inter_state_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(GdpInterSmem)));
        });
        int num_chunks = (max_q_len + NC_GDP_CHUNK_TOKS - 1) / NC_GDP_CHUNK_TOKS;
        nemochonk_gdp_compute_cu_chunks_kernel<<<1, 1, 0, stream>>>(cu_seqlens, chunk_sc->cu_chunks, B);
        dim3 grid_prep(num_chunks, NemoChonkConfig::GDP_HEADS, B);
        nemochonk_gdp_cutlass_chunk_intra_prep_kernel<<<grid_prep, 128, 0, stream>>>(
            conv_out, decay_beta, A_log, dt_bias, cu_seqlens,
            chunk_sc->g_cum, chunk_sc->q_norm, chunk_sc->k_norm, chunk_sc->w_buf, chunk_sc->u_buf, B);
        dim3 grid_inter(NemoChonkConfig::GDP_HEADS * 2, B);
        nemochonk_gdp_cutlass_chunk_inter_state_kernel<<<grid_inter, 128, sizeof(GdpInterSmem), stream>>>(
            chunk_sc->k_norm, chunk_sc->w_buf, chunk_sc->u_buf, chunk_sc->g_cum,
            ssm_states, state_slots, cu_seqlens, chunk_sc->cu_chunks,
            chunk_sc->h_chunks, chunk_sc->v_new, B);
        nemochonk_gdp_cutlass_chunk_output_kernel<<<grid_prep, 128, 0, stream>>>(
            chunk_sc->q_norm, chunk_sc->k_norm, chunk_sc->v_new, chunk_sc->h_chunks,
            chunk_sc->g_cum, cu_seqlens, chunk_sc->cu_chunks, out, B);
        return;
    }
    dim3 grid(NemoChonkConfig::GDP_HEADS, 8, B);
    nemochonk_gdp_recurrence_kernel<true><<<grid, 128, 0, stream>>>(
        conv_out, decay_beta, A_log, dt_bias, ssm_states, nullptr, state_slots, cu_seqlens, out, B, 0, true);
}

void nemochonk_gdp_recurrence_decode_verify_launch(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* decay_beta,
    const float* A_log,
    const float* dt_bias,
    float* ssm_states,
    float* ssm_inter,
    const int32_t* state_slots,
    __nv_bfloat16* out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(NemoChonkConfig::GDP_HEADS, 8, B);
    nemochonk_gdp_recurrence_kernel<false><<<grid, 128, 0, stream>>>(
        conv_out, decay_beta, A_log, dt_bias, ssm_states, ssm_inter, state_slots, nullptr, out, B, q_len, commit_inplace);
}

void nemochonk_gdp_mamba2_norm_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* qkv_gate,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(NemoChonkConfig::GDP_HEADS, T);
    nemochonk_gdp_mamba2_norm_kernel<<<grid, 64, 0, stream>>>(x, qkv_gate, weight, out, T);
}

void nemochonk_gdp_commit_states_launch(
    __nv_bfloat16* const* d_conv_states_ptrs,
    float* const* d_ssm_states_ptrs,
    const __nv_bfloat16* const* d_conv_inter,
    const float* const* d_ssm_inter,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    constexpr size_t CONV_ELEMS = static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * 3;
    dim3 grid_c(static_cast<unsigned>((CONV_ELEMS + 255) / 256), NemoChonkConfig::NUM_GDP_LAYERS, B);
    nemochonk_gdp_commit_conv_kernel<<<grid_c, 256, 0, stream>>>(
        d_conv_states_ptrs, d_conv_inter, state_slots, commit_lens, B, q_len);

    constexpr size_t SSM_ELEMS4 = (static_cast<size_t>(NemoChonkConfig::GDP_HEADS) *
                                   NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                                   NemoChonkConfig::GDP_K_DIM_PER_HEAD) / 4;
    dim3 grid_s(static_cast<unsigned>((SSM_ELEMS4 + 255) / 256), NemoChonkConfig::NUM_GDP_LAYERS, B);
    nemochonk_gdp_commit_ssm_kernel<<<grid_s, 256, 0, stream>>>(
        d_ssm_states_ptrs, d_ssm_inter, state_slots, commit_lens, B, q_len);
}

void nemochonk_dsa_kv_and_indexer_write_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* idx_kw,
    const __nv_bfloat16* idx_k_norm_w,
    const __nv_bfloat16* idx_k_norm_b,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_fp8_e4m3* idx_k_cache,
    float* idx_k_scale,
    const int32_t* slot_mapping,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_dsa_kv_and_indexer_write_kernel<<<T, 256, 0, stream>>>(
        qkv, idx_kw, idx_k_norm_w, idx_k_norm_b, k_cache, v_cache, idx_k_cache, idx_k_scale, slot_mapping, T);
}

void nemochonk_dsa_select_topk_launch(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_kw,
    const __nv_fp8_e4m3* idx_k_cache,
    const float* idx_k_scale,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    const int32_t* q_seq_ids,
    const int32_t* q_positions,
    float* score_scratch,
    size_t score_scratch_floats,
    int32_t* topk_positions,
    int T,
    int max_blocks_per_seq,
    int max_seq_len,
    cudaStream_t stream
) {
    (void)seq_lens;
    if (T <= 0 || max_seq_len <= 0) return;
    int score_stride = ((max_seq_len + 63) / 64) * 64;
    int chunk_T = static_cast<int>(score_scratch_floats / static_cast<size_t>(score_stride));
    if (chunk_T <= 0) chunk_T = 1;
    for (int t0 = 0; t0 < T; t0 += chunk_T) {
        int tn = std::min(chunk_T, T - t0);
        dim3 grid_sc((score_stride + 3) / 4, tn);
        nemochonk_dsa_score_kernel<<<grid_sc, 128, 0, stream>>>(
            idx_q, idx_kw, idx_k_cache, idx_k_scale, block_tables, q_seq_ids, q_positions,
            score_scratch, t0, tn, max_blocks_per_seq, score_stride);
        nemochonk_dsa_topk2048_kernel<<<tn, 512, 0, stream>>>(
            score_scratch, q_positions, topk_positions, t0, tn, score_stride);
    }
}

void nemochonk_dsa_mqa_attn_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* block_tables,
    const int32_t* q_seq_ids,
    const int32_t* q_positions,
    const int32_t* topk_positions,
    __nv_bfloat16* out,
    int T,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_dsa_mqa_attn_kernel<<<T, 128, 0, stream>>>(
        qkv, k_cache, v_cache, block_tables, q_seq_ids, q_positions, topk_positions, out, T, max_blocks_per_seq);
}

void nemochonk_dsa_mqa_attn_splitk_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const int32_t* block_tables,
    const int32_t* q_seq_ids,
    const int32_t* q_positions,
    const int32_t* topk_positions,
    float* splitk_m,
    float* splitk_l,
    float* splitk_acc,
    int max_splitk_tokens,
    __nv_bfloat16* out,
    int T,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (splitk_m == nullptr || splitk_l == nullptr || splitk_acc == nullptr || T > max_splitk_tokens) {
        nemochonk_dsa_mqa_attn_launch(
            qkv, k_cache, v_cache, block_tables, q_seq_ids, q_positions, topk_positions, out, T, max_blocks_per_seq, stream);
        return;
    }
    constexpr int SPLITS = 8;
    dim3 grid_p1(NemoChonkConfig::DSA_Q_HEADS, T, SPLITS);
    nemochonk_dsa_mqa_attn_splitk_kernel<<<grid_p1, 128, 0, stream>>>(
        qkv, k_cache, v_cache, block_tables, q_seq_ids, q_positions, topk_positions,
        splitk_m, splitk_l, splitk_acc, T, max_blocks_per_seq);
    dim3 grid_p2(NemoChonkConfig::DSA_Q_HEADS, T);
    nemochonk_dsa_mqa_reduce_kernel<<<grid_p2, 128, 0, stream>>>(
        splitk_m, splitk_l, splitk_acc, out, T);
}

void nemochonk_moe_route_topk10_launch(
    const float* logits,
    const float* router_biases,
    int32_t* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    nemochonk_moe_route_topk10_kernel<<<T, 128, 0, stream>>>(logits, router_biases, topk_ids, topk_weights, T);
}

void nemochonk_moe_mxfp4_w1_launch(
    const __nv_bfloat16* latent_in,
    const uint8_t* w1_mxfp4,
    const uint8_t* w1_scale,
    const int32_t* topk_ids,
    __nv_bfloat16* mid_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(NemoChonkConfig::MOE_INTER / 8, T * NemoChonkConfig::TOP_K);
    nemochonk_moe_mxfp4_w1_kernel<<<grid, 256, 0, stream>>>(
        latent_in, w1_mxfp4, w1_scale, topk_ids, mid_out, T);
}

void nemochonk_moe_mxfp4_w2_norm_launch(
    const __nv_bfloat16* mid_in,
    const uint8_t* w2_mxfp4,
    const uint8_t* w2_scale,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* norm_w,
    float* accum_f32,
    __nv_bfloat16* latent_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(accum_f32, 0, static_cast<size_t>(T) * NemoChonkConfig::LATENT_DIM * sizeof(float), stream));
    dim3 grid(NemoChonkConfig::LATENT_DIM / 8, T * NemoChonkConfig::TOP_K);
    nemochonk_moe_mxfp4_w2_kernel<<<grid, 256, 0, stream>>>(
        mid_in, w2_mxfp4, w2_scale, topk_ids, topk_weights, accum_f32, T);
    nemochonk_rmsnorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(
        accum_f32, norm_w, latent_out, T, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RMS_EPS);
}

void nemochonk_moe_mxfp4_grouped_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* latent_in,
    const uint8_t* w1_mxfp4,
    const uint8_t* w1_scale,
    const uint8_t* w2_mxfp4,
    const uint8_t* w2_scale,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* moe_mid,
    float* accum_f32,
    __nv_bfloat16* dequant_scratch,
    size_t dequant_scratch_elems,
    const NemoChonkMoeScratch& sc,
    __nv_bfloat16* latent_out,
    int T,
    bool allow_host_sync,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (T == 1) {
        nemochonk_moe_mxfp4_w1_launch(latent_in, w1_mxfp4, w1_scale, topk_ids, moe_mid, 1, stream);
        const size_t need_bf16 = static_cast<size_t>(NemoChonkConfig::TOP_K) * NemoChonkConfig::LATENT_DIM * 2;
        if (dequant_scratch != nullptr && dequant_scratch_elems >= need_bf16) {
            float* w2_f32 = reinterpret_cast<float*>(dequant_scratch);
            dim3 grid_w2(NemoChonkConfig::LATENT_DIM / 8, NemoChonkConfig::TOP_K);
            nemochonk_moe_mxfp4_w2_f32_kernel<<<grid_w2, 256, 0, stream>>>(
                moe_mid, w2_mxfp4, w2_scale, topk_ids, w2_f32, 1);
            nemochonk_moe_reduce_f32_norm_kernel<<<1, 256, 0, stream>>>(
                w2_f32, topk_weights, norm_w, latent_out, 1);
        } else {
            nemochonk_moe_mxfp4_w2_norm_launch(
                moe_mid, w2_mxfp4, w2_scale, topk_ids, topk_weights, norm_w, accum_f32, latent_out, 1, stream);
        }
        return;
    }

    const int n_pairs = T * NemoChonkConfig::TOP_K;
    // Step 1: 100% CUDA-graph-safe GPU counting sort into expert buckets
    CUDA_CHECK(cudaMemsetAsync(sc.expert_counts, 0, NemoChonkConfig::NUM_EXPERTS * sizeof(int32_t), stream));
    int count_blks = std::min(64, (n_pairs + 255) / 256);
    nemochonk_moe_count_experts_kernel<<<count_blks, 256, 0, stream>>>(topk_ids, sc.expert_counts, n_pairs);
    nemochonk_moe_prefix_sum_kernel<<<1, 1, 0, stream>>>(
        sc.expert_counts, sc.expert_offsets, sc.expert_write_pos, sc.active_experts, sc.num_active);
    nemochonk_moe_scatter_indices_kernel<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        topk_ids, sc.expert_write_pos, sc.sorted_tk, sc.sorted_t, sc.inv_perm, n_pairs);

    // Decode / Verify path (100% CUDA-graph safe, zero host syncs, bit-exact T=1==T=q!)
    if (!allow_host_sync || T < 16) {
        int max_active = std::min(NemoChonkConfig::NUM_EXPERTS, n_pairs);
        dim3 grid_w1(NemoChonkConfig::MOE_INTER / 8, max_active);
        nemochonk_moe_mxfp4_w1_grouped_decode_kernel<<<grid_w1, 256, 0, stream>>>(
            latent_in, w1_mxfp4, w1_scale, sc.active_experts, sc.num_active,
            sc.expert_offsets, sc.sorted_tk, sc.sorted_t, moe_mid);

        const size_t need_bf16 = static_cast<size_t>(n_pairs) * NemoChonkConfig::LATENT_DIM * 2;
        if (dequant_scratch != nullptr && dequant_scratch_elems >= need_bf16) {
            float* w2_f32 = reinterpret_cast<float*>(dequant_scratch);
            dim3 grid_w2(NemoChonkConfig::LATENT_DIM / 8, max_active);
            nemochonk_moe_mxfp4_w2_grouped_decode_kernel<<<grid_w2, 256, 0, stream>>>(
                moe_mid, w2_mxfp4, w2_scale, sc.active_experts, sc.num_active,
                sc.expert_offsets, sc.sorted_tk, sc.sorted_t, topk_weights, nullptr, w2_f32);
            nemochonk_moe_reduce_f32_norm_kernel<<<T, 256, 0, stream>>>(
                w2_f32, topk_weights, norm_w, latent_out, T);
        } else {
            CUDA_CHECK(cudaMemsetAsync(accum_f32, 0, static_cast<size_t>(T) * NemoChonkConfig::LATENT_DIM * sizeof(float), stream));
            dim3 grid_w2(NemoChonkConfig::LATENT_DIM / 8, max_active);
            nemochonk_moe_mxfp4_w2_grouped_decode_kernel<<<grid_w2, 256, 0, stream>>>(
                moe_mid, w2_mxfp4, w2_scale, sc.active_experts, sc.num_active,
                sc.expert_offsets, sc.sorted_tk, sc.sorted_t, topk_weights, accum_f32, nullptr);
            nemochonk_rmsnorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(
                accum_f32, norm_w, latent_out, T, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RMS_EPS);
        }
        return;
    }

    // Prefill path (T >= 16, allow_host_sync): 16-expert batch MXFP4->BF16 dequant + cuBLAS BF16 Tensor Core GEMM!
    nemochonk_moe_gather_latent_kernel<<<n_pairs, 128, 0, stream>>>(latent_in, sc.sorted_t, sc.grouped_in, n_pairs);
    CUDA_CHECK(cudaMemcpyAsync(
        sc.h_expert_offsets, sc.expert_offsets,
        (NemoChonkConfig::NUM_EXPERTS + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int n_act = 0;
    for (int e = 0; e < NemoChonkConfig::NUM_EXPERTS; ++e) {
        if (sc.h_expert_offsets[e + 1] > sc.h_expert_offsets[e]) {
            sc.h_active_experts[n_act++] = e;
        }
    }
    if (n_act == 0) {
        CUDA_CHECK(cudaMemsetAsync(latent_out, 0, static_cast<size_t>(T) * NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16), stream));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(sc.active_experts, sc.h_active_experts, n_act * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    constexpr size_t EXPERT_ELEMS = static_cast<size_t>(NemoChonkConfig::MOE_INTER) * NemoChonkConfig::LATENT_DIM; // 3,145,728
    int max_batch = static_cast<int>(dequant_scratch_elems / EXPERT_ELEMS);
    if (max_batch > 16) max_batch = 16;
    if (max_batch < 1) max_batch = 1;

    const float alpha = 1.0f, beta = 0.0f;

#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
    const bool use_grouped_cublas = (sc.d_A_ptrs != nullptr && sc.h_A_ptrs != nullptr);
#else
    const bool use_grouped_cublas = false;
#endif

    if (use_grouped_cublas) {
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
        constexpr int MAX_G = 16;
        cublasOperation_t ta[MAX_G], tb[MAX_G];
        int m_w1[MAX_G], k_w1[MAX_G], lda_w1[MAX_G], ldb_w1[MAX_G], ldc_w1[MAX_G];
        int m_w2[MAX_G], k_w2[MAX_G], lda_w2[MAX_G], ldb_w2[MAX_G], ldc_w2[MAX_G];
        int n_arr[MAX_G], g_size[MAX_G];
        float a_arr[MAX_G], b_arr[MAX_G];
        for (int i = 0; i < MAX_G; ++i) {
            ta[i] = CUBLAS_OP_T;
            tb[i] = CUBLAS_OP_N;
            m_w1[i] = NemoChonkConfig::MOE_INTER;
            k_w1[i] = NemoChonkConfig::LATENT_DIM;
            lda_w1[i] = NemoChonkConfig::LATENT_DIM;
            ldb_w1[i] = NemoChonkConfig::LATENT_DIM;
            ldc_w1[i] = NemoChonkConfig::MOE_INTER;
            m_w2[i] = NemoChonkConfig::LATENT_DIM;
            k_w2[i] = NemoChonkConfig::MOE_INTER;
            lda_w2[i] = NemoChonkConfig::MOE_INTER;
            ldb_w2[i] = NemoChonkConfig::MOE_INTER;
            ldc_w2[i] = NemoChonkConfig::LATENT_DIM;
            g_size[i] = 1;
            a_arr[i] = 1.0f;
            b_arr[i] = 0.0f;
        }

        // Prepare all pointer tables once on pinned host ([0..n_act-1]=W1, [512..512+n_act-1]=W2)
        constexpr int W2_BASE = NemoChonkConfig::NUM_EXPERTS;
        for (int idx = 0; idx < n_act; ++idx) {
            int bi = idx % max_batch;
            int eid = sc.h_active_experts[idx];
            int off = sc.h_expert_offsets[eid];
            const void* w_ptr = dequant_scratch + static_cast<size_t>(bi) * EXPERT_ELEMS;
            sc.h_A_ptrs[idx] = w_ptr;
            sc.h_B_ptrs[idx] = sc.grouped_in + static_cast<size_t>(off) * NemoChonkConfig::LATENT_DIM;
            sc.h_C_ptrs[idx] = moe_mid + static_cast<size_t>(off) * NemoChonkConfig::MOE_INTER;

            sc.h_A_ptrs[W2_BASE + idx] = w_ptr;
            sc.h_B_ptrs[W2_BASE + idx] = moe_mid + static_cast<size_t>(off) * NemoChonkConfig::MOE_INTER;
            sc.h_C_ptrs[W2_BASE + idx] = sc.grouped_out + static_cast<size_t>(off) * NemoChonkConfig::LATENT_DIM;
        }
        CUDA_CHECK(cudaMemcpyAsync(sc.d_A_ptrs, sc.h_A_ptrs, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sc.d_B_ptrs, sc.h_B_ptrs, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sc.d_C_ptrs, sc.h_C_ptrs, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sc.d_A_ptrs + W2_BASE, sc.h_A_ptrs + W2_BASE, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sc.d_B_ptrs + W2_BASE, sc.h_B_ptrs + W2_BASE, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sc.d_C_ptrs + W2_BASE, sc.h_C_ptrs + W2_BASE, n_act * sizeof(void*), cudaMemcpyHostToDevice, stream));

        // W1: 1 single grouped cuBLAS TC launch per 16-expert batch!
        for (int b0 = 0; b0 < n_act; b0 += max_batch) {
            int nb = std::min(max_batch, n_act - b0);
            size_t total_blks = static_cast<size_t>(nb) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_SCALE_COLS;
            nemochonk_dequant_mxfp4_batch_kernel<<<static_cast<int>((total_blks + 255) / 256), 256, 0, stream>>>(
                w1_mxfp4, w1_scale, sc.active_experts + b0, dequant_scratch,
                nb, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM);
            for (int bi = 0; bi < nb; ++bi) {
                int eid = sc.h_active_experts[b0 + bi];
                n_arr[bi] = sc.h_expert_offsets[eid + 1] - sc.h_expert_offsets[eid];
            }
            CUBLAS_CHECK(cublasGemmGroupedBatchedEx(
                cublas, ta, tb, m_w1, n_arr, k_w1,
                a_arr,
                sc.d_A_ptrs + b0, CUDA_R_16BF, lda_w1,
                sc.d_B_ptrs + b0, CUDA_R_16BF, ldb_w1,
                b_arr,
                sc.d_C_ptrs + b0, CUDA_R_16BF, ldc_w1,
                nb, g_size, CUBLAS_COMPUTE_32F));
        }

        // Activation: clamped squared-ReLU in-place on moe_mid[n_pairs, 4096]
        nemochonk_clamped_relu2_launch(
            moe_mid, moe_mid, static_cast<size_t>(n_pairs) * NemoChonkConfig::MOE_INTER,
            NemoChonkConfig::CLAMP_RELU2_SCALE, stream);

        // W2: 1 single grouped cuBLAS TC launch per 16-expert batch! (Full 126-SM saturation!)
        for (int b0 = 0; b0 < n_act; b0 += max_batch) {
            int nb = std::min(max_batch, n_act - b0);
            size_t total_blks = static_cast<size_t>(nb) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_SCALE_COLS;
            nemochonk_dequant_mxfp4_batch_kernel<<<static_cast<int>((total_blks + 255) / 256), 256, 0, stream>>>(
                w2_mxfp4, w2_scale, sc.active_experts + b0, dequant_scratch,
                nb, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER);
            for (int bi = 0; bi < nb; ++bi) {
                int eid = sc.h_active_experts[b0 + bi];
                n_arr[bi] = sc.h_expert_offsets[eid + 1] - sc.h_expert_offsets[eid];
            }
            CUBLAS_CHECK(cublasGemmGroupedBatchedEx(
                cublas, ta, tb, m_w2, n_arr, k_w2,
                a_arr,
                sc.d_A_ptrs + W2_BASE + b0, CUDA_R_16BF, lda_w2,
                sc.d_B_ptrs + W2_BASE + b0, CUDA_R_16BF, ldb_w2,
                b_arr,
                sc.d_C_ptrs + W2_BASE + b0, CUDA_R_16BF, ldc_w2,
                nb, g_size, CUBLAS_COMPUTE_32F));
        }
#endif
    } else {
        // Fallback path for CUDA < 12.5 or tests without grouped pointer buffers
        for (int b0 = 0; b0 < n_act; b0 += max_batch) {
            int nb = std::min(max_batch, n_act - b0);
            size_t total_blks = static_cast<size_t>(nb) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_SCALE_COLS;
            nemochonk_dequant_mxfp4_batch_kernel<<<static_cast<int>((total_blks + 255) / 256), 256, 0, stream>>>(
                w1_mxfp4, w1_scale, sc.active_experts + b0, dequant_scratch,
                nb, NemoChonkConfig::MOE_INTER, NemoChonkConfig::LATENT_DIM);
            for (int bi = 0; bi < nb; ++bi) {
                int eid = sc.h_active_experts[b0 + bi];
                int off = sc.h_expert_offsets[eid];
                int cnt = sc.h_expert_offsets[eid + 1] - off;
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    NemoChonkConfig::MOE_INTER, cnt, NemoChonkConfig::LATENT_DIM,
                    &alpha,
                    dequant_scratch + static_cast<size_t>(bi) * EXPERT_ELEMS, CUDA_R_16BF, NemoChonkConfig::LATENT_DIM,
                    sc.grouped_in + static_cast<size_t>(off) * NemoChonkConfig::LATENT_DIM, CUDA_R_16BF, NemoChonkConfig::LATENT_DIM,
                    &beta,
                    moe_mid + static_cast<size_t>(off) * NemoChonkConfig::MOE_INTER, CUDA_R_16BF, NemoChonkConfig::MOE_INTER,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }

        nemochonk_clamped_relu2_launch(
            moe_mid, moe_mid, static_cast<size_t>(n_pairs) * NemoChonkConfig::MOE_INTER,
            NemoChonkConfig::CLAMP_RELU2_SCALE, stream);

        for (int b0 = 0; b0 < n_act; b0 += max_batch) {
            int nb = std::min(max_batch, n_act - b0);
            size_t total_blks = static_cast<size_t>(nb) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_SCALE_COLS;
            nemochonk_dequant_mxfp4_batch_kernel<<<static_cast<int>((total_blks + 255) / 256), 256, 0, stream>>>(
                w2_mxfp4, w2_scale, sc.active_experts + b0, dequant_scratch,
                nb, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::MOE_INTER);
            for (int bi = 0; bi < nb; ++bi) {
                int eid = sc.h_active_experts[b0 + bi];
                int off = sc.h_expert_offsets[eid];
                int cnt = sc.h_expert_offsets[eid + 1] - off;
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    NemoChonkConfig::LATENT_DIM, cnt, NemoChonkConfig::MOE_INTER,
                    &alpha,
                    dequant_scratch + static_cast<size_t>(bi) * EXPERT_ELEMS, CUDA_R_16BF, NemoChonkConfig::MOE_INTER,
                    moe_mid + static_cast<size_t>(off) * NemoChonkConfig::MOE_INTER, CUDA_R_16BF, NemoChonkConfig::MOE_INTER,
                    &beta,
                    sc.grouped_out + static_cast<size_t>(off) * NemoChonkConfig::LATENT_DIM, CUDA_R_16BF, NemoChonkConfig::LATENT_DIM,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }

    // Fused zero-atomic weighted gather-reduce + RMSNorm -> latent_out[T, 768]
    if (sc.inv_perm != nullptr) {
        nemochonk_moe_reduce_norm_kernel<<<T, 256, 0, stream>>>(
            sc.grouped_out, sc.inv_perm, topk_weights, norm_w, latent_out, T);
    } else {
        CUDA_CHECK(cudaMemsetAsync(accum_f32, 0, static_cast<size_t>(T) * NemoChonkConfig::LATENT_DIM * sizeof(float), stream));
        nemochonk_moe_scatter_accum_kernel<<<n_pairs, 256, 0, stream>>>(
            sc.grouped_out, sc.sorted_tk, topk_weights, accum_f32, n_pairs);
        nemochonk_rmsnorm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(
            accum_f32, norm_w, latent_out, T, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::RMS_EPS);
    }
}

void nemochonk_build_q_seq_ids_prefill_launch(
    const int32_t* cu_seqlens, int32_t* q_seq_ids, int B, cudaStream_t stream
) {
    if (B > 0) build_q_seq_ids_prefill_kernel<<<B, 256, 0, stream>>>(cu_seqlens, q_seq_ids, B);
}

void nemochonk_build_q_seq_ids_decode_launch(
    int32_t* q_seq_ids, int B, int q_len, cudaStream_t stream
) {
    int total = B * q_len;
    if (total > 0) build_q_seq_ids_decode_kernel<<<(total + 255) / 256, 256, 0, stream>>>(q_seq_ids, B, q_len);
}

void nemochonk_gather_rows_bf16_launch(
    const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst, int B, int D, cudaStream_t stream
) {
    if (B > 0) gather_rows_bf16_kernel<<<B, 256, 0, stream>>>(src, indices, dst, B, D);
}

void nemochonk_mtp_gather_slot_h_launch(
    const __nv_bfloat16* pool, const int32_t* state_slots, __nv_bfloat16* out, int B, int D, cudaStream_t stream
) {
    if (B > 0) mtp_gather_slot_h_kernel<<<B, 256, 0, stream>>>(pool, state_slots, out, B, D);
}

void nemochonk_mtp_save_verified_h_launch(
    const __nv_bfloat16* target_h, const int32_t* commit_lens, const int32_t* state_slots,
    __nv_bfloat16* pool, int B, int block_size, int D, cudaStream_t stream
) {
    if (B > 0) mtp_save_verified_h_kernel<<<B, 256, 0, stream>>>(target_h, commit_lens, state_slots, pool, B, block_size, D);
}

void nemochonk_mtp_init_step0_launch(
    const int32_t* anchor_tokens, const int32_t* prefix_lens, const int32_t* block_tables,
    int32_t* candidates_out, int32_t* step_tok, int32_t* step_pos, int32_t* step_slot,
    int B, int block_size, int max_blocks_per_seq, cudaStream_t stream
) {
    if (B > 0) {
        mtp_init_step0_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
            anchor_tokens, prefix_lens, block_tables, candidates_out, step_tok, step_pos, step_slot,
            B, block_size, max_blocks_per_seq);
    }
}

void nemochonk_mtp_advance_step_launch(
    const int32_t* next_toks, const int32_t* prefix_lens, const int32_t* block_tables,
    int32_t* candidates_out, int32_t* step_tok, int32_t* step_pos, int32_t* step_slot,
    int B, int block_size, int draft_idx, int max_blocks_per_seq, cudaStream_t stream
) {
    if (B > 0) {
        mtp_advance_step_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
            next_toks, prefix_lens, block_tables, candidates_out, step_tok, step_pos, step_slot,
            B, block_size, draft_idx, max_blocks_per_seq);
    }
}

void nemochonk_mtp_build_commit_slots_launch(
    const int32_t* prefix_lens, const int32_t* commit_lens, const int32_t* block_tables,
    int32_t* slot_mapping, int B, int block_size, int max_blocks_per_seq, cudaStream_t stream
) {
    int total = B * block_size;
    if (total > 0) {
        mtp_build_commit_slots_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            prefix_lens, commit_lens, block_tables, slot_mapping, B, block_size, max_blocks_per_seq);
    }
}

} // namespace amperegen
