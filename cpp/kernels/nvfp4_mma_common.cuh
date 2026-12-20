#pragma once
// Shared NVFP4/MXFP4 device helpers (E2M1 unpack, E4M3 scale decode, block-16 MMA).
// Extracted from qwen4_moe.cu so dense (Muse Glimmer) and MoE (Qwen4/Inkling-2)
// kernels share one bit-exact implementation of the power-of-2 folded NVFP4 math:
//   raw_e2m1 (x2^-14) * sc_h2 (x2^7) * x_h2 (x2^0) = true_product * 2^-7
//   epilogue applies scale2 * 128.0f to cancel the 2^-7 exactly.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace amperegen {
namespace nvfp4 {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// 100% branchless, bit-exact FP8 E4M3 -> FP32 (7 SASS instructions, 0 branches!)
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t mag = b & 0x7Fu;
    uint32_t s = (uint32_t)(b & 0x80u) << 24;
    float f_norm = __uint_as_float((mag << 20) + (120u << 23));
    float f_sub  = __uint_as_float(0x3C800000u | (mag << 20)) - (1.0f / 64.0f);
    float v = (mag >= 8u) ? f_norm : f_sub;
    return __uint_as_float(__float_as_uint(v) | s);
}

__device__ __forceinline__ uint32_t moe_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); // (a & b) | c
    return d;
}

// Raw E2M1 -> FP16 bit-unpack (returns exact true_val * 2^-14 with 0 HMUL2 and lop3.b32!)
__device__ __forceinline__ void unpack_e2m1x8_to_h2x4_raw(
    uint32_t w, __half2& h04, __half2& h15, __half2& h26, __half2& h37
) {
    constexpr uint32_t S_MASK = 0x80008000u;
    constexpr uint32_t E_MASK = 0x0E000E00u;
    uint32_t u0 = moe_lop3_and_or(w << 9, E_MASK, (w << 12) & S_MASK);
    uint32_t u1 = moe_lop3_and_or(w << 5, E_MASK, (w << 8)  & S_MASK);
    uint32_t u2 = moe_lop3_and_or(w << 1, E_MASK, (w << 4)  & S_MASK);
    uint32_t u3 = moe_lop3_and_or(w >> 3, E_MASK,  w        & S_MASK);
    h04 = *reinterpret_cast<const __half2*>(&u0);
    h15 = *reinterpret_cast<const __half2*>(&u1);
    h26 = *reinterpret_cast<const __half2*>(&u2);
    h37 = *reinterpret_cast<const __half2*>(&u3);
}

__device__ __forceinline__ float clamp_fp16_f32(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

// Convert BF16 [K] -> MMA-B-paired FP16 uint2[K/4] with X_SCALE = 1.0f (handles full FP16 range |x| <= 65504!):
// Clamps to finite FP16 [-65504, 65504] so extreme outlier channels never turn into +/-Inf -> Inf*0 = NaN in HMMA.
// For each block16 `blk = 0 .. K/16 - 1` and lane sub-index `t = 0..3`:
//   dst[blk * 4 + t].x = __half2(x[blk*16 + 2*t],     x[blk*16 + 2*t + 1])
//   dst[blk * 4 + t].y = __half2(x[blk*16 + 8 + 2*t], x[blk*16 + 8 + 2*t + 1])
// Directly feeds `mma.m16n8k16` B operand `{xv.x, xv.y}` in 1 bank-conflict-free LDS.64!
template <int K, int THREADS>
__device__ __forceinline__ void load_bf16_to_mma_u2_smem_x16(
    const __nv_bfloat16* __restrict__ src,
    uint2* __restrict__ dst,
    int tid
) {
    constexpr int N16 = K / 16; // 128 for K=2048, 32 for K=512
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    #pragma unroll
    for (int blk = tid; blk < N16; blk += THREADS) {
        uint4 v0 = __ldg(src4 + blk * 2 + 0); // elems 0..7
        uint4 v1 = __ldg(src4 + blk * 2 + 1); // elems 8..15
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float2 f0 = __bfloat1622float2(p0[t]);
            float2 f1 = __bfloat1622float2(p1[t]);
            __half2 h0 = __floats2half2_rn(clamp_fp16_f32(f0.x), clamp_fp16_f32(f0.y));
            __half2 h1 = __floats2half2_rn(clamp_fp16_f32(f1.x), clamp_fp16_f32(f1.y));
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&h0);
            u.y = *reinterpret_cast<const uint32_t*>(&h1);
            dst[blk * 4 + t] = u;
        }
    }
}

// 100% branchless FP8 E4M3 -> __half2(val * 128.0f) for general (including subnormal/zero) scales
__device__ __forceinline__ __half2 fp8_e4m3_to_h2_x128(uint8_t b) {
    uint32_t mag = b & 0x7Fu;
    uint32_t s = (uint32_t)(b & 0x80u) << 8;
    uint32_t h_norm = (mag << 7) + (15u << 10);
    uint32_t h_sub = (uint32_t)((0x3F3E3D3C3A383400ULL >> ((mag & 7u) << 3)) & 0xFFu) << 8;
    uint32_t h = s | ((mag >= 8u) ? h_norm : h_sub);
    uint32_t h2 = __byte_perm(h, h, 0x1010u);
    return *reinterpret_cast<const __half2*>(&h2);
}

// Decode 4 packed FP8 E4M3 scales -> 4 __half2(val * 128.0f):
//   - When ALL_NORMAL_SCALES == true (proven at load time across every byte in [0x08..0x7E]):
//     zero branches, 2x SIMD PRMT+SHL+IADD3 -> 100% bit-exact FP16 scale!
//   - When ALL_NORMAL_SCALES == false: exact branchless LUT for all 256 FP8 E4M3 values!
template <bool ALL_NORMAL_SCALES>
__device__ __forceinline__ void decode_fp8x4_to_h2x4_x128(
    uint32_t w, __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
    if constexpr (ALL_NORMAL_SCALES) {
        uint32_t p01 = ((__byte_perm(w, 0, 0x4140u)) << 7) + 0x3C003C00u;
        uint32_t p23 = ((__byte_perm(w, 0, 0x4342u)) << 7) + 0x3C003C00u;
        uint32_t u0 = __byte_perm(p01, p01, 0x1010u);
        uint32_t u1 = __byte_perm(p01, p01, 0x3232u);
        uint32_t u2 = __byte_perm(p23, p23, 0x1010u);
        uint32_t u3 = __byte_perm(p23, p23, 0x3232u);
        h0 = *reinterpret_cast<const __half2*>(&u0);
        h1 = *reinterpret_cast<const __half2*>(&u1);
        h2 = *reinterpret_cast<const __half2*>(&u2);
        h3 = *reinterpret_cast<const __half2*>(&u3);
    } else {
        h0 = fp8_e4m3_to_h2_x128((w >>  0) & 0xFFu);
        h1 = fp8_e4m3_to_h2_x128((w >>  8) & 0xFFu);
        h2 = fp8_e4m3_to_h2_x128((w >> 16) & 0xFFu);
        h3 = fp8_e4m3_to_h2_x128((w >> 24) & 0xFFu);
    }
}

// Warp-MMA Packed NVFP4 block16 MMA with direct FP32 accumulation (0 MOV 0, 0 FFMA, 0 HMMA stall!):
//   - raw_e2m1 (2^-14) * sc_h2 (2^7) = true_w * 2^-7 (always normal FP16 for normal FP8 scale!)
//   - xv_h2 = true_x * 2^0 -> MMA product factor = 2^-7 (final scale = scale2 * 128.0f!)
__device__ __forceinline__ void mma_nvfp4_block16_hmul2(
    uint32_t w32,
    uint2 xv,
    __half2 sc_lo,
    __half2 sc_hi,
    float& c0, float& c1, float& c2, float& c3
) {
    __half2 a0, a1, a2, a3;
    unpack_e2m1x8_to_h2x4_raw(w32, a0, a1, a2, a3);
    a0 = __hmul2(a0, sc_lo);
    a1 = __hmul2(a1, sc_hi);
    a2 = __hmul2(a2, sc_lo);
    a3 = __hmul2(a3, sc_hi);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(*reinterpret_cast<const uint32_t*>(&a0)),
          "r"(*reinterpret_cast<const uint32_t*>(&a1)),
          "r"(*reinterpret_cast<const uint32_t*>(&a2)),
          "r"(*reinterpret_cast<const uint32_t*>(&a3)),
          "r"(xv.x), "r"(xv.y));
}

__device__ __forceinline__ float subwarp_sum16(float v) {
    #pragma unroll
    for (int s = 8; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    return v;
}

__device__ __forceinline__ float subwarp_sum8(float v) {
    #pragma unroll
    for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    return v;
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}


} // namespace nvfp4
} // namespace amperegen
