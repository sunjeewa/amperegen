#pragma once
// Shared NVFP4/MXFP4 device helpers (E2M1 unpack, E4M3 scale decode, block-16 MMA).
// Extracted from qwen4_moe.cu so dense (Muse Glimmer) and MoE (Qwen4/Inkling-2)
// kernels share one bit-exact implementation of the power-of-2 folded NVFP4 math:
//   raw_e2m1 (x2^-14) * sc_h2 (x2^7) * x_h2 (x2^0) = true_product * 2^-7
//   epilogue applies scale2 * 128.0f to cancel the 2^-7 exactly.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

// Compile-time guard for native Blackwell block-scaled FP4 Tensor Core MMA
// (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64, PTX 8.7+).
// Active ONLY when compiling for arch/family-accelerated sm_120a/sm_120f (CUDA 12.8+)
// or sm_121a/sm_121f (CUDA 12.9+). Always 0 on sm_80..sm_90 and plain sm_120/sm_121.
#if defined(__CUDA_ARCH__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)) && \
    ((__CUDA_ARCH__ == 1200 && \
      (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))) || \
     (__CUDA_ARCH__ == 1210 && \
      (defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))))
#  define AMPEREGEN_HAS_BLACKWELL_FP4 1
#else
#  define AMPEREGEN_HAS_BLACKWELL_FP4 0
#endif

// Hardware cvt.rn.satfinite.e2m1x2.f32 PTX instruction is native on sm_120a/sm_120f (RTX 5090 / PRO 6000);
// sm_121a (DGX Spark GB10) uses the branchless software RNE E2M1 encoder to avoid slow emulation / ptxas rejection.
#if AMPEREGEN_HAS_BLACKWELL_FP4 && (__CUDA_ARCH__ == 1200)
#  define AMPEREGEN_HAS_BLACKWELL_E2M1_CVT 1
#else
#  define AMPEREGEN_HAS_BLACKWELL_E2M1_CVT 0
#endif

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
// Uses plain coherent global loads (no __ldg / __restrict__) so PDL consumers never hoist reads above griddepcontrol.wait.
// For each block16 `blk = 0 .. K/16 - 1` and lane sub-index `t = 0..3`:
//   dst[blk * 4 + t].x = __half2(x[blk*16 + 2*t],     x[blk*16 + 2*t + 1])
//   dst[blk * 4 + t].y = __half2(x[blk*16 + 8 + 2*t], x[blk*16 + 8 + 2*t + 1])
// Directly feeds `mma.m16n8k16` B operand `{xv.x, xv.y}` in 1 bank-conflict-free LDS.64!
template <int K, int THREADS>
__device__ __forceinline__ void load_bf16_to_mma_u2_smem_x16(
    const __nv_bfloat16* src,
    uint2* __restrict__ dst,
    int tid
) {
    constexpr int N16 = K / 16; // 128 for K=2048, 32 for K=512
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    #pragma unroll
    for (int blk = tid; blk < N16; blk += THREADS) {
        uint4 v0 = src4[blk * 2 + 0]; // elems 0..7
        uint4 v1 = src4[blk * 2 + 1]; // elems 8..15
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

// Convert BF16 [K] -> Layout-2 (m16n8k64) W4A16 MMA-B-paired FP16 uint2[K/4] in SMEM!
// Each k64 tile has 8 chunks of 8 elements (c8 = 0..7):
//   - Low 32 (c8 = t = 0..3):  dst[k64*16 + 0 + t] = {(0,4),(1,5)}, dst[k64*16 + 4 + t] = {(2,6),(3,7)}
//   - High 32 (c8 = 4 + t):    dst[k64*16 + 8 + t] = {(0,4),(1,5)}, dst[k64*16 + 12 + t] = {(2,6),(3,7)}
// Pairs directly with unpack_e2m1x8_to_h2x4_raw on Layout-2 m16n8k64 packed weights -> 4x mma.m16n8k16 with
// ZERO warp shuffles, ZERO extra VRAM, and identical bank-conflict-free LDS.64 access (sx_ptr[0,4,8,12])!
template <int K, int THREADS>
__device__ __forceinline__ void load_bf16_to_m16n8k64_mma_u2_smem(
    const __nv_bfloat16* src,
    uint2* __restrict__ dst,
    int tid
) {
    constexpr int N8 = K / 8; // 256 for K=2048, 64 for K=512
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    #pragma unroll
    for (int ch = tid; ch < N8; ch += THREADS) {
        uint4 v = src4[ch];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 p0 = __bfloat1622float2(p[0]); // 0, 1
        float2 p1 = __bfloat1622float2(p[1]); // 2, 3
        float2 p2 = __bfloat1622float2(p[2]); // 4, 5
        float2 p3 = __bfloat1622float2(p[3]); // 6, 7
        __half2 h04 = __floats2half2_rn(clamp_fp16_f32(p0.x), clamp_fp16_f32(p2.x));
        __half2 h15 = __floats2half2_rn(clamp_fp16_f32(p0.y), clamp_fp16_f32(p2.y));
        __half2 h26 = __floats2half2_rn(clamp_fp16_f32(p1.x), clamp_fp16_f32(p3.x));
        __half2 h37 = __floats2half2_rn(clamp_fp16_f32(p1.y), clamp_fp16_f32(p3.y));
        uint2 ua, ub;
        ua.x = *reinterpret_cast<const uint32_t*>(&h04);
        ua.y = *reinterpret_cast<const uint32_t*>(&h15);
        ub.x = *reinterpret_cast<const uint32_t*>(&h26);
        ub.y = *reinterpret_cast<const uint32_t*>(&h37);
        int k64 = ch >> 3;
        int c8  = ch & 7;
        int base = k64 * 16 + ((c8 & 4) << 1) + (c8 & 3); // 0..3 for c8=0..3, 8..11 for c8=4..7
        dst[base]     = ua;
        dst[base + 4] = ub;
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

// Decode the 4 active FP8 E4M3 scales needed by lane (g, t) for a Layout-2 (m16n8k64) k64 tile:
//   - t in {0, 1} needs blocks 0 (k=0..15) and 2 (k=32..47); t in {2, 3} needs blocks 1 (k=16..31) and 3 (k=48..63).
//   - Half the scale-decode instructions of Layout-1 while remaining bit-exact on both normal & subnormal scales!
template <bool ALL_NORMAL_SCALES>
__device__ __forceinline__ void decode_fp8_m16n8k64_to_h2x4_x128(
    uint2 s, int t, __half2& sc_lo0, __half2& sc_lo1, __half2& sc_hi0, __half2& sc_hi1
) {
    if constexpr (ALL_NORMAL_SCALES) {
        const uint32_t sel = (t & 2) ? 0x4341u : 0x4240u;
        const uint32_t p_lo = ((__byte_perm(s.x, 0u, sel)) << 7) + 0x3C003C00u;
        const uint32_t p_hi = ((__byte_perm(s.y, 0u, sel)) << 7) + 0x3C003C00u;
        const uint32_t u_lo0 = __byte_perm(p_lo, p_lo, 0x1010u);
        const uint32_t u_lo1 = __byte_perm(p_lo, p_lo, 0x3232u);
        const uint32_t u_hi0 = __byte_perm(p_hi, p_hi, 0x1010u);
        const uint32_t u_hi1 = __byte_perm(p_hi, p_hi, 0x3232u);
        sc_lo0 = *reinterpret_cast<const __half2*>(&u_lo0);
        sc_lo1 = *reinterpret_cast<const __half2*>(&u_lo1);
        sc_hi0 = *reinterpret_cast<const __half2*>(&u_hi0);
        sc_hi1 = *reinterpret_cast<const __half2*>(&u_hi1);
    } else {
        const int sh0 = (t & 2) ? 8 : 0;
        const int sh1 = sh0 + 16;
        sc_lo0 = fp8_e4m3_to_h2_x128((s.x >> sh0) & 0xFFu);
        sc_lo1 = fp8_e4m3_to_h2_x128((s.x >> sh1) & 0xFFu);
        sc_hi0 = fp8_e4m3_to_h2_x128((s.y >> sh0) & 0xFFu);
        sc_hi1 = fp8_e4m3_to_h2_x128((s.y >> sh1) & 0xFFu);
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

// Layout-2 (m16n8k64) W4A16 Tensor Core HMMA for one 32-K half (w_lo = row g, w_hi = row g+8):
//   Unpacks 2 half2s per row at a time (peak 4 live half2 regs -> 0 register spills!) and issues
//   two mma.m16n8k16.f16 instructions with exact power-of-2 folded scaling (final scale = scale2 * 128.0f).
__device__ __forceinline__ void mma_nvfp4_m16n8k64_half32_hmul2(
    uint32_t w_lo,
    uint32_t w_hi,
    uint2 xv_a,
    uint2 xv_b,
    __half2 sc_lo,
    __half2 sc_hi,
    float& c0, float& c1, float& c2, float& c3
) {
    constexpr uint32_t S_MASK = 0x80008000u;
    constexpr uint32_t E_MASK = 0x0E000E00u;
    {
        uint32_t u_lo0 = moe_lop3_and_or(w_lo << 9, E_MASK, (w_lo << 12) & S_MASK);
        uint32_t u_hi0 = moe_lop3_and_or(w_hi << 9, E_MASK, (w_hi << 12) & S_MASK);
        uint32_t u_lo1 = moe_lop3_and_or(w_lo << 5, E_MASK, (w_lo <<  8) & S_MASK);
        uint32_t u_hi1 = moe_lop3_and_or(w_hi << 5, E_MASK, (w_hi <<  8) & S_MASK);
        __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&u_lo0), sc_lo);
        __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&u_hi0), sc_hi);
        __half2 a2 = __hmul2(*reinterpret_cast<const __half2*>(&u_lo1), sc_lo);
        __half2 a3 = __hmul2(*reinterpret_cast<const __half2*>(&u_hi1), sc_hi);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(*reinterpret_cast<const uint32_t*>(&a0)),
              "r"(*reinterpret_cast<const uint32_t*>(&a1)),
              "r"(*reinterpret_cast<const uint32_t*>(&a2)),
              "r"(*reinterpret_cast<const uint32_t*>(&a3)),
              "r"(xv_a.x), "r"(xv_a.y));
    }
    {
        uint32_t u_lo2 = moe_lop3_and_or(w_lo << 1, E_MASK, (w_lo << 4) & S_MASK);
        uint32_t u_hi2 = moe_lop3_and_or(w_hi << 1, E_MASK, (w_hi << 4) & S_MASK);
        uint32_t u_lo3 = moe_lop3_and_or(w_lo >> 3, E_MASK,  w_lo       & S_MASK);
        uint32_t u_hi3 = moe_lop3_and_or(w_hi >> 3, E_MASK,  w_hi       & S_MASK);
        __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&u_lo2), sc_lo);
        __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&u_hi2), sc_hi);
        __half2 a2 = __hmul2(*reinterpret_cast<const __half2*>(&u_lo3), sc_lo);
        __half2 a3 = __hmul2(*reinterpret_cast<const __half2*>(&u_hi3), sc_hi);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(*reinterpret_cast<const uint32_t*>(&a0)),
              "r"(*reinterpret_cast<const uint32_t*>(&a1)),
              "r"(*reinterpret_cast<const uint32_t*>(&a2)),
              "r"(*reinterpret_cast<const uint32_t*>(&a3)),
              "r"(xv_b.x), "r"(xv_b.y));
    }
}

// ============================================================================
// Blackwell (sm_120a / sm_121a) Block-Scaled FP4 (NVFP4 E2M1 + UE4M3) Helpers
// ============================================================================

// Branchless round-to-nearest-even FP32 -> E2M1 nibble (bit 3 = sign, bits 2:0 = magnitude 0..7).
// Matches hardware cvt.rn.satfinite.e2m1x2.f32 bit-for-bit on all finite inputs.
__device__ __forceinline__ uint32_t e2m1_nib_f32_rne(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint32_t sign = (u >> 28) & 8u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    const uint32_t code =
        (uint32_t)(mag >= 0x3E800001u) +
        (uint32_t)(mag >= 0x3F400000u) +
        (uint32_t)(mag >= 0x3FA00001u) +
        (uint32_t)(mag >= 0x3FE00000u) +
        (uint32_t)(mag >= 0x40200001u) +
        (uint32_t)(mag >= 0x40600000u) +
        (uint32_t)(mag >= 0x40A00001u);
    return sign | code;
}

// Pack 8 FP32 values into 8 contiguous E2M1 nibbles (v0 in bits 3:0 .. v7 in bits 31:28).
// Uses native F2FP.SATFINITE.E2M1.F32 + PACK_AB_MERGE_C on sm_120a, and branchless RNE on sm_121a / sm_80..90.
__device__ __forceinline__ uint32_t pack_f32x8_to_e2m1x8_rne(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
#if AMPEREGEN_HAS_BLACKWELL_E2M1_CVT
    uint32_t bits;
    asm(
        "{\n"
        ".reg .b8 byte0, byte1, byte2, byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}\n"
        : "=r"(bits)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return bits;
#else
    return (e2m1_nib_f32_rne(v0) <<  0) |
           (e2m1_nib_f32_rne(v1) <<  4) |
           (e2m1_nib_f32_rne(v2) <<  8) |
           (e2m1_nib_f32_rne(v3) << 12) |
           (e2m1_nib_f32_rne(v4) << 16) |
           (e2m1_nib_f32_rne(v5) << 20) |
           (e2m1_nib_f32_rne(v6) << 24) |
           (e2m1_nib_f32_rne(v7) << 28);
#endif
}

// Convert non-negative FP32 -> unsigned FP8 UE4M3 (0x00..0x7E, max finite 448.0, bit 7 always 0).
__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float v) {
    v = fminf(fmaxf(v, 0.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3) & 0x7Fu);
}

#if AMPEREGEN_HAS_BLACKWELL_FP4
// Native Blackwell sm_120a/sm_121a NVFP4 block-scaled MMA (16x8x64, E2M1 x E2M1, UE4M3 block-16 scales):
//   A (16x64 E2M1, row-major): lane (g=lane>>2, t=lane&3) holds:
//     a0 = row g,   k =  0 + 8*t + (0..7)
//     a1 = row g+8, k =  0 + 8*t + (0..7)
//     a2 = row g,   k = 32 + 8*t + (0..7)
//     a3 = row g+8, k = 32 + 8*t + (0..7)
//   B (64x8 E2M1, col-major): lane (g, t) holds:
//     b0 = col g,   k =  0 + 8*t + (0..7)
//     b1 = col g,   k = 32 + 8*t + (0..7)
//   SFA (16x4 UE4M3, scale_vec::4X, tidA=0, bidA=0):
//     lane (g, t=0) supplies row g   scales {k_blk=0..3}; lane (g, t=1) supplies row g+8 scales {k_blk=0..3}
//   SFB (4x8 UE4M3, scale_vec::4X, tidB=0, bidB=0):
//     lane (g, t=0) supplies col g   scales {k_blk=0..3}
//   D/C (16x8 FP32): standard SM80_16x8_Row accumulator layout.
__device__ __forceinline__ void mma_nvfp4_m16n8k64_ue4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    constexpr uint16_t kZero = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kZero), "h"(kZero),
          "r"(sfb), "h"(kZero), "h"(kZero));
}
#endif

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
