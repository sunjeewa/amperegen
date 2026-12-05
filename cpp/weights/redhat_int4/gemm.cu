#include "weights/weight_backend.hpp"
#include "runtime/cuda_utils.cuh"
#include <cfloat>
#include <cmath>

namespace amperegen {
namespace redhat_int4 {

namespace {

// ============================================================================
// Exact BF16x2 arithmetic helpers for Marlin-style bitwise INT4 -> BF16 unpack
// ============================================================================
__device__ __forceinline__ uint32_t bf16x2_sub_u32(uint32_t a, uint32_t b) {
    __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&a);
    __nv_bfloat162 hb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162 hc = __hsub2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ uint32_t bf16x2_mul_u32(uint32_t a, uint32_t b) {
    __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&a);
    __nv_bfloat162 hb = *reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162 hc = __hmul2(ha, hb);
    return *reinterpret_cast<const uint32_t*>(&hc);
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Fast unscaled unpack: ONE uint32 -> 4 exact signed integer BF16x2 registers [-8..+7].
__device__ __forceinline__ void unpack_int4x8_s4_bf16x2x4(
    uint32_t w,
    uint32_t& a0,
    uint32_t& a1,
    uint32_t& a2,
    uint32_t& a3
) {
    constexpr uint32_t MAGIC_4300 = 0x43004300u; // bf16x2(128.0, 128.0)
    constexpr uint32_t SUB_136    = 0x43084308u; // bf16x2(136.0, 136.0)
    constexpr uint32_t MASK_0F    = 0x000F000Fu;

    uint32_t r0 = lop3_and_or(w,       MASK_0F, MAGIC_4300);
    uint32_t r1 = lop3_and_or(w >> 4,  MASK_0F, MAGIC_4300);
    uint32_t r2 = lop3_and_or(w >> 8,  MASK_0F, MAGIC_4300);
    uint32_t r3 = lop3_and_or(w >> 12, MASK_0F, MAGIC_4300);

    a0 = bf16x2_sub_u32(r0, SUB_136);
    a1 = bf16x2_sub_u32(r1, SUB_136);
    a2 = bf16x2_sub_u32(r2, SUB_136);
    a3 = bf16x2_sub_u32(r3, SUB_136);
}

__device__ __forceinline__ void unpack_int4x8_to_bf16x2x4(
    uint32_t w,
    uint32_t sc_lo_u32,
    uint32_t sc_hi_u32,
    uint32_t& a0,
    uint32_t& a1,
    uint32_t& a2,
    uint32_t& a3
) {
    unpack_int4x8_s4_bf16x2x4(w, a0, a1, a2, a3);
    a0 = bf16x2_mul_u32(a0, sc_lo_u32);
    a1 = bf16x2_mul_u32(a1, sc_hi_u32);
    a2 = bf16x2_mul_u32(a2, sc_lo_u32);
    a3 = bf16x2_mul_u32(a3, sc_hi_u32);
}

// Offline weight packer: compressed-tensors I32 [N, K/8] -> warp-MMA [N/16, K/64, 32] uint4
__global__ void pack_int4_mma_kernel(
    const uint32_t* __restrict__ W_i32,
    uint4* __restrict__ W_packed,
    int N, int K
) {
    int k64 = blockIdx.x;
    int n_tile = blockIdx.y;
    int lane = threadIdx.x;
    int g = lane >> 2;
    int t = lane & 3;

    int n_lo = n_tile * 16 + g;
    int n_hi = n_lo + 8;
    int k_words = K >> 3;
    const uint32_t* row_lo = W_i32 + (size_t)n_lo * k_words;
    const uint32_t* row_hi = W_i32 + (size_t)n_hi * k_words;

    auto pack8 = [&](int k16_word_base) -> uint32_t {
        uint32_t w_lo0 = row_lo[k16_word_base + 0];
        uint32_t w_lo1 = row_lo[k16_word_base + 1];
        uint32_t w_hi0 = row_hi[k16_word_base + 0];
        uint32_t w_hi1 = row_hi[k16_word_base + 1];

        int sh = t * 8;
        uint32_t a0_lo = (w_lo0 >> (sh + 0)) & 0xFu;
        uint32_t a0_hi = (w_lo0 >> (sh + 4)) & 0xFu;
        uint32_t a1_lo = (w_hi0 >> (sh + 0)) & 0xFu;
        uint32_t a1_hi = (w_hi0 >> (sh + 4)) & 0xFu;
        uint32_t a2_lo = (w_lo1 >> (sh + 0)) & 0xFu;
        uint32_t a2_hi = (w_lo1 >> (sh + 4)) & 0xFu;
        uint32_t a3_lo = (w_hi1 >> (sh + 0)) & 0xFu;
        uint32_t a3_hi = (w_hi1 >> (sh + 4)) & 0xFu;

        return (a0_lo << 0)  | (a1_lo << 4)  | (a2_lo << 8)  | (a3_lo << 12) |
               (a0_hi << 16) | (a1_hi << 20) | (a2_hi << 24) | (a3_hi << 28);
    };

    int kw0 = k64 * 8;
    uint4 out;
    out.x = pack8(kw0 + 0);
    out.y = pack8(kw0 + 2);
    out.z = pack8(kw0 + 4);
    out.w = pack8(kw0 + 6);

    W_packed[((size_t)n_tile * (K >> 6) + k64) * 32 + lane] = out;
}

// Offline scale packer: BF16 [N, K/128] -> uint32 [N/16, K/128, 8]
__global__ void pack_int4_scales_kernel(
    const __nv_bfloat16* __restrict__ S_bf16,
    uint32_t* __restrict__ S_packed,
    int N, int K
) {
    int kb = blockIdx.x;
    int n_tile = blockIdx.y;
    int g = threadIdx.x;
    int total_kb = K >> 7;
    int n_lo = n_tile * 16 + g;
    int n_hi = n_lo + 8;

    uint16_t lo = *reinterpret_cast<const uint16_t*>(&S_bf16[(size_t)n_lo * total_kb + kb]);
    uint16_t hi = *reinterpret_cast<const uint16_t*>(&S_bf16[(size_t)n_hi * total_kb + kb]);
    S_packed[((size_t)n_tile * total_kb + kb) * 8 + g] = (uint32_t)lo | ((uint32_t)hi << 16);
}

// Quantize BF16 [N, K] -> symmetric group-128 INT4 packed directly into warp-MMA layout!
// Grid: (K / 128, N / 16), Block: 32 (1 warp handles 16 rows x 128 cols)
__global__ void quantize_bf16_to_int4_mma_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint4* __restrict__ W_packed,
    uint32_t* __restrict__ S_packed,
    int N, int K
) {
    const int kb = blockIdx.x;
    const int n_tile = blockIdx.y;
    const int lane = threadIdx.x;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int n_lo = n_tile * 16 + g;
    const int n_hi = n_lo + 8;
    const int k_base = kb * 128;

    const __nv_bfloat16* row_lo = W_bf16 + (size_t)n_lo * K + k_base;
    const __nv_bfloat16* row_hi = W_bf16 + (size_t)n_hi * K + k_base;

    float amax_lo = 0.0f;
    float amax_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int c = t * 32 + i;
        amax_lo = fmaxf(amax_lo, fabsf(__bfloat162float(row_lo[c])));
        amax_hi = fmaxf(amax_hi, fabsf(__bfloat162float(row_hi[c])));
    }
    // 4-lane reduction across t = 0..3 within each g
    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 1));
    amax_lo = fmaxf(amax_lo, __shfl_xor_sync(0xFFFFFFFFu, amax_lo, 2));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 1));
    amax_hi = fmaxf(amax_hi, __shfl_xor_sync(0xFFFFFFFFu, amax_hi, 2));

    __nv_bfloat16 sc_lo_bf = __float2bfloat16((amax_lo > 1e-12f) ? (amax_lo / 7.0f) : 1e-6f);
    __nv_bfloat16 sc_hi_bf = __float2bfloat16((amax_hi > 1e-12f) ? (amax_hi / 7.0f) : 1e-6f);
    if (t == 0) {
        uint16_t lo_u = *reinterpret_cast<const uint16_t*>(&sc_lo_bf);
        uint16_t hi_u = *reinterpret_cast<const uint16_t*>(&sc_hi_bf);
        S_packed[((size_t)n_tile * (K >> 7) + kb) * 8 + g] = (uint32_t)lo_u | ((uint32_t)hi_u << 16);
    }

    float inv_lo = 1.0f / __bfloat162float(sc_lo_bf);
    float inv_hi = 1.0f / __bfloat162float(sc_hi_bf);

    auto q4 = [](float v, float inv) -> uint32_t {
        int q = __float2int_rn(v * inv);
        if (q < -8) q = -8;
        if (q > 7)  q = 7;
        return (uint32_t)(q + 8);
    };
    auto pack8 = [&](int kk) -> uint32_t {
        uint32_t a0_lo = q4(__bfloat162float(row_lo[kk + 2 * t + 0]), inv_lo);
        uint32_t a0_hi = q4(__bfloat162float(row_lo[kk + 2 * t + 1]), inv_lo);
        uint32_t a1_lo = q4(__bfloat162float(row_hi[kk + 2 * t + 0]), inv_hi);
        uint32_t a1_hi = q4(__bfloat162float(row_hi[kk + 2 * t + 1]), inv_hi);
        uint32_t a2_lo = q4(__bfloat162float(row_lo[kk + 8 + 2 * t + 0]), inv_lo);
        uint32_t a2_hi = q4(__bfloat162float(row_lo[kk + 8 + 2 * t + 1]), inv_lo);
        uint32_t a3_lo = q4(__bfloat162float(row_hi[kk + 8 + 2 * t + 0]), inv_hi);
        uint32_t a3_hi = q4(__bfloat162float(row_hi[kk + 8 + 2 * t + 1]), inv_hi);
        return (a0_lo << 0)  | (a1_lo << 4)  | (a2_lo << 8)  | (a3_lo << 12) |
               (a0_hi << 16) | (a1_hi << 20) | (a2_hi << 24) | (a3_hi << 28);
    };

    const int total_k64 = K >> 6;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int kk0 = half * 64;
        uint4 out;
        out.x = pack8(kk0 + 0);
        out.y = pack8(kk0 + 16);
        out.z = pack8(kk0 + 32);
        out.w = pack8(kk0 + 48);
        W_packed[((size_t)n_tile * total_k64 + (kb * 2 + half)) * 32 + lane] = out;
    }
}

// Fast prefill unpack: warp-MMA INT4 -> row-major BF16 [N, K]
__global__ void unpack_dequant_int4_mma_to_bf16_kernel(
    const uint4* __restrict__ W_packed,
    const uint32_t* __restrict__ S_packed,
    __nv_bfloat16* __restrict__ W_bf16,
    int N, int K
) {
    int kb = blockIdx.x;
    int n_tile = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int total_kb = K >> 7;
    int total_k64 = K >> 6;
    int k64 = (kb << 1) + wid;

    uint32_t sc_pair = __ldg(&S_packed[((size_t)n_tile * total_kb + kb) * 8 + g]);
    uint32_t sc_lo_u32 = __byte_perm(sc_pair, sc_pair, 0x1010);
    uint32_t sc_hi_u32 = __byte_perm(sc_pair, sc_pair, 0x3232);

    uint4 w = __ldcg(W_packed + ((size_t)n_tile * total_k64 + k64) * 32 + lane);

    __shared__ __nv_bfloat16 sTile[16][128];

    int k_local = wid * 64;
    auto write_k16 = [&](uint32_t w32, int kk) {
        uint32_t a0, a1, a2, a3;
        unpack_int4x8_to_bf16x2x4(w32, sc_lo_u32, sc_hi_u32, a0, a1, a2, a3);
        *reinterpret_cast<uint32_t*>(&sTile[g][kk + 2 * t])         = a0;
        *reinterpret_cast<uint32_t*>(&sTile[g + 8][kk + 2 * t])     = a1;
        *reinterpret_cast<uint32_t*>(&sTile[g][kk + 8 + 2 * t])     = a2;
        *reinterpret_cast<uint32_t*>(&sTile[g + 8][kk + 8 + 2 * t]) = a3;
    };
    write_k16(w.x, k_local + 0);
    write_k16(w.y, k_local + 16);
    write_k16(w.z, k_local + 32);
    write_k16(w.w, k_local + 48);
    __syncthreads();

    int n0 = n_tile * 16;
    int k0 = kb * 128;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int idx = pass * 64 + tid;
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&W_bf16[(size_t)(n0 + r) * K + (k0 + c8)]) =
            *reinterpret_cast<const uint4*>(&sTile[r][c8]);
    }
}

// K1-INT4 v3: 3-stage cp.async sX + hoisted group-128 FP32 scaling (M <= 64)
template <int WARPS_N, int M_TILES>
__global__ void __launch_bounds__(WARPS_N * 32)
int4_group128_tc_gemm_v3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W_packed,
    const uint32_t* __restrict__ S_packed,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ Y_split,
    int M, int N, int K, int split_k
) {
    constexpr int BN = WARPS_N * 32;
    int cta_n = blockIdx.x * BN;
    if (cta_n >= N) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_tile0 = (cta_n >> 4) + warp_id * 2;
    int n_tile1 = n_tile0 + 1;
    int n0 = n_tile0 << 4;
    int n1 = n_tile1 << 4;

    int total_kb = K >> 7;
    int kb_per = (total_kb + split_k - 1) / split_k;
    int kb_start = blockIdx.y * kb_per;
    int kb_end = min(total_kb, kb_start + kb_per);

    float c0[2][M_TILES], c1[2][M_TILES], c2[2][M_TILES], c3[2][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            c0[nt][mt] = c1[nt][mt] = c2[nt][mt] = c3[nt][mt] = 0.0f;

    __shared__ __nv_bfloat16 sX[3][M_TILES * 8][128];

    int g = lane >> 2;
    int t = lane & 3;
    int total_k64 = K >> 6;
    const uint4* w0_base = W_packed + (size_t)n_tile0 * total_k64 * 32 + lane;
    const uint4* w1_base = W_packed + (size_t)n_tile1 * total_k64 * 32 + lane;
    const uint32_t* s0_base = S_packed + (size_t)n_tile0 * total_kb * 8 + g;
    const uint32_t* s1_base = S_packed + (size_t)n_tile1 * total_kb * 8 + g;

    if (kb_start < kb_end) {
        auto load_sX_stage = [&](int kb, int st) {
            int k_base = kb << 7;
            constexpr int TOTAL_VEC = (M_TILES * 8) * 16;
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += WARPS_N * 32) {
                int m = idx >> 4;
                int kv = (idx & 15) << 3;
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sX[st][m][kv]));
                int src_bytes = (m < M) ? 16 : 0;
                const void* gmem = (m < M) ? (X + (size_t)m * K + k_base + kv) : X;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(smem_addr), "l"(gmem), "r"(src_bytes));
            }
            asm volatile("cp.async.commit_group;\n");
        };

        load_sX_stage(kb_start, 0);
        if (kb_start + 1 < kb_end) {
            load_sX_stage(kb_start + 1, 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        int s_cur = 0;
        for (int kb = kb_start; kb < kb_end; ++kb) {
            if (kb + 2 < kb_end) {
                int s_ld = (s_cur == 0) ? 2 : (s_cur - 1);
                load_sX_stage(kb + 2, s_ld);
            }

            uint32_t sp0 = __ldg(s0_base + (size_t)kb * 8);
            uint32_t sp1 = __ldg(s1_base + (size_t)kb * 8);

            const uint4* w0_kb = w0_base + (size_t)(kb << 1) * 32;
            const uint4* w1_kb = w1_base + (size_t)(kb << 1) * 32;
            uint4 wa0 = __ldcg(w0_kb + 0);
            uint4 wa1 = __ldcg(w0_kb + 32);
            uint4 wb0 = __ldcg(w1_kb + 0);
            uint4 wb1 = __ldcg(w1_kb + 32);

            if constexpr (M_TILES <= 2) {
                float t0[2][M_TILES], t1[2][M_TILES], t2[2][M_TILES], t3[2][M_TILES];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt)
                        t0[nt][mt] = t1[nt][mt] = t2[nt][mt] = t3[nt][mt] = 0.0f;

                auto mma_k16_unscaled = [&](uint32_t wa_u32, uint32_t wb_u32, int k_off) {
                    uint32_t b0[M_TILES], b1[M_TILES];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int mr = mt * 8 + g;
                        b0[mt] = *reinterpret_cast<const uint32_t*>(&sX[s_cur][mr][k_off + 2 * t]);
                        b1[mt] = *reinterpret_cast<const uint32_t*>(&sX[s_cur][mr][k_off + 8 + 2 * t]);
                    }
                    uint32_t a0, a1, a2, a3;
                    unpack_int4x8_s4_bf16x2x4(wa_u32, a0, a1, a2, a3);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(t0[0][mt]), "+f"(t1[0][mt]), "+f"(t2[0][mt]), "+f"(t3[0][mt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[mt]), "r"(b1[mt]));
                    }
                    unpack_int4x8_s4_bf16x2x4(wb_u32, a0, a1, a2, a3);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(t0[1][mt]), "+f"(t1[1][mt]), "+f"(t2[1][mt]), "+f"(t3[1][mt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[mt]), "r"(b1[mt]));
                    }
                };

                mma_k16_unscaled(wa0.x, wb0.x, 0);
                mma_k16_unscaled(wa0.y, wb0.y, 16);
                mma_k16_unscaled(wa0.z, wb0.z, 32);
                mma_k16_unscaled(wa0.w, wb0.w, 48);
                mma_k16_unscaled(wa1.x, wb1.x, 64);
                mma_k16_unscaled(wa1.y, wb1.y, 80);
                mma_k16_unscaled(wa1.z, wb1.z, 96);
                mma_k16_unscaled(wa1.w, wb1.w, 112);

                float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sp0));
                float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sp1));
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    c0[0][mt] += t0[0][mt] * sf0.x;
                    c1[0][mt] += t1[0][mt] * sf0.x;
                    c2[0][mt] += t2[0][mt] * sf0.y;
                    c3[0][mt] += t3[0][mt] * sf0.y;
                    c0[1][mt] += t0[1][mt] * sf1.x;
                    c1[1][mt] += t1[1][mt] * sf1.x;
                    c2[1][mt] += t2[1][mt] * sf1.y;
                    c3[1][mt] += t3[1][mt] * sf1.y;
                }
            } else {
                uint32_t sc0_lo = __byte_perm(sp0, sp0, 0x1010);
                uint32_t sc0_hi = __byte_perm(sp0, sp0, 0x3232);
                uint32_t sc1_lo = __byte_perm(sp1, sp1, 0x1010);
                uint32_t sc1_hi = __byte_perm(sp1, sp1, 0x3232);

                auto mma_k16 = [&](uint32_t wa_u32, uint32_t wb_u32, int k_off) {
                    uint32_t b0[M_TILES], b1[M_TILES];
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        int mr = mt * 8 + g;
                        b0[mt] = *reinterpret_cast<const uint32_t*>(&sX[s_cur][mr][k_off + 2 * t]);
                        b1[mt] = *reinterpret_cast<const uint32_t*>(&sX[s_cur][mr][k_off + 8 + 2 * t]);
                    }
                    uint32_t a0, a1, a2, a3;
                    unpack_int4x8_to_bf16x2x4(wa_u32, sc0_lo, sc0_hi, a0, a1, a2, a3);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(c0[0][mt]), "+f"(c1[0][mt]), "+f"(c2[0][mt]), "+f"(c3[0][mt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[mt]), "r"(b1[mt]));
                    }
                    unpack_int4x8_to_bf16x2x4(wb_u32, sc1_lo, sc1_hi, a0, a1, a2, a3);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                            : "+f"(c0[1][mt]), "+f"(c1[1][mt]), "+f"(c2[1][mt]), "+f"(c3[1][mt])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[mt]), "r"(b1[mt]));
                    }
                };

                mma_k16(wa0.x, wb0.x, 0);
                mma_k16(wa0.y, wb0.y, 16);
                mma_k16(wa0.z, wb0.z, 32);
                mma_k16(wa0.w, wb0.w, 48);
                mma_k16(wa1.x, wb1.x, 64);
                mma_k16(wa1.y, wb1.y, 80);
                mma_k16(wa1.z, wb1.z, 96);
                mma_k16(wa1.w, wb1.w, 112);
            }

            if (kb + 1 < kb_end) {
                if (kb + 2 < kb_end) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();
                s_cur = (s_cur == 2) ? 0 : (s_cur + 1);
            }
        }
    }

    int n_bases[2] = {n0, n1};
    if (split_k == 1) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int nb = n_bases[nt];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 8 + 2 * t;
                int m1 = m0 + 1;
                if (m0 < M) {
                    Y[(size_t)m0 * N + (nb + g)]     = __float2bfloat16(c0[nt][mt]);
                    Y[(size_t)m0 * N + (nb + g + 8)] = __float2bfloat16(c2[nt][mt]);
                }
                if (m1 < M) {
                    Y[(size_t)m1 * N + (nb + g)]     = __float2bfloat16(c1[nt][mt]);
                    Y[(size_t)m1 * N + (nb + g + 8)] = __float2bfloat16(c3[nt][mt]);
                }
            }
        }
    } else {
        float* ys = Y_split + (size_t)blockIdx.y * M * N;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int nb = n_bases[nt];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 8 + 2 * t;
                int m1 = m0 + 1;
                if (m0 < M) {
                    ys[(size_t)m0 * N + (nb + g)]     = c0[nt][mt];
                    ys[(size_t)m0 * N + (nb + g + 8)] = c2[nt][mt];
                }
                if (m1 < M) {
                    ys[(size_t)m1 * N + (nb + g)]     = c1[nt][mt];
                    ys[(size_t)m1 * N + (nb + g + 8)] = c3[nt][mt];
                }
            }
        }
    }
}

__global__ void int4_splitk_reduce_to_bf16_kernel(
    const float* __restrict__ Y_split,
    __nv_bfloat16* __restrict__ Y,
    size_t MN4,
    int split_k
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN4) return;
    const float4* ys4 = reinterpret_cast<const float4*>(Y_split);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll 8
    for (int s = 0; s < split_k; ++s) {
        float4 v = ys4[(size_t)s * MN4 + i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    uint2 out;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&out);
    p[0] = __floats2bfloat162_rn(acc.x, acc.y);
    p[1] = __floats2bfloat162_rn(acc.z, acc.w);
    reinterpret_cast<uint2*>(Y)[i] = out;
}

// Single-launch fused B=1 INT4 LM-head + global greedy argmax + MTP step commit!
// For K <= 4096: loads entire X[1, K] into SMEM ONCE (1 __syncthreads() total instead of K/128!)
// Never writes [1, VOCAB] logits to HBM and eliminates launch_argmax + commit_greedy_step!
__global__ void __launch_bounds__(128)
int4_group128_tc_gemm_argmax_step_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint4* __restrict__ W_packed,
    const uint32_t* __restrict__ S_packed,
    float* __restrict__ d_blk_vals,
    int32_t* __restrict__ d_blk_idxs,
    int32_t* __restrict__ d_done_cnt,
    int32_t* __restrict__ d_cur_tok,
    int32_t* __restrict__ d_out_candidates,
    int N, int K, int step
) {
    constexpr int WARPS_N = 4;
    constexpr int BN = WARPS_N * 32; // 128
    const int cta_n = blockIdx.x * BN;
    if (cta_n >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_tile0 = (cta_n >> 4) + warp_id * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 << 4;
    const int n1 = n_tile1 << 4;
    const int total_kb = K >> 7;
    const int total_k64 = K >> 6;

    float c0_0 = 0.0f, c2_0 = 0.0f;
    float c0_1 = 0.0f, c2_1 = 0.0f;

    // Load entire X[1, K] (K <= 4096 -> <= 8 KB!) into SMEM ONCE -> ZERO __syncthreads() in K-loop!
    __shared__ __nv_bfloat16 sX_full[4096];
    const int k_vec = K >> 3; // K / 8 uint4s (256 for K=2048 -> 2 uint4/thread)
    for (int i = tid; i < k_vec; i += 128) {
        reinterpret_cast<uint4*>(sX_full)[i] = __ldg(reinterpret_cast<const uint4*>(X) + i);
    }
    __syncthreads();

    const uint4* w0_base = W_packed + (size_t)n_tile0 * total_k64 * 32 + lane;
    const uint4* w1_base = W_packed + (size_t)n_tile1 * total_k64 * 32 + lane;
    const uint32_t* s0_base = S_packed + (size_t)n_tile0 * total_kb * 8 + g;
    const uint32_t* s1_base = S_packed + (size_t)n_tile1 * total_kb * 8 + g;

    // Double-buffered HBM weight prefetching across kb = 0..total_kb-1!
    uint32_t sp0 = __ldg(s0_base);
    uint32_t sp1 = __ldg(s1_base);
    uint4 wa0 = __ldcg(w0_base + 0);
    uint4 wa1 = __ldcg(w0_base + 32);
    uint4 wb0 = __ldcg(w1_base + 0);
    uint4 wb1 = __ldcg(w1_base + 32);

    for (int kb = 0; kb < total_kb; ++kb) {
        uint32_t sp0_n = 0, sp1_n = 0;
        uint4 wa0_n, wa1_n, wb0_n, wb1_n;
        if (kb + 1 < total_kb) {
            sp0_n = __ldg(s0_base + (size_t)(kb + 1) * 8);
            sp1_n = __ldg(s1_base + (size_t)(kb + 1) * 8);
            const uint4* w0_nx = w0_base + (size_t)((kb + 1) << 1) * 32;
            const uint4* w1_nx = w1_base + (size_t)((kb + 1) << 1) * 32;
            wa0_n = __ldcg(w0_nx + 0);
            wa1_n = __ldcg(w0_nx + 32);
            wb0_n = __ldcg(w1_nx + 0);
            wb1_n = __ldcg(w1_nx + 32);
        }

        float t0_0 = 0.0f, t1_0 = 0.0f, t2_0 = 0.0f, t3_0 = 0.0f;
        float t0_1 = 0.0f, t1_1 = 0.0f, t2_1 = 0.0f, t3_1 = 0.0f;
        const int k_base = kb << 7;

        auto mma_k16 = [&](uint32_t wa_u32, uint32_t wb_u32, int k_off) {
            uint32_t b0 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sX_full[k_base + k_off + 2 * t]) : 0u;
            uint32_t b1 = (g == 0) ? *reinterpret_cast<const uint32_t*>(&sX_full[k_base + k_off + 8 + 2 * t]) : 0u;
            uint32_t a0, a1, a2, a3;
            unpack_int4x8_s4_bf16x2x4(wa_u32, a0, a1, a2, a3);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(t0_0), "+f"(t1_0), "+f"(t2_0), "+f"(t3_0)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            unpack_int4x8_s4_bf16x2x4(wb_u32, a0, a1, a2, a3);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(t0_1), "+f"(t1_1), "+f"(t2_1), "+f"(t3_1)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        };

        mma_k16(wa0.x, wb0.x, 0);
        mma_k16(wa0.y, wb0.y, 16);
        mma_k16(wa0.z, wb0.z, 32);
        mma_k16(wa0.w, wb0.w, 48);
        mma_k16(wa1.x, wb1.x, 64);
        mma_k16(wa1.y, wb1.y, 80);
        mma_k16(wa1.z, wb1.z, 96);
        mma_k16(wa1.w, wb1.w, 112);

        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sp0));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sp1));
        c0_0 = fmaf(t0_0, sf0.x, c0_0); c2_0 = fmaf(t2_0, sf0.y, c2_0);
        c0_1 = fmaf(t0_1, sf1.x, c0_1); c2_1 = fmaf(t2_1, sf1.y, c2_1);

        if (kb + 1 < total_kb) {
            sp0 = sp0_n; sp1 = sp1_n;
            wa0 = wa0_n; wa1 = wa1_n; wb0 = wb0_n; wb1 = wb1_n;
        }
    }

    // Per-CTA argmax across BN=128 logits (only t==0 holds m=0 outputs!)
    float bv = -FLT_MAX;
    int bi = N;
    if (t == 0) {
        auto upd = [&](float v, int idx) {
            if (idx < N && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
        };
        upd(c0_0, n0 + g);
        upd(c2_0, n0 + g + 8);
        upd(c0_1, n1 + g);
        upd(c2_1, n1 + g + 8);
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, s);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, s);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float s_mv[4];
    __shared__ int s_mi[4];
    __shared__ int s_am_last;
    if (lane == 0) { s_mv[warp_id] = bv; s_mi[warp_id] = bi; }
    __syncthreads();

    if (tid == 0) {
        float rv = s_mv[0]; int ri = s_mi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_mv[w] > rv || (s_mv[w] == rv && s_mi[w] < ri)) { rv = s_mv[w]; ri = s_mi[w]; }
        }
        d_blk_vals[blockIdx.x] = rv;
        d_blk_idxs[blockIdx.x] = ri;
        __threadfence();
        int prev = atomicAdd(d_done_cnt, 1);
        if (prev == (int)gridDim.x - 1) {
            *d_done_cnt = 0;
            s_am_last = 1;
        } else {
            s_am_last = 0;
        }
    }
    __syncthreads();

    if (s_am_last) {
        float gv = -FLT_MAX;
        int gi = N;
        for (int i = tid; i < (int)gridDim.x; i += 128) {
            float v = __ldcg(&d_blk_vals[i]);
            int idx = __ldcg(&d_blk_idxs[i]);
            if (v > gv || (v == gv && idx < gi)) { gv = v; gi = idx; }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, s);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, s);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) { s_mv[warp_id] = gv; s_mi[warp_id] = gi; }
        __syncthreads();
        if (tid == 0) {
            float rv = s_mv[0]; int ri = s_mi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_mv[w] > rv || (s_mv[w] == rv && s_mi[w] < ri)) { rv = s_mv[w]; ri = s_mi[w]; }
            }
            d_cur_tok[0] = ri;
            d_out_candidates[step + 1] = ri;
        }
    }
}

} // namespace

void launch_pack_int4_mma(
    const uint32_t* d_w_i32,
    uint4* d_w_packed,
    int N, int K,
    cudaStream_t stream
) {
    dim3 grid(K / 64, N / 16);
    pack_int4_mma_kernel<<<grid, 32, 0, stream>>>(d_w_i32, d_w_packed, N, K);
}

void launch_pack_int4_scales(
    const __nv_bfloat16* d_scales_bf16,
    uint32_t* d_scales_packed,
    int N, int K,
    cudaStream_t stream
) {
    dim3 grid(K / 128, N / 16);
    pack_int4_scales_kernel<<<grid, 8, 0, stream>>>(d_scales_bf16, d_scales_packed, N, K);
}

void launch_quantize_bf16_to_int4_mma(
    const __nv_bfloat16* d_w_bf16,
    uint4* d_w_packed,
    uint32_t* d_scales_packed,
    int N, int K,
    cudaStream_t stream
) {
    dim3 grid(K / 128, N / 16);
    quantize_bf16_to_int4_mma_kernel<<<grid, 32, 0, stream>>>(d_w_bf16, d_w_packed, d_scales_packed, N, K);
}

void launch_int4_linear(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const QuantLinearWeight& W,
    __nv_bfloat16* Y,
    float* d_splitk_scratch,
    __nv_bfloat16* d_bf16_scratch,
    int M,
    cudaStream_t stream
) {
    if (M == 0) return;
    int N = W.N;
    int K = W.K;
    const uint4* w_packed = static_cast<const uint4*>(W.w_packed);
    const uint32_t* scales_packed = static_cast<const uint32_t*>(W.scales);

    if (M <= 64) {
        int wn = 4;
        int sk = 4;
        if (N >= 65536) {
            wn = 4;
            sk = 1;
        } else if (N >= 32768) {
            wn = 4;
            sk = (M <= 1 && d_splitk_scratch != nullptr) ? 2 : 1;
        } else if (N >= 14000) {
            wn = 4;
            sk = (M <= 16) ? 4 : 2;
        } else if (K >= 16384) {
            wn = (M <= 16) ? 2 : 4;
            sk = (M <= 16) ? 8 : 4;
        } else {
            wn = (M <= 16) ? 2 : 4;
            sk = (M <= 16) ? 4 : 2;
        }
        if (d_splitk_scratch == nullptr) sk = 1;
        int max_sk = K / 128;
        if (sk > max_sk) sk = max_sk;
        if (sk < 1) sk = 1;

        int bn = wn * 32;
        int blocks_n = (N + bn - 1) / bn;

        for (int m_off = 0; m_off < M; m_off += 32) {
            int mc = min(32, M - m_off);
            const __nv_bfloat16* Xc = X + (size_t)m_off * K;
            __nv_bfloat16* Yc = Y + (size_t)m_off * N;
            dim3 grid(blocks_n, sk);
            int th = wn * 32;
            if (mc <= 8) {
                if (wn == 2) int4_group128_tc_gemm_v3_kernel<2, 1><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
                else         int4_group128_tc_gemm_v3_kernel<4, 1><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
            } else if (mc <= 16) {
                if (wn == 2) int4_group128_tc_gemm_v3_kernel<2, 2><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
                else         int4_group128_tc_gemm_v3_kernel<4, 2><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
            } else {
                if (wn == 2) int4_group128_tc_gemm_v3_kernel<2, 4><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
                else         int4_group128_tc_gemm_v3_kernel<4, 4><<<grid, th, 0, stream>>>(Xc, w_packed, scales_packed, Yc, d_splitk_scratch, mc, N, K, sk);
            }
            if (sk > 1) {
                size_t mn4 = ((size_t)mc * N) >> 2;
                int4_splitk_reduce_to_bf16_kernel<<<(mn4 + 255) / 256, 256, 0, stream>>>(
                    d_splitk_scratch, Yc, mn4, sk);
            }
        }
    } else {
        dim3 grid(K / 128, N / 16);
        unpack_dequant_int4_mma_to_bf16_kernel<<<grid, 64, 0, stream>>>(
            w_packed, scales_packed, d_bf16_scratch, N, K);
        launch_bf16_linear(cublas, X, d_bf16_scratch, Y, M, N, K, stream, false);
    }
}

void launch_int4_linear_argmax_step(
    const __nv_bfloat16* X,
    const QuantLinearWeight& W,
    float* d_blk_vals,
    int32_t* d_blk_idxs,
    int32_t* d_done_cnt,
    int32_t* d_cur_tok,
    int32_t* d_out_candidates,
    int step,
    cudaStream_t stream
) {
    int N = W.N;
    int K = W.K;
    int blocks_n = (N + 127) / 128;
    const uint4* w_packed = static_cast<const uint4*>(W.w_packed);
    const uint32_t* scales_packed = static_cast<const uint32_t*>(W.scales);
    int4_group128_tc_gemm_argmax_step_kernel<<<blocks_n, 128, 0, stream>>>(
        X, w_packed, scales_packed,
        d_blk_vals, d_blk_idxs, d_done_cnt, d_cur_tok, d_out_candidates,
        N, K, step);
}

} // namespace redhat_int4
} // namespace amperegen
