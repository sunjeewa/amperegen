#include "kernels/inkling2_kernels.cuh"
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

// Exact FP8 E4M3FN byte -> float (no FP32 subnormal inputs to FMA!)
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (uint32_t)(b & 0x80u) << 24;
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0) {
        float mag = (float)m * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// Ultra-fast parallel 8-nibble E2M1 -> 4x exact IEEE FP16 __half2 (3.2x fewer INT32 ops!)
// Every E2M1 nibble (sign, mag in 0..7) equals FP16(sign<<15 | mag<<9) * 2^14 bit-for-bit!
// Output pairs match (0,4), (1,5), (2,6), (3,7) -> matches permuted 128-bit sX load!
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

// Load K BF16 elements (K % 8 == 0) via 128-bit uint4 into permuted __half2 SMEM:
// each 8 elements [0..7] -> [(0,4), (1,5), (2,6), (3,7)]!
__device__ __forceinline__ void load_bf16_to_perm_h2_smem(
    const __nv_bfloat16* __restrict__ src,
    __half2* __restrict__ dst,
    int K,
    int tid
) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    int n8 = K >> 3;
    for (int i = tid; i < n8; i += 256) {
        uint4 v = __ldg(src4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f01 = __bfloat1622float2(b2[0]);
        float2 f23 = __bfloat1622float2(b2[1]);
        float2 f45 = __bfloat1622float2(b2[2]);
        float2 f67 = __bfloat1622float2(b2[3]);
        auto cl = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
        dst[i * 4 + 0] = __floats2half2_rn(cl(f01.x), cl(f45.x));
        dst[i * 4 + 1] = __floats2half2_rn(cl(f01.y), cl(f45.y));
        dst[i * 4 + 2] = __floats2half2_rn(cl(f23.x), cl(f67.x));
        dst[i * 4 + 3] = __floats2half2_rn(cl(f23.y), cl(f67.y));
    }
}

// 16-element NVFP4 block dot product using parallel 8-nibble unpack + HFMA2 -> FP32 scalar!
__device__ __forceinline__ float dot_e2m1_block16_h2_fast(uint2 p, const __half2* __restrict__ sx2) {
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

    float2 f = __half22float2(__hadd2(acc0, acc1));
    return f.x + f.y;
}

// Fast exact FP8 E4M3 (scale = 1.0) -> 2x BF16x2 bit-unpack on sm_80!
__device__ __forceinline__ void fp8x4_to_bf16x2_unit(uint32_t w, uint32_t& out01, uint32_t& out23) {
    constexpr uint32_t SCALE_2P120 = 0x7B807B80u;
    uint32_t t01 = __byte_perm(w, 0, 0x4140);
    uint32_t t23 = __byte_perm(w, 0, 0x4342);
    uint32_t r01 = ((t01 & 0x00800080u) << 8) | ((t01 & 0x007F007Fu) << 4);
    uint32_t r23 = ((t23 & 0x00800080u) << 8) | ((t23 & 0x007F007Fu) << 4);
    __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&SCALE_2P120);
    __nv_bfloat162 h01 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r01), s2);
    __nv_bfloat162 h23 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r23), s2);
    out01 = *reinterpret_cast<const uint32_t*>(&h01);
    out23 = *reinterpret_cast<const uint32_t*>(&h23);
}

// Branchless exact UE8M0 scale byte -> float: exp == 0 ? 2^-127 : 2^(exp - 127)
__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp) {
    uint32_t bits = exp ? ((uint32_t)exp << 23) : 0x00400000u;
    return __uint_as_float(bits);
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

__device__ __forceinline__ float capped_swiglu_gamma(float gate, float up, float gamma) {
    float sig = 1.0f / (1.0f + expf(-gate));
    float gc = Inkling2Config::MLP_GATE_SOFTCAP * tanhf(gate * (1.0f / Inkling2Config::MLP_GATE_SOFTCAP));
    float uc = Inkling2Config::MLP_UP_SOFTCAP * tanhf(up * (1.0f / Inkling2Config::MLP_UP_SOFTCAP));
    return gc * sig * uc * gamma;
}

// ============================================================================
// 1. MoE Router Top-8 (1 warp per token, 128 experts = 4 experts/lane!)
//    selection = sigmoid(logits) + bias -> top-8 (tie-break: smaller expert id)
//    weights = softmax(logsigmoid(logits[top8])) * 8.0
// ============================================================================
__global__ void inkling2_moe_route_topk8_kernel(
    const float* __restrict__ logits, // [T, 128]
    const float* __restrict__ bias,   // [128]
    int32_t* __restrict__ topk_ids,   // [T, 8]
    float* __restrict__ topk_weights, // [T, 8]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x; // 0..31

    __shared__ float s_logits[128];
    __shared__ float s_sel[128];

    const float* lrow = logits + (size_t)t * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int e = lane + i * 32;
        float lg = lrow[e];
        lg = isfinite(lg) ? lg : -FLT_MAX;
        s_logits[e] = lg;
        s_sel[e] = (lg > -FLT_MAX * 0.5f) ? ((1.0f / (1.0f + expf(-lg))) + bias[e]) : -FLT_MAX;
    }
    __syncwarp();

    // Sequential 8-step argmax with warp reduction (128 experts, exact & deterministic!)
    int chosen_id[8];
    float chosen_lg[8];

    for (int k = 0; k < 8; ++k) {
        float best_v = -FLT_MAX;
        int best_e = 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int e = lane + i * 32;
            float v = s_sel[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, s);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, s);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (best_e >= 128) {
            best_e = k;
        }
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_lg[k] = s_logits[best_e];
            s_sel[best_e] = -FLT_MAX;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float lp[8];
        float max_lp = -FLT_MAX;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float lg = chosen_lg[k];
            // Exact logsigmoid(lg) = min(lg, 0) - log1p(exp(-|lg|))
            lp[k] = fminf(lg, 0.0f) - log1pf(expf(-fabsf(lg)));
            if (lp[k] > max_lp) max_lp = lp[k];
        }
        float sum_e = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_e += expf(lp[k] - max_lp);
        float log_denom = max_lp + logf(sum_e);
        int32_t* id_out = topk_ids + (size_t)t * 8;
        float* w_out = topk_weights + (size_t)t * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            id_out[k] = chosen_id[k];
            w_out[k] = expf(lp[k] - log_denom) * Inkling2Config::ROUTE_SCALE;
        }
    }
}

// ============================================================================
// 2. 100% CUDA-Graph-Safe GPU Expert Grouper (packs duplicate expert hits into groups of <= 4!)
//    Grid: (1), Block: 128 threads (1 thread per expert e in 0..127!)
//    Supports up to T = 128 (total_slots = 1024). Runs in ~1.5 us!
// ============================================================================
__global__ void inkling2_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int32_t* __restrict__ grp_expert,     // [total_slots]
    int32_t* __restrict__ grp_count,      // [total_slots]
    int32_t* __restrict__ grp_slots,      // [total_slots * 4]
    int total_slots
) {
    int e = threadIdx.x; // 0..127
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_num_groups;
    if (e == 0) s_num_groups = 0;
    for (int i = e; i < total_slots; i += 128) {
        s_ids[i] = topk_ids[i];
        grp_count[i] = 0;
    }
    __syncthreads();

    int32_t local_slots[4];
    int n = 0;
    for (int i = 0; i < total_slots; ++i) {
        if (s_ids[i] == e) {
            local_slots[n++] = i;
            if (n == 4) {
                int g = atomicAdd(&s_num_groups, 1);
                grp_expert[g] = e;
                grp_count[g] = 4;
                grp_slots[g * 4 + 0] = local_slots[0];
                grp_slots[g * 4 + 1] = local_slots[1];
                grp_slots[g * 4 + 2] = local_slots[2];
                grp_slots[g * 4 + 3] = local_slots[3];
                n = 0;
            }
        }
    }
    if (n > 0) {
        int g = atomicAdd(&s_num_groups, 1);
        grp_expert[g] = e;
        grp_count[g] = n;
        for (int k = 0; k < n; ++k) grp_slots[g * 4 + k] = local_slots[k];
    }
}

// ============================================================================
// 2a. Fused sm_80 NVFP4 MoE Decode Kernels (T == 1 fast path & T >= 2 grouped path!)
//    W13: 16-lane half-warp per (gate, up) pair -> 144 / 16 = 9 exact iters, 128B coalesced!
//    Grid: (1152 / 16 = 72, total_slots), Block: 256 threads (16 half-warps)
// ============================================================================
__global__ void inkling2_nvfp4_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, 2304]
    const int32_t* __restrict__ topk_ids,       // [T * 8]
    const float* __restrict__ topk_weights,     // [T * 8]
    const uint8_t* __restrict__ w13_packed,     // [128, 2304, 1152]
    const __nv_fp8_e4m3* __restrict__ w13_scale,// [128, 2304, 144]
    const float* __restrict__ w13_outer,        // [128]
    __nv_bfloat16* __restrict__ mid_out,        // [T * 8, 1152]
    int total_slots
) {
    constexpr int K = Inkling2Config::HIDDEN_SIZE; // 2304
    constexpr int K_HALF = K / 2;                  // 1152 bytes/row
    constexpr int K_BLKS = K / 16;                 // 144 blocks/row = 16 * 9 exact!
    constexpr int INTER = Inkling2Config::MOE_INTER; // 1152

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tok = slot >> 3;
    int tid = threadIdx.x;
    int hw = tid >> 4;    // 0..15 (16 half-warps per CTA)
    int hlane = tid & 15; // 0..15

    __shared__ __half2 sX[K / 2];
    load_bf16_to_perm_h2_smem(x + (size_t)tok * K, sX, K, tid);
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = topk_ids[slot];
    float outer = w13_outer[e];
    float gamma = topk_weights[slot];

    size_t row_g = (size_t)e * (2 * INTER) + (size_t)(2 * j);
    size_t row_u = row_g + 1;
    const uint2* wg = reinterpret_cast<const uint2*>(w13_packed + row_g * K_HALF);
    const uint2* wu = reinterpret_cast<const uint2*>(w13_packed + row_u * K_HALF);
    const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13_scale) + row_g * K_BLKS;
    const uint8_t* su = reinterpret_cast<const uint8_t*>(w13_scale) + row_u * K_BLKS;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int blk = hlane + it * 16;
        uint2 pg = __ldg(wg + blk);
        uint2 pu = __ldg(wu + blk);
        float sc_g = fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = fp8_e4m3_to_f32(__ldg(su + blk));
        const __half2* sx2 = sX + blk * 8;

        float dot_g = dot_e2m1_block16_h2_fast(pg, sx2);
        float dot_u = dot_e2m1_block16_h2_fast(pu, sx2);
        sum_g = fmaf(dot_g, sc_g, sum_g);
        sum_u = fmaf(dot_u, sc_u, sum_u);
    }

    sum_g = subwarp_sum16(sum_g) * outer;
    sum_u = subwarp_sum16(sum_u) * outer;

    if (hlane == 0) {
        mid_out[(size_t)slot * INTER + j] = __float2bfloat16(capped_swiglu_gamma(sum_g, sum_u, gamma));
    }
}

// Zero-spill compile-time CNT (1..4) helper for grouped NVFP4 W13!
template <int CNT>
__device__ __forceinline__ void nvfp4_w13_run_cnt(
    const __half2 (*sX)[Inkling2Config::HIDDEN_SIZE / 2],
    const uint2* wg, const uint2* wu,
    const uint8_t* sg, const uint8_t* su,
    float outer,
    const int* slots,
    const float* topk_weights,
    __nv_bfloat16* mid_out,
    int j, int hlane
) {
    constexpr int INTER = Inkling2Config::MOE_INTER;
    float sum_g[CNT];
    float sum_u[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) { sum_g[c] = 0.0f; sum_u[c] = 0.0f; }

    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int blk = hlane + it * 16;
        uint2 pg = __ldg(wg + blk);
        uint2 pu = __ldg(wu + blk);
        float sc_g = fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = fp8_e4m3_to_f32(__ldg(su + blk));

        // Gate weights unpacked ONCE for all CNT tokens!
        {
            __half2 h0, h1, h2, h3;
            __half2 a0[CNT], a1[CNT];
            unpack_e2m1x8_to_h2x4(pg.x, h0, h1, h2, h3);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const __half2* sx = sX[c] + blk * 8;
                a0[c] = __hfma2(h2, sx[2], __hmul2(h0, sx[0]));
                a1[c] = __hfma2(h3, sx[3], __hmul2(h1, sx[1]));
            }
            unpack_e2m1x8_to_h2x4(pg.y, h0, h1, h2, h3);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const __half2* sx = sX[c] + blk * 8 + 4;
                a0[c] = __hfma2(h2, sx[2], __hfma2(h0, sx[0], a0[c]));
                a1[c] = __hfma2(h3, sx[3], __hfma2(h1, sx[1], a1[c]));
                float2 f = __half22float2(__hadd2(a0[c], a1[c]));
                sum_g[c] = fmaf(f.x + f.y, sc_g, sum_g[c]);
            }
        }
        // Up weights unpacked ONCE for all CNT tokens!
        {
            __half2 h0, h1, h2, h3;
            __half2 a0[CNT], a1[CNT];
            unpack_e2m1x8_to_h2x4(pu.x, h0, h1, h2, h3);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const __half2* sx = sX[c] + blk * 8;
                a0[c] = __hfma2(h2, sx[2], __hmul2(h0, sx[0]));
                a1[c] = __hfma2(h3, sx[3], __hmul2(h1, sx[1]));
            }
            unpack_e2m1x8_to_h2x4(pu.y, h0, h1, h2, h3);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const __half2* sx = sX[c] + blk * 8 + 4;
                a0[c] = __hfma2(h2, sx[2], __hfma2(h0, sx[0], a0[c]));
                a1[c] = __hfma2(h3, sx[3], __hfma2(h1, sx[1], a1[c]));
                float2 f = __half22float2(__hadd2(a0[c], a1[c]));
                sum_u[c] = fmaf(f.x + f.y, sc_u, sum_u[c]);
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        float sg_f = subwarp_sum16(sum_g[c]) * outer;
        float su_f = subwarp_sum16(sum_u[c]) * outer;
        if (hlane == 0) {
            int sl = slots[c];
            mid_out[(size_t)sl * INTER + j] = __float2bfloat16(capped_swiglu_gamma(sg_f, su_f, topk_weights[sl]));
        }
    }
}

// Grouped NVFP4 W13 decode (1..4 tokens sharing expert e read & unpack W13 ONCE, zero register spills!)
__global__ void inkling2_nvfp4_w13_swiglu_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, 2304]
    const float* __restrict__ topk_weights,     // [T * 8]
    const int32_t* __restrict__ grp_expert,     // [total_slots]
    const int32_t* __restrict__ grp_count,      // [total_slots]
    const int32_t* __restrict__ grp_slots,      // [total_slots * 4]
    const uint8_t* __restrict__ w13_packed,     // [128, 2304, 1152]
    const __nv_fp8_e4m3* __restrict__ w13_scale,// [128, 2304, 144]
    const float* __restrict__ w13_outer,        // [128]
    __nv_bfloat16* __restrict__ mid_out,        // [T * 8, 1152]
    int total_slots
) {
    constexpr int K = Inkling2Config::HIDDEN_SIZE;
    constexpr int K_HALF = K / 2;
    constexpr int K_BLKS = K / 16;
    constexpr int INTER = Inkling2Config::MOE_INTER;

    int g = blockIdx.y;
    if (g >= total_slots) return;
    int cnt = grp_count[g];
    if (cnt == 0) return;

    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ __half2 sX[4][K / 2]; // 18.4 KB SMEM
    int slots[4];
    for (int c = 0; c < cnt; ++c) {
        int sl = grp_slots[g * 4 + c];
        slots[c] = sl;
        load_bf16_to_perm_h2_smem(x + (size_t)(sl >> 3) * K, sX[c], K, tid);
    }
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = grp_expert[g];
    float outer = w13_outer[e];
    size_t row_g = (size_t)e * (2 * INTER) + (size_t)(2 * j);
    size_t row_u = row_g + 1;
    const uint2* wg = reinterpret_cast<const uint2*>(w13_packed + row_g * K_HALF);
    const uint2* wu = reinterpret_cast<const uint2*>(w13_packed + row_u * K_HALF);
    const uint8_t* sg = reinterpret_cast<const uint8_t*>(w13_scale) + row_g * K_BLKS;
    const uint8_t* su = reinterpret_cast<const uint8_t*>(w13_scale) + row_u * K_BLKS;

    if (cnt == 1)      nvfp4_w13_run_cnt<1>(sX, wg, wu, sg, su, outer, slots, topk_weights, mid_out, j, hlane);
    else if (cnt == 2) nvfp4_w13_run_cnt<2>(sX, wg, wu, sg, su, outer, slots, topk_weights, mid_out, j, hlane);
    else if (cnt == 3) nvfp4_w13_run_cnt<3>(sX, wg, wu, sg, su, outer, slots, topk_weights, mid_out, j, hlane);
    else               nvfp4_w13_run_cnt<4>(sX, wg, wu, sg, su, outer, slots, topk_weights, mid_out, j, hlane);
}

// NVFP4 W2 decode (T == 1): 8-lane quarter-warp per output row -> 72 / 8 = 9 exact iters!
// Grid: (2304 / 32 = 72, total_slots), Block: 256 threads (32 quarter-warps)
__global__ void inkling2_nvfp4_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ mid,     // [T * 8, 1152]
    const int32_t* __restrict__ topk_ids,      // [T * 8]
    const uint8_t* __restrict__ w2_packed,     // [128, 2304, 576]
    const __nv_fp8_e4m3* __restrict__ w2_scale,// [128, 2304, 72]
    const float* __restrict__ w2_outer,        // [128]
    float* __restrict__ partial_out,           // [T * 8, 2304]
    int total_slots
) {
    constexpr int N = Inkling2Config::HIDDEN_SIZE; // 2304
    constexpr int K = Inkling2Config::MOE_INTER;   // 1152
    constexpr int K_HALF = K / 2;                  // 576 bytes/row
    constexpr int K_BLKS = K / 16;                 // 72 blocks/row = 8 * 9 exact!

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tid = threadIdx.x;
    int qw = tid >> 3;    // 0..31 (32 quarter-warps per CTA)
    int qlane = tid & 7;  // 0..7

    __shared__ __half2 sM[K / 2];
    load_bf16_to_perm_h2_smem(mid + (size_t)slot * K, sM, K, tid);
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = topk_ids[slot];
    float outer = w2_outer[e];
    size_t wrow = (size_t)e * N + row_local;
    const uint2* wp = reinterpret_cast<const uint2*>(w2_packed + wrow * K_HALF);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(w2_scale) + wrow * K_BLKS;

    float sum = 0.0f;
    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int blk = qlane + it * 8;
        uint2 p = __ldg(wp + blk);
        float sc = fp8_e4m3_to_f32(__ldg(sp + blk));
        const __half2* sm2 = sM + blk * 8;
        float dot = dot_e2m1_block16_h2_fast(p, sm2);
        sum = fmaf(dot, sc, sum);
    }
    sum = subwarp_sum8(sum) * outer;
    if (qlane == 0) {
        partial_out[(size_t)slot * N + row_local] = sum;
    }
}

// Zero-spill compile-time CNT (1..4) helper for grouped NVFP4 W2!
template <int CNT>
__device__ __forceinline__ void nvfp4_w2_run_cnt(
    const __half2 (*sM)[Inkling2Config::MOE_INTER / 2],
    const uint2* wp,
    const uint8_t* sp,
    float outer,
    const int* slots,
    float* partial_out,
    int row_local, int qlane
) {
    constexpr int N = Inkling2Config::HIDDEN_SIZE;
    float sum[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) sum[c] = 0.0f;

    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int blk = qlane + it * 8;
        uint2 p = __ldg(wp + blk);
        float sc = fp8_e4m3_to_f32(__ldg(sp + blk));
        __half2 h0, h1, h2, h3;
        __half2 a0[CNT], a1[CNT];
        unpack_e2m1x8_to_h2x4(p.x, h0, h1, h2, h3);
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const __half2* sm = sM[c] + blk * 8;
            a0[c] = __hfma2(h2, sm[2], __hmul2(h0, sm[0]));
            a1[c] = __hfma2(h3, sm[3], __hmul2(h1, sm[1]));
        }
        unpack_e2m1x8_to_h2x4(p.y, h0, h1, h2, h3);
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const __half2* sm = sM[c] + blk * 8 + 4;
            a0[c] = __hfma2(h2, sm[2], __hfma2(h0, sm[0], a0[c]));
            a1[c] = __hfma2(h3, sm[3], __hfma2(h1, sm[1], a1[c]));
            float2 f = __half22float2(__hadd2(a0[c], a1[c]));
            sum[c] = fmaf(f.x + f.y, sc, sum[c]);
        }
    }

    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        float s = subwarp_sum8(sum[c]) * outer;
        if (qlane == 0) {
            partial_out[(size_t)slots[c] * N + row_local] = s;
        }
    }
}

// Grouped NVFP4 W2 decode (1..4 tokens sharing expert e read & unpack W2 ONCE, zero register spills!)
__global__ void inkling2_nvfp4_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ mid,     // [T * 8, 1152]
    const int32_t* __restrict__ grp_expert,    // [total_slots]
    const int32_t* __restrict__ grp_count,     // [total_slots]
    const int32_t* __restrict__ grp_slots,     // [total_slots * 4]
    const uint8_t* __restrict__ w2_packed,     // [128, 2304, 576]
    const __nv_fp8_e4m3* __restrict__ w2_scale,// [128, 2304, 72]
    const float* __restrict__ w2_outer,        // [128]
    float* __restrict__ partial_out,           // [T * 8, 2304]
    int total_slots
) {
    constexpr int N = Inkling2Config::HIDDEN_SIZE;
    constexpr int K = Inkling2Config::MOE_INTER;
    constexpr int K_HALF = K / 2;
    constexpr int K_BLKS = K / 16;

    int g = blockIdx.y;
    if (g >= total_slots) return;
    int cnt = grp_count[g];
    if (cnt == 0) return;

    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ __half2 sM[4][K / 2]; // 9.2 KB SMEM!
    int slots[4];
    for (int c = 0; c < cnt; ++c) {
        int sl = grp_slots[g * 4 + c];
        slots[c] = sl;
        load_bf16_to_perm_h2_smem(mid + (size_t)sl * K, sM[c], K, tid);
    }
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = grp_expert[g];
    float outer = w2_outer[e];
    size_t wrow = (size_t)e * N + row_local;
    const uint2* wp = reinterpret_cast<const uint2*>(w2_packed + wrow * K_HALF);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(w2_scale) + wrow * K_BLKS;

    if (cnt == 1)      nvfp4_w2_run_cnt<1>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else if (cnt == 2) nvfp4_w2_run_cnt<2>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else if (cnt == 3) nvfp4_w2_run_cnt<3>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else               nvfp4_w2_run_cnt<4>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
}

// ============================================================================
// 3. Fused sm_80 MXFP8 MoE Decode Kernels (layers 20..23, T <= 16)
//    16-lane half-warp for W13 (144/16=9), 8-lane quarter-warp for W2 (72/8=9)
// ============================================================================
__device__ __forceinline__ float dot_fp8x4_f4(uint32_t w, const float* __restrict__ sx) {
    uint32_t w01, w23;
    fp8x4_to_bf16x2_unit(w, w01, w23);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w01));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w23));
    return fmaf(f0.x, sx[0], fmaf(f0.y, sx[1], fmaf(f1.x, sx[2], f1.y * sx[3])));
}

__global__ void inkling2_mxfp8_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, 2304]
    const int32_t* __restrict__ topk_ids,       // [T * 8]
    const float* __restrict__ topk_weights,     // [T * 8]
    const __nv_fp8_e4m3* __restrict__ w13_fp8,  // [128, 2304, 2304]
    const uint8_t* __restrict__ w13_scale,      // [128, 2304, 72]
    __nv_bfloat16* __restrict__ mid_out,        // [T * 8, 1152]
    int total_slots
) {
    constexpr int K = Inkling2Config::HIDDEN_SIZE; // 2304
    constexpr int K_SBLKS = K / 32;                // 72 UE8M0 scale blocks/row
    constexpr int INTER = Inkling2Config::MOE_INTER;

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tok = slot >> 3;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ float sX[K];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)tok * K);
    for (int i = tid; i < K / 2; i += 256) {
        float2 f = __bfloat1622float2(x2[i]);
        sX[2 * i]     = f.x;
        sX[2 * i + 1] = f.y;
    }
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = topk_ids[slot];
    float gamma = topk_weights[slot];

    size_t row_g = (size_t)e * (2 * INTER) + (size_t)(2 * j);
    size_t row_u = row_g + 1;
    const uint4* wg = reinterpret_cast<const uint4*>(w13_fp8 + row_g * K);
    const uint4* wu = reinterpret_cast<const uint4*>(w13_fp8 + row_u * K);
    const uint8_t* sg = w13_scale + row_g * K_SBLKS;
    const uint8_t* su = w13_scale + row_u * K_SBLKS;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int hb = hlane + it * 16;
        uint4 vg = __ldg(wg + hb);
        uint4 vu = __ldg(wu + hb);
        float sc_g = ue8m0_to_f32(__ldg(sg + (hb >> 1)));
        float sc_u = ue8m0_to_f32(__ldg(su + (hb >> 1)));
        const float* sx = sX + hb * 16;

        float dot_g = dot_fp8x4_f4(vg.x, sx) + dot_fp8x4_f4(vg.y, sx + 4) +
                      dot_fp8x4_f4(vg.z, sx + 8) + dot_fp8x4_f4(vg.w, sx + 12);
        float dot_u = dot_fp8x4_f4(vu.x, sx) + dot_fp8x4_f4(vu.y, sx + 4) +
                      dot_fp8x4_f4(vu.z, sx + 8) + dot_fp8x4_f4(vu.w, sx + 12);
        sum_g = fmaf(dot_g, sc_g, sum_g);
        sum_u = fmaf(dot_u, sc_u, sum_u);
    }

    sum_g = subwarp_sum16(sum_g);
    sum_u = subwarp_sum16(sum_u);
    if (hlane == 0) {
        mid_out[(size_t)slot * INTER + j] = __float2bfloat16(capped_swiglu_gamma(sum_g, sum_u, gamma));
    }
}

__global__ void inkling2_mxfp8_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const __nv_fp8_e4m3* __restrict__ w2_fp8, // [128, 2304, 1152]
    const uint8_t* __restrict__ w2_scale,     // [128, 2304, 36]
    float* __restrict__ partial_out,          // [T * 8, 2304]
    int total_slots
) {
    constexpr int N = Inkling2Config::HIDDEN_SIZE; // 2304
    constexpr int K = Inkling2Config::MOE_INTER;   // 1152
    constexpr int K_SBLKS = K / 32;                // 36

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ float sM[K];
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(mid + (size_t)slot * K);
    for (int i = tid; i < K / 2; i += 256) {
        float2 f = __bfloat1622float2(m2[i]);
        sM[2 * i]     = f.x;
        sM[2 * i + 1] = f.y;
    }
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = topk_ids[slot];
    size_t wrow = (size_t)e * N + row_local;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_fp8 + wrow * K);
    const uint8_t* sp = w2_scale + wrow * K_SBLKS;

    float sum = 0.0f;
    #pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        int hb = qlane + it * 8;
        uint4 v = __ldg(wp + hb);
        float sc = ue8m0_to_f32(__ldg(sp + (hb >> 1)));
        const float* sm = sM + hb * 16;
        float dot = dot_fp8x4_f4(v.x, sm) + dot_fp8x4_f4(v.y, sm + 4) +
                    dot_fp8x4_f4(v.z, sm + 8) + dot_fp8x4_f4(v.w, sm + 12);
        sum = fmaf(dot, sc, sum);
    }
    sum = subwarp_sum8(sum);
    if (qlane == 0) {
        partial_out[(size_t)slot * N + row_local] = sum;
    }
}

// Deterministic 8-way sum: [T, 8, 2304] FP32 -> [T, 2304] BF16
__global__ void inkling2_moe_sum8_kernel(
    const float* __restrict__ partial_out,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= D || t >= T) return;
    const float* base = partial_out + (size_t)t * 8 * D + col;
    float s = base[0 * D] + base[1 * D] + base[2 * D] + base[3 * D] +
              base[4 * D] + base[5 * D] + base[6 * D] + base[7 * D];
    out[(size_t)t * D + col] = __float2bfloat16(s);
}

// ============================================================================
// 4. Prefill Helpers: Dequant NVFP4 / MXFP8 expert -> BF16, Gather, SwiGLU, Scatter
// ============================================================================
// 100% 128B-coalesced NVFP4 -> BF16 expert dequant (1 thread = 8 nibbles -> 1 coalesced uint4 store!)
__global__ void inkling2_dequant_nvfp4_expert_kernel(
    const uint8_t* __restrict__ w_packed,     // [N, K/2]
    const __nv_fp8_e4m3* __restrict__ w_scale,// [N, K/16]
    float outer_scale,
    __nv_bfloat16* __restrict__ out_bf16,     // [N, K]
    int N,
    int K
) {
    size_t total_u32 = (size_t)N * (K >> 3); // K / 8 groups of 8 nibbles = 8 BF16 = 1 uint4!
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u32) return;

    float sc = fp8_e4m3_to_f32(__ldg(reinterpret_cast<const uint8_t*>(w_scale) + (idx >> 1))) * outer_scale;
    uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(w_packed) + idx);

    __half2 h04, h15, h26, h37;
    unpack_e2m1x8_to_h2x4(w, h04, h15, h26, h37);
    float2 f04 = __half22float2(h04);
    float2 f15 = __half22float2(h15);
    float2 f26 = __half22float2(h26);
    float2 f37 = __half22float2(h37);

    uint4 out_u4;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    dst2[0] = __floats2bfloat162_rn(f04.x * sc, f15.x * sc);
    dst2[1] = __floats2bfloat162_rn(f26.x * sc, f37.x * sc);
    dst2[2] = __floats2bfloat162_rn(f04.y * sc, f15.y * sc);
    dst2[3] = __floats2bfloat162_rn(f26.y * sc, f37.y * sc);
    reinterpret_cast<uint4*>(out_bf16)[idx] = out_u4;
}

// 100% 128B-coalesced MXFP8 -> BF16 expert dequant (1 thread = 8 FP8 -> 1 coalesced uint4 store!)
__global__ void inkling2_dequant_mxfp8_expert_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8, // [N, K]
    const uint8_t* __restrict__ w_scale,     // [N, K/32]
    __nv_bfloat16* __restrict__ out_bf16,    // [N, K]
    int N,
    int K
) {
    size_t total_g8 = (size_t)N * (K >> 3); // K / 8 groups of 8 FP8 = 8 BF16 = 1 uint4!
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_g8) return;

    float sc = ue8m0_to_f32(__ldg(w_scale + (idx >> 2)));
    uint2 v = __ldg(reinterpret_cast<const uint2*>(w_fp8) + idx);
    uint32_t w01, w23, w45, w67;
    fp8x4_to_bf16x2_unit(v.x, w01, w23);
    fp8x4_to_bf16x2_unit(v.y, w45, w67);

    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w01));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w23));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w45));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w67));

    uint4 out_u4;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    dst2[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    dst2[1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    dst2[2] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    dst2[3] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
    reinterpret_cast<uint4*>(out_bf16)[idx] = out_u4;
}

__global__ void inkling2_moe_gather_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ token_idx,
    __nv_bfloat16* __restrict__ dst,
    int total_rows,
    int D
) {
    int r = blockIdx.y;
    if (r >= total_rows) return;
    int t = token_idx[r];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)r * D);
    int n4 = D >> 3;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        d4[i] = s4[i];
    }
}

__global__ void inkling2_moe_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 2304] interleaved (gate, up)
    const float* __restrict__ gammas,          // [rows]
    __nv_bfloat16* __restrict__ out,           // [rows, 1152]
    int rows
) {
    constexpr int INTER = Inkling2Config::MOE_INTER;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (col >= INTER || r >= rows) return;
    const __nv_bfloat162* pair = reinterpret_cast<const __nv_bfloat162*>(gate_up + (size_t)r * (2 * INTER));
    float2 gu = __bfloat1622float2(pair[col]);
    out[(size_t)r * INTER + col] = __float2bfloat16(capped_swiglu_gamma(gu.x, gu.y, gammas[r]));
}

__global__ void inkling2_moe_scatter_reduce_kernel(
    const __nv_bfloat16* __restrict__ expert_out, // [T * 8, 2304]
    const int32_t* __restrict__ src2dst,          // [T * 8]
    __nv_bfloat16* __restrict__ out,              // [T, 2304]
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= D || t >= T) return;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int dst_row = src2dst[t * 8 + k];
        s += __bfloat162float(expert_out[(size_t)dst_row * D + col]);
    }
    out[(size_t)t * D + col] = __float2bfloat16(s);
}

} // namespace

void inkling2_moe_route_topk8_launch(
    const float* logits,
    const float* bias,
    int32_t* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    inkling2_moe_route_topk8_kernel<<<T, 32, 0, stream>>>(logits, bias, topk_ids, topk_weights, T);
}

void inkling2_moe_nvfp4_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_packed,
    const __nv_fp8_e4m3* w13_scale,
    const float* w13_outer,
    const uint8_t* w2_packed,
    const __nv_fp8_e4m3* w2_scale,
    const float* w2_outer,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    int32_t* grp_scratch,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int total_slots = T * Inkling2Config::TOP_K;
    dim3 g13((Inkling2Config::MOE_INTER + 15) / 16, total_slots);
    dim3 g2((Inkling2Config::HIDDEN_SIZE + 31) / 32, total_slots);
    if (T >= 2 && total_slots <= 1024 && grp_scratch != nullptr) {
        int32_t* grp_expert = grp_scratch;
        int32_t* grp_count  = grp_scratch + total_slots;
        int32_t* grp_slots  = grp_scratch + 2 * total_slots;
        inkling2_moe_group_experts_kernel<<<1, 128, 0, stream>>>(
            topk_ids, grp_expert, grp_count, grp_slots, total_slots);
        inkling2_nvfp4_w13_swiglu_grouped_kernel<<<g13, 256, 0, stream>>>(
            x, topk_weights, grp_expert, grp_count, grp_slots,
            w13_packed, w13_scale, w13_outer, mid_buf, total_slots);
        inkling2_nvfp4_w2_grouped_kernel<<<g2, 256, 0, stream>>>(
            mid_buf, grp_expert, grp_count, grp_slots,
            w2_packed, w2_scale, w2_outer, partial_out_buf, total_slots);
    } else {
        inkling2_nvfp4_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
            x, topk_ids, topk_weights, w13_packed, w13_scale, w13_outer, mid_buf, total_slots);
        inkling2_nvfp4_w2_decode_kernel<<<g2, 256, 0, stream>>>(
            mid_buf, topk_ids, w2_packed, w2_scale, w2_outer, partial_out_buf, total_slots);
    }
    dim3 gs((Inkling2Config::HIDDEN_SIZE + 255) / 256, T);
    inkling2_moe_sum8_kernel<<<gs, 256, 0, stream>>>(partial_out_buf, out, T);
}

void inkling2_moe_mxfp8_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_fp8_e4m3* w13_fp8,
    const uint8_t* w13_scale,
    const __nv_fp8_e4m3* w2_fp8,
    const uint8_t* w2_scale,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    int32_t* /*grp_scratch*/,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int total_slots = T * Inkling2Config::TOP_K;
    dim3 g13((Inkling2Config::MOE_INTER + 15) / 16, total_slots);
    inkling2_mxfp8_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
        x, topk_ids, topk_weights, w13_fp8, w13_scale, mid_buf, total_slots);
    dim3 g2((Inkling2Config::HIDDEN_SIZE + 31) / 32, total_slots);
    inkling2_mxfp8_w2_decode_kernel<<<g2, 256, 0, stream>>>(
        mid_buf, topk_ids, w2_fp8, w2_scale, partial_out_buf, total_slots);
    dim3 gs((Inkling2Config::HIDDEN_SIZE + 255) / 256, T);
    inkling2_moe_sum8_kernel<<<gs, 256, 0, stream>>>(partial_out_buf, out, T);
}

void inkling2_dequant_nvfp4_expert_launch(
    const uint8_t* w_packed,
    const __nv_fp8_e4m3* w_scale,
    float outer_scale,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total_u32 = (size_t)N * (K >> 3);
    int blocks = (int)((total_u32 + 255) / 256);
    inkling2_dequant_nvfp4_expert_kernel<<<blocks, 256, 0, stream>>>(
        w_packed, w_scale, outer_scale, out_bf16, N, K);
}

void inkling2_dequant_mxfp8_expert_launch(
    const __nv_fp8_e4m3* w_fp8,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total_g8 = (size_t)N * (K >> 3);
    int blocks = (int)((total_g8 + 255) / 256);
    inkling2_dequant_mxfp8_expert_kernel<<<blocks, 256, 0, stream>>>(
        w_fp8, w_scale, out_bf16, N, K);
}

void inkling2_moe_gather_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* token_idx,
    __nv_bfloat16* dst,
    int total_rows,
    int D,
    cudaStream_t stream
) {
    if (total_rows <= 0) return;
    dim3 grid(1, total_rows);
    inkling2_moe_gather_rows_kernel<<<grid, 256, 0, stream>>>(src, token_idx, dst, total_rows, D);
}

void inkling2_moe_swiglu_launch(
    const __nv_bfloat16* gate_up,
    const float* gammas,
    __nv_bfloat16* out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    dim3 grid((Inkling2Config::MOE_INTER + 255) / 256, rows);
    inkling2_moe_swiglu_kernel<<<grid, 256, 0, stream>>>(gate_up, gammas, out, rows);
}

void inkling2_moe_scatter_reduce_launch(
    const __nv_bfloat16* expert_out,
    const int32_t* src2dst,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid((Inkling2Config::HIDDEN_SIZE + 255) / 256, T);
    inkling2_moe_scatter_reduce_kernel<<<grid, 256, 0, stream>>>(expert_out, src2dst, out, T);
}

} // namespace amperegen
