#include "kernels/qwen4_kernels.cuh"
#include "runtime/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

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
        dst[i * 4 + 0] = __floats2half2_rn(f01.x, f45.x);
        dst[i * 4 + 1] = __floats2half2_rn(f01.y, f45.y);
        dst[i * 4 + 2] = __floats2half2_rn(f23.x, f67.x);
        dst[i * 4 + 3] = __floats2half2_rn(f23.y, f67.y);
    }
}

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

// ============================================================================
// 1. MoE Router Top-8 over 256 Experts (BF16 Logits -> FP32 Softmax -> Top-8 -> Renorm)
//    Grid: (T), Block: 32 (1 warp per token, 8 experts/lane)
// ============================================================================
__global__ void qwen4_moe_route_topk8_kernel(
    const __nv_bfloat16* __restrict__ logits, // [T, 256]
    int32_t* __restrict__ topk_ids,           // [T, 8]
    float* __restrict__ topk_weights,         // [T, 8]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;

    __shared__ float s_probs[256];
    const __nv_bfloat16* lrow = logits + (size_t)t * Qwen4Config::NUM_EXPERTS;

    float v[8];
    float mx = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(lrow[lane + i * 32]);
        if (v[i] > mx) mx = v[i];
    }
    mx = warp_max(mx);

    float sum_e = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - mx);
        sum_e += v[i];
    }
    float inv_s = 1.0f / warp_sum(sum_e);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_probs[lane + i * 32] = v[i] * inv_s;
    }
    __syncwarp();

    int chosen_id[8];
    float chosen_p[8];
    for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
        float best_v = -1.0f;
        int best_e = Qwen4Config::NUM_EXPERTS;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int e = lane + i * 32;
            float p = s_probs[e];
            if (p > best_v || (p == best_v && e < best_e)) {
                best_v = p;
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
        if (lane == 0) {
            chosen_id[k] = best_e;
            chosen_p[k] = best_v;
            s_probs[best_e] = -1.0f;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < Qwen4Config::TOP_K; ++k) wsum += chosen_p[k];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        int32_t* id_out = topk_ids + (size_t)t * Qwen4Config::TOP_K;
        float* w_out = topk_weights + (size_t)t * Qwen4Config::TOP_K;
        #pragma unroll
        for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
            id_out[k] = chosen_id[k];
            w_out[k] = chosen_p[k] * inv_w;
        }
    }
}

// ============================================================================
// 2. Shared Expert Gated Add: out[t, d] += sh_down[t, d] * sigmoid(sh_gate[t])
//    Grid: (T), Block: 256 (1 uint4 = 8 BF16s per thread!)
// ============================================================================
__global__ void qwen4_moe_add_shared_gated_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ sh_down,
    const __nv_bfloat16* __restrict__ sh_gate_logit,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float g = sigmoid_f(__bfloat162float(sh_gate_logit[t]));

    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HIDDEN_SIZE);
    const uint4* s4 = reinterpret_cast<const uint4*>(sh_down + (size_t)t * Qwen4Config::HIDDEN_SIZE);
    uint4 ov = o4[tid];
    uint4 sv = s4[tid];
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fo = __bfloat1622float2(op[k]);
        float2 fs = __bfloat1622float2(sp[k]);
        op[k] = __floats2bfloat162_rn(fmaf(fs.x, g, fo.x), fmaf(fs.y, g, fo.y));
    }
    o4[tid] = ov;
}

// ============================================================================
// 3. CUDA-Graph-Safe GPU 256-Expert Grouper (packs duplicates into groups <= 4)
//    Grid: (1), Block: 256 (1 thread per expert e in 0..255!)
// ============================================================================
__global__ void qwen4_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ grp_expert,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ grp_slots,
    int total_slots
) {
    int e = threadIdx.x; // 0..255
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_num_groups;
    if (e == 0) s_num_groups = 0;
    for (int i = e; i < total_slots; i += 256) {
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
// 4. Fused sm_80 NVFP4 MoE Decode (W13 split gate[0..511]/up[512..1023], W2)
//    H=2048 -> K_BLKS=128 (16 lanes * 8 iters exact!)
//    I=512  -> I_BLKS=32  (8 lanes * 4 iters exact!)
// ============================================================================
__global__ void qwen4_nvfp4_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_scale2,
    __nv_bfloat16* __restrict__ mid_out,
    int total_slots
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE;      // 2048
    constexpr int K_HALF = K / 2;                    // 1024
    constexpr int K_BLKS = K / 16;                   // 128 = 16 * 8 exact!
    constexpr int INTER = Qwen4Config::MOE_INTER;    // 512

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tok = slot >> 3;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ __half2 sX[K / 2];
    load_bf16_to_perm_h2_smem(x + (size_t)tok * K, sX, K, tid);
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = topk_ids[slot];
    float outer_g = w13_scale2[e * 2 + 0];
    float outer_u = w13_scale2[e * 2 + 1];
    float rw = topk_weights[slot];

    size_t row_g = (size_t)e * (2 * INTER) + (size_t)j;
    size_t row_u = row_g + INTER;
    const uint2* wg = reinterpret_cast<const uint2*>(w13_u8 + row_g * K_HALF);
    const uint2* wu = reinterpret_cast<const uint2*>(w13_u8 + row_u * K_HALF);
    const uint8_t* sg = w13_scale + row_g * K_BLKS;
    const uint8_t* su = w13_scale + row_u * K_BLKS;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    #pragma unroll 4
    for (int it = 0; it < 8; ++it) {
        int blk = hlane + it * 16;
        uint2 pg = __ldg(wg + blk);
        uint2 pu = __ldg(wu + blk);
        float sc_g = fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = fp8_e4m3_to_f32(__ldg(su + blk));
        const __half2* sx2 = sX + blk * 8;
        sum_g = fmaf(dot_e2m1_block16_h2_fast(pg, sx2), sc_g, sum_g);
        sum_u = fmaf(dot_e2m1_block16_h2_fast(pu, sx2), sc_u, sum_u);
    }

    sum_g = subwarp_sum16(sum_g) * outer_g;
    sum_u = subwarp_sum16(sum_u) * outer_u;
    if (hlane == 0) {
        mid_out[(size_t)slot * INTER + j] = __float2bfloat16(silu_f(sum_g) * sum_u * rw);
    }
}

template <int CNT>
__device__ __forceinline__ void qwen4_nvfp4_w13_run_cnt(
    const __half2 (*sX)[Qwen4Config::HIDDEN_SIZE / 2],
    const uint2* wg, const uint2* wu,
    const uint8_t* sg, const uint8_t* su,
    float outer_g, float outer_u,
    const int* slots,
    const float* topk_weights,
    __nv_bfloat16* mid_out,
    int j, int hlane
) {
    constexpr int INTER = Qwen4Config::MOE_INTER;
    float sum_g[CNT];
    float sum_u[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) { sum_g[c] = 0.0f; sum_u[c] = 0.0f; }

    #pragma unroll 4
    for (int it = 0; it < 8; ++it) {
        int blk = hlane + it * 16;
        uint2 pg = __ldg(wg + blk);
        uint2 pu = __ldg(wu + blk);
        float sc_g = fp8_e4m3_to_f32(__ldg(sg + blk));
        float sc_u = fp8_e4m3_to_f32(__ldg(su + blk));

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
        float sg_f = subwarp_sum16(sum_g[c]) * outer_g;
        float su_f = subwarp_sum16(sum_u[c]) * outer_u;
        if (hlane == 0) {
            int sl = slots[c];
            mid_out[(size_t)sl * INTER + j] = __float2bfloat16(silu_f(sg_f) * su_f * topk_weights[sl]);
        }
    }
}

__global__ void qwen4_nvfp4_w13_swiglu_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_scale2,
    __nv_bfloat16* __restrict__ mid_out,
    int total_slots
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE;
    constexpr int K_HALF = K / 2;
    constexpr int K_BLKS = K / 16;
    constexpr int INTER = Qwen4Config::MOE_INTER;

    int g = blockIdx.y;
    if (g >= total_slots) return;
    int cnt = grp_count[g];
    if (cnt == 0) return;

    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ __half2 sX[4][K / 2]; // 16 KB SMEM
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
    float outer_g = w13_scale2[e * 2 + 0];
    float outer_u = w13_scale2[e * 2 + 1];
    size_t row_g = (size_t)e * (2 * INTER) + (size_t)j;
    size_t row_u = row_g + INTER;
    const uint2* wg = reinterpret_cast<const uint2*>(w13_u8 + row_g * K_HALF);
    const uint2* wu = reinterpret_cast<const uint2*>(w13_u8 + row_u * K_HALF);
    const uint8_t* sg = w13_scale + row_g * K_BLKS;
    const uint8_t* su = w13_scale + row_u * K_BLKS;

    if (cnt == 1)      qwen4_nvfp4_w13_run_cnt<1>(sX, wg, wu, sg, su, outer_g, outer_u, slots, topk_weights, mid_out, j, hlane);
    else if (cnt == 2) qwen4_nvfp4_w13_run_cnt<2>(sX, wg, wu, sg, su, outer_g, outer_u, slots, topk_weights, mid_out, j, hlane);
    else if (cnt == 3) qwen4_nvfp4_w13_run_cnt<3>(sX, wg, wu, sg, su, outer_g, outer_u, slots, topk_weights, mid_out, j, hlane);
    else               qwen4_nvfp4_w13_run_cnt<4>(sX, wg, wu, sg, su, outer_g, outer_u, slots, topk_weights, mid_out, j, hlane);
}

__global__ void qwen4_nvfp4_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    float* __restrict__ partial_out,
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int K = Qwen4Config::MOE_INTER;   // 512
    constexpr int K_HALF = K / 2;               // 256
    constexpr int K_BLKS = K / 16;              // 32 = 8 * 4 exact!

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ __half2 sM[K / 2];
    load_bf16_to_perm_h2_smem(mid + (size_t)slot * K, sM, K, tid);
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = topk_ids[slot];
    float outer = w2_scale2[e];
    size_t wrow = (size_t)e * N + row_local;
    const uint2* wp = reinterpret_cast<const uint2*>(w2_u8 + wrow * K_HALF);
    const uint8_t* sp = w2_scale + wrow * K_BLKS;

    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int blk = qlane + it * 8;
        uint2 p = __ldg(wp + blk);
        float sc = fp8_e4m3_to_f32(__ldg(sp + blk));
        sum = fmaf(dot_e2m1_block16_h2_fast(p, sM + blk * 8), sc, sum);
    }
    sum = subwarp_sum8(sum) * outer;
    if (qlane == 0) {
        partial_out[(size_t)slot * N + row_local] = sum;
    }
}

template <int CNT>
__device__ __forceinline__ void qwen4_nvfp4_w2_run_cnt(
    const __half2 (*sM)[Qwen4Config::MOE_INTER / 2],
    const uint2* wp,
    const uint8_t* sp,
    float outer,
    const int* slots,
    float* partial_out,
    int row_local, int qlane
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE;
    float sum[CNT];
    #pragma unroll
    for (int c = 0; c < CNT; ++c) sum[c] = 0.0f;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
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

__global__ void qwen4_nvfp4_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ grp_expert,
    const int32_t* __restrict__ grp_count,
    const int32_t* __restrict__ grp_slots,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_scale2,
    float* __restrict__ partial_out,
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE;
    constexpr int K = Qwen4Config::MOE_INTER;
    constexpr int K_HALF = K / 2;
    constexpr int K_BLKS = K / 16;

    int g = blockIdx.y;
    if (g >= total_slots) return;
    int cnt = grp_count[g];
    if (cnt == 0) return;

    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ __half2 sM[4][K / 2]; // 4 KB SMEM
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
    float outer = w2_scale2[e];
    size_t wrow = (size_t)e * N + row_local;
    const uint2* wp = reinterpret_cast<const uint2*>(w2_u8 + wrow * K_HALF);
    const uint8_t* sp = w2_scale + wrow * K_BLKS;

    if (cnt == 1)      qwen4_nvfp4_w2_run_cnt<1>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else if (cnt == 2) qwen4_nvfp4_w2_run_cnt<2>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else if (cnt == 3) qwen4_nvfp4_w2_run_cnt<3>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
    else               qwen4_nvfp4_w2_run_cnt<4>(sM, wp, sp, outer, slots, partial_out, row_local, qlane);
}

__global__ void qwen4_moe_sum8_kernel(
    const float* __restrict__ partial_out,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int D = Qwen4Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= D || t >= T) return;
    const float* base = partial_out + (size_t)t * 8 * D + col;
    float s = base[0 * D] + base[1 * D] + base[2 * D] + base[3 * D] +
              base[4 * D] + base[5 * D] + base[6 * D] + base[7 * D];
    out[(size_t)t * D + col] = __float2bfloat16(s);
}

// ============================================================================
// 5. Prefill Helpers (128B-Coalesced NVFP4 Dequant, Gather, SwiGLU, Scatter)
// ============================================================================
__global__ void qwen4_dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_scale,
    float scale2,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K
) {
    size_t total_u32 = (size_t)N * (K >> 3);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u32) return;

    float sc = fp8_e4m3_to_f32(__ldg(w_scale + (idx >> 1))) * scale2;
    uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(w_u8) + idx);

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

__global__ void qwen4_moe_gather_rows_kernel(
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

__global__ void qwen4_moe_swiglu_weighted_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [rows, 1024] = [gate(512) | up(512)]
    const float* __restrict__ weights,         // [rows]
    __nv_bfloat16* __restrict__ out,           // [rows, 512]
    int rows
) {
    constexpr int INTER = Qwen4Config::MOE_INTER;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (col >= INTER || r >= rows) return;
    const __nv_bfloat16* row = gate_up + (size_t)r * (2 * INTER);
    float g = __bfloat162float(row[col]);
    float u = __bfloat162float(row[INTER + col]);
    out[(size_t)r * INTER + col] = __float2bfloat16(silu_f(g) * u * weights[r]);
}

__global__ void qwen4_moe_scatter_reduce_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const int32_t* __restrict__ src2dst,
    __nv_bfloat16* __restrict__ out,
    int T
) {
    constexpr int D = Qwen4Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= D || t >= T) return;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < Qwen4Config::TOP_K; ++k) {
        int dst_row = src2dst[t * Qwen4Config::TOP_K + k];
        s += __bfloat162float(expert_out[(size_t)dst_row * D + col]);
    }
    out[(size_t)t * D + col] = __float2bfloat16(s);
}

// ============================================================================
// 6. Fused BF16 Stacked MoE Decode for MTP Layer 0 (T <= 16, CUDA-graph safe)
// ============================================================================
__device__ __forceinline__ float dot_bf16x8(uint4 w, const float* __restrict__ sx) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    float s = fmaf(f0.x, sx[0], f0.y * sx[1]);
    s = fmaf(f1.x, sx[2], fmaf(f1.y, sx[3], s));
    s = fmaf(f2.x, sx[4], fmaf(f2.y, sx[5], s));
    s = fmaf(f3.x, sx[6], fmaf(f3.y, sx[7], s));
    return s;
}

__global__ void qwen4_bf16_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ w_gu, // [256, 1024, 2048]
    __nv_bfloat16* __restrict__ mid_out,    // [total_slots, 512]
    int total_slots
) {
    constexpr int K = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tok = slot >> 3;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int hlane = tid & 15;

    __shared__ float sX[K];
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)tok * K);
    uint4 xv = __ldg(x4 + tid); // 256 threads * 8 = 2048 exact!
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(xp[k]);
        sX[tid * 8 + k * 2 + 0] = f.x;
        sX[tid * 8 + k * 2 + 1] = f.y;
    }
    __syncthreads();

    int j = blockIdx.x * 16 + hw;
    if (j >= INTER) return;

    int e = topk_ids[slot];
    float rw = topk_weights[slot];
    size_t row_g = (size_t)e * (2 * INTER) + (size_t)j;
    size_t row_u = row_g + INTER;
    const uint4* wg = reinterpret_cast<const uint4*>(w_gu + row_g * K);
    const uint4* wu = reinterpret_cast<const uint4*>(w_gu + row_u * K);

    float sum_g = 0.0f, sum_u = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < 16; ++it) {
        int c = hlane + it * 16;
        const float* sx = sX + c * 8;
        sum_g += dot_bf16x8(__ldg(wg + c), sx);
        sum_u += dot_bf16x8(__ldg(wu + c), sx);
    }
    sum_g = subwarp_sum16(sum_g);
    sum_u = subwarp_sum16(sum_u);
    if (hlane == 0) {
        mid_out[(size_t)slot * INTER + j] = __float2bfloat16(silu_f(sum_g) * sum_u * rw);
    }
}

__global__ void qwen4_bf16_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ w_down, // [256, 2048, 512]
    float* __restrict__ partial_out,          // [total_slots, 2048]
    int total_slots
) {
    constexpr int N = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int K = Qwen4Config::MOE_INTER;   // 512

    int slot = blockIdx.y;
    if (slot >= total_slots) return;
    int tid = threadIdx.x;
    int qw = tid >> 3;
    int qlane = tid & 7;

    __shared__ float sM[K];
    if (tid < 64) {
        uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid + (size_t)slot * K) + tid);
        const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(mp[k]);
            sM[tid * 8 + k * 2 + 0] = f.x;
            sM[tid * 8 + k * 2 + 1] = f.y;
        }
    }
    __syncthreads();

    int row_local = blockIdx.x * 32 + qw;
    if (row_local >= N) return;

    int e = topk_ids[slot];
    const uint4* wp = reinterpret_cast<const uint4*>(w_down + ((size_t)e * N + row_local) * K);

    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int c = qlane + it * 8;
        sum += dot_bf16x8(__ldg(wp + c), sM + c * 8);
    }
    sum = subwarp_sum8(sum);
    if (qlane == 0) {
        partial_out[(size_t)slot * N + row_local] = sum;
    }
}

} // namespace

void qwen4_moe_route_topk8_launch(
    const __nv_bfloat16* logits,
    int32_t* topk_ids,
    float* topk_weights,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_moe_route_topk8_kernel<<<T, 32, 0, stream>>>(logits, topk_ids, topk_weights, T);
}

void qwen4_moe_add_shared_gated_launch(
    __nv_bfloat16* out,
    const __nv_bfloat16* sh_down_out,
    const __nv_bfloat16* sh_gate_logit,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_moe_add_shared_gated_kernel<<<T, 256, 0, stream>>>(out, sh_down_out, sh_gate_logit, T);
}

void qwen4_moe_nvfp4_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale,
    const float* w13_scale2,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale,
    const float* w2_scale2,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    int32_t* grp_scratch,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int total_slots = T * Qwen4Config::TOP_K;
    dim3 g13((Qwen4Config::MOE_INTER + 15) / 16, total_slots);
    dim3 g2((Qwen4Config::HIDDEN_SIZE + 31) / 32, total_slots);
    if (T >= 2 && total_slots <= 1024 && grp_scratch != nullptr) {
        int32_t* grp_expert = grp_scratch;
        int32_t* grp_count  = grp_scratch + total_slots;
        int32_t* grp_slots  = grp_scratch + 2 * total_slots;
        qwen4_moe_group_experts_kernel<<<1, 256, 0, stream>>>(
            topk_ids, grp_expert, grp_count, grp_slots, total_slots);
        qwen4_nvfp4_w13_swiglu_grouped_kernel<<<g13, 256, 0, stream>>>(
            x, topk_weights, grp_expert, grp_count, grp_slots,
            w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
        qwen4_nvfp4_w2_grouped_kernel<<<g2, 256, 0, stream>>>(
            mid_buf, grp_expert, grp_count, grp_slots,
            w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
    } else {
        qwen4_nvfp4_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
            x, topk_ids, topk_weights, w13_u8, w13_scale, w13_scale2, mid_buf, total_slots);
        qwen4_nvfp4_w2_decode_kernel<<<g2, 256, 0, stream>>>(
            mid_buf, topk_ids, w2_u8, w2_scale, w2_scale2, partial_out_buf, total_slots);
    }
    dim3 gs((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
    qwen4_moe_sum8_kernel<<<gs, 256, 0, stream>>>(partial_out_buf, out, T);
}

void qwen4_dequant_nvfp4_matrix_launch(
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t total_u32 = (size_t)N * (K >> 3);
    int blocks = (int)((total_u32 + 255) / 256);
    qwen4_dequant_nvfp4_matrix_kernel<<<blocks, 256, 0, stream>>>(w_u8, w_scale, scale2, out_bf16, N, K);
}

void qwen4_moe_gather_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* token_idx,
    __nv_bfloat16* dst,
    int total_rows,
    int D,
    cudaStream_t stream
) {
    if (total_rows <= 0) return;
    dim3 grid(1, total_rows);
    qwen4_moe_gather_rows_kernel<<<grid, 256, 0, stream>>>(src, token_idx, dst, total_rows, D);
}

void qwen4_moe_swiglu_weighted_launch(
    const __nv_bfloat16* gate_up,
    const float* weights,
    __nv_bfloat16* out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    dim3 grid((Qwen4Config::MOE_INTER + 255) / 256, rows);
    qwen4_moe_swiglu_weighted_kernel<<<grid, 256, 0, stream>>>(gate_up, weights, out, rows);
}

void qwen4_moe_scatter_reduce_launch(
    const __nv_bfloat16* expert_out,
    const int32_t* src2dst,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
    qwen4_moe_scatter_reduce_kernel<<<grid, 256, 0, stream>>>(expert_out, src2dst, out, T);
}

void qwen4_moe_bf16_decode_launch(
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* w_experts_gu,
    const __nv_bfloat16* w_experts_down,
    __nv_bfloat16* mid_buf,
    float* partial_out_buf,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int total_slots = T * Qwen4Config::TOP_K;
    dim3 g13((Qwen4Config::MOE_INTER + 15) / 16, total_slots);
    qwen4_bf16_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
        x, topk_ids, topk_weights, w_experts_gu, mid_buf, total_slots);
    dim3 g2((Qwen4Config::HIDDEN_SIZE + 31) / 32, total_slots);
    qwen4_bf16_w2_decode_kernel<<<g2, 256, 0, stream>>>(
        mid_buf, topk_ids, w_experts_down, partial_out_buf, total_slots);
    dim3 gs((Qwen4Config::HIDDEN_SIZE + 255) / 256, T);
    qwen4_moe_sum8_kernel<<<gs, 256, 0, stream>>>(partial_out_buf, out, T);
}

} // namespace amperegen
