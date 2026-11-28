#include "kernels/inkling2_kernels.cuh"
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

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

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    return v;
}

// ============================================================================
// 1. Static Sconv (W=4, scale = 1/sqrt(5))
//    weight: [D, 4] BF16 (PyTorch conv1d order: tap 0 = lag 3 .. tap 3 = lag 0)
//    state_pool: [max_slots, 3, D] BF16 (state[0]=t-3, state[1]=t-2, state[2]=t-1)
// ============================================================================
__global__ void inkling2_sconv_static_prefill_out_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    int B,
    int total_T,
    int D
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (col >= D || tok >= total_T) return;

    // Binary search seq id for tok
    int lo = 0, hi = B;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) lo = mid;
        else hi = mid;
    }
    int b = lo;
    int seq_start = cu_seqlens[b];
    int slot = state_slots[b];
    bool has_init = (positions[seq_start] > 0) && (slot >= 0);

    const __nv_bfloat16* w_row = weight + (size_t)col * 4;
    const __nv_bfloat16* st_base = has_init ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    float cur = __bfloat162float(x[(size_t)tok * x_stride + col]);
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        int lag = 3 - tap;
        int src = tok - lag;
        float v = 0.0f;
        if (src >= seq_start) {
            v = (lag == 0) ? cur : __bfloat162float(x[(size_t)src * x_stride + col]);
        } else if (has_init) {
            int st_idx = (src - seq_start) + 3; // 0, 1, or 2
            v = __bfloat162float(st_base[(size_t)st_idx * D + col]);
        }
        acc = fmaf(v, __bfloat162float(w_row[tap]), acc);
    }
    constexpr float INV_SQRT5 = 0.44721359549995793f;
    out[(size_t)tok * D + col] = __float2bfloat16((acc + cur) * INV_SQRT5);
}

__global__ void inkling2_sconv_state_update_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    int B,
    int D
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (col >= D || b >= B) return;
    int slot = state_slots[b];
    if (slot < 0) return;

    int seq_start = cu_seqlens[b];
    int seq_end = cu_seqlens[b + 1];
    int len = seq_end - seq_start;
    if (len <= 0) return;

    __nv_bfloat16* st = state_pool + (size_t)slot * 3 * D;
    bool has_init = (positions[seq_start] > 0);
    __nv_bfloat16 old0 = has_init ? st[0 * D + col] : __float2bfloat16(0.0f);
    __nv_bfloat16 old1 = has_init ? st[1 * D + col] : __float2bfloat16(0.0f);
    __nv_bfloat16 old2 = has_init ? st[2 * D + col] : __float2bfloat16(0.0f);

    // New state [0, 1, 2] are tokens at [seq_end - 3, seq_end - 2, seq_end - 1]
    __nv_bfloat16 nst[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int src = seq_end - 3 + k;
        if (src >= seq_start) {
            nst[k] = x[(size_t)src * x_stride + col];
        } else {
            int oi = (src - seq_start) + 3; // 0, 1, 2
            nst[k] = (oi == 0) ? old0 : (oi == 1 ? old1 : old2);
        }
    }
    st[0 * D + col] = nst[0];
    st[1 * D + col] = nst[1];
    st[2 * D + col] = nst[2];
}

__global__ void inkling2_sconv_static_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ raw_save_buf,
    int B,
    int q_len,
    int D,
    bool commit_inplace
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (col >= D || b >= B) return;

    int slot = state_slots[b];
    bool has_init = (positions[b * q_len] > 0) && (slot >= 0);
    __nv_bfloat16* st = (slot >= 0) ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    float h0 = has_init ? __bfloat162float(st[0 * D + col]) : 0.0f;
    float h1 = has_init ? __bfloat162float(st[1 * D + col]) : 0.0f;
    float h2 = has_init ? __bfloat162float(st[2 * D + col]) : 0.0f;

    const __nv_bfloat16* w_row = weight + (size_t)col * 4;
    float w0 = __bfloat162float(w_row[0]);
    float w1 = __bfloat162float(w_row[1]);
    float w2 = __bfloat162float(w_row[2]);
    float w3 = __bfloat162float(w_row[3]);
    constexpr float INV_SQRT5 = 0.44721359549995793f;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        __nv_bfloat16 raw_v = x[(size_t)tok * x_stride + col];
        if (raw_save_buf) raw_save_buf[(size_t)tok * D + col] = raw_v;
        float cur = __bfloat162float(raw_v);
        float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, cur * w3)));
        out[(size_t)tok * D + col] = __float2bfloat16((acc + cur) * INV_SQRT5);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    if (commit_inplace && st != nullptr) {
        st[0 * D + col] = __float2bfloat16(h0);
        st[1 * D + col] = __float2bfloat16(h1);
        st[2 * D + col] = __float2bfloat16(h2);
    }
}

// ============================================================================
// 2. Dynamic Sconv (W=4, scale = 1/3, D=1024 = 8 heads x 128)
//    static_w: [4, 1024] BF16 (lag 0..3); dyn_w: [T, 8, 4] BF16 (lag 0..3)
// ============================================================================
__global__ void inkling2_sconv_dynamic_prefill_out_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    int B,
    int total_T
) {
    constexpr int D = Inkling2Config::KV_DIM; // 1024
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (col >= D || tok >= total_T) return;

    int lo = 0, hi = B;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= tok) lo = mid;
        else hi = mid;
    }
    int b = lo;
    int seq_start = cu_seqlens[b];
    int slot = state_slots[b];
    bool has_init = (positions[seq_start] > 0) && (slot >= 0);
    const __nv_bfloat16* st_base = has_init ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    int head = col >> 7; // col / 128 (0..7)
    const __nv_bfloat16* dw_row = dyn_w + (size_t)tok * 32 + head * 4;
    float cur = __bfloat162float(x[(size_t)tok * x_stride + col]);
    float acc = 0.0f;
    #pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        int src = tok - lag;
        float v = 0.0f;
        if (src >= seq_start) {
            v = (lag == 0) ? cur : __bfloat162float(x[(size_t)src * x_stride + col]);
        } else if (has_init) {
            int st_idx = (src - seq_start) + 3;
            v = __bfloat162float(st_base[(size_t)st_idx * D + col]);
        }
        float w = __bfloat162float(static_w[(size_t)lag * D + col]) + __bfloat162float(dw_row[lag]);
        acc = fmaf(v, w, acc);
    }
    constexpr float INV_3 = 1.0f / 3.0f;
    out[(size_t)tok * D + col] = __float2bfloat16((acc + cur) * INV_3);
}

__global__ void inkling2_sconv_dynamic_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ static_w,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ raw_save_buf,
    int B,
    int q_len,
    bool commit_inplace
) {
    constexpr int D = Inkling2Config::KV_DIM; // 1024
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (col >= D || b >= B) return;

    int slot = state_slots[b];
    bool has_init = (positions[b * q_len] > 0) && (slot >= 0);
    __nv_bfloat16* st = (slot >= 0) ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    float h0 = has_init ? __bfloat162float(st[0 * D + col]) : 0.0f;
    float h1 = has_init ? __bfloat162float(st[1 * D + col]) : 0.0f;
    float h2 = has_init ? __bfloat162float(st[2 * D + col]) : 0.0f;

    float sw0 = __bfloat162float(static_w[0 * D + col]);
    float sw1 = __bfloat162float(static_w[1 * D + col]);
    float sw2 = __bfloat162float(static_w[2 * D + col]);
    float sw3 = __bfloat162float(static_w[3 * D + col]);
    int head = col >> 7;
    constexpr float INV_3 = 1.0f / 3.0f;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        const __nv_bfloat16* dw = dyn_w + (size_t)tok * 32 + head * 4;
        __nv_bfloat16 raw_v = x[(size_t)tok * x_stride + col];
        if (raw_save_buf) raw_save_buf[(size_t)tok * D + col] = raw_v;
        float cur = __bfloat162float(raw_v);
        float w0 = sw0 + __bfloat162float(dw[0]);
        float w1 = sw1 + __bfloat162float(dw[1]);
        float w2 = sw2 + __bfloat162float(dw[2]);
        float w3 = sw3 + __bfloat162float(dw[3]);
        float acc = fmaf(cur, w0, fmaf(h2, w1, fmaf(h1, w2, h0 * w3)));
        out[(size_t)tok * D + col] = __float2bfloat16((acc + cur) * INV_3);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    if (commit_inplace && st != nullptr) {
        st[0 * D + col] = __float2bfloat16(h0);
        st[1 * D + col] = __float2bfloat16(h1);
        st[2 * D + col] = __float2bfloat16(h2);
    }
}

// ============================================================================
// 3. Fused Attention Prologue: Q L2Clip+tau, K L2Clip+KV, V RMSNorm+KV, R L2Clip+tau
//    Grid: (T), Block: 256 threads (8 warps)
// ============================================================================
__global__ void inkling2_attn_prologue_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    int q_stride,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ r_raw,
    int r_stride,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ positions,
    bool is_global,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out_bf16,
    __nv_bfloat16* __restrict__ v_out_bf16,
    __nv_bfloat16* __restrict__ r_out,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    __nv_fp8_e4m3* __restrict__ k_verify_fp8,
    __nv_fp8_e4m3* __restrict__ v_verify_fp8,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ state_slots,
    int q_len,
    int T
) {
    int tok = blockIdx.x;
    if (tok >= T) return;
    int wid = threadIdx.x >> 5;  // 0..7
    int lane = threadIdx.x & 31; // 0..31

    int pos = positions[tok];
    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf(((float)pos + 1.0f) * (1.0f / Inkling2Config::LOG_SCALING_FLOOR), 1.0f);
        tau = 1.0f + Inkling2Config::LOG_SCALING_ALPHA * logf(ratio);
    }

    // 1) Q: 24 heads x 128 -> 8 warps x 3 heads/warp, 32 lanes x 4 dims/lane
    const __nv_bfloat16* q_src_tok = q_raw + (size_t)tok * q_stride;
    __nv_bfloat16* q_dst_tok = q_out + (size_t)tok * Inkling2Config::Q_DIM;
    for (int h = wid; h < Inkling2Config::NUM_Q_HEADS; h += 8) {
        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane * 4 + i;
            float x = __bfloat162float(q_src_tok[h * 128 + d]) * __bfloat162float(q_scale[h * 128 + d]);
            v[i] = x;
            sq += x * x;
        }
        float norm = sqrtf(warp_sum(sq));
        float coeff = fminf(Inkling2Config::QK_L2_CLIP_THRESH / (norm + Inkling2Config::L2_CLIP_EPS), 1.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane * 4 + i;
            __nv_bfloat16 bv = __float2bfloat16(v[i] * coeff);
            if (is_global) bv = __float2bfloat16(__bfloat162float(bv) * tau);
            q_dst_tok[h * 128 + d] = bv;
        }
    }

    // 2) R: 24 heads x 16 -> 8 warps x 3 heads/warp, lanes 0..15 active
    const __nv_bfloat16* r_src_tok = r_raw + (size_t)tok * r_stride;
    __nv_bfloat16* r_dst_tok = r_out + (size_t)tok * Inkling2Config::R_DIM;
    for (int h = wid; h < Inkling2Config::NUM_Q_HEADS; h += 8) {
        float x = 0.0f;
        if (lane < 16) {
            x = __bfloat162float(r_src_tok[h * 16 + lane]) * __bfloat162float(r_scale[h * 16 + lane]);
        }
        float norm = sqrtf(warp_sum(x * x));
        float coeff = fminf(Inkling2Config::REL_L2_CLIP_THRESH / (norm + Inkling2Config::L2_CLIP_EPS), 1.0f);
        if (lane < 16) {
            __nv_bfloat16 bv = __float2bfloat16(x * coeff);
            if (is_global) bv = __float2bfloat16(__bfloat162float(bv) * tau);
            r_dst_tok[h * 16 + lane] = bv;
        }
    }

    // 3) K & V: 8 heads x 128 -> 1 warp per KV head (wid = 0..7)!
    int kvh = wid;
    const __nv_bfloat16* k_src = k_raw + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128;
    const __nv_bfloat16* v_src = v_raw + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128;

    float kv[4], vv[4];
    float ksq = 0.0f, vsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        kv[i] = __bfloat162float(k_src[d]);
        vv[i] = __bfloat162float(v_src[d]);
        ksq += kv[i] * kv[i];
        vsq += vv[i] * vv[i];
    }
    float k_coeff = fminf(Inkling2Config::QK_L2_CLIP_THRESH / (sqrtf(warp_sum(ksq)) + Inkling2Config::L2_CLIP_EPS), 1.0f);
    float v_ir = rsqrtf(warp_sum(vsq) * (1.0f / 128.0f) + Inkling2Config::RMS_NORM_EPS);

    // Optional contiguous BF16 K/V output (used for SWA prefill)
    __nv_bfloat16* k_bf16_dst = k_out_bf16 ? (k_out_bf16 + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128) : nullptr;
    __nv_bfloat16* v_bf16_dst = v_out_bf16 ? (v_out_bf16 + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128) : nullptr;

    // Optional FP8 cache destination (either verify staging buffer, global paged KV, or local SWA ring)
    __nv_fp8_e4m3* k_fp8_dst = nullptr;
    __nv_fp8_e4m3* v_fp8_dst = nullptr;
    if (k_verify_fp8 != nullptr) {
        size_t base = ((size_t)tok * 8 + kvh) * 128;
        k_fp8_dst = k_verify_fp8 + base;
        v_fp8_dst = v_verify_fp8 + base;
    } else if (k_cache != nullptr) {
        if (slot_mapping != nullptr) {
            // Global paged KV: [num_blocks, 16, 8, 128] -> linear slot = blk * 16 + off
            int pslot = slot_mapping[tok];
            if (pslot >= 0) {
                size_t base = ((size_t)pslot * 8 + kvh) * 128;
                k_fp8_dst = k_cache + base;
                v_fp8_dst = v_cache + base;
            }
        } else if (state_slots != nullptr && q_len > 0) {
            // Local decode SWA ring: [max_slots, 1024, 8, 128]
            int b = tok / q_len;
            int sslot = state_slots[b];
            if (sslot >= 0) {
                int ring_pos = pos & (Inkling2Config::SWA_WINDOW - 1);
                size_t base = (((size_t)sslot * Inkling2Config::SWA_WINDOW + ring_pos) * 8 + kvh) * 128;
                k_fp8_dst = k_cache + base;
                v_fp8_dst = v_cache + base;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        float kc = kv[i] * k_coeff;
        float vn = vv[i] * v_ir;
        if (k_bf16_dst) k_bf16_dst[d] = __float2bfloat16(kc);
        if (v_bf16_dst) v_bf16_dst[d] = __float2bfloat16(vn);
        if (k_fp8_dst) k_fp8_dst[d] = __nv_fp8_e4m3(kc);
        if (v_fp8_dst) v_fp8_dst[d] = __nv_fp8_e4m3(vn);
    }
}

// Commit last min(len, 1024) BF16 K/V rows of prefill chunk into SWA-1024 FP8 ring
__global__ void inkling2_swa_ring_commit_prefill_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    __nv_fp8_e4m3* __restrict__ swa_k_pool,
    __nv_fp8_e4m3* __restrict__ swa_v_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ positions,
    int B
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int sslot = state_slots[b];
    if (sslot < 0) return;
    int seq_start = cu_seqlens[b];
    int seq_end = cu_seqlens[b + 1];
    int len = seq_end - seq_start;
    int keep = min(len, Inkling2Config::SWA_WINDOW);
    int rel = blockIdx.x;
    if (rel >= keep) return;

    int tok = seq_end - keep + rel;
    int ring_pos = positions[tok] & (Inkling2Config::SWA_WINDOW - 1);
    const __nv_bfloat16* ks = k_bf16 + (size_t)tok * Inkling2Config::KV_DIM;
    const __nv_bfloat16* vs = v_bf16 + (size_t)tok * Inkling2Config::KV_DIM;
    __nv_fp8_e4m3* kd = swa_k_pool + ((size_t)sslot * Inkling2Config::SWA_WINDOW + ring_pos) * Inkling2Config::KV_DIM;
    __nv_fp8_e4m3* vd = swa_v_pool + ((size_t)sslot * Inkling2Config::SWA_WINDOW + ring_pos) * Inkling2Config::KV_DIM;

    for (int c = threadIdx.x; c < Inkling2Config::KV_DIM; c += blockDim.x) {
        kd[c] = __nv_fp8_e4m3(__bfloat162float(ks[c]));
        vd[c] = __nv_fp8_e4m3(__bfloat162float(vs[c]));
    }
}

// ============================================================================
// 4. Prefill / Extend FlashAttention (D=128, 24 Q / 8 KV, RelBias + Sink + Gate)
//    Grid: (ceil(max_q_len / 16), 24 [q_head], B), Block: 128 threads (4 warps)
//    Each warp processes 4 Q rows; shared memory caches 32 KV tokens (16 KB total).
// ============================================================================
template <bool IS_LOCAL>
__global__ void inkling2_attn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ sink,
    int sink_stride,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_cur_bf16,
    const __nv_bfloat16* __restrict__ v_cur_bf16,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ out,
    int B,
    int max_blocks_per_seq
) {
    int q_tile = blockIdx.x;
    int q_head = blockIdx.y; // 0..23
    int b = blockIdx.z;
    if (b >= B) return;

    int seq_start = cu_seqlens[b];
    int seq_end = cu_seqlens[b + 1];
    int q_len = seq_end - seq_start;
    int q_row_base = q_tile * 16;
    if (q_row_base >= q_len) return;

    int kv_len = kv_lens[b];          // total seq length including current chunk
    int past_len = kv_len - q_len;    // starting position of current chunk
    int kv_head = q_head / Inkling2Config::GQA_GROUP;

    int tid = threadIdx.x;
    int wid = tid >> 5;  // 0..3
    int lane = tid & 31; // 0..31

    // Each warp handles 4 Q rows: wid*4 + {0,1,2,3}
    constexpr int Q_PER_WARP = 4;
    constexpr float SCALE = 0.08838834764831845f; // 128^-0.5

    float qv[Q_PER_WARP][4];
    float m_val[Q_PER_WARP];
    float l_val[Q_PER_WARP];
    float o_acc[Q_PER_WARP][4];
    int q_pos[Q_PER_WARP];
    int q_tok[Q_PER_WARP];

    #pragma unroll
    for (int qr = 0; qr < Q_PER_WARP; ++qr) {
        int local_r = q_row_base + wid * Q_PER_WARP + qr;
        m_val[qr] = -FLT_MAX;
        l_val[qr] = 0.0f;
        o_acc[qr][0] = o_acc[qr][1] = o_acc[qr][2] = o_acc[qr][3] = 0.0f;
        if (local_r < q_len) {
            q_tok[qr] = seq_start + local_r;
            q_pos[qr] = past_len + local_r;
            const __nv_bfloat16* qp = q + ((size_t)q_tok[qr] * 24 + q_head) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) qv[qr][i] = __bfloat162float(qp[i]) * SCALE;
        } else {
            q_tok[qr] = -1;
            q_pos[qr] = -1;
            qv[qr][0] = qv[qr][1] = qv[qr][2] = qv[qr][3] = 0.0f;
        }
    }

    int tile_max_pos = min(kv_len - 1, past_len + q_row_base + 15);
    int tile_min_pos = past_len + q_row_base;
    int kv_begin = IS_LOCAL ? max(0, tile_min_pos - (Inkling2Config::SWA_WINDOW - 1)) : 0;
    int kv_end = tile_max_pos + 1;

    __shared__ __nv_bfloat16 sK[32][128];
    __shared__ __nv_bfloat16 sV[32][128];

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int sslot = IS_LOCAL ? state_slots[b] : -1;

    for (int kv_base = kv_begin; kv_base < kv_end; kv_base += 32) {
        int valid_kv = min(32, kv_end - kv_base);

        // Cooperatively load 32 KV tokens (32 * 16 = 512 chunks of 8 elements; 128 threads -> 4 iters)
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int j = idx >> 4;       // 0..31
            int c8 = (idx & 15) << 3; // 0, 8, ..., 120
            if (j < valid_kv) {
                int kpos = kv_base + j;
                if constexpr (IS_LOCAL) {
                    if (kpos >= past_len) {
                        int ktok = seq_start + (kpos - past_len);
                        size_t off = ((size_t)ktok * 8 + kv_head) * 128 + c8;
                        *reinterpret_cast<uint4*>(&sK[j][c8]) = *reinterpret_cast<const uint4*>(k_cur_bf16 + off);
                        *reinterpret_cast<uint4*>(&sV[j][c8]) = *reinterpret_cast<const uint4*>(v_cur_bf16 + off);
                    } else {
                        int rpos = kpos & (Inkling2Config::SWA_WINDOW - 1);
                        size_t off = (((size_t)sslot * Inkling2Config::SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c8;
                        uint2 kf = *reinterpret_cast<const uint2*>(k_cache + off);
                        uint2 vf = *reinterpret_cast<const uint2*>(v_cache + off);
                        uint4 ko, vo;
                        fp8x4_to_bf16x2_unit(kf.x, ko.x, ko.y);
                        fp8x4_to_bf16x2_unit(kf.y, ko.z, ko.w);
                        fp8x4_to_bf16x2_unit(vf.x, vo.x, vo.y);
                        fp8x4_to_bf16x2_unit(vf.y, vo.z, vo.w);
                        *reinterpret_cast<uint4*>(&sK[j][c8]) = ko;
                        *reinterpret_cast<uint4*>(&sV[j][c8]) = vo;
                    }
                } else {
                    int pblk = bt[kpos >> 4];
                    int poff = kpos & 15;
                    size_t off = (((size_t)pblk * 16 + poff) * 8 + kv_head) * 128 + c8;
                    uint2 kf = *reinterpret_cast<const uint2*>(k_cache + off);
                    uint2 vf = *reinterpret_cast<const uint2*>(v_cache + off);
                    uint4 ko, vo;
                    fp8x4_to_bf16x2_unit(kf.x, ko.x, ko.y);
                    fp8x4_to_bf16x2_unit(kf.y, ko.z, ko.w);
                    fp8x4_to_bf16x2_unit(vf.x, vo.x, vo.y);
                    fp8x4_to_bf16x2_unit(vf.y, vo.z, vo.w);
                    *reinterpret_cast<uint4*>(&sK[j][c8]) = ko;
                    *reinterpret_cast<uint4*>(&sV[j][c8]) = vo;
                }
            }
        }
        __syncthreads();

        for (int j = 0; j < valid_kv; ++j) {
            int kpos = kv_base + j;
            float kj[4], vj[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kj[i] = __bfloat162float(sK[j][lane * 4 + i]);
                vj[i] = __bfloat162float(sV[j][lane * 4 + i]);
            }

            #pragma unroll
            for (int qr = 0; qr < Q_PER_WARP; ++qr) {
                if (q_tok[qr] < 0) continue;
                int dist = q_pos[qr] - kpos;
                if (dist < 0) continue;
                if constexpr (IS_LOCAL) {
                    if (dist >= Inkling2Config::SWA_WINDOW) continue;
                }
                float dot = qv[qr][0] * kj[0] + qv[qr][1] * kj[1] + qv[qr][2] * kj[2] + qv[qr][3] * kj[3];
                float score = warp_sum(dot);
                if (dist < Inkling2Config::REL_EXTENT) {
                    score += __bfloat162float(
                        rel_bias[((size_t)q_tok[qr] * 24 + q_head) * Inkling2Config::REL_EXTENT + dist]);
                }
                float m_new = fmaxf(m_val[qr], score);
                float alpha = (m_val[qr] == -FLT_MAX) ? 0.0f : expf(m_val[qr] - m_new);
                float p = expf(score - m_new);
                l_val[qr] = l_val[qr] * alpha + p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o_acc[qr][i] = o_acc[qr][i] * alpha + p * vj[i];
                }
                m_val[qr] = m_new;
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize + sink + gate -> BF16 [total_T, 3072]
    #pragma unroll
    for (int qr = 0; qr < Q_PER_WARP; ++qr) {
        if (q_tok[qr] < 0) continue;
        float inv_l = (l_val[qr] > 0.0f) ? (1.0f / l_val[qr]) : 0.0f;
        float lse = (l_val[qr] > 0.0f) ? (m_val[qr] + logf(l_val[qr])) : -FLT_MAX;
        float s_val = __bfloat162float(sink[(size_t)q_tok[qr] * sink_stride + q_head]);
        float sink_scale = fast_sigmoid(lse - s_val);

        const __nv_bfloat16* gp = gate + (size_t)q_tok[qr] * gate_stride + q_head * 128 + lane * 4;
        __nv_bfloat16* dst = out + (size_t)q_tok[qr] * Inkling2Config::Q_DIM + q_head * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g_val = __bfloat162float(gp[i]);
            float o = o_acc[qr][i] * inv_l * fast_sigmoid(g_val) * sink_scale;
            dst[i] = __float2bfloat16(o);
        }
    }
}

// ============================================================================
// 5. Decode / Verify Split-K FlashDecoding (GQA-3 shared KV, D=128, RelBias + Sink + Gate)
//    Grid: (num_splits, 8 [kv_head], B), Block: (3 * q_len * 32) threads (1 warp per (qi, q_head)!)
//    ZERO register spilling across q_len = 1..8, 100% shared sK/sV reuse across all 3*q_len warps!
// ============================================================================
template <bool IS_LOCAL>
__global__ void inkling2_attn_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ rel_bias,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const __nv_fp8_e4m3* __restrict__ k_cur_fp8,
    const __nv_fp8_e4m3* __restrict__ v_cur_fp8,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ splitk_out, // [B * q_len, 24, num_splits, 128]
    float* __restrict__ splitk_lse, // [B * q_len, 24, num_splits, 2]
    int B,
    int q_len,
    int max_blocks_per_seq,
    int num_splits
) {
    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..7
    int b = blockIdx.z;
    if (b >= B) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0 .. (3 * q_len - 1)
    int lane = tid & 31;  // 0..31 (4 dims/lane = 128 dims!)
    int qi = wid / 3;     // 0 .. q_len - 1
    int gh = wid - qi * 3; // 0, 1, 2
    int q_head = kv_head * 3 + gh;

    int seq_len = seq_lens[b];
    int kv_begin = IS_LOCAL ? max(0, seq_len - q_len - (Inkling2Config::SWA_WINDOW - 1)) : 0;
    int kv_end = seq_len;
    int span = max(0, kv_end - kv_begin);
    int total_tiles = (span + 31) / 32;
    int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    int t_start = split_id * tiles_per_split;
    int t_end = min(total_tiles, t_start + tiles_per_split);

    constexpr float SCALE = 0.08838834764831845f;
    int tok = b * q_len + qi;
    int qpos = seq_len - q_len + qi;

    float qv0, qv1, qv2, qv3;
    {
        const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(
            q + ((size_t)tok * 24 + q_head) * 128 + lane * 4);
        float2 f0 = __bfloat1622float2(qp2[0]);
        float2 f1 = __bfloat1622float2(qp2[1]);
        qv0 = f0.x * SCALE;
        qv1 = f0.y * SCALE;
        qv2 = f1.x * SCALE;
        qv3 = f1.y * SCALE;
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ __nv_bfloat16 sK[32][128];
    __shared__ __nv_bfloat16 sV[32][128];

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int sslot = IS_LOCAL ? state_slots[b] : -1;
    const __nv_bfloat16* rb_row = rel_bias + ((size_t)tok * 24 + q_head) * Inkling2Config::REL_EXTENT;
    int nthreads = blockDim.x;

    for (int tile = t_start; tile < t_end; ++tile) {
        int kv_base = kv_begin + tile * 32;
        int valid_kv = min(32, kv_end - kv_base);

        for (int idx = tid; idx < 32 * 16; idx += nthreads) {
            int j = idx >> 4;
            int c8 = (idx & 15) << 3;
            if (j < valid_kv) {
                int kpos = kv_base + j;
                const __nv_fp8_e4m3* k_src_base = k_cache;
                const __nv_fp8_e4m3* v_src_base = v_cache;
                size_t off;
                if constexpr (IS_LOCAL) {
                    int past_end = seq_len - q_len;
                    if (k_cur_fp8 != nullptr && kpos >= past_end) {
                        int ktok = b * q_len + (kpos - past_end);
                        k_src_base = k_cur_fp8;
                        v_src_base = v_cur_fp8;
                        off = ((size_t)ktok * 8 + kv_head) * 128 + c8;
                    } else {
                        int rpos = kpos & (Inkling2Config::SWA_WINDOW - 1);
                        off = (((size_t)sslot * Inkling2Config::SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c8;
                    }
                } else {
                    int pblk = bt[kpos >> 4];
                    int poff = kpos & 15;
                    off = (((size_t)pblk * 16 + poff) * 8 + kv_head) * 128 + c8;
                }
                uint2 kf = __ldg(reinterpret_cast<const uint2*>(k_src_base + off));
                uint2 vf = __ldg(reinterpret_cast<const uint2*>(v_src_base + off));
                uint4 ko, vo;
                fp8x4_to_bf16x2_unit(kf.x, ko.x, ko.y);
                fp8x4_to_bf16x2_unit(kf.y, ko.z, ko.w);
                fp8x4_to_bf16x2_unit(vf.x, vo.x, vo.y);
                fp8x4_to_bf16x2_unit(vf.y, vo.z, vo.w);
                *reinterpret_cast<uint4*>(&sK[j][c8]) = ko;
                *reinterpret_cast<uint4*>(&sV[j][c8]) = vo;
            }
        }
        __syncthreads();

        for (int j = 0; j < valid_kv; ++j) {
            int kpos = kv_base + j;
            int dist = qpos - kpos;
            if (dist < 0) continue;
            if constexpr (IS_LOCAL) {
                if (dist >= Inkling2Config::SWA_WINDOW) continue;
            }
            const __nv_bfloat162* sk2 = reinterpret_cast<const __nv_bfloat162*>(&sK[j][lane * 4]);
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&sV[j][lane * 4]);
            float2 k0 = __bfloat1622float2(sk2[0]);
            float2 k1 = __bfloat1622float2(sk2[1]);
            float dot = fmaf(qv0, k0.x, fmaf(qv1, k0.y, fmaf(qv2, k1.x, qv3 * k1.y)));
            float score = warp_sum(dot);
            if (dist < Inkling2Config::REL_EXTENT) {
                score += __bfloat162float(__ldg(rb_row + dist));
            }
            float m_new = fmaxf(m_val, score);
            float alpha = (m_val == -FLT_MAX) ? 0.0f : __expf(m_val - m_new);
            float p = __expf(score - m_new);
            l_val = l_val * alpha + p;
            float2 v0 = __bfloat1622float2(sv2[0]);
            float2 v1 = __bfloat1622float2(sv2[1]);
            o0 = fmaf(o0, alpha, p * v0.x);
            o1 = fmaf(o1, alpha, p * v0.y);
            o2 = fmaf(o2, alpha, p * v1.x);
            o3 = fmaf(o3, alpha, p * v1.y);
            m_val = m_new;
        }
        __syncthreads();
    }

    size_t o_base = (((size_t)tok * 24 + q_head) * num_splits + split_id) * 128 + lane * 4;
    splitk_out[o_base + 0] = o0;
    splitk_out[o_base + 1] = o1;
    splitk_out[o_base + 2] = o2;
    splitk_out[o_base + 3] = o3;
    if (lane == 0) {
        size_t l_base = (((size_t)tok * 24 + q_head) * num_splits + split_id) * 2;
        splitk_lse[l_base + 0] = m_val;
        splitk_lse[l_base + 1] = l_val;
    }
}

// Split-K reduction + fused gate * sigmoid(lse - sink) -> BF16 [B * q_len, 3072]
// Grid: (24 [q_head], B * q_len), Block: 128 threads (1 thread per head_dim!)
__global__ void inkling2_attn_decode_reduce_gate_sink_kernel(
    const float* __restrict__ splitk_out,
    const float* __restrict__ splitk_lse,
    const __nv_bfloat16* __restrict__ gate,
    int gate_stride,
    const __nv_bfloat16* __restrict__ sink,
    int sink_stride,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x; // 0..127

    const float* lse_base = splitk_lse + ((size_t)tok * 24 + h) * num_splits * 2;
    const float* out_base = splitk_out + ((size_t)tok * 24 + h) * num_splits * 128;

    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        float ms = lse_base[s * 2 + 0];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = lse_base[s * 2 + 0];
            float ls = lse_base[s * 2 + 1];
            if (ls > 0.0f && ms > -FLT_MAX) {
                float w = expf(ms - m_max);
                l_tot += w * ls;
                o_tot += w * out_base[(size_t)s * 128 + d];
            }
        }
    }

    float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    float lse = (l_tot > 0.0f) ? (m_max + logf(l_tot)) : -FLT_MAX;
    float s_val = __bfloat162float(sink[(size_t)tok * sink_stride + h]);
    float g_val = __bfloat162float(gate[(size_t)tok * gate_stride + h * 128 + d]);
    val = val * fast_sigmoid(g_val) * fast_sigmoid(lse - s_val);
    out[(size_t)tok * Inkling2Config::Q_DIM + h * 128 + d] = __float2bfloat16(val);
}

__global__ void inkling2_copy_kv_block_kernel(
    __nv_fp8_e4m3* const* __restrict__ k_ptrs,
    __nv_fp8_e4m3* const* __restrict__ v_ptrs,
    int dst_block,
    int src_block
) {
    int l = blockIdx.x; // 0..7
    constexpr size_t ELEMS = (size_t)Inkling2Config::KV_BLOCK_SIZE * Inkling2Config::KV_DIM; // 16 * 1024 = 16384
    size_t dst_off = (size_t)dst_block * ELEMS;
    size_t src_off = (size_t)src_block * ELEMS;
    const uint4* ks = reinterpret_cast<const uint4*>(k_ptrs[l] + src_off);
    uint4* kd = reinterpret_cast<uint4*>(k_ptrs[l] + dst_off);
    const uint4* vs = reinterpret_cast<const uint4*>(v_ptrs[l] + src_off);
    uint4* vd = reinterpret_cast<uint4*>(v_ptrs[l] + dst_off);
    constexpr size_t N4 = ELEMS / 16; // 1024 uint4s
    for (size_t i = threadIdx.x; i < N4; i += blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

// Single-launch commit of accepted commit_lens[b] verify tokens into ALL 48x4 sconv states!
// Stream order in pointer arrays [0..191]:
//   0..47:   k_sconv (D=1024)
//   48..95:  v_sconv (D=1024)
//   96..143: attn_sconv (D=2304)
//   144..191: mlp_sconv (D=2304)
__global__ void inkling2_commit_verify_sconv_kernel(
    __nv_bfloat16* const* __restrict__ state_ptrs,
    const __nv_bfloat16* const* __restrict__ raw_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int sid = blockIdx.y; // 0..191
    int b = blockIdx.z;
    if (b >= B) return;
    int D = (sid < 96) ? Inkling2Config::KV_DIM : Inkling2Config::HIDDEN_SIZE;
    if (col >= D) return;
    int slot = state_slots[b];
    int c = commit_lens[b];
    if (slot < 0 || c <= 0) return;

    __nv_bfloat16* st = state_ptrs[sid] + (size_t)slot * 3 * D;
    const __nv_bfloat16* raw = raw_ptrs[sid];
    bool has_init = (positions[b * q_len] > 0);
    __nv_bfloat16 old0 = has_init ? st[0 * D + col] : __float2bfloat16(0.0f);
    __nv_bfloat16 old1 = has_init ? st[1 * D + col] : __float2bfloat16(0.0f);
    __nv_bfloat16 old2 = has_init ? st[2 * D + col] : __float2bfloat16(0.0f);

    __nv_bfloat16 nst[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int rel = c - 3 + k;
        if (rel >= 0) {
            nst[k] = raw[(size_t)(b * q_len + rel) * D + col];
        } else {
            int oi = rel + 3; // 0, 1, 2
            nst[k] = (oi == 0) ? old0 : (oi == 1 ? old1 : old2);
        }
    }
    st[0 * D + col] = nst[0];
    st[1 * D + col] = nst[1];
    st[2 * D + col] = nst[2];
}

// Single-launch commit of accepted commit_lens[b] verify tokens into ALL 40 local SWA-1024 FP8 rings!
// Grid: (q_len, 40, B), Block: 64 threads (16 bytes/thread = 1024 bytes = full KV_DIM!)
__global__ void inkling2_commit_verify_swa_kernel(
    __nv_fp8_e4m3* const* __restrict__ swa_k_ptrs,
    __nv_fp8_e4m3* const* __restrict__ swa_v_ptrs,
    const __nv_fp8_e4m3* const* __restrict__ ver_k_ptrs,
    const __nv_fp8_e4m3* const* __restrict__ ver_v_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int qi = blockIdx.x;
    int l = blockIdx.y; // 0..39
    int b = blockIdx.z;
    if (b >= B || qi >= commit_lens[b]) return;
    int slot = state_slots[b];
    if (slot < 0) return;

    int tok = b * q_len + qi;
    int rpos = positions[tok] & (Inkling2Config::SWA_WINDOW - 1);
    size_t dst_off = ((size_t)slot * Inkling2Config::SWA_WINDOW + rpos) * Inkling2Config::KV_DIM;
    size_t src_off = (size_t)tok * Inkling2Config::KV_DIM;
    int c16 = threadIdx.x; // 0..63 -> 64 * 16 = 1024 bytes!
    reinterpret_cast<uint4*>(swa_k_ptrs[l] + dst_off)[c16] =
        reinterpret_cast<const uint4*>(ver_k_ptrs[l] + src_off)[c16];
    reinterpret_cast<uint4*>(swa_v_ptrs[l] + dst_off)[c16] =
        reinterpret_cast<const uint4*>(ver_v_ptrs[l] + src_off)[c16];
}

} // namespace

void inkling2_sconv_static_prefill_launch(
    const __nv_bfloat16* x,
    int x_stride,
    const __nv_bfloat16* weight,
    __nv_bfloat16* state_pool,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* positions,
    __nv_bfloat16* out,
    int B,
    int total_T,
    int D,
    cudaStream_t stream
) {
    if (total_T <= 0 || B <= 0) return;
    dim3 g_out((D + 255) / 256, total_T);
    inkling2_sconv_static_prefill_out_kernel<<<g_out, 256, 0, stream>>>(
        x, x_stride, weight, state_pool, state_slots, cu_seqlens, positions, out, B, total_T, D);
    dim3 g_upd((D + 255) / 256, B);
    inkling2_sconv_state_update_prefill_kernel<<<g_upd, 256, 0, stream>>>(
        x, x_stride, state_pool, state_slots, cu_seqlens, positions, B, D);
}

void inkling2_sconv_static_decode_launch(
    const __nv_bfloat16* x,
    int x_stride,
    const __nv_bfloat16* weight,
    __nv_bfloat16* state_pool,
    const int32_t* state_slots,
    const int32_t* positions,
    __nv_bfloat16* out,
    int B,
    int q_len,
    int D,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* raw_save_buf
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((D + 255) / 256, B);
    inkling2_sconv_static_decode_kernel<<<grid, 256, 0, stream>>>(
        x, x_stride, weight, state_pool, state_slots, positions, out, raw_save_buf, B, q_len, D, commit_inplace);
}

void inkling2_sconv_dynamic_prefill_launch(
    const __nv_bfloat16* x,
    int x_stride,
    const __nv_bfloat16* dyn_w,
    const __nv_bfloat16* static_w,
    __nv_bfloat16* state_pool,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* positions,
    __nv_bfloat16* out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (total_T <= 0 || B <= 0) return;
    constexpr int D = Inkling2Config::KV_DIM;
    dim3 g_out((D + 255) / 256, total_T);
    inkling2_sconv_dynamic_prefill_out_kernel<<<g_out, 256, 0, stream>>>(
        x, x_stride, dyn_w, static_w, state_pool, state_slots, cu_seqlens, positions, out, B, total_T);
    dim3 g_upd((D + 255) / 256, B);
    inkling2_sconv_state_update_prefill_kernel<<<g_upd, 256, 0, stream>>>(
        x, x_stride, state_pool, state_slots, cu_seqlens, positions, B, D);
}

void inkling2_sconv_dynamic_decode_launch(
    const __nv_bfloat16* x,
    int x_stride,
    const __nv_bfloat16* dyn_w,
    const __nv_bfloat16* static_w,
    __nv_bfloat16* state_pool,
    const int32_t* state_slots,
    const int32_t* positions,
    __nv_bfloat16* out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* raw_save_buf
) {
    if (B <= 0 || q_len <= 0) return;
    constexpr int D = Inkling2Config::KV_DIM;
    dim3 grid((D + 255) / 256, B);
    inkling2_sconv_dynamic_decode_kernel<<<grid, 256, 0, stream>>>(
        x, x_stride, dyn_w, static_w, state_pool, state_slots, positions, out, raw_save_buf, B, q_len, commit_inplace);
}

void inkling2_attn_prologue_launch(
    const __nv_bfloat16* q_raw,
    int q_stride,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* r_raw,
    int r_stride,
    const __nv_bfloat16* q_scale,
    const __nv_bfloat16* r_scale,
    const int32_t* positions,
    bool is_global,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out_bf16,
    __nv_bfloat16* v_out_bf16,
    __nv_bfloat16* r_out,
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    const int32_t* slot_mapping,
    const int32_t* /*seq_slots_per_tok*/,
    const int32_t* state_slots,
    int /*B*/,
    int q_len,
    int T,
    cudaStream_t stream,
    __nv_fp8_e4m3* k_verify_fp8,
    __nv_fp8_e4m3* v_verify_fp8
) {
    if (T <= 0) return;
    inkling2_attn_prologue_kernel<<<T, 256, 0, stream>>>(
        q_raw, q_stride, k_raw, v_raw, r_raw, r_stride,
        q_scale, r_scale, positions, is_global,
        q_out, k_out_bf16, v_out_bf16, r_out,
        k_cache, v_cache, k_verify_fp8, v_verify_fp8, slot_mapping, state_slots, q_len, T);
}

void inkling2_swa_ring_commit_prefill_launch(
    const __nv_bfloat16* k_bf16,
    const __nv_bfloat16* v_bf16,
    __nv_fp8_e4m3* swa_k_pool,
    __nv_fp8_e4m3* swa_v_pool,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* positions,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(Inkling2Config::SWA_WINDOW, B);
    inkling2_swa_ring_commit_prefill_kernel<<<grid, 256, 0, stream>>>(
        k_bf16, v_bf16, swa_k_pool, swa_v_pool, state_slots, cu_seqlens, positions, B);
}

void inkling2_attn_prefill_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* rel_bias,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* sink,
    int sink_stride,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const __nv_bfloat16* k_cur_bf16,
    const __nv_bfloat16* v_cur_bf16,
    const int32_t* block_tables,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* kv_lens,
    __nv_bfloat16* out,
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    bool is_local,
    cudaStream_t stream
) {
    if (B <= 0 || max_q_len <= 0) return;
    dim3 grid((max_q_len + 15) / 16, Inkling2Config::NUM_Q_HEADS, B);
    if (is_local) {
        inkling2_attn_prefill_kernel<true><<<grid, 128, 0, stream>>>(
            q, rel_bias, gate, gate_stride, sink, sink_stride,
            k_cache, v_cache, k_cur_bf16, v_cur_bf16,
            block_tables, state_slots, cu_seqlens, kv_lens, out, B, max_blocks_per_seq);
    } else {
        inkling2_attn_prefill_kernel<false><<<grid, 128, 0, stream>>>(
            q, rel_bias, gate, gate_stride, sink, sink_stride,
            k_cache, v_cache, nullptr, nullptr,
            block_tables, state_slots, cu_seqlens, kv_lens, out, B, max_blocks_per_seq);
    }
}

void inkling2_attn_decode_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* rel_bias,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* sink,
    int sink_stride,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int32_t* block_tables,
    const int32_t* state_slots,
    const int32_t* seq_lens,
    float* splitk_out,
    float* splitk_lse,
    __nv_bfloat16* out,
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    bool is_local,
    cudaStream_t stream,
    const __nv_fp8_e4m3* k_cur_fp8,
    const __nv_fp8_e4m3* v_cur_fp8
) {
    if (B <= 0 || q_len <= 0) return;
    int eff_len = is_local ? min(max_seq_len_hint, Inkling2Config::SWA_WINDOW) : max_seq_len_hint;
    int num_splits = 1;
    if (eff_len > 256) {
        int target_ctas = 70 * 2; // GA100 70 SMs x 2 waves
        int base_ctas = B * Inkling2Config::NUM_KV_HEADS;
        int want = (target_ctas + base_ctas - 1) / base_ctas;
        int max_by_len = (eff_len + 63) / 64;
        num_splits = max(1, min(32, min(want, max_by_len)));
    }

    dim3 g_sk(num_splits, Inkling2Config::NUM_KV_HEADS, B);
    int sk_threads = Inkling2Config::GQA_GROUP * q_len * 32; // 96 for q=1, 768 for q=8
    if (is_local) {
        inkling2_attn_decode_splitk_kernel<true><<<g_sk, sk_threads, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, k_cur_fp8, v_cur_fp8, block_tables, state_slots, seq_lens,
            splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
    } else {
        inkling2_attn_decode_splitk_kernel<false><<<g_sk, sk_threads, 0, stream>>>(
            q, rel_bias, k_cache, v_cache, nullptr, nullptr, block_tables, state_slots, seq_lens,
            splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
    }
    dim3 g_red(Inkling2Config::NUM_Q_HEADS, B * q_len);
    inkling2_attn_decode_reduce_gate_sink_kernel<<<g_red, 128, 0, stream>>>(
        splitk_out, splitk_lse, gate, gate_stride, sink, sink_stride, out, num_splits);
}

void inkling2_commit_verify_sconv_launch(
    __nv_bfloat16* const* d_state_ptrs,
    const __nv_bfloat16* const* d_raw_ptrs,
    const int32_t* state_slots,
    const int32_t* positions,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((Inkling2Config::HIDDEN_SIZE + 255) / 256, Inkling2Config::NUM_VISITS * 4, B);
    inkling2_commit_verify_sconv_kernel<<<grid, 256, 0, stream>>>(
        d_state_ptrs, d_raw_ptrs, state_slots, positions, commit_lens, B, q_len);
}

void inkling2_commit_verify_swa_launch(
    __nv_fp8_e4m3* const* d_swa_k_ptrs,
    __nv_fp8_e4m3* const* d_swa_v_ptrs,
    const __nv_fp8_e4m3* const* d_ver_k_ptrs,
    const __nv_fp8_e4m3* const* d_ver_v_ptrs,
    const int32_t* state_slots,
    const int32_t* positions,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(q_len, Inkling2Config::NUM_LOCAL_VISITS, B);
    inkling2_commit_verify_swa_kernel<<<grid, 64, 0, stream>>>(
        d_swa_k_ptrs, d_swa_v_ptrs, d_ver_k_ptrs, d_ver_v_ptrs, state_slots, positions, commit_lens, B, q_len);
}

void inkling2_copy_kv_block_launch(
    __nv_fp8_e4m3* const* d_k_ptrs,
    __nv_fp8_e4m3* const* d_v_ptrs,
    int dst_block,
    int src_block,
    cudaStream_t stream
) {
    inkling2_copy_kv_block_kernel<<<Inkling2Config::NUM_GLOBAL_VISITS, 256, 0, stream>>>(
        d_k_ptrs, d_v_ptrs, dst_block, src_block);
}

} // namespace amperegen
