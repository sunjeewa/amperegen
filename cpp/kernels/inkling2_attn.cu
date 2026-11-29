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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// XOR-swizzled 16-byte chunk offset inside [R][128] BF16 (16 chunks of 8 BF16s per row):
// Zero shared-memory bank conflicts for uint4 writes AND ldmatrix.x4 / ldmatrix.x4.trans reads!
__device__ __forceinline__ int swz128(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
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

    uint2 wv = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)col * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w01 = __bfloat1622float2(w2[0]);
    float2 w23 = __bfloat1622float2(w2[1]);
    float w0 = w01.x, w1 = w01.y, w2f = w23.x, w3 = w23.y;
    constexpr float INV_SQRT5 = 0.44721359549995793f;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        __nv_bfloat16 raw_v = x[(size_t)tok * x_stride + col];
        if (raw_save_buf) raw_save_buf[(size_t)tok * D + col] = raw_v;
        float cur = __bfloat162float(raw_v);
        float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2f, cur * w3)));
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

// Merged K+V Static Sconv decode (1 launch instead of 2 -> 2x SM grid, half launches!)
__global__ void inkling2_sconv_kv_static_decode_kernel(
    const __nv_bfloat16* __restrict__ k_x,
    const __nv_bfloat16* __restrict__ v_x,
    int x_stride,
    const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_w,
    __nv_bfloat16* __restrict__ k_state_pool,
    __nv_bfloat16* __restrict__ v_state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ k_raw_save,
    __nv_bfloat16* __restrict__ v_raw_save,
    int B,
    int q_len,
    bool commit_inplace
) {
    constexpr int D = Inkling2Config::KV_DIM; // 1024 = 16 * 64
    const bool is_v = (blockIdx.x >= 16);
    const int col = (blockIdx.x & 15) * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= D || b >= B) return;

    const __nv_bfloat16* x = is_v ? v_x : k_x;
    const __nv_bfloat16* weight = is_v ? v_w : k_w;
    __nv_bfloat16* state_pool = is_v ? v_state_pool : k_state_pool;
    __nv_bfloat16* out = is_v ? v_out : k_out;
    __nv_bfloat16* raw_save_buf = is_v ? v_raw_save : k_raw_save;

    int slot = state_slots[b];
    bool has_init = (positions[b * q_len] > 0) && (slot >= 0);
    __nv_bfloat16* st = (slot >= 0) ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    float h0 = has_init ? __bfloat162float(st[0 * D + col]) : 0.0f;
    float h1 = has_init ? __bfloat162float(st[1 * D + col]) : 0.0f;
    float h2 = has_init ? __bfloat162float(st[2 * D + col]) : 0.0f;

    uint2 wv = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)col * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w01 = __bfloat1622float2(w2[0]);
    float2 w23 = __bfloat1622float2(w2[1]);
    float w0 = w01.x, w1 = w01.y, w2f = w23.x, w3 = w23.y;
    constexpr float INV_SQRT5 = 0.44721359549995793f;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        __nv_bfloat16 raw_v = x[(size_t)tok * x_stride + col];
        if (raw_save_buf) raw_save_buf[(size_t)tok * D + col] = raw_v;
        float cur = __bfloat162float(raw_v);
        float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2f, cur * w3)));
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

// Fused MLP Static Sconv + Optional Boundary Block Save + Finalize Layer Residual!
__global__ void inkling2_mlp_sconv_finalize_decode_kernel(
    const __nv_bfloat16* __restrict__ mlp_raw,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ partial,
    float* __restrict__ boundary_block_dst,
    __nv_bfloat16* __restrict__ raw_save_buf,
    int B,
    int q_len,
    bool is_boundary,
    bool commit_inplace
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= D || b >= B) return;

    int slot = state_slots[b];
    bool has_init = (positions[b * q_len] > 0) && (slot >= 0);
    __nv_bfloat16* st = (slot >= 0) ? (state_pool + (size_t)slot * 3 * D) : nullptr;

    float h0 = has_init ? __bfloat162float(st[0 * D + col]) : 0.0f;
    float h1 = has_init ? __bfloat162float(st[1 * D + col]) : 0.0f;
    float h2 = has_init ? __bfloat162float(st[2 * D + col]) : 0.0f;

    uint2 wv = __ldg(reinterpret_cast<const uint2*>(weight + (size_t)col * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w01 = __bfloat1622float2(w2[0]);
    float2 w23 = __bfloat1622float2(w2[1]);
    float w0 = w01.x, w1 = w01.y, w2f = w23.x, w3 = w23.y;
    constexpr float INV_SQRT5 = 0.44721359549995793f;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok = b * q_len + qi;
        size_t idx = (size_t)tok * D + col;
        __nv_bfloat16 raw_v = mlp_raw[idx];
        if (raw_save_buf) raw_save_buf[idx] = raw_v;
        float cur = __bfloat162float(raw_v);
        float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2f, cur * w3)));
        __nv_bfloat16 mlp_bf16 = __float2bfloat16((acc + cur) * INV_SQRT5);
        float sum = __bfloat162float(attn_out[idx]) + __bfloat162float(mlp_bf16);
        if (is_boundary) {
            if (boundary_block_dst) boundary_block_dst[idx] = partial[idx];
            partial[idx] = sum;
        } else {
            partial[idx] += sum;
        }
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

// Merged K+V Dynamic Sconv decode (1 launch instead of 2 for global layers!)
__global__ void inkling2_sconv_kv_dynamic_decode_kernel(
    const __nv_bfloat16* __restrict__ k_x,
    const __nv_bfloat16* __restrict__ v_x,
    int x_stride,
    const __nv_bfloat16* __restrict__ k_dyn_w,
    const __nv_bfloat16* __restrict__ v_dyn_w,
    const __nv_bfloat16* __restrict__ k_static_w,
    const __nv_bfloat16* __restrict__ v_static_w,
    __nv_bfloat16* __restrict__ k_state_pool,
    __nv_bfloat16* __restrict__ v_state_pool,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ k_raw_save,
    __nv_bfloat16* __restrict__ v_raw_save,
    int B,
    int q_len,
    bool commit_inplace
) {
    constexpr int D = Inkling2Config::KV_DIM; // 1024 = 16 * 64
    const bool is_v = (blockIdx.x >= 16);
    const int col = (blockIdx.x & 15) * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (col >= D || b >= B) return;

    const __nv_bfloat16* x = is_v ? v_x : k_x;
    const __nv_bfloat16* dyn_w = is_v ? v_dyn_w : k_dyn_w;
    const __nv_bfloat16* static_w = is_v ? v_static_w : k_static_w;
    __nv_bfloat16* state_pool = is_v ? v_state_pool : k_state_pool;
    __nv_bfloat16* out = is_v ? v_out : k_out;
    __nv_bfloat16* raw_save_buf = is_v ? v_raw_save : k_raw_save;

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
//    Grid: (8 KV groups, T), Block: 128 threads (4 warps: w0..2 = 3 GQA Q/R heads, w3 = KV head!)
//    8x more CTAs for decode/verify (64 CTAs on 70 SMs instead of 8!), zero __syncthreads()!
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
    const int kvh = blockIdx.x; // 0..7
    const int tok = blockIdx.y;
    if (tok >= T) return;
    const int wid = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31; // 0..31

    int pos = positions[tok];
    float tau = 1.0f;
    if (is_global) {
        float ratio = fmaxf(((float)pos + 1.0f) * (1.0f / Inkling2Config::LOG_SCALING_FLOOR), 1.0f);
        tau = 1.0f + Inkling2Config::LOG_SCALING_ALPHA * logf(ratio);
    }

    if (wid < 3) {
        // Warps 0..2: each handles 1 Q head (128 dims) + 1 R head (16 dims)
        int h = kvh * 3 + wid;
        const __nv_bfloat16* q_src_tok = q_raw + (size_t)tok * q_stride + h * 128;
        __nv_bfloat16* q_dst_tok = q_out + (size_t)tok * Inkling2Config::Q_DIM + h * 128;
        const __nv_bfloat16* qs = q_scale + h * 128;

        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane * 4 + i;
            float x = __bfloat162float(q_src_tok[d]) * __bfloat162float(qs[d]);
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
            q_dst_tok[d] = bv;
        }

        const __nv_bfloat16* r_src_tok = r_raw + (size_t)tok * r_stride + h * 16;
        __nv_bfloat16* r_dst_tok = r_out + (size_t)tok * Inkling2Config::R_DIM + h * 16;
        const __nv_bfloat16* rs = r_scale + h * 16;
        float rx = 0.0f;
        if (lane < 16) {
            rx = __bfloat162float(r_src_tok[lane]) * __bfloat162float(rs[lane]);
        }
        float rnorm = sqrtf(warp_sum(rx * rx));
        float rcoeff = fminf(Inkling2Config::REL_L2_CLIP_THRESH / (rnorm + Inkling2Config::L2_CLIP_EPS), 1.0f);
        if (lane < 16) {
            __nv_bfloat16 bv = __float2bfloat16(rx * rcoeff);
            if (is_global) bv = __float2bfloat16(__bfloat162float(bv) * tau);
            r_dst_tok[lane] = bv;
        }
        return;
    }

    // Warp 3: K & V head kvh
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

    __nv_bfloat16* k_bf16_dst = k_out_bf16 ? (k_out_bf16 + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128) : nullptr;
    __nv_bfloat16* v_bf16_dst = v_out_bf16 ? (v_out_bf16 + (size_t)tok * Inkling2Config::KV_DIM + kvh * 128) : nullptr;

    __nv_fp8_e4m3* k_fp8_dst = nullptr;
    __nv_fp8_e4m3* v_fp8_dst = nullptr;
    if (k_verify_fp8 != nullptr) {
        size_t base = ((size_t)tok * 8 + kvh) * 128;
        k_fp8_dst = k_verify_fp8 + base;
        v_fp8_dst = v_verify_fp8 + base;
    } else if (k_cache != nullptr) {
        if (slot_mapping != nullptr) {
            int pslot = slot_mapping[tok];
            if (pslot >= 0) {
                size_t base = ((size_t)pslot * 8 + kvh) * 128;
                k_fp8_dst = k_cache + base;
                v_fp8_dst = v_cache + base;
            }
        } else if (state_slots != nullptr && q_len > 0) {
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
// 4. Prefill / Extend BF16 Tensor Core FlashAttention-2 (sm_80 mma.m16n8k16)
//    HEAD_DIM=128, GQA-3 (24 Q / 8 KV), Q_TILE=32 (2x fewer KV reads, zero redundant QK^T!)
//    Grid: (ceil(max_q_len / 32), 8 [kv_head], B), Block: 192 threads (6 warps = 3 Q-heads x 2 Q16-tiles)
//    SMEM: sQ[6][16][128] (24 KB) + sK[32][128] (8 KB) + sV[32][128] (8 KB) = 40 KB!
// ============================================================================
template <bool IS_LOCAL>
__global__ void __launch_bounds__(192, 2)
inkling2_attn_prefill_tc_kernel(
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
    int kv_head = blockIdx.y; // 0..7
    int b = blockIdx.z;
    if (b >= B) return;

    int seq_start = cu_seqlens[b];
    int seq_end = cu_seqlens[b + 1];
    int q_len = seq_end - seq_start;
    int cta_q_base = q_tile * 32;
    if (cta_q_base >= q_len) return;
    int cta_valid_q = min(32, q_len - cta_q_base);

    int kv_len = kv_lens[b];
    int past_len = kv_len - q_len;

    int tid = threadIdx.x; // 0..191
    int wid = tid >> 5;    // 0..5
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7
    int t = lane & 3;      // 0..3
    int gh = wid >> 1;     // 0..2 Q-head within GQA-3 group
    int qt = wid & 1;      // 0..1 Q16-tile within CTA's 32 Q rows
    int q_head = kv_head * 3 + gh;

    int q_row_base = cta_q_base + qt * 16;
    int valid_q = max(0, min(16, q_len - q_row_base));

    __shared__ __align__(16) __nv_bfloat16 sQ[6][16][128];
    __shared__ __align__(16) __nv_bfloat16 sK[32][128];
    __shared__ __align__(16) __nv_bfloat16 sV[32][128];

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float SCALE_LOG2E = 0.08838834764831845f * LOG2E; // 128^-0.5 * log2(e)

    // Each warp loads its own sQ[wid][16][128] (256 uint4s / 32 lanes = 8 iters)
    for (int idx = lane; idx < 16 * 16; idx += 32) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < valid_q) {
            int tok = seq_start + q_row_base + r;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok * 24 + q_head) * 128 + c8);
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                p[k] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(&sQ[wid][r][swz128(r, ch)]) = val;
    }
    __syncthreads();

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    int q_pos_lo = (g < valid_q) ? (past_len + q_row_base + g) : -1;
    int q_pos_hi = (g + 8 < valid_q) ? (past_len + q_row_base + g + 8) : -1;
    const __nv_bfloat16* rb_lo = (g < valid_q)
        ? (rel_bias + ((size_t)(seq_start + q_row_base + g) * 24 + q_head) * Inkling2Config::REL_EXTENT)
        : nullptr;
    const __nv_bfloat16* rb_hi = (g + 8 < valid_q)
        ? (rel_bias + ((size_t)(seq_start + q_row_base + g + 8) * 24 + q_head) * Inkling2Config::REL_EXTENT)
        : nullptr;

    int tile_max_pos = min(kv_len - 1, past_len + cta_q_base + cta_valid_q - 1);
    int tile_min_pos = past_len + cta_q_base;
    int kv_begin = IS_LOCAL ? max(0, tile_min_pos - (Inkling2Config::SWA_WINDOW - 1)) : 0;
    int kv_end = tile_max_pos + 1;

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int num_pages = (kv_len + 15) / 16;
    int sslot = IS_LOCAL ? state_slots[b] : -1;

    int ld_q_row = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int kv_base = kv_begin; kv_base < kv_end; kv_base += 32) {
        int valid_kv = min(32, kv_end - kv_base);

        // Cooperatively load 32 KV tokens (32 rows x 8 chunks of 16 elems = 256 chunks, 192 threads -> <=2 iters!)
        if constexpr (!IS_LOCAL) {
            int pg0 = kv_base >> 4;
            int pg1 = min(num_pages - 1, pg0 + 1);
            int blk0 = bt[pg0];
            int blk1 = bt[pg1];
            for (int idx = tid; idx < 32 * 8; idx += 192) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int ch0 = (idx & 7) * 2;
                int ch1 = ch0 + 1;
                uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
                uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
                if (r < valid_kv) {
                    int pblk = (r < 16) ? blk0 : blk1;
                    size_t off = (((size_t)pblk * 16 + (r & 15)) * 8 + kv_head) * 128 + c16;
                    uint4 kf = __ldcg(reinterpret_cast<const uint4*>(k_cache + off));
                    uint4 vf = __ldcg(reinterpret_cast<const uint4*>(v_cache + off));
                    fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
                    fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
                    fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
                    fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
                }
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch0)]) = ko0;
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch1)]) = ko1;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch0)]) = vo0;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch1)]) = vo1;
            }
        } else {
            for (int idx = tid; idx < 32 * 8; idx += 192) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int ch0 = (idx & 7) * 2;
                int ch1 = ch0 + 1;
                uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
                uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
                if (r < valid_kv) {
                    int kpos = kv_base + r;
                    if (kpos >= past_len) {
                        int ktok = seq_start + (kpos - past_len);
                        size_t off = ((size_t)ktok * 8 + kv_head) * 128 + c16;
                        ko0 = *reinterpret_cast<const uint4*>(k_cur_bf16 + off);
                        ko1 = *reinterpret_cast<const uint4*>(k_cur_bf16 + off + 8);
                        vo0 = *reinterpret_cast<const uint4*>(v_cur_bf16 + off);
                        vo1 = *reinterpret_cast<const uint4*>(v_cur_bf16 + off + 8);
                    } else {
                        int rpos = kpos & (Inkling2Config::SWA_WINDOW - 1);
                        size_t off = (((size_t)sslot * Inkling2Config::SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c16;
                        uint4 kf = __ldcg(reinterpret_cast<const uint4*>(k_cache + off));
                        uint4 vf = __ldcg(reinterpret_cast<const uint4*>(v_cache + off));
                        fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
                        fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
                        fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
                        fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
                    }
                }
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch0)]) = ko0;
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch1)]) = ko1;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch0)]) = vo0;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch1)]) = vo1;
            }
        }
        __syncthreads();

        // 1) S[16, 32] = sQ[wid] @ sK^T via ldmatrix.x4 + mma.m16n8k16 (zero redundant QK^T!)
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 128; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[wid][ld_q_row][swz128(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz128(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz128(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        // 2) RelBias + Causal/SWA mask + in-place online softmax (zero extra P registers!)
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        bool distant_global = (!IS_LOCAL) && (valid_kv == 32) &&
                              (q_pos_lo < 0 || kv_base + 31 <= q_pos_lo - Inkling2Config::REL_EXTENT) &&
                              (q_pos_hi < 0 || kv_base + 31 <= q_pos_hi - Inkling2Config::REL_EXTENT);
        if (distant_global) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t;
                int c1 = c0 + 1;
                int k0 = kv_base + c0;
                int k1 = kv_base + c1;

                int d_lo0 = q_pos_lo - k0;
                int d_lo1 = q_pos_lo - k1;
                if (c0 >= valid_kv || d_lo0 < 0 || (IS_LOCAL && d_lo0 >= Inkling2Config::SWA_WINDOW)) s0[nt] = -FLT_MAX;
                else if (d_lo0 < Inkling2Config::REL_EXTENT) s0[nt] += __bfloat162float(__ldg(rb_lo + d_lo0)) * LOG2E;
                if (c1 >= valid_kv || d_lo1 < 0 || (IS_LOCAL && d_lo1 >= Inkling2Config::SWA_WINDOW)) s1[nt] = -FLT_MAX;
                else if (d_lo1 < Inkling2Config::REL_EXTENT) s1[nt] += __bfloat162float(__ldg(rb_lo + d_lo1)) * LOG2E;

                int d_hi0 = q_pos_hi - k0;
                int d_hi1 = q_pos_hi - k1;
                if (c0 >= valid_kv || d_hi0 < 0 || (IS_LOCAL && d_hi0 >= Inkling2Config::SWA_WINDOW)) s2[nt] = -FLT_MAX;
                else if (d_hi0 < Inkling2Config::REL_EXTENT) s2[nt] += __bfloat162float(__ldg(rb_hi + d_hi0)) * LOG2E;
                if (c1 >= valid_kv || d_hi1 < 0 || (IS_LOCAL && d_hi1 >= Inkling2Config::SWA_WINDOW)) s3[nt] = -FLT_MAX;
                else if (d_hi1 < Inkling2Config::REL_EXTENT) s3[nt] += __bfloat162float(__ldg(rb_hi + d_hi1)) * LOG2E;

                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 2));

        float m_new_lo = fmaxf(m_lo, rmax_lo);
        float m_new_hi = fmaxf(m_hi, rmax_hi);
        float alpha_lo = (rmax_lo == -FLT_MAX) ? 1.0f : ((m_lo == -FLT_MAX) ? 0.0f : exp2f(m_lo - m_new_lo));
        float alpha_hi = (rmax_hi == -FLT_MAX) ? 1.0f : ((m_hi == -FLT_MAX) ? 0.0f : exp2f(m_hi - m_new_hi));

        float rsum_lo = 0.0f, rsum_hi = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s0[nt] = (s0[nt] == -FLT_MAX) ? 0.0f : exp2f(s0[nt] - m_new_lo);
            s1[nt] = (s1[nt] == -FLT_MAX) ? 0.0f : exp2f(s1[nt] - m_new_lo);
            s2[nt] = (s2[nt] == -FLT_MAX) ? 0.0f : exp2f(s2[nt] - m_new_hi);
            s3[nt] = (s3[nt] == -FLT_MAX) ? 0.0f : exp2f(s3[nt] - m_new_hi);
            rsum_lo += s0[nt] + s1[nt];
            rsum_hi += s2[nt] + s3[nt];
        }
        rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O += P[16, 32] @ sV[32, 128] across all 128 dims (16 N8 tiles)
        uint32_t pa0 = pack_bf16x2(s0[0], s1[0]), pa1 = pack_bf16x2(s2[0], s3[0]);
        uint32_t pa2 = pack_bf16x2(s0[1], s1[1]), pa3 = pack_bf16x2(s2[1], s3[1]);
        uint32_t pb0 = pack_bf16x2(s0[2], s1[2]), pb1 = pack_bf16x2(s2[2], s3[2]);
        uint32_t pb2 = pack_bf16x2(s0[3], s1[3]), pb3 = pack_bf16x2(s2[3], s3[3]);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz128(lane, nt)]));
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

    // Epilogue: normalize + sink + gate -> BF16 [total_T, 3072]
    float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    float lse_lo = (l_lo > 0.0f) ? (m_lo * LN2 + logf(l_lo)) : -FLT_MAX;
    float lse_hi = (l_hi > 0.0f) ? (m_hi * LN2 + logf(l_hi)) : -FLT_MAX;

    float sink_scale_lo = 0.0f, sink_scale_hi = 0.0f;
    int tok_lo = (g < valid_q) ? (seq_start + q_row_base + g) : -1;
    int tok_hi = (g + 8 < valid_q) ? (seq_start + q_row_base + g + 8) : -1;
    if (tok_lo >= 0) {
        sink_scale_lo = inv_l_lo * fast_sigmoid(lse_lo - __bfloat162float(sink[(size_t)tok_lo * sink_stride + q_head]));
    }
    if (tok_hi >= 0) {
        sink_scale_hi = inv_l_hi * fast_sigmoid(lse_hi - __bfloat162float(sink[(size_t)tok_hi * sink_stride + q_head]));
    }

    auto write_elem = [&](int tok, int col, float val, float scale_sink) {
        if (tok < 0) return;
        float g_val = __bfloat162float(gate[(size_t)tok * gate_stride + q_head * 128 + col]);
        out[(size_t)tok * Inkling2Config::Q_DIM + q_head * 128 + col] =
            __float2bfloat16(val * scale_sink * fast_sigmoid(g_val));
    };

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = nt * 8 + 2 * t;
        write_elem(tok_lo, c0,     o_acc[nt][0], sink_scale_lo);
        write_elem(tok_lo, c0 + 1, o_acc[nt][1], sink_scale_lo);
        write_elem(tok_hi, c0,     o_acc[nt][2], sink_scale_hi);
        write_elem(tok_hi, c0 + 1, o_acc[nt][3], sink_scale_hi);
    }
}

// ============================================================================
// 5. Decode / Verify BF16 Tensor Core Split-K FlashDecoding (sm_80 mma.m16n8k16)
//    Packs ALL (q_len x 3 GQA) queries per KV head into 1 or 2 M16 tiles!
//    - <IS_LOCAL, 1, 2> (64 threads, 20 KB SMEM): q_len <= 5 (<= 15 Q rows)
//    - <IS_LOCAL, 2, 2> (128 threads, 24 KB SMEM): q_len = 6..8 (<= 24 Q rows)
//    Grid: (num_splits, 8 [kv_head], B)
// ============================================================================
template <bool IS_LOCAL, int M_TILES, int D_SPLITS>
__global__ void __launch_bounds__(M_TILES * D_SPLITS * 32, 2)
inkling2_attn_decode_tc_splitk_kernel(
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
    constexpr int THREADS = M_TILES * D_SPLITS * 32;
    constexpr int D_PER_WARP = 128 / D_SPLITS;
    constexpr int N8_TILES = D_PER_WARP / 8; // 8 for D_SPLITS=2

    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..7
    int b = blockIdx.z;
    if (b >= B) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mt = wid / D_SPLITS;
    int ds = wid % D_SPLITS;
    int d_base = ds * D_PER_WARP;

    __shared__ __align__(16) __nv_bfloat16 sQ[M_TILES * 16][128];
    __shared__ __align__(16) __nv_bfloat16 sK[32][128];
    __shared__ __align__(16) __nv_bfloat16 sV[32][128];

    int total_q_rows = q_len * 3;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float SCALE_LOG2E = 0.08838834764831845f * LOG2E;

    for (int idx = tid; idx < (M_TILES * 16) * 16; idx += THREADS) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < total_q_rows) {
            int qi = r / 3;
            int gh = r - qi * 3;
            int tok = b * q_len + qi;
            int q_head = kv_head * 3 + gh;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok * 24 + q_head) * 128 + c8);
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                p[k] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(&sQ[r][swz128(r, ch)]) = val;
    }
    __syncthreads();

    int seq_len = seq_lens[b];
    int past_end = seq_len - q_len;
    int kv_begin = IS_LOCAL ? max(0, past_end - (Inkling2Config::SWA_WINDOW - 1)) : 0;
    int kv_end = seq_len;
    int span = max(0, kv_end - kv_begin);
    int total_tiles = (span + 31) / 32;
    int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    int t_start = split_id * tiles_per_split;
    int t_end = min(total_tiles, t_start + tiles_per_split);

    int r_lo = mt * 16 + g;
    int r_hi = r_lo + 8;
    int qi_lo = r_lo / 3, gh_lo = r_lo - qi_lo * 3;
    int qi_hi = r_hi / 3, gh_hi = r_hi - qi_hi * 3;
    int q_pos_lo = (r_lo < total_q_rows) ? (past_end + qi_lo) : -1;
    int q_pos_hi = (r_hi < total_q_rows) ? (past_end + qi_hi) : -1;
    const __nv_bfloat16* rb_lo = (r_lo < total_q_rows)
        ? (rel_bias + ((size_t)(b * q_len + qi_lo) * 24 + (kv_head * 3 + gh_lo)) * Inkling2Config::REL_EXTENT)
        : nullptr;
    const __nv_bfloat16* rb_hi = (r_hi < total_q_rows)
        ? (rel_bias + ((size_t)(b * q_len + qi_hi) * 24 + (kv_head * 3 + gh_hi)) * Inkling2Config::REL_EXTENT)
        : nullptr;

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[N8_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N8_TILES; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int num_pages = (seq_len + 15) / 16;
    int sslot = IS_LOCAL ? state_slots[b] : -1;

    int ld_q_row = mt * 16 + (lane & 15);
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int tile = t_start; tile < t_end; ++tile) {
        int kv_base = kv_begin + tile * 32;
        int valid_kv = min(32, kv_end - kv_base);

        if constexpr (!IS_LOCAL) {
            int pg0 = tile * 2;
            int pg1 = min(num_pages - 1, pg0 + 1);
            int blk0 = bt[pg0];
            int blk1 = bt[pg1];
            for (int idx = tid; idx < 32 * 8; idx += THREADS) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int ch0 = (idx & 7) * 2;
                int ch1 = ch0 + 1;
                uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
                uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
                if (r < valid_kv) {
                    int pblk = (r < 16) ? blk0 : blk1;
                    size_t off = (((size_t)pblk * 16 + (r & 15)) * 8 + kv_head) * 128 + c16;
                    uint4 kf = __ldcg(reinterpret_cast<const uint4*>(k_cache + off));
                    uint4 vf = __ldcg(reinterpret_cast<const uint4*>(v_cache + off));
                    fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
                    fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
                    fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
                    fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
                }
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch0)]) = ko0;
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch1)]) = ko1;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch0)]) = vo0;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch1)]) = vo1;
            }
        } else {
            for (int idx = tid; idx < 32 * 8; idx += THREADS) {
                int r = idx >> 3;
                int c16 = (idx & 7) << 4;
                int ch0 = (idx & 7) * 2;
                int ch1 = ch0 + 1;
                uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
                uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
                if (r < valid_kv) {
                    int kpos = kv_base + r;
                    const __nv_fp8_e4m3* ks = k_cache;
                    const __nv_fp8_e4m3* vs = v_cache;
                    size_t off;
                    if (k_cur_fp8 != nullptr && kpos >= past_end) {
                        int ktok = b * q_len + (kpos - past_end);
                        ks = k_cur_fp8;
                        vs = v_cur_fp8;
                        off = ((size_t)ktok * 8 + kv_head) * 128 + c16;
                    } else {
                        int rpos = kpos & (Inkling2Config::SWA_WINDOW - 1);
                        off = (((size_t)sslot * Inkling2Config::SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c16;
                    }
                    uint4 kf = __ldcg(reinterpret_cast<const uint4*>(ks + off));
                    uint4 vf = __ldcg(reinterpret_cast<const uint4*>(vs + off));
                    fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
                    fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
                    fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
                    fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
                }
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch0)]) = ko0;
                *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch1)]) = ko1;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch0)]) = vo0;
                *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch1)]) = vo1;
            }
        }
        __syncthreads();

        // 1) S[16, 32] = sQ @ sK^T via ldmatrix.x4 + mma.m16n8k16
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 128; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_q_row][swz128(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz128(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz128(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        // 2) RelBias + Causal/SWA mask + online softmax (zero-branch fast path for distant global tiles!)
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        bool distant_global = (!IS_LOCAL) && (valid_kv == 32) &&
                              (q_pos_lo < 0 || kv_base + 31 <= q_pos_lo - Inkling2Config::REL_EXTENT) &&
                              (q_pos_hi < 0 || kv_base + 31 <= q_pos_hi - Inkling2Config::REL_EXTENT);
        if (distant_global) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t;
                int c1 = c0 + 1;
                int k0 = kv_base + c0;
                int k1 = kv_base + c1;

                int d_lo0 = q_pos_lo - k0;
                int d_lo1 = q_pos_lo - k1;
                if (c0 >= valid_kv || d_lo0 < 0 || (IS_LOCAL && d_lo0 >= Inkling2Config::SWA_WINDOW)) s0[nt] = -FLT_MAX;
                else if (d_lo0 < Inkling2Config::REL_EXTENT) s0[nt] += __bfloat162float(__ldg(rb_lo + d_lo0)) * LOG2E;
                if (c1 >= valid_kv || d_lo1 < 0 || (IS_LOCAL && d_lo1 >= Inkling2Config::SWA_WINDOW)) s1[nt] = -FLT_MAX;
                else if (d_lo1 < Inkling2Config::REL_EXTENT) s1[nt] += __bfloat162float(__ldg(rb_lo + d_lo1)) * LOG2E;

                int d_hi0 = q_pos_hi - k0;
                int d_hi1 = q_pos_hi - k1;
                if (c0 >= valid_kv || d_hi0 < 0 || (IS_LOCAL && d_hi0 >= Inkling2Config::SWA_WINDOW)) s2[nt] = -FLT_MAX;
                else if (d_hi0 < Inkling2Config::REL_EXTENT) s2[nt] += __bfloat162float(__ldg(rb_hi + d_hi0)) * LOG2E;
                if (c1 >= valid_kv || d_hi1 < 0 || (IS_LOCAL && d_hi1 >= Inkling2Config::SWA_WINDOW)) s3[nt] = -FLT_MAX;
                else if (d_hi1 < Inkling2Config::REL_EXTENT) s3[nt] += __bfloat162float(__ldg(rb_hi + d_hi1)) * LOG2E;

                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O += P[16, 32] @ sV[32, 128] via ldmatrix.x4.trans + mma.m16n8k16
        uint32_t pa0 = pack_bf16x2(p0[0], p1[0]), pa1 = pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = pack_bf16x2(p0[1], p1[1]), pa3 = pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = pack_bf16x2(p0[2], p1[2]), pb1 = pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = pack_bf16x2(p0[3], p1[3]), pb3 = pack_bf16x2(p2[3], p3[3]);

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz128(lane, v_ch)]));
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

    // Store unnormalized o_acc and natural-log m_v + l_v (compatible with reduce_gate_sink_kernel!)
    auto store_row = [&](int r, float m_v, float l_v, bool is_hi) {
        if (r >= total_q_rows) return;
        int qi = r / 3;
        int gh = r - qi * 3;
        int tok = b * q_len + qi;
        int q_head = kv_head * 3 + gh;
        size_t split_off = ((size_t)tok * 24 + q_head) * num_splits + split_id;
        if (ds == 0 && t == 0) {
            splitk_lse[split_off * 2 + 0] = (m_v == -FLT_MAX) ? -FLT_MAX : (m_v * LN2);
            splitk_lse[split_off * 2 + 1] = l_v;
        }
        float* o_dst = splitk_out + split_off * 128;
        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            int c0 = d_base + nt * 8 + 2 * t;
            o_dst[c0]     = is_hi ? o_acc[nt][2] : o_acc[nt][0];
            o_dst[c0 + 1] = is_hi ? o_acc[nt][3] : o_acc[nt][1];
        }
    };
    store_row(r_lo, m_lo, l_lo, false);
    store_row(r_hi, m_hi, l_hi, true);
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
    dim3 grid((D + 63) / 64, B);
    inkling2_sconv_static_decode_kernel<<<grid, 64, 0, stream>>>(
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

void inkling2_sconv_kv_static_decode_launch(
    const __nv_bfloat16* k_x,
    const __nv_bfloat16* v_x,
    int x_stride,
    const __nv_bfloat16* k_w,
    const __nv_bfloat16* v_w,
    __nv_bfloat16* k_state_pool,
    __nv_bfloat16* v_state_pool,
    const int32_t* state_slots,
    const int32_t* positions,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* k_raw_save,
    __nv_bfloat16* v_raw_save
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(32, B); // blocks 0..15 = K (1024/64), blocks 16..31 = V (1024/64)
    inkling2_sconv_kv_static_decode_kernel<<<grid, 64, 0, stream>>>(
        k_x, v_x, x_stride, k_w, v_w, k_state_pool, v_state_pool,
        state_slots, positions, k_out, v_out, k_raw_save, v_raw_save,
        B, q_len, commit_inplace);
}

void inkling2_sconv_kv_dynamic_decode_launch(
    const __nv_bfloat16* k_x,
    const __nv_bfloat16* v_x,
    int x_stride,
    const __nv_bfloat16* k_dyn_w,
    const __nv_bfloat16* v_dyn_w,
    const __nv_bfloat16* k_static_w,
    const __nv_bfloat16* v_static_w,
    __nv_bfloat16* k_state_pool,
    __nv_bfloat16* v_state_pool,
    const int32_t* state_slots,
    const int32_t* positions,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* k_raw_save,
    __nv_bfloat16* v_raw_save
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(32, B); // blocks 0..15 = K (1024/64), blocks 16..31 = V (1024/64)
    inkling2_sconv_kv_dynamic_decode_kernel<<<grid, 64, 0, stream>>>(
        k_x, v_x, x_stride, k_dyn_w, v_dyn_w, k_static_w, v_static_w,
        k_state_pool, v_state_pool, state_slots, positions, k_out, v_out,
        k_raw_save, v_raw_save, B, q_len, commit_inplace);
}

void inkling2_mlp_sconv_finalize_decode_launch(
    const __nv_bfloat16* mlp_raw,
    const __nv_bfloat16* weight,
    __nv_bfloat16* state_pool,
    const int32_t* state_slots,
    const int32_t* positions,
    const __nv_bfloat16* attn_out,
    float* partial,
    float* boundary_block_dst,
    int B,
    int q_len,
    bool is_boundary,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* raw_save_buf
) {
    if (B <= 0 || q_len <= 0) return;
    constexpr int D = Inkling2Config::HIDDEN_SIZE;
    dim3 grid((D + 63) / 64, B); // 36 CTAs per seq (4x SM utilization!)
    inkling2_mlp_sconv_finalize_decode_kernel<<<grid, 64, 0, stream>>>(
        mlp_raw, weight, state_pool, state_slots, positions,
        attn_out, partial, boundary_block_dst, raw_save_buf,
        B, q_len, is_boundary, commit_inplace);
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
    dim3 grid(Inkling2Config::NUM_KV_HEADS, T);
    inkling2_attn_prologue_kernel<<<grid, 128, 0, stream>>>(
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
    dim3 grid((max_q_len + 31) / 32, Inkling2Config::NUM_KV_HEADS, B);
    if (is_local) {
        inkling2_attn_prefill_tc_kernel<true><<<grid, 192, 0, stream>>>(
            q, rel_bias, gate, gate_stride, sink, sink_stride,
            k_cache, v_cache, k_cur_bf16, v_cur_bf16,
            block_tables, state_slots, cu_seqlens, kv_lens, out, B, max_blocks_per_seq);
    } else {
        inkling2_attn_prefill_tc_kernel<false><<<grid, 192, 0, stream>>>(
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
        int sm = gpu_sm_count();
        int target_ctas = (!is_local && eff_len >= 2048) ? (sm * 4) : (sm * 2);
        int base_ctas = B * Inkling2Config::NUM_KV_HEADS;
        int want = (target_ctas + base_ctas - 1) / base_ctas;
        int max_by_len = (eff_len + 63) / 64;
        num_splits = max(1, min(32, min(want, max_by_len)));
    }

    dim3 g_sk(num_splits, Inkling2Config::NUM_KV_HEADS, B);
    if (q_len <= 5) {
        if (is_local) {
            inkling2_attn_decode_tc_splitk_kernel<true, 1, 2><<<g_sk, 64, 0, stream>>>(
                q, rel_bias, k_cache, v_cache, k_cur_fp8, v_cur_fp8, block_tables, state_slots, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        } else {
            inkling2_attn_decode_tc_splitk_kernel<false, 1, 2><<<g_sk, 64, 0, stream>>>(
                q, rel_bias, k_cache, v_cache, nullptr, nullptr, block_tables, state_slots, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        }
    } else {
        if (is_local) {
            inkling2_attn_decode_tc_splitk_kernel<true, 2, 2><<<g_sk, 128, 0, stream>>>(
                q, rel_bias, k_cache, v_cache, k_cur_fp8, v_cur_fp8, block_tables, state_slots, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        } else {
            inkling2_attn_decode_tc_splitk_kernel<false, 2, 2><<<g_sk, 128, 0, stream>>>(
                q, rel_bias, k_cache, v_cache, nullptr, nullptr, block_tables, state_slots, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        }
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
