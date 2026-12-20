#include "kernels/qwen4_vision.cuh"
#include "runtime/cuda_utils.cuh"

#include <cfloat>
#include <cmath>

namespace amperegen {

namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    return v;
}

// ============================================================================
// 1. Patch Embed Bias + 4-Tap Bilinear Pos Embed Add
//    Grid: (N), Block: 256
// ============================================================================
__global__ void qwen4_vision_add_bias_pos_embed_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ patch_bias,
    const __nv_bfloat16* __restrict__ pos_embed,
    const int32_t* __restrict__ interp_indices,
    const float* __restrict__ interp_weights,
    int N,
    int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int i0 = interp_indices[(size_t)n * 4 + 0];
    int i1 = interp_indices[(size_t)n * 4 + 1];
    int i2 = interp_indices[(size_t)n * 4 + 2];
    int i3 = interp_indices[(size_t)n * 4 + 3];
    float w0 = interp_weights[(size_t)n * 4 + 0];
    float w1 = interp_weights[(size_t)n * 4 + 1];
    float w2 = interp_weights[(size_t)n * 4 + 2];
    float w3 = interp_weights[(size_t)n * 4 + 3];

    __nv_bfloat16* row = x + (size_t)n * D;
    const __nv_bfloat16* p0 = pos_embed + (size_t)i0 * D;
    const __nv_bfloat16* p1 = pos_embed + (size_t)i1 * D;
    const __nv_bfloat16* p2 = pos_embed + (size_t)i2 * D;
    const __nv_bfloat16* p3 = pos_embed + (size_t)i3 * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        // Match PyTorch: patch_out = bf16(gemm + bias), pe = bf16(sum(w_k * pe_k)), out = bf16(patch_out + pe)
        float pv = patch_bias
            ? __bfloat162float(__float2bfloat16(__bfloat162float(row[d]) + __bfloat162float(patch_bias[d])))
            : __bfloat162float(row[d]);
        float pe = w0 * __bfloat162float(p0[d]) +
                   w1 * __bfloat162float(p1[d]) +
                   w2 * __bfloat162float(p2[d]) +
                   w3 * __bfloat162float(p3[d]);
        pe = __bfloat162float(__float2bfloat16(pe));
        row[d] = __float2bfloat16(pv + pe);
    }
}

// ============================================================================
// 2. Exact 2-Pass LayerNorm(D, eps=1e-6) with weight and bias
//    Grid: (N), Block: 256 (supports arbitrary D; fast SMEM path for D <= 2048)
// ============================================================================
__global__ void qwen4_vision_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D,
    float eps
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const __nv_bfloat16* src = x + (size_t)n * D;
    __nv_bfloat16* dst = out + (size_t)n * D;

    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    // Pass 1: mean
    float local_sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        local_sum += __bfloat162float(src[d]);
    }
    float ws = warp_sum_f(local_sum);
    if (lane == 0) s_red[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) s_mean = v / (float)D;
    }
    __syncthreads();

    // Pass 2: variance
    float mean = s_mean;
    float local_var = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float diff = __bfloat162float(src[d]) - mean;
        local_var += diff * diff;
    }
    float wv = warp_sum_f(local_var);
    if (lane == 0) s_red[wid] = wv;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
        if (lane == 0) s_inv_std = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    for (int d = tid; d < D; d += 256) {
        float xn = (__bfloat162float(src[d]) - mean) * inv_std;
        float y = xn * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        dst[d] = __float2bfloat16(y);
    }
}

// ============================================================================
// 3. QKV Bias + Split [N, 3, H, D] -> Q, K, V [N, H, D] + 2D Axial Vision RoPE
//    Grid: (num_heads, N), Block: 128 (threads 0..head_dim-1 active)
// ============================================================================
__global__ void qwen4_vision_qkv_bias_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const int32_t* __restrict__ rot_pos_ids,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N,
    int num_heads,
    int head_dim,
    float rope_theta
) {
    int h = blockIdx.x;
    int n = blockIdx.y;
    int d = threadIdx.x;
    if (h >= num_heads || n >= N) return;

    const int HD = num_heads * head_dim;
    const int half = head_dim >> 1;      // 36 for head_dim=72
    const int quarter = head_dim >> 2;   // 18 for head_dim=72

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];

    if (d < half) {
        int h_pos = rot_pos_ids[(size_t)n * 2 + 0];
        int w_pos = rot_pos_ids[(size_t)n * 2 + 1];
        int axis_pos = (d < quarter) ? h_pos : w_pos;
        int freq_idx = (d < quarter) ? d : (d - quarter);
        // inv_freq[i] = 1.0 / (theta ** (2*i / spatial_dim)), where spatial_dim = half = head_dim / 2
        float inv_freq = 1.0f / powf(rope_theta, (float)(2 * freq_idx) / (float)half);
        float angle = (float)axis_pos * inv_freq;
        s_cos[d] = cosf(angle);
        s_sin[d] = sinf(angle);
    }

    if (d < head_dim) {
        const size_t row_off = (size_t)n * (3 * HD);
        const int col_q = 0 * HD + h * head_dim + d;
        const int col_k = 1 * HD + h * head_dim + d;
        const int col_v = 2 * HD + h * head_dim + d;

        float qv = __bfloat162float(__float2bfloat16(__bfloat162float(qkv[row_off + col_q]) + __bfloat162float(qkv_bias[col_q])));
        float kv = __bfloat162float(__float2bfloat16(__bfloat162float(qkv[row_off + col_k]) + __bfloat162float(qkv_bias[col_k])));
        float vv = __bfloat162float(qkv[row_off + col_v]) + __bfloat162float(qkv_bias[col_v]);

        s_q[d] = qv;
        s_k[d] = kv;
        v_out[((size_t)n * num_heads + h) * head_dim + d] = __float2bfloat16(vv);
    }
    __syncthreads();

    if (d < head_dim) {
        int r = (d < half) ? d : (d - half);
        float c = s_cos[r];
        float s = s_sin[r];
        float q_rot, k_rot;
        if (d < half) {
            q_rot = s_q[d] * c - s_q[d + half] * s;
            k_rot = s_k[d] * c - s_k[d + half] * s;
        } else {
            q_rot = s_q[d] * c + s_q[d - half] * s;
            k_rot = s_k[d] * c + s_k[d - half] * s;
        }
        size_t out_off = ((size_t)n * num_heads + h) * head_dim + d;
        q_out[out_off] = __float2bfloat16(q_rot);
        k_out[out_off] = __float2bfloat16(k_rot);
    }
}

__device__ __forceinline__ uint32_t pack_bf16x2_vis(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_vis(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 4a. Bidirectional Variable-Length Tensor Core FlashAttention-2 (D <= 80, e.g. D=72)
//     BQ = 64 (4 warps x 16 queries), BK = 32, D_PAD = 80, O(N) memory, FP32 softmax.
//     Zero shuffles between QK^T and PV! Only ~11 KB SMEM -> high SM occupancy.
//     Grid: (ceil(N / 64), num_heads), Block: 128
// ============================================================================
template <int D_PAD>
__global__ void qwen4_vision_flash_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    int num_segs,
    __nv_bfloat16* __restrict__ out,
    int N,
    int num_heads,
    int head_dim,
    float scale
) {
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D_K16 = D_PAD / 16; // 5 for D=80, 6 for D=96
    constexpr int D_N8  = D_PAD / 8;  // 10 for D=80, 12 for D=96

    const int h = blockIdx.y;
    const int cta_q_base = blockIdx.x * BQ;
    if (h >= num_heads || cta_q_base >= N) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tid4 = lane & 3;  // 0..3

    const int w_q_base = cta_q_base + wid * 16;
    const int r0 = w_q_base + gid;
    const int r1 = w_q_base + gid + 8;

    // Resolve segment bounds [cta_bos, cta_eos) for CTA cooperative KV load,
    // plus exact per-row segment bounds [r0_bos, r0_eos), [r1_bos, r1_eos) for multi-image batches.
    auto find_seg = [&](int q_pos, int& bos, int& eos) {
        int qp = min(max(q_pos, 0), N - 1);
        int lo = 0, hi = num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid + 1] <= qp) lo = mid + 1;
            else hi = mid;
        }
        bos = cu_seqlens[lo];
        eos = cu_seqlens[lo + 1];
    };

    int cta_bos = 0, cta_eos = 0, tmp_b = 0, tmp_e = 0;
    find_seg(cta_q_base, cta_bos, tmp_e);
    find_seg(min(N - 1, cta_q_base + BQ - 1), tmp_b, cta_eos);

    int r0_bos = 0, r0_eos = 0, r1_bos = 0, r1_eos = 0;
    if (r0 < N) find_seg(r0, r0_bos, r0_eos);
    if (r1 < N) find_seg(r1, r1_bos, r1_eos);

    const size_t stride = (size_t)num_heads * head_dim;
    const size_t h_off = (size_t)h * head_dim;

    // Load Q warp tile [16, 80] directly into mma.sync A-fragments (zero-padded for d >= head_dim)
    auto load_q_pair = [&](int row, int col) -> uint32_t {
        if (row >= N || col >= head_dim) return 0u;
        const __nv_bfloat16* p = q + (size_t)row * stride + h_off + col;
        __nv_bfloat16 v0 = p[0];
        __nv_bfloat16 v1 = (col + 1 < head_dim) ? p[1] : __float2bfloat16(0.0f);
        __nv_bfloat162 h2(v0, v1);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };

    uint32_t q_frag[D_K16][4];
    #pragma unroll
    for (int kt = 0; kt < D_K16; ++kt) {
        int c0 = kt * 16 + tid4 * 2;
        int c1 = c0 + 8;
        q_frag[kt][0] = load_q_pair(r0, c0);
        q_frag[kt][1] = load_q_pair(r1, c0);
        q_frag[kt][2] = load_q_pair(r0, c1);
        q_frag[kt][3] = load_q_pair(r1, c1);
    }

    float acc[D_N8][4];
    #pragma unroll
    for (int dt = 0; dt < D_N8; ++dt) {
        acc[dt][0] = 0.0f; acc[dt][1] = 0.0f; acc[dt][2] = 0.0f; acc[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    // SMEM: s_k [32, 82] + s_vt [80, 34] BF16 (~10.7 KB total, padded to avoid bank conflicts)
    __shared__ __nv_bfloat16 s_k[BK][D_PAD + 2];
    __shared__ __nv_bfloat16 s_vt[D_PAD][BK + 2];

    for (int kv_start = cta_bos; kv_start < cta_eos; kv_start += BK) {
        const int tile_len = min(BK, cta_eos - kv_start);

        // Cooperative load of K [BK, D_PAD] and transposed V [D_PAD, BK]
        for (int idx = tid; idx < BK * D_PAD; idx += 128) {
            int ki = idx / D_PAD;
            int d = idx - ki * D_PAD;
            __nv_bfloat16 kv = __float2bfloat16(0.0f);
            __nv_bfloat16 vv = __float2bfloat16(0.0f);
            if (ki < tile_len && d < head_dim) {
                size_t g_off = (size_t)(kv_start + ki) * stride + h_off + d;
                kv = k[g_off];
                vv = v[g_off];
            }
            s_k[ki][d] = kv;
            s_vt[d][ki] = vv;
        }
        __syncthreads();

        // Skip MMA if neither row r0 nor r1 overlaps this KV tile
        bool r0_hit = (r0 < N) && (kv_start < r0_eos) && (kv_start + tile_len > r0_bos);
        bool r1_hit = (r1 < N) && (kv_start < r1_eos) && (kv_start + tile_len > r1_bos);
        if (__any_sync(0xFFFFFFFFu, r0_hit || r1_hit)) {
            // 1) S = Q @ K^T -> [16, 32] in S[4][4]
            float S[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
                int k_row = nt * 8 + gid;
                #pragma unroll
                for (int kt = 0; kt < D_K16; ++kt) {
                    int c0 = kt * 16 + tid4 * 2;
                    int c1 = c0 + 8;
                    __nv_bfloat162 bh0(s_k[k_row][c0], s_k[k_row][c0 + 1]);
                    __nv_bfloat162 bh1(s_k[k_row][c1], s_k[k_row][c1 + 1]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
                    mma_m16n8k16_bf16_vis(
                        S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                        b0, b1);
                }
            }

            // 2) Scale + exact segment masking + online softmax across 4-lane quad-groups
            float m0_tile = -FLT_MAX, m1_tile = -FLT_MAX;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kc0 = kv_start + nt * 8 + tid4 * 2;
                int kc1 = kc0 + 1;
                S[nt][0] = (r0_hit && kc0 >= r0_bos && kc0 < r0_eos) ? (S[nt][0] * scale) : -FLT_MAX;
                S[nt][1] = (r0_hit && kc1 >= r0_bos && kc1 < r0_eos) ? (S[nt][1] * scale) : -FLT_MAX;
                S[nt][2] = (r1_hit && kc0 >= r1_bos && kc0 < r1_eos) ? (S[nt][2] * scale) : -FLT_MAX;
                S[nt][3] = (r1_hit && kc1 >= r1_bos && kc1 < r1_eos) ? (S[nt][3] * scale) : -FLT_MAX;
                m0_tile = fmaxf(m0_tile, fmaxf(S[nt][0], S[nt][1]));
                m1_tile = fmaxf(m1_tile, fmaxf(S[nt][2], S[nt][3]));
            }
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 1));
            m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xFFFFFFFFu, m0_tile, 2));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 1));
            m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xFFFFFFFFu, m1_tile, 2));

            float m0_new = fmaxf(m0, m0_tile);
            float m1_new = fmaxf(m1, m1_tile);
            float alpha0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
            float alpha1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
            l0 *= alpha0;
            l1 *= alpha1;
            #pragma unroll
            for (int dt = 0; dt < D_N8; ++dt) {
                acc[dt][0] *= alpha0; acc[dt][1] *= alpha0;
                acc[dt][2] *= alpha1; acc[dt][3] *= alpha1;
            }

            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            float P[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                P[nt][0] = (S[nt][0] > -FLT_MAX * 0.5f) ? expf(S[nt][0] - m0_new) : 0.0f;
                P[nt][1] = (S[nt][1] > -FLT_MAX * 0.5f) ? expf(S[nt][1] - m0_new) : 0.0f;
                P[nt][2] = (S[nt][2] > -FLT_MAX * 0.5f) ? expf(S[nt][2] - m1_new) : 0.0f;
                P[nt][3] = (S[nt][3] > -FLT_MAX * 0.5f) ? expf(S[nt][3] - m1_new) : 0.0f;
                p_sum0 += P[nt][0] + P[nt][1];
                p_sum1 += P[nt][2] + P[nt][3];
            }
            p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
            l0 += p_sum0;
            l1 += p_sum1;
            m0 = m0_new;
            m1 = m1_new;

            // Pack P directly into two m16n8k16 A-fragments (zero shuffles!)
            uint32_t p_frag[2][4];
            p_frag[0][0] = pack_bf16x2_vis(P[0][0], P[0][1]);
            p_frag[0][1] = pack_bf16x2_vis(P[0][2], P[0][3]);
            p_frag[0][2] = pack_bf16x2_vis(P[1][0], P[1][1]);
            p_frag[0][3] = pack_bf16x2_vis(P[1][2], P[1][3]);
            p_frag[1][0] = pack_bf16x2_vis(P[2][0], P[2][1]);
            p_frag[1][1] = pack_bf16x2_vis(P[2][2], P[2][3]);
            p_frag[1][2] = pack_bf16x2_vis(P[3][0], P[3][1]);
            p_frag[1][3] = pack_bf16x2_vis(P[3][2], P[3][3]);

            // 3) O += P @ V -> [16, 80] via mma.sync
            #pragma unroll
            for (int dt = 0; dt < D_N8; ++dt) {
                int d_row = dt * 8 + gid;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int k0 = kt * 16 + tid4 * 2;
                    int k1 = k0 + 8;
                    __nv_bfloat162 bh0(s_vt[d_row][k0], s_vt[d_row][k0 + 1]);
                    __nv_bfloat162 bh1(s_vt[d_row][k1], s_vt[d_row][k1 + 1]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
                    mma_m16n8k16_bf16_vis(
                        acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                        p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                        b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 4) Normalize & store BF16 output
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < D_N8; ++dt) {
        int d0 = dt * 8 + tid4 * 2;
        int d1 = d0 + 1;
        if (r0 < N) {
            __nv_bfloat16* o0 = out + (size_t)r0 * stride + h_off;
            if (d0 < head_dim) o0[d0] = __float2bfloat16(acc[dt][0] * inv_l0);
            if (d1 < head_dim) o0[d1] = __float2bfloat16(acc[dt][1] * inv_l0);
        }
        if (r1 < N) {
            __nv_bfloat16* o1 = out + (size_t)r1 * stride + h_off;
            if (d0 < head_dim) o1[d0] = __float2bfloat16(acc[dt][2] * inv_l1);
            if (d1 < head_dim) o1[d1] = __float2bfloat16(acc[dt][3] * inv_l1);
        }
    }
}

// ============================================================================
// 4b. Fallback SIMT Bidirectional FlashAttention (for head_dim in 81..128)
// ============================================================================
template <int D_PAD>
__global__ void qwen4_vision_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    int num_segs,
    __nv_bfloat16* __restrict__ out,
    int N,
    int num_heads,
    int head_dim,
    float scale
) {
    constexpr int BQ = 4;
    constexpr int BK = 32;
    constexpr int ELEMS = D_PAD / 32; // 3 for D_PAD=96 (covers D=72), 4 for D_PAD=128

    int h = blockIdx.y;
    int q_base = blockIdx.x * BQ;
    if (h >= num_heads || q_base >= N) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;  // 0..31
    int q_idx = q_base + wid;
    bool q_valid = (q_idx < N);

    // Find segment [seg_bos, seg_eos) for this CTA's first query (and per-warp bounds if straddling)
    int seg_bos = 0;
    int seg_eos = N;
    int my_bos = 0;
    int my_eos = N;
    {
        // Binary search in cu_seqlens[0..num_segs]
        int lo = 0, hi = num_segs - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid + 1] <= q_base) lo = mid + 1;
            else hi = mid;
        }
        seg_bos = cu_seqlens[lo];
        seg_eos = cu_seqlens[lo + 1];

        int q_eff = q_valid ? q_idx : q_base;
        if (q_eff < seg_eos) {
            my_bos = seg_bos;
            my_eos = seg_eos;
        } else {
            // Rare case: non-multiple-of-4 segment boundary straddled by BQ=4 block
            int s2 = lo + 1;
            while (s2 + 1 < num_segs && cu_seqlens[s2 + 1] <= q_eff) ++s2;
            my_bos = cu_seqlens[s2];
            my_eos = cu_seqlens[s2 + 1];
        }
        // Ensure CTA iterates up to max end across all 4 warps
        int q_last = min(N - 1, q_base + BQ - 1);
        int s_end = lo;
        while (s_end + 1 < num_segs && cu_seqlens[s_end + 1] <= q_last) ++s_end;
        seg_eos = cu_seqlens[s_end + 1];
    }

    const size_t stride = (size_t)num_heads * head_dim;
    const size_t h_off = (size_t)h * head_dim;

    float q_reg[ELEMS];
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        int d = lane + e * 32;
        q_reg[e] = (q_valid && d < head_dim) ? __bfloat162float(q[(size_t)q_idx * stride + h_off + d]) : 0.0f;
        acc[e] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ __nv_bfloat16 s_k[BK][D_PAD];
    __shared__ __nv_bfloat16 s_v[BK][D_PAD];

    for (int kv_start = seg_bos; kv_start < seg_eos; kv_start += BK) {
        int tile_len = min(BK, seg_eos - kv_start);

        // Cooperative load of K and V tiles into SMEM (128 threads across BK * head_dim)
        int total_elems = tile_len * head_dim;
        for (int idx = tid; idx < total_elems; idx += 128) {
            int ki = idx / head_dim;
            int d = idx - ki * head_dim;
            size_t g_off = (size_t)(kv_start + ki) * stride + h_off + d;
            s_k[ki][d] = k[g_off];
            s_v[ki][d] = v[g_off];
        }
        __syncthreads();

        if (q_valid) {
            int k_lo = max(0, my_bos - kv_start);
            int k_hi = min(tile_len, my_eos - kv_start);

            // Compute tile scores + tile max across k_lo..k_hi-1
            float scores[BK];
            float m_tile = -FLT_MAX;
            for (int ki = k_lo; ki < k_hi; ++ki) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) {
                        dot += q_reg[e] * __bfloat162float(s_k[ki][d]);
                    }
                }
                dot = warp_sum_f(dot) * scale;
                scores[ki] = dot;
                if (dot > m_tile) m_tile = dot;
            }

            if (k_lo < k_hi) {
                float m_new = fmaxf(m_i, m_tile);
                float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
                l_i *= alpha;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) acc[e] *= alpha;

                float l_tile = 0.0f;
                for (int ki = k_lo; ki < k_hi; ++ki) {
                    float p = expf(scores[ki] - m_new);
                    l_tile += p;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        int d = lane + e * 32;
                        if (d < head_dim) {
                            acc[e] += p * __bfloat162float(s_v[ki][d]);
                        }
                    }
                }
                l_i += l_tile;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* o_ptr = out + (size_t)q_idx * stride + h_off;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) {
                o_ptr[d] = __float2bfloat16(acc[e] * inv_l);
            }
        }
    }
}

// ============================================================================
// 5. Fused Bias + Residual Add, Bias + GELU (tanh or erf), and Add Bias
// ============================================================================
__global__ void qwen4_vision_bias_residual_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)D);
    float xv = __bfloat162float(__float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[col])));
    residual[idx] = __float2bfloat16(__bfloat162float(residual[idx]) + xv);
}

template <bool TANH_APPROX>
__global__ void qwen4_vision_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)D);
    float v = bias
        ? __bfloat162float(__float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[col])))
        : __bfloat162float(x[idx]);
    float y;
    if constexpr (TANH_APPROX) {
        // PyTorch gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
        y = 0.5f * v * (1.0f + tanhf(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v)));
    } else {
        // PyTorch exact nn.GELU(): 0.5 * x * (1 + erf(x / sqrt(2)))
        constexpr float INV_SQRT2 = 0.70710678118654752440f;
        y = 0.5f * v * (1.0f + erff(v * INV_SQRT2));
    }
    x[idx] = __float2bfloat16(y);
}

__global__ void qwen4_vision_add_bias_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)D);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}

// ============================================================================
// 6. Scatter visual embeddings [K, H] repeated 4x into hc_hidden [total_T, 4*H]
//    Grid: (K), Block: 256
// ============================================================================
__global__ void qwen4_scatter_vision_embeds_hc_kernel(
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ tok_indices,
    __nv_bfloat16* __restrict__ hc_hidden,
    int K,
    int H
) {
    int k = blockIdx.x;
    if (k >= K) return;
    int tok = tok_indices[k];
    if (tok < 0) return;

    const __nv_bfloat16* src = vis_embeds + (size_t)k * H;
    __nv_bfloat16* dst = hc_hidden + (size_t)tok * (4 * H);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        dst[0 * H + d] = v;
        dst[1 * H + d] = v;
        dst[2 * H + d] = v;
        dst[3 * H + d] = v;
    }
}

} // namespace

void qwen4_vision_add_bias_pos_embed_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* patch_bias,
    const __nv_bfloat16* pos_embed,
    const int32_t* interp_indices,
    const float* interp_weights,
    int N,
    int hidden_size,
    cudaStream_t stream
) {
    if (N <= 0) return;
    qwen4_vision_add_bias_pos_embed_kernel<<<N, 256, 0, stream>>>(
        x, patch_bias, pos_embed, interp_indices, interp_weights, N, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_layernorm_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int N,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (N <= 0) return;
    qwen4_vision_layernorm_kernel<<<N, 256, 0, stream>>>(x, weight, bias, out, N, D, eps);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_qkv_bias_rope_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* qkv_bias,
    const int32_t* rot_pos_ids,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int N,
    int num_heads,
    int head_dim,
    float rope_theta,
    cudaStream_t stream
) {
    if (N <= 0) return;
    dim3 grid(num_heads, N);
    qwen4_vision_qkv_bias_rope_kernel<<<grid, 128, 0, stream>>>(
        qkv, qkv_bias, rot_pos_ids, q_out, k_out, v_out, N, num_heads, head_dim, rope_theta);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_flash_attn_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const int32_t* cu_seqlens,
    int num_segs,
    __nv_bfloat16* out,
    int N,
    int num_heads,
    int head_dim,
    cudaStream_t stream
) {
    if (N <= 0 || num_segs <= 0) return;
    float scale = 1.0f / sqrtf((float)head_dim);
    if (head_dim <= 80) {
        dim3 grid((N + 63) / 64, num_heads);
        qwen4_vision_flash_attn_tc_kernel<80><<<grid, 128, 0, stream>>>(
            q, k, v, cu_seqlens, num_segs, out, N, num_heads, head_dim, scale);
    } else if (head_dim <= 96) {
        dim3 grid((N + 63) / 64, num_heads);
        qwen4_vision_flash_attn_tc_kernel<96><<<grid, 128, 0, stream>>>(
            q, k, v, cu_seqlens, num_segs, out, N, num_heads, head_dim, scale);
    } else {
        dim3 grid((N + 3) / 4, num_heads);
        qwen4_vision_flash_attn_kernel<128><<<grid, 128, 0, stream>>>(
            q, k, v, cu_seqlens, num_segs, out, N, num_heads, head_dim, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_bias_residual_launch(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    cudaStream_t stream
) {
    if (N <= 0 || D <= 0) return;
    size_t total = (size_t)N * D;
    int grid = (int)((total + 255) / 256);
    qwen4_vision_bias_residual_kernel<<<grid, 256, 0, stream>>>(residual, x, bias, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_bias_gelu_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    bool tanh_approx,
    cudaStream_t stream
) {
    if (N <= 0 || D <= 0) return;
    size_t total = (size_t)N * D;
    int grid = (int)((total + 255) / 256);
    if (tanh_approx) {
        qwen4_vision_bias_gelu_kernel<true><<<grid, 256, 0, stream>>>(x, bias, N, D);
    } else {
        qwen4_vision_bias_gelu_kernel<false><<<grid, 256, 0, stream>>>(x, bias, N, D);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_vision_add_bias_launch(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N,
    int D,
    cudaStream_t stream
) {
    if (N <= 0 || D <= 0) return;
    size_t total = (size_t)N * D;
    int grid = (int)((total + 255) / 256);
    qwen4_vision_add_bias_kernel<<<grid, 256, 0, stream>>>(x, bias, N, D);
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_scatter_vision_embeds_hc_launch(
    const __nv_bfloat16* vis_embeds,
    const int32_t* tok_indices,
    __nv_bfloat16* hc_hidden,
    int K,
    int hidden_size,
    cudaStream_t stream
) {
    if (K <= 0) return;
    qwen4_scatter_vision_embeds_hc_kernel<<<K, 256, 0, stream>>>(
        vis_embeds, tok_indices, hc_hidden, K, hidden_size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace amperegen
