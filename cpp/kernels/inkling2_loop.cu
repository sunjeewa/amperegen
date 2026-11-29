#include "kernels/inkling2_kernels.cuh"
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warp) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < 8) ? smem_warp[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem_warp[8] = out;
    }
    __syncthreads();
    return smem_warp[8];
}

// Single-barrier reduction of K <= 6 values across 256 threads (cuts __syncthreads() by Kx!)
template <int K>
__device__ __forceinline__ void block_reduce_sum_256_multi(const float* in, float* out, float (*smem)[8]) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float v = warp_reduce_sum(in[k]);
        if (lane == 0) smem[k][wid] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float s = smem[k][0] + smem[k][1] + smem[k][2] + smem[k][3] +
                  smem[k][4] + smem[k][5] + smem[k][6] + smem[k][7];
        out[k] = s;
    }
    __syncthreads();
}

// ============================================================================
// Embed lookup + RMSNorm -> FP32 [T, 2304]
// ============================================================================
__global__ void inkling2_embed_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ out_fp32,
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = D / 256;
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int tok = token_ids[t];
    if (tok < 0 || tok >= Inkling2Config::VOCAB_SIZE) tok = 0;

    const __nv_bfloat16* row = embed_weight + (size_t)tok * D;
    float vals[EPT];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        float v = __bfloat162float(row[c]);
        vals[i] = v;
        sq += v * v;
    }
    __shared__ float sw[9];
    float mean_sq = block_reduce_sum_256(sq, sw) * (1.0f / (float)D);
    float inv_rms = rsqrtf(mean_sq + Inkling2Config::RMS_NORM_EPS);

    float* dst = out_fp32 + (size_t)t * D;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        // Match BF16 round of embed_norm output stored into initial partial
        __nv_bfloat16 bv = __float2bfloat16(vals[i] * inv_rms * __bfloat162float(norm_w[c]));
        dst[c] = __bfloat162float(bv);
    }
}

// ============================================================================
// RMSNorm: FP32 [T, D] -> BF16 [T, D]
// ============================================================================
__global__ void inkling2_rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const float* src = x + (size_t)t * D;
    __nv_bfloat16* dst = out + (size_t)t * D;

    float sq = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = src[c];
        sq += v * v;
    }
    __shared__ float sw[9];
    float inv_rms = rsqrtf(block_reduce_sum_256(sq, sw) / (float)D + Inkling2Config::RMS_NORM_EPS);

    for (int c = tid; c < D; c += 256) {
        dst[c] = __float2bfloat16(src[c] * inv_rms * __bfloat162float(weight[c]));
    }
}

// ============================================================================
// Fused Attention Residuals (normalize_values=True) over M <= 5 sources, R in {1, 3}
// ============================================================================
struct SourcePtrs5 {
    const float* p[5];
};
struct NormPtrs3 {
    const __nv_bfloat16* w[3];
};

template <int M, int R, bool HAS_ADDEND, bool HAS_REPLACE, bool FUSE_NORM>
__global__ void inkling2_attn_res_kernel(
    SourcePtrs5 srcs,
    const __nv_bfloat16* __restrict__ last_addend,
    const __nv_bfloat16* __restrict__ last_replace,
    const float* __restrict__ scaled_q, // [R, 2304]
    float* __restrict__ out_fp32,       // [R, T, 2304]
    NormPtrs3 norm_w,
    __nv_bfloat16* __restrict__ out_bf16, // [R, T, 2304]
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = D / 256;
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    // Load queries into registers (R * 9 floats)
    float qv[R][EPT];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float* qr = scaled_q + (size_t)r * D;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            qv[r][i] = qr[tid + i * 256];
        }
    }

    // Load all M sources into registers (M * 9 floats <= 45 floats!) -> single DRAM read!
    float xv[M][EPT];
    float inv_rms[M];
    float scores[R][M];
    __shared__ float sw_multi[R + 1][8];

    #pragma unroll
    for (int s = 0; s < M; ++s) {
        float red_in[R + 1];
        #pragma unroll
        for (int k = 0; k < R + 1; ++k) red_in[k] = 0.0f;

        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            int c = tid + i * 256;
            size_t off = (size_t)t * D + c;
            float v;
            if constexpr (HAS_REPLACE) {
                if (s == M - 1) v = __bfloat162float(last_replace[off]);
                else v = srcs.p[s][off];
            } else if constexpr (HAS_ADDEND) {
                v = srcs.p[s][off];
                if (s == M - 1) v += __bfloat162float(last_addend[off]);
            } else {
                v = srcs.p[s][off];
            }
            xv[s][i] = v;
            red_in[0] += v * v;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                red_in[1 + r] += v * qv[r][i];
            }
        }
        float red_out[R + 1];
        block_reduce_sum_256_multi<R + 1>(red_in, red_out, sw_multi);
        float ir = rsqrtf(red_out[0] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
        inv_rms[s] = ir;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            scores[r][s] = red_out[1 + r] * ir;
        }
    }

    // Softmax over M sources for each query r, then compute weighted sum of normalized values
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float mx = scores[r][0];
        #pragma unroll
        for (int s = 1; s < M; ++s) mx = fmaxf(mx, scores[r][s]);
        float ex[M];
        float sum_e = 0.0f;
        #pragma unroll
        for (int s = 0; s < M; ++s) {
            ex[s] = expf(scores[r][s] - mx);
            sum_e += ex[s];
        }
        float inv_e = 1.0f / sum_e;
        float w_eff[M];
        #pragma unroll
        for (int s = 0; s < M; ++s) {
            // normalize_values = true -> value_s = x_s * inv_rms[s]
            w_eff[s] = (ex[s] * inv_e) * inv_rms[s];
        }

        float acc[EPT];
        float acc_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            float a = 0.0f;
            #pragma unroll
            for (int s = 0; s < M; ++s) {
                a += w_eff[s] * xv[s][i];
            }
            acc[i] = a;
            if constexpr (FUSE_NORM) acc_sq += a * a;
        }

        if constexpr (FUSE_NORM) {
            float out_sq_arr[1] = {acc_sq};
            float out_sq_res[1];
            block_reduce_sum_256_multi<1>(out_sq_arr, out_sq_res, sw_multi);
            float out_ir = rsqrtf(out_sq_res[0] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
            const __nv_bfloat16* nw = norm_w.w[r];
            __nv_bfloat16* dst = out_bf16 + ((size_t)r * T + t) * D;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                int c = tid + i * 256;
                dst[c] = __float2bfloat16(acc[i] * out_ir * __bfloat162float(nw[c]));
            }
        } else {
            float* dst = out_fp32 + ((size_t)r * T + t) * D;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                int c = tid + i * 256;
                dst[c] = acc[i];
            }
        }
    }
}

// ============================================================================
// Fused Cross-Pass Pre-Controller: AttnRes(dest) + AttnRes(bank) + CtrlNormConcat
// Collapses 3 launches -> 1 launch (saves 96 launches/step across 48 cross-pass calls!)
// ============================================================================
template <int M_DEST, int R_DEST, int NUM_M, bool HAS_ADDEND, bool HAS_REPLACE>
__global__ void inkling2_attn_res_bank_concat_kernel(
    SourcePtrs5 dest_srcs,
    const __nv_bfloat16* __restrict__ last_addend,
    const __nv_bfloat16* __restrict__ last_replace,
    const float* __restrict__ dest_q,     // [R_DEST, 2304]
    const float* __restrict__ bank0,      // [T, 2304]
    const float* __restrict__ bank1,      // [T, 2304]
    const float* __restrict__ bank_q,     // [NUM_M, 2304]
    float* __restrict__ dest_out_fp32,    // [R_DEST, T, 2304]
    float* __restrict__ msg_out_fp32,     // [NUM_M, T, 2304]
    __nv_bfloat16* __restrict__ ctrl_cat, // [NUM_M, T, 4608]
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = D / 256;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sw[6][8];

    // --- Part A: Dest AttnRes (M_DEST sources, R_DEST queries -> 1 or 3) ---
    float dest_vals[R_DEST][EPT];
    float dest_ir[R_DEST];
    {
        float xv[M_DEST][EPT];
        float inv_rms[M_DEST];
        float scores[R_DEST][M_DEST];
        #pragma unroll
        for (int s = 0; s < M_DEST; ++s) {
            float red_in[R_DEST + 1];
            #pragma unroll
            for (int k = 0; k < R_DEST + 1; ++k) red_in[k] = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                int c = tid + i * 256;
                size_t off = (size_t)t * D + c;
                float v;
                if constexpr (HAS_REPLACE) {
                    v = (s == M_DEST - 1) ? __bfloat162float(last_replace[off]) : dest_srcs.p[s][off];
                } else if constexpr (HAS_ADDEND) {
                    v = dest_srcs.p[s][off];
                    if (s == M_DEST - 1) v += __bfloat162float(last_addend[off]);
                } else {
                    v = dest_srcs.p[s][off];
                }
                xv[s][i] = v;
                red_in[0] += v * v;
                #pragma unroll
                for (int r = 0; r < R_DEST; ++r) {
                    red_in[1 + r] += v * dest_q[(size_t)r * D + c];
                }
            }
            float red_out[R_DEST + 1];
            block_reduce_sum_256_multi<R_DEST + 1>(red_in, red_out, sw);
            float ir = rsqrtf(red_out[0] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
            inv_rms[s] = ir;
            #pragma unroll
            for (int r = 0; r < R_DEST; ++r) scores[r][s] = red_out[1 + r] * ir;
        }

        float dsq[R_DEST];
        #pragma unroll
        for (int r = 0; r < R_DEST; ++r) {
            float mx = scores[r][0];
            #pragma unroll
            for (int s = 1; s < M_DEST; ++s) mx = fmaxf(mx, scores[r][s]);
            float ex[M_DEST];
            float sum_e = 0.0f;
            #pragma unroll
            for (int s = 0; s < M_DEST; ++s) { ex[s] = expf(scores[r][s] - mx); sum_e += ex[s]; }
            float inv_e = 1.0f / sum_e;
            float w_eff[M_DEST];
            #pragma unroll
            for (int s = 0; s < M_DEST; ++s) w_eff[s] = (ex[s] * inv_e) * inv_rms[s];

            float sq = 0.0f;
            float* dst = dest_out_fp32 + ((size_t)r * T + t) * D;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                float a = 0.0f;
                #pragma unroll
                for (int s = 0; s < M_DEST; ++s) a += w_eff[s] * xv[s][i];
                dest_vals[r][i] = a;
                dst[tid + i * 256] = a;
                sq += a * a;
            }
            dsq[r] = sq;
        }
        float dsq_out[R_DEST];
        block_reduce_sum_256_multi<R_DEST>(dsq, dsq_out, sw);
        #pragma unroll
        for (int r = 0; r < R_DEST; ++r) {
            dest_ir[r] = rsqrtf(dsq_out[r] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
        }
    }

    // --- Part B: Bank AttnRes (2 sources, NUM_M queries) + fused norm-concat write ---
    {
        float bv[2][EPT];
        float b_ir[2];
        float scores[NUM_M][2];
        const float* bptrs[2] = {bank0, bank1};
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            float red_in[NUM_M + 1];
            #pragma unroll
            for (int k = 0; k < NUM_M + 1; ++k) red_in[k] = 0.0f;
            const float* bp = bptrs[s] + (size_t)t * D;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                int c = tid + i * 256;
                float v = bp[c];
                bv[s][i] = v;
                red_in[0] += v * v;
                #pragma unroll
                for (int m = 0; m < NUM_M; ++m) {
                    red_in[1 + m] += v * bank_q[(size_t)m * D + c];
                }
            }
            float red_out[NUM_M + 1];
            block_reduce_sum_256_multi<NUM_M + 1>(red_in, red_out, sw);
            float ir = rsqrtf(red_out[0] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
            b_ir[s] = ir;
            #pragma unroll
            for (int m = 0; m < NUM_M; ++m) scores[m][s] = red_out[1 + m] * ir;
        }

        float msg_vals[NUM_M][EPT];
        float msq[NUM_M];
        #pragma unroll
        for (int m = 0; m < NUM_M; ++m) {
            float mx = fmaxf(scores[m][0], scores[m][1]);
            float e0 = expf(scores[m][0] - mx);
            float e1 = expf(scores[m][1] - mx);
            float inv_e = 1.0f / (e0 + e1);
            float w0 = (e0 * inv_e) * b_ir[0];
            float w1 = (e1 * inv_e) * b_ir[1];
            float sq = 0.0f;
            float* mdst = msg_out_fp32 + ((size_t)m * T + t) * D;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                float a = w0 * bv[0][i] + w1 * bv[1][i];
                msg_vals[m][i] = a;
                mdst[tid + i * 256] = a;
                sq += a * a;
            }
            msq[m] = sq;
        }
        float msq_out[NUM_M];
        block_reduce_sum_256_multi<NUM_M>(msq, msq_out, sw);
        #pragma unroll
        for (int m = 0; m < NUM_M; ++m) {
            float mir = rsqrtf(msq_out[m] * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
            int dr = (R_DEST == 1) ? 0 : m;
            float dir = dest_ir[dr];
            __nv_bfloat16* cat_dst = ctrl_cat + ((size_t)m * T + t) * (2 * D);
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                int c = tid + i * 256;
                cat_dst[c]     = __float2bfloat16(dest_vals[dr][i] * dir);
                cat_dst[D + c] = __float2bfloat16(msg_vals[m][i] * mir);
            }
        }
    }
}

// ============================================================================
// Cross-pass controller Step 1: norm(dest) || norm(msg) -> BF16 [num_m, T, 4608]
// ============================================================================
__global__ void inkling2_ctrl_norm_concat_kernel(
    const float* __restrict__ dest,
    int dest_stride_elems,
    const float* __restrict__ msg,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_m,
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = D / 256;
    int t = blockIdx.x;
    int m = blockIdx.y;
    if (t >= T || m >= num_m) return;
    int tid = threadIdx.x;

    const float* d_row = dest + (size_t)m * dest_stride_elems + (size_t)t * D;
    const float* m_row = msg + ((size_t)m * T + t) * D;

    float dv[EPT], mv[EPT];
    float dsq = 0.0f, msq = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dv[i] = d_row[c];
        mv[i] = m_row[c];
        dsq += dv[i] * dv[i];
        msq += mv[i] * mv[i];
    }
    __shared__ float sw[9];
    float d_ir = rsqrtf(block_reduce_sum_256(dsq, sw) * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
    float m_ir = rsqrtf(block_reduce_sum_256(msq, sw) * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);

    __nv_bfloat16* dst = out_bf16 + ((size_t)m * T + t) * (2 * D);
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2bfloat16(dv[i] * d_ir);
        dst[D + c] = __float2bfloat16(mv[i] * m_ir);
    }
}

// ============================================================================
// Cross-pass controller Step 2 (coalesced 8-lane quarter-warp per col, tiled over T!)
// Reads gain_w & forget_w [2304, 64] ONCE per <=16 tokens with 100% coalesced 128B loads!
// Stage 2a: Grid (144, num_m, ceil(T/16)), Block 128 (16 cols/CTA) -> mix in-place into msg!
// Stage 2b: 1 CTA per (t, m) applies RMSNorm -> out_bf16!
// ============================================================================
__global__ void inkling2_ctrl_mix_parallel_kernel(
    const __nv_bfloat16* __restrict__ h_rank,   // [num_m, T, 64]
    const __nv_bfloat16* __restrict__ gain_w,   // [num_m, 2304, 64]
    const __nv_bfloat16* __restrict__ forget_w, // [num_m, 2304, 64]
    const float* __restrict__ dest,
    int dest_stride_elems,
    float* __restrict__ msg_inout,              // [num_m, T, 2304] read msg, write mixed in-place!
    int num_m,
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 144 * 16
    constexpr int R = Inkling2Config::GATE_RANK;   // 64 = 8 * 8
    const int tid = threadIdx.x;
    const int qw = tid >> 3;    // 0..15 (16 output cols per CTA)
    const int qlane = tid & 7;  // 0..7  (8 lanes x 8 BF16s = 64 = 128B coalesced!)
    const int c = blockIdx.x * 16 + qw;
    const int m = blockIdx.y;
    const int t_base = blockIdx.z * 16;
    const int t_cnt = min(16, T - t_base);
    if (c >= D || m >= num_m || t_cnt <= 0) return;

    __shared__ __nv_bfloat16 sH[16][R];
    const int total_vec = t_cnt * 8; // 8 uint4s per token
    if (tid < total_vec) {
        int ti = tid >> 3;
        int k8 = (tid & 7) << 3;
        *reinterpret_cast<uint4*>(&sH[ti][k8]) =
            *reinterpret_cast<const uint4*>(&h_rank[((size_t)m * T + (t_base + ti)) * R + k8]);
    }
    __syncthreads();

    uint4 gv = __ldg(reinterpret_cast<const uint4*>(gain_w + ((size_t)m * D + c) * R) + qlane);
    uint4 fv = __ldg(reinterpret_cast<const uint4*>(forget_w + ((size_t)m * D + c) * R) + qlane);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fv);
    float2 gf[4], ff[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        gf[u] = __bfloat1622float2(g2[u]);
        ff[u] = __bfloat1622float2(f2[u]);
    }

    const int k_off = qlane * 8;
    for (int ti = 0; ti < t_cnt; ++ti) {
        uint4 hv = *reinterpret_cast<const uint4*>(&sH[ti][k_off]);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        float g_acc = 0.0f;
        float f_acc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 hf = __bfloat1622float2(h2[u]);
            g_acc = fmaf(gf[u].x, hf.x, fmaf(gf[u].y, hf.y, g_acc));
            f_acc = fmaf(ff[u].x, hf.x, fmaf(ff[u].y, hf.y, f_acc));
        }
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) {
            g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, s);
            f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, s);
        }
        if (qlane == 0) {
            int t = t_base + ti;
            float d_val = dest[(size_t)m * dest_stride_elems + (size_t)t * D + c];
            size_t m_idx = ((size_t)m * T + t) * D + c;
            float m_val = msg_inout[m_idx];
            msg_inout[m_idx] = (1.0f - tanhf(f_acc)) * d_val + tanhf(g_acc) * m_val;
        }
    }
}

__global__ void inkling2_ctrl_post_rmsnorm_kernel(
    const float* __restrict__ mixed, // [num_m, T, 2304]
    NormPtrs3 norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_m,
    int T
) {
    constexpr int D = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = D / 256;
    int t = blockIdx.x;
    int m = blockIdx.y;
    if (t >= T || m >= num_m) return;
    int tid = threadIdx.x;

    const float* src = mixed + ((size_t)m * T + t) * D;
    float vals[EPT];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        float v = src[c];
        vals[i] = v;
        sq += v * v;
    }
    __shared__ float sw[9];
    float ir = rsqrtf(block_reduce_sum_256(sq, sw) * (1.0f / (float)D) + Inkling2Config::RMS_NORM_EPS);
    const __nv_bfloat16* nw = norm_w.w[m];
    __nv_bfloat16* dst = out_bf16 + ((size_t)m * T + t) * D;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2bfloat16(vals[i] * ir * __bfloat162float(nw[c]));
    }
}

// ============================================================================
// Finalize layer residual in FP32
// ============================================================================
__global__ void inkling2_finalize_layer_kernel(
    float* __restrict__ partial,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ mlp_out,
    bool is_boundary,
    size_t total_elems
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float sum = __bfloat162float(attn_out[idx]) + __bfloat162float(mlp_out[idx]);
    if (is_boundary) {
        partial[idx] = sum;
    } else {
        partial[idx] += sum;
    }
}

__global__ void inkling2_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ indices,
    __nv_bfloat16* __restrict__ dst,
    int B,
    int D
) {
    int b = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || col >= D) return;
    int row = indices[b];
    dst[(size_t)b * D + col] = src[(size_t)row * D + col];
}

__global__ void inkling2_logit_softcap_kernel(
    const float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    size_t total_elems,
    float softcap,
    float inv_softcap
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float y = softcap * tanhf(in_f32[idx] * inv_softcap);
    if (out_bf16) out_bf16[idx] = __float2bfloat16(y);
    if (out_f32) out_f32[idx] = y;
}

template <int M, int R>
void dispatch_attn_res_mr(
    SourcePtrs5 srcs,
    const __nv_bfloat16* last_addend_bf16,
    const __nv_bfloat16* last_replace_bf16,
    const float* scaled_queries,
    float* out_fp32,
    NormPtrs3 norm_w,
    bool fuse_norm,
    __nv_bfloat16* out_bf16,
    int T,
    cudaStream_t stream
) {
    if (last_replace_bf16 != nullptr) {
        if (fuse_norm) {
            inkling2_attn_res_kernel<M, R, false, true, true><<<T, 256, 0, stream>>>(
                srcs, nullptr, last_replace_bf16, scaled_queries, nullptr, norm_w, out_bf16, T);
        } else {
            inkling2_attn_res_kernel<M, R, false, true, false><<<T, 256, 0, stream>>>(
                srcs, nullptr, last_replace_bf16, scaled_queries, out_fp32, norm_w, nullptr, T);
        }
    } else if (last_addend_bf16 != nullptr) {
        if (fuse_norm) {
            inkling2_attn_res_kernel<M, R, true, false, true><<<T, 256, 0, stream>>>(
                srcs, last_addend_bf16, nullptr, scaled_queries, nullptr, norm_w, out_bf16, T);
        } else {
            inkling2_attn_res_kernel<M, R, true, false, false><<<T, 256, 0, stream>>>(
                srcs, last_addend_bf16, nullptr, scaled_queries, out_fp32, norm_w, nullptr, T);
        }
    } else {
        if (fuse_norm) {
            inkling2_attn_res_kernel<M, R, false, false, true><<<T, 256, 0, stream>>>(
                srcs, nullptr, nullptr, scaled_queries, nullptr, norm_w, out_bf16, T);
        } else {
            inkling2_attn_res_kernel<M, R, false, false, false><<<T, 256, 0, stream>>>(
                srcs, nullptr, nullptr, scaled_queries, out_fp32, norm_w, nullptr, T);
        }
    }
}

} // namespace

void inkling2_embed_norm_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    const __nv_bfloat16* embed_norm_w,
    float* out_fp32,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    inkling2_embed_norm_kernel<<<T, 256, 0, stream>>>(token_ids, embed_weight, embed_norm_w, out_fp32, T);
}

void inkling2_rms_norm_f32_to_bf16_launch(
    const float* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int D,
    cudaStream_t stream
) {
    if (T <= 0) return;
    inkling2_rms_norm_f32_to_bf16_kernel<<<T, 256, 0, stream>>>(x, weight, out, T, D);
}

void inkling2_attn_res_launch(
    const float* const* h_sources,
    int M,
    const __nv_bfloat16* last_addend_bf16,
    const __nv_bfloat16* last_replace_bf16,
    const float* scaled_queries,
    int num_queries,
    float* out_fp32,
    const __nv_bfloat16* const* h_norm_w,
    __nv_bfloat16* out_bf16,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || M <= 0 || M > 5) return;
    SourcePtrs5 srcs{};
    for (int i = 0; i < M; ++i) srcs.p[i] = h_sources[i];
    NormPtrs3 nw{};
    bool fuse_norm = (h_norm_w != nullptr && out_bf16 != nullptr);
    if (fuse_norm) {
        for (int r = 0; r < num_queries; ++r) nw.w[r] = h_norm_w[r];
    }
    if (num_queries == 1) {
        switch (M) {
            case 1: dispatch_attn_res_mr<1, 1>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 2: dispatch_attn_res_mr<2, 1>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 3: dispatch_attn_res_mr<3, 1>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 4: dispatch_attn_res_mr<4, 1>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 5: dispatch_attn_res_mr<5, 1>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
        }
    } else if (num_queries == 3) {
        switch (M) {
            case 1: dispatch_attn_res_mr<1, 3>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 2: dispatch_attn_res_mr<2, 3>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 3: dispatch_attn_res_mr<3, 3>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 4: dispatch_attn_res_mr<4, 3>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
            case 5: dispatch_attn_res_mr<5, 3>(srcs, last_addend_bf16, last_replace_bf16, scaled_queries, out_fp32, nw, fuse_norm, out_bf16, T, stream); break;
        }
    }
}

void inkling2_ctrl_norm_concat_launch(
    const float* dest,
    int dest_stride_elems,
    const float* msg,
    __nv_bfloat16* out_bf16,
    int num_m,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || num_m <= 0) return;
    dim3 grid(T, num_m);
    inkling2_ctrl_norm_concat_kernel<<<grid, 256, 0, stream>>>(dest, dest_stride_elems, msg, out_bf16, num_m, T);
}

namespace {
template <int M_DEST, int R_DEST, int NUM_M>
void dispatch_bank_concat_m(
    SourcePtrs5 srcs,
    const __nv_bfloat16* addend,
    const __nv_bfloat16* replace,
    const float* dest_q,
    const float* bank0,
    const float* bank1,
    const float* bank_q,
    float* dest_out,
    float* msg_out,
    __nv_bfloat16* ctrl_cat,
    int T,
    cudaStream_t stream
) {
    if (replace != nullptr) {
        inkling2_attn_res_bank_concat_kernel<M_DEST, R_DEST, NUM_M, false, true><<<T, 256, 0, stream>>>(
            srcs, nullptr, replace, dest_q, bank0, bank1, bank_q, dest_out, msg_out, ctrl_cat, T);
    } else if (addend != nullptr) {
        inkling2_attn_res_bank_concat_kernel<M_DEST, R_DEST, NUM_M, true, false><<<T, 256, 0, stream>>>(
            srcs, addend, nullptr, dest_q, bank0, bank1, bank_q, dest_out, msg_out, ctrl_cat, T);
    } else {
        inkling2_attn_res_bank_concat_kernel<M_DEST, R_DEST, NUM_M, false, false><<<T, 256, 0, stream>>>(
            srcs, nullptr, nullptr, dest_q, bank0, bank1, bank_q, dest_out, msg_out, ctrl_cat, T);
    }
}
} // namespace

void inkling2_attn_res_bank_ctrl_concat_launch(
    const float* const* h_dest_sources,
    int M_dest,
    const __nv_bfloat16* last_addend_bf16,
    const __nv_bfloat16* last_replace_bf16,
    const float* dest_queries,
    int num_dest_queries,
    const float* bank0,
    const float* bank1,
    const float* bank_queries,
    int num_m,
    float* dest_out_fp32,
    float* msg_out_fp32,
    __nv_bfloat16* ctrl_cat_bf16,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || M_dest <= 0 || M_dest > 5) return;
    SourcePtrs5 srcs{};
    for (int i = 0; i < M_dest; ++i) srcs.p[i] = h_dest_sources[i];
    if (num_dest_queries == 1 && num_m == 1) {
        switch (M_dest) {
            case 2: dispatch_bank_concat_m<2, 1, 1>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 3: dispatch_bank_concat_m<3, 1, 1>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 4: dispatch_bank_concat_m<4, 1, 1>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 5: dispatch_bank_concat_m<5, 1, 1>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            default: dispatch_bank_concat_m<1, 1, 1>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
        }
    } else if (num_dest_queries == 1 && num_m == 3) {
        switch (M_dest) {
            case 2: dispatch_bank_concat_m<2, 1, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 3: dispatch_bank_concat_m<3, 1, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 4: dispatch_bank_concat_m<4, 1, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 5: dispatch_bank_concat_m<5, 1, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            default: dispatch_bank_concat_m<1, 1, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
        }
    } else if (num_dest_queries == 3 && num_m == 3) {
        switch (M_dest) {
            case 2: dispatch_bank_concat_m<2, 3, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 3: dispatch_bank_concat_m<3, 3, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 4: dispatch_bank_concat_m<4, 3, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            case 5: dispatch_bank_concat_m<5, 3, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
            default: dispatch_bank_concat_m<1, 3, 3>(srcs, last_addend_bf16, last_replace_bf16, dest_queries, bank0, bank1, bank_queries, dest_out_fp32, msg_out_fp32, ctrl_cat_bf16, T, stream); break;
        }
    }
}

void inkling2_ctrl_mix_norm_launch(
    const __nv_bfloat16* h_rank,
    const __nv_bfloat16* gain_w,
    const __nv_bfloat16* forget_w,
    const float* dest,
    int dest_stride_elems,
    const float* msg,
    const __nv_bfloat16* const* h_norm_w,
    __nv_bfloat16* out_bf16,
    int num_m,
    int T,
    cudaStream_t stream
) {
    if (T <= 0 || num_m <= 0) return;
    NormPtrs3 nw{};
    for (int m = 0; m < num_m; ++m) nw.w[m] = h_norm_w[m];
    // msg points to scratch buffer ws.loop_msg_tmp which is safe to overwrite in-place!
    float* msg_mut = const_cast<float*>(msg);
    dim3 g_mix((Inkling2Config::HIDDEN_SIZE + 15) / 16, num_m, (T + 15) / 16);
    inkling2_ctrl_mix_parallel_kernel<<<g_mix, 128, 0, stream>>>(
        h_rank, gain_w, forget_w, dest, dest_stride_elems, msg_mut, num_m, T);
    dim3 g_norm(T, num_m);
    inkling2_ctrl_post_rmsnorm_kernel<<<g_norm, 256, 0, stream>>>(
        msg_mut, nw, out_bf16, num_m, T);
}

void inkling2_finalize_layer_launch(
    float* partial,
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* mlp_out,
    bool is_boundary,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    size_t total = (size_t)T * Inkling2Config::HIDDEN_SIZE;
    int blocks = (int)((total + 255) / 256);
    inkling2_finalize_layer_kernel<<<blocks, 256, 0, stream>>>(partial, attn_out, mlp_out, is_boundary, total);
}

void inkling2_gather_rows_bf16_launch(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int B,
    int D,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid((D + 255) / 256, B);
    inkling2_gather_rows_bf16_kernel<<<grid, 256, 0, stream>>>(src, indices, dst, B, D);
}

void inkling2_logit_softcap_launch(
    const float* logits_f32,
    __nv_bfloat16* logits_bf16,
    float* logits_f32_out,
    int num_rows,
    int vocab_size,
    float softcap,
    cudaStream_t stream
) {
    if (num_rows <= 0) return;
    size_t total = (size_t)num_rows * vocab_size;
    int blocks = (int)((total + 255) / 256);
    inkling2_logit_softcap_kernel<<<blocks, 256, 0, stream>>>(
        logits_f32, logits_bf16, logits_f32_out, total, softcap, 1.0f / softcap);
}

// ============================================================================
// Fast sm_80 128-bit Vectorized BF16 GEMV (1 <= M <= 8, K % 256 == 0)
// C[M, N] = A[M, K] @ B[N, K]^T
// ============================================================================
namespace {

template <bool OUT_F32, int WARPS_PER_CTA>
__global__ void inkling2_bf16_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ A, // [1, K]
    const __nv_bfloat16* __restrict__ B, // [N, K]
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_f32,
    int N,
    int K
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3; // K / 8 uint4s (multiple of 32)

    extern __shared__ __nv_bfloat16 sA_dyn[];
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    uint4* sa4 = reinterpret_cast<uint4*>(sA_dyn);
    constexpr int THREADS = WARPS_PER_CTA * 32;
    for (int i = tid; i < k8; i += THREADS) {
        sa4[i] = a4[i];
    }
    __syncthreads();

    int n0 = (blockIdx.x * WARPS_PER_CTA + wid) * 2;
    int n1 = n0 + 1;
    if (n0 >= N) return;
    bool has_n1 = (n1 < N);

    const uint4* b0 = reinterpret_cast<const uint4*>(B + (size_t)n0 * K);
    const uint4* b1 = has_n1 ? reinterpret_cast<const uint4*>(B + (size_t)n1 * K) : b0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 av = sa4[i];
        uint4 bv0 = __ldg(b0 + i);
        uint4 bv1 = has_n1 ? __ldg(b1 + i) : bv0;

        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&bv0);
        const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&bv1);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 af = __bfloat1622float2(a2[u]);
            float2 f0 = __bfloat1622float2(w0[u]);
            acc0 = fmaf(af.x, f0.x, fmaf(af.y, f0.y, acc0));
            if (has_n1) {
                float2 f1 = __bfloat1622float2(w1[u]);
                acc1 = fmaf(af.x, f1.x, fmaf(af.y, f1.y, acc1));
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (has_n1) acc1 = warp_reduce_sum(acc1);

    if (lane == 0) {
        if constexpr (OUT_F32) {
            C_f32[n0] = acc0;
            if (has_n1) C_f32[n1] = acc1;
        } else {
            C_bf16[n0] = __float2bfloat16(acc0);
            if (has_n1) C_bf16[n1] = __float2bfloat16(acc1);
        }
    }
}

template <bool OUT_F32, int WARPS_PER_CTA, int M_VAL, bool USE_SMEM>
__global__ void inkling2_bf16_gemv_multi_kernel(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ B, // [N, K]
    __nv_bfloat16* __restrict__ C_bf16,
    float* __restrict__ C_f32,
    int N,
    int K
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int k8 = K >> 3;

    extern __shared__ __nv_bfloat16 sA_dyn[];
    const uint4* a4 = reinterpret_cast<const uint4*>(A);
    uint4* sa4 = reinterpret_cast<uint4*>(sA_dyn);
    if constexpr (USE_SMEM) {
        constexpr int THREADS = WARPS_PER_CTA * 32;
        int tot8 = M_VAL * k8;
        for (int i = tid; i < tot8; i += THREADS) {
            sa4[i] = a4[i];
        }
        __syncthreads();
    }

    int n = blockIdx.x * WARPS_PER_CTA + wid;
    if (n >= N) return;

    const uint4* b_row = reinterpret_cast<const uint4*>(B + (size_t)n * K);
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 bv = __ldg(b_row + i);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 wf[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wf[u] = __bfloat1622float2(w2[u]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 av = USE_SMEM ? sa4[m * k8 + i] : __ldg(a4 + (size_t)m * k8 + i);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = __bfloat1622float2(a2[u]);
                acc[m] = fmaf(af.x, wf[u].x, fmaf(af.y, wf[u].y, acc[m]));
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) C_f32[(size_t)m * N + n] = acc[m];
            else C_bf16[(size_t)m * N + n] = __float2bfloat16(acc[m]);
        }
    }
}

template <bool OUT_F32, int M_VAL>
void dispatch_bf16_gemv_m(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int N,
    int K,
    cudaStream_t stream
) {
    size_t smem = (size_t)M_VAL * K * sizeof(__nv_bfloat16);
    bool use_smem = (smem <= 40960);
    if (N <= 256) {
        int blocks = N;
        if (use_smem)
            inkling2_bf16_gemv_multi_kernel<OUT_F32, 1, M_VAL, true><<<blocks, 32, smem, stream>>>(A, B, C_bf16, C_f32, N, K);
        else
            inkling2_bf16_gemv_multi_kernel<OUT_F32, 1, M_VAL, false><<<blocks, 32, 0, stream>>>(A, B, C_bf16, C_f32, N, K);
    } else {
        int blocks = (N + 3) / 4;
        if (use_smem)
            inkling2_bf16_gemv_multi_kernel<OUT_F32, 4, M_VAL, true><<<blocks, 128, smem, stream>>>(A, B, C_bf16, C_f32, N, K);
        else
            inkling2_bf16_gemv_multi_kernel<OUT_F32, 4, M_VAL, false><<<blocks, 128, 0, stream>>>(A, B, C_bf16, C_f32, N, K);
    }
}

template <bool OUT_F32>
void dispatch_bf16_gemv_out(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M == 1) {
        size_t smem = (size_t)K * sizeof(__nv_bfloat16);
        if (N <= 256) {
            int blocks = (N + 1) / 2;
            inkling2_bf16_gemv_m1_kernel<OUT_F32, 1><<<blocks, 32, smem, stream>>>(A, B, C_bf16, C_f32, N, K);
        } else if (N <= 4096) {
            int blocks = (N + 3) / 4;
            inkling2_bf16_gemv_m1_kernel<OUT_F32, 2><<<blocks, 64, smem, stream>>>(A, B, C_bf16, C_f32, N, K);
        } else {
            int blocks = (N + 7) / 8;
            inkling2_bf16_gemv_m1_kernel<OUT_F32, 4><<<blocks, 128, smem, stream>>>(A, B, C_bf16, C_f32, N, K);
        }
        return;
    }
    switch (M) {
        case 2: dispatch_bf16_gemv_m<OUT_F32, 2>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 3: dispatch_bf16_gemv_m<OUT_F32, 3>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 4: dispatch_bf16_gemv_m<OUT_F32, 4>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 5: dispatch_bf16_gemv_m<OUT_F32, 5>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 6: dispatch_bf16_gemv_m<OUT_F32, 6>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 7: dispatch_bf16_gemv_m<OUT_F32, 7>(A, B, C_bf16, C_f32, N, K, stream); break;
        case 8: dispatch_bf16_gemv_m<OUT_F32, 8>(A, B, C_bf16, C_f32, N, K, stream); break;
        default: break;
    }
}

} // namespace

void inkling2_bf16_gemv_tn_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (C_f32 != nullptr) {
        dispatch_bf16_gemv_out<true>(A, B, nullptr, C_f32, M, N, K, stream);
    } else {
        dispatch_bf16_gemv_out<false>(A, B, C_bf16, nullptr, M, N, K, stream);
    }
}

namespace {

__global__ void inkling2_capture_aux_f32_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ aux,
    int tap_idx,
    int T
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= H || t >= T) return;
    aux[((size_t)t * Inkling2Config::MTP_NUM_TARGETS + tap_idx) * H + col] =
        __float2bfloat16(src[(size_t)t * H + col]);
}

__global__ void inkling2_capture_aux_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ aux,
    int tap_idx,
    int T
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col8 >= H / 8 || t >= T) return;
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)t * H);
    uint4* d4 = reinterpret_cast<uint4*>(aux + ((size_t)t * Inkling2Config::MTP_NUM_TARGETS + tap_idx) * H);
    d4[col8] = s4[col8];
}

} // namespace

void inkling2_capture_aux_f32_launch(
    const float* src_fp32,
    __nv_bfloat16* aux_hidden,
    int tap_idx,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid((Inkling2Config::HIDDEN_SIZE + 255) / 256, T);
    inkling2_capture_aux_f32_kernel<<<grid, 256, 0, stream>>>(src_fp32, aux_hidden, tap_idx, T);
}

void inkling2_capture_aux_bf16_launch(
    const __nv_bfloat16* src_bf16,
    __nv_bfloat16* aux_hidden,
    int tap_idx,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    constexpr int N8 = Inkling2Config::HIDDEN_SIZE / 8;
    dim3 grid((N8 + 255) / 256, T);
    inkling2_capture_aux_bf16_kernel<<<grid, 256, 0, stream>>>(src_bf16, aux_hidden, tap_idx, T);
}

} // namespace amperegen
