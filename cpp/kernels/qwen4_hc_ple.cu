#include "kernels/qwen4_kernels.cuh"
#include "runtime/cuda_utils.cuh"
#include <cmath>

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

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, s);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, s);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads(); // Ensure all warps finish reading smem[0] before next call reuses smem!
    return out;
}

// ============================================================================
// 1. Embed lookup repeated HC_COUNT=4 times into [T, 8192]
// Grid: (T), Block: 256 (each thread copies 1 uint4 = 8 BF16s across 4 streams)
// ============================================================================
__global__ void qwen4_embed_repeat_hc_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ hc_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 256 * 8 = 2048 BF16s exact!
    int tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= Qwen4Config::VOCAB_SIZE) tok = Qwen4Config::VOCAB_SIZE - 1;

    uint4 v = reinterpret_cast<const uint4*>(embed_table + (size_t)tok * Qwen4Config::HIDDEN_SIZE)[tid];
    uint4* dst = reinterpret_cast<uint4*>(hc_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        dst[c * 256 + tid] = v;
    }
}

// ============================================================================
// 2. Grouped GemmaRMSNorm (+1) in FP32
// Grid: (num_groups, T), Block: 256
// ============================================================================
__global__ void qwen4_group_rmsnorm_plus1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T,
    int total_dim,
    int group_size,
    float eps
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    int col_off = g * group_size;
    const __nv_bfloat16* x_ptr = x + (size_t)t * total_dim + col_off;
    const __nv_bfloat16* w_ptr = weight + col_off;
    __nv_bfloat16* o_ptr = out + (size_t)t * total_dim + col_off;

    int tid = threadIdx.x;
    int n8 = group_size >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_ptr);

    float ss = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        uint4 v = x4[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p[k]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }

    __shared__ float s_red[8];
    float total_ss = block_reduce_sum_256(ss, s_red);
    float inv_rms = rsqrtf(total_ss / (float)group_size + eps);

    const uint4* w4 = reinterpret_cast<const uint4*>(w_ptr);
    uint4* o4 = reinterpret_cast<uint4*>(o_ptr);
    for (int i = tid; i < n8; i += 256) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(
                xf.x * inv_rms * (1.0f + wf.x),
                xf.y * inv_rms * (1.0f + wf.y));
        }
        o4[i] = ov;
    }
}

// ============================================================================
// 3. HC Down SiLU + /4 scale (in-place on [T, 256])
// ============================================================================
__global__ void qwen4_hc_down_silu_scale_kernel(
    __nv_bfloat16* __restrict__ x,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float v = __bfloat162float(x[idx]) * (1.0f / (float)Qwen4Config::HC_COUNT);
    x[idx] = __float2bfloat16(silu_f(v));
}

// ============================================================================
// 4. HC Input Mix: mixed[t, d] = 0.25 * sum_{c=0..3} sigmoid(up[t,c,d]) * h_normed[t,c,d]
// Grid: (T), Block: 256 (each thread handles 1 uint4 = 8 dims!)
// ============================================================================
__global__ void qwen4_hc_mix_kernel(
    const __nv_bfloat16* __restrict__ h_normed,
    const __nv_bfloat16* __restrict__ up_logits,
    __nv_bfloat16* __restrict__ mixed_out,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    const uint4* h4 = reinterpret_cast<const uint4*>(h_normed + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    const uint4* u4 = reinterpret_cast<const uint4*>(up_logits + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        uint4 hv = h4[c * 256 + tid];
        uint4 uv = u4[c * 256 + tid];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            float2 uf = __bfloat1622float2(up[k]);
            acc[k * 2 + 0] = fmaf(sigmoid_f(uf.x), hf.x, acc[k * 2 + 0]);
            acc[k * 2 + 1] = fmaf(sigmoid_f(uf.y), hf.y, acc[k * 2 + 1]);
        }
    }

    constexpr float INV_HC = 1.0f / (float)Qwen4Config::HC_COUNT;
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        op[k] = __floats2bfloat162_rn(acc[k * 2 + 0] * INV_HC, acc[k * 2 + 1] * INV_HC);
    }
    reinterpret_cast<uint4*>(mixed_out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// 5. HC Residual Inject Add:
//    inj[c] = 2.0 * sigmoid(inj_logits[t, c] * 0.25)
//    h[t, c, d] += sub_out[t, d] * inj[c]
// Grid: (T), Block: 256
// ============================================================================
__global__ void qwen4_hc_inject_add_kernel(
    __nv_bfloat16* __restrict__ h_inout,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_inj[4];
    if (tid < 4) {
        float lg = __bfloat162float(inj_logits[(size_t)t * 4 + tid]) * 0.25f;
        s_inj[tid] = 2.0f * sigmoid_f(lg);
    }
    __syncthreads();

    uint4 sv = reinterpret_cast<const uint4*>(sub_out + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float sub_f[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(sp[k]);
        sub_f[k * 2 + 0] = f.x;
        sub_f[k * 2 + 1] = f.y;
    }

    uint4* h4 = reinterpret_cast<uint4*>(h_inout + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        float w = s_inj[c];
        uint4 hv = h4[c * 256 + tid];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            hp[k] = __floats2bfloat162_rn(
                fmaf(sub_f[k * 2 + 0], w, hf.x),
                fmaf(sub_f[k * 2 + 1], w, hf.y));
        }
        h4[c * 256 + tid] = hv;
    }
}

// ============================================================================
// 6. PLE N-Gram Gather (EOS-aware 2-gram + 3-gram hash -> 16x128 FP8 E4M3)
//    Works identically whether ngram_table is in GPU VRAM or zero-copy mapped host RAM!
//    16 half-warps (256 threads) per token -> each half-warp reads 1 contiguous 128B row!
// ============================================================================
__device__ __forceinline__ int64_t py_mod_i64(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

__device__ __forceinline__ void ple_gather_one_token(
    int32_t s0, int32_t s1, int32_t s2,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
    __nv_bfloat16* __restrict__ dst_row,
    int tid
) {
    int h = tid >> 4;      // 0..15
    int hlane = tid & 15;  // 0..15 -> 8 FP8 bytes = 1 uint2!

    int64_t m2 = ((int64_t)s0 * multipliers[0]) ^ ((int64_t)s1 * multipliers[1]);
    int64_t m = (h < 8) ? m2 : (m2 ^ ((int64_t)s2 * multipliers[2]));
    int64_t gid = py_mod_i64(m, head_vocab_sizes[h]) + head_offsets[h];

    const uint2* src_u2 = reinterpret_cast<const uint2*>(ngram_table + (size_t)gid * 128);
    uint2 raw = __ldg(src_u2 + hlane);

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    op[0] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.x) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.x >> 8) & 0xFFu) * scale);
    op[1] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.x >> 16) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.x >> 24) & 0xFFu) * scale);
    op[2] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.y) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.y >> 8) & 0xFFu) * scale);
    op[3] = __floats2bfloat162_rn(fp8_e4m3_to_f32((raw.y >> 16) & 0xFFu) * scale,
                                   fp8_e4m3_to_f32((raw.y >> 24) & 0xFFu) * scale);
    reinterpret_cast<uint4*>(dst_row + h * 128)[hlane] = out_u4;
}

// Prefill gather: Grid: (total_T), Block: 256. Reads ple_tok_hist read-only!
__global__ void qwen4_ple_ngram_gather_prefill_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ ple_tok_hist,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
    __nv_bfloat16* __restrict__ emb_out,
    int B,
    int total_T
) {
    int gtok = blockIdx.x;
    if (gtok >= total_T) return;

    // Locate sequence b (B is small <= 64)
    int b = 0;
    while (b + 1 < B && cu_seqlens[b + 1] <= gtok) ++b;
    int bos = cu_seqlens[b];
    int ti = gtok - bos;
    int slot = state_slots[b];

    int32_t prev0 = ple_tok_hist[slot * 2 + 0];
    int32_t prev1 = ple_tok_hist[slot * 2 + 1];

    int32_t s0 = token_ids[gtok];
    int32_t p1 = (ti >= 1) ? token_ids[gtok - 1] : prev1;
    int32_t p2 = (ti >= 2) ? token_ids[gtok - 2] : ((ti == 1) ? prev1 : prev0);

    constexpr int32_t EOS = Qwen4Config::EOS_TOKEN_0;
    int32_t s1 = p1;
    int32_t s2 = (p1 == EOS) ? EOS : p2;

    ple_gather_one_token(
        s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
        ngram_table, scale, emb_out + (size_t)gtok * Qwen4Config::PLE_EMBED_DIM, threadIdx.x);
}

// Separate race-free epilogue to update ple_tok_hist after prefill gather
__global__ void qwen4_ple_update_tok_hist_prefill_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ ple_tok_hist,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int len = eos - bos;
    if (len <= 0) return;
    int slot = state_slots[b];
    if (len == 1) {
        ple_tok_hist[slot * 2 + 0] = ple_tok_hist[slot * 2 + 1];
        ple_tok_hist[slot * 2 + 1] = token_ids[bos];
    } else {
        ple_tok_hist[slot * 2 + 0] = token_ids[eos - 2];
        ple_tok_hist[slot * 2 + 1] = token_ids[eos - 1];
    }
}

// Decode / Verify gather: 1 CTA per sequence b, loops qi = 0..q_len-1 (zero race!)
__global__ void qwen4_ple_ngram_gather_decode_verify_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ state_slots,
    int32_t* __restrict__ ple_tok_hist,
    int32_t* __restrict__ ple_tok_hist_inter,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocab_sizes,
    const uint8_t* __restrict__ ngram_table,
    float scale,
    __nv_bfloat16* __restrict__ emb_out,
    int B,
    int q_len,
    bool commit_inplace
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int slot = state_slots[b];

    int32_t prev0 = ple_tok_hist[slot * 2 + 0];
    int32_t prev1 = ple_tok_hist[slot * 2 + 1];
    constexpr int32_t EOS = Qwen4Config::EOS_TOKEN_0;

    for (int qi = 0; qi < q_len; ++qi) {
        int tok_idx = b * q_len + qi;
        int32_t s0 = token_ids[tok_idx];
        int32_t s1 = prev1;
        int32_t s2 = (prev1 == EOS) ? EOS : prev0;

        ple_gather_one_token(
            s0, s1, s2, multipliers, head_offsets, head_vocab_sizes,
            ngram_table, scale, emb_out + (size_t)tok_idx * Qwen4Config::PLE_EMBED_DIM, tid);

        prev0 = prev1;
        prev1 = s0;
        if (!commit_inplace && ple_tok_hist_inter != nullptr && tid == 0) {
            ple_tok_hist_inter[((size_t)b * q_len + qi) * 2 + 0] = prev0;
            ple_tok_hist_inter[((size_t)b * q_len + qi) * 2 + 1] = prev1;
        }
    }
    if (commit_inplace && tid == 0) {
        ple_tok_hist[slot * 2 + 0] = prev0;
        ple_tok_hist[slot * 2 + 1] = prev1;
    }
}

// ============================================================================
// 7. Fused PLE Key/Query GroupRMSNorm(+1) + Signed-Sqrt Gate + Val + NormConv
//    Grid: (4 [hc stream], T), Block: 256 (each thread owns 8 dims = 1 uint4!)
// ============================================================================
__global__ void qwen4_ple_gate_and_norm_kernel(
    const __nv_bfloat16* __restrict__ kv_proj,    // [T, 10240] = [key(8192) | val(2048)]
    const __nv_bfloat16* __restrict__ h_in,       // [T, 8192]
    const __nv_bfloat16* __restrict__ norm_key,   // [8192]
    const __nv_bfloat16* __restrict__ norm_query, // [8192]
    const __nv_bfloat16* __restrict__ norm_conv,  // [8192]
    __nv_bfloat16* __restrict__ gv_out,           // [T, 8192]
    __nv_bfloat16* __restrict__ gv_norm_out,      // [T, 8192]
    int T,
    float eps
) {
    int c = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 8 dims each = 2048 exact!

    int hc_off = c * Qwen4Config::HIDDEN_SIZE;
    const __nv_bfloat16* kv_row = kv_proj + (size_t)t * (Qwen4Config::HC_HIDDEN_SIZE + Qwen4Config::HIDDEN_SIZE);
    uint4 ku = reinterpret_cast<const uint4*>(kv_row + hc_off)[tid];
    uint4 qu = reinterpret_cast<const uint4*>(h_in + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid];
    uint4 nk_u = reinterpret_cast<const uint4*>(norm_key + hc_off)[tid];
    uint4 nq_u = reinterpret_cast<const uint4*>(norm_query + hc_off)[tid];

    float kf[8], qf[8], nkf[8], nqf[8];
    float ss_k = 0.0f, ss_q = 0.0f;
    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const __nv_bfloat162* nkp = reinterpret_cast<const __nv_bfloat162*>(&nk_u);
    const __nv_bfloat162* nqp = reinterpret_cast<const __nv_bfloat162*>(&nq_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fk = __bfloat1622float2(kp[i]);
        float2 fq = __bfloat1622float2(qp[i]);
        float2 fnk = __bfloat1622float2(nkp[i]);
        float2 fnq = __bfloat1622float2(nqp[i]);
        kf[i * 2 + 0] = fk.x; kf[i * 2 + 1] = fk.y;
        qf[i * 2 + 0] = fq.x; qf[i * 2 + 1] = fq.y;
        nkf[i * 2 + 0] = 1.0f + fnk.x; nkf[i * 2 + 1] = 1.0f + fnk.y;
        nqf[i * 2 + 0] = 1.0f + fnq.x; nqf[i * 2 + 1] = 1.0f + fnq.y;
        ss_k = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, ss_k));
        ss_q = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, ss_q));
    }

    __shared__ float s_red[8];
    float inv_k = rsqrtf(block_reduce_sum_256(ss_k, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);
    float inv_q = rsqrtf(block_reduce_sum_256(ss_q, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Round normalized key/query to BF16 to match modeling_qwen4_moe.py exactly
        float kn = __bfloat162float(__float2bfloat16(kf[i] * inv_k * nkf[i]));
        float qn = __bfloat162float(__float2bfloat16(qf[i] * inv_q * nqf[i]));
        dot = fmaf(kn, qn, dot);
    }
    float total_dot = block_reduce_sum_256(dot, s_red);

    constexpr float INV_SQRT_H = 0.02209708691207961f; // 2048^-0.5
    float g_raw = total_dot * INV_SQRT_H;
    float sign_g = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
    float g = sqrtf(fmaxf(fabsf(g_raw), 1e-6f)) * sign_g;
    float sig_g = sigmoid_f(g);

    // Compute gv = sigmoid(g) * val, write gv_out, and compute GroupRMSNorm(+1)(gv, norm_conv)!
    uint4 vu = reinterpret_cast<const uint4*>(kv_row + Qwen4Config::HC_HIDDEN_SIZE)[tid];
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float gvf[8];
    float ss_gv = 0.0f;
    uint4 gv_u;
    __nv_bfloat162* gvp = reinterpret_cast<__nv_bfloat162*>(&gv_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(vp[i]);
        __nv_bfloat162 h = __floats2bfloat162_rn(fv.x * sig_g, fv.y * sig_g);
        gvp[i] = h;
        float2 fh = __bfloat1622float2(h);
        gvf[i * 2 + 0] = fh.x;
        gvf[i * 2 + 1] = fh.y;
        ss_gv = fmaf(fh.x, fh.x, fmaf(fh.y, fh.y, ss_gv));
    }
    reinterpret_cast<uint4*>(gv_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = gv_u;

    float inv_gv = rsqrtf(block_reduce_sum_256(ss_gv, s_red) * (1.0f / (float)Qwen4Config::HIDDEN_SIZE) + eps);
    uint4 nc_u = reinterpret_cast<const uint4*>(norm_conv + hc_off)[tid];
    const __nv_bfloat162* ncp = reinterpret_cast<const __nv_bfloat162*>(&nc_u);
    uint4 gvn_u;
    __nv_bfloat162* gvnp = reinterpret_cast<__nv_bfloat162*>(&gvn_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fnc = __bfloat1622float2(ncp[i]);
        gvnp[i] = __floats2bfloat162_rn(
            gvf[i * 2 + 0] * inv_gv * (1.0f + fnc.x),
            gvf[i * 2 + 1] * inv_gv * (1.0f + fnc.y));
    }
    reinterpret_cast<uint4*>(gv_norm_out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE + hc_off)[tid] = gvn_u;
}

// ============================================================================
// 8. PLE Dilated Causal Conv1d (k=4, dilation=3 -> state_len=9) + SiLU + h += gv + out
//    State layout: ple_conv_state [num_slots, 9, 8192] BF16 (100% coalesced across channels!)
//    Grid: (8192 / 256 = 32, B), Block: 256
// ============================================================================
__global__ void qwen4_ple_dilated_conv_prefill_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ h_inout,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int bos = cu_seqlens[b];
    int eos = cu_seqlens[b + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        s[k] = __bfloat162float(st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c]);
    }

    for (int t = 0; t < T; ++t) {
        size_t off = (size_t)(bos + t) * Qwen4Config::HC_HIDDEN_SIZE + c;
        float x = __bfloat162float(gv_norm[off]);
        float y = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x)));
        float conv_act = silu_f(y);
        float h_val = __bfloat162float(h_inout[off]) + __bfloat162float(gv[off]) + conv_act;
        h_inout[off] = __float2bfloat16(h_val);

        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = s[k + 1];
        s[8] = x;
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = __float2bfloat16(s[k]);
    }
}

__global__ void qwen4_ple_dilated_conv_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ h_inout,
    int B,
    int q_len,
    bool commit_inplace
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int slot = state_slots[b];
    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        s[k] = __bfloat162float(st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c]);
    }

    for (int qi = 0; qi < q_len; ++qi) {
        size_t off = (size_t)(b * q_len + qi) * Qwen4Config::HC_HIDDEN_SIZE + c;
        float x = __bfloat162float(gv_norm[off]);
        float y = fmaf(w0, s[0], fmaf(w1, s[3], fmaf(w2, s[6], w3 * x)));
        float conv_act = silu_f(y);
        float h_val = __bfloat162float(h_inout[off]) + __bfloat162float(gv[off]) + conv_act;
        h_inout[off] = __float2bfloat16(h_val);

        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = s[k + 1];
        s[8] = x;
    }

    if (commit_inplace) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = __float2bfloat16(s[k]);
        }
    }
}

__global__ void qwen4_ple_commit_verify_kernel(
    int32_t* __restrict__ ple_tok_hist,
    const int32_t* __restrict__ ple_tok_hist_inter,
    __nv_bfloat16* __restrict__ ple_conv_state,
    const __nv_bfloat16* __restrict__ verify_gv_norm,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= Qwen4Config::HC_HIDDEN_SIZE) return;

    int cl = commit_lens[b];
    if (cl <= 0) return;
    if (cl > q_len) cl = q_len;
    int slot = state_slots[b];

    if (c == 0) {
        int step = cl - 1;
        ple_tok_hist[slot * 2 + 0] = ple_tok_hist_inter[((size_t)b * q_len + step) * 2 + 0];
        ple_tok_hist[slot * 2 + 1] = ple_tok_hist_inter[((size_t)b * q_len + step) * 2 + 1];
    }

    __nv_bfloat16* st_base = ple_conv_state + (size_t)slot * 9 * Qwen4Config::HC_HIDDEN_SIZE;
    __nv_bfloat16 old_s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) old_s[k] = st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c];

    // Shift left by cl and append verify_gv_norm[b, 0..cl-1, c]
    int keep = (cl < 9) ? (9 - cl) : 0;
    for (int k = 0; k < keep; ++k) {
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] = old_s[k + cl];
    }
    int src_start = (cl > 9) ? (cl - 9) : 0;
    for (int k = keep; k < 9; ++k) {
        int qi = src_start + (k - keep);
        st_base[(size_t)k * Qwen4Config::HC_HIDDEN_SIZE + c] =
            verify_gv_norm[(size_t)(b * q_len + qi) * Qwen4Config::HC_HIDDEN_SIZE + c];
    }
}

// ============================================================================
// 9. MTP Fusion & Gather Helpers
// ============================================================================
__global__ void qwen4_mtp_fuse_add_kernel(
    const __nv_bfloat16* __restrict__ e_proj, // [T, 2048]
    const __nv_bfloat16* __restrict__ h_proj, // [T * 4, 2048]
    __nv_bfloat16* __restrict__ out,          // [T, 8192]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..255 -> 8 dims each

    uint4 eu = reinterpret_cast<const uint4*>(e_proj + (size_t)t * Qwen4Config::HIDDEN_SIZE)[tid];
    const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&eu);
    float ef[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(ep[k]);
        ef[k * 2 + 0] = f.x;
        ef[k * 2 + 1] = f.y;
    }

    const uint4* h4 = reinterpret_cast<const uint4*>(h_proj + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)t * Qwen4Config::HC_HIDDEN_SIZE);
    #pragma unroll
    for (int c = 0; c < Qwen4Config::HC_COUNT; ++c) {
        uint4 hu = h4[c * 256 + tid];
        __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hu);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 hf = __bfloat1622float2(hp[k]);
            hp[k] = __floats2bfloat162_rn(ef[k * 2 + 0] + hf.x, ef[k * 2 + 1] + hf.y);
        }
        o4[c * 256 + tid] = hu;
    }
}

__global__ void qwen4_gather_last_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ last_indices,
    __nv_bfloat16* __restrict__ dst,
    int B,
    int D
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int idx = last_indices[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)idx * D);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)b * D);
    int n4 = D >> 3;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        d4[i] = s4[i];
    }
}

__global__ void qwen4_mtp_save_last_hc_verify_kernel(
    const __nv_bfloat16* __restrict__ hc_verify,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ commit_lens,
    __nv_bfloat16* __restrict__ last_hc_pool,
    int B,
    int q_len
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int cl = commit_lens[b];
    if (cl <= 0) cl = 1;
    if (cl > q_len) cl = q_len;
    int src_row = b * q_len + (cl - 1);
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(hc_verify + (size_t)src_row * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8; // 1024
    for (int i = threadIdx.x; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_load_last_hc_kernel(
    const __nv_bfloat16* __restrict__ last_hc_pool,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ dst,
    int B
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)b * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = threadIdx.x; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_propose_init_kernel(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ state_slots,
    const __nv_bfloat16* __restrict__ last_hc_pool,
    __nv_bfloat16* __restrict__ cur_hc,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ draft_positions,
    int32_t* __restrict__ out_candidates,
    int B,
    int block_size
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    if (tid == 0) {
        int a = anchor_ids[b];
        cur_tok[b] = a;
        out_candidates[b * block_size] = a;
    }
    if (tid < block_size) {
        draft_positions[b * block_size + tid] = prefix_lens[b] + tid;
    }
    int slot = state_slots[b];
    const uint4* s4 = reinterpret_cast<const uint4*>(last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(cur_hc + (size_t)b * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = tid; i < N4; i += blockDim.x) d4[i] = s4[i];
}

__global__ void qwen4_mtp_copy_tail_to_temp_kernel(
    const __nv_bfloat16* __restrict__ index_k_tail,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ temp_tail,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int slot = state_slots[b];
    constexpr int N4 = (3 * 128) / 8; // 48 uint4s
    const uint4* s4 = reinterpret_cast<const uint4*>(index_k_tail + (size_t)slot * 3 * 128);
    uint4* d4 = reinterpret_cast<uint4*>(temp_tail + (size_t)b * 3 * 128);
    if (threadIdx.x < N4) d4[threadIdx.x] = s4[threadIdx.x];
}

__global__ void qwen4_mtp_prep_step_meta_kernel(
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ mtp_positions,
    int32_t* __restrict__ mtp_seq_lens,
    int32_t* __restrict__ mtp_slot_mapping,
    int32_t* __restrict__ temp_slots,
    int B,
    int max_blocks_per_seq,
    int step
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int plen = prefix_lens[b];
    int pos = plen - 1 + step;
    if (pos < 0) pos = 0;
    mtp_positions[b] = pos;
    mtp_seq_lens[b] = pos + 1;
    int blk_idx = pos >> 4;
    int blk_off = pos & 15;
    int pblk = block_tables[(size_t)b * max_blocks_per_seq + blk_idx];
    mtp_slot_mapping[b] = pblk * 16 + blk_off;
    temp_slots[b] = b;
}

__global__ void qwen4_mtp_commit_greedy_step_kernel(
    const int32_t* __restrict__ next_tok,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ out_candidates,
    int step,
    int B,
    int block_size
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int tok = next_tok[b];
    cur_tok[b] = tok;
    out_candidates[b * block_size + step + 1] = tok;
}

__global__ void qwen4_mtp_sample_step_top16_kernel(
    const int32_t* __restrict__ step_topk_ids,
    const float* __restrict__ step_topk_vals,
    const float* __restrict__ temperatures,
    const uint8_t* __restrict__ greedy_mask,
    const float* __restrict__ uniforms,
    int32_t* __restrict__ all_topk_ids,
    float* __restrict__ all_q_rows,
    int32_t* __restrict__ cur_tok,
    int32_t* __restrict__ out_candidates,
    int step,
    int B,
    int block_size
) {
    int b = blockIdx.x;
    if (b >= B) return;
    if (threadIdx.x != 0) return;

    int num_draft = block_size - 1;
    const int32_t* ids = step_topk_ids + b * 16;
    const float* vals = step_topk_vals + b * 16;
    int32_t* dst_ids = all_topk_ids + ((size_t)b * num_draft + step) * 16;
    float* dst_q = all_q_rows + ((size_t)b * num_draft + step) * 16;

    bool is_greedy = (greedy_mask != nullptr && greedy_mask[b] != 0) ||
                     (temperatures == nullptr || temperatures[b] <= 1e-5f);
    if (is_greedy) {
        int chosen = ids[0];
        for (int k = 0; k < 16; ++k) {
            dst_ids[k] = ids[k];
            dst_q[k] = (k == 0) ? 1.0f : 0.0f;
        }
        cur_tok[b] = chosen;
        out_candidates[b * block_size + step + 1] = chosen;
        return;
    }

    float inv_t = 1.0f / temperatures[b];
    float mx = vals[0];
    float probs[16];
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        probs[k] = expf((vals[k] - mx) * inv_t);
        sum += probs[k];
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 16.0f);
    float u = uniforms[b * num_draft + step];
    float cdf = 0.0f;
    int chosen = ids[15];
    bool picked = false;
    for (int k = 0; k < 16; ++k) {
        float p = probs[k] * inv_s;
        dst_ids[k] = ids[k];
        dst_q[k] = p;
        cdf += p;
        if (!picked && u <= cdf) {
            chosen = ids[k];
            picked = true;
        }
    }
    cur_tok[b] = chosen;
    out_candidates[b * block_size + step + 1] = chosen;
}

__global__ void qwen4_mtp_prep_verify_commit_kernel(
    const int32_t* __restrict__ candidates,
    const __nv_bfloat16* __restrict__ hc_verify,
    const int32_t* __restrict__ prefix_lens_before,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ block_tables,
    int32_t* __restrict__ commit_tok_ids,
    __nv_bfloat16* __restrict__ commit_hc,
    int32_t* __restrict__ commit_positions,
    int32_t* __restrict__ commit_slot_mapping,
    int32_t* __restrict__ active_lens,
    int B,
    int block_size,
    int max_blocks_per_seq
) {
    int num_draft = block_size - 1;
    int b = blockIdx.y;
    int j = blockIdx.x; // 0 .. block_size - 2
    if (b >= B || j >= num_draft) return;

    int tid = threadIdx.x;
    int dst_idx = b * num_draft + j;
    if (tid == 0) {
        int cl = commit_lens[b];
        int al = (cl > 1) ? (cl - 1) : 0;
        if (al > num_draft) al = num_draft;
        if (j == 0) active_lens[b] = al;

        int pos = prefix_lens_before[b] + j;
        commit_tok_ids[dst_idx] = candidates[b * block_size + j + 1];
        commit_positions[dst_idx] = pos;
        if (j < al) {
            int pblk = block_tables[(size_t)b * max_blocks_per_seq + (pos >> 4)];
            commit_slot_mapping[dst_idx] = pblk * 16 + (pos & 15);
        } else {
            commit_slot_mapping[dst_idx] = -1;
        }
    }

    const uint4* s4 = reinterpret_cast<const uint4*>(hc_verify + (size_t)(b * block_size + j) * Qwen4Config::HC_HIDDEN_SIZE);
    uint4* d4 = reinterpret_cast<uint4*>(commit_hc + (size_t)dst_idx * Qwen4Config::HC_HIDDEN_SIZE);
    constexpr int N4 = Qwen4Config::HC_HIDDEN_SIZE / 8;
    for (int i = tid; i < N4; i += blockDim.x) d4[i] = s4[i];
}

// ============================================================================
// 10. Single-Launch State Slot Copy / Reset & KV Block Copy (Prefix Cache)
// ============================================================================
__global__ void qwen4_copy_state_slot_kernel(
    float* const* __restrict__ gdn_ssm_ptrs,          // [30], each [num_slots, 32, 128, 128] FP32
    __nv_bfloat16* const* __restrict__ gdn_conv_ptrs, // [30], each [num_slots, 8192, 3] BF16
    __nv_bfloat16* const* __restrict__ qsa_tail_ptrs, // [10], each [num_slots, 3, 128] BF16
    int32_t* __restrict__ ple_tok_hist,               // [num_slots, 2]
    __nv_bfloat16* __restrict__ ple_conv_state,       // [num_slots, 9, 8192] BF16
    int dst_slot,
    int src_slot
) {
    constexpr int CTAS_PER_GDN = 16;
    constexpr int GDN_CTAS = Qwen4Config::NUM_GDN_LAYERS * CTAS_PER_GDN; // 480
    constexpr size_t SSM_F4 = (size_t)Qwen4Config::GDN_V_HEADS * 128 * 128 * 4 / 16; // 131,072 float4s
    constexpr size_t CONV_F4 = (size_t)Qwen4Config::GDN_CONV_DIM * 3 * 2 / 16;       // 3,072 float4s
    constexpr size_t TAIL_F4 = (size_t)3 * 128 * 2 / 16;                             // 48 float4s
    constexpr size_t PLE_CONV_F4 = (size_t)9 * Qwen4Config::HC_HIDDEN_SIZE * 2 / 16; // 9,216 float4s

    int tid = threadIdx.x;
    if (blockIdx.x < GDN_CTAS) {
        int layer = blockIdx.x / CTAS_PER_GDN;
        int sub = blockIdx.x % CTAS_PER_GDN;
        float4* dst = reinterpret_cast<float4*>(gdn_ssm_ptrs[layer]) + (size_t)dst_slot * SSM_F4;
        const float4* src = reinterpret_cast<const float4*>(gdn_ssm_ptrs[layer]) + (size_t)src_slot * SSM_F4;
        size_t stride = (size_t)CTAS_PER_GDN * blockDim.x;
        for (size_t i = (size_t)sub * blockDim.x + tid; i < SSM_F4; i += stride) dst[i] = src[i];

        if (sub == 0) {
            float4* cd = reinterpret_cast<float4*>(gdn_conv_ptrs[layer]) + (size_t)dst_slot * CONV_F4;
            const float4* cs = reinterpret_cast<const float4*>(gdn_conv_ptrs[layer]) + (size_t)src_slot * CONV_F4;
            for (size_t i = tid; i < CONV_F4; i += blockDim.x) cd[i] = cs[i];
        }
    } else {
        // Extra CTA copies all 10 QSA index_k_tail + PLE tok_hist + PLE conv_state
        for (int ql = 0; ql < Qwen4Config::NUM_QSA_LAYERS; ++ql) {
            float4* td = reinterpret_cast<float4*>(qsa_tail_ptrs[ql]) + (size_t)dst_slot * TAIL_F4;
            const float4* ts = reinterpret_cast<const float4*>(qsa_tail_ptrs[ql]) + (size_t)src_slot * TAIL_F4;
            if ((size_t)tid < TAIL_F4) td[tid] = ts[tid];
        }
        if (tid < 2) {
            ple_tok_hist[dst_slot * 2 + tid] = ple_tok_hist[src_slot * 2 + tid];
        }
        float4* pd = reinterpret_cast<float4*>(ple_conv_state) + (size_t)dst_slot * PLE_CONV_F4;
        const float4* ps = reinterpret_cast<const float4*>(ple_conv_state) + (size_t)src_slot * PLE_CONV_F4;
        for (size_t i = tid; i < PLE_CONV_F4; i += blockDim.x) pd[i] = ps[i];
    }
}

__global__ void qwen4_reset_state_slot_kernel(
    float* const* __restrict__ gdn_ssm_ptrs,
    __nv_bfloat16* const* __restrict__ gdn_conv_ptrs,
    __nv_bfloat16* const* __restrict__ qsa_tail_ptrs,
    int32_t* __restrict__ ple_tok_hist,
    __nv_bfloat16* __restrict__ ple_conv_state,
    int slot
) {
    constexpr int CTAS_PER_GDN = 16;
    constexpr int GDN_CTAS = Qwen4Config::NUM_GDN_LAYERS * CTAS_PER_GDN;
    constexpr size_t SSM_F4 = (size_t)Qwen4Config::GDN_V_HEADS * 128 * 128 * 4 / 16;
    constexpr size_t CONV_F4 = (size_t)Qwen4Config::GDN_CONV_DIM * 3 * 2 / 16;
    constexpr size_t TAIL_F4 = (size_t)3 * 128 * 2 / 16;
    constexpr size_t PLE_CONV_F4 = (size_t)9 * Qwen4Config::HC_HIDDEN_SIZE * 2 / 16;

    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int tid = threadIdx.x;
    if (blockIdx.x < GDN_CTAS) {
        int layer = blockIdx.x / CTAS_PER_GDN;
        int sub = blockIdx.x % CTAS_PER_GDN;
        float4* dst = reinterpret_cast<float4*>(gdn_ssm_ptrs[layer]) + (size_t)slot * SSM_F4;
        size_t stride = (size_t)CTAS_PER_GDN * blockDim.x;
        for (size_t i = (size_t)sub * blockDim.x + tid; i < SSM_F4; i += stride) dst[i] = z;

        if (sub == 0) {
            float4* cd = reinterpret_cast<float4*>(gdn_conv_ptrs[layer]) + (size_t)slot * CONV_F4;
            for (size_t i = tid; i < CONV_F4; i += blockDim.x) cd[i] = z;
        }
    } else {
        for (int ql = 0; ql < Qwen4Config::NUM_QSA_LAYERS; ++ql) {
            float4* td = reinterpret_cast<float4*>(qsa_tail_ptrs[ql]) + (size_t)slot * TAIL_F4;
            if ((size_t)tid < TAIL_F4) td[tid] = z;
        }
        if (tid < 2) {
            ple_tok_hist[slot * 2 + tid] = Qwen4Config::EOS_TOKEN_0;
        }
        float4* pd = reinterpret_cast<float4*>(ple_conv_state) + (size_t)slot * PLE_CONV_F4;
        for (size_t i = tid; i < PLE_CONV_F4; i += blockDim.x) pd[i] = z;
    }
}

// Copies 1 KV block (16 tokens FP8 K + 16 tokens FP8 V + 4 groups BF16 index_k) across `num_layers`!
__global__ void qwen4_copy_kv_block_kernel(
    __nv_fp8_e4m3* const* __restrict__ k_ptrs,
    __nv_fp8_e4m3* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ idx_k_ptrs,
    int dst_block,
    int src_block
) {
    constexpr size_t KV_F4 = (size_t)Qwen4Config::KV_BLOCK_SIZE * Qwen4Config::ATTN_KV_HEADS * Qwen4Config::ATTN_HEAD_DIM / 16; // 512
    constexpr size_t IDX_F4 = (size_t)Qwen4Config::GROUPS_PER_KV_BLOCK * Qwen4Config::INDEX_HEAD_DIM * 2 / 16;                // 64
    int layer = blockIdx.x;
    int kind = blockIdx.y; // 0=K, 1=V, 2=index_k
    int tid = threadIdx.x;
    if (kind < 2) {
        __nv_fp8_e4m3* base = (kind == 0) ? k_ptrs[layer] : v_ptrs[layer];
        float4* dst = reinterpret_cast<float4*>(base) + (size_t)dst_block * KV_F4;
        const float4* src = reinterpret_cast<const float4*>(base) + (size_t)src_block * KV_F4;
        for (size_t i = tid; i < KV_F4; i += blockDim.x) dst[i] = src[i];
    } else if (idx_k_ptrs != nullptr) {
        __nv_bfloat16* base = idx_k_ptrs[layer];
        float4* dst = reinterpret_cast<float4*>(base) + (size_t)dst_block * IDX_F4;
        const float4* src = reinterpret_cast<const float4*>(base) + (size_t)src_block * IDX_F4;
        for (size_t i = tid; i < IDX_F4; i += blockDim.x) dst[i] = src[i];
    }
}

} // namespace

void qwen4_embed_repeat_hc_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* hc_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_embed_repeat_hc_kernel<<<T, 256, 0, stream>>>(token_ids, embed_table, hc_out, T);
}

void qwen4_group_rmsnorm_plus1_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int total_dim,
    int group_size,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int num_groups = total_dim / group_size;
    dim3 grid(num_groups, T);
    qwen4_group_rmsnorm_plus1_kernel<<<grid, 256, 0, stream>>>(x, weight, out, T, total_dim, group_size, eps);
}

void qwen4_hc_down_silu_scale_launch(
    __nv_bfloat16* x,
    int T,
    cudaStream_t stream
) {
    int total = T * Qwen4Config::HC_LOWRANK;
    if (total <= 0) return;
    qwen4_hc_down_silu_scale_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, total);
}

void qwen4_hc_mix_launch(
    const __nv_bfloat16* h_normed,
    const __nv_bfloat16* up_logits,
    __nv_bfloat16* mixed_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_hc_mix_kernel<<<T, 256, 0, stream>>>(h_normed, up_logits, mixed_out, T);
}

void qwen4_hc_inject_add_launch(
    __nv_bfloat16* h_inout,
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* inj_logits,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_hc_inject_add_kernel<<<T, 256, 0, stream>>>(h_inout, sub_out, inj_logits, T);
}

void qwen4_ple_ngram_gather_prefill_launch(
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* ngram_table,
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    qwen4_ple_ngram_gather_prefill_kernel<<<total_T, 256, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist,
        multipliers, head_offsets, head_vocab_sizes, ngram_table,
        ngram_weight_scale, emb_out, B, total_T);
    qwen4_ple_update_tok_hist_prefill_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        token_ids, cu_seqlens, state_slots, ple_tok_hist, B);
}

void qwen4_ple_ngram_gather_decode_verify_launch(
    const int32_t* token_ids,
    const int32_t* state_slots,
    int32_t* ple_tok_hist,
    int32_t* ple_tok_hist_inter,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* ngram_table,
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_ple_ngram_gather_decode_verify_kernel<<<B, 256, 0, stream>>>(
        token_ids, state_slots, ple_tok_hist, ple_tok_hist_inter,
        multipliers, head_offsets, head_vocab_sizes, ngram_table,
        ngram_weight_scale, emb_out, B, q_len, commit_inplace);
}

void qwen4_ple_gate_and_norm_launch(
    const __nv_bfloat16* kv_proj,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* norm_key,
    const __nv_bfloat16* norm_query,
    const __nv_bfloat16* norm_conv,
    __nv_bfloat16* gv_out,
    __nv_bfloat16* gv_norm_out,
    int T,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(Qwen4Config::HC_COUNT, T);
    qwen4_ple_gate_and_norm_kernel<<<grid, 256, 0, stream>>>(
        kv_proj, h_in, norm_key, norm_query, norm_conv, gv_out, gv_norm_out, T, eps);
}

void qwen4_ple_dilated_conv_prefill_launch(
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* ple_conv_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    __nv_bfloat16* h_inout,
    int B,
    int total_T,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_dilated_conv_prefill_kernel<<<grid, 256, 0, stream>>>(
        gv_norm, gv, conv_w, ple_conv_state, state_slots, cu_seqlens, h_inout, B);
}

void qwen4_ple_dilated_conv_decode_verify_launch(
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* ple_conv_state,
    const int32_t* state_slots,
    __nv_bfloat16* h_inout,
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_dilated_conv_decode_verify_kernel<<<grid, 256, 0, stream>>>(
        gv_norm, gv, conv_w, ple_conv_state, state_slots, h_inout, B, q_len, commit_inplace);
}

void qwen4_ple_commit_verify_launch(
    int32_t* ple_tok_hist,
    const int32_t* ple_tok_hist_inter,
    __nv_bfloat16* ple_conv_state,
    const __nv_bfloat16* verify_gv_norm,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid((Qwen4Config::HC_HIDDEN_SIZE + 255) / 256, B);
    qwen4_ple_commit_verify_kernel<<<grid, 256, 0, stream>>>(
        ple_tok_hist, ple_tok_hist_inter, ple_conv_state, verify_gv_norm,
        state_slots, commit_lens, B, q_len);
}

void qwen4_mtp_fuse_add_launch(
    const __nv_bfloat16* e_proj,
    const __nv_bfloat16* h_proj,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    qwen4_mtp_fuse_add_kernel<<<T, 256, 0, stream>>>(e_proj, h_proj, out, T);
}

void qwen4_gather_last_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* last_indices,
    __nv_bfloat16* dst,
    int B,
    int D,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_gather_last_rows_kernel<<<grid, 256, 0, stream>>>(src, last_indices, dst, B, D);
}

void qwen4_mtp_save_last_hc_verify_launch(
    const __nv_bfloat16* hc_verify,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    __nv_bfloat16* last_hc_pool,
    int B,
    int q_len,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_mtp_save_last_hc_verify_kernel<<<grid, 256, 0, stream>>>(
        hc_verify, state_slots, commit_lens, last_hc_pool, B, q_len);
}

void qwen4_mtp_load_last_hc_launch(
    const __nv_bfloat16* last_hc_pool,
    const int32_t* state_slots,
    __nv_bfloat16* dst,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(1, B);
    qwen4_mtp_load_last_hc_kernel<<<grid, 256, 0, stream>>>(last_hc_pool, state_slots, dst, B);
}

void qwen4_mtp_propose_init_launch(
    const int32_t* anchor_ids,
    const int32_t* prefix_lens,
    const int32_t* state_slots,
    const __nv_bfloat16* last_hc_pool,
    __nv_bfloat16* cur_hc,
    int32_t* cur_tok,
    int32_t* draft_positions,
    int32_t* out_candidates,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0 || block_size <= 0) return;
    qwen4_mtp_propose_init_kernel<<<B, 256, 0, stream>>>(
        anchor_ids, prefix_lens, state_slots, last_hc_pool, cur_hc,
        cur_tok, draft_positions, out_candidates, B, block_size);
}

void qwen4_mtp_copy_tail_to_temp_launch(
    const __nv_bfloat16* index_k_tail,
    const int32_t* state_slots,
    __nv_bfloat16* temp_tail,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_copy_tail_to_temp_kernel<<<B, 64, 0, stream>>>(index_k_tail, state_slots, temp_tail, B);
}

void qwen4_mtp_prep_step_meta_launch(
    const int32_t* prefix_lens,
    const int32_t* block_tables,
    int32_t* mtp_positions,
    int32_t* mtp_seq_lens,
    int32_t* mtp_slot_mapping,
    int32_t* temp_slots,
    int B,
    int max_blocks_per_seq,
    int step,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_prep_step_meta_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        prefix_lens, block_tables, mtp_positions, mtp_seq_lens, mtp_slot_mapping,
        temp_slots, B, max_blocks_per_seq, step);
}

void qwen4_mtp_commit_greedy_step_launch(
    const int32_t* next_tok,
    int32_t* cur_tok,
    int32_t* out_candidates,
    int step,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_commit_greedy_step_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        next_tok, cur_tok, out_candidates, step, B, block_size);
}

void qwen4_mtp_sample_step_top16_launch(
    const int32_t* step_topk_ids,
    const float* step_topk_vals,
    const float* temperatures,
    const uint8_t* greedy_mask,
    const float* uniforms,
    int32_t* all_topk_ids,
    float* all_q_rows,
    int32_t* cur_tok,
    int32_t* out_candidates,
    int step,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    qwen4_mtp_sample_step_top16_kernel<<<B, 32, 0, stream>>>(
        step_topk_ids, step_topk_vals, temperatures, greedy_mask, uniforms,
        all_topk_ids, all_q_rows, cur_tok, out_candidates, step, B, block_size);
}

void qwen4_mtp_prep_verify_commit_launch(
    const int32_t* candidates,
    const __nv_bfloat16* hc_verify,
    const int32_t* prefix_lens_before,
    const int32_t* commit_lens,
    const int32_t* block_tables,
    int32_t* commit_tok_ids,
    __nv_bfloat16* commit_hc,
    int32_t* commit_positions,
    int32_t* commit_slot_mapping,
    int32_t* active_lens,
    int B,
    int block_size,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (B <= 0 || block_size <= 1) return;
    dim3 grid(block_size - 1, B);
    qwen4_mtp_prep_verify_commit_kernel<<<grid, 256, 0, stream>>>(
        candidates, hc_verify, prefix_lens_before, commit_lens, block_tables,
        commit_tok_ids, commit_hc, commit_positions, commit_slot_mapping, active_lens,
        B, block_size, max_blocks_per_seq);
}

void qwen4_copy_state_slot_launch(
    float* const* gdn_ssm_ptrs,
    __nv_bfloat16* const* gdn_conv_ptrs,
    __nv_bfloat16* const* qsa_tail_ptrs,
    int32_t* ple_tok_hist,
    __nv_bfloat16* ple_conv_state,
    int dst_slot,
    int src_slot,
    cudaStream_t stream
) {
    if (dst_slot == src_slot) return;
    int blocks = Qwen4Config::NUM_GDN_LAYERS * 16 + 1;
    qwen4_copy_state_slot_kernel<<<blocks, 256, 0, stream>>>(
        gdn_ssm_ptrs, gdn_conv_ptrs, qsa_tail_ptrs, ple_tok_hist, ple_conv_state, dst_slot, src_slot);
}

void qwen4_copy_kv_block_launch(
    __nv_fp8_e4m3* const* k_cache_ptrs,
    __nv_fp8_e4m3* const* v_cache_ptrs,
    __nv_bfloat16* const* idx_k_ptrs,
    int num_layers,
    int dst_block,
    int src_block,
    cudaStream_t stream
) {
    if (dst_block == src_block || num_layers <= 0) return;
    dim3 grid(num_layers, idx_k_ptrs ? 3 : 2);
    qwen4_copy_kv_block_kernel<<<grid, 256, 0, stream>>>(
        k_cache_ptrs, v_cache_ptrs, idx_k_ptrs, dst_block, src_block);
}

void qwen4_reset_state_slot_launch(
    float* const* gdn_ssm_ptrs,
    __nv_bfloat16* const* gdn_conv_ptrs,
    __nv_bfloat16* const* qsa_tail_ptrs,
    int32_t* ple_tok_hist,
    __nv_bfloat16* ple_conv_state,
    int slot,
    cudaStream_t stream
) {
    int blocks = Qwen4Config::NUM_GDN_LAYERS * 16 + 1;
    qwen4_reset_state_slot_kernel<<<blocks, 256, 0, stream>>>(
        gdn_ssm_ptrs, gdn_conv_ptrs, qsa_tail_ptrs, ple_tok_hist, ple_conv_state, slot);
}

} // namespace amperegen
