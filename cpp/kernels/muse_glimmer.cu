#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/blackwell_pdl.cuh"
#include "runtime/cuda_utils.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace amperegen {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int THREADS>
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[THREADS / 32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < (THREADS / 32)) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// XOR-swizzled 16-byte chunk offset inside [R][128] BF16 (16 chunks of 8 BF16s per row):
// Zero shared-memory bank conflicts for uint4 stores and ldmatrix.x4 / ldmatrix.x4.trans reads.
__device__ __forceinline__ int swz128(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
}

// ============================================================================
// 1. Weightless RMSNormed Embedding Lookup (MuseGlimmerTextNormedEmbedding)
// ============================================================================
__global__ void muse_normed_embed_lookup_kernel(
    const int32_t* __restrict__ token_ids,
    const uint4* __restrict__ embed_table,
    uint4* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int vocab_size,
    float eps
) {
    int t = blockIdx.x;
    if (t >= num_tokens) return;
    int tid = token_ids[t];
    if (tid < 0 || tid >= vocab_size) tid = 0;

    int vec_n = hidden_size >> 3;
    const uint4* src = embed_table + (size_t)tid * vec_n;
    uint4* dst = out + (size_t)t * vec_n;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 v = src[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p[k]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    float total_sq = block_reduce_sum<256>(sum_sq);
    float inv_rms = rsqrtf(total_sq / (float)hidden_size + eps);

    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 v = src[i];
        uint4 o;
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&v);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(sp[k]);
            op[k] = __floats2bfloat162_rn(f.x * inv_rms, f.y * inv_rms);
        }
        dst[i] = o;
    }
}

// ============================================================================
// 2. Generic RMSNorm (Centered 1+w or Plain w) for arbitrary hidden_size % 8 == 0
// ============================================================================
template <bool GEMMA_PLUS_ONE>
__global__ void muse_rmsnorm_kernel(
    const __nv_bfloat16* x,  // PDL producer-written: no __restrict__ (coherent loads after pdl_wait())
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    if (row >= num_tokens) return;
    int vec_n = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)row * hidden_size);
    const uint4* w_row = reinterpret_cast<const uint4*>(weight);
    uint4* o_row = reinterpret_cast<uint4*>(out + (size_t)row * hidden_size);

    pdl_wait();
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 xv = x_row[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            sum_sq += xf.x * xf.x + xf.y * xf.y;
        }
    }
    float inv_rms = rsqrtf(block_reduce_sum<256>(sum_sq) / (float)hidden_size + eps);

    pdl_trigger_secondary();
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 xv = x_row[i];
        uint4 wv = w_row[i];
        uint4 ov;
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            float2 wf = __bfloat1622float2(wp[k]);
            float w0 = GEMMA_PLUS_ONE ? (1.0f + wf.x) : wf.x;
            float w1 = GEMMA_PLUS_ONE ? (1.0f + wf.y) : wf.y;
            op[k] = __floats2bfloat162_rn(xf.x * inv_rms * w0, xf.y * inv_rms * w1);
        }
        o_row[i] = ov;
    }
}

// ============================================================================
// 3. Fused Post-Norm (Centered 1+w, post_eps) + BF16 Residual Add + Optional Next Pre-Norm
// ============================================================================
template <bool NEXT_PLUS_ONE>
__global__ void muse_post_norm_add_next_norm_kernel(
    const __nv_bfloat16* sub_out,  // PDL producer-written: no __restrict__ (coherent loads after pdl_wait())
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_out,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float next_eps
) {
    int row = blockIdx.x;
    if (row >= num_tokens) return;
    int vec_n = hidden_size >> 3;
    const uint4* s_row = reinterpret_cast<const uint4*>(sub_out + (size_t)row * hidden_size);
    uint4* r_row = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
    const uint4* pw_row = reinterpret_cast<const uint4*>(post_w);

    pdl_wait();
    // Pass 1: RMS of sub_out
    float sum_sq_post = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 sv = s_row[i];
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 sf = __bfloat1622float2(sp[k]);
            sum_sq_post += sf.x * sf.x + sf.y * sf.y;
        }
    }
    float inv_post = rsqrtf(block_reduce_sum<256>(sum_sq_post) / (float)hidden_size + post_eps);

    // Pass 2: centered post-norm (rounded to BF16) + residual add (rounded to BF16) + accumulate next RMS
    const bool do_next = (next_out != nullptr && next_w != nullptr);
    if (!do_next) pdl_trigger_secondary();
    float sum_sq_next = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 sv = s_row[i];
        uint4 pwv = pw_row[i];
        uint4 rv = r_row[i];
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&pwv);
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 sf = __bfloat1622float2(sp[k]);
            float2 pwf = __bfloat1622float2(pwp[k]);
            __nv_bfloat162 p_bf = __floats2bfloat162_rn(
                sf.x * inv_post * (1.0f + pwf.x),
                sf.y * inv_post * (1.0f + pwf.y));
            float2 pf = __bfloat1622float2(p_bf);
            float2 rf = __bfloat1622float2(rp[k]);
            __nv_bfloat162 r_new = __floats2bfloat162_rn(rf.x + pf.x, rf.y + pf.y);
            rp[k] = r_new;
            if (do_next) {
                float2 af = __bfloat1622float2(r_new);
                sum_sq_next += af.x * af.x + af.y * af.y;
            }
        }
        r_row[i] = rv;
    }

    if (!do_next) return;

    float inv_next = rsqrtf(block_reduce_sum<256>(sum_sq_next) / (float)hidden_size + next_eps);
    const uint4* nw_row = reinterpret_cast<const uint4*>(next_w);
    uint4* o_row = reinterpret_cast<uint4*>(next_out + (size_t)row * hidden_size);
    pdl_trigger_secondary();
    for (int i = threadIdx.x; i < vec_n; i += 256) {
        uint4 rv = r_row[i];
        uint4 nwv = nw_row[i];
        uint4 ov;
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 rf = __bfloat1622float2(rp[k]);
            float2 nwf = __bfloat1622float2(nwp[k]);
            float w0 = NEXT_PLUS_ONE ? (1.0f + nwf.x) : nwf.x;
            float w1 = NEXT_PLUS_ONE ? (1.0f + nwf.y) : nwf.y;
            op[k] = __floats2bfloat162_rn(rf.x * inv_next * w0, rf.y * inv_next * w1);
        }
        o_row[i] = ov;
    }
}

// ============================================================================
// 4. Generic Gather Rows & Final Logit Softcap
// ============================================================================
__global__ void muse_gather_rows_kernel(
    const uint4* __restrict__ src,
    const int32_t* __restrict__ indices,
    uint4* __restrict__ dst,
    int B,
    int vec_per_row
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int row = indices[b];
    const uint4* s = src + (size_t)row * vec_per_row;
    uint4* d = dst + (size_t)b * vec_per_row;
    for (int i = threadIdx.x; i < vec_per_row; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ void muse_logit_softcap_kernel(
    __nv_bfloat162* __restrict__ logits,
    size_t n2,
    float scale_over_cap,
    float softcap
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n2) return;
    float2 v = __bfloat1622float2(logits[idx]);
    float o0 = softcap * tanhf(v.x * scale_over_cap);
    float o1 = softcap * tanhf(v.y * scale_over_cap);
    logits[idx] = __floats2bfloat162_rn(o0, o1);
}

// ============================================================================
// 5. Fused QKV Prep + Weightless QK RMSNorm (* qk_scale on Q) + Optional NeoX RoPE (D=128)
//    + Global Paged BF16 KV Write OR Local SWA Temp/Ring-Buffer Write
// Grid: (T, num_q_heads + num_kv_heads), Block: 64 threads (pair (tid, tid+64) per thread!)
// ============================================================================
__global__ void muse_qkv_prep_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ global_k_cache,
    __nv_bfloat16* __restrict__ global_v_cache,
    __nv_bfloat16* __restrict__ swa_k_cache,
    __nv_bfloat16* __restrict__ swa_v_cache,
    __nv_bfloat16* __restrict__ k_tmp_out,
    __nv_bfloat16* __restrict__ v_tmp_out,
    int T,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    float qk_norm_eps,
    float qk_scale_factor,
    bool apply_rope,
    bool is_swa
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    if (t >= T) return;

    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;
    int qkvg_dim = 2 * q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkvg + (size_t)t * qkvg_dim;

    int d0 = tid;
    int d1 = tid + 64;
    int pos = positions[t];

    if (h < num_q_heads) {
        const __nv_bfloat16* q_src = row + h * 128;
        float v0 = __bfloat162float(q_src[d0]);
        float v1 = __bfloat162float(q_src[d1]);
        float sum_sq = block_reduce_sum<64>(v0 * v0 + v1 * v1);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + qk_norm_eps);

        // Match PyTorch: qk_norm(q).to(bf16) * qk_scale_factor -> bf16 before RoPE
        float n0 = __bfloat162float(__float2bfloat16(v0 * inv_rms)) * qk_scale_factor;
        float n1 = __bfloat162float(__float2bfloat16(v1 * inv_rms)) * qk_scale_factor;
        n0 = __bfloat162float(__float2bfloat16(n0));
        n1 = __bfloat162float(__float2bfloat16(n1));

        if (apply_rope) {
            float c = rope_cos[(size_t)pos * 64 + tid];
            float s = rope_sin[(size_t)pos * 64 + tid];
            float r0 = n0 * c - n1 * s;
            float r1 = n1 * c + n0 * s;
            n0 = r0;
            n1 = r1;
        }
        __nv_bfloat16* q_dst = q_out + ((size_t)t * num_q_heads + h) * 128;
        q_dst[d0] = __float2bfloat16(n0);
        q_dst[d1] = __float2bfloat16(n1);
    } else {
        int kvh = h - num_q_heads;
        const __nv_bfloat16* k_src = row + q_dim + kvh * 128;
        const __nv_bfloat16* v_src = row + q_dim + kv_dim + kvh * 128;

        float k0 = __bfloat162float(k_src[d0]);
        float k1 = __bfloat162float(k_src[d1]);
        float sum_sq = block_reduce_sum<64>(k0 * k0 + k1 * k1);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + qk_norm_eps);

        float kn0 = __bfloat162float(__float2bfloat16(k0 * inv_rms));
        float kn1 = __bfloat162float(__float2bfloat16(k1 * inv_rms));
        if (apply_rope) {
            float c = rope_cos[(size_t)pos * 64 + tid];
            float s = rope_sin[(size_t)pos * 64 + tid];
            float r0 = kn0 * c - kn1 * s;
            float r1 = kn1 * c + kn0 * s;
            kn0 = r0;
            kn1 = r1;
        }

        __nv_bfloat16 kb0 = __float2bfloat16(kn0);
        __nv_bfloat16 kb1 = __float2bfloat16(kn1);
        __nv_bfloat16 vb0 = v_src[d0];
        __nv_bfloat16 vb1 = v_src[d1];

        if (!is_swa) {
            int slot = slot_mapping[t];
            if (slot >= 0 && global_k_cache != nullptr) {
                size_t base = ((size_t)slot * num_kv_heads + kvh) * 128;
                global_k_cache[base + d0] = kb0;
                global_k_cache[base + d1] = kb1;
                global_v_cache[base + d0] = vb0;
                global_v_cache[base + d1] = vb1;
            }
        } else if (k_tmp_out != nullptr) {
            size_t base = ((size_t)t * num_kv_heads + kvh) * 128;
            k_tmp_out[base + d0] = kb0;
            k_tmp_out[base + d1] = kb1;
            v_tmp_out[base + d0] = vb0;
            v_tmp_out[base + d1] = vb1;
        } else if (swa_k_cache != nullptr && state_slots != nullptr) {
            int b = t / q_len;
            int sslot = state_slots[b];
            if (sslot >= 0) {
                int rpos = pos % sliding_window;
                size_t base = (((size_t)sslot * sliding_window + rpos) * num_kv_heads + kvh) * 128;
                swa_k_cache[base + d0] = kb0;
                swa_k_cache[base + d1] = kb1;
                swa_v_cache[base + d0] = vb0;
                swa_v_cache[base + d1] = vb1;
            }
        }
    }
}

// ============================================================================
// 6. Commit Prefill SWA Tail -> Per-Slot Ring Buffer
// Grid: (min(max_q_len, sliding_window), num_kv_heads, B), Block: 16 threads (16 uint4s = 128 BF16s)
// ============================================================================
__global__ void muse_swa_commit_prefill_kernel(
    const uint4* __restrict__ k_tmp,
    const uint4* __restrict__ v_tmp,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_slots,
    uint4* __restrict__ swa_k_cache,
    uint4* __restrict__ swa_v_cache,
    int B,
    int num_kv_heads,
    int sliding_window
) {
    int idx = blockIdx.x;
    int kvh = blockIdx.y;
    int b = blockIdx.z;
    int vec = threadIdx.x; // 0..15 (16 uint4s = 128 BF16s)
    if (b >= B) return;

    int sslot = state_slots[b];
    if (sslot < 0) return;
    int seq_start = cu_seqlens[b];
    int seq_end = cu_seqlens[b + 1];
    int len = seq_end - seq_start;
    int copy_len = min(len, sliding_window);
    if (idx >= copy_len) return;

    int tok = seq_end - copy_len + idx;
    int rpos = positions[tok] % sliding_window;
    size_t src_off = ((size_t)tok * num_kv_heads + kvh) * 16 + vec;
    size_t dst_off = (((size_t)sslot * sliding_window + rpos) * num_kv_heads + kvh) * 16 + vec;
    swa_k_cache[dst_off] = k_tmp[src_off];
    swa_v_cache[dst_off] = v_tmp[src_off];
}

// ============================================================================
// 7. BF16 Tensor Core FlashAttention-2 Prefill / Extend (BQ=64, BK=32, D=128)
//    Supports Global Paged BF16 KV AND Local SWA-2048 (ring buffer prefix + k_tmp chunk)
//    Fuses output gate `attn * sigmoid(gate_src)` in epilogue!
// Grid: (ceil(max_q_len / 64), num_q_heads, B), Block: 128 threads (4 warps, 32 KB SMEM)
// ============================================================================
template <bool IS_SWA>
__global__ void __launch_bounds__(128, 2)
muse_attn_prefill_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate_src,
    int gate_stride,
    const __nv_bfloat16* __restrict__ global_k,
    const __nv_bfloat16* __restrict__ global_v,
    const __nv_bfloat16* __restrict__ swa_k,
    const __nv_bfloat16* __restrict__ swa_v,
    const __nv_bfloat16* __restrict__ k_tmp,
    const __nv_bfloat16* __restrict__ v_tmp,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ state_slots,
    __nv_bfloat16* __restrict__ out,
    int B,
    int max_blocks_per_seq,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window
) {
    const int q_blk = blockIdx.x * 64;
    const int q_head = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B) return;

    const int q_start = cu_seqlens_q[b];
    const int q_end = cu_seqlens_q[b + 1];
    const int q_len = q_end - q_start;
    if (q_blk >= q_len) return;

    const int kv_len = kv_lens[b];
    const int prefix_len = kv_len - q_len;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;
    const int sslot = IS_SWA ? state_slots[b] : -1;
    const int32_t* bt = IS_SWA ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sQ[64][128];
    __shared__ __align__(16) __nv_bfloat16 sK[32][128];
    __shared__ __align__(16) __nv_bfloat16 sV[32][128];

    // Pre-scale Q by (1 / sqrt(128)) * log2(e) for single-cycle exp2f softmax
    constexpr float SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (q_blk + r < q_len) {
            int tok = q_start + q_blk + r;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok * num_q_heads + q_head) * 128 + c8);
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

    const int q_pos_min = prefix_len + q_blk;
    const int q_pos_max = prefix_len + min(q_len - 1, q_blk + 63);
    const int k_pos_min_blk = IS_SWA ? max(0, q_pos_min - (sliding_window - 1)) : 0;
    const int k_pos_max_blk = min(kv_len - 1, q_pos_max);

    const int tile_start = k_pos_min_blk >> 5;
    const int tile_end = (k_pos_max_blk >= k_pos_min_blk) ? ((k_pos_max_blk >> 5) + 1) : tile_start;

    const int r_lo = wid * 16 + g;
    const int r_hi = r_lo + 8;
    const int q_pos_lo = (q_blk + r_lo < q_len) ? (prefix_len + q_blk + r_lo) : -1;
    const int q_pos_hi = (q_blk + r_hi < q_len) ? (prefix_len + q_blk + r_hi) : -1;
    const int kmin_lo = IS_SWA ? max(0, q_pos_lo - (sliding_window - 1)) : 0;
    const int kmin_hi = IS_SWA ? max(0, q_pos_hi - (sliding_window - 1)) : 0;

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    const int ld_q_row = wid * 16 + (lane & 15);
    const int ld_q_half = (lane >> 4) & 1;
    const int ld_k_row = lane & 7;
    const int ld_k_half = (lane >> 3) & 1;
    const int ld_k_nt = lane >> 4;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int kv_start = tile * 32;
        const int valid_kv = min(32, kv_len - kv_start);

        // Cooperatively load sK[32][128] & sV[32][128] in BF16 (XOR-swizzled)
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int ch = idx & 15;
            int c8 = ch << 3;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (r < valid_kv) {
                int k_pos = kv_start + r;
                if constexpr (!IS_SWA) {
                    int pblk = bt[k_pos >> 4];
                    size_t off = (((size_t)pblk * 16 + (k_pos & 15)) * num_kv_heads + kv_head) * 128 + c8;
                    kv = __ldcg(reinterpret_cast<const uint4*>(global_k + off));
                    vv = __ldcg(reinterpret_cast<const uint4*>(global_v + off));
                } else {
                    if (k_pos < prefix_len) {
                        int rpos = k_pos % sliding_window;
                        size_t off = (((size_t)sslot * sliding_window + rpos) * num_kv_heads + kv_head) * 128 + c8;
                        kv = __ldcg(reinterpret_cast<const uint4*>(swa_k + off));
                        vv = __ldcg(reinterpret_cast<const uint4*>(swa_v + off));
                    } else {
                        int src_tok = q_start + (k_pos - prefix_len);
                        size_t off = ((size_t)src_tok * num_kv_heads + kv_head) * 128 + c8;
                        kv = __ldcg(reinterpret_cast<const uint4*>(k_tmp + off));
                        vv = __ldcg(reinterpret_cast<const uint4*>(v_tmp + off));
                    }
                }
            }
            *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch)]) = kv;
            *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch)]) = vv;
        }
        __syncthreads();

        // 1) S[16, 32] = sQ @ sK^T
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll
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

        // 2) Causal (+ SWA window) masking + online softmax
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        bool need_mask = (valid_kv < 32) || (kv_start + 31 > q_pos_lo) || (q_pos_hi < 0) ||
                         (IS_SWA && (kv_start < kmin_hi));
        if (need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t;
                int c1 = c0 + 1;
                int kp0 = kv_start + c0;
                int kp1 = kv_start + c1;
                if (c0 >= valid_kv || q_pos_lo < 0 || kp0 > q_pos_lo || (IS_SWA && kp0 < kmin_lo)) s0[nt] = -FLT_MAX;
                if (c1 >= valid_kv || q_pos_lo < 0 || kp1 > q_pos_lo || (IS_SWA && kp1 < kmin_lo)) s1[nt] = -FLT_MAX;
                if (c0 >= valid_kv || q_pos_hi < 0 || kp0 > q_pos_hi || (IS_SWA && kp0 < kmin_hi)) s2[nt] = -FLT_MAX;
                if (c1 >= valid_kv || q_pos_hi < 0 || kp1 > q_pos_hi || (IS_SWA && kp1 < kmin_hi)) s3[nt] = -FLT_MAX;
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O[16, 128] += P[16, 32] @ sV[32, 128]
        uint32_t pa0 = pack_bf16x2(p0[0], p1[0]), pa1 = pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = pack_bf16x2(p0[1], p1[1]), pa3 = pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = pack_bf16x2(p0[2], p1[2]), pb1 = pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = pack_bf16x2(p0[3], p1[3]), pb3 = pack_bf16x2(p2[3], p3[3]);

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

    // 4) Final normalize + fused sigmoid(gate) epilogue
    auto write_row = [&](int r, float l_v, bool is_hi) {
        if (q_blk + r >= q_len) return;
        int tok = q_start + q_blk + r;
        float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
        __nv_bfloat16* dst = out + ((size_t)tok * num_q_heads + q_head) * 128;
        const __nv_bfloat16* gptr = gate_src ? (gate_src + (size_t)tok * gate_stride + q_head * 128) : nullptr;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int d0 = nt * 8 + 2 * t;
            int d1 = d0 + 1;
            float v0 = (is_hi ? o_acc[nt][2] : o_acc[nt][0]) * inv_l;
            float v1 = (is_hi ? o_acc[nt][3] : o_acc[nt][1]) * inv_l;
            if (gptr) {
                v0 *= fast_sigmoid(__bfloat162float(gptr[d0]));
                v1 *= fast_sigmoid(__bfloat162float(gptr[d1]));
            }
            *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(v0, v1);
        }
    };
    write_row(r_lo, l_lo, false);
    write_row(r_hi, l_hi, true);
}

// ============================================================================
// 8. BF16 Tensor Core GQA-16x Packed Split-K FlashDecoding (D=128)
//    Stage 1: Grid (num_splits, q_len * num_kv_heads, B), Block 128 threads (4 warps = D_SPLITS=4)
//             Each CTA packs all gqa_ratio (<= 16) Q heads sharing (b, qi, kv_head) into ONE m16 TC tile!
//    Stage 2: Grid (B * q_len, num_q_heads), Block 128 threads (fuses sigmoid(gate)!)
// ============================================================================
template <bool IS_SWA>
__global__ void __launch_bounds__(128, 3)
muse_attn_decode_tc_splitk_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ global_k,
    const __nv_bfloat16* __restrict__ global_v,
    const __nv_bfloat16* __restrict__ swa_k,
    const __nv_bfloat16* __restrict__ swa_v,
    const __nv_bfloat16* __restrict__ swa_ver_k,
    const __nv_bfloat16* __restrict__ swa_ver_v,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ state_slots,
    float* __restrict__ splitk_out,
    float* __restrict__ splitk_lse,
    int B,
    int q_len,
    int max_blocks_per_seq,
    int num_splits,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    bool commit_inplace
) {
    const int split_id = blockIdx.x;
    const int qi = blockIdx.y / num_kv_heads;
    const int kv_head = blockIdx.y % num_kv_heads;
    const int b = blockIdx.z;
    if (b >= B) return;

    const int gqa_ratio = num_q_heads / num_kv_heads; // 16 for Muse-Glimmer
    const int tid = threadIdx.x;
    const int ds = tid >> 5;  // 0..3 (each warp handles 32 output dims = 4 n8 tiles)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int d_base = ds * 32;

    __shared__ __align__(16) __nv_bfloat16 sQ[16][128];
    __shared__ __align__(16) __nv_bfloat16 sK[32][128];
    __shared__ __align__(16) __nv_bfloat16 sV[32][128];

    constexpr float SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    const int tok_idx = b * q_len + qi;

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < gqa_ratio) {
            int q_head = kv_head * gqa_ratio + r;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok_idx * num_q_heads + q_head) * 128 + c8);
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

    const int seq_len = seq_lens[b];
    const int prefix_end = seq_len - q_len;
    const int q_pos = prefix_end + qi;
    const int k_min = IS_SWA ? max(0, q_pos - (sliding_window - 1)) : 0;
    const int n_valid_keys = max(0, q_pos - k_min + 1);
    const int total_tiles32 = (n_valid_keys + 31) / 32;
    const int tiles_per_split = (total_tiles32 + num_splits - 1) / num_splits;
    const int tile_start = split_id * tiles_per_split;
    const int tile_end = min(total_tiles32, tile_start + tiles_per_split);

    const int sslot = IS_SWA ? state_slots[b] : -1;
    const int32_t* bt = IS_SWA ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    const int ld_q_row = lane & 15;
    const int ld_q_half = (lane >> 4) & 1;
    const int ld_k_row = lane & 7;
    const int ld_k_half = (lane >> 3) & 1;
    const int ld_k_nt = lane >> 4;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int k_base = k_min + tile * 32;
        const int valid_kv = min(32, (q_pos + 1) - k_base);

        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int ch = idx & 15;
            int c8 = ch << 3;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (r < valid_kv) {
                int k_pos = k_base + r;
                if constexpr (!IS_SWA) {
                    int pblk = bt[k_pos >> 4];
                    size_t off = (((size_t)pblk * 16 + (k_pos & 15)) * num_kv_heads + kv_head) * 128 + c8;
                    kv = __ldcg(reinterpret_cast<const uint4*>(global_k + off));
                    vv = __ldcg(reinterpret_cast<const uint4*>(global_v + off));
                } else {
                    if (commit_inplace || k_pos < prefix_end || swa_ver_k == nullptr) {
                        int rpos = k_pos % sliding_window;
                        size_t off = (((size_t)sslot * sliding_window + rpos) * num_kv_heads + kv_head) * 128 + c8;
                        kv = __ldcg(reinterpret_cast<const uint4*>(swa_k + off));
                        vv = __ldcg(reinterpret_cast<const uint4*>(swa_v + off));
                    } else {
                        int ver_qi = k_pos - prefix_end;
                        size_t off = (((size_t)(b * q_len + ver_qi)) * num_kv_heads + kv_head) * 128 + c8;
                        kv = __ldcg(reinterpret_cast<const uint4*>(swa_ver_k + off));
                        vv = __ldcg(reinterpret_cast<const uint4*>(swa_ver_v + off));
                    }
                }
            }
            *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch)]) = kv;
            *reinterpret_cast<uint4*>(&sV[r][swz128(r, ch)]) = vv;
        }
        __syncthreads();

        // 1) S[16, 32] = sQ @ sK^T
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll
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

        // 2) Valid-range mask + online softmax
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        if (valid_kv < 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t;
                int c1 = c0 + 1;
                if (c0 >= valid_kv) { s0[nt] = -FLT_MAX; s2[nt] = -FLT_MAX; }
                if (c1 >= valid_kv) { s1[nt] = -FLT_MAX; s3[nt] = -FLT_MAX; }
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
            }
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xffffffffu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xffffffffu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O[16, 32] += P[16, 32] @ sV[32, d_base..d_base+31]
        uint32_t pa0 = pack_bf16x2(p0[0], p1[0]), pa1 = pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = pack_bf16x2(p0[1], p1[1]), pa3 = pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = pack_bf16x2(p0[2], p1[2]), pb1 = pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = pack_bf16x2(p0[3], p1[3]), pb3 = pack_bf16x2(p2[3], p3[3]);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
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

    auto store_row = [&](int r, float m_v, float l_v, bool is_hi) {
        if (r >= gqa_ratio) return;
        int q_head = kv_head * gqa_ratio + r;
        size_t base_h = (size_t)tok_idx * num_q_heads + q_head;
        size_t split_off = base_h * num_splits + split_id;
        if (ds == 0 && t == 0) {
            splitk_lse[split_off * 2 + 0] = m_v; // keep in base-2 log units for fast exp2f reduce!
            splitk_lse[split_off * 2 + 1] = l_v;
        }
        float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
        float* o_dst = splitk_out + split_off * 128;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d0 = d_base + nt * 8 + 2 * t;
            o_dst[d0 + 0] = (is_hi ? o_acc[nt][2] : o_acc[nt][0]) * inv_l;
            o_dst[d0 + 1] = (is_hi ? o_acc[nt][3] : o_acc[nt][1]) * inv_l;
        }
    };
    store_row(g, m_lo, l_lo, false);
    store_row(g + 8, m_hi, l_hi, true);
}

__global__ void muse_attn_decode_reduce_kernel(
    const float* __restrict__ splitk_out,
    const float* __restrict__ splitk_lse,
    const __nv_bfloat16* __restrict__ gate_src,
    int gate_stride,
    __nv_bfloat16* __restrict__ out,
    int num_q_heads,
    int num_splits
) {
    int tok = blockIdx.x;
    int q_head = blockIdx.y;
    int d = threadIdx.x; // 0..127

    size_t base_h = (size_t)tok * num_q_heads + q_head;
    const float* lse_base = splitk_lse + base_h * num_splits * 2;
    const float* out_base = splitk_out + base_h * num_splits * 128;

    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        float ms = lse_base[s * 2 + 0];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = lse_base[s * 2 + 0];
            float ls = lse_base[s * 2 + 1];
            if (ls > 0.0f) {
                float w = ls * exp2f(ms - m_max);
                l_tot += w;
                acc += w * out_base[(size_t)s * 128 + d];
            }
        }
    }

    float val = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    if (gate_src != nullptr) {
        float gv = __bfloat162float(gate_src[(size_t)tok * gate_stride + q_head * 128 + d]);
        val *= fast_sigmoid(gv);
    }
    out[base_h * 128 + d] = __float2bfloat16(val);
}

// ============================================================================
// 9. Single-Launch D2D Helpers (Prefix Cache & Future Spec Verify Commit)
// ============================================================================
__global__ void muse_copy_swa_slot_kernel(
    __nv_bfloat16* const* __restrict__ swa_k_ptrs,
    __nv_bfloat16* const* __restrict__ swa_v_ptrs,
    int num_local_layers,
    int dst_slot,
    int src_slot,
    size_t slot_vec8
) {
    int l = blockIdx.y;
    if (l >= num_local_layers) return;
    bool is_v = (blockIdx.z == 1);
    uint4* base = reinterpret_cast<uint4*>(is_v ? swa_v_ptrs[l] : swa_k_ptrs[l]);
    const uint4* src = base + (size_t)src_slot * slot_vec8;
    uint4* dst = base + (size_t)dst_slot * slot_vec8;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < slot_vec8;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void muse_copy_kv_block_kernel(
    __nv_bfloat16* const* __restrict__ global_k_ptrs,
    __nv_bfloat16* const* __restrict__ global_v_ptrs,
    int num_global_layers,
    int dst_block,
    int src_block,
    size_t blk_vec8
) {
    int l = blockIdx.x;
    bool is_v = (blockIdx.y == 1);
    if (l >= num_global_layers) return;
    uint4* base = reinterpret_cast<uint4*>(is_v ? global_v_ptrs[l] : global_k_ptrs[l]);
    const uint4* src = base + (size_t)src_block * blk_vec8;
    uint4* dst = base + (size_t)dst_block * blk_vec8;
    for (size_t i = threadIdx.x; i < blk_vec8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void muse_commit_swa_verify_kernel(
    __nv_bfloat16* const* __restrict__ swa_k_ptrs,
    __nv_bfloat16* const* __restrict__ swa_v_ptrs,
    const __nv_bfloat16* const* __restrict__ ver_k_ptrs,
    const __nv_bfloat16* const* __restrict__ ver_v_ptrs,
    int num_local_layers,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len,
    int sliding_window,
    int kv_vec8
) {
    int b = blockIdx.x;
    int l = blockIdx.y;
    if (b >= B || l >= num_local_layers) return;
    int sslot = state_slots[b];
    int clen = commit_lens[b];
    if (sslot < 0 || clen <= 0) return;

    uint4* dk = reinterpret_cast<uint4*>(swa_k_ptrs[l]);
    uint4* dv = reinterpret_cast<uint4*>(swa_v_ptrs[l]);
    const uint4* sk = reinterpret_cast<const uint4*>(ver_k_ptrs[l]);
    const uint4* sv = reinterpret_cast<const uint4*>(ver_v_ptrs[l]);

    for (int qi = 0; qi < clen; ++qi) {
        int tok = b * q_len + qi;
        int rpos = positions[tok] % sliding_window;
        size_t dst_off = ((size_t)sslot * sliding_window + rpos) * kv_vec8;
        size_t src_off = (size_t)tok * kv_vec8;
        for (int i = threadIdx.x; i < kv_vec8; i += blockDim.x) {
            dk[dst_off + i] = sk[src_off + i];
            dv[dst_off + i] = sv[src_off + i];
        }
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_muse_normed_embed_lookup(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int vocab_size,
    float eps,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    muse_normed_embed_lookup_kernel<<<num_tokens, 256, 0, stream>>>(
        token_ids,
        reinterpret_cast<const uint4*>(embed_table),
        reinterpret_cast<uint4*>(out),
        num_tokens, hidden_size, vocab_size, eps);
}

void launch_muse_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    bool gemma_plus_one,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    if (gemma_plus_one) {
        launch_kernel_pdl(muse_rmsnorm_kernel<true>, dim3(num_tokens), dim3(256), 0, stream,
            x, weight, out, num_tokens, hidden_size, eps);
    } else {
        launch_kernel_pdl(muse_rmsnorm_kernel<false>, dim3(num_tokens), dim3(256), 0, stream,
            x, weight, out, num_tokens, hidden_size, eps);
    }
}

void launch_muse_post_norm_add_next_norm(
    const __nv_bfloat16* sub_out,
    __nv_bfloat16* residual,
    const __nv_bfloat16* post_w,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_out,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float next_eps,
    bool next_gemma_plus_one,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    if (next_gemma_plus_one) {
        launch_kernel_pdl(muse_post_norm_add_next_norm_kernel<true>, dim3(num_tokens), dim3(256), 0, stream,
            sub_out, residual, post_w, next_w, next_out,
            num_tokens, hidden_size, post_eps, next_eps);
    } else {
        launch_kernel_pdl(muse_post_norm_add_next_norm_kernel<false>, dim3(num_tokens), dim3(256), 0, stream,
            sub_out, residual, post_w, next_w, next_out,
            num_tokens, hidden_size, post_eps, next_eps);
    }
}

void launch_muse_gather_rows(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int B,
    int hidden_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    muse_gather_rows_kernel<<<B, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src),
        indices,
        reinterpret_cast<uint4*>(dst),
        B, hidden_size >> 3);
}

void launch_muse_logit_softcap(
    __nv_bfloat16* logits,
    int num_rows,
    int vocab_size,
    float output_multiplier,
    float softcap,
    cudaStream_t stream
) {
    if (num_rows <= 0 || vocab_size <= 0 || softcap <= 0.0f) return;
    size_t n2 = ((size_t)num_rows * (size_t)vocab_size) >> 1;
    float scale_over_cap = output_multiplier / softcap;
    int blocks = (int)((n2 + 255) / 256);
    muse_logit_softcap_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat162*>(logits), n2, scale_over_cap, softcap);
}

void launch_muse_qkv_prep_and_kv_write(
    const __nv_bfloat16* qkvg,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* positions,
    const int32_t* slot_mapping,
    const int32_t* state_slots,
    __nv_bfloat16* q_out,
    __nv_bfloat16* global_k_cache,
    __nv_bfloat16* global_v_cache,
    __nv_bfloat16* swa_k_cache,
    __nv_bfloat16* swa_v_cache,
    __nv_bfloat16* k_tmp_out,
    __nv_bfloat16* v_tmp_out,
    int T,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    float qk_norm_eps,
    float qk_scale_factor,
    bool apply_rope,
    bool is_swa,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(T, num_q_heads + num_kv_heads);
    muse_qkv_prep_kv_write_kernel<<<grid, 64, 0, stream>>>(
        qkvg, rope_cos, rope_sin, positions, slot_mapping, state_slots,
        q_out, global_k_cache, global_v_cache, swa_k_cache, swa_v_cache,
        k_tmp_out, v_tmp_out,
        T, q_len, num_q_heads, num_kv_heads, sliding_window,
        qk_norm_eps, qk_scale_factor, apply_rope, is_swa);
}

void launch_muse_swa_commit_prefill(
    const __nv_bfloat16* k_tmp,
    const __nv_bfloat16* v_tmp,
    const int32_t* positions,
    const int32_t* cu_seqlens,
    const int32_t* state_slots,
    __nv_bfloat16* swa_k_cache,
    __nv_bfloat16* swa_v_cache,
    int B,
    int max_q_len,
    int num_kv_heads,
    int sliding_window,
    cudaStream_t stream
) {
    if (B <= 0 || max_q_len <= 0) return;
    int copy_blocks = std::min(max_q_len, sliding_window);
    dim3 grid(copy_blocks, num_kv_heads, B);
    muse_swa_commit_prefill_kernel<<<grid, 16, 0, stream>>>(
        reinterpret_cast<const uint4*>(k_tmp),
        reinterpret_cast<const uint4*>(v_tmp),
        positions, cu_seqlens, state_slots,
        reinterpret_cast<uint4*>(swa_k_cache),
        reinterpret_cast<uint4*>(swa_v_cache),
        B, num_kv_heads, sliding_window);
}

void launch_muse_attn_prefill_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate_src,
    int gate_stride,
    const __nv_bfloat16* global_k,
    const __nv_bfloat16* global_v,
    const __nv_bfloat16* swa_k,
    const __nv_bfloat16* swa_v,
    const __nv_bfloat16* k_tmp,
    const __nv_bfloat16* v_tmp,
    const int32_t* block_tables,
    const int32_t* cu_seqlens_q,
    const int32_t* kv_lens,
    const int32_t* state_slots,
    __nv_bfloat16* out,
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    bool is_swa,
    cudaStream_t stream
) {
    if (B <= 0 || max_q_len <= 0) return;
    dim3 grid((max_q_len + 63) / 64, num_q_heads, B);
    if (is_swa) {
        muse_attn_prefill_tc_bf16_kernel<true><<<grid, 128, 0, stream>>>(
            q, gate_src, gate_stride, global_k, global_v, swa_k, swa_v, k_tmp, v_tmp,
            block_tables, cu_seqlens_q, kv_lens, state_slots, out,
            B, max_blocks_per_seq, num_q_heads, num_kv_heads, sliding_window);
    } else {
        muse_attn_prefill_tc_bf16_kernel<false><<<grid, 128, 0, stream>>>(
            q, gate_src, gate_stride, global_k, global_v, swa_k, swa_v, k_tmp, v_tmp,
            block_tables, cu_seqlens_q, kv_lens, state_slots, out,
            B, max_blocks_per_seq, num_q_heads, num_kv_heads, sliding_window);
    }
}

void launch_muse_attn_decode_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate_src,
    int gate_stride,
    const __nv_bfloat16* global_k,
    const __nv_bfloat16* global_v,
    const __nv_bfloat16* swa_k,
    const __nv_bfloat16* swa_v,
    const __nv_bfloat16* swa_ver_k,
    const __nv_bfloat16* swa_ver_v,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    const int32_t* state_slots,
    __nv_bfloat16* out,
    float* splitk_out,
    float* splitk_lse,
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    bool is_swa,
    bool commit_inplace,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;
    int eff_len = is_swa ? std::min(std::max(1, max_seq_len_hint), sliding_window)
                         : std::max(1, max_seq_len_hint);
    int max_tiles = (eff_len + 31) / 32;
    int base_ctas = std::max(1, B * q_len * num_kv_heads);
    int num_splits = 1;
    if (max_tiles > 1) {
        int desired = std::max(1, 128 / base_ctas);
        num_splits = std::min(64, std::min(max_tiles, desired));
    }

    dim3 grid1(num_splits, q_len * num_kv_heads, B);
    if (is_swa) {
        muse_attn_decode_tc_splitk_bf16_kernel<true><<<grid1, 128, 0, stream>>>(
            q, global_k, global_v, swa_k, swa_v, swa_ver_k, swa_ver_v,
            block_tables, seq_lens, state_slots, splitk_out, splitk_lse,
            B, q_len, max_blocks_per_seq, num_splits,
            num_q_heads, num_kv_heads, sliding_window, commit_inplace);
    } else {
        muse_attn_decode_tc_splitk_bf16_kernel<false><<<grid1, 128, 0, stream>>>(
            q, global_k, global_v, swa_k, swa_v, swa_ver_k, swa_ver_v,
            block_tables, seq_lens, state_slots, splitk_out, splitk_lse,
            B, q_len, max_blocks_per_seq, num_splits,
            num_q_heads, num_kv_heads, sliding_window, commit_inplace);
    }

    dim3 grid2(B * q_len, num_q_heads);
    muse_attn_decode_reduce_kernel<<<grid2, 128, 0, stream>>>(
        splitk_out, splitk_lse, gate_src, gate_stride, out, num_q_heads, num_splits);
}

void launch_muse_copy_swa_slot(
    __nv_bfloat16* const* swa_k_ptrs,
    __nv_bfloat16* const* swa_v_ptrs,
    int num_local_layers,
    int dst_slot,
    int src_slot,
    int sliding_window,
    int kv_dim,
    cudaStream_t stream
) {
    if (num_local_layers <= 0 || dst_slot == src_slot) return;
    size_t slot_vec8 = ((size_t)sliding_window * (size_t)kv_dim) >> 3;
    int x_blocks = std::min<int>(32, (int)((slot_vec8 + 255) / 256));
    dim3 grid(x_blocks, num_local_layers, 2);
    muse_copy_swa_slot_kernel<<<grid, 256, 0, stream>>>(
        swa_k_ptrs, swa_v_ptrs, num_local_layers, dst_slot, src_slot, slot_vec8);
}

void launch_muse_copy_kv_block(
    __nv_bfloat16* const* global_k_ptrs,
    __nv_bfloat16* const* global_v_ptrs,
    int num_global_layers,
    int dst_block,
    int src_block,
    int kv_dim,
    cudaStream_t stream
) {
    if (num_global_layers <= 0 || dst_block == src_block) return;
    size_t blk_vec8 = (16ULL * (size_t)kv_dim) >> 3; // 512 uint4s for kv_dim=256
    dim3 grid(num_global_layers, 2);
    muse_copy_kv_block_kernel<<<grid, 256, 0, stream>>>(
        global_k_ptrs, global_v_ptrs, num_global_layers, dst_block, src_block, blk_vec8);
}

void launch_muse_commit_swa_verify(
    __nv_bfloat16* const* swa_k_ptrs,
    __nv_bfloat16* const* swa_v_ptrs,
    const __nv_bfloat16* const* ver_k_ptrs,
    const __nv_bfloat16* const* ver_v_ptrs,
    int num_local_layers,
    const int32_t* state_slots,
    const int32_t* positions,
    const int32_t* commit_lens,
    int B,
    int q_len,
    int sliding_window,
    int kv_dim,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0 || num_local_layers <= 0) return;
    dim3 grid(B, num_local_layers);
    muse_commit_swa_verify_kernel<<<grid, 64, 0, stream>>>(
        swa_k_ptrs, swa_v_ptrs, ver_k_ptrs, ver_v_ptrs,
        num_local_layers, state_slots, positions, commit_lens,
        B, q_len, sliding_window, kv_dim >> 3);
}

} // namespace amperegen
