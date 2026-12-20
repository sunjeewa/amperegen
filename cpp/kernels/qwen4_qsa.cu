#include "kernels/qwen4_kernels.cuh"
#include "runtime/cuda_utils.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

__device__ __forceinline__ float sigmoid_f(float x) {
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

__device__ __forceinline__ uint32_t pack_fp16x2(float a, float b) {
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t qsa_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// 100% bit-exact FP8 E4M3 x 4 -> FP16 x 2 pairs scaled by 2^-8 (6 INT ops, 0 HMUL2, all normals & subnormals!)
__device__ __forceinline__ void fp8x4_to_f16x2_raw(uint32_t w, uint32_t& out01, uint32_t& out23) {
    uint32_t t01 = __byte_perm(w, 0, 0x4140u);
    uint32_t t23 = __byte_perm(w, 0, 0x4342u);
    out01 = qsa_lop3_and_or(t01 << 7, 0x3F803F80u, (t01 << 8) & 0x80008000u);
    out23 = qsa_lop3_and_or(t23 << 7, 0x3F803F80u, (t23 << 8) & 0x80008000u);
}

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

__device__ __forceinline__ __nv_fp8_e4m3 f32_to_fp8_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return __nv_fp8_e4m3(v);
}

__device__ __forceinline__ int swz256(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int swz64(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ int swz128(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Helper: resolve RoPE position for rotary pair p in 0..31 under Qwen4 interleaved M-RoPE [11, 11, 10].
// For p in 0..31: p % 3 == 0 -> T (11 freqs), p % 3 == 1 -> H (11 freqs), p % 3 == 2 -> W (10 freqs).
__device__ __forceinline__ int qsa_resolve_rope_pos(
    int t,
    int pair_idx,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ mrope_pos,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ slot_mrope_delta,
    int q_len_for_slot
) {
    int pos;
    if (mrope_pos != nullptr) {
        pos = mrope_pos[(size_t)t * 3 + (pair_idx % 3)];
    } else {
        pos = positions[t];
        if (state_slots != nullptr && slot_mrope_delta != nullptr) {
            int b = (q_len_for_slot > 1) ? (t / q_len_for_slot) : t;
            pos += slot_mrope_delta[state_slots[b]];
        }
    }
    return (pos < 0) ? 0 : pos;
}

// ============================================================================
// 1. Fused Q/Gate Split + QK GemmaRMSNorm(+1) + Partial NeoX RoPE(64/256) + FP8 KV Write
//    qkv: [T, 9216] = [q_gate(16*512=8192) | k(2*256=512) | v(2*256=512)]
//    Grid: (q_out ? 18 : 2, T), Block: 256 (1 thread per dim d in 0..255)
// ============================================================================
__global__ void qwen4_qsa_qkv_prep_and_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ slot_mapping,
    int T,
    float eps,
    const int32_t* __restrict__ commit_lens_minus1,
    int q_len_for_mask,
    const int32_t* __restrict__ mrope_pos,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ slot_mrope_delta,
    int q_len_for_slot
) {
    int t = blockIdx.y;
    if (t >= T) return;
    if (commit_lens_minus1 != nullptr) {
        int b = t / q_len_for_mask;
        int qi = t - b * q_len_for_mask;
        if (qi >= commit_lens_minus1[b]) return;
    }

    int d = threadIdx.x; // 0..255
    int wid = d >> 5;
    int lane = d & 31;
    int h_blk = blockIdx.x;
    bool kv_only = (q_out == nullptr);
    int head_id = kv_only ? (16 + h_blk) : h_blk;

    const __nv_bfloat16* row = qkv + (size_t)t * Qwen4Config::ATTN_QKV_DIM;

    __shared__ float s_red[8];
    __shared__ float s_rot[64];

    if (head_id < Qwen4Config::ATTN_Q_HEADS) {
        // Q head (0..15): q is at head_id*512 + d, gate is at head_id*512 + 256 + d
        float x = __bfloat162float(row[head_id * 512 + d]);
        float g_val = __bfloat162float(row[head_id * 512 + 256 + d]);

        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
            if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        float xn = x * s_red[0] * (1.0f + __bfloat162float(q_norm_w[d]));
        // Round after norm to BF16 to match PyTorch RMSNorm -> RoPE
        xn = __bfloat162float(__float2bfloat16(xn));
        if (d < 64) s_rot[d] = xn;
        __syncthreads();

        float out_v = xn;
        if (d < 32) {
            int pos = qsa_resolve_rope_pos(t, d, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
            float c = rope_cos[(size_t)pos * 32 + d];
            float s = rope_sin[(size_t)pos * 32 + d];
            out_v = s_rot[d] * c - s_rot[d + 32] * s;
        } else if (d < 64) {
            int p = d - 32;
            int pos = qsa_resolve_rope_pos(t, p, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
            float c = rope_cos[(size_t)pos * 32 + p];
            float s = rope_sin[(size_t)pos * 32 + p];
            out_v = s_rot[d] * c + s_rot[d - 32] * s;
        }
        size_t out_off = ((size_t)t * Qwen4Config::ATTN_Q_HEADS + head_id) * 256 + d;
        q_out[out_off] = __float2bfloat16(out_v);
        if (gate_out != nullptr) {
            gate_out[out_off] = __float2bfloat16(g_val);
        }
    } else {
        // KV head (0..1)
        int kh = head_id - Qwen4Config::ATTN_Q_HEADS;
        float k_x = __bfloat162float(row[Qwen4Config::ATTN_QGATE_DIM + kh * 256 + d]);
        float v_x = __bfloat162float(row[Qwen4Config::ATTN_QGATE_DIM + Qwen4Config::ATTN_KV_DIM + kh * 256 + d]);

        float ss = warp_sum(k_x * k_x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
            if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 256.0f) + eps);
        }
        __syncthreads();

        float kn = k_x * s_red[0] * (1.0f + __bfloat162float(k_norm_w[d]));
        kn = __bfloat162float(__float2bfloat16(kn));
        if (d < 64) s_rot[d] = kn;
        __syncthreads();

        float k_rot = kn;
        if (d < 32) {
            int pos = qsa_resolve_rope_pos(t, d, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
            float c = rope_cos[(size_t)pos * 32 + d];
            float s = rope_sin[(size_t)pos * 32 + d];
            k_rot = s_rot[d] * c - s_rot[d + 32] * s;
        } else if (d < 64) {
            int p = d - 32;
            int pos = qsa_resolve_rope_pos(t, p, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
            float c = rope_cos[(size_t)pos * 32 + p];
            float s = rope_sin[(size_t)pos * 32 + p];
            k_rot = s_rot[d] * c + s_rot[d - 32] * s;
        }

        int32_t phys_slot = slot_mapping[t];
        if (phys_slot >= 0 && k_cache != nullptr && v_cache != nullptr) {
            size_t dst_off = ((size_t)phys_slot * Qwen4Config::ATTN_KV_HEADS + kh) * 256 + d;
            k_cache[dst_off] = f32_to_fp8_e4m3(k_rot);
            v_cache[dst_off] = f32_to_fp8_e4m3(v_x);
        }
    }
}

// ============================================================================
// 2. QSA Indexer Q Prep (GemmaRMSNorm(+1) + Partial NeoX RoPE 64/128)
//    Grid: (4, T), Block: 128
// ============================================================================
__global__ void qwen4_qsa_indexer_q_prep_kernel(
    const __nv_bfloat16* __restrict__ iqk,
    const __nv_bfloat16* __restrict__ iq_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ iq_out,
    int T,
    float eps,
    const int32_t* __restrict__ mrope_pos,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ slot_mrope_delta,
    int q_len_for_slot
) {
    int h = blockIdx.x; // 0..3
    int t = blockIdx.y;
    if (t >= T) return;
    int d = threadIdx.x; // 0..127
    int wid = d >> 5;
    int lane = d & 31;

    float x = __bfloat162float(iqk[(size_t)t * Qwen4Config::INDEX_QK_DIM + h * 128 + d]);
    __shared__ float s_red[4];
    __shared__ float s_rot[64];

    float ss = warp_sum(x * x);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_red[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float xn = __bfloat162float(__float2bfloat16(x * s_red[0] * (1.0f + __bfloat162float(iq_norm_w[d]))));
    if (d < 64) s_rot[d] = xn;
    __syncthreads();

    float out_v = xn;
    if (d < 32) {
        int pos = qsa_resolve_rope_pos(t, d, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
        float c = rope_cos[(size_t)pos * 32 + d];
        float s = rope_sin[(size_t)pos * 32 + d];
        out_v = s_rot[d] * c - s_rot[d + 32] * s;
    } else if (d < 64) {
        int p = d - 32;
        int pos = qsa_resolve_rope_pos(t, p, positions, mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
        float c = rope_cos[(size_t)pos * 32 + p];
        float s = rope_sin[(size_t)pos * 32 + p];
        out_v = s_rot[d] * c + s_rot[d - 32] * s;
    }
    iq_out[((size_t)t * Qwen4Config::INDEX_Q_HEADS + h) * 128 + d] = __float2bfloat16(out_v);
}

// ============================================================================
// 3. QSA Indexer K Update (Group-4 mean -> BF16 -> GemmaRMSNorm(+1) -> RoPE @ group_start)
// ============================================================================
__device__ __forceinline__ __nv_bfloat16 compress_group4_norm_rope(
    float m_bf16,
    const __nv_bfloat16* __restrict__ ik_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int pos_t,
    int pos_h,
    int pos_w,
    float eps,
    float* s_red,
    float* s_rot,
    int d
) {
    int wid = d >> 5;
    int lane = d & 31;
    float ss = warp_sum(m_bf16 * m_bf16);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_red[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        if (lane == 0) s_red[0] = rsqrtf(v * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float kn = __bfloat162float(__float2bfloat16(m_bf16 * s_red[0] * (1.0f + __bfloat162float(ik_norm_w[d]))));
    if (d < 64) s_rot[d] = kn;
    __syncthreads();

    float out_v = kn;
    if (d < 32) {
        int r3 = d % 3;
        int gp = (r3 == 1) ? pos_h : ((r3 == 2) ? pos_w : pos_t);
        if (gp < 0) gp = 0;
        float c = rope_cos[(size_t)gp * 32 + d];
        float s = rope_sin[(size_t)gp * 32 + d];
        out_v = s_rot[d] * c - s_rot[d + 32] * s;
    } else if (d < 64) {
        int p = d - 32;
        int r3 = p % 3;
        int gp = (r3 == 1) ? pos_h : ((r3 == 2) ? pos_w : pos_t);
        if (gp < 0) gp = 0;
        float c = rope_cos[(size_t)gp * 32 + p];
        float s = rope_sin[(size_t)gp * 32 + p];
        out_v = s_rot[d] * c + s_rot[d - 32] * s;
    }
    return __float2bfloat16(out_v);
}

// Prefill step A: compress all newly completed groups in parallel!
// Grid: (max_new_groups, B), Block: 128
__global__ void qwen4_qsa_indexer_k_prefill_groups_kernel(
    const __nv_bfloat16* __restrict__ iqk,
    const __nv_bfloat16* __restrict__ ik_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    const __nv_bfloat16* __restrict__ index_k_tail,
    __nv_bfloat16* __restrict__ index_k_cache,
    int B,
    int max_blocks_per_seq,
    float eps,
    const int32_t* __restrict__ mrope_pos,
    const int32_t* __restrict__ qsa_tail_mrope_pos
) {
    int b = blockIdx.y;
    if (b >= B) return;
    int bos = cu_seqlens_q[b];
    int eos = cu_seqlens_q[b + 1];
    int q_len = eos - bos;
    int kv_len = kv_lens[b];
    int prefix_len = kv_len - q_len;

    int old_comp_g = prefix_len >> 2;
    int new_comp_g = kv_len >> 2;
    int g = old_comp_g + blockIdx.x;
    if (g >= new_comp_g) return;

    int d = threadIdx.x; // 0..127
    int slot = state_slots[b];
    int base_pos = g * 4;
    const __nv_bfloat16* tail_base = index_k_tail + (size_t)slot * 3 * 128;

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = base_pos + k;
        float v;
        if (p < prefix_len) {
            int ti = p - old_comp_g * 4;
            v = __bfloat162float(tail_base[ti * 128 + d]);
        } else {
            int tok = bos + (p - prefix_len);
            v = __bfloat162float(iqk[(size_t)tok * Qwen4Config::INDEX_QK_DIM + 512 + d]);
        }
        sum += v;
    }
    float mean_bf16 = __bfloat162float(__float2bfloat16(sum * 0.25f));

    int pt = base_pos, ph = base_pos, pw = base_pos;
    if (mrope_pos != nullptr) {
        if (base_pos < prefix_len && qsa_tail_mrope_pos != nullptr && qsa_tail_mrope_pos[(size_t)slot * 3] >= 0) {
            pt = qsa_tail_mrope_pos[(size_t)slot * 3 + 0];
            ph = qsa_tail_mrope_pos[(size_t)slot * 3 + 1];
            pw = qsa_tail_mrope_pos[(size_t)slot * 3 + 2];
        } else if (base_pos >= prefix_len) {
            int tok0 = bos + (base_pos - prefix_len);
            pt = mrope_pos[(size_t)tok0 * 3 + 0];
            ph = mrope_pos[(size_t)tok0 * 3 + 1];
            pw = mrope_pos[(size_t)tok0 * 3 + 2];
        }
    }

    __shared__ float s_red[4];
    __shared__ float s_rot[64];
    __nv_bfloat16 out_val = compress_group4_norm_rope(
        mean_bf16, ik_norm_w, rope_cos, rope_sin, pt, ph, pw, eps, s_red, s_rot, d);

    int pblk = block_tables[(size_t)b * max_blocks_per_seq + (g >> 2)];
    index_k_cache[((size_t)pblk * 4 + (g & 3)) * 128 + d] = out_val;
}

// Prefill step B: race-free update of index_k_tail[slot] (and qsa_tail_mrope_pos[slot])
// Grid: (B), Block: 128
__global__ void qwen4_qsa_indexer_k_prefill_tail_kernel(
    const __nv_bfloat16* __restrict__ iqk,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ index_k_tail,
    int B,
    const int32_t* __restrict__ mrope_pos,
    int32_t* __restrict__ qsa_tail_mrope_pos
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    int bos = cu_seqlens_q[b];
    int eos = cu_seqlens_q[b + 1];
    int q_len = eos - bos;
    int kv_len = kv_lens[b];
    int prefix_len = kv_len - q_len;
    int old_comp_g = prefix_len >> 2;
    int new_comp_g = kv_len >> 2;
    int new_tail_cnt = kv_len & 3;
    int slot = state_slots[b];

    if (new_tail_cnt == 0) {
        if (d == 0 && qsa_tail_mrope_pos != nullptr) {
            qsa_tail_mrope_pos[(size_t)slot * 3 + 0] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 1] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 2] = -1;
        }
        return;
    }

    __nv_bfloat16* tail_base = index_k_tail + (size_t)slot * 3 * 128;

    __nv_bfloat16 vals[3];
    int tail_start = new_comp_g * 4;
    for (int k = 0; k < new_tail_cnt; ++k) {
        int p = tail_start + k;
        if (p < prefix_len) {
            vals[k] = tail_base[(p - old_comp_g * 4) * 128 + d];
        } else {
            int tok = bos + (p - prefix_len);
            vals[k] = iqk[(size_t)tok * Qwen4Config::INDEX_QK_DIM + 512 + d];
        }
    }
    for (int k = 0; k < new_tail_cnt; ++k) {
        tail_base[k * 128 + d] = vals[k];
    }
    if (d == 0 && qsa_tail_mrope_pos != nullptr && tail_start >= prefix_len) {
        if (mrope_pos != nullptr) {
            int tok0 = bos + (tail_start - prefix_len);
            qsa_tail_mrope_pos[(size_t)slot * 3 + 0] = mrope_pos[(size_t)tok0 * 3 + 0];
            qsa_tail_mrope_pos[(size_t)slot * 3 + 1] = mrope_pos[(size_t)tok0 * 3 + 1];
            qsa_tail_mrope_pos[(size_t)slot * 3 + 2] = mrope_pos[(size_t)tok0 * 3 + 2];
        } else {
            qsa_tail_mrope_pos[(size_t)slot * 3 + 0] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 1] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 2] = -1;
        }
    }
}

// Decode / Verify / MTP-Commit Indexer K Update
// Grid: (B), Block: 128
__global__ void qwen4_qsa_indexer_k_decode_verify_kernel(
    const __nv_bfloat16* __restrict__ iqk,
    const __nv_bfloat16* __restrict__ ik_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ index_k_cache,
    __nv_bfloat16* __restrict__ index_k_tail,
    __nv_bfloat16* __restrict__ verify_ik_raw,
    int B,
    int q_len,
    int max_blocks_per_seq,
    bool commit_inplace,
    float eps,
    const int32_t* __restrict__ active_lens,
    const int32_t* __restrict__ prefix_lens_before,
    const int32_t* __restrict__ slot_mrope_delta,
    int32_t* __restrict__ qsa_tail_mrope_pos
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    int slot = state_slots[b];

    int prefix_len, n_tok;
    if (active_lens != nullptr) {
        prefix_len = prefix_lens_before[b];
        n_tok = active_lens[b];
        if (n_tok > q_len) n_tok = q_len;
    } else {
        prefix_len = seq_lens[b] - q_len;
        n_tok = q_len;
    }
    if (n_tok <= 0) return;

    __nv_bfloat16* tail_base = index_k_tail + (size_t)slot * 3 * 128;
    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    const int mrope_delta = (slot_mrope_delta != nullptr) ? slot_mrope_delta[slot] : 0;

    int tail_cnt = prefix_len & 3;
    float tail_f[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < tail_cnt; ++k) {
        tail_f[k] = __bfloat162float(tail_base[k * 128 + d]);
    }
    bool has_saved_tail_mrope = (tail_cnt > 0 && qsa_tail_mrope_pos != nullptr && qsa_tail_mrope_pos[(size_t)slot * 3] >= 0);
    int tail_pt = has_saved_tail_mrope ? qsa_tail_mrope_pos[(size_t)slot * 3 + 0] : -1;
    int tail_ph = has_saved_tail_mrope ? qsa_tail_mrope_pos[(size_t)slot * 3 + 1] : -1;
    int tail_pw = has_saved_tail_mrope ? qsa_tail_mrope_pos[(size_t)slot * 3 + 2] : -1;

    __shared__ float s_red[4];
    __shared__ float s_rot[64];

    for (int qi = 0; qi < n_tok; ++qi) {
        int pos = prefix_len + qi;
        int tok = b * q_len + qi;
        __nv_bfloat16 raw_bf = iqk[(size_t)tok * Qwen4Config::INDEX_QK_DIM + 512 + d];
        if (!commit_inplace && verify_ik_raw != nullptr) {
            verify_ik_raw[(size_t)tok * 128 + d] = raw_bf;
        }
        float raw_v = __bfloat162float(raw_bf);
        if (tail_cnt < 3) {
            tail_f[tail_cnt++] = raw_v;
        } else {
            float mean_bf16 = __bfloat162float(__float2bfloat16((tail_f[0] + tail_f[1] + tail_f[2] + raw_v) * 0.25f));
            int g = pos >> 2;
            int g_start = g * 4;
            int pt, ph, pw;
            if (has_saved_tail_mrope) {
                pt = tail_pt; ph = tail_ph; pw = tail_pw;
                has_saved_tail_mrope = false;
            } else {
                int gp = max(0, g_start + mrope_delta);
                pt = gp; ph = gp; pw = gp;
            }
            __nv_bfloat16 out_val = compress_group4_norm_rope(
                mean_bf16, ik_norm_w, rope_cos, rope_sin, pt, ph, pw, eps, s_red, s_rot, d);
            int pblk = bt[g >> 2];
            index_k_cache[((size_t)pblk * 4 + (g & 3)) * 128 + d] = out_val;
            tail_cnt = 0;
            __syncthreads();
        }
    }

    if (commit_inplace) {
        for (int k = 0; k < tail_cnt; ++k) {
            tail_base[k * 128 + d] = __float2bfloat16(tail_f[k]);
        }
        if (d == 0 && qsa_tail_mrope_pos != nullptr && !has_saved_tail_mrope) {
            qsa_tail_mrope_pos[(size_t)slot * 3 + 0] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 1] = -1;
            qsa_tail_mrope_pos[(size_t)slot * 3 + 2] = -1;
        }
    }
}

// Single-launch commit of index_k_tail across all 10 QSA layers after spec verify accept
__global__ void qwen4_qsa_indexer_commit_tail_kernel(
    __nv_bfloat16* const* __restrict__ index_k_tail_ptrs,
    const __nv_bfloat16* const* __restrict__ verify_ik_ptrs,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ seq_lens_before,
    const int32_t* __restrict__ commit_lens,
    int B,
    int q_len,
    int32_t* const* __restrict__ qsa_tail_mrope_pos_ptrs
) {
    int ql = blockIdx.x; // 0..9
    int b = blockIdx.y;
    if (b >= B) return;
    int d = threadIdx.x; // 0..127

    int seq_before = seq_lens_before[b];
    int cl = commit_lens[b];
    if (cl <= 0) return;
    if (cl > q_len) cl = q_len;
    int new_len = seq_before + cl;
    int new_tail_cnt = new_len & 3;
    int slot = state_slots[b];

    if (d == 0 && qsa_tail_mrope_pos_ptrs != nullptr && ((new_len >> 2) > (seq_before >> 2))) {
        int32_t* tm = qsa_tail_mrope_pos_ptrs[ql];
        tm[(size_t)slot * 3 + 0] = -1;
        tm[(size_t)slot * 3 + 1] = -1;
        tm[(size_t)slot * 3 + 2] = -1;
    }
    if (new_tail_cnt == 0) return;

    __nv_bfloat16* tail_base = index_k_tail_ptrs[ql] + (size_t)slot * 3 * 128;
    const __nv_bfloat16* verify_ik = verify_ik_ptrs[ql];

    int old_tail_start = seq_before - (seq_before & 3);
    int new_tail_start = new_len - new_tail_cnt;
    __nv_bfloat16 vals[3];
    for (int k = 0; k < new_tail_cnt; ++k) {
        int pos = new_tail_start + k;
        if (pos < seq_before) {
            vals[k] = tail_base[(pos - old_tail_start) * 128 + d];
        } else {
            int qi = pos - seq_before;
            vals[k] = verify_ik[(size_t)(b * q_len + qi) * 128 + d];
        }
    }
    for (int k = 0; k < new_tail_cnt; ++k) {
        tail_base[k * 128 + d] = vals[k];
    }
}

// ============================================================================
// 4. QSA Indexer Scorer (Decode Warp-Per-Group + Prefill Tensor Core 16x32)
//    + Exact 4-Pass Radix Top-512 Selector with 512-Elem SMEM Bitonic Sort!
// ============================================================================
__global__ void qwen4_qsa_score_groups_warp_kernel(
    const __nv_bfloat16* __restrict__ iq,           // [total_q, 4, 128]
    const __nv_bfloat16* __restrict__ index_k_cache,// [num_blocks, 4, 128]
    const int32_t* __restrict__ block_tables,       // [B, max_blocks_per_seq]
    const int32_t* __restrict__ q_seq_idx,
    const int32_t* __restrict__ q_positions,
    float* __restrict__ score_scratch,              // [total_q, max_groups_stride]
    int total_q,
    int uniform_q_len,
    int max_blocks_per_seq,
    int max_groups_stride
) {
    int q_idx = blockIdx.y;
    if (q_idx >= total_q) return;
    int q_pos = q_positions[q_idx];
    int comp_g = (q_pos + 1) >> 2;
    if (comp_g <= Qwen4Config::INDEX_GROUP_BUDGET) return;

    int g_tile = blockIdx.x;
    int g_start = g_tile * 128;
    if (g_start >= comp_g) return;

    int tid = threadIdx.x; // 0..255 (8 warps)
    int wid = tid >> 5;
    int lane = tid & 31;

    // Load iq[q_idx, 0..3, 0..127] into SMEM as FP32 (2 KB)
    __shared__ __align__(16) float s_iq[4][128];
    const __nv_bfloat162* iq2 = reinterpret_cast<const __nv_bfloat162*>(iq + (size_t)q_idx * 512);
    float2 f = __bfloat1622float2(iq2[tid]);
    int h_ld = tid >> 6;
    int d2 = (tid & 63) * 2;
    s_iq[h_ld][d2] = f.x;
    s_iq[h_ld][d2 + 1] = f.y;
    __syncthreads();

    float4 q0 = *reinterpret_cast<const float4*>(&s_iq[0][lane * 4]);
    float4 q1 = *reinterpret_cast<const float4*>(&s_iq[1][lane * 4]);
    float4 q2 = *reinterpret_cast<const float4*>(&s_iq[2][lane * 4]);
    float4 q3 = *reinterpret_cast<const float4*>(&s_iq[3][lane * 4]);

    int b = (q_seq_idx != nullptr) ? q_seq_idx[q_idx] : (q_idx / uniform_q_len);
    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    float* out_row = score_scratch + (size_t)q_idx * max_groups_stride;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    int g_end = min(comp_g, g_start + 128);

    for (int g = g_start + wid; g < g_end; g += 8) {
        int pblk = bt[g >> 2];
        const __nv_bfloat16* kp = index_k_cache + ((size_t)pblk * 4 + (g & 3)) * 128 + lane * 4;
        uint2 ku = *reinterpret_cast<const uint2*>(kp);
        const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 k0 = __bfloat1622float2(kp2[0]);
        float2 k1 = __bfloat1622float2(kp2[1]);

        float d0 = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y;
        float d1 = q1.x * k0.x + q1.y * k0.y + q1.z * k1.x + q1.w * k1.y;
        float d2v = q2.x * k0.x + q2.y * k0.y + q2.z * k1.x + q2.w * k1.y;
        float d3 = q3.x * k0.x + q3.y * k0.y + q3.z * k1.x + q3.w * k1.y;

        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2v = warp_sum(d2v);
        d3 = warp_sum(d3);

        if (lane == 0) {
            float sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2v) + fmaxf(0.0f, d3)) * INV_SQRT_128;
            out_row[g] = sc;
        }
    }
}

// Tensor Core 16-query x 32-group Indexer Scorer for Prefill (16x less KV bandwidth!)
// Grid: (ceil(max_groups_stride / 32), ceil(total_q / 16)), Block: 128 threads (4 warps)
__global__ void qwen4_qsa_score_groups_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,
    const __nv_bfloat16* __restrict__ index_k_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ q_seq_idx,
    const int32_t* __restrict__ q_positions,
    float* __restrict__ score_scratch,
    int total_q,
    int uniform_q_len,
    int max_blocks_per_seq,
    int max_groups_stride
) {
    int g_base = blockIdx.x * 32;
    int q_base = blockIdx.y * 16;
    if (q_base >= total_q) return;
    int valid_q = min(16, total_q - q_base);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t s_comp_g[16];
    __shared__ int32_t s_seq[16];
    __shared__ int32_t s_max_cg;
    __shared__ int32_t s_same_seq;

    if (tid < 16) {
        if (tid < valid_q) {
            int cg = (q_positions[q_base + tid] + 1) >> 2;
            s_comp_g[tid] = cg;
            s_seq[tid] = (q_seq_idx != nullptr) ? q_seq_idx[q_base + tid] : ((q_base + tid) / uniform_q_len);
        } else {
            s_comp_g[tid] = 0;
            s_seq[tid] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mx = 0;
        int b0 = s_seq[0];
        int same = 1;
        for (int i = 0; i < valid_q; ++i) {
            if (s_comp_g[i] > mx) mx = s_comp_g[i];
            if (s_seq[i] != b0) same = 0;
        }
        s_max_cg = mx;
        s_same_seq = same;
    }
    __syncthreads();

    // Skip entire tile if no query needs sparse selection or g_base >= max comp_g
    if (s_max_cg <= Qwen4Config::INDEX_GROUP_BUDGET || g_base >= s_max_cg) return;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    if (!s_same_seq) {
        // Rare multi-sequence boundary fallback: exact warp dot products
        int g_end = min(s_max_cg, g_base + 32);
        for (int qi = wid; qi < valid_q; qi += 4) {
            int cg = s_comp_g[qi];
            if (cg <= Qwen4Config::INDEX_GROUP_BUDGET || g_base >= cg) continue;
            int q_idx = q_base + qi;
            const int32_t* bt = block_tables + (size_t)s_seq[qi] * max_blocks_per_seq;
            float* out_row = score_scratch + (size_t)q_idx * max_groups_stride;
            float4 qv[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint2 qu = *reinterpret_cast<const uint2*>(iq + ((size_t)q_idx * 4 + h) * 128 + lane * 4);
                const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
                float2 f0 = __bfloat1622float2(qp[0]), f1 = __bfloat1622float2(qp[1]);
                qv[h] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
            for (int g = g_base; g < min(cg, g_end); ++g) {
                int pblk = bt[g >> 2];
                uint2 ku = *reinterpret_cast<const uint2*>(index_k_cache + ((size_t)pblk * 4 + (g & 3)) * 128 + lane * 4);
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
                float sum_relu = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float d = warp_sum(qv[h].x * k0.x + qv[h].y * k0.y + qv[h].z * k1.x + qv[h].w * k1.y);
                    sum_relu += fmaxf(0.0f, d);
                }
                if (lane == 0) out_row[g] = sum_relu * INV_SQRT_128;
            }
        }
        return;
    }

    // Fast Tensor Core path: all queries in tile share s_seq[0]!
    __shared__ __align__(16) __nv_bfloat16 sQ[64][128]; // 16 KB (swizzled)
    __shared__ __align__(16) __nv_bfloat16 sK[32][128]; // 8 KB  (swizzled)

    const int32_t* bt = block_tables + (size_t)s_seq[0] * max_blocks_per_seq;
    int valid_g = min(32, s_max_cg - g_base);

    // Load sQ[64, 128]
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        int ql = r >> 2;
        uint4 v = (ql < valid_q)
            ? *reinterpret_cast<const uint4*>(iq + (size_t)(q_base * 4 + r) * 128 + (ch << 3))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sQ[r][swz128(r, ch)]) = v;
    }
    // Load sK[32, 128] from paged index_k_cache
    for (int idx = tid; idx < 32 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (r < valid_g) {
            int g = g_base + r;
            int pblk = bt[g >> 2];
            v = *reinterpret_cast<const uint4*>(index_k_cache + ((size_t)pblk * 4 + (g & 3)) * 128 + (ch << 3));
        }
        *reinterpret_cast<uint4*>(&sK[r][swz128(r, ch)]) = v;
    }
    __syncthreads();

    // Warp `wid` computes C[16, 32] = sQ[wid*16..wid*16+15, 0..127] @ sK[0..31, 0..127]^T
    float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
    float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

    int ld_a_row = wid * 16 + (lane & 15);
    int ld_a_half = (lane >> 4) & 1;
    int ld_b_row = lane & 7;
    int ld_b_half = (lane >> 3) & 1;
    int ld_b_nt = lane >> 4;

    #pragma unroll 4
    for (int kk = 0; kk < 128; kk += 16) {
        int ch_base = kk >> 3;
        uint32_t a0, a1, a2, a3;
        uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_a_row][swz128(ld_a_row, ch_base + ld_a_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

        uint32_t b0, b1, b2, b3;
        int kr0 = ld_b_nt * 8 + ld_b_row;
        uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz128(kr0, ch_base + ld_b_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

        int kr1 = 16 + ld_b_nt * 8 + ld_b_row;
        uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz128(kr1, ch_base + ld_b_half)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
    }

    int g_row = lane >> 2; // 0..7
    int t_col = lane & 3;  // 0..3
    int ql_lo = wid * 4 + (g_row >> 2);
    int ql_hi = wid * 4 + 2 + (g_row >> 2);
    int cg_lo = (ql_lo < valid_q) ? s_comp_g[ql_lo] : 0;
    int cg_hi = (ql_hi < valid_q) ? s_comp_g[ql_hi] : 0;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        float v0 = fmaxf(0.0f, s0[nt]);
        float v1 = fmaxf(0.0f, s1[nt]);
        float v2 = fmaxf(0.0f, s2[nt]);
        float v3 = fmaxf(0.0f, s3[nt]);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

        if ((g_row & 3) == 0) {
            int c0 = g_base + nt * 8 + 2 * t_col;
            int c1 = c0 + 1;
            if (cg_lo > Qwen4Config::INDEX_GROUP_BUDGET) {
                float* dst = score_scratch + (size_t)(q_base + ql_lo) * max_groups_stride;
                if (c0 < cg_lo) dst[c0] = v0 * INV_SQRT_128;
                if (c1 < cg_lo) dst[c1] = v1 * INV_SQRT_128;
            }
            if (cg_hi > Qwen4Config::INDEX_GROUP_BUDGET) {
                float* dst = score_scratch + (size_t)(q_base + ql_hi) * max_groups_stride;
                if (c0 < cg_hi) dst[c0] = v2 * INV_SQRT_128;
                if (c1 < cg_hi) dst[c1] = v3 * INV_SQRT_128;
            }
        }
    }
}

// Exact 4-Pass Radix Top-512 Selector + 512-Element Ascending Bitonic Sort in SMEM!
// Grid: (total_q), Block: 256
__global__ void qwen4_qsa_topk512_kernel(
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ q_positions,
    int32_t* __restrict__ top_groups_out,
    int total_q,
    int max_groups_stride
) {
    int q_idx = blockIdx.x;
    if (q_idx >= total_q) return;
    int comp_g = (q_positions[q_idx] + 1) >> 2;
    if (comp_g <= Qwen4Config::INDEX_GROUP_BUDGET) return;

    const float* scores = score_scratch + (size_t)q_idx * max_groups_stride;
    int tid = threadIdx.x; // 0..255

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_rem;
    __shared__ int32_t s_top[512];
    __shared__ int32_t s_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = Qwen4Config::INDEX_GROUP_BUDGET; // 512
        s_cnt = 0;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t prefix = s_prefix;
        s_hist[tid] = 0u;
        __syncthreads();

        for (int g = tid; g < comp_g; g += 256) {
            uint32_t k = float_to_ordered_u32(scores[g]);
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen_b = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = (int)s_hist[b];
                if (c >= rem) {
                    chosen_b = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_rem = rem;
            s_prefix = prefix | (chosen_b << shift);
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    uint32_t thresh_key = s_prefix;

    // Pass 1: collect all groups strictly greater than thresh_key
    for (int g = tid; g < comp_g; g += 256) {
        uint32_t k = float_to_ordered_u32(scores[g]);
        if (k > thresh_key) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < 512) s_top[pos] = g;
        }
    }
    __syncthreads();

    // Pass 2 (100% deterministic): fill remaining slots up to 512 with tied groups
    // in exact ascending group order (matches torch.topk tie-breaking & guarantees
    // bit-exact parity between base q=1 and speculative verify q=B!).
    if (s_cnt < 512) {
        __shared__ int s_warp_cnt[8];
        int wid = tid >> 5;
        int lane = tid & 31;
        int out_pos = s_cnt;
        for (int base = 0; base < comp_g && out_pos < 512; base += 256) {
            int g = base + tid;
            bool match = (g < comp_g) && (float_to_ordered_u32(scores[g]) == thresh_key);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, match);
            int w_cnt = __popc(m);
            int l_off = __popc(m & ((1u << lane) - 1u));
            if (lane == 0) s_warp_cnt[wid] = w_cnt;
            __syncthreads();
            int w_prefix = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < wid) w_prefix += s_warp_cnt[w];
            }
            int total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total_blk += s_warp_cnt[w];
            if (match) {
                int dst_idx = out_pos + w_prefix + l_off;
                if (dst_idx < 512) s_top[dst_idx] = g;
            }
            out_pos += total_blk;
            __syncthreads();
        }
        if (tid == 0) s_cnt = min(512, out_pos);
    }
    __syncthreads();

    // Ascending 512-element bitonic sort in shared memory (256 threads = 256 compare-swap pairs/step!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int pair_block = tid / j;
            int offset = tid & (j - 1);
            int i = pair_block * (2 * j) + offset;
            int ixj = i + j;
            bool asc = ((i & k) == 0);
            int32_t a = s_top[i];
            int32_t b = s_top[ixj];
            if ((asc && a > b) || (!asc && a < b)) {
                s_top[i] = b;
                s_top[ixj] = a;
            }
            __syncthreads();
        }
    }

    int32_t* dst = top_groups_out + (size_t)q_idx * 512;
    dst[tid] = s_top[tid];
    dst[tid + 256] = s_top[tid + 256];
}

// ============================================================================
// 5. KV Load Helpers (Dense & Sparse Group-4) for FP8 KV Cache [num_blocks, 16, 2, 256]
// ============================================================================
template <int THREADS>
__device__ __forceinline__ void load_q4_kv32_dense_swizzled(
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    int blk0, int blk1,
    int kv_head,
    int valid_kv,
    __nv_bfloat16 (*sK)[256],
    __nv_bfloat16 (*sV)[256]
) {
    for (int idx = threadIdx.x; idx < 32 * 16; idx += THREADS) {
        int r = idx >> 4;
        int c16 = (idx & 15) << 4;
        int ch0 = (idx & 15) * 2;
        int ch1 = ch0 + 1;
        uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
        uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
        if (r < valid_kv) {
            int pblk = (r < 16) ? blk0 : blk1;
            size_t off = (((size_t)pblk * 16 + (r & 15)) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 256 + c16;
            uint4 kf = __ldcg(reinterpret_cast<const uint4*>(k_cache + off));
            uint4 vf = __ldcg(reinterpret_cast<const uint4*>(v_cache + off));
            fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
            fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
            fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
            fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
        }
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0)]) = ko0;
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch1)]) = ko1;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0)]) = vo0;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch1)]) = vo1;
    }
}

template <int THREADS>
__device__ __forceinline__ void load_q4_kv32_dense_f16_swizzled(
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    int blk0, int blk1,
    int kv_head,
    int valid_kv,
    __half (*sK)[256],
    __half (*sV)[256]
) {
    for (int idx = threadIdx.x; idx < 32 * 16; idx += THREADS) {
        int r = idx >> 4;
        int c16 = (idx & 15) << 4;
        int ch0 = (idx & 15) * 2;
        int ch1 = ch0 + 1;
        uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
        uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
        if (r < valid_kv) {
            int pblk = (r < 16) ? blk0 : blk1;
            size_t off = (((size_t)pblk * 16 + (r & 15)) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 256 + c16;
            uint4 kf = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
            uint4 vf = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
            fp8x4_to_f16x2_raw(kf.x, ko0.x, ko0.y); fp8x4_to_f16x2_raw(kf.y, ko0.z, ko0.w);
            fp8x4_to_f16x2_raw(kf.z, ko1.x, ko1.y); fp8x4_to_f16x2_raw(kf.w, ko1.z, ko1.w);
            fp8x4_to_f16x2_raw(vf.x, vo0.x, vo0.y); fp8x4_to_f16x2_raw(vf.y, vo0.z, vo0.w);
            fp8x4_to_f16x2_raw(vf.z, vo1.x, vo1.y); fp8x4_to_f16x2_raw(vf.w, vo1.z, vo1.w);
        }
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0)]) = ko0;
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch1)]) = ko1;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0)]) = vo0;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch1)]) = vo1;
    }
}

template <int THREADS>
__device__ __forceinline__ void load_q4_kv32_sparse_swizzled(
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ s_grp, // [8] group IDs if !is_tail
    int tail_base_pos,                 // >= 0 if tail tile, else -1
    int kv_head,
    int valid_kv,
    __nv_bfloat16 (*sK)[256],
    __nv_bfloat16 (*sV)[256]
) {
    for (int idx = threadIdx.x; idx < 32 * 16; idx += THREADS) {
        int r = idx >> 4;
        int c16 = (idx & 15) << 4;
        int ch0 = (idx & 15) * 2;
        int ch1 = ch0 + 1;
        uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
        uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
        if (r < valid_kv) {
            int pblk, tok_in_blk;
            if (tail_base_pos < 0) {
                int g = s_grp[r >> 2];
                pblk = bt[g >> 2];
                tok_in_blk = ((g & 3) << 2) | (r & 3);
            } else {
                int pos = tail_base_pos + r;
                pblk = bt[pos >> 4];
                tok_in_blk = pos & 15;
            }
            size_t off = (((size_t)pblk * 16 + tok_in_blk) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 256 + c16;
            uint4 kf = __ldcg(reinterpret_cast<const uint4*>(k_cache + off));
            uint4 vf = __ldcg(reinterpret_cast<const uint4*>(v_cache + off));
            fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
            fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
            fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
            fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
        }
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0)]) = ko0;
        *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch1)]) = ko1;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0)]) = vo0;
        *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch1)]) = vo1;
    }
}

// ============================================================================
// 6a. QSA Dense Decode / Verify Split-K Tensor Core Attention (GQA 8x, d=256)
//     Grid: (num_splits, 2 [kv_head], B)
// ============================================================================
template <int M_TILES, int D_SPLITS>
__global__ void __launch_bounds__(M_TILES * D_SPLITS * 32, 2)
qwen4_qsa_decode_dense_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B * q_len, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache, // [num_blocks, 16, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache, // [num_blocks, 16, 2, 256]
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ splitk_out,            // [B * q_len, 16, num_splits, 256]
    float* __restrict__ splitk_lse,            // [B * q_len, 16, num_splits, 2]
    int B,
    int q_len,
    int max_blocks_per_seq,
    int num_splits
) {
    constexpr int NUM_WARPS = M_TILES * D_SPLITS;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int D_PER_WARP = 256 / D_SPLITS;
    constexpr int N8_TILES = D_PER_WARP / 8;

    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..1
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

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __nv_bfloat16 (*sQ)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw);
    __nv_bfloat16 (*sK)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw + (size_t)(M_TILES * 16) * 256 * 2);
    __nv_bfloat16 (*sV)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw + (size_t)(M_TILES * 16 + 32) * 256 * 2);

    int total_q_rows = q_len * 8;
    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f; // 256^-0.5 * log2(e)

    for (int idx = tid; idx < (M_TILES * 16) * 32; idx += THREADS) {
        int r = idx >> 5;
        int ch = idx & 31;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < total_q_rows) {
            int qi = r >> 3;
            int gh = r & 7;
            int tok_idx = b * q_len + qi;
            int q_head = kv_head * 8 + gh;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok_idx * 16 + q_head) * 256 + c8);
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                p[k] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(&sQ[r][swz256(r, ch)]) = val;
    }
    __syncthreads();

    int seq_len = seq_lens[b];
    int total_tiles32 = (seq_len + 31) / 32;
    int tiles_per_split = (total_tiles32 + num_splits - 1) / num_splits;
    int tile_start = split_id * tiles_per_split;
    int tile_end = min(total_tiles32, tile_start + tiles_per_split);

    int r_lo = mt * 16 + g;
    int r_hi = r_lo + 8;
    int clim_lo = (r_lo < total_q_rows) ? (seq_len - q_len + (r_lo >> 3)) : -1;
    int clim_hi = (r_hi < total_q_rows) ? (seq_len - q_len + (r_hi >> 3)) : -1;

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[N8_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N8_TILES; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    int num_pages = (seq_len + 15) / 16;

    int ld_q_row = mt * 16 + (lane & 15);
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        int kv_start = tile * 32;
        int valid_kv = min(32, seq_len - kv_start);
        int pg0 = tile * 2;
        int pg1 = min(num_pages - 1, pg0 + 1);

        load_q4_kv32_dense_swizzled<THREADS>(k_cache, v_cache, bt[pg0], bt[pg1], kv_head, valid_kv, sK, sV);
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_q_row][swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        if ((kv_start + 31 > clim_lo) || (valid_kv < 32)) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 >= valid_kv || kv_start + c0 > clim_lo) s0[nt] = -FLT_MAX;
                if (c1 >= valid_kv || kv_start + c1 > clim_lo) s1[nt] = -FLT_MAX;
                if (c0 >= valid_kv || kv_start + c0 > clim_hi) s2[nt] = -FLT_MAX;
                if (c1 >= valid_kv || kv_start + c1 > clim_hi) s3[nt] = -FLT_MAX;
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
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        uint32_t pa0 = pack_bf16x2(p0[0], p1[0]), pa1 = pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = pack_bf16x2(p0[1], p1[1]), pa3 = pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = pack_bf16x2(p0[2], p1[2]), pb1 = pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = pack_bf16x2(p0[3], p1[3]), pb3 = pack_bf16x2(p2[3], p3[3]);

        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz256(lane, v_ch)]));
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

    constexpr float LN2 = 0.6931471805599453f;
    auto store_row = [&](int r, float m_v, float l_v, bool is_hi) {
        if (r >= total_q_rows) return;
        int qi = r >> 3;
        int gh = r & 7;
        int tok_idx = b * q_len + qi;
        int q_head = kv_head * 8 + gh;
        size_t base_h = (size_t)tok_idx * 16 + q_head;
        size_t split_off = base_h * num_splits + split_id;
        if (ds == 0 && t == 0) {
            splitk_lse[split_off * 2 + 0] = (m_v == -FLT_MAX) ? -FLT_MAX : (m_v * LN2);
            splitk_lse[split_off * 2 + 1] = l_v;
        }
        float inv_l = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
        float* o_dst = splitk_out + split_off * 256;
        #pragma unroll
        for (int nt = 0; nt < N8_TILES; ++nt) {
            int c0 = d_base + nt * 8 + 2 * t;
            o_dst[c0]     = (is_hi ? o_acc[nt][2] : o_acc[nt][0]) * inv_l;
            o_dst[c0 + 1] = (is_hi ? o_acc[nt][3] : o_acc[nt][1]) * inv_l;
        }
    };
    store_row(r_lo, m_lo, l_lo, false);
    store_row(r_hi, m_hi, l_hi, true);
}

// ============================================================================
// 6b. QSA Hybrid/Sparse Decode / Verify Split-K Tensor Core Attention
//     Handles mixed batches: dense for comp_g <= 512, top-512 groups + tail for comp_g > 512!
//     Grid: (num_splits, 2 [kv_head], B * q_len), Block: 128 threads (4 D-splits x 8 Q-heads!)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
qwen4_qsa_decode_hybrid_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B * q_len, 16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache, // [num_blocks, 16, 2, 256]
    const __nv_fp8_e4m3* __restrict__ v_cache, // [num_blocks, 16, 2, 256]
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ top_groups,    // [B * q_len, 512]
    float* __restrict__ splitk_out,
    float* __restrict__ splitk_lse,
    int B,
    int q_len,
    int max_blocks_per_seq,
    int num_splits
) {
    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..1
    int tok_idx = blockIdx.z; // 0..B*q_len-1
    int b = tok_idx / q_len;
    int qi = tok_idx - b * q_len;
    if (b >= B) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3 -> D-split (64 dims = 8 N8 tiles)
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7 (the 8 GQA Q-heads!)
    int t = lane & 3;
    int d_base = wid * 64;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __nv_bfloat16 (*sQ)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw); // [16][256], rows 0..7 active
    __nv_bfloat16 (*sK)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw + 16 * 256 * 2);
    __nv_bfloat16 (*sV)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(smem_raw + (16 + 32) * 256 * 2);
    __shared__ int32_t s_grp[8];

    constexpr float SCALE_LOG2E = 0.0625f * 1.4426950408889634f;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int ch = idx & 31;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < 8) {
            int q_head = kv_head * 8 + r;
            val = *reinterpret_cast<const uint4*>(q + ((size_t)tok_idx * 16 + q_head) * 256 + c8);
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                p[k] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(&sQ[r][swz256(r, ch)]) = val;
    }
    __syncthreads();

    int seq_len = seq_lens[b];
    int q_pos = seq_len - q_len + qi;
    int q_cnt = q_pos + 1;
    int comp_g = q_cnt >> 2;
    bool is_sparse = (comp_g > Qwen4Config::INDEX_GROUP_BUDGET);
    int tail_n = q_cnt & 3;
    int total_tiles32 = is_sparse ? (64 + (tail_n > 0 ? 1 : 0)) : ((q_cnt + 31) / 32);

    int tiles_per_split = (total_tiles32 + num_splits - 1) / num_splits;
    int tile_start = split_id * tiles_per_split;
    int tile_end = min(total_tiles32, tile_start + tiles_per_split);

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    const int32_t* tg_row = is_sparse ? (top_groups + (size_t)tok_idx * 512) : nullptr;
    int num_pages = (seq_len + 15) / 16;

    int ld_q_row = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int tile = tile_start; tile < tile_end; ++tile) {
        int valid_kv;
        if (!is_sparse) {
            int kv_start = tile * 32;
            valid_kv = min(32, q_cnt - kv_start);
            int pg0 = tile * 2;
            int pg1 = min(num_pages - 1, pg0 + 1);
            load_q4_kv32_dense_swizzled<128>(k_cache, v_cache, bt[pg0], bt[pg1], kv_head, valid_kv, sK, sV);
        } else if (tile < 64) {
            valid_kv = 32;
            if (tid < 8) s_grp[tid] = tg_row[tile * 8 + tid];
            __syncthreads();
            load_q4_kv32_sparse_swizzled<128>(k_cache, v_cache, bt, s_grp, -1, kv_head, 32, sK, sV);
        } else {
            valid_kv = tail_n;
            load_q4_kv32_sparse_swizzled<128>(k_cache, v_cache, bt, nullptr, comp_g * 4, kv_head, valid_kv, sK, sV);
        }
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_q_row][swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        float rmax_lo = -FLT_MAX;
        if (valid_kv < 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 >= valid_kv) s0[nt] = -FLT_MAX;
                if (c1 >= valid_kv) s1[nt] = -FLT_MAX;
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));

        float m_new_lo = fmaxf(m_lo, rmax_lo);
        float alpha_lo = (rmax_lo == -FLT_MAX) ? 1.0f : ((m_lo == -FLT_MAX) ? 0.0f : exp2f(m_lo - m_new_lo));

        float p0[4], p1[4];
        float rsum_lo = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p0[nt] = (s0[nt] == -FLT_MAX) ? 0.0f : exp2f(s0[nt] - m_new_lo);
            p1[nt] = (s1[nt] == -FLT_MAX) ? 0.0f : exp2f(s1[nt] - m_new_lo);
            rsum_lo += p0[nt] + p1[nt];
        }
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        m_lo = m_new_lo;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha_lo;
            o_acc[nt][1] *= alpha_lo;
        }

        uint32_t pa0 = pack_bf16x2(p0[0], p1[0]), pa1 = 0u;
        uint32_t pa2 = pack_bf16x2(p0[1], p1[1]), pa3 = 0u;
        uint32_t pb0 = pack_bf16x2(p0[2], p1[2]), pb1 = 0u;
        uint32_t pb2 = pack_bf16x2(p0[3], p1[3]), pb3 = 0u;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz256(lane, v_ch)]));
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

    constexpr float LN2 = 0.6931471805599453f;
    int q_head = kv_head * 8 + g;
    size_t base_h = (size_t)tok_idx * 16 + q_head;
    size_t split_off = base_h * num_splits + split_id;
    if (wid == 0 && t == 0) {
        splitk_lse[split_off * 2 + 0] = (m_lo == -FLT_MAX) ? -FLT_MAX : (m_lo * LN2);
        splitk_lse[split_off * 2 + 1] = l_lo;
    }
    float inv_l = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float* o_dst = splitk_out + split_off * 256;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + nt * 8 + 2 * t;
        o_dst[c0]     = o_acc[nt][0] * inv_l;
        o_dst[c0 + 1] = o_acc[nt][1] * inv_l;
    }
}

// Split-K Reduce + Fused Sigmoid Output Gate (`attn * sigmoid(gate)`)
__global__ void qwen4_qsa_decode_reduce_kernel(
    const float* __restrict__ splitk_out,
    const float* __restrict__ splitk_lse,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    int tok_idx = blockIdx.x;
    int q_head = blockIdx.y; // 0..15
    int d = threadIdx.x;     // 0..255

    size_t base_h = (size_t)tok_idx * 16 + q_head;
    const float* lse_base = splitk_lse + base_h * num_splits * 2;
    const float* out_base = splitk_out + base_h * num_splits * 256;

    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        float ms = lse_base[s * 2 + 0];
        if (ms > m_max) m_max = ms;
    }

    float acc = 0.0f;
    float l_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = lse_base[s * 2 + 0];
        float ls = lse_base[s * 2 + 1];
        if (ls > 0.0f && ms > -FLT_MAX * 0.5f) {
            float w = ls * expf(ms - m_max);
            l_sum += w;
            acc += w * out_base[(size_t)s * 256 + d];
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (gate != nullptr) {
        float g = __bfloat162float(gate[base_h * 256 + d]);
        val *= sigmoid_f(g);
    }
    out[base_h * 256 + d] = __float2bfloat16(val);
}

// ============================================================================
// 7a. QSA Prefill Dense Causal Tensor Core FA-2 (for rows with comp_g <= 512, i.e. q_pos <= 2050)
//     Grid: (ceil(max_q_len / 16), 2 [kv_head], B), Block: 512 threads (16 warps = 8 Q-heads x 2 D-halves!)
//     SMEM: 96 KB (fits sm_80..sm_120!)
// ============================================================================
__global__ void __launch_bounds__(512, 1)
qwen4_qsa_prefill_dense_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ out,
    int B,
    int max_blocks_per_seq,
    bool has_sparse_kernel
) {
    int q_tile = blockIdx.x;
    int kv_head = blockIdx.y; // 0..1
    int b = blockIdx.z;
    if (b >= B) return;

    int q_bos = cu_seqlens_q[b];
    int q_eos = cu_seqlens_q[b + 1];
    int q_len = q_eos - q_bos;
    int q_row_start = q_tile * 16;
    if (q_row_start >= q_len) return;
    int valid_q = min(16, q_len - q_row_start);

    int kv_len = kv_lens[b];
    int prefix_len = kv_len - q_len;
    constexpr int DENSE_MAX_POS = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX - 1; // 2050
    if (has_sparse_kernel && (prefix_len + q_row_start) > DENSE_MAX_POS) return;

    int tid = threadIdx.x; // 0..511
    int wid = tid >> 5;    // 0..15
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int gh = wid >> 1;     // 0..7 Q-head within GQA group
    int ds = wid & 1;      // 0..1 D-half (128 dims = 16 N8 tiles)
    int d_base = ds * 128;
    int q_head = kv_head * 8 + gh;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half (*sQ)[16][256] = reinterpret_cast<__half (*)[16][256]>(smem_raw);
    __half (*sK)[256]     = reinterpret_cast<__half (*)[256]>(smem_raw + 65536);
    __half (*sV)[256]     = reinterpret_cast<__half (*)[256]>(smem_raw + 65536 + 16384);

    // K_raw = true_K * 2^-8 -> pre-scale Q by SCALE_LOG2E * 16.0f, then scale scores by 16.0f!
    constexpr float Q_SCALE_X16 = 0.0625f * 1.4426950408889634f * 16.0f;
    int tid64 = ds * 32 + lane;
    for (int idx = tid64; idx < 16 * 32; idx += 64) {
        int r = idx >> 5;
        int ch = idx & 31;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < valid_q) {
            int tok = q_bos + q_row_start + r;
            uint4 qv = *reinterpret_cast<const uint4*>(q + ((size_t)tok * 16 + q_head) * 256 + c8);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* hp = reinterpret_cast<__half2*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(qp[k]);
                hp[k] = __floats2half2_rn(
                    fminf(fmaxf(f.x * Q_SCALE_X16, -65504.0f), 65504.0f),
                    fminf(fmaxf(f.y * Q_SCALE_X16, -65504.0f), 65504.0f));
            }
        }
        *reinterpret_cast<uint4*>(&sQ[gh][r][swz256(r, ch)]) = val;
    }
    __syncthreads();

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    int q_pos_lo = (g < valid_q) ? (prefix_len + q_row_start + g) : -1;
    int q_pos_hi = (g + 8 < valid_q) ? (prefix_len + q_row_start + g + 8) : -1;

    int max_kv_pos = min(kv_len, prefix_len + q_row_start + valid_q);
    if (has_sparse_kernel) max_kv_pos = min(max_kv_pos, DENSE_MAX_POS + 1);
    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    int num_pages = (kv_len + 15) / 16;

    int ld_q_row = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int kv_start = 0; kv_start < max_kv_pos; kv_start += 32) {
        int valid_kv = min(32, max_kv_pos - kv_start);
        int pg0 = kv_start >> 4;
        int pg1 = min(num_pages - 1, pg0 + 1);

        load_q4_kv32_dense_f16_swizzled<512>(k_cache, v_cache, bt[pg0], bt[pg1], kv_head, valid_kv, sK, sV);
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[gh][ld_q_row][swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s0[nt] *= 16.0f; s1[nt] *= 16.0f; s2[nt] *= 16.0f; s3[nt] *= 16.0f;
        }

        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        if ((kv_start + 31 > q_pos_lo) || (valid_kv < 32)) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 >= valid_kv || kv_start + c0 > q_pos_lo) s0[nt] = -FLT_MAX;
                if (c1 >= valid_kv || kv_start + c1 > q_pos_lo) s1[nt] = -FLT_MAX;
                if (c0 >= valid_kv || kv_start + c0 > q_pos_hi) s2[nt] = -FLT_MAX;
                if (c1 >= valid_kv || kv_start + c1 > q_pos_hi) s3[nt] = -FLT_MAX;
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
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // V_raw = true_V * 2^-8 -> scale P by 256.0f in FP16 ([0, 256], exact cancel!)
        uint32_t pa0 = pack_fp16x2(p0[0] * 256.0f, p1[0] * 256.0f), pa1 = pack_fp16x2(p2[0] * 256.0f, p3[0] * 256.0f);
        uint32_t pa2 = pack_fp16x2(p0[1] * 256.0f, p1[1] * 256.0f), pa3 = pack_fp16x2(p2[1] * 256.0f, p3[1] * 256.0f);
        uint32_t pb0 = pack_fp16x2(p0[2] * 256.0f, p1[2] * 256.0f), pb1 = pack_fp16x2(p2[2] * 256.0f, p3[2] * 256.0f);
        uint32_t pb2 = pack_fp16x2(p0[3] * 256.0f, p1[3] * 256.0f), pb3 = pack_fp16x2(p2[3] * 256.0f, p3[3] * 256.0f);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz256(lane, v_ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vb_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pb0), "r"(pb1), "r"(pb2), "r"(pb3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;

    auto write_elem = [&](int r, int q_pos_r, int col, float val) {
        if (r >= valid_q) return;
        if (has_sparse_kernel && q_pos_r > DENSE_MAX_POS) return;
        int tok = q_bos + q_row_start + r;
        size_t off = ((size_t)tok * 16 + q_head) * 256 + col;
        if (gate != nullptr) {
            val *= sigmoid_f(__bfloat162float(gate[off]));
        }
        out[off] = __float2bfloat16(val);
    };

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = d_base + nt * 8 + 2 * t;
        write_elem(g,     q_pos_lo, c0,     o_acc[nt][0] * inv_l_lo);
        write_elem(g,     q_pos_lo, c0 + 1, o_acc[nt][1] * inv_l_lo);
        write_elem(g + 8, q_pos_hi, c0,     o_acc[nt][2] * inv_l_hi);
        write_elem(g + 8, q_pos_hi, c0 + 1, o_acc[nt][3] * inv_l_hi);
    }
}

// ============================================================================
// 7b. QSA Prefill Sparse Tensor Core Attention (for rows with comp_g > 512, i.e. q_pos >= 2051)
//     Grid: (total_q, 2 [kv_head]), Block: 128 threads (4 D-splits x 8 Q-heads)
//     - 4-way D-split on BOTH Q@K^T (4x fewer MMAs!) and P@V!
//     - Q[8, 64] held permanently in registers qa[4][4] (zero sQ SMEM traffic in loop!)
//     - Private per-warp sTile[4][32][64] (16 KB) + double-buffered sS[2][4][8][32] (8 KB) = 24 KB SMEM
//       -> 6 blocks/SM occupancy (3x higher!), ONLY 1 __syncthreads() per tile, L1+L2 cached __ldg!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
qwen4_qsa_prefill_sparse_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ top_groups,
    __nv_bfloat16* __restrict__ out,
    int B,
    int max_blocks_per_seq
) {
    int tok = blockIdx.x;
    int kv_head = blockIdx.y; // 0..1

    int b = 0;
    while (b + 1 < B && cu_seqlens_q[b + 1] <= tok) ++b;
    int q_bos = cu_seqlens_q[b];
    int q_eos = cu_seqlens_q[b + 1];
    if (tok >= q_eos) return;
    int q_len = q_eos - q_bos;
    int prefix_len = kv_lens[b] - q_len;
    int q_pos = prefix_len + (tok - q_bos);
    int q_cnt = q_pos + 1;
    int comp_g = q_cnt >> 2;
    if (comp_g <= Qwen4Config::INDEX_GROUP_BUDGET) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3 -> D-split (64 dims = 8 N8 tiles = 4 K16 tiles)
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7 (8 GQA Q-heads)
    int t = lane & 3;
    int d_base = wid * 64;

    __shared__ __align__(16) __half sTile[4][32][64]; // 16 KB (4 KB/warp, private FP16!)
    __shared__ float sS[2][4][8][32];                 // 8 KB  (double-buffered partial Q@K^T)

    // Load warp's Q[0..7, d_base..d_base+63] as FP16 * (SCALE_LOG2E * 16.0f) -> permanent qa[4][4]!
    constexpr float Q_SCALE_X16 = 0.0625f * 1.4426950408889634f * 16.0f;
    #pragma unroll
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int r = idx >> 3;
        int ch = idx & 7;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < 8) {
            int q_head = kv_head * 8 + r;
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(
                q + ((size_t)tok * 16 + q_head) * 256 + d_base + (ch << 3)));
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* hp = reinterpret_cast<__half2*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(qp[k]);
                hp[k] = __floats2half2_rn(
                    fminf(fmaxf(f.x * Q_SCALE_X16, -65504.0f), 65504.0f),
                    fminf(fmaxf(f.y * Q_SCALE_X16, -65504.0f), 65504.0f));
            }
        }
        *reinterpret_cast<uint4*>(&sTile[wid][r][swz64(r, ch)]) = val;
    }
    __syncwarp();

    int ld_q_row = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    uint32_t qa[4][4];
    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        int ch = k16 * 2 + ld_q_half;
        uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &sTile[wid][ld_q_row][swz64(ld_q_row, ch)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(qa[k16][0]), "=r"(qa[k16][1]), "=r"(qa[k16][2]), "=r"(qa[k16][3])
                     : "r"(qa_addr));
    }
    __syncwarp();

    int tail_n = q_cnt & 3;
    int total_tiles32 = 64 + (tail_n > 0 ? 1 : 0);
    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    const int32_t* tg_row = top_groups + (size_t)tok * 512;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache);

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float o_acc[8][2];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; }

    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;
    int d_u4 = (d_base >> 4) + (lane & 3); // uint4 column index within 16 uint4s (=256 FP8s)

    #pragma unroll 1
    for (int tile = 0; tile < total_tiles32; ++tile) {
        int buf = tile & 1;
        int valid_kv = (tile < 64) ? 32 : tail_n;

        // Precompute warp's 4 KV uint4 offsets (32-bit index -> saves 4 regs!) ONCE for both K and V!
        uint32_t kv_off_u4[4];
        bool kv_valid[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = (it * 32 + lane) >> 2;
            kv_valid[it] = (r < valid_kv);
            if (kv_valid[it]) {
                int pblk, tok_in_blk;
                if (tile < 64) {
                    int grp = __ldg(&tg_row[tile * 8 + (r >> 2)]);
                    grp = min(max(grp, 0), comp_g - 1);
                    pblk = __ldg(&bt[grp >> 2]);
                    tok_in_blk = ((grp & 3) << 2) | (r & 3);
                } else {
                    int pos = comp_g * 4 + r;
                    pblk = __ldg(&bt[pos >> 4]);
                    tok_in_blk = pos & 15;
                }
                kv_off_u4[it] = (uint32_t)(((pblk * 16 + tok_in_blk) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 16 + d_u4);
            }
        }

        // 1) Load K[32, 64] -> bit-exact FP16 * 2^-8 (6 INT ops/word, 0 HMUL2!)
        int ch0 = (lane & 3) * 2;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = (it * 32 + lane) >> 2;
            uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
            if (kv_valid[it]) {
                uint4 kf = __ldg(k_u4 + kv_off_u4[it]);
                fp8x4_to_f16x2_raw(kf.x, ko0.x, ko0.y); fp8x4_to_f16x2_raw(kf.y, ko0.z, ko0.w);
                fp8x4_to_f16x2_raw(kf.z, ko1.x, ko1.y); fp8x4_to_f16x2_raw(kf.w, ko1.z, ko1.w);
            }
            *reinterpret_cast<uint4*>(&sTile[wid][r][swz64(r, ch0)])     = ko0;
            *reinterpret_cast<uint4*>(&sTile[wid][r][swz64(r, ch0 + 1)]) = ko1;
        }
        __syncwarp();

        // 2) Partial Q_w @ K_w^T: ONLY 4 K16-iters, native FP16 MMA!
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            int ch = k16 * 2 + ld_k_half;
            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sTile[wid][kr0][swz64(kr0, ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(d2), "+f"(d3)
                         : "r"(qa[k16][0]), "r"(qa[k16][1]), "r"(qa[k16][2]), "r"(qa[k16][3]), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(d2), "+f"(d3)
                         : "r"(qa[k16][0]), "r"(qa[k16][1]), "r"(qa[k16][2]), "r"(qa[k16][3]), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sTile[wid][kr1][swz64(kr1, ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(d2), "+f"(d3)
                         : "r"(qa[k16][0]), "r"(qa[k16][1]), "r"(qa[k16][2]), "r"(qa[k16][3]), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(d2), "+f"(d3)
                         : "r"(qa[k16][0]), "r"(qa[k16][1]), "r"(qa[k16][2]), "r"(qa[k16][3]), "r"(b2), "r"(b3));
        }

        // 3) Publish partial Q@K^T to sS[buf] AND load V[32, 64] -> FP16 * 2^-8 into sTile[wid]
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sS[buf][wid][g][nt * 8 + 2 * t]     = s0[nt];
            sS[buf][wid][g][nt * 8 + 2 * t + 1] = s1[nt];
        }
        __syncwarp();
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = (it * 32 + lane) >> 2;
            uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
            if (kv_valid[it]) {
                uint4 vf = __ldg(v_u4 + kv_off_u4[it]);
                fp8x4_to_f16x2_raw(vf.x, vo0.x, vo0.y); fp8x4_to_f16x2_raw(vf.y, vo0.z, vo0.w);
                fp8x4_to_f16x2_raw(vf.z, vo1.x, vo1.y); fp8x4_to_f16x2_raw(vf.w, vo1.z, vo1.w);
            }
            *reinterpret_cast<uint4*>(&sTile[wid][r][swz64(r, ch0)])     = vo0;
            *reinterpret_cast<uint4*>(&sTile[wid][r][swz64(r, ch0 + 1)]) = vo1;
        }
        __syncthreads(); // Only 1 block barrier per tile!

        // 4) Sum 4 D-splits (* 16.0f cancels Q*16 * K*2^-8 = 1.0!) + online softmax
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + 2 * t;
            s0[nt] = (sS[buf][0][g][c0]     + sS[buf][1][g][c0]     + sS[buf][2][g][c0]     + sS[buf][3][g][c0])     * 16.0f;
            s1[nt] = (sS[buf][0][g][c0 + 1] + sS[buf][1][g][c0 + 1] + sS[buf][2][g][c0 + 1] + sS[buf][3][g][c0 + 1]) * 16.0f;
        }

        float rmax_lo = -FLT_MAX;
        if (valid_kv < 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
                if (c0 >= valid_kv) s0[nt] = -FLT_MAX;
                if (c1 >= valid_kv) s1[nt] = -FLT_MAX;
                rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));

        float m_new_lo = fmaxf(m_lo, rmax_lo);
        float alpha_lo = (rmax_lo == -FLT_MAX) ? 1.0f : ((m_lo == -FLT_MAX) ? 0.0f : exp2f(m_lo - m_new_lo));

        float p0[4], p1[4];
        float rsum_lo = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p0[nt] = (s0[nt] == -FLT_MAX) ? 0.0f : exp2f(s0[nt] - m_new_lo);
            p1[nt] = (s1[nt] == -FLT_MAX) ? 0.0f : exp2f(s1[nt] - m_new_lo);
            rsum_lo += p0[nt] + p1[nt];
        }
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        m_lo = m_new_lo;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha_lo;
            o_acc[nt][1] *= alpha_lo;
        }

        // V_raw = true_V * 2^-8 -> scale P by 256.0f in FP16 ([0, 256], exact cancel!)
        uint32_t pa0 = pack_fp16x2(p0[0] * 256.0f, p1[0] * 256.0f), pa1 = 0u;
        uint32_t pa2 = pack_fp16x2(p0[1] * 256.0f, p1[1] * 256.0f), pa3 = 0u;
        uint32_t pb0 = pack_fp16x2(p0[2] * 256.0f, p1[2] * 256.0f), pb1 = 0u;
        uint32_t pb2 = pack_fp16x2(p0[3] * 256.0f, p1[3] * 256.0f), pb3 = 0u;

        // 5) P @ V_w (warp's private 64-dim slice in sTile[wid], native FP16 MMA!)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sTile[wid][lane][swz64(lane, nt)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vb_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(d2), "+f"(d3)
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(d2), "+f"(d3)
                         : "r"(pb0), "r"(pb1), "r"(pb2), "r"(pb3), "r"(b2), "r"(b3));
        }
        __syncwarp();
    }

    float inv_l = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    int q_head = kv_head * 8 + g;
    size_t base_off = ((size_t)tok * 16 + q_head) * 256;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = d_base + nt * 8 + 2 * t;
        float v0 = o_acc[nt][0] * inv_l;
        float v1 = o_acc[nt][1] * inv_l;
        if (gate != nullptr) {
            v0 *= sigmoid_f(__bfloat162float(gate[base_off + c0]));
            v1 *= sigmoid_f(__bfloat162float(gate[base_off + c0 + 1]));
        }
        out[base_off + c0]     = __float2bfloat16(v0);
        out[base_off + c0 + 1] = __float2bfloat16(v1);
    }
}

// ============================================================================
// 7c. QSA Prefill BQ=16 Union-Bitmask Sparse Tensor Core FA-2 (kv_len <= 65536)
//     Grid: (ceil(max_q_len / 16), 2 [kv_head], B), Block: 512 (16 warps = 8 Q-heads x 2 D-halves)
//     - Computes exact 16-query union of top_groups[tok, 512] in SMEM bitmask (~0.5 us)
//     - Loads each unique active KV group ONCE for all 16 queries (8x-12x less L2 KV traffic!)
//     - Fills all 16 M-rows of mma.m16n8k16 (2x Tensor Core efficiency!)
//     - Masks each query against its exact 512 selected groups + exact tail in ascending order!
// ============================================================================
__global__ void __launch_bounds__(512, 1)
qwen4_qsa_prefill_sparse_union_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_fp8_e4m3* __restrict__ k_cache,
    const __nv_fp8_e4m3* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ top_groups,
    __nv_bfloat16* __restrict__ out,
    int B,
    int max_blocks_per_seq
) {
    int q_tile = blockIdx.x;
    int kv_head = blockIdx.y; // 0..1
    int b = blockIdx.z;
    if (b >= B) return;

    int q_bos = cu_seqlens_q[b];
    int q_eos = cu_seqlens_q[b + 1];
    int q_len = q_eos - q_bos;
    int q_row_start = q_tile * 16;
    if (q_row_start >= q_len) return;
    int valid_q = min(16, q_len - q_row_start);

    int kv_len = kv_lens[b];
    int prefix_len = kv_len - q_len;
    constexpr int DENSE_MAX_POS = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX - 1; // 2050
    int last_q_pos = prefix_len + q_row_start + valid_q - 1;
    if (last_q_pos <= DENSE_MAX_POS) return;

    int tid = threadIdx.x; // 0..511
    int wid = tid >> 5;    // 0..15
    int lane = tid & 31;
    int g = lane >> 2;     // 0..7
    int t = lane & 3;
    int gh = wid >> 1;     // 0..7 Q-head within GQA group
    int ds = wid & 1;      // 0..1 D-half (128 dims = 16 N8 tiles)
    int d_base = ds * 128;
    int q_head = kv_head * 8 + gh;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half (*sQ)[16][256] = reinterpret_cast<__half (*)[16][256]>(smem_raw);
    __half (*sK)[256]     = reinterpret_cast<__half (*)[256]>(smem_raw + 65536);
    __half (*sV)[256]     = reinterpret_cast<__half (*)[256]>(smem_raw + 65536 + 16384);
    uint32_t* s_mask32    = reinterpret_cast<uint32_t*>(smem_raw + 98304);

    __shared__ int32_t s_tile_grp[8];
    __shared__ uint16_t s_tile_mask[8];
    __shared__ int32_t s_tile_cnt;
    __shared__ int32_t s_g_cursor;

    int max_comp_g = (last_q_pos + 1) >> 2;
    int mask_u32 = (max_comp_g + 1) >> 1;
    for (int i = tid; i < mask_u32; i += 512) s_mask32[i] = 0u;
    if (tid == 0) s_g_cursor = 0;

    // Load sQ[8][16][256] as FP16 * (SCALE_LOG2E * 16.0f)
    constexpr float Q_SCALE_X16 = 0.0625f * 1.4426950408889634f * 16.0f;
    int tid64 = ds * 32 + lane;
    for (int idx = tid64; idx < 16 * 32; idx += 64) {
        int r = idx >> 5;
        int ch = idx & 31;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < valid_q) {
            int tok = q_bos + q_row_start + r;
            uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + ((size_t)tok * 16 + q_head) * 256 + c8));
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __half2* hp = reinterpret_cast<__half2*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(qp[k]);
                hp[k] = __floats2half2_rn(
                    fminf(fmaxf(f.x * Q_SCALE_X16, -65504.0f), 65504.0f),
                    fminf(fmaxf(f.y * Q_SCALE_X16, -65504.0f), 65504.0f));
            }
        }
        *reinterpret_cast<uint4*>(&sQ[gh][r][swz256(r, ch)]) = val;
    }
    __syncthreads();

    // Scatter exact 16-query union bitmask into s_mask32 (512 threads -> <= 16 ops/thread!)
    for (int idx = tid; idx < valid_q * 512; idx += 512) {
        int r = idx >> 9;
        int k = idx & 511;
        int qp = prefix_len + q_row_start + r;
        if (qp > DENSE_MAX_POS) {
            int g_id = __ldg(&top_groups[(size_t)(q_bos + q_row_start + r) * 512 + k]);
            if ((unsigned)g_id < (unsigned)max_comp_g) {
                atomicOr(&s_mask32[g_id >> 1], (1u << r) << ((g_id & 1) << 4));
            }
        }
    }
    __syncthreads();

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }

    const int32_t* bt = block_tables + (size_t)b * max_blocks_per_seq;
    int ld_q_row = lane & 15;
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    // 1) Main sparse union loop: compact 8 active groups (32 KV tokens) per tile in ascending order!
    while (true) {
        if (wid == 0) {
            int cnt = 0;
            int cur = s_g_cursor;
            while (cur < max_comp_g && cnt < 8) {
                int g_id = cur + lane;
                uint16_t m16 = 0;
                if (g_id < max_comp_g) {
                    uint32_t w = s_mask32[g_id >> 1];
                    m16 = (uint16_t)((g_id & 1) ? (w >> 16) : (w & 0xFFFFu));
                }
                uint32_t ballot = __ballot_sync(0xFFFFFFFFu, m16 != 0);
                if (ballot == 0u) {
                    cur += 32;
                    continue;
                }
                int total_found = __popc(ballot);
                int need = 8 - cnt;
                if (total_found <= need) {
                    if (m16 != 0) {
                        int pos = cnt + __popc(ballot & ((1u << lane) - 1u));
                        s_tile_grp[pos] = g_id;
                        s_tile_mask[pos] = m16;
                    }
                    cnt += total_found;
                    cur += 32;
                } else {
                    int rank = __popc(ballot & ((1u << lane) - 1u));
                    if (m16 != 0 && rank < need) {
                        s_tile_grp[cnt + rank] = g_id;
                        s_tile_mask[cnt + rank] = m16;
                    }
                    int last_lane = (m16 != 0 && rank == need - 1) ? (lane + 1) : 0;
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        last_lane = max(last_lane, __shfl_xor_sync(0xFFFFFFFFu, last_lane, o));
                    }
                    cur += last_lane;
                    cnt = 8;
                }
            }
            if (lane == 0) {
                s_g_cursor = cur;
                s_tile_cnt = cnt;
            }
        }
        __syncthreads();

        int tile_grps = s_tile_cnt;
        if (tile_grps == 0) break;
        int valid_kv = tile_grps * 4;

        // Coalesced 1-uint4-per-thread load of K[32, 256] and V[32, 256] (exact 256B rows!)
        {
            int r = tid >> 4;
            int c16 = (tid & 15) << 4;
            int ch0 = (tid & 15) * 2;
            uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
            uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
            if (r < valid_kv) {
                int g_id = s_tile_grp[r >> 2];
                int pblk = __ldg(&bt[g_id >> 2]);
                int tok_in_blk = ((g_id & 3) << 2) | (r & 3);
                size_t off = (((size_t)pblk * 16 + tok_in_blk) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 256 + c16;
                uint4 kf = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                uint4 vf = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                fp8x4_to_f16x2_raw(kf.x, ko0.x, ko0.y); fp8x4_to_f16x2_raw(kf.y, ko0.z, ko0.w);
                fp8x4_to_f16x2_raw(kf.z, ko1.x, ko1.y); fp8x4_to_f16x2_raw(kf.w, ko1.z, ko1.w);
                fp8x4_to_f16x2_raw(vf.x, vo0.x, vo0.y); fp8x4_to_f16x2_raw(vf.y, vo0.z, vo0.w);
                fp8x4_to_f16x2_raw(vf.z, vo1.x, vo1.y); fp8x4_to_f16x2_raw(vf.w, vo1.z, vo1.w);
            }
            *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0)])     = ko0;
            *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0 + 1)]) = ko1;
            *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0)])     = vo0;
            *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0 + 1)]) = vo1;
        }
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[gh][ld_q_row][swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int g_slot = nt * 2 + (t >> 1);
            uint16_t m16 = (g_slot < tile_grps) ? s_tile_mask[g_slot] : 0;
            s0[nt] *= 16.0f; s1[nt] *= 16.0f; s2[nt] *= 16.0f; s3[nt] *= 16.0f;
            if (!((m16 >> g) & 1u)) {
                s0[nt] = -FLT_MAX;
                s1[nt] = -FLT_MAX;
            }
            if (!((m16 >> (g + 8)) & 1u)) {
                s2[nt] = -FLT_MAX;
                s3[nt] = -FLT_MAX;
            }
            rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
            rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        uint32_t pa0 = pack_fp16x2(p0[0] * 256.0f, p1[0] * 256.0f), pa1 = pack_fp16x2(p2[0] * 256.0f, p3[0] * 256.0f);
        uint32_t pa2 = pack_fp16x2(p0[1] * 256.0f, p1[1] * 256.0f), pa3 = pack_fp16x2(p2[1] * 256.0f, p3[1] * 256.0f);
        uint32_t pb0 = pack_fp16x2(p0[2] * 256.0f, p1[2] * 256.0f), pb1 = pack_fp16x2(p2[2] * 256.0f, p3[2] * 256.0f);
        uint32_t pb2 = pack_fp16x2(p0[3] * 256.0f, p1[3] * 256.0f), pb3 = pack_fp16x2(p2[3] * 256.0f, p3[3] * 256.0f);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz256(lane, v_ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vb_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pb0), "r"(pb1), "r"(pb2), "r"(pb3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    // 2) Single combined tail tile covering all incomplete-group tokens [comp_g[r]*4 .. q_pos[r]] (span <= 19 <= 32!)
    int first_sparse_r = max(0, (DENSE_MAX_POS + 1) - (prefix_len + q_row_start));
    int tail_start = ((prefix_len + q_row_start + first_sparse_r + 1) >> 2) * 4;
    int tail_span = (last_q_pos + 1) - tail_start;
    if (tail_span > 0) {
        {
            int r = tid >> 4;
            int c16 = (tid & 15) << 4;
            int ch0 = (tid & 15) * 2;
            uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
            uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
            if (r < tail_span) {
                int pos = tail_start + r;
                int pblk = __ldg(&bt[pos >> 4]);
                int tok_in_blk = pos & 15;
                size_t off = (((size_t)pblk * 16 + tok_in_blk) * Qwen4Config::ATTN_KV_HEADS + kv_head) * 256 + c16;
                uint4 kf = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                uint4 vf = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                fp8x4_to_f16x2_raw(kf.x, ko0.x, ko0.y); fp8x4_to_f16x2_raw(kf.y, ko0.z, ko0.w);
                fp8x4_to_f16x2_raw(kf.z, ko1.x, ko1.y); fp8x4_to_f16x2_raw(kf.w, ko1.z, ko1.w);
                fp8x4_to_f16x2_raw(vf.x, vo0.x, vo0.y); fp8x4_to_f16x2_raw(vf.y, vo0.z, vo0.w);
                fp8x4_to_f16x2_raw(vf.z, vo1.x, vo1.y); fp8x4_to_f16x2_raw(vf.w, vo1.z, vo1.w);
            }
            *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0)])     = ko0;
            *reinterpret_cast<uint4*>(&sK[r][swz256(r, ch0 + 1)]) = ko1;
            *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0)])     = vo0;
            *reinterpret_cast<uint4*>(&sV[r][swz256(r, ch0 + 1)]) = vo1;
        }
        __syncthreads();

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[gh][ld_q_row][swz256(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][swz256(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][swz256(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        int q_pos_lo = (g < valid_q) ? (prefix_len + q_row_start + g) : -1;
        int q_pos_hi = (g + 8 < valid_q) ? (prefix_len + q_row_start + g + 8) : -1;
        int tlo_min = (q_pos_lo > DENSE_MAX_POS) ? (((q_pos_lo + 1) >> 2) * 4) : (last_q_pos + 1);
        int thi_min = (q_pos_hi > DENSE_MAX_POS) ? (((q_pos_hi + 1) >> 2) * 4) : (last_q_pos + 1);

        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
            int p0_kv = tail_start + c0, p1_kv = tail_start + c1;
            s0[nt] *= 16.0f; s1[nt] *= 16.0f; s2[nt] *= 16.0f; s3[nt] *= 16.0f;
            if (c0 >= tail_span || p0_kv < tlo_min || p0_kv > q_pos_lo) s0[nt] = -FLT_MAX;
            if (c1 >= tail_span || p1_kv < tlo_min || p1_kv > q_pos_lo) s1[nt] = -FLT_MAX;
            if (c0 >= tail_span || p0_kv < thi_min || p0_kv > q_pos_hi) s2[nt] = -FLT_MAX;
            if (c1 >= tail_span || p1_kv < thi_min || p1_kv > q_pos_hi) s3[nt] = -FLT_MAX;
            rmax_lo = fmaxf(rmax_lo, fmaxf(s0[nt], s1[nt]));
            rmax_hi = fmaxf(rmax_hi, fmaxf(s2[nt], s3[nt]));
        }
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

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
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

        l_lo = l_lo * alpha_lo + rsum_lo;
        l_hi = l_hi * alpha_hi + rsum_hi;
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        uint32_t pa0 = pack_fp16x2(p0[0] * 256.0f, p1[0] * 256.0f), pa1 = pack_fp16x2(p2[0] * 256.0f, p3[0] * 256.0f);
        uint32_t pa2 = pack_fp16x2(p0[1] * 256.0f, p1[1] * 256.0f), pa3 = pack_fp16x2(p2[1] * 256.0f, p3[1] * 256.0f);
        uint32_t pb0 = pack_fp16x2(p0[2] * 256.0f, p1[2] * 256.0f), pb1 = pack_fp16x2(p2[2] * 256.0f, p3[2] * 256.0f);
        uint32_t pb2 = pack_fp16x2(p0[3] * 256.0f, p1[3] * 256.0f), pb3 = pack_fp16x2(p2[3] * 256.0f, p3[3] * 256.0f);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][swz256(lane, v_ch)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vb_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                         : "r"(pb0), "r"(pb1), "r"(pb2), "r"(pb3), "r"(b2), "r"(b3));
        }
    }

    float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    int q_pos_lo = (g < valid_q) ? (prefix_len + q_row_start + g) : -1;
    int q_pos_hi = (g + 8 < valid_q) ? (prefix_len + q_row_start + g + 8) : -1;

    auto write_elem = [&](int r, int q_pos_r, int col, float val) {
        if (r >= valid_q || q_pos_r <= DENSE_MAX_POS) return;
        int tok = q_bos + q_row_start + r;
        size_t off = ((size_t)tok * 16 + q_head) * 256 + col;
        if (gate != nullptr) {
            val *= sigmoid_f(__bfloat162float(gate[off]));
        }
        out[off] = __float2bfloat16(val);
    };

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c0 = d_base + nt * 8 + 2 * t;
        write_elem(g,     q_pos_lo, c0,     o_acc[nt][0] * inv_l_lo);
        write_elem(g,     q_pos_lo, c0 + 1, o_acc[nt][1] * inv_l_lo);
        write_elem(g + 8, q_pos_hi, c0,     o_acc[nt][2] * inv_l_hi);
        write_elem(g + 8, q_pos_hi, c0 + 1, o_acc[nt][3] * inv_l_hi);
    }
}

} // namespace

void qwen4_qsa_qkv_prep_and_kv_write_launch(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* positions,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    const int32_t* slot_mapping,
    int T,
    float eps,
    cudaStream_t stream,
    const int32_t* commit_lens_minus1,
    int q_len_for_mask,
    const int32_t* mrope_pos,
    const int32_t* state_slots,
    const int32_t* slot_mrope_delta,
    int q_len_for_slot
) {
    if (T <= 0) return;
    int n_heads = (q_out == nullptr) ? Qwen4Config::ATTN_KV_HEADS : (Qwen4Config::ATTN_Q_HEADS + Qwen4Config::ATTN_KV_HEADS);
    dim3 grid(n_heads, T);
    qwen4_qsa_qkv_prep_and_kv_write_kernel<<<grid, 256, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, rope_cos, rope_sin, positions,
        q_out, gate_out, k_cache, v_cache, slot_mapping, T, eps,
        commit_lens_minus1, q_len_for_mask,
        mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
}

void qwen4_qsa_indexer_q_prep_launch(
    const __nv_bfloat16* iqk,
    const __nv_bfloat16* iq_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* positions,
    __nv_bfloat16* iq_out,
    int T,
    float eps,
    cudaStream_t stream,
    const int32_t* mrope_pos,
    const int32_t* state_slots,
    const int32_t* slot_mrope_delta,
    int q_len_for_slot
) {
    if (T <= 0) return;
    dim3 grid(Qwen4Config::INDEX_Q_HEADS, T);
    qwen4_qsa_indexer_q_prep_kernel<<<grid, 128, 0, stream>>>(
        iqk, iq_norm_w, rope_cos, rope_sin, positions, iq_out, T, eps,
        mrope_pos, state_slots, slot_mrope_delta, q_len_for_slot);
}

void qwen4_qsa_indexer_k_prefill_launch(
    const __nv_bfloat16* iqk,
    const __nv_bfloat16* ik_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* block_tables,
    const int32_t* state_slots,
    const int32_t* cu_seqlens_q,
    const int32_t* kv_lens,
    __nv_bfloat16* index_k_cache,
    __nv_bfloat16* index_k_tail,
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    float eps,
    cudaStream_t stream,
    const int32_t* mrope_pos,
    int32_t* qsa_tail_mrope_pos
) {
    if (B <= 0 || max_q_len <= 0) return;
    int max_new_groups = (max_q_len + 3) / 4;
    if (max_new_groups > 0) {
        dim3 gg(max_new_groups, B);
        qwen4_qsa_indexer_k_prefill_groups_kernel<<<gg, 128, 0, stream>>>(
            iqk, ik_norm_w, rope_cos, rope_sin, block_tables, state_slots,
            cu_seqlens_q, kv_lens, index_k_tail, index_k_cache, B, max_blocks_per_seq, eps,
            mrope_pos, qsa_tail_mrope_pos);
    }
    qwen4_qsa_indexer_k_prefill_tail_kernel<<<B, 128, 0, stream>>>(
        iqk, state_slots, cu_seqlens_q, kv_lens, index_k_tail, B, mrope_pos, qsa_tail_mrope_pos);
}

void qwen4_qsa_indexer_k_decode_verify_launch(
    const __nv_bfloat16* iqk,
    const __nv_bfloat16* ik_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* block_tables,
    const int32_t* state_slots,
    const int32_t* seq_lens,
    __nv_bfloat16* index_k_cache,
    __nv_bfloat16* index_k_tail,
    __nv_bfloat16* verify_ik_raw,
    int B,
    int q_len,
    int max_blocks_per_seq,
    bool commit_inplace,
    float eps,
    cudaStream_t stream,
    const int32_t* active_lens,
    const int32_t* prefix_lens_before,
    const int32_t* slot_mrope_delta,
    int32_t* qsa_tail_mrope_pos
) {
    if (B <= 0 || q_len <= 0) return;
    qwen4_qsa_indexer_k_decode_verify_kernel<<<B, 128, 0, stream>>>(
        iqk, ik_norm_w, rope_cos, rope_sin, block_tables, state_slots, seq_lens,
        index_k_cache, index_k_tail, verify_ik_raw, B, q_len, max_blocks_per_seq,
        commit_inplace, eps, active_lens, prefix_lens_before,
        slot_mrope_delta, qsa_tail_mrope_pos);
}

void qwen4_qsa_indexer_commit_tail_launch(
    __nv_bfloat16* const* index_k_tail_ptrs,
    const __nv_bfloat16* const* verify_ik_ptrs,
    const int32_t* state_slots,
    const int32_t* seq_lens_before,
    const int32_t* commit_lens,
    int B,
    int q_len,
    cudaStream_t stream,
    int32_t* const* qsa_tail_mrope_pos_ptrs
) {
    if (B <= 0 || q_len <= 0) return;
    dim3 grid(Qwen4Config::NUM_QSA_LAYERS, B);
    qwen4_qsa_indexer_commit_tail_kernel<<<grid, 128, 0, stream>>>(
        index_k_tail_ptrs, verify_ik_ptrs, state_slots, seq_lens_before, commit_lens, B, q_len,
        qsa_tail_mrope_pos_ptrs);
}

void qwen4_qsa_select_topk_groups_launch(
    const __nv_bfloat16* iq,
    const __nv_bfloat16* index_k_cache,
    const int32_t* block_tables,
    const int32_t* q_seq_idx,
    const int32_t* q_positions,
    float* score_scratch,
    int32_t* top_groups_out,
    int total_q,
    int uniform_q_len,
    int max_blocks_per_seq,
    int max_groups_stride,
    cudaStream_t stream
) {
    if (total_q <= 0 || max_groups_stride <= Qwen4Config::INDEX_GROUP_BUDGET) return;

    if (total_q > 32 && (q_seq_idx != nullptr || uniform_q_len >= 16)) {
        dim3 gs((max_groups_stride + 31) / 32, (total_q + 15) / 16);
        qwen4_qsa_score_groups_tc_kernel<<<gs, 128, 0, stream>>>(
            iq, index_k_cache, block_tables, q_seq_idx, q_positions, score_scratch,
            total_q, uniform_q_len, max_blocks_per_seq, max_groups_stride);
    } else {
        dim3 gs((max_groups_stride + 127) / 128, total_q);
        qwen4_qsa_score_groups_warp_kernel<<<gs, 256, 0, stream>>>(
            iq, index_k_cache, block_tables, q_seq_idx, q_positions, score_scratch,
            total_q, uniform_q_len, max_blocks_per_seq, max_groups_stride);
    }

    qwen4_qsa_topk512_kernel<<<total_q, 256, 0, stream>>>(
        score_scratch, q_positions, top_groups_out, total_q, max_groups_stride);
}

void qwen4_qsa_attn_decode_fp8_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    float* splitk_out,
    float* splitk_lse,
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    cudaStream_t stream
) {
    if (B <= 0 || q_len <= 0) return;

    static bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_dense_splitk_kernel<4, 2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_dense_splitk_kernel<4, 2>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_dense_splitk_kernel<2, 2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_dense_splitk_kernel<2, 2>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_dense_splitk_kernel<1, 4>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_decode_hybrid_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        smem_configured = true;
    }

    int target_ctas = gpu_sm_count() * 2;
    int num_splits = 1;

    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX; // 2051
    if (max_seq_len_hint <= DENSE_MAX_LEN || top_groups == nullptr) {
        int total_tiles32 = max(1, (max_seq_len_hint + 31) / 32);
        int base_ctas = B * Qwen4Config::ATTN_KV_HEADS;
        num_splits = max(1, min(64, min(total_tiles32, (target_ctas + base_ctas - 1) / base_ctas)));

        dim3 grid(num_splits, Qwen4Config::ATTN_KV_HEADS, B);
        if (q_len <= 2) {
            size_t smem = (size_t)(16 + 32 + 32) * 256 * 2; // 40 KB
            qwen4_qsa_decode_dense_splitk_kernel<1, 4><<<grid, 128, smem, stream>>>(
                q, k_cache, v_cache, block_tables, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        } else if (q_len <= 4) {
            size_t smem = (size_t)(32 + 32 + 32) * 256 * 2; // 48 KB
            qwen4_qsa_decode_dense_splitk_kernel<2, 2><<<grid, 128, smem, stream>>>(
                q, k_cache, v_cache, block_tables, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        } else {
            size_t smem = (size_t)(64 + 32 + 32) * 256 * 2; // 64 KB
            qwen4_qsa_decode_dense_splitk_kernel<4, 2><<<grid, 256, smem, stream>>>(
                q, k_cache, v_cache, block_tables, seq_lens,
                splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
        }
    } else {
        int total_tiles32 = 65; // at most 64 sparse tiles (2048 tokens) + 1 tail tile (<= 3 tokens)
        // Keep num_splits independent of q_len so speculative verify (q_len>1) and base decode (q_len=1)
        // accumulate sparse attention tiles in the exact same split-K reduction order (bit-exact parity!).
        int base_ctas = B * Qwen4Config::ATTN_KV_HEADS * 2;
        num_splits = max(1, min(32, min(total_tiles32, (target_ctas + base_ctas - 1) / base_ctas)));

        dim3 grid(num_splits, Qwen4Config::ATTN_KV_HEADS, B * q_len);
        size_t smem = (size_t)(16 + 32 + 32) * 256 * 2; // 40 KB
        qwen4_qsa_decode_hybrid_splitk_kernel<<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, block_tables, seq_lens, top_groups,
            splitk_out, splitk_lse, B, q_len, max_blocks_per_seq, num_splits);
    }

    dim3 rgrid(B * q_len, Qwen4Config::ATTN_Q_HEADS);
    qwen4_qsa_decode_reduce_kernel<<<rgrid, 256, 0, stream>>>(
        splitk_out, splitk_lse, gate, out, num_splits);
}

void qwen4_qsa_attn_prefill_fp8_launch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_fp8_e4m3* k_cache,
    const __nv_fp8_e4m3* v_cache,
    const int32_t* block_tables,
    const int32_t* cu_seqlens_q,
    const int32_t* kv_lens,
    const int32_t* top_groups,
    __nv_bfloat16* out,
    int B,
    int max_q_len,
    int max_kv_len_hint,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (B <= 0 || max_q_len <= 0) return;

    static bool prefill_smem_configured = false;
    static int union_max_dyn_smem = 98304;
    if (!prefill_smem_configured) {
        int dev = 0;
        int max_optin_smem = 98304;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_prefill_dense_fp8_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_prefill_dense_fp8_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        cudaFuncAttributes union_attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&union_attr, qwen4_qsa_prefill_sparse_union_fp8_kernel));
        int avail_union_dyn = std::max(0, (max_optin_smem - static_cast<int>(union_attr.sharedSizeBytes)) & ~15);
        union_max_dyn_smem = std::min(135168, avail_union_dyn);
        if (union_max_dyn_smem >= 98304) {
            CUDA_CHECK(cudaFuncSetAttribute(
                qwen4_qsa_prefill_sparse_union_fp8_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize, union_max_dyn_smem));
            CUDA_CHECK(cudaFuncSetAttribute(
                qwen4_qsa_prefill_sparse_union_fp8_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        }
        CUDA_CHECK(cudaFuncSetAttribute(
            qwen4_qsa_prefill_sparse_fp8_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        prefill_smem_configured = true;
    }

    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX; // 2051
    bool need_sparse = (max_kv_len_hint > DENSE_MAX_LEN && top_groups != nullptr);

    // 1) Dense FA-2 kernel covers all tokens with q_pos <= 2050
    dim3 gd((max_q_len + 15) / 16, Qwen4Config::ATTN_KV_HEADS, B);
    qwen4_qsa_prefill_dense_fp8_kernel<<<gd, 512, 98304, stream>>>(
        q, gate, k_cache, v_cache, block_tables, cu_seqlens_q, kv_lens,
        out, B, max_blocks_per_seq, need_sparse);

    // 2) Sparse Tensor Core kernel covers all tokens with q_pos >= 2051:
    //    - BQ=16 Union-Bitmask FA-2 when kv_len <= 65536 AND SMEM fits on current GPU (163KB on sm_80/90, 99KB on sm_86/89/120)
    //    - Single-token fallback otherwise
    if (need_sparse) {
        int max_groups_hint = (max_kv_len_hint + 3) / 4;
        size_t mask_bytes = (((size_t)(max_groups_hint + 1) / 2) * 4 + 255) & ~255ULL;
        size_t smem = 98304ULL + mask_bytes;
        if (max_groups_hint <= 16384 && smem <= static_cast<size_t>(union_max_dyn_smem)) {
            qwen4_qsa_prefill_sparse_union_fp8_kernel<<<gd, 512, smem, stream>>>(
                q, gate, k_cache, v_cache, block_tables, cu_seqlens_q, kv_lens,
                top_groups, out, B, max_blocks_per_seq);
        } else {
            int total_q_upper = B * max_q_len;
            dim3 gs(total_q_upper, Qwen4Config::ATTN_KV_HEADS);
            qwen4_qsa_prefill_sparse_fp8_kernel<<<gs, 128, 0, stream>>>(
                q, gate, k_cache, v_cache, block_tables, cu_seqlens_q, kv_lens,
                top_groups, out, B, max_blocks_per_seq);
        }
    }
}

} // namespace amperegen
