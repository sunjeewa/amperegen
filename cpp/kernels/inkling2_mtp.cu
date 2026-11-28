#include "model/inkling2_mtp.hpp"
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cmath>
#include <cfloat>

namespace amperegen {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* sw) {
    // sw has 9 floats: [0..7] warp partials, [8] broadcast total (zero WAR race across consecutive calls)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) sw[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < 8) ? sw[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) sw[8] = out;
    }
    __syncthreads();
    return sw[8];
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

// On-the-fly NeoX RoPE frequency for dim pair i in [0..63] with theta = 1e6
__device__ __forceinline__ void mtp_rope_sincos(int pos, int i, float& s, float& c) {
    // inv_freq[i] = 1e6^(-2*i / 128) = expf(-ln(1e6) * i / 64)
    constexpr float NEG_LN_THETA_DIV_64 = -0.21586735398827656f; // -ln(1e6) / 64
    float freq = (float)pos * expf(NEG_LN_THETA_DIV_64 * (float)i);
    __sincosf(freq, &s, &c);
}

// ============================================================================
// 1. Mix 4 Target Captures [T, 4, 2304] with fuse_alpha[row, 0..3] + RMSNorm
// ============================================================================
__global__ void inkling2_mtp_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ targets, // [T, 4, 2304]
    const float* __restrict__ alpha4,          // [4]
    const __nv_bfloat16* __restrict__ norm_w,  // [2304]
    __nv_bfloat16* __restrict__ out,           // [T, 2304]
    int T
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE; // 2304 = 256 * 9
    constexpr int EPT = H / 256;
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    const __nv_bfloat16* base = targets + (size_t)t * 4 * H;
    float vals[EPT];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        float v = a0 * __bfloat162float(base[0 * H + c]) +
                  a1 * __bfloat162float(base[1 * H + c]) +
                  a2 * __bfloat162float(base[2 * H + c]) +
                  a3 * __bfloat162float(base[3 * H + c]);
        vals[i] = v;
        sq += v * v;
    }
    __shared__ float sw[9];
    float ir = rsqrtf(block_sum_256(sq, sw) * (1.0f / (float)H) + Inkling2Config::RMS_NORM_EPS);
    __nv_bfloat16* dst = out + (size_t)t * H;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2bfloat16(vals[i] * ir * __bfloat162float(norm_w[c]));
    }
}

// ============================================================================
// 2. Store f_rnn [max_slots, 2304] from last committed token of each sequence
//    If commit_lens != nullptr: row = b * block_size + (commit_lens[b] - 1)
//    Else (prefill): row = last_indices[b]
// ============================================================================
__global__ void inkling2_mtp_store_f_rnn_kernel(
    const __nv_bfloat16* __restrict__ targets, // [total_T, 4, 2304]
    const float* __restrict__ alpha4,          // [4] (fuse_alpha row 3)
    const __nv_bfloat16* __restrict__ norm_w,  // [2304] (markov_head.dflare_norm)
    const int32_t* __restrict__ state_slots,   // [B]
    const int32_t* __restrict__ commit_lens,   // [B] (nullable -> use last_indices)
    const int32_t* __restrict__ last_indices,  // [B] (nullable -> use commit_lens)
    __nv_bfloat16* __restrict__ f_rnn_buf,     // [max_slots, 2304]
    int B,
    int block_size
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int EPT = H / 256;
    int b = blockIdx.x;
    if (b >= B) return;
    int slot = state_slots[b];
    if (slot < 0) return;

    int row = 0;
    if (commit_lens != nullptr) {
        int c = commit_lens[b];
        if (c <= 0) return;
        row = b * block_size + (c - 1);
    } else {
        row = last_indices[b];
    }

    int tid = threadIdx.x;
    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    const __nv_bfloat16* base = targets + (size_t)row * 4 * H;
    float vals[EPT];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        float v = a0 * __bfloat162float(base[0 * H + c]) +
                  a1 * __bfloat162float(base[1 * H + c]) +
                  a2 * __bfloat162float(base[2 * H + c]) +
                  a3 * __bfloat162float(base[3 * H + c]);
        vals[i] = v;
        sq += v * v;
    }
    __shared__ float sw[9];
    float ir = rsqrtf(block_sum_256(sq, sw) * (1.0f / (float)H) + Inkling2Config::RMS_NORM_EPS);
    __nv_bfloat16* dst = f_rnn_buf + (size_t)slot * H;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2bfloat16(vals[i] * ir * __bfloat162float(norm_w[c]));
    }
}

// ============================================================================
// 3. Context KV Write: k_norm_ctx + NeoX RoPE (theta=1e6) -> SWA BF16 ring (L=0,2)
//    OR Global Paged FP8 KV (L=1). Honors optional commit_lens for verify!
//    Grid: (num_tokens), Block: 256 threads (8 warps = 8 KV heads!)
// ============================================================================
template <bool IS_LOCAL>
__global__ void inkling2_mtp_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ ctx_kv,   // [num_tokens, 2048] ([K(1024), V(1024)])
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const int32_t* __restrict__ positions,      // [num_tokens]
    const int32_t* __restrict__ state_slots,    // local: [num_tokens] (if commit_lens==null) or [B]
    const int32_t* __restrict__ slot_mapping,   // global: [num_tokens] paged KV slot
    const int32_t* __restrict__ commit_lens,    // optional [B]
    __nv_bfloat16* __restrict__ swa_k_bf16,     // local: [max_slots, 1024, 8, 128]
    __nv_bfloat16* __restrict__ swa_v_bf16,
    __nv_fp8_e4m3* __restrict__ glob_k_fp8,     // global: [num_blocks, 16, 8, 128]
    __nv_fp8_e4m3* __restrict__ glob_v_fp8,
    int num_tokens,
    int block_size
) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    int slot = -1;
    if (commit_lens != nullptr && block_size > 0) {
        int b = tok / block_size;
        int col = tok - b * block_size;
        if (col >= commit_lens[b]) return;
        if constexpr (IS_LOCAL) slot = state_slots[b];
    } else {
        if constexpr (IS_LOCAL) slot = state_slots[tok];
    }
    if constexpr (IS_LOCAL) {
        if (slot < 0) return;
    }

    int kvh = threadIdx.x >> 5;  // 0..7
    int lane = threadIdx.x & 31; // 0..31 -> handles pair (lane, lane+64) AND (lane+32, lane+96)!
    int pos = positions[tok];

    const __nv_bfloat16* k_src = ctx_kv + (size_t)tok * 2048 + kvh * 128;
    const __nv_bfloat16* v_src = ctx_kv + (size_t)tok * 2048 + 1024 + kvh * 128;

    float k0 = __bfloat162float(k_src[lane]);
    float k1 = __bfloat162float(k_src[lane + 32]);
    float k2 = __bfloat162float(k_src[lane + 64]);
    float k3 = __bfloat162float(k_src[lane + 96]);

    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    float ir = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + Inkling2Config::RMS_NORM_EPS);

    k0 *= ir * __bfloat162float(k_norm_w[lane]);
    k1 *= ir * __bfloat162float(k_norm_w[lane + 32]);
    k2 *= ir * __bfloat162float(k_norm_w[lane + 64]);
    k3 *= ir * __bfloat162float(k_norm_w[lane + 96]);

    // NeoX RoPE: pair (i, i + 64) for i = lane and i = lane + 32
    float s0, c0, s1, c1;
    mtp_rope_sincos(pos, lane, s0, c0);
    mtp_rope_sincos(pos, lane + 32, s1, c1);

    float rk0 = k0 * c0 - k2 * s0;
    float rk2 = k2 * c0 + k0 * s0;
    float rk1 = k1 * c1 - k3 * s1;
    float rk3 = k3 * c1 + k1 * s1;

    if constexpr (IS_LOCAL) {
        int rpos = pos & (Inkling2Config::MTP_SWA_WINDOW - 1);
        size_t base = (((size_t)slot * Inkling2Config::MTP_SWA_WINDOW + rpos) * 8 + kvh) * 128;
        swa_k_bf16[base + lane]      = __float2bfloat16(rk0);
        swa_k_bf16[base + lane + 32] = __float2bfloat16(rk1);
        swa_k_bf16[base + lane + 64] = __float2bfloat16(rk2);
        swa_k_bf16[base + lane + 96] = __float2bfloat16(rk3);
        swa_v_bf16[base + lane]      = v_src[lane];
        swa_v_bf16[base + lane + 32] = v_src[lane + 32];
        swa_v_bf16[base + lane + 64] = v_src[lane + 64];
        swa_v_bf16[base + lane + 96] = v_src[lane + 96];
    } else {
        int pslot = slot_mapping[tok];
        if (pslot < 0) return;
        size_t base = ((size_t)pslot * 8 + kvh) * 128;
        glob_k_fp8[base + lane]      = __nv_fp8_e4m3(rk0);
        glob_k_fp8[base + lane + 32] = __nv_fp8_e4m3(rk1);
        glob_k_fp8[base + lane + 64] = __nv_fp8_e4m3(rk2);
        glob_k_fp8[base + lane + 96] = __nv_fp8_e4m3(rk3);
        glob_v_fp8[base + lane]      = __nv_fp8_e4m3(__bfloat162float(v_src[lane]));
        glob_v_fp8[base + lane + 32] = __nv_fp8_e4m3(__bfloat162float(v_src[lane + 32]));
        glob_v_fp8[base + lane + 64] = __nv_fp8_e4m3(__bfloat162float(v_src[lane + 64]));
        glob_v_fp8[base + lane + 96] = __nv_fp8_e4m3(__bfloat162float(v_src[lane + 96]));
    }
}

// ============================================================================
// 4. Draft Block Embed + Positions:
//    slot 0 = embed_norm(embed_weight[anchor[b]]), slots 1..7 = mask_embed
//    Also sets d_draft_pos[b*8 + q] = prefix_len[b] + q and d_out_candidates[b*8 + 0] = anchor[b]!
// ============================================================================
__global__ void inkling2_mtp_embed_block_kernel(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ prefix_lens,
    const __nv_bfloat16* __restrict__ embed_weight,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    const __nv_bfloat16* __restrict__ mask_embed,
    int32_t* __restrict__ draft_positions,
    int32_t* __restrict__ out_candidates,
    __nv_bfloat16* __restrict__ residual_out, // [B * 8, 2304]
    int B
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int EPT = H / 256;
    constexpr int BS = Inkling2Config::MTP_BLOCK_SIZE; // 8
    int qi = blockIdx.x; // 0..7
    int b = blockIdx.y;
    if (b >= B || qi >= BS) return;
    int tid = threadIdx.x;

    int tok_out = b * BS + qi;
    if (tid == 0) {
        draft_positions[tok_out] = prefix_lens[b] + qi;
        if (qi == 0) out_candidates[b * BS + 0] = anchor_ids[b];
    }

    __nv_bfloat16* dst = residual_out + (size_t)tok_out * H;
    if (qi > 0) {
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            int c = tid + i * 256;
            dst[c] = mask_embed[c];
        }
        return;
    }

    int anc = anchor_ids[b];
    if (anc < 0 || anc >= Inkling2Config::VOCAB_SIZE) anc = 0;
    const __nv_bfloat16* row = embed_weight + (size_t)anc * H;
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
    float ir = rsqrtf(block_sum_256(sq, sw) * (1.0f / (float)H) + Inkling2Config::RMS_NORM_EPS);
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        int c = tid + i * 256;
        dst[c] = __float2bfloat16(vals[i] * ir * __bfloat162float(embed_norm_w[c]));
    }
}

// ============================================================================
// 5. Draft QK Head-RMSNorm + NeoX RoPE (in-place on qkv_buf [total_T, 5120])
//    Grid: (total_T), Block: 1024? Better: Grid (32 [24 Q + 8 K], total_T), Block: 32 threads!
// ============================================================================
__global__ void inkling2_mtp_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qkv_buf,     // [total_T, 5120] ([Q(3072), K(1024), V(1024)])
    const __nv_bfloat16* __restrict__ q_norm, // [128]
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    const int32_t* __restrict__ positions,    // [total_T]
    int total_T
) {
    int h = blockIdx.x;   // 0..23 = Q, 24..31 = K
    int tok = blockIdx.y;
    if (tok >= total_T) return;
    int lane = threadIdx.x; // 0..31

    bool is_q = (h < 24);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;
    __nv_bfloat16* ptr = qkv_buf + (size_t)tok * Inkling2Config::MTP_QKV_DIM +
                         (is_q ? (h * 128) : (Inkling2Config::Q_DIM + (h - 24) * 128));
    int pos = positions[tok];

    float v0 = __bfloat162float(ptr[lane]);
    float v1 = __bfloat162float(ptr[lane + 32]);
    float v2 = __bfloat162float(ptr[lane + 64]);
    float v3 = __bfloat162float(ptr[lane + 96]);

    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float ir = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + Inkling2Config::RMS_NORM_EPS);

    v0 *= ir * __bfloat162float(nw[lane]);
    v1 *= ir * __bfloat162float(nw[lane + 32]);
    v2 *= ir * __bfloat162float(nw[lane + 64]);
    v3 *= ir * __bfloat162float(nw[lane + 96]);

    float s0, c0, s1, c1;
    mtp_rope_sincos(pos, lane, s0, c0);
    mtp_rope_sincos(pos, lane + 32, s1, c1);

    ptr[lane]      = __float2bfloat16(v0 * c0 - v2 * s0);
    ptr[lane + 32] = __float2bfloat16(v1 * c1 - v3 * s1);
    ptr[lane + 64] = __float2bfloat16(v2 * c0 + v0 * s0);
    ptr[lane + 96] = __float2bfloat16(v3 * c1 + v1 * s1);
}

// ============================================================================
// 6. Bidirectional MTP Draft Split-K FlashAttention (zero register spilling!)
//    Grid: (num_splits, 8 [kv_head], B), Block: 768 threads (24 warps = 8 q_pos x 3 q_heads!)
//    Each warp handles 1 exact (qi, q_head) pair!
// ============================================================================
template <bool IS_LOCAL>
__global__ void inkling2_mtp_bidir_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf, // [B * 8, 5120]
    const __nv_bfloat16* __restrict__ swa_k,   // local: [max_slots, 1024, 8, 128] BF16
    const __nv_bfloat16* __restrict__ swa_v,
    const __nv_fp8_e4m3* __restrict__ glob_k,  // global: [num_blocks, 16, 8, 128] FP8
    const __nv_fp8_e4m3* __restrict__ glob_v,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ prefix_lens,
    float* __restrict__ splitk_out, // [B * 8, 24, num_splits, 128]
    float* __restrict__ splitk_lse, // [B * 8, 24, num_splits, 2]
    int B,
    int max_blocks_per_seq,
    int num_splits
) {
    constexpr int BS = Inkling2Config::MTP_BLOCK_SIZE; // 8
    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..7
    int b = blockIdx.z;
    if (b >= B) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..23
    int lane = tid & 31;  // 0..31
    int qi = wid / 3;     // 0..7
    int gh = wid - qi * 3; // 0, 1, 2
    int q_head = kv_head * 3 + gh;

    int prefix_len = prefix_lens[b];
    int ctx_begin = IS_LOCAL ? max(0, prefix_len - (Inkling2Config::MTP_SWA_WINDOW - 1)) : 0;
    int ctx_span = max(0, prefix_len - ctx_begin);
    int total_tiles = (ctx_span + 31) / 32;
    int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    int t_start = split_id * tiles_per_split;
    int t_end = min(total_tiles, t_start + tiles_per_split);

    constexpr float SCALE = 0.08838834764831845f;
    int tok = b * BS + qi;

    float qv0, qv1, qv2, qv3;
    {
        const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(
            qkv_buf + (size_t)tok * Inkling2Config::MTP_QKV_DIM + q_head * 128 + lane * 4);
        float2 f0 = __bfloat1622float2(qp2[0]);
        float2 f1 = __bfloat1622float2(qp2[1]);
        qv0 = f0.x * SCALE; qv1 = f0.y * SCALE;
        qv2 = f1.x * SCALE; qv3 = f1.y * SCALE;
    }

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ __nv_bfloat16 sK[32][128];
    __shared__ __nv_bfloat16 sV[32][128];

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int sslot = IS_LOCAL ? state_slots[b] : -1;

    // 1) Attend to assigned context KV tiles
    for (int tile = t_start; tile < t_end; ++tile) {
        int kv_base = ctx_begin + tile * 32;
        int valid_kv = min(32, prefix_len - kv_base);

        if (tid < 32 * 16) {
            int j = tid >> 4;
            int c8 = (tid & 15) << 3;
            if (j < valid_kv) {
                int kpos = kv_base + j;
                if constexpr (IS_LOCAL) {
                    int rpos = kpos & (Inkling2Config::MTP_SWA_WINDOW - 1);
                    size_t off = (((size_t)sslot * Inkling2Config::MTP_SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c8;
                    *reinterpret_cast<uint4*>(&sK[j][c8]) = __ldg(reinterpret_cast<const uint4*>(swa_k + off));
                    *reinterpret_cast<uint4*>(&sV[j][c8]) = __ldg(reinterpret_cast<const uint4*>(swa_v + off));
                } else {
                    int pblk = bt[kpos >> 4];
                    int poff = kpos & 15;
                    size_t off = (((size_t)pblk * 16 + poff) * 8 + kv_head) * 128 + c8;
                    uint2 kf = __ldg(reinterpret_cast<const uint2*>(glob_k + off));
                    uint2 vf = __ldg(reinterpret_cast<const uint2*>(glob_v + off));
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
            const __nv_bfloat162* sk2 = reinterpret_cast<const __nv_bfloat162*>(&sK[j][lane * 4]);
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&sV[j][lane * 4]);
            float2 k0 = __bfloat1622float2(sk2[0]);
            float2 k1 = __bfloat1622float2(sk2[1]);
            float score = warp_sum(fmaf(qv0, k0.x, fmaf(qv1, k0.y, fmaf(qv2, k1.x, qv3 * k1.y))));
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

    // 2) Split 0 also attends bidirectionally to ALL 8 draft block tokens!
    if (split_id == 0) {
        if (tid < BS * 16) {
            int j = tid >> 4; // 0..7
            int c8 = (tid & 15) << 3;
            const __nv_bfloat16* row = qkv_buf + (size_t)(b * BS + j) * Inkling2Config::MTP_QKV_DIM;
            *reinterpret_cast<uint4*>(&sK[j][c8]) =
                __ldg(reinterpret_cast<const uint4*>(row + Inkling2Config::Q_DIM + kv_head * 128 + c8));
            *reinterpret_cast<uint4*>(&sV[j][c8]) =
                __ldg(reinterpret_cast<const uint4*>(row + Inkling2Config::Q_DIM + Inkling2Config::KV_DIM + kv_head * 128 + c8));
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < BS; ++j) {
            const __nv_bfloat162* sk2 = reinterpret_cast<const __nv_bfloat162*>(&sK[j][lane * 4]);
            const __nv_bfloat162* sv2 = reinterpret_cast<const __nv_bfloat162*>(&sV[j][lane * 4]);
            float2 k0 = __bfloat1622float2(sk2[0]);
            float2 k1 = __bfloat1622float2(sk2[1]);
            float score = warp_sum(fmaf(qv0, k0.x, fmaf(qv1, k0.y, fmaf(qv2, k1.x, qv3 * k1.y))));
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

__global__ void inkling2_mtp_bidir_attn_reduce_kernel(
    const float* __restrict__ splitk_out,
    const float* __restrict__ splitk_lse,
    __nv_bfloat16* __restrict__ out, // [B * 8, 3072]
    int num_splits
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x; // 0..127

    const float* lse_base = splitk_lse + ((size_t)tok * 24 + h) * num_splits * 2;
    const float* out_base = splitk_out + ((size_t)tok * 24 + h) * num_splits * 128;

    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) m_max = fmaxf(m_max, lse_base[s * 2 + 0]);

    float l_tot = 0.0f, o_tot = 0.0f;
    if (m_max > -FLT_MAX) {
        for (int s = 0; s < num_splits; ++s) {
            float ms = lse_base[s * 2 + 0];
            float ls = lse_base[s * 2 + 1];
            if (ls > 0.0f && ms > -FLT_MAX) {
                float w = __expf(ms - m_max);
                l_tot += w * ls;
                o_tot += w * out_base[(size_t)s * 128 + d];
            }
        }
    }
    out[(size_t)tok * Inkling2Config::Q_DIM + h * 128 + d] =
        __float2bfloat16((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
}

// ============================================================================
// 7. Slice predicted slots [:, 1:8, :] from [B, 8, 2304] -> [B * 7, 2304]
// ============================================================================
__global__ void inkling2_mtp_slice_pred_kernel(
    const __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ pred_hidden,
    int B
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int N8 = H / 8;
    int col8 = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockIdx.y; // 0..6
    int b = blockIdx.z;
    if (col8 >= N8 || step >= Inkling2Config::MTP_GAMMA || b >= B) return;
    const uint4* src = reinterpret_cast<const uint4*>(norm_out + (size_t)(b * Inkling2Config::MTP_BLOCK_SIZE + step + 1) * H);
    uint4* dst = reinterpret_cast<uint4*>(pred_hidden + (size_t)(b * Inkling2Config::MTP_GAMMA + step) * H);
    dst[col8] = src[col8];
}

// ============================================================================
// 8. Markov RNN Step: rnn_inputs [B, 5120] & rnn_gates -> new_state, latent [B, 256]
// ============================================================================
__global__ void inkling2_mtp_rnn_inputs_kernel(
    const __nv_bfloat16* __restrict__ state,      // [B, 256]
    const int32_t* __restrict__ prev_tokens,      // [B]
    const __nv_bfloat16* __restrict__ markov_w1,  // [201024, 256]
    const __nv_bfloat16* __restrict__ pred_h,     // [B * 7, 2304]
    const __nv_bfloat16* __restrict__ f_rnn_buf,  // [max_slots, 2304]
    const int32_t* __restrict__ state_slots,      // [B]
    __nv_bfloat16* __restrict__ out,              // [B, 5120]
    int step,
    int B
) {
    constexpr int R = Inkling2Config::MTP_MARKOV_RANK; // 256
    constexpr int H = Inkling2Config::HIDDEN_SIZE;     // 2304
    constexpr int W = 2 * R + 2 * H;                   // 5120
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x; // 0..255

    __nv_bfloat16* dst = out + (size_t)b * W;
    int tok = prev_tokens[b];
    if (tok < 0 || tok >= Inkling2Config::VOCAB_SIZE) tok = 0;
    int slot = state_slots[b];

    dst[tid] = state[(size_t)b * R + tid];
    dst[R + tid] = markov_w1[(size_t)tok * R + tid];

    const __nv_bfloat16* hp = pred_h + (size_t)(b * Inkling2Config::MTP_GAMMA + step) * H;
    const __nv_bfloat16* fr = f_rnn_buf + (size_t)slot * H;
    for (int c = tid; c < H; c += 256) {
        dst[2 * R + c] = hp[c];
        dst[2 * R + H + c] = fr[c];
    }
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__global__ void inkling2_mtp_rnn_gates_kernel(
    const __nv_bfloat16* __restrict__ proj,  // [B, 768]
    const __nv_bfloat16* __restrict__ bias,  // [768]
    __nv_bfloat16* __restrict__ state_inout, // [B, 256]
    __nv_bfloat16* __restrict__ latent_out,  // [B, 256]
    int B
) {
    constexpr int R = Inkling2Config::MTP_MARKOV_RANK; // 256
    int b = blockIdx.x;
    if (b >= B) return;
    int c = threadIdx.x; // 0..255

    const __nv_bfloat16* prow = proj + (size_t)b * (3 * R);
    float gate_raw = __bfloat162float(prow[c])         + __bfloat162float(bias[c]);
    float cand_raw = __bfloat162float(prow[R + c])     + __bfloat162float(bias[R + c]);
    float out_raw  = __bfloat162float(prow[2 * R + c]) + __bfloat162float(bias[2 * R + c]);
    float st = __bfloat162float(state_inout[(size_t)b * R + c]);

    // Match ops_inkling2_mtp.py::_rnn_gates BF16 rounding
    float gate = bf16_round(1.0f / (1.0f + expf(-gate_raw)));
    float kept = bf16_round(gate * st);
    float blend = bf16_round(bf16_round(1.0f - gate) * bf16_round(tanhf(cand_raw)));
    state_inout[(size_t)b * R + c] = __float2bfloat16(kept + blend);
    latent_out[(size_t)b * R + c] = __float2bfloat16(tanhf(out_raw));
}

// ============================================================================
// 9. Fused Markov Step Logits:
//    step_logits[b, v] = softcap_30(base_logits[b, step, v] + fold_bias[v] + dot(latent[b], fold_weight[v]))
//    K = 256 -> 32 lanes x uint4 (8 BF16) = 1 SINGLE COALESCED ITERATION PER ROW!!
//    Grid: (ceil(200058 / 4), B), Block: 128 threads (4 warps = 4 vocab rows/CTA!)
// ============================================================================
__global__ void inkling2_mtp_markov_step_logits_kernel(
    const __nv_bfloat16* __restrict__ latent,      // [B, 256]
    const __nv_bfloat16* __restrict__ fold_weight, // [200058, 256]
    const float* __restrict__ fold_bias,           // [200058]
    const __nv_bfloat16* __restrict__ base_logits, // [B * 7, 200058]
    __nv_bfloat16* __restrict__ step_logits,       // [B, 200058]
    int step,
    int B
) {
    constexpr int V = Inkling2Config::UNPADDED_VOCAB_SIZE;
    constexpr int R = Inkling2Config::MTP_MARKOV_RANK; // 256
    int b = blockIdx.y;
    if (b >= B) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;  // 0..31 -> 8 BF16s per lane = 256 exact!

    // Load latent[b, 0..255] directly into registers for lane! (lane*8 .. lane*8+7)
    uint4 lv = __ldg(reinterpret_cast<const uint4*>(latent + (size_t)b * R) + lane);
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) lf[u] = __bfloat1622float2(l2[u]);

    // Each warp handles 2 vocab rows -> 8 rows/CTA -> 25K CTAs, 2x reuse of latent regs!
    int v0 = (blockIdx.x * 4 + wid) * 2;
    int v1 = v0 + 1;
    if (v0 >= V) return;
    bool has_v1 = (v1 < V);

    uint4 w0 = __ldg(reinterpret_cast<const uint4*>(fold_weight + (size_t)v0 * R) + lane);
    uint4 w1 = has_v1 ? __ldg(reinterpret_cast<const uint4*>(fold_weight + (size_t)v1 * R) + lane) : w0;
    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1);

    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float2 f0 = __bfloat1622float2(w0_2[u]);
        d0 = fmaf(lf[u].x, f0.x, fmaf(lf[u].y, f0.y, d0));
        if (has_v1) {
            float2 f1 = __bfloat1622float2(w1_2[u]);
            d1 = fmaf(lf[u].x, f1.x, fmaf(lf[u].y, f1.y, d1));
        }
    }
    d0 = warp_sum(d0);
    if (has_v1) d1 = warp_sum(d1);

    if (lane == 0) {
        const __nv_bfloat16* brow = base_logits + (size_t)(b * Inkling2Config::MTP_GAMMA + step) * V;
        __nv_bfloat16* srow = step_logits + (size_t)b * V;
        constexpr float SC = Inkling2Config::FINAL_LOGIT_SOFTCAP;
        constexpr float INV_SC = 1.0f / SC;

        float raw0 = __bfloat162float(brow[v0]) + fold_bias[v0] + d0;
        srow[v0] = __float2bfloat16(SC * tanhf(raw0 * INV_SC));
        if (has_v1) {
            float raw1 = __bfloat162float(brow[v1]) + fold_bias[v1] + d1;
            srow[v1] = __float2bfloat16(SC * tanhf(raw1 * INV_SC));
        }
    }
}

// Write greedy step argmax into out_candidates[b, step + 1] and prev_tokens[b]
__global__ void inkling2_mtp_commit_greedy_step_kernel(
    const int32_t* __restrict__ next_tok,
    int32_t* __restrict__ prev_tok,
    int32_t* __restrict__ out_candidates,
    int step,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int32_t t = next_tok[b];
    prev_tok[b] = t;
    out_candidates[(size_t)b * Inkling2Config::MTP_BLOCK_SIZE + (step + 1)] = t;
}

// Sample 1 token from top-16 step candidates (or greedy if greedy_mask[b] != 0),
// store topk_ids & q_rows for lossless target rejection sampling, and update prev_tok & out_candidates!
__global__ void inkling2_mtp_sample_step_top16_kernel(
    const int32_t* __restrict__ step_topk_ids, // [B, 16]
    const float* __restrict__ step_topk_vals,  // [B, 16]
    const float* __restrict__ temperatures,    // [B]
    const uint8_t* __restrict__ greedy_mask,   // [B]
    const float* __restrict__ uniforms,        // [B, 7]
    int32_t* __restrict__ all_topk_ids,        // [B, 7, 16]
    float* __restrict__ all_q_rows,            // [B, 7, 16]
    int32_t* __restrict__ prev_tok,            // [B]
    int32_t* __restrict__ out_candidates,      // [B, 8]
    int step,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const int32_t* ids = step_topk_ids + (size_t)b * 16;
    const float* vals = step_topk_vals + (size_t)b * 16;
    int32_t* dst_ids = all_topk_ids + ((size_t)b * Inkling2Config::MTP_GAMMA + step) * 16;
    float* dst_q = all_q_rows + ((size_t)b * Inkling2Config::MTP_GAMMA + step) * 16;

    for (int c = 0; c < 16; ++c) dst_ids[c] = ids[c];

    bool is_greedy = (greedy_mask == nullptr) ? true : (greedy_mask[b] != 0);
    int chosen = 0;
    if (is_greedy) {
        for (int c = 0; c < 16; ++c) dst_q[c] = (c == 0) ? 1.0f : 0.0f;
    } else {
        float temp = fmaxf(temperatures[b], 1e-5f);
        float mx = vals[0];
        float probs[16];
        float sum = 0.0f;
        for (int c = 0; c < 16; ++c) {
            probs[c] = expf((vals[c] - mx) / temp);
            sum += probs[c];
        }
        float inv = 1.0f / sum;
        float u = uniforms[(size_t)b * Inkling2Config::MTP_GAMMA + step];
        float cdf = 0.0f;
        chosen = 15;
        for (int c = 0; c < 16; ++c) {
            probs[c] *= inv;
            dst_q[c] = probs[c];
            cdf += probs[c];
            if (u < cdf && chosen == 15) chosen = c;
        }
    }
    int32_t tok = ids[chosen];
    prev_tok[b] = tok;
    out_candidates[(size_t)b * Inkling2Config::MTP_BLOCK_SIZE + (step + 1)] = tok;
}

__global__ void inkling2_mtp_copy_global_kv_block_kernel(
    __nv_fp8_e4m3* __restrict__ k_cache,
    __nv_fp8_e4m3* __restrict__ v_cache,
    int dst_block,
    int src_block
) {
    constexpr size_t ELEMS = (size_t)Inkling2Config::KV_BLOCK_SIZE * Inkling2Config::KV_DIM;
    const uint4* ks = reinterpret_cast<const uint4*>(k_cache + (size_t)src_block * ELEMS);
    uint4* kd = reinterpret_cast<uint4*>(k_cache + (size_t)dst_block * ELEMS);
    const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (size_t)src_block * ELEMS);
    uint4* vd = reinterpret_cast<uint4*>(v_cache + (size_t)dst_block * ELEMS);
    constexpr size_t N4 = ELEMS / 16;
    for (size_t i = threadIdx.x; i < N4; i += blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

} // namespace

// ============================================================================
// Launchers
// ============================================================================
void inkling2_mtp_mix_rmsnorm_launch(
    const __nv_bfloat16* targets,
    const float* alpha4,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    inkling2_mtp_mix_rmsnorm_kernel<<<T, 256, 0, stream>>>(targets, alpha4, norm_w, out, T);
}

void inkling2_mtp_store_f_rnn_launch(
    const __nv_bfloat16* targets,
    const float* alpha4,
    const __nv_bfloat16* norm_w,
    const int32_t* state_slots,
    const int32_t* commit_lens,
    const int32_t* last_indices,
    __nv_bfloat16* f_rnn_buf,
    int B,
    int block_size,
    cudaStream_t stream
) {
    if (B <= 0) return;
    inkling2_mtp_store_f_rnn_kernel<<<B, 256, 0, stream>>>(
        targets, alpha4, norm_w, state_slots, commit_lens, last_indices, f_rnn_buf, B, block_size);
}

void inkling2_mtp_ctx_kv_write_launch(
    const __nv_bfloat16* ctx_kv,
    const __nv_bfloat16* k_norm_w,
    const int32_t* positions,
    const int32_t* state_slots,
    const int32_t* slot_mapping,
    const int32_t* commit_lens,
    __nv_bfloat16* swa_k_bf16,
    __nv_bfloat16* swa_v_bf16,
    __nv_fp8_e4m3* glob_k_fp8,
    __nv_fp8_e4m3* glob_v_fp8,
    int num_tokens,
    int block_size,
    bool is_local,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    if (is_local) {
        inkling2_mtp_ctx_kv_write_kernel<true><<<num_tokens, 256, 0, stream>>>(
            ctx_kv, k_norm_w, positions, state_slots, nullptr, commit_lens,
            swa_k_bf16, swa_v_bf16, nullptr, nullptr, num_tokens, block_size);
    } else {
        inkling2_mtp_ctx_kv_write_kernel<false><<<num_tokens, 256, 0, stream>>>(
            ctx_kv, k_norm_w, positions, nullptr, slot_mapping, commit_lens,
            nullptr, nullptr, glob_k_fp8, glob_v_fp8, num_tokens, block_size);
    }
}

void inkling2_mtp_embed_block_launch(
    const int32_t* anchor_ids,
    const int32_t* prefix_lens,
    const __nv_bfloat16* embed_weight,
    const __nv_bfloat16* embed_norm_w,
    const __nv_bfloat16* mask_embed,
    int32_t* draft_positions,
    int32_t* out_candidates,
    __nv_bfloat16* residual_out,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(Inkling2Config::MTP_BLOCK_SIZE, B);
    inkling2_mtp_embed_block_kernel<<<grid, 256, 0, stream>>>(
        anchor_ids, prefix_lens, embed_weight, embed_norm_w, mask_embed,
        draft_positions, out_candidates, residual_out, B);
}

void inkling2_mtp_qk_norm_rope_launch(
    __nv_bfloat16* qkv_buf,
    const __nv_bfloat16* q_norm,
    const __nv_bfloat16* k_norm,
    const int32_t* positions,
    int total_T,
    cudaStream_t stream
) {
    if (total_T <= 0) return;
    dim3 grid(Inkling2Config::NUM_Q_HEADS + Inkling2Config::NUM_KV_HEADS, total_T);
    inkling2_mtp_qk_norm_rope_kernel<<<grid, 32, 0, stream>>>(qkv_buf, q_norm, k_norm, positions, total_T);
}

void inkling2_mtp_bidir_attn_launch(
    const __nv_bfloat16* qkv_buf,
    const __nv_bfloat16* swa_k,
    const __nv_bfloat16* swa_v,
    const __nv_fp8_e4m3* glob_k,
    const __nv_fp8_e4m3* glob_v,
    const int32_t* block_tables,
    const int32_t* state_slots,
    const int32_t* prefix_lens,
    float* splitk_out,
    float* splitk_lse,
    __nv_bfloat16* out,
    int B,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    bool is_local,
    cudaStream_t stream
) {
    if (B <= 0) return;
    int eff_len = is_local ? min(max_seq_len_hint, Inkling2Config::MTP_SWA_WINDOW) : max_seq_len_hint;
    int num_splits = 1;
    if (eff_len > 256) {
        int target_ctas = 70 * 2;
        int base_ctas = B * Inkling2Config::NUM_KV_HEADS;
        int want = (target_ctas + base_ctas - 1) / base_ctas;
        int max_by_len = (eff_len + 63) / 64;
        num_splits = max(1, min(32, min(want, max_by_len)));
    }
    dim3 g_sk(num_splits, Inkling2Config::NUM_KV_HEADS, B);
    constexpr int SK_THREADS = Inkling2Config::GQA_GROUP * Inkling2Config::MTP_BLOCK_SIZE * 32; // 768
    if (is_local) {
        inkling2_mtp_bidir_attn_splitk_kernel<true><<<g_sk, SK_THREADS, 0, stream>>>(
            qkv_buf, swa_k, swa_v, nullptr, nullptr, nullptr, state_slots, prefix_lens,
            splitk_out, splitk_lse, B, max_blocks_per_seq, num_splits);
    } else {
        inkling2_mtp_bidir_attn_splitk_kernel<false><<<g_sk, SK_THREADS, 0, stream>>>(
            qkv_buf, nullptr, nullptr, glob_k, glob_v, block_tables, nullptr, prefix_lens,
            splitk_out, splitk_lse, B, max_blocks_per_seq, num_splits);
    }
    dim3 g_red(Inkling2Config::NUM_Q_HEADS, B * Inkling2Config::MTP_BLOCK_SIZE);
    inkling2_mtp_bidir_attn_reduce_kernel<<<g_red, 128, 0, stream>>>(splitk_out, splitk_lse, out, num_splits);
}

void inkling2_mtp_slice_pred_launch(
    const __nv_bfloat16* norm_out,
    __nv_bfloat16* pred_hidden,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    constexpr int N8 = Inkling2Config::HIDDEN_SIZE / 8;
    dim3 grid((N8 + 255) / 256, Inkling2Config::MTP_GAMMA, B);
    inkling2_mtp_slice_pred_kernel<<<grid, 256, 0, stream>>>(norm_out, pred_hidden, B);
}

void inkling2_mtp_rnn_inputs_launch(
    const __nv_bfloat16* state,
    const int32_t* prev_tokens,
    const __nv_bfloat16* markov_w1,
    const __nv_bfloat16* pred_h,
    const __nv_bfloat16* f_rnn_buf,
    const int32_t* state_slots,
    __nv_bfloat16* out,
    int step,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    inkling2_mtp_rnn_inputs_kernel<<<B, 256, 0, stream>>>(
        state, prev_tokens, markov_w1, pred_h, f_rnn_buf, state_slots, out, step, B);
}

void inkling2_mtp_rnn_gates_launch(
    const __nv_bfloat16* proj,
    const __nv_bfloat16* bias,
    __nv_bfloat16* state_inout,
    __nv_bfloat16* latent_out,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    inkling2_mtp_rnn_gates_kernel<<<B, 256, 0, stream>>>(proj, bias, state_inout, latent_out, B);
}

void inkling2_mtp_markov_step_logits_launch(
    const __nv_bfloat16* latent,
    const __nv_bfloat16* fold_weight,
    const float* fold_bias,
    const __nv_bfloat16* base_logits,
    __nv_bfloat16* step_logits,
    int step,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid((Inkling2Config::UNPADDED_VOCAB_SIZE + 7) / 8, B);
    inkling2_mtp_markov_step_logits_kernel<<<grid, 128, 0, stream>>>(
        latent, fold_weight, fold_bias, base_logits, step_logits, step, B);
}

void inkling2_mtp_commit_greedy_step_launch(
    const int32_t* next_tok,
    int32_t* prev_tok,
    int32_t* out_candidates,
    int step,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    inkling2_mtp_commit_greedy_step_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        next_tok, prev_tok, out_candidates, step, B);
}

void inkling2_mtp_sample_step_top16_launch(
    const int32_t* step_topk_ids,
    const float* step_topk_vals,
    const float* temperatures,
    const uint8_t* greedy_mask,
    const float* uniforms,
    int32_t* all_topk_ids,
    float* all_q_rows,
    int32_t* prev_tok,
    int32_t* out_candidates,
    int step,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    inkling2_mtp_sample_step_top16_kernel<<<(B + 31) / 32, 32, 0, stream>>>(
        step_topk_ids, step_topk_vals, temperatures, greedy_mask, uniforms,
        all_topk_ids, all_q_rows, prev_tok, out_candidates, step, B);
}

void inkling2_mtp_copy_global_kv_block_launch(
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int dst_block,
    int src_block,
    cudaStream_t stream
) {
    inkling2_mtp_copy_global_kv_block_kernel<<<1, 256, 0, stream>>>(k_cache, v_cache, dst_block, src_block);
}

} // namespace amperegen
