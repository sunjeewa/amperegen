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

__device__ __forceinline__ uint32_t mtp_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int mtp_swz128(int row, int chunk8) {
    return (chunk8 ^ (row & 7)) << 3;
}

// ============================================================================
// 6. Bidirectional MTP Draft BF16 Tensor Core Split-K FlashAttention (sm_80 mma.m16n8k16)
//    24 Q rows (8 draft pos x 3 GQA) packed into 2 M16 tiles x 2 D-halves = 128 threads, 24 KB SMEM!
//    Grid: (num_splits, 8 [kv_head], B), Block: 128 threads (4 warps)
// ============================================================================
template <bool IS_LOCAL>
__global__ void __launch_bounds__(128, 2)
inkling2_mtp_bidir_attn_tc_splitk_kernel(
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
    constexpr int TOTAL_Q_ROWS = BS * 3;               // 24
    int split_id = blockIdx.x;
    int kv_head = blockIdx.y; // 0..7
    int b = blockIdx.z;
    if (b >= B) return;

    int tid = threadIdx.x; // 0..127
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int mt = wid >> 1;     // 0..1
    int ds = wid & 1;      // 0..1 (64 dims = 8 N8 tiles)
    int d_base = ds * 64;

    __shared__ __align__(16) __nv_bfloat16 sQ[32][128];
    __shared__ __align__(16) __nv_bfloat16 sK[32][128];
    __shared__ __align__(16) __nv_bfloat16 sV[32][128];

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float SCALE_LOG2E = 0.08838834764831845f * LOG2E;

    for (int idx = tid; idx < 32 * 16; idx += 128) {
        int r = idx >> 4;
        int ch = idx & 15;
        int c8 = ch << 3;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < TOTAL_Q_ROWS) {
            int qi = r / 3;
            int gh = r - qi * 3;
            int tok = b * BS + qi;
            int q_head = kv_head * 3 + gh;
            val = *reinterpret_cast<const uint4*>(
                qkv_buf + (size_t)tok * Inkling2Config::MTP_QKV_DIM + q_head * 128 + c8);
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&val);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                p[k] = __floats2bfloat162_rn(f.x * SCALE_LOG2E, f.y * SCALE_LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(&sQ[r][mtp_swz128(r, ch)]) = val;
    }
    __syncthreads();

    int prefix_len = prefix_lens[b];
    int ctx_begin = IS_LOCAL ? max(0, prefix_len - (Inkling2Config::MTP_SWA_WINDOW - 1)) : 0;
    int ctx_span = max(0, prefix_len - ctx_begin);
    int total_kv = ctx_span + BS; // [0..ctx_span-1] from context KV, [ctx_span..total_kv-1] from draft qkv_buf
    int total_tiles = (total_kv + 31) / 32;
    int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    int t_start = split_id * tiles_per_split;
    int t_end = min(total_tiles, t_start + tiles_per_split);

    float m_lo = -FLT_MAX, l_lo = 0.0f;
    float m_hi = -FLT_MAX, l_hi = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    const int32_t* bt = IS_LOCAL ? nullptr : (block_tables + (size_t)b * max_blocks_per_seq);
    int sslot = IS_LOCAL ? state_slots[b] : -1;

    int ld_q_row = mt * 16 + (lane & 15);
    int ld_q_half = (lane >> 4) & 1;
    int ld_k_row = lane & 7;
    int ld_k_half = (lane >> 3) & 1;
    int ld_k_nt = lane >> 4;

    for (int tile = t_start; tile < t_end; ++tile) {
        int kv_base = tile * 32;
        int valid_kv = min(32, total_kv - kv_base);

        // Cooperatively load 32 KV tokens into XOR-swizzled sK/sV (32 x 8 chunks of 16 elems = 256, 128 threads -> 2 iters)
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            int r = idx >> 3;
            int c16 = (idx & 7) << 4;
            int ch0 = (idx & 7) * 2;
            int ch1 = ch0 + 1;
            uint4 ko0 = make_uint4(0, 0, 0, 0), ko1 = make_uint4(0, 0, 0, 0);
            uint4 vo0 = make_uint4(0, 0, 0, 0), vo1 = make_uint4(0, 0, 0, 0);
            if (r < valid_kv) {
                int kv_idx = kv_base + r;
                if (kv_idx < ctx_span) {
                    int kpos = ctx_begin + kv_idx;
                    if constexpr (IS_LOCAL) {
                        int rpos = kpos & (Inkling2Config::MTP_SWA_WINDOW - 1);
                        size_t off = (((size_t)sslot * Inkling2Config::MTP_SWA_WINDOW + rpos) * 8 + kv_head) * 128 + c16;
                        ko0 = __ldg(reinterpret_cast<const uint4*>(swa_k + off));
                        ko1 = __ldg(reinterpret_cast<const uint4*>(swa_k + off + 8));
                        vo0 = __ldg(reinterpret_cast<const uint4*>(swa_v + off));
                        vo1 = __ldg(reinterpret_cast<const uint4*>(swa_v + off + 8));
                    } else {
                        int pblk = bt[kpos >> 4];
                        int poff = kpos & 15;
                        size_t off = (((size_t)pblk * 16 + poff) * 8 + kv_head) * 128 + c16;
                        uint4 kf = __ldcg(reinterpret_cast<const uint4*>(glob_k + off));
                        uint4 vf = __ldcg(reinterpret_cast<const uint4*>(glob_v + off));
                        fp8x4_to_bf16x2_unit(kf.x, ko0.x, ko0.y); fp8x4_to_bf16x2_unit(kf.y, ko0.z, ko0.w);
                        fp8x4_to_bf16x2_unit(kf.z, ko1.x, ko1.y); fp8x4_to_bf16x2_unit(kf.w, ko1.z, ko1.w);
                        fp8x4_to_bf16x2_unit(vf.x, vo0.x, vo0.y); fp8x4_to_bf16x2_unit(vf.y, vo0.z, vo0.w);
                        fp8x4_to_bf16x2_unit(vf.z, vo1.x, vo1.y); fp8x4_to_bf16x2_unit(vf.w, vo1.z, vo1.w);
                    }
                } else {
                    int j = kv_idx - ctx_span;
                    const __nv_bfloat16* row = qkv_buf + (size_t)(b * BS + j) * Inkling2Config::MTP_QKV_DIM;
                    const __nv_bfloat16* kp = row + Inkling2Config::Q_DIM + kv_head * 128 + c16;
                    const __nv_bfloat16* vp = row + Inkling2Config::Q_DIM + Inkling2Config::KV_DIM + kv_head * 128 + c16;
                    ko0 = __ldg(reinterpret_cast<const uint4*>(kp));
                    ko1 = __ldg(reinterpret_cast<const uint4*>(kp + 8));
                    vo0 = __ldg(reinterpret_cast<const uint4*>(vp));
                    vo1 = __ldg(reinterpret_cast<const uint4*>(vp + 8));
                }
            }
            *reinterpret_cast<uint4*>(&sK[r][mtp_swz128(r, ch0)]) = ko0;
            *reinterpret_cast<uint4*>(&sK[r][mtp_swz128(r, ch1)]) = ko1;
            *reinterpret_cast<uint4*>(&sV[r][mtp_swz128(r, ch0)]) = vo0;
            *reinterpret_cast<uint4*>(&sV[r][mtp_swz128(r, ch1)]) = vo1;
        }
        __syncthreads();

        // 1) S[16, 32] = sQ @ sK^T via ldmatrix.x4 + mma.m16n8k16
        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        #pragma unroll 4
        for (int kk = 0; kk < 128; kk += 16) {
            int ch_base = kk >> 3;
            uint32_t a0, a1, a2, a3;
            uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[ld_q_row][mtp_swz128(ld_q_row, ch_base + ld_q_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));

            uint32_t b0, b1, b2, b3;
            int kr0 = ld_k_nt * 8 + ld_k_row;
            uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr0][mtp_swz128(kr0, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb0_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            int kr1 = 16 + ld_k_nt * 8 + ld_k_row;
            uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[kr1][mtp_swz128(kr1, ch_base + ld_k_half)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kb1_addr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        // 2) Bidirectional valid_kv mask + single-cycle exp2f online softmax
        float rmax_lo = -FLT_MAX, rmax_hi = -FLT_MAX;
        if (valid_kv < 32) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + 2 * t, c1 = c0 + 1;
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
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
        }

        // 3) O += P[16, 32] @ sV[32, 128] via ldmatrix.x4.trans + mma.m16n8k16
        uint32_t pa0 = mtp_pack_bf16x2(p0[0], p1[0]), pa1 = mtp_pack_bf16x2(p2[0], p3[0]);
        uint32_t pa2 = mtp_pack_bf16x2(p0[1], p1[1]), pa3 = mtp_pack_bf16x2(p2[1], p3[1]);
        uint32_t pb0 = mtp_pack_bf16x2(p0[2], p1[2]), pb1 = mtp_pack_bf16x2(p2[2], p3[2]);
        uint32_t pb2 = mtp_pack_bf16x2(p0[3], p1[3]), pb3 = mtp_pack_bf16x2(p2[3], p3[3]);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int v_ch = (d_base >> 3) + nt;
            uint32_t b0, b1, b2, b3;
            uint32_t vb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[lane][mtp_swz128(lane, v_ch)]));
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

    int r_lo = mt * 16 + g;
    int r_hi = r_lo + 8;
    auto store_row = [&](int r, float m_v, float l_v, bool is_hi) {
        if (r >= TOTAL_Q_ROWS) return;
        int qi = r / 3;
        int gh = r - qi * 3;
        int tok = b * BS + qi;
        int q_head = kv_head * 3 + gh;
        size_t split_off = ((size_t)tok * 24 + q_head) * num_splits + split_id;
        if (ds == 0 && t == 0) {
            splitk_lse[split_off * 2 + 0] = (m_v == -FLT_MAX) ? -FLT_MAX : (m_v * LN2);
            splitk_lse[split_off * 2 + 1] = l_v;
        }
        float* o_dst = splitk_out + split_off * 128;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = d_base + nt * 8 + 2 * t;
            o_dst[c0]     = is_hi ? o_acc[nt][2] : o_acc[nt][0];
            o_dst[c0 + 1] = is_hi ? o_acc[nt][3] : o_acc[nt][1];
        }
    };
    store_row(r_lo, m_lo, l_lo, false);
    store_row(r_hi, m_hi, l_hi, true);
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
        int sm = gpu_sm_count();
        int target_ctas = (!is_local && eff_len >= 2048) ? (sm * 4) : (sm * 2);
        int base_ctas = B * Inkling2Config::NUM_KV_HEADS;
        int want = (target_ctas + base_ctas - 1) / base_ctas;
        int max_by_len = (eff_len + 63) / 64;
        num_splits = max(1, min(32, min(want, max_by_len)));
    }
    dim3 g_sk(num_splits, Inkling2Config::NUM_KV_HEADS, B);
    if (is_local) {
        inkling2_mtp_bidir_attn_tc_splitk_kernel<true><<<g_sk, 128, 0, stream>>>(
            qkv_buf, swa_k, swa_v, nullptr, nullptr, nullptr, state_slots, prefix_lens,
            splitk_out, splitk_lse, B, max_blocks_per_seq, num_splits);
    } else {
        inkling2_mtp_bidir_attn_tc_splitk_kernel<false><<<g_sk, 128, 0, stream>>>(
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
