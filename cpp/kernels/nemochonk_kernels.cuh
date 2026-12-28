#pragma once
#include "loader/nemochonk_loader.hpp"
#include "model/nemochonk_config.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// ============================================================================
// 1. Wide Residual (3 streams, max_forget=0.1) & Clamped Squared-ReLU
// ============================================================================

// Embed lookup [T] -> replicate across 3 streams [T, 3, 3072] BF16.
void nemochonk_embed_init_streams_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* streams_out, // [T, 9216] BF16
    int T,
    cudaStream_t stream);

// Embed lookup [T] -> single stream [T, 3072] BF16 (used by MTP).
void nemochonk_embed_single_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out, // [T, 3072] BF16
    int T,
    cudaStream_t stream);

// Wide residual read + RMSNorm (eps=1e-5) with optional second fused read (for shortcut MoE).
// read_factor[s] = sigmoid(read_logit[s]); mix = sum_s factor[s] * stream[s]; out = RMSNorm(mix, norm_w).
void nemochonk_wide_read_norm_launch(
    const __nv_bfloat16* streams,   // [T, 3 * D] BF16
    const float* read_logit1,       // [3] FP32
    const __nv_bfloat16* norm_w1,   // [D] BF16
    __nv_bfloat16* out1,            // [T, D] BF16
    const float* read_logit2,       // optional [3] FP32 (nullptr if single read)
    const __nv_bfloat16* norm_w2,   // optional [D] BF16
    __nv_bfloat16* out2,            // optional [T, D] BF16
    int T,
    int D,
    cudaStream_t stream);

// Wide residual write (in-place):
//   upd = update + (extra_update ? extra_update : 0)
//   stream[s] = stream[s] * (1 - 0.1 * sigmoid(-ret_logit[s])) + upd * (2 * sigmoid(write_logit[s]))
void nemochonk_wide_write_launch(
    __nv_bfloat16* streams,             // [T, 3 * D] BF16 in-place
    const __nv_bfloat16* update,        // [T, D] BF16
    const __nv_bfloat16* extra_update,  // optional [T, D] BF16 (e.g. shared expert output)
    const float* write_logit,           // [3] FP32
    const float* retention_logit,       // [3] FP32
    int T,
    int D,
    cudaStream_t stream);

// Single-stream RMSNorm (eps=1e-5) with optional residual add:
//   if residual_inout != nullptr: residual_inout += x; y = residual_inout; else y = x;
//   out = RMSNorm(y, weight, eps)
void nemochonk_rmsnorm_launch(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual_inout, // optional
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int D,
    float eps,
    cudaStream_t stream);

// Clamped squared-ReLU: out = max(0, 16 * tanh(x / 16))^2 (in-place or out-of-place).
void nemochonk_clamped_relu2_launch(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    size_t numel,
    float clamp_scale,
    cudaStream_t stream);

// LayerNorm with weight + bias (used by DSA indexer q_input_norm [3072] and k_norm [128], eps=1e-6).
void nemochonk_layernorm_launch(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T,
    int D,
    float eps,
    cudaStream_t stream);

// Concatenate two BF16 tensors [T, D] + [T, D] -> [T, 2*D] (for MTP input projection).
void nemochonk_concat2_bf16_launch(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int T,
    int D,
    cudaStream_t stream);

// ============================================================================
// 2. MXFP8 Block-32 Quantization (Loader) & Linear GEMM/GEMV
// ============================================================================

// On-load exact quantization of BF16 [N, K] + FP32 power-of-2 qscale [N, K/32] -> FP8 E4M3 + UE8M0.
void nemochonk_quantize_bf16_to_mxfp8_launch(
    const __nv_bfloat16* w_bf16,
    const float* qscale_f32,
    __nv_fp8_e4m3* out_fp8,
    uint8_t* out_ue8m0,
    int N,
    int K,
    cudaStream_t stream);

// Dequantize MXFP8 [N, K] -> BF16 [N, K] into scratch buffer for large-M cuBLAS prefill.
void nemochonk_dequant_mxfp8_to_bf16_launch(
    const __nv_fp8_e4m3* w_fp8,
    const uint8_t* w_ue8m0,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Linear Y [M, N] = X [M, K] @ W^T (handles both MXFP8 and BF16 weights cleanly).
// Uses fused warp GEMV for M <= 8 on MXFP8, and chunked dequant + cuBLAS BF16 TC for M > 8.
void nemochonk_linear_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const NemoChonkLinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* dequant_scratch, // >= max(N_chunk) * K BF16 elements (e.g. 4096 * 12288)
    size_t dequant_scratch_elems,
    int M,
    cudaStream_t stream,
    bool accumulate = false);

// FP32 output GEMM for MoE router logits [T, 512] = X [T, 3072] @ W^T [512, 3072]
void nemochonk_router_gemm_f32_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* logits_f32,
    int T,
    int N,
    int K,
    cudaStream_t stream);

// ============================================================================
// 3. GDP (Gated DeltaProduct: 24 heads, K=128, V=64, H=3, conv_k=4, Mamba2 gate)
// ============================================================================

void nemochonk_gdp_conv1d_prefill_launch(
    const __nv_bfloat16* qkv_gate, // [total_T, 18432] (first 16896 are Q,K,V)
    const __nv_bfloat16* conv_w,   // [16896, 4]
    __nv_bfloat16* conv_states,    // [max_slots, 16896, 3]
    const int32_t* state_slots,    // [B]
    const int32_t* cu_seqlens,     // [B + 1]
    __nv_bfloat16* conv_out,       // [total_T, 16896]
    int B,
    cudaStream_t stream,
    int max_q_len = 0);

void nemochonk_gdp_conv1d_decode_verify_launch(
    const __nv_bfloat16* qkv_gate, // [B * q_len, 18432]
    const __nv_bfloat16* conv_w,   // [16896, 4]
    __nv_bfloat16* conv_states,    // [max_slots, 16896, 3]
    __nv_bfloat16* conv_inter,     // [B, q_len, 16896, 3] (nullable if commit_inplace)
    const int32_t* state_slots,    // [B]
    __nv_bfloat16* conv_out,       // [B * q_len, 16896]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

struct NemoChonkGdpChunkScratch {
    __nv_bfloat16* q_norm = nullptr;   // [max_tokens, 24, 128]
    __nv_bfloat16* k_norm = nullptr;   // [max_tokens * 3, 24, 128]
    __nv_bfloat16* w_buf = nullptr;    // [max_tokens * 3, 24, 128]
    __nv_bfloat16* u_buf = nullptr;    // [max_tokens * 3, 24, 64]
    __nv_bfloat16* v_new = nullptr;    // [max_tokens * 3, 24, 64]
    __nv_bfloat16* h_chunks = nullptr; // [max_chunks, 24, 64, 128]
    float* g_cum = nullptr;            // [max_tokens, 24]
    int32_t* cu_chunks = nullptr;      // [max_B + 1]
    int max_chunks = 0;
};

void nemochonk_gdp_recurrence_prefill_launch(
    const __nv_bfloat16* conv_out,   // [total_T, 16896]
    const __nv_bfloat16* decay_beta, // [total_T, 96] (0..23 decay, 24..95 beta[24,3])
    const float* A_log,              // [24] FP32
    const float* dt_bias,            // [24] FP32
    float* ssm_states,               // [max_slots, 24, 64, 128] FP32
    const int32_t* state_slots,      // [B]
    const int32_t* cu_seqlens,       // [B + 1]
    __nv_bfloat16* out,              // [total_T, 1536]
    int B,
    cudaStream_t stream,
    const NemoChonkGdpChunkScratch* chunk_sc = nullptr,
    int max_q_len = 0);

void nemochonk_gdp_recurrence_decode_verify_launch(
    const __nv_bfloat16* conv_out,   // [B * q_len, 16896]
    const __nv_bfloat16* decay_beta, // [B * q_len, 96]
    const float* A_log,              // [24] FP32
    const float* dt_bias,            // [24] FP32
    float* ssm_states,               // [max_slots, 24, 64, 128] FP32
    float* ssm_inter,                // [B, q_len, 24, 64, 128] FP32 (nullable if commit_inplace)
    const int32_t* state_slots,      // [B]
    __nv_bfloat16* out,              // [B * q_len, 1536]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

// Mamba2-style grouped RMSNorm with gate BEFORE norm:
//   out[t, h, d] = RMSNorm_d(x[t, h, d] * silu(gate[t, h, d]), eps=1e-5) * w[h, d]
void nemochonk_gdp_mamba2_norm_launch(
    const __nv_bfloat16* x,        // [T, 1536]
    const __nv_bfloat16* qkv_gate, // [T, 18432] (gate at col offset 16896)
    const __nv_bfloat16* weight,   // [1536]
    __nv_bfloat16* out,            // [T, 1536]
    int T,
    cudaStream_t stream);

// Commit speculative GDP conv + SSM states from accepted slot index `commit_lens[b] - 1`.
void nemochonk_gdp_commit_states_launch(
    __nv_bfloat16* const* d_conv_states_ptrs, // [32]
    float* const* d_ssm_states_ptrs,          // [32]
    const __nv_bfloat16* const* d_conv_inter, // [32]
    const float* const* d_ssm_inter,          // [32]
    const int32_t* state_slots,               // [B]
    const int32_t* commit_lens,               // [B]
    int B,
    int q_len,
    cudaStream_t stream);

// ============================================================================
// 4. DSA Sparse MQA Attention (16 Q / 1 KV, head_dim=256, NoPE, Top-2048 Indexer)
// ============================================================================

// Write KV [T, 256] (from qkv cols 4096..4607) into paged KV cache (BF16 or FP8 E4M3)
// AND LayerNorm + write indexer K [T, 128] into paged indexer K cache (FP8 E4M3 + FP32 scale).
void nemochonk_dsa_kv_and_indexer_write_launch(
    const __nv_bfloat16* qkv,          // [T, 4608]
    const __nv_bfloat16* idx_kw,       // [T, 132] (0..127 k, 128..131 weights)
    const __nv_bfloat16* idx_k_norm_w, // [128]
    const __nv_bfloat16* idx_k_norm_b, // [128]
    __nv_bfloat16* k_cache,            // [num_blocks, 16, 256] BF16
    __nv_bfloat16* v_cache,            // [num_blocks, 16, 256] BF16
    __nv_fp8_e4m3* idx_k_cache,        // [num_blocks, 16, 128] FP8 E4M3
    float* idx_k_scale,                // [num_blocks, 16] FP32
    const int32_t* slot_mapping,       // [T] physical kv_block * 16 + off
    int T,
    cudaStream_t stream);

// Compute lightning indexer scores & select top-2048 causal token positions per query
// (only called when max_seq_len > 2048; writes -1 for unused slots).
void nemochonk_dsa_select_topk_launch(
    const __nv_bfloat16* idx_q,        // [T, 4, 128]
    const __nv_bfloat16* idx_kw,       // [T, 132] (weights at col 128..131)
    const __nv_fp8_e4m3* idx_k_cache,  // [num_blocks, 16, 128]
    const float* idx_k_scale,          // [num_blocks, 16]
    const int32_t* block_tables,       // [B, max_blocks_per_seq]
    const int32_t* seq_lens,           // [B] total cached len including current tokens
    const int32_t* q_seq_ids,          // [T] sequence index for each query token
    const int32_t* q_positions,        // [T] absolute causal position of each query token
    float* score_scratch,              // [T_chunk, max_ctx] FP32
    size_t score_scratch_floats,
    int32_t* topk_positions,           // [T, 2048] int32 (-1 padded)
    int T,
    int max_blocks_per_seq,
    int max_seq_len,
    cudaStream_t stream);

// NoPE MQA Attention (16 Q / 1 KV, head_dim=256, scale=1/16):
// If topk_positions == nullptr (seq_len <= 2048), attends densely to 0..q_positions[t].
// If topk_positions != nullptr, attends sparsely to valid positions in topk_positions[t, 0..2047].
void nemochonk_dsa_mqa_attn_launch(
    const __nv_bfloat16* qkv,          // [T, 4608] (Q at cols 0..4095)
    const __nv_bfloat16* k_cache,      // [num_blocks, 16, 256] BF16
    const __nv_bfloat16* v_cache,      // [num_blocks, 16, 256] BF16
    const int32_t* block_tables,       // [B, max_blocks_per_seq]
    const int32_t* q_seq_ids,          // [T]
    const int32_t* q_positions,        // [T]
    const int32_t* topk_positions,     // optional [T, 2048] int32
    __nv_bfloat16* out,                // [T, 4096] BF16
    int T,
    int max_blocks_per_seq,
    cudaStream_t stream);

// Split-K FlashDecoding NoPE MQA Attention (8 splits when T <= max_splitk_tokens, saturates all SMs;
// falls back automatically to standard 1-block-per-(head,token) when T > max_splitk_tokens).
void nemochonk_dsa_mqa_attn_splitk_launch(
    const __nv_bfloat16* qkv,          // [T, 4608]
    const __nv_bfloat16* k_cache,      // [num_blocks, 16, 256]
    const __nv_bfloat16* v_cache,      // [num_blocks, 16, 256]
    const int32_t* block_tables,       // [B, max_blocks_per_seq]
    const int32_t* q_seq_ids,          // [T]
    const int32_t* q_positions,        // [T]
    const int32_t* topk_positions,     // optional [T, 2048]
    float* splitk_m,                   // [max_splitk_tokens, 16, 8] FP32
    float* splitk_l,                   // [max_splitk_tokens, 16, 8] FP32
    float* splitk_acc,                 // [max_splitk_tokens, 16, 8, 256] FP32
    int max_splitk_tokens,
    __nv_bfloat16* out,                // [T, 4096]
    int T,
    int max_blocks_per_seq,
    cudaStream_t stream);

// ============================================================================
// 5. Latent MXFP4 MoE (512 experts, Top-10, latent=768, inter=4096, clamped ReLU2)
// ============================================================================

struct NemoChonkMoeScratch {
    int32_t* expert_counts = nullptr;    // [512]
    int32_t* expert_offsets = nullptr;   // [513]
    int32_t* expert_write_pos = nullptr; // [512]
    int32_t* active_experts = nullptr;   // [512]
    int32_t* num_active = nullptr;       // [1]
    int32_t* sorted_tk = nullptr;        // [max_tokens * 10]
    int32_t* sorted_t = nullptr;         // [max_tokens * 10]
    int32_t* inv_perm = nullptr;         // [max_tokens * 10] tk -> sorted pos
    __nv_bfloat16* grouped_in = nullptr; // [max_tokens * 10, 768]
    __nv_bfloat16* grouped_out = nullptr;// [max_tokens * 10, 768]
    int32_t* h_expert_offsets = nullptr; // pinned host [513]
    int32_t* h_active_experts = nullptr; // pinned host [512]
    // Pointer arrays for cublasGemmGroupedBatchedEx ([0..511]=W1, [512..1023]=W2)
    const void** d_A_ptrs = nullptr;
    const void** d_B_ptrs = nullptr;
    void** d_C_ptrs = nullptr;
    const void** h_A_ptrs = nullptr;
    const void** h_B_ptrs = nullptr;
    void** h_C_ptrs = nullptr;
};

// Unified high-speed Grouped Latent MXFP4 MoE (W1 + clamped_relu2 + W2 + weighted reduce + RMSNorm):
// - Prefill (allow_host_sync && T >= 16): GPU counting sort + 16-expert batch MXFP4->BF16 dequant + cuBLAS TC GEMM.
// - Decode/Verify (!allow_host_sync, 100% CUDA-graph safe!):
//     * T == 1: direct W1/W2 MXFP4 GEMV
//     * T >= 2: zero-sync GPU expert grouping + multi-token shared-expert MXFP4 W1/W2 (reads shared experts once!).
void nemochonk_moe_mxfp4_grouped_launch(
    cublasHandle_t cublas,
    const __nv_bfloat16* latent_in,     // [T, 768]
    const uint8_t* w1_mxfp4,            // [512, 4096, 384]
    const uint8_t* w1_scale,            // [512, 4096, 24]
    const uint8_t* w2_mxfp4,            // [512, 768, 2048]
    const uint8_t* w2_scale,            // [512, 768, 128]
    const int32_t* topk_ids,            // [T, 10]
    const float* topk_weights,          // [T, 10]
    const __nv_bfloat16* norm_w,        // [768]
    __nv_bfloat16* moe_mid,             // [T * 10, 4096]
    float* accum_f32,                   // [T, 768]
    __nv_bfloat16* dequant_scratch,     // >= 16 * 4096 * 768 BF16
    size_t dequant_scratch_elems,
    const NemoChonkMoeScratch& scratch,
    __nv_bfloat16* latent_out,          // [T, 768]
    int T,
    bool allow_host_sync,
    cudaStream_t stream);

// Sigmoid + score-space bias Top-10 routing with renormalization * 3.16.
void nemochonk_moe_route_topk10_launch(
    const float* logits,        // [T, 512] FP32
    const float* router_biases, // [512] FP32
    int32_t* topk_ids,          // [T, 10] int32
    float* topk_weights,        // [T, 10] FP32
    int T,
    cudaStream_t stream);

// Routed MXFP4 W1 [512, 4096, 384] + UE8M0 [512, 4096, 24] + clamped_relu2(16.0) -> [T * 10, 4096] BF16.
void nemochonk_moe_mxfp4_w1_launch(
    const __nv_bfloat16* latent_in, // [T, 768] BF16
    const uint8_t* w1_mxfp4,        // [512, 4096, 384] U8
    const uint8_t* w1_scale,        // [512, 4096, 24] U8
    const int32_t* topk_ids,        // [T, 10]
    __nv_bfloat16* mid_out,         // [T * 10, 4096] BF16
    int T,
    cudaStream_t stream);

// Routed MXFP4 W2 [512, 768, 2048] + UE8M0 [512, 768, 128] -> weighted sum -> RMSNorm(768) -> [T, 768] BF16.
void nemochonk_moe_mxfp4_w2_norm_launch(
    const __nv_bfloat16* mid_in,    // [T * 10, 4096] BF16
    const uint8_t* w2_mxfp4,        // [512, 768, 2048] U8
    const uint8_t* w2_scale,        // [512, 768, 128] U8
    const int32_t* topk_ids,        // [T, 10]
    const float* topk_weights,      // [T, 10]
    const __nv_bfloat16* norm_w,    // [768] BF16 (routed_expert_norm)
    float* accum_f32,               // [T, 768] FP32 scratch
    __nv_bfloat16* latent_out,      // [T, 768] BF16
    int T,
    cudaStream_t stream);

// ============================================================================
// 6. Small Model / MTP Indexing & State Utility Kernels
// ============================================================================

void nemochonk_build_q_seq_ids_prefill_launch(
    const int32_t* cu_seqlens, int32_t* q_seq_ids, int B, cudaStream_t stream);

void nemochonk_build_q_seq_ids_decode_launch(
    int32_t* q_seq_ids, int B, int q_len, cudaStream_t stream);

void nemochonk_gather_rows_bf16_launch(
    const __nv_bfloat16* src, const int32_t* indices, __nv_bfloat16* dst, int B, int D, cudaStream_t stream);

void nemochonk_mtp_gather_slot_h_launch(
    const __nv_bfloat16* pool, const int32_t* state_slots, __nv_bfloat16* out, int B, int D, cudaStream_t stream);

void nemochonk_mtp_save_verified_h_launch(
    const __nv_bfloat16* target_h, const int32_t* commit_lens, const int32_t* state_slots,
    __nv_bfloat16* pool, int B, int block_size, int D, cudaStream_t stream);

void nemochonk_mtp_init_step0_launch(
    const int32_t* anchor_tokens, const int32_t* prefix_lens, const int32_t* block_tables,
    int32_t* candidates_out, int32_t* step_tok, int32_t* step_pos, int32_t* step_slot,
    int B, int block_size, int max_blocks_per_seq, cudaStream_t stream);

void nemochonk_mtp_advance_step_launch(
    const int32_t* next_toks, const int32_t* prefix_lens, const int32_t* block_tables,
    int32_t* candidates_out, int32_t* step_tok, int32_t* step_pos, int32_t* step_slot,
    int B, int block_size, int draft_idx, int max_blocks_per_seq, cudaStream_t stream);

void nemochonk_mtp_build_commit_slots_launch(
    const int32_t* prefix_lens, const int32_t* commit_lens, const int32_t* block_tables,
    int32_t* slot_mapping, int B, int block_size, int max_blocks_per_seq, cudaStream_t stream);

} // namespace amperegen
