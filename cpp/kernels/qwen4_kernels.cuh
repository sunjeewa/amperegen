#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "model/qwen4_config.hpp"

namespace amperegen {

// ============================================================================
// 1. Hyper-Connections, PLE N-Gram Embedding, & MTP Fusion (qwen4_hc_ple.cu)
// ============================================================================

// Embed lookup repeated HC_COUNT=4 times into 4-stream hidden [T, 8192]
void qwen4_embed_repeat_hc_launch(
    const int32_t* token_ids,         // [T]
    const __nv_bfloat16* embed_table, // [VOCAB, 2048]
    __nv_bfloat16* hc_out,            // [T, 8192]
    int T,
    cudaStream_t stream);

// Grouped GemmaRMSNorm (+1): normalizes every group of `group_size` elements independently
// with weight (1.0f + w[col]) in FP32. Supports total_dim=8192, group_size=2048 or 8192, or D=2048.
// Optionally fuses w_inject [4, 8192] projection into inj_out [T, 4] (when total_dim==8192, group_size==2048).
void qwen4_group_rmsnorm_plus1_launch(
    const __nv_bfloat16* x,           // [T, total_dim]
    const __nv_bfloat16* weight,      // [total_dim]
    __nv_bfloat16* out,               // [T, total_dim]
    int T,
    int total_dim,
    int group_size,
    float eps,
    cudaStream_t stream,
    const __nv_bfloat16* w_inject = nullptr, // [4, 8192] (optional fused inj_proj)
    __nv_bfloat16* inj_out = nullptr);       // [T, 4]

// Elementwise SiLU(x * 0.25f) in-place on [T, 256] after w_down projection
void qwen4_hc_down_silu_scale_launch(
    __nv_bfloat16* x,                 // [T, 256]
    int T,
    cudaStream_t stream);

// HC input mix: mixed[t, d] = 0.25f * sum_{c=0..3} sigmoid(up[t, c*2048+d]) * h_normed[t, c*2048+d]
// Optionally fuses w_inject [4, 8192] projection into inj_out [T, 4] in the SAME pass over h_normed!
void qwen4_hc_mix_launch(
    const __nv_bfloat16* h_normed,    // [T, 8192]
    const __nv_bfloat16* up_logits,   // [T, 8192]
    __nv_bfloat16* mixed_out,         // [T, 2048]
    int T,
    cudaStream_t stream,
    const __nv_bfloat16* w_inject = nullptr, // [4, 8192] (optional fused inj_proj!)
    __nv_bfloat16* inj_out = nullptr);       // [T, 4]

// HC residual inject:
//   inj[t, c] = 2.0f * sigmoid(inj_logits[t, c] * 0.25f)
//   h[t, c*2048+d] += sub_out[t, d] * inj[t, c]
void qwen4_hc_inject_add_launch(
    __nv_bfloat16* h_inout,           // [T, 8192]
    const __nv_bfloat16* sub_out,     // [T, 2048]
    const __nv_bfloat16* inj_logits,  // [T, 4]
    int T,
    cudaStream_t stream);

// Fused HC residual inject add + next sublayer GroupRMSNorm(+1) (+ optional next w_inject [4, 8192]) in 1 pass!
// Updates h_inout in-place, writes normalized output into next_hc_normed [T, 8192], and when
// next_w_inject != nullptr && next_inj_out != nullptr, computes next_inj_out [T, 4] in-place safely
// (next_inj_out may alias inj_logits!).
void qwen4_hc_inject_add_rmsnorm_launch(
    __nv_bfloat16* h_inout,           // [T, 8192]
    const __nv_bfloat16* sub_out,     // [T, 2048]
    const __nv_bfloat16* inj_logits,  // [T, 4]
    const __nv_bfloat16* next_norm_w, // [8192]
    __nv_bfloat16* next_hc_normed,    // [T, 8192]
    int T,
    float eps,
    cudaStream_t stream,
    const __nv_bfloat16* next_w_inject = nullptr, // [4, 8192]
    __nv_bfloat16* next_inj_out = nullptr);       // [T, 4] (may alias inj_logits)

// Fused TC HC w_down [256, 8192] + SiLU(x*0.25) + optional w_inject [4, 8192] for small T (1..8).
// w_down_inj is contiguous [260, 8192] when inj_out != nullptr, else [256, 8192].
// splitk_buf: [8 * 17 * 128] floats (68 KB), splitk_cnt: [17] int32 zero-initialized once!
void qwen4_hc_down_inj_fused_launch(
    const __nv_bfloat16* hc_normed,   // [T, 8192]
    const __nv_bfloat16* w_down_inj,  // [260 or 256, 8192]
    __nv_bfloat16* down_out,          // [T, 256]
    __nv_bfloat16* inj_out,           // [T, 4] (nullable)
    float* splitk_buf,                // [8 * 17 * 128] FP32
    int32_t* splitk_cnt,              // [17] int32 (initialized to 0)
    int T,
    cudaStream_t stream);

// Fused TC HC w_up [8192, 256] + sigmoid mix for small T (1..8), never materializing hc_up [T, 8192]!
void qwen4_hc_up_mix_fused_launch(
    const __nv_bfloat16* hc_down,     // [T, 256]
    const __nv_bfloat16* w_up,        // [8192, 256]
    const __nv_bfloat16* hc_normed,   // [T, 8192]
    __nv_bfloat16* mixed_out,         // [T, 2048]
    int T,
    cudaStream_t stream);

// Fused TC HC w_up [8192, 256] + sigmoid mix for arbitrary T (prefill & C>=2 verify)!
// Never materializes hc_up [T, 8192] (-134 MB HBM traffic per call at T=4096).
void qwen4_hc_up_mix_prefill_launch(
    const __nv_bfloat16* hc_down,     // [T, 256]
    const __nv_bfloat16* w_up,        // [8192, 256]
    const __nv_bfloat16* hc_normed,   // [T, 8192]
    __nv_bfloat16* mixed_out,         // [T, 2048]
    int T,
    cudaStream_t stream);

// PLE N-gram gather (prefill/extend, varlen B sequences):
// Computes EOS-aware (s0, s1, s2), hashes 16 heads (8 bigram + 8 trigram),
// gathers 16x128 FP8 E4M3 from d_ngram_table (VRAM or zero-copy pinned mapped host),
// multiplies by ngram_weight_scale -> emb_out [total_T, 2048] BF16,
// and updates ple_tok_hist[slot, 2].
void qwen4_ple_ngram_gather_prefill_launch(
    const int32_t* token_ids,         // [total_T]
    const int32_t* cu_seqlens,        // [B + 1]
    const int32_t* state_slots,       // [B]
    int32_t* ple_tok_hist,            // [num_slots, 2]
    const int64_t* multipliers,       // [3]
    const int64_t* head_offsets,      // [16]
    const int64_t* head_vocab_sizes,  // [16]
    const uint8_t* ngram_table,       // [total_rows, 128] FP8 E4M3
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,           // [total_T, 2048]
    int B,
    int total_T,
    cudaStream_t stream);

// PLE N-gram gather (decode / spec-verify: B sequences x q_len tokens):
// If commit_inplace == true: updates ple_tok_hist[slot, 2] directly.
// If commit_inplace == false: saves post-step history to ple_tok_hist_inter [B, q_len, 2].
void qwen4_ple_ngram_gather_decode_verify_launch(
    const int32_t* token_ids,         // [B * q_len]
    const int32_t* state_slots,       // [B]
    int32_t* ple_tok_hist,            // [num_slots, 2]
    int32_t* ple_tok_hist_inter,      // [B, q_len, 2] (nullable if commit_inplace)
    const int64_t* multipliers,       // [3]
    const int64_t* head_offsets,      // [16]
    const int64_t* head_vocab_sizes,  // [16]
    const uint8_t* ngram_table,       // [total_rows, 128] FP8 E4M3
    float ngram_weight_scale,
    __nv_bfloat16* emb_out,           // [B * q_len, 2048]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

// PLE fused key/query GroupRMSNorm(+1) + signed-sqrt gate + gated-value + norm_conv:
// Inputs: kv_proj [T, 10240] = [key(8192) | val(2048)], h_in [T, 8192]
// Outputs: gv_out [T, 8192], gv_norm_out [T, 8192]
void qwen4_ple_gate_and_norm_launch(
    const __nv_bfloat16* kv_proj,     // [T, 10240]
    const __nv_bfloat16* h_in,        // [T, 8192]
    const __nv_bfloat16* norm_key,    // [8192]
    const __nv_bfloat16* norm_query,  // [8192]
    const __nv_bfloat16* norm_conv,   // [8192]
    __nv_bfloat16* gv_out,            // [T, 8192]
    __nv_bfloat16* gv_norm_out,       // [T, 8192]
    int T,
    float eps,
    cudaStream_t stream);

// PLE dilated causal conv1d (k=4, dilation=3, state_len=9) + SiLU + residual h += gv + conv_out
// Prefill (varlen B seqs): updates ple_conv_state [num_slots, 8192, 9] in-place.
void qwen4_ple_dilated_conv_prefill_launch(
    const __nv_bfloat16* gv_norm,     // [total_T, 8192]
    const __nv_bfloat16* gv,          // [total_T, 8192]
    const __nv_bfloat16* conv_w,      // [8192, 4]
    __nv_bfloat16* ple_conv_state,    // [num_slots, 8192, 9]
    const int32_t* state_slots,       // [B]
    const int32_t* cu_seqlens,        // [B + 1]
    __nv_bfloat16* h_inout,           // [total_T, 8192]
    int B,
    int total_T,
    cudaStream_t stream);

// PLE dilated causal conv1d for decode / spec-verify (B x q_len):
// If commit_inplace == false: does NOT mutate ple_conv_state; caller keeps gv_norm in verify_gv_norm!
void qwen4_ple_dilated_conv_decode_verify_launch(
    const __nv_bfloat16* gv_norm,     // [B * q_len, 8192]
    const __nv_bfloat16* gv,          // [B * q_len, 8192]
    const __nv_bfloat16* conv_w,      // [8192, 4]
    __nv_bfloat16* ple_conv_state,    // [num_slots, 8192, 9]
    const int32_t* state_slots,       // [B]
    __nv_bfloat16* h_inout,           // [B * q_len, 8192]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

// Commit PLE state (tok_hist + conv_state) after spec verify accept (commit_lens[b] in 1..q_len)
void qwen4_ple_commit_verify_launch(
    int32_t* ple_tok_hist,            // [num_slots, 2]
    const int32_t* ple_tok_hist_inter,// [B, q_len, 2]
    __nv_bfloat16* ple_conv_state,    // [num_slots, 8192, 9]
    const __nv_bfloat16* verify_gv_norm, // [B * q_len, 8192]
    const int32_t* state_slots,       // [B]
    const int32_t* commit_lens,       // [B]
    int B,
    int q_len,
    cudaStream_t stream);

// MTP fusion add: out[t, c*2048 + d] = e_proj[t, d] + h_proj[t*4 + c, d]
void qwen4_mtp_fuse_add_launch(
    const __nv_bfloat16* e_proj,      // [T, 2048]
    const __nv_bfloat16* h_proj,      // [T * 4, 2048]
    __nv_bfloat16* out,               // [T, 8192]
    int T,
    cudaStream_t stream);

// Fused embed_lookup + GemmaRMSNorm(+1) on [T, 2048] (eliminates 1 launch/step in MTP!)
void qwen4_embed_rmsnorm_plus1_launch(
    const int32_t* token_ids,         // [T]
    const __nv_bfloat16* embed_table, // [VOCAB, 2048]
    const __nv_bfloat16* norm_w,      // [2048]
    __nv_bfloat16* out,               // [T, 2048]
    int T,
    float eps,
    cudaStream_t stream);

// Fused MTP fuse_add + GroupRMSNorm(+1) on [T, 4, 2048] (writes both fused_out and hc_normed_out!)
void qwen4_mtp_fuse_add_rmsnorm_launch(
    const __nv_bfloat16* e_proj,      // [T, 2048]
    const __nv_bfloat16* h_proj,      // [T * 4, 2048]
    const __nv_bfloat16* norm_w,      // [8192]
    __nv_bfloat16* fused_out,         // [T, 8192]
    __nv_bfloat16* hc_normed_out,     // [T, 8192]
    int T,
    float eps,
    cudaStream_t stream);

// Gather last token of each sequence from [total_T, D] -> [B, D]
void qwen4_gather_last_rows_launch(
    const __nv_bfloat16* src,         // [total_T, D]
    const int32_t* last_indices,      // [B]
    __nv_bfloat16* dst,               // [B, D]
    int B,
    int D,
    cudaStream_t stream);

// Gather last committed HC row from verify [B, q_len, 8192] -> last_hc[state_slots[b]]
void qwen4_mtp_save_last_hc_verify_launch(
    const __nv_bfloat16* hc_verify,   // [B * q_len, 8192]
    const int32_t* state_slots,       // [B]
    const int32_t* commit_lens,       // [B]
    __nv_bfloat16* last_hc_pool,      // [num_slots, 8192]
    int B,
    int q_len,
    cudaStream_t stream);

// Gather last_hc_pool[state_slots[b]] -> dst[b] (size 8192 BF16)
void qwen4_mtp_load_last_hc_launch(
    const __nv_bfloat16* last_hc_pool,// [num_slots, 8192]
    const int32_t* state_slots,       // [B]
    __nv_bfloat16* dst,               // [B, 8192]
    int B,
    cudaStream_t stream);

// Prepare MTP propose init: fills draft_positions[B, block_size], sets out_candidates[b, 0] = anchor_ids[b],
// cur_tok[b] = anchor_ids[b], and copies pools.index_k_tail[slot] -> temp_index_k_tail[b].
void qwen4_mtp_propose_init_launch(
    const int32_t* anchor_ids,        // [B]
    const int32_t* prefix_lens,       // [B]
    const int32_t* state_slots,       // [B]
    const __nv_bfloat16* last_hc_pool,// [num_slots, 8192]
    __nv_bfloat16* cur_hc,            // [B, 8192]
    int32_t* cur_tok,                 // [B]
    int32_t* draft_positions,         // [B * block_size]
    int32_t* out_candidates,          // [B * block_size]
    int B,
    int block_size,
    cudaStream_t stream);

// Copy committed index_k_tail[state_slots[b]] -> temp_index_k_tail[b] (for speculative steps s >= 1)
void qwen4_mtp_copy_tail_to_temp_launch(
    const __nv_bfloat16* index_k_tail,// [num_slots, 3, 128]
    const int32_t* state_slots,       // [B]
    __nv_bfloat16* temp_tail,         // [B, 3, 128]
    int B,
    cudaStream_t stream);

// Compute per-step MTP positions, seq_lens, and slot_mapping inside CUDA graph
void qwen4_mtp_prep_step_meta_launch(
    const int32_t* prefix_lens,       // [B]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    int32_t* mtp_positions,           // [B]
    int32_t* mtp_seq_lens,            // [B]
    int32_t* mtp_slot_mapping,        // [B]
    int32_t* temp_slots,              // [B] (0..B-1)
    int B,
    int max_blocks_per_seq,
    int step,
    cudaStream_t stream);

// Commit greedy step into cur_tok[b] and out_candidates[b * block_size + step + 1]
void qwen4_mtp_commit_greedy_step_launch(
    const int32_t* next_tok,          // [B]
    int32_t* cur_tok,                 // [B]
    int32_t* out_candidates,          // [B * block_size]
    int step,
    int B,
    int block_size,
    cudaStream_t stream);

// Sample top-16 step (with greedy fallback per seq) into cur_tok, out_candidates, all_topk_ids, all_q_rows
void qwen4_mtp_sample_step_top16_launch(
    const int32_t* step_topk_ids,     // [B, 16]
    const float* step_topk_vals,      // [B, 16]
    const float* temperatures,        // [B]
    const uint8_t* greedy_mask,       // [B]
    const float* uniforms,            // [B, block_size - 1]
    int32_t* all_topk_ids,            // [B, block_size - 1, 16]
    float* all_q_rows,                // [B, block_size - 1, 16]
    int32_t* cur_tok,                 // [B]
    int32_t* out_candidates,          // [B * block_size]
    int step,
    int B,
    int block_size,
    cudaStream_t stream);

// Prepare MTP verify-commit inputs for B * (block_size - 1) tokens (j = 0..block_size-2):
//   commit_tok_ids[b, j] = candidates[b * block_size + j + 1]
//   commit_hc[b, j]      = hc_verify[b * block_size + j]
//   commit_pos[b, j]     = prefix_lens_before[b] + j
//   commit_slot_map[b,j] = block_tables[b, pos>>4]*16 + (pos&15)
//   active_lens[b]       = max(0, commit_lens[b] - 1)
void qwen4_mtp_prep_verify_commit_launch(
    const int32_t* candidates,        // [B * block_size]
    const __nv_bfloat16* hc_verify,   // [B * block_size, 8192]
    const int32_t* prefix_lens_before,// [B]
    const int32_t* commit_lens,       // [B]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    int32_t* commit_tok_ids,          // [B * (block_size - 1)]
    __nv_bfloat16* commit_hc,         // [B * (block_size - 1), 8192]
    int32_t* commit_positions,        // [B * (block_size - 1)]
    int32_t* commit_slot_mapping,     // [B * (block_size - 1)]
    int32_t* active_lens,             // [B]
    int B,
    int block_size,
    int max_blocks_per_seq,
    cudaStream_t stream);

// ============================================================================
// 2. Gated DeltaNet (30 layers, K=16, V=32, D=128, FP32 SSM, sigmoid gate)
//    (qwen4_gdn.cu)
// ============================================================================
struct Qwen4GdnPrefillWorkspace {
    float* g_cum = nullptr;           // [max_T * 32]
    __nv_bfloat16* q_norm = nullptr;  // [max_T * 16 * 128]
    __nv_bfloat16* k_norm = nullptr;  // [max_T * 16 * 128]
    __nv_bfloat16* w = nullptr;       // [max_T * 32 * 128]
    __nv_bfloat16* u = nullptr;       // [max_T * 32 * 128]
    __nv_bfloat16* v_new = nullptr;   // [max_T * 32 * 128]
    __nv_bfloat16* h_chunks = nullptr;// [max_chunks * 32 * 128 * 128]
    int32_t* cu_chunks = nullptr;     // [64]
    int max_T = 0;
};

void qwen4_gdn_conv1d_prefill_launch(
    const __nv_bfloat16* qkvz,        // [total_T, 12288]
    const __nv_bfloat16* conv_w,      // [8192, 4]
    __nv_bfloat16* conv_states,       // [num_slots, 8192, 3]
    const int32_t* state_slots,       // [B]
    const int32_t* cu_seqlens,        // [B + 1]
    __nv_bfloat16* conv_out,          // [total_T, 8192]
    int B,
    int total_T,
    cudaStream_t stream);

void qwen4_gdn_conv1d_decode_verify_launch(
    const __nv_bfloat16* qkvz,        // [B * q_len, 12288]
    const __nv_bfloat16* conv_w,      // [8192, 4]
    __nv_bfloat16* conv_states,       // [num_slots, 8192, 3]
    __nv_bfloat16* conv_inter,        // [B, q_len, 8192, 3] (nullable if commit_inplace)
    const int32_t* state_slots,       // [B]
    __nv_bfloat16* conv_out,          // [B * q_len, 8192]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

// FP32 SSM state [num_slots, 32, 128, 128]
void qwen4_gdn_recurrent_decode_verify_launch(
    const __nv_bfloat16* conv_out,    // [B * q_len, 8192]
    const __nv_bfloat16* ba,          // [B * q_len, 64]
    const float* A_log,               // [32]
    const float* dt_bias,             // [32]
    float* ssm_states,                // [num_slots, 32, 128, 128] FP32
    const int32_t* state_slots,       // [B]
    __nv_bfloat16* out,               // [B * q_len, 32, 128]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream);

// Single-launch replay commit across all 30 GDN layers (FP32 ssm_states + BF16 conv_states)
void qwen4_gdn_commit_replay_states_launch(
    float* const* ssm_states_ptrs,            // device array [30]
    __nv_bfloat16* const* conv_states_ptrs,   // device array [30]
    __nv_bfloat16* const* conv_inter_ptrs,    // device array [30]
    const __nv_bfloat16* const* conv_out_ptrs,// device array [30]
    const __nv_bfloat16* const* ba_ptrs,      // device array [30]
    const float* const* A_log_ptrs,           // device array [30]
    const float* const* dt_bias_ptrs,         // device array [30]
    const int32_t* state_slots,               // [B]
    const int32_t* commit_lens,               // [B]
    int B,
    int q_len,
    cudaStream_t stream);

// Tensor Core Chunk-64 WY prefill (FP32 ssm_states!, warp-specialized inter-state, block-16 tril inverse).
// When qkvz != nullptr && norm_w != nullptr, fuses per-head RMSNorm + sigmoid(z) directly into chunk_output
// (eliminating the separate gdn_norm launch and ws.gdn_out HBM round-trip)!
void qwen4_gdn_chunked_prefill_launch(
    const __nv_bfloat16* conv_out,    // [total_T, 8192]
    const __nv_bfloat16* ba,          // [total_T, 64]
    const float* A_log,               // [32]
    const float* dt_bias,             // [32]
    float* ssm_states,                // [num_slots, 32, 128, 128] FP32
    const int32_t* state_slots,       // [B]
    const int32_t* cu_seqlens,        // [B + 1]
    __nv_bfloat16* out,               // [total_T, 32, 128] (raw o, or fused normed*sigmoid(z) if qkvz!=null)
    Qwen4GdnPrefillWorkspace& ws,
    int B,
    int total_T,
    cudaStream_t stream,
    const __nv_bfloat16* qkvz = nullptr,   // [total_T, 12288] (optional fused gdn_norm)
    const __nv_bfloat16* norm_w = nullptr, // [128] (optional fused gdn_norm)
    float norm_eps = 1e-6f);

// Plain RMSNorm (NO +1) per 128-dim head, multiplied by SIGMOID(z)!
// qkvz: [T, 12288], z starts at col 8192.
void qwen4_gdn_rmsnorm_sigmoid_gated_launch(
    const __nv_bfloat16* o,           // [T, 4096]
    const __nv_bfloat16* qkvz,        // [T, 12288]
    const __nv_bfloat16* weight,      // [128]
    __nv_bfloat16* out,               // [T, 4096]
    int T,
    float eps,
    cudaStream_t stream);

// ============================================================================
// 3. Qwen Sparse Attention (QSA: 16Q/2KV, d=256, partial RoPE 64/256,
//    4:1 group-4 indexer budget=2048 -> top-512 groups) (qwen4_qsa.cu)
// ============================================================================

// Fused Q/gate split + QK GemmaRMSNorm(+1) + partial NeoX RoPE(64/256) + FP8 KV write.
// qkv: [T, 9216] = [q_gate(8192) | k(512) | v(512)]
// If q_out == nullptr (MTP KV-only materialization): skips Q/gate output, only writes K/V!
// If commit_lens != nullptr (MTP verify commit of B x q_len slots): only writes slot if qi < commit_lens[b] - 1!
void qwen4_qsa_qkv_prep_and_kv_write_launch(
    const __nv_bfloat16* qkv,         // [T, 9216]
    const __nv_bfloat16* q_norm_w,    // [256]
    const __nv_bfloat16* k_norm_w,    // [256]
    const float* rope_cos,            // [max_pos, 32]
    const float* rope_sin,            // [max_pos, 32]
    const int32_t* positions,         // [T]
    __nv_bfloat16* q_out,             // [T, 16, 256] (nullable for KV-only)
    __nv_bfloat16* gate_out,          // [T, 16, 256] (nullable for KV-only)
    __nv_fp8_e4m3* k_cache,           // [num_blocks, 16, 2, 256]
    __nv_fp8_e4m3* v_cache,           // [num_blocks, 16, 2, 256]
    const int32_t* slot_mapping,      // [T]
    int T,
    float eps,
    cudaStream_t stream,
    const int32_t* commit_lens_minus1 = nullptr, // optional [B] mask for MTP verify commit
    int q_len_for_mask = 0,
    const int32_t* mrope_pos = nullptr,          // optional [T, 3] (t, h, w) for multimodal prefill
    const int32_t* state_slots = nullptr,        // optional [B] for decode/verify mrope_delta lookup
    const int32_t* slot_mrope_delta = nullptr,   // optional [max_slots] scalar offset for decode/verify
    int q_len_for_slot = 1);

// Indexer Q prep (GemmaRMSNorm(+1) + partial RoPE 64/128):
// Reads iq from iqk[:, 0..511] (stride 640) -> writes iq_out [T, 4, 128] BF16.
void qwen4_qsa_indexer_q_prep_launch(
    const __nv_bfloat16* iqk,         // [T, 640]
    const __nv_bfloat16* iq_norm_w,   // [128]
    const float* rope_cos,            // [max_pos, 32]
    const float* rope_sin,            // [max_pos, 32]
    const int32_t* positions,         // [T]
    __nv_bfloat16* iq_out,            // [T, 4, 128]
    int T,
    float eps,
    cudaStream_t stream,
    const int32_t* mrope_pos = nullptr,
    const int32_t* state_slots = nullptr,
    const int32_t* slot_mrope_delta = nullptr,
    int q_len_for_slot = 1);

// Indexer K update (prefill / extend, varlen B seqs):
// Reads ik_raw from iqk[:, 512..639] (stride 640).
// Maintains per-slot index_k_tail [num_slots, 3, 128] BF16,
// compresses every completed 4-token group (FP32 mean -> BF16 -> GemmaRMSNorm(+1) -> partial RoPE at 4*g),
// and writes into paged index_k_cache [num_blocks, 4, 128] BF16 via block_tables!
void qwen4_qsa_indexer_k_prefill_launch(
    const __nv_bfloat16* iqk,         // [total_T, 640]
    const __nv_bfloat16* ik_norm_w,   // [128]
    const float* rope_cos,            // [max_pos, 32]
    const float* rope_sin,            // [max_pos, 32]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    const int32_t* state_slots,       // [B]
    const int32_t* cu_seqlens_q,      // [B + 1]
    const int32_t* kv_lens,           // [B] total KV len AFTER this chunk
    __nv_bfloat16* index_k_cache,     // [num_blocks, 4, 128]
    __nv_bfloat16* index_k_tail,      // [num_slots, 3, 128]
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    float eps,
    cudaStream_t stream,
    const int32_t* mrope_pos = nullptr,          // optional [total_T, 3]
    int32_t* qsa_tail_mrope_pos = nullptr);      // optional [num_slots, 3] (per QSA layer)

// Indexer K update (decode / spec-verify: B x q_len tokens):
// If commit_inplace == true: updates index_k_tail[slot] directly.
// If commit_inplace == false: does NOT mutate index_k_tail[slot] and saves raw ik into verify_ik_raw [B*q_len, 128].
// If use_custom_active_lens != nullptr: processes active_lens[b] tokens per seq (for MTP verify commit!).
void qwen4_qsa_indexer_k_decode_verify_launch(
    const __nv_bfloat16* iqk,         // [B * q_len, 640]
    const __nv_bfloat16* ik_norm_w,   // [128]
    const float* rope_cos,            // [max_pos, 32]
    const float* rope_sin,            // [max_pos, 32]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    const int32_t* state_slots,       // [B]
    const int32_t* seq_lens,          // [B] total len INCLUDING these q_len tokens (or prefix + active for MTP)
    __nv_bfloat16* index_k_cache,     // [num_blocks, 4, 128]
    __nv_bfloat16* index_k_tail,      // [num_slots, 3, 128]
    __nv_bfloat16* verify_ik_raw,     // [B * q_len, 128] (nullable if commit_inplace)
    int B,
    int q_len,
    int max_blocks_per_seq,
    bool commit_inplace,
    float eps,
    cudaStream_t stream,
    const int32_t* active_lens = nullptr, // optional [B]: actual tokens to commit per seq (<= q_len)
    const int32_t* prefix_lens_before = nullptr, // required if active_lens != nullptr
    const int32_t* slot_mrope_delta = nullptr,   // optional [num_slots]
    int32_t* qsa_tail_mrope_pos = nullptr);      // optional [num_slots, 3] (per QSA layer)

// Single-launch commit of index_k_tail across all 10 QSA layers after spec verify accept!
void qwen4_qsa_indexer_commit_tail_launch(
    __nv_bfloat16* const* index_k_tail_ptrs,   // device array [10]
    const __nv_bfloat16* const* verify_ik_ptrs,// device array [10]
    const int32_t* state_slots,                // [B]
    const int32_t* seq_lens_before,            // [B] committed len BEFORE this verify step
    const int32_t* commit_lens,                // [B] accepted count in [1..q_len]
    int B,
    int q_len,
    cudaStream_t stream,
    int32_t* const* qsa_tail_mrope_pos_ptrs = nullptr); // optional device array [10] of [num_slots, 3]

// QSA Top-512 Group Scorer + Selector:
// For each query token `q_idx` with `q_pos` (`comp_g = (q_pos + 1) / 4`):
//   If `comp_g > 512`, computes g_score[g] = sum_{h=0..3} ReLU(dot(iq[h], index_k_cache[g])) / sqrt(128)
//   and selects the 512 highest-scoring group IDs into top_groups[q_idx, 512]!
//   If `comp_g <= 512`, does nothing (attention kernel takes the dense causal fast path).
// Works for BOTH prefill (total_q queries) AND decode/verify (B * q_len queries)!
void qwen4_qsa_select_topk_groups_launch(
    const __nv_bfloat16* iq,          // [total_q, 4, 128]
    const __nv_bfloat16* index_k_cache,// [num_blocks, 4, 128]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    const int32_t* q_seq_idx,         // [total_q] sequence index b in [0..B-1] (nullable if uniform q_len)
    const int32_t* q_positions,       // [total_q] absolute position of each query token
    float* score_scratch,             // [total_q, max_groups_stride] FP32
    int32_t* top_groups_out,          // [total_q, 512] int32
    int total_q,
    int uniform_q_len,                // >0 if q_seq_idx == nullptr (seq = q_idx / uniform_q_len)
    int max_blocks_per_seq,
    int max_groups_stride,            // >= ceil(max_seq_len / 4)
    cudaStream_t stream);

// QSA Decode / Verify Attention (16Q/2KV, d=256, GQA 8x, FP8 KV, fused sigmoid(gate)):
// Automatically handles BOTH dense (comp_g <= 512) and sparse (comp_g > 512 using top_groups)!
void qwen4_qsa_attn_decode_fp8_launch(
    const __nv_bfloat16* q,           // [B * q_len, 16, 256]
    const __nv_bfloat16* gate,        // [B * q_len, 16, 256]
    const __nv_fp8_e4m3* k_cache,     // [num_blocks, 16, 2, 256]
    const __nv_fp8_e4m3* v_cache,     // [num_blocks, 16, 2, 256]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    const int32_t* seq_lens,          // [B] total length INCLUDING current q_len tokens
    const int32_t* top_groups,        // [B * q_len, 512] (nullable if max_seq_len_hint <= 2051)
    __nv_bfloat16* out,               // [B * q_len, 16, 256]
    float* splitk_out,                // [B * q_len, 16, max_splits, 256]
    float* splitk_lse,                // [B * q_len, 16, max_splits, 2]
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    cudaStream_t stream);

// QSA Prefill / Extend Causal Attention (16Q/2KV, d=256, GQA 8x, FP8 KV, fused sigmoid(gate)):
// Tokens with comp_g <= 512 use Tensor Core FA-2 dense causal;
// Tokens with comp_g > 512 use Tensor Core Sparse QSA over top_groups[tok, 512] + tail!
void qwen4_qsa_attn_prefill_fp8_launch(
    const __nv_bfloat16* q,           // [total_q, 16, 256]
    const __nv_bfloat16* gate,        // [total_q, 16, 256]
    const __nv_fp8_e4m3* k_cache,     // [num_blocks, 16, 2, 256]
    const __nv_fp8_e4m3* v_cache,     // [num_blocks, 16, 2, 256]
    const int32_t* block_tables,      // [B, max_blocks_per_seq]
    const int32_t* cu_seqlens_q,      // [B + 1]
    const int32_t* kv_lens,           // [B]
    const int32_t* top_groups,        // [total_q, 512] (nullable if all kv_lens <= 2051)
    __nv_bfloat16* out,               // [total_q, 16, 256]
    int B,
    int max_q_len,
    int max_kv_len_hint,
    int max_blocks_per_seq,
    cudaStream_t stream);

// ============================================================================
// 4. Sparse MoE (256 NVFP4 Experts + Shared Expert + BF16 MTP MoE) (qwen4_moe.cu)
// ============================================================================

// Router top-8: BF16 router logits -> FP32 softmax -> top-8 -> renormalize weights (sum = 1.0)
void qwen4_moe_route_topk8_launch(
    const __nv_bfloat16* logits,      // [T, 256] BF16 (matches canonical Qwen4MoeTextTopKRouter)
    int32_t* topk_ids,                // [T, 8]
    float* topk_weights,              // [T, 8]
    int T,
    cudaStream_t stream);

// Fused Router top-8 + Expert Grouper in 1 launch (T <= 8, CUDA-graph safe!):
// When T >= 2 && grp_scratch != nullptr, also populates grp_expert/grp_count/grp_slots directly from SMEM!
void qwen4_moe_route_topk8_and_group_launch(
    const __nv_bfloat16* logits,      // [T, 256]
    int32_t* topk_ids,                // [T, 8]
    float* topk_weights,              // [T, 8]
    int32_t* grp_scratch,             // [T * 8 * 6] (nullable if T == 1)
    int T,
    cudaStream_t stream);

// Single-launch 70-CTA fused w_route_sh [1281, 2048] GEMM + topk8 + expert grouper (T <= 8, CUDA-graph safe!)
// Zero tail-wave penalty on 70 SMs + zero extra launch for route_topk8_and_group!
// router_cnt: [1] int32 zero-initialized ONCE at workspace init.
void qwen4_moe_route_sh_fused_launch(
    const __nv_bfloat16* x,           // [T, 2048]
    const __nv_bfloat16* w_route_sh,  // [1281, 2048] = [256 router | 1024 sh_gu | 1 sh_gate]
    __nv_bfloat16* router_logits,     // [T, 256]
    __nv_bfloat16* sh_gate_up,        // [T, 1024]
    __nv_bfloat16* sh_gate_logit,     // [T]
    int32_t* topk_ids,                // [T, 8]
    float* topk_weights,              // [T, 8]
    int32_t* grp_scratch,             // [T * 8 * 6] (nullable if T == 1)
    int32_t* router_cnt,              // [1] int32 (zero-init once)
    int T,
    cudaStream_t stream);

// Fused Shared Expert SiLU*Up + w_sh_down [2048, 512] TC GEMM + Routed MoE sum8 + Gated Add (T <= 8)!
// Replaces silu_mul + w_sh_down + moe_sum8 + add_shared_gated in 1 single Tensor Core launch!
void qwen4_moe_sh_down_sum8_tc_launch(
    const __nv_bfloat16* sh_gate_up,    // [T, 1024]
    const __nv_bfloat16* w_sh_down,     // [2048, 512]
    const __nv_bfloat16* sh_gate_logit, // [T]
    const float* moe_partial_f32,       // [T * 8, 2048]
    __nv_bfloat16* out,                 // [T, 2048]
    int T,
    cudaStream_t stream);

// Shared expert gate + add: out[t, d] += sh_down_out[t, d] * sigmoid(sh_gate_logit[t])
void qwen4_moe_add_shared_gated_launch(
    __nv_bfloat16* out,               // [T, 2048]
    const __nv_bfloat16* sh_down_out, // [T, 2048]
    const __nv_bfloat16* sh_gate_logit,// [T]
    int T,
    cudaStream_t stream);

// Pre-allocate small static Blackwell MoE activation scratch before CUDA graph capture (idempotent).
void qwen4_moe_ensure_scratch();

// Fused sm_80 / Blackwell sm_120a NVFP4 MoE Decode (T <= 16, 100% CUDA-graph safe, auto expert-grouped for T >= 2!)
// w13 layout: [256, 1024, 1024] u8 (rows 0..511 gate, 512..1023 up), w13_scale2 [256, 2]
// If out == nullptr: skips moe_sum8 (caller fuses sum8 into qwen4_moe_sh_down_sum8_tc_launch!).
// If already_grouped == true: skips group_experts kernel (already done by route_topk8_and_group!).
// If m16n8k64_layout == true: weights are packed via muse_pack_nvfp4_u8_m16n8k64_launch and
// dispatched to native Blackwell sm_120a/sm_121a m16n8k64 block-scaled FP4 Tensor Core MMA.
void qwen4_moe_nvfp4_decode_launch(
    const __nv_bfloat16* x,           // [T, 2048]
    const int32_t* topk_ids,          // [T * 8]
    const float* topk_weights,        // [T * 8]
    const uint8_t* w13_u8,            // [256, 1024, 1024]
    const uint8_t* w13_scale,         // [256, 1024, 128]
    const float* w13_scale2,          // [256, 2]
    const uint8_t* w2_u8,             // [256, 2048, 256]
    const uint8_t* w2_scale,          // [256, 2048, 32]
    const float* w2_scale2,           // [256]
    __nv_bfloat16* mid_buf,           // [T * 8, 512]
    float* partial_out_buf,           // [T * 8, 2048]
    int32_t* grp_scratch,             // [T * 8 * 6] (nullable for ungrouped)
    __nv_bfloat16* out,               // [T, 2048] (nullable if fused sum8)
    int T,
    cudaStream_t stream,
    bool already_grouped = false,
    bool all_normal_scales = false,
    bool m16n8k64_layout = false);

// Fused 100%-GPU Grouped-MoE NVFP4 Tensor Core Prefill & Multi-Request Verify (T >= 16 on Blackwell, T > 16 on sm_80).
// 100% CUDA-graph safe (zero sync, zero D2H/H2D, zero BF16 weight dequant!).
// Uses already-packed Warp-MMA weights directly with BM=8/16/32/64 M-tiling, PTX L2 prefetch,
// fused W13+SwiGLU, and vectorized scatter-reduce (+ optional fused shared-expert gate dot & add!).
void qwen4_moe_nvfp4_prefill_launch(
    const __nv_bfloat16* x,           // [T, 2048]
    const int32_t* topk_ids,          // [T * 8]
    const float* topk_weights,        // [T * 8]
    const uint8_t* w13_u8,            // [256, 1024, 1024] warp-MMA or m16n8k64 packed
    const uint8_t* w13_scale,         // [256, 1024, 128] warp-MMA packed
    const float* w13_scale2,          // [256, 2]
    const uint8_t* w2_u8,             // [256, 2048, 256] warp-MMA or m16n8k64 packed
    const uint8_t* w2_scale,          // [256, 2048, 32] warp-MMA packed
    const float* w2_scale2,           // [256]
    int32_t* d_cur,                   // [256]
    int4* d_tile_meta,                // [max_tiles] (e, row_start, row_cnt, 0)
    int32_t* d_num_tiles,             // [1]
    int32_t* moe_tok_idx,             // [T * 8]
    int32_t* moe_src2dst,             // [T * 8]
    float* moe_w_sorted,              // [T * 8]
    uint2* x_mma_buf,                 // [T, 512] uint2 (reuses moe_x_sorted!)
    uint2* mid_mma_buf,               // [T * 8, 128] uint2 (reuses moe_mid!)
    __nv_bfloat16* out_sorted,        // [T * 8, 2048]
    __nv_bfloat16* out,               // [T, 2048]
    int T,
    cudaStream_t stream,
    bool all_normal_scales = false,
    const __nv_bfloat16* sh_down = nullptr,   // optional [T, 2048] fused shared gated add!
    const __nv_bfloat16* w_sh_gate = nullptr, // optional [1, 2048] fused dot(x, w_sh_gate) -> sigmoid!
    bool m16n8k64_layout = false);

// Graph-capturable L2 expert weight prefetcher (issues PTX prefetch.global.L2 on active experts).
// Safe to launch on an auxiliary stream inside a CUDA graph fork-join branch!
void qwen4_moe_l2_prefetch_experts_launch(
    const int32_t* topk_ids,          // [T * 8]
    const uint8_t* w_u8,              // [256, expert_bytes]
    size_t expert_bytes,
    int T,
    cudaStream_t stream);

// Offline warp-MMA layout packers for NVFP4 MoE weights (zero extra VRAM, zero quality loss!):
//   W_packed: uint4[N/16, K/64, 32] (512B coalesced per warp LDG.128, matches unpack_e2m1x8_to_h2x4_raw)
//   S_packed: uint2[N/16, K/64, 8]  (64B coalesced per warp LDG.64, exact 2x32B sectors)
void qwen4_pack_nvfp4_u8_mma_launch(
    const uint8_t* src_u8,            // [N, K/2] row-major
    uint8_t* dst_u8,                  // [N/16, K/64, 32] uint4
    int N,
    int K,
    cudaStream_t stream);

void qwen4_pack_nvfp4_scale_mma_launch(
    const uint8_t* src_scale,         // [N, K/16] row-major FP8 E4M3
    uint8_t* dst_scale,               // [N/16, K/64, 8] uint2
    int N,
    int K,
    cudaStream_t stream,
    int32_t* d_has_non_normal = nullptr); // optional: set to 1 if any byte < 0x08 or > 0x7E

// 128B-coalesced NVFP4 (warp-MMA packed) -> BF16 dequant for one expert matrix [N, K]
void qwen4_dequant_nvfp4_matrix_launch(
    const uint8_t* w_u8,              // [N, K/2]
    const uint8_t* w_scale,           // [N, K/16]
    float scale2,
    __nv_bfloat16* out_bf16,          // [N, K]
    int N,
    int K,
    cudaStream_t stream);

// Prefill MoE helpers (split gate[0..511] / up[512..1023] layout!)
void qwen4_moe_gather_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* token_idx,
    __nv_bfloat16* dst,
    int total_rows,
    int D,
    cudaStream_t stream);

// SwiGLU + routing weight on split gate_up [rows, 1024] (0..511 gate, 512..1023 up) -> [rows, 512]
void qwen4_moe_swiglu_weighted_launch(
    const __nv_bfloat16* gate_up,     // [rows, 1024]
    const float* weights,             // [rows]
    __nv_bfloat16* out,               // [rows, 512]
    int rows,
    cudaStream_t stream);

void qwen4_moe_scatter_reduce_launch(
    const __nv_bfloat16* expert_out,  // [T * 8, 2048]
    const int32_t* src2dst,           // [T * 8]
    __nv_bfloat16* out,               // [T, 2048]
    int T,
    cudaStream_t stream);

// Fused BF16 Stacked MoE Decode for MTP layer 0 (T <= 16, 100% CUDA-graph safe!)
// If out == nullptr: skips moe_sum8 (caller fuses sum8 into qwen4_moe_sh_down_sum8_tc_launch!).
void qwen4_moe_bf16_decode_launch(
    const __nv_bfloat16* x,               // [T, 2048]
    const int32_t* topk_ids,              // [T * 8]
    const float* topk_weights,            // [T * 8]
    const __nv_bfloat16* w_experts_gu,    // [256, 1024, 2048]
    const __nv_bfloat16* w_experts_down,  // [256, 2048, 512]
    __nv_bfloat16* mid_buf,               // [T * 8, 512]
    float* partial_out_buf,               // [T * 8, 2048]
    __nv_bfloat16* out,                   // [T, 2048] (nullable if fused sum8)
    int T,
    cudaStream_t stream);

// Fast GPU BF16 -> NVFP4 (block16 E2M1 + FP8 E4M3 scale + FP32 scale2) quantizer
// for lossless draft-only MTP expert compression (1,048,576 BF16s per submatrix).
void qwen4_quantize_bf16_to_nvfp4_submats_launch(
    const __nv_bfloat16* src_bf16,        // [num_submats * 1048576]
    uint8_t* dst_u8,                      // [num_submats * 524288]
    uint8_t* dst_scale,                   // [num_submats * 65536]
    float* dst_scale2,                    // [num_submats]
    int num_submats,
    cudaStream_t stream);

// ============================================================================
// 5. State Slot & KV Block Copy Utilities (Prefix Cache) (qwen4_hc_ple.cu)
// ============================================================================
void qwen4_copy_state_slot_launch(
    float* const* gdn_ssm_ptrs,           // device array [30]
    __nv_bfloat16* const* gdn_conv_ptrs,  // device array [30]
    __nv_bfloat16* const* qsa_tail_ptrs,  // device array [10]
    int32_t* ple_tok_hist,                // [num_slots, 2]
    __nv_bfloat16* ple_conv_state,        // [num_slots, 8192, 9]
    int dst_slot,
    int src_slot,
    cudaStream_t stream);

void qwen4_copy_kv_block_launch(
    __nv_fp8_e4m3* const* k_cache_ptrs,   // device array [num_layers] (10 for target, 1 for MTP)
    __nv_fp8_e4m3* const* v_cache_ptrs,   // device array [num_layers]
    __nv_bfloat16* const* idx_k_ptrs,     // device array [num_layers]
    int num_layers,
    int dst_block,
    int src_block,
    cudaStream_t stream);

void qwen4_reset_state_slot_launch(
    float* const* gdn_ssm_ptrs,           // device array [30]
    __nv_bfloat16* const* gdn_conv_ptrs,  // device array [30]
    __nv_bfloat16* const* qsa_tail_ptrs,  // device array [10]
    int32_t* ple_tok_hist,                // [num_slots, 2]
    __nv_bfloat16* ple_conv_state,        // [num_slots, 8192, 9]
    int slot,
    cudaStream_t stream);

} // namespace amperegen
