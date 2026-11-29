#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// ============================================================================
// Inkling-2-Mini Loop, AttnRes, Norms, Controllers, Logit Softcap (inkling2_loop.cu)
// ============================================================================

// Embed lookup [T] -> BF16 [T, 2304] followed by RMSNorm -> FP32 [T, 2304] (for initial partial)
void inkling2_embed_norm_launch(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    const __nv_bfloat16* embed_norm_w,
    float* out_fp32,
    int T,
    cudaStream_t stream);

// RMSNorm: FP32 [T, D] -> BF16 [T, D] (weighted, eps=1e-6)
void inkling2_rms_norm_f32_to_bf16_launch(
    const float* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T,
    int D,
    cudaStream_t stream);

// Attention Residuals (normalize_values=True) over M sources in FP32:
// sources_ptrs[0..M-1] are FP32 [T, D]. If partial_addend_bf16 != nullptr,
// the LAST source (M-1) is computed on the fly as sources_ptrs[M-1] + float(partial_addend_bf16)!
// If partial_replace_bf16 != nullptr, the LAST source (M-1) is read from BF16 partial_replace_bf16!
// Outputs num_queries (1 or 3) tensors of FP32 [T, D] into out[r * T * D].
// Optional: if norm_w != nullptr and out_bf16 != nullptr, directly writes RMSNorm(out) -> BF16!
void inkling2_attn_res_launch(
    const float* const* h_sources, // host array of M pointers (M <= 5, passed by value in kernel struct!)
    int M,
    const __nv_bfloat16* last_addend_bf16,  // optional: add to last source (non-boundary mlp_input)
    const __nv_bfloat16* last_replace_bf16, // optional: last source is BF16 instead of FP32 (boundary mlp_input)
    const float* scaled_queries,            // [num_queries, D] FP32 (already * D^-0.5)
    int num_queries,                        // 1 or 3
    float* out_fp32,                        // [num_queries, T, D] FP32 (may be null if fused_norm)
    const __nv_bfloat16* const* h_norm_w,   // optional: [num_queries] RMSNorm weights (or 1 shared)
    __nv_bfloat16* out_bf16,                // optional: [num_queries, T, D] BF16
    int T,
    cudaStream_t stream);

// Looped cross-pass message controller Step 1:
// Given num_m (1 or 3) dests (FP32 [T, D], stride dest_stride) and msgs (FP32 [num_m, T, D]),
// outputs BF16 [num_m, T, 2*D] = cat(unweighted_rms_norm(dest), unweighted_rms_norm(msg)).
void inkling2_ctrl_norm_concat_launch(
    const float* dest,       // [T, D] (if dest_stride==0) or [num_m, T, D]
    int dest_stride_elems,   // 0 (broadcast single local stream) or T * D
    const float* msg,        // [num_m, T, D] FP32
    __nv_bfloat16* out_bf16, // [num_m, T, 2*D] BF16
    int num_m,
    int T,
    cudaStream_t stream);

// Fused cross-pass pre-controller: AttnRes(dest) + AttnRes(bank) + CtrlNormConcat in 1 launch!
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
    cudaStream_t stream);

// Looped cross-pass message controller Step 2 (fused gain/forget projections + mix + RMSNorm!):
// Given h [num_m, T, 64] BF16, gain_w [num_m, 2304, 64] BF16, forget_w [num_m, 2304, 64] BF16,
// computes (1 - tanh(h @ forget^T)) * dest + tanh(h @ gain^T) * msg, then RMSNorm -> BF16 [num_m, T, 2304]!
void inkling2_ctrl_mix_norm_launch(
    const __nv_bfloat16* h_rank,          // [num_m, T, 64] BF16
    const __nv_bfloat16* gain_w,          // [num_m, 2304, 64] BF16
    const __nv_bfloat16* forget_w,        // [num_m, 2304, 64] BF16
    const float* dest,                    // [T, 2304] or [num_m, T, 2304] FP32
    int dest_stride_elems,                // 0 or T * 2304
    const float* msg,                     // [num_m, T, 2304] FP32
    const __nv_bfloat16* const* h_norm_w, // [num_m] RMSNorm weights BF16
    __nv_bfloat16* out_bf16,              // [num_m, T, 2304] BF16
    int num_m,
    int T,
    cudaStream_t stream);

// Finalize layer residual update in FP32:
// boundary=true:  out_partial = float(attn) + float(mlp)  (caller already saved old partial to blocks!)
// boundary=false: partial += float(attn) + float(mlp)
void inkling2_finalize_layer_launch(
    float* partial,
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* mlp_out,
    bool is_boundary,
    int T,
    cudaStream_t stream);

// Gather last token hidden states [B, 2304] from [total_T, 2304] BF16
void inkling2_gather_rows_bf16_launch(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int B,
    int D,
    cudaStream_t stream);

// Final logit softcap: FP32 [N, V] -> BF16 [N, V] (and optional FP32 [N, V] out)
// Applies 30.0f * tanhf(x / 30.0f)
void inkling2_logit_softcap_launch(
    const float* logits_f32,
    __nv_bfloat16* logits_bf16,
    float* logits_f32_out, // optional (for Stage-1 exact FP32 parity)
    int num_rows,
    int vocab_size,
    float softcap,
    cudaStream_t stream);

// Fast sm_80 128-bit vectorized BF16 GEMV for small M (1 <= M <= 8, K % 256 == 0)
// Computes C[M, N] = A[M, K] @ B[N, K]^T
void inkling2_bf16_gemv_tn_launch(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C_bf16,
    float* C_f32,
    int M,
    int N,
    int K,
    cudaStream_t stream);

// Capture target hidden state into aux_hidden [T, 4, 2304] BF16 at tap_idx (0..3)
void inkling2_capture_aux_f32_launch(
    const float* src_fp32,       // [T, 2304] FP32
    __nv_bfloat16* aux_hidden,   // [T, 4, 2304] BF16
    int tap_idx,
    int T,
    cudaStream_t stream);

void inkling2_capture_aux_bf16_launch(
    const __nv_bfloat16* src_bf16, // [T, 2304] BF16
    __nv_bfloat16* aux_hidden,     // [T, 4, 2304] BF16
    int tap_idx,
    int T,
    cudaStream_t stream);

// ============================================================================
// Inkling-2-Mini Attention, Sconv, RelBias, Sink+Gate (inkling2_attn.cu)
// ============================================================================

// Static sconv (W=4, scale = 1/sqrt(5)) for prefill (varlen) or decode (B sequences, q_len tokens/seq).
// State layout: sconv_state [max_slots, 3, D] BF16.
// For prefill: cu_seqlens [B+1], seq_ids_per_tok [total_T], has_init_state derived from pos[cu[b]] > 0.
void inkling2_sconv_static_prefill_launch(
    const __nv_bfloat16* x,         // [total_T, D] (strided by x_stride!)
    int x_stride,
    const __nv_bfloat16* weight,    // [D, 4] BF16 (PyTorch conv1d tap order: 0=lag3 .. 3=lag0)
    __nv_bfloat16* state_pool,      // [max_slots, 3, D] BF16
    const int32_t* state_slots,     // [B]
    const int32_t* cu_seqlens,      // [B + 1]
    const int32_t* positions,       // [total_T]
    __nv_bfloat16* out,             // [total_T, D]
    int B,
    int total_T,
    int D,
    cudaStream_t stream);

void inkling2_sconv_static_decode_launch(
    const __nv_bfloat16* x,         // [B * q_len, D] (strided by x_stride!)
    int x_stride,
    const __nv_bfloat16* weight,    // [D, 4] BF16
    __nv_bfloat16* state_pool,      // [max_slots, 3, D] BF16
    const int32_t* state_slots,     // [B]
    const int32_t* positions,       // [B * q_len]
    __nv_bfloat16* out,             // [B * q_len, D]
    int B,
    int q_len,
    int D,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* raw_save_buf = nullptr);

// Dynamic sconv (W=4, scale = 1/3.0f) for global layers K and V (D=1024, 8 heads x 128).
void inkling2_sconv_dynamic_prefill_launch(
    const __nv_bfloat16* x,         // [total_T, 1024] (strided by x_stride)
    int x_stride,
    const __nv_bfloat16* dyn_w,     // [total_T, 32] BF16 (8 heads x 4 lags)
    const __nv_bfloat16* static_w,  // [4, 1024] BF16 (lag 0..3)
    __nv_bfloat16* state_pool,      // [max_slots, 3, 1024] BF16
    const int32_t* state_slots,     // [B]
    const int32_t* cu_seqlens,      // [B + 1]
    const int32_t* positions,       // [total_T]
    __nv_bfloat16* out,             // [total_T, 1024]
    int B,
    int total_T,
    cudaStream_t stream);

void inkling2_sconv_dynamic_decode_launch(
    const __nv_bfloat16* x,         // [B * q_len, 1024] (strided by x_stride)
    int x_stride,
    const __nv_bfloat16* dyn_w,     // [B * q_len, 32] BF16
    const __nv_bfloat16* static_w,  // [4, 1024] BF16
    __nv_bfloat16* state_pool,      // [max_slots, 3, 1024] BF16
    const int32_t* state_slots,     // [B]
    const int32_t* positions,       // [B * q_len]
    __nv_bfloat16* out,             // [B * q_len, 1024]
    int B,
    int q_len,
    bool commit_inplace,
    cudaStream_t stream,
    __nv_bfloat16* raw_save_buf = nullptr);

// Merged K+V Static Sconv decode (1 launch for both K and V, D=1024)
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
    __nv_bfloat16* k_raw_save = nullptr,
    __nv_bfloat16* v_raw_save = nullptr);

// Merged K+V Dynamic Sconv decode (1 launch for both K and V, D=1024)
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
    __nv_bfloat16* k_raw_save = nullptr,
    __nv_bfloat16* v_raw_save = nullptr);

// Fused MLP Static Sconv + Optional Boundary Block Save + Finalize Layer Residual (decode)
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
    __nv_bfloat16* raw_save_buf = nullptr);

// Fused Attention Prologue:
//  - Q: L2Clip(q * q_scale, 22.6274) [* tau if global] -> q_out [T, 24, 128] BF16
//  - K: L2Clip(k, 22.6274) -> k_out [T, 8, 128] BF16 (optional) AND write FP8 to KV cache!
//  - V: UnweightedRMSNorm(v) -> v_out [T, 8, 128] BF16 (optional) AND write FP8 to KV cache!
//  - R: L2Clip(r * r_scale, 8.0) [* tau if global] -> r_out [T, 24, 16] BF16
void inkling2_attn_prologue_launch(
    const __nv_bfloat16* q_raw,     // [T, 3072] (strided by q_stride)
    int q_stride,
    const __nv_bfloat16* k_raw,     // [T, 1024] contiguous (post sconv)
    const __nv_bfloat16* v_raw,     // [T, 1024] contiguous (post sconv)
    const __nv_bfloat16* r_raw,     // [T, 384] (strided by r_stride)
    int r_stride,
    const __nv_bfloat16* q_scale,   // [24, 128]
    const __nv_bfloat16* r_scale,   // [24, 16]
    const int32_t* positions,       // [T]
    bool is_global,
    __nv_bfloat16* q_out,           // [T, 3072] contiguous
    __nv_bfloat16* k_out_bf16,      // optional [T, 1024] contiguous (for SWA prefill)
    __nv_bfloat16* v_out_bf16,      // optional [T, 1024] contiguous (for SWA prefill)
    __nv_bfloat16* r_out,           // [T, 384] contiguous
    // KV cache write (either global paged OR local SWA ring, or skipped if k_cache==null):
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    const int32_t* slot_mapping,    // global: [T] physical kv slot; local: nullptr
    const int32_t* seq_slots_per_tok, // local decode/prefill: [T] state_slot (or null if decode B*q_len)
    const int32_t* state_slots,     // local decode: [B]
    int B,
    int q_len,                      // >0 for decode (T = B * q_len); 0 for prefill
    int T,
    cudaStream_t stream,
    __nv_fp8_e4m3* k_verify_fp8 = nullptr, // optional non-destructive staging for local verify [T, 1024]
    __nv_fp8_e4m3* v_verify_fp8 = nullptr);

// Copy the last min(seq_len, 1024) tokens of a prefill sequence from contiguous BF16 K/V
// into the sequence's SWA-1024 FP8 ring buffer at positions [pos & 1023].
void inkling2_swa_ring_commit_prefill_launch(
    const __nv_bfloat16* k_bf16,    // [total_T, 1024]
    const __nv_bfloat16* v_bf16,    // [total_T, 1024]
    __nv_fp8_e4m3* swa_k_pool,      // [max_slots, 1024, 8, 128]
    __nv_fp8_e4m3* swa_v_pool,      // [max_slots, 1024, 8, 128]
    const int32_t* state_slots,     // [B]
    const int32_t* cu_seqlens,      // [B + 1]
    const int32_t* positions,       // [total_T]
    int B,
    cudaStream_t stream);

// Prefill / Extend Attention (head_dim=128, 24 Q / 8 KV, rel_bias [T, 24, 1024], fused gate + sink!)
// Supports BOTH:
//   - Local SWA-1024: reads prior tokens (< pos_start) from swa_k/v_pool ring + current chunk from k/v_cur_bf16
//   - Global Full:    reads all tokens from paged FP8 k/v_cache via block_tables
void inkling2_attn_prefill_launch(
    const __nv_bfloat16* q,         // [total_T, 24, 128]
    const __nv_bfloat16* rel_bias,  // [total_T, 24, 1024]
    const __nv_bfloat16* gate,      // [total_T, 3072] (strided by gate_stride)
    int gate_stride,
    const __nv_bfloat16* sink,      // [total_T, 24] (strided by sink_stride)
    int sink_stride,
    const __nv_fp8_e4m3* k_cache,   // global paged OR local swa ring pool
    const __nv_fp8_e4m3* v_cache,
    const __nv_bfloat16* k_cur_bf16, // local prefill current chunk [total_T, 8, 128] (null for global)
    const __nv_bfloat16* v_cur_bf16,
    const int32_t* block_tables,    // global: [B, max_blocks_per_seq]
    const int32_t* state_slots,     // local: [B]
    const int32_t* cu_seqlens,      // [B + 1]
    const int32_t* kv_lens,         // [B] total sequence length INCLUDING current chunk
    __nv_bfloat16* out,             // [total_T, 3072] BF16 (gated & sinked!)
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    bool is_local,
    cudaStream_t stream);

// Decode / Verify Split-K FlashDecoding (head_dim=128, 24 Q / 8 KV, rel_bias, fused gate + sink!)
// 100% CUDA-graph compatible for q_len = 1..8, both Local SWA-1024 ring and Global paged FP8 KV!
void inkling2_attn_decode_launch(
    const __nv_bfloat16* q,         // [B * q_len, 24, 128]
    const __nv_bfloat16* rel_bias,  // [B * q_len, 24, 1024]
    const __nv_bfloat16* gate,      // [B * q_len, 3072] (strided by gate_stride)
    int gate_stride,
    const __nv_bfloat16* sink,      // [B * q_len, 24] (strided by sink_stride)
    int sink_stride,
    const __nv_fp8_e4m3* k_cache,   // global paged OR local swa ring pool
    const __nv_fp8_e4m3* v_cache,
    const int32_t* block_tables,    // global: [B, max_blocks_per_seq]
    const int32_t* state_slots,     // local: [B]
    const int32_t* seq_lens,        // [B] total length INCLUDING q_len tokens
    float* splitk_out,              // [B * q_len, 24, max_splits, 128]
    float* splitk_lse,              // [B * q_len, 24, max_splits, 2]
    __nv_bfloat16* out,             // [B * q_len, 3072] BF16 (gated & sinked!)
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    bool is_local,
    cudaStream_t stream,
    const __nv_fp8_e4m3* k_cur_fp8 = nullptr, // optional local verify staging [B * q_len, 1024]
    const __nv_fp8_e4m3* v_cur_fp8 = nullptr);

// Speculative Verify Commit (100% CUDA-graph safe, zero rejected-token pollution!):
// 1) Commits accepted commit_lens[b] tokens into all 48 visits x 4 sconv states
void inkling2_commit_verify_sconv_launch(
    __nv_bfloat16* const* d_state_ptrs,      // [192] = 48*4 state pools
    const __nv_bfloat16* const* d_raw_ptrs,  // [192] = 48*4 verify raw buffers
    const int32_t* state_slots,              // [B]
    const int32_t* positions,                // [B * q_len]
    const int32_t* commit_lens,              // [B]
    int B,
    int q_len,
    cudaStream_t stream);

// 2) Commits accepted commit_lens[b] tokens into all 40 local SWA-1024 FP8 ring buffers
void inkling2_commit_verify_swa_launch(
    __nv_fp8_e4m3* const* d_swa_k_ptrs,       // [40]
    __nv_fp8_e4m3* const* d_swa_v_ptrs,       // [40]
    const __nv_fp8_e4m3* const* d_ver_k_ptrs, // [40]
    const __nv_fp8_e4m3* const* d_ver_v_ptrs, // [40]
    const int32_t* state_slots,               // [B]
    const int32_t* positions,                 // [B * q_len]
    const int32_t* commit_lens,               // [B]
    int B,
    int q_len,
    cudaStream_t stream);

// Copy 1 paged KV block across all 8 global layers (for prefix cache CoW)
void inkling2_copy_kv_block_launch(
    __nv_fp8_e4m3* const* d_k_ptrs,
    __nv_fp8_e4m3* const* d_v_ptrs,
    int dst_block,
    int src_block,
    cudaStream_t stream);

// ============================================================================
// Inkling-2-Mini Sparse MoE: Router, NVFP4 (L0-19), MXFP8 (L20-23) (inkling2_moe.cu)
// ============================================================================

// Router top-8: sigmoid(logits) + bias -> top-8 ids; weights = softmax(logsigmoid(logits[top8])) * 8.0
void inkling2_moe_route_topk8_launch(
    const float* logits,      // [T, 128] FP32
    const float* bias,        // [128] FP32
    int32_t* topk_ids,        // [T, 8]
    float* topk_weights,      // [T, 8]
    int T,
    cudaStream_t stream);

// Low-M / Decode (100% CUDA-graph compatible, zero host sync!):
// NVFP4 fused W13 + interleaved softcapped SwiGLU * gamma -> mid [T*8, 1152] BF16,
// then NVFP4 W2 -> [T, 8, 2304] FP32 -> deterministic 8-way sum -> out [T, 2304] BF16!
void inkling2_moe_nvfp4_decode_launch(
    const __nv_bfloat16* x,           // [T, 2304] BF16
    const int32_t* topk_ids,          // [T, 8]
    const float* topk_weights,        // [T, 8]
    const uint8_t* w13_packed,        // [128, 2304, 1152] uint8
    const __nv_fp8_e4m3* w13_scale,   // [128, 2304, 144] fp8_e4m3
    const float* w13_outer,           // [128] float
    const uint8_t* w2_packed,         // [128, 2304, 576] uint8
    const __nv_fp8_e4m3* w2_scale,    // [128, 2304, 72] fp8_e4m3
    const float* w2_outer,            // [128] float
    __nv_bfloat16* mid_buf,           // [T * 8, 1152] BF16 scratch
    float* partial_out_buf,           // [T * 8, 2304] FP32 scratch
    int32_t* grp_scratch,             // [T * 8 * 6] int32 GPU expert-grouping scratch (T >= 2)
    __nv_bfloat16* out,               // [T, 2304] BF16
    int T,
    cudaStream_t stream);

// Same for MXFP8 (layers 20..23)
void inkling2_moe_mxfp8_decode_launch(
    const __nv_bfloat16* x,           // [T, 2304] BF16
    const int32_t* topk_ids,          // [T, 8]
    const float* topk_weights,        // [T, 8]
    const __nv_fp8_e4m3* w13_fp8,     // [128, 2304, 2304] fp8_e4m3
    const uint8_t* w13_scale,         // [128, 2304, 72] uint8 UE8M0
    const __nv_fp8_e4m3* w2_fp8,      // [128, 2304, 1152] fp8_e4m3
    const uint8_t* w2_scale,          // [128, 2304, 36] uint8 UE8M0
    __nv_bfloat16* mid_buf,           // [T * 8, 1152] BF16 scratch
    float* partial_out_buf,           // [T * 8, 2304] FP32 scratch
    int32_t* grp_scratch,             // [T * 8 * 6] int32 GPU expert-grouping scratch (T >= 2)
    __nv_bfloat16* out,               // [T, 2304] BF16
    int T,
    cudaStream_t stream);

// Prefill helpers (for grouped high-M Tensor Core MoE via cuBLASLt):
// Dequantize one expert's NVFP4 weight [N, K/2] -> BF16 [N, K]
void inkling2_dequant_nvfp4_expert_launch(
    const uint8_t* w_packed,
    const __nv_fp8_e4m3* w_scale,
    float outer_scale,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Dequantize one expert's MXFP8 weight [N, K] -> BF16 [N, K]
void inkling2_dequant_mxfp8_expert_launch(
    const __nv_fp8_e4m3* w_fp8,
    const uint8_t* w_scale,
    __nv_bfloat16* out_bf16,
    int N,
    int K,
    cudaStream_t stream);

// Gather routed rows: dst[r] = src[token_idx[r]]
void inkling2_moe_gather_rows_launch(
    const __nv_bfloat16* src,
    const int32_t* token_idx,
    __nv_bfloat16* dst,
    int total_rows,
    int D,
    cudaStream_t stream);

// Interleaved softcapped SwiGLU * gamma: [rows, 2304] BF16 -> [rows, 1152] BF16
void inkling2_moe_swiglu_launch(
    const __nv_bfloat16* gate_up,
    const float* gammas,
    __nv_bfloat16* out,
    int rows,
    cudaStream_t stream);

// Deterministic scatter-reduce from expert-grouped rows back to [T, 2304] BF16 using src2dst [T, 8]
void inkling2_moe_scatter_reduce_launch(
    const __nv_bfloat16* expert_out, // [T * 8, 2304] BF16
    const int32_t* src2dst,          // [T * 8]
    __nv_bfloat16* out,              // [T, 2304] BF16
    int T,
    cudaStream_t stream);

} // namespace amperegen
