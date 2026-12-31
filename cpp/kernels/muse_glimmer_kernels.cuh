#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace amperegen {

// Weightless RMSNormed embedding lookup:
//   out[t] = RMSNorm(embed_table[token_ids[t]], eps, with_scale=false)
void launch_muse_normed_embed_lookup(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int vocab_size,
    float eps,
    cudaStream_t stream);

// Generic RMSNorm for arbitrary hidden_size % 8 == 0:
//   gemma_plus_one = true  -> x * inv_rms * (1 + w)  (MuseGlimmerTextCenteredRMSNorm)
//   gemma_plus_one = false -> x * inv_rms * w        (MuseGlimmerRMSNorm)
void launch_muse_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    bool gemma_plus_one,
    cudaStream_t stream);

// 3-in-1 Fused Post-Norm + Residual Add + Optional Next Pre-Norm:
//   1. p        = CenteredRMSNorm(sub_out, post_w, post_eps)   [rounded to BF16]
//   2. residual = residual + p                                 [in-place BF16]
//   3. if (next_out && next_w):
//        next_out = RMSNorm(residual, next_w, next_eps, next_gemma_plus_one)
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
    cudaStream_t stream);

// Gather B rows of arbitrary hidden_size % 8 == 0: dst[b] = src[indices[b]]
void launch_muse_gather_rows(
    const __nv_bfloat16* src,
    const int32_t* indices,
    __nv_bfloat16* dst,
    int B,
    int hidden_size,
    cudaStream_t stream);

// In-place Muse Glimmer final logit softcap:
//   logits[i] = softcap * tanh(logits[i] * output_multiplier / softcap)
void launch_muse_logit_softcap(
    __nv_bfloat16* logits,
    int num_rows,
    int vocab_size,
    float output_multiplier,
    float softcap,
    cudaStream_t stream);

// Fused Attention QKV Prep + Weightless QK RMSNorm (+ qk_scale_factor on Q) + Optional NeoX RoPE (head_dim=128)
// + Global Paged BF16 KV Write OR Local SWA Temp/Ring-Buffer Write.
// Input qkvg layout per token: [Q(num_q*128) | K(num_kv*128) | V(num_kv*128) | Gate(num_q*128)].
//   - If is_swa == false: writes K, V to global_k_cache / global_v_cache [num_blocks, 16, num_kv, 128] via slot_mapping[t].
//   - If is_swa == true && k_tmp_out != nullptr: writes K, V to contiguous k_tmp_out / v_tmp_out [T, num_kv, 128]
//     (used for prefill chunks to avoid ring-buffer overwrite before attention, and for speculative verify staging).
//   - If is_swa == true && k_tmp_out == nullptr: writes K, V directly to swa_k_cache / swa_v_cache
//     [max_slots, sliding_window, num_kv, 128] at slot = state_slots[t / q_len], ring_pos = positions[t] % sliding_window.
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
    cudaStream_t stream);

// Commit the last min(seq_chunk_len, sliding_window) tokens from prefill k_tmp/v_tmp into per-slot SWA ring buffer.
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
    cudaStream_t stream);

// BF16 Tensor Core FlashAttention-2 Prefill / Extend (head_dim=128, GQA, Global Paged OR Local SWA-2048)
// Fuses output gating: out[t, h, d] *= sigmoid(gate_src[t * gate_stride + h * 128 + d]) when gate_src != nullptr.
void launch_muse_attn_prefill_bf16(
    const __nv_bfloat16* q,            // [total_T, num_q_heads, 128]
    const __nv_bfloat16* gate_src,     // optional pointer to token 0's gate (stride gate_stride)
    int gate_stride,
    const __nv_bfloat16* global_k,     // [num_blocks, 16, num_kv_heads, 128] (used when !is_swa)
    const __nv_bfloat16* global_v,
    const __nv_bfloat16* swa_k,        // [max_slots, sliding_window, num_kv_heads, 128] (used when is_swa)
    const __nv_bfloat16* swa_v,
    const __nv_bfloat16* k_tmp,        // [total_T, num_kv_heads, 128] (used when is_swa for current chunk)
    const __nv_bfloat16* v_tmp,
    const int32_t* block_tables,       // [B, max_blocks_per_seq]
    const int32_t* cu_seqlens_q,       // [B + 1]
    const int32_t* kv_lens,            // [B]
    const int32_t* state_slots,        // [B]
    __nv_bfloat16* out,                // [total_T, num_q_heads, 128]
    int B,
    int max_q_len,
    int max_blocks_per_seq,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    bool is_swa,
    cudaStream_t stream);

// BF16 Tensor Core GQA-16x Packed Split-K FlashDecoding (head_dim=128, Global Paged OR Local SWA-2048)
// Fuses output gating in the reduction epilogue. 100% CUDA-graph safe.
void launch_muse_attn_decode_bf16(
    const __nv_bfloat16* q,            // [B * q_len, num_q_heads, 128]
    const __nv_bfloat16* gate_src,     // optional pointer to token 0's gate (stride gate_stride)
    int gate_stride,
    const __nv_bfloat16* global_k,     // [num_blocks, 16, num_kv_heads, 128]
    const __nv_bfloat16* global_v,
    const __nv_bfloat16* swa_k,        // [max_slots, sliding_window, num_kv_heads, 128]
    const __nv_bfloat16* swa_v,
    const __nv_bfloat16* swa_ver_k,    // [B * q_len, num_kv_heads, 128] (nullable when commit_inplace)
    const __nv_bfloat16* swa_ver_v,
    const int32_t* block_tables,       // [B, max_blocks_per_seq]
    const int32_t* seq_lens,           // [B] total length INCLUDING q_len
    const int32_t* state_slots,        // [B]
    __nv_bfloat16* out,                // [B * q_len, num_q_heads, 128]
    float* splitk_out,                 // [B * q_len, num_q_heads, max_splits, 128]
    float* splitk_lse,                 // [B * q_len, num_q_heads, max_splits, 2]
    int B,
    int q_len,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    int num_q_heads,
    int num_kv_heads,
    int sliding_window,
    bool is_swa,
    bool commit_inplace,
    cudaStream_t stream);

// Single-launch D2D prefix-cache & speculative-verify helpers
void launch_muse_copy_swa_slot(
    __nv_bfloat16* const* swa_k_ptrs,  // [num_local_layers]
    __nv_bfloat16* const* swa_v_ptrs,  // [num_local_layers]
    int num_local_layers,
    int dst_slot,
    int src_slot,
    int sliding_window,
    int kv_dim,
    cudaStream_t stream);

void launch_muse_copy_kv_block(
    __nv_bfloat16* const* global_k_ptrs, // [num_global_layers]
    __nv_bfloat16* const* global_v_ptrs, // [num_global_layers]
    int num_global_layers,
    int dst_block,
    int src_block,
    int kv_dim,
    cudaStream_t stream);

void launch_muse_commit_swa_verify(
    __nv_bfloat16* const* swa_k_ptrs,       // [num_local_layers]
    __nv_bfloat16* const* swa_v_ptrs,       // [num_local_layers]
    const __nv_bfloat16* const* ver_k_ptrs, // [num_local_layers]
    const __nv_bfloat16* const* ver_v_ptrs, // [num_local_layers]
    int num_local_layers,
    const int32_t* state_slots,
    const int32_t* positions,               // [B * q_len]
    const int32_t* commit_lens,             // [B]
    int B,
    int q_len,
    int sliding_window,
    int kv_dim,
    cudaStream_t stream);

// ============================================================================
// NVFP4 (modelopt g16) packed-weight dense path (see muse_glimmer_nvfp4.cu).
// Two packed weight layouts (identical byte size: N*K/2 u8 + N*K/16 scale):
//   1. sm_80..sm_90 W4A16 layout (qwen4_pack_nvfp4_u8_mma_launch):
//        w_u8: uint4[N/16, K/64, 32], w_scale: uint2[N/16, K/64, 8]
//   2. Blackwell sm_120a/sm_121a native m16n8k64 layout (muse_pack_nvfp4_u8_m16n8k64_launch):
//        w_u8: uint4[N/16, K/64, 32] matching PTX mma.m16n8k64 A-fragment directly,
//        w_scale: uint2[N/16, K/64, 8] (unchanged qwen4_pack_nvfp4_scale_mma_launch!).
// tile_scale2: [N/16] per-n16-tile global scale (fused matrices carry one
// scale2 per source matrix). Requires N % 64 == 0 and K % 64 == 0.
// out[T,N] = x[T,K] @ W[N,K]^T (per-tile scaled).
// ============================================================================

// Runtime A/B toggle for native Blackwell sm_120a/sm_121a FP4 Tensor Core MMA
// (controlled via CLI --blackwell-fp4 auto|on|off or AMPEREGEN_BLACKWELL_FP4=auto|on|off).
enum class BlackwellFp4Mode : uint8_t;
void set_blackwell_fp4_mode(BlackwellFp4Mode mode);
BlackwellFp4Mode get_blackwell_fp4_mode();
// True iff the binary contains an sm_120a/sm_121a cubin matching the active GPU's compute capability.
bool blackwell_fp4_compiled_for_device();
// True iff Blackwell FP4 MMA should be used on the active GPU under the current runtime mode.
bool blackwell_fp4_enabled();
// Minimum token count T to dispatch to W4A4 FP4 MMA when Blackwell FP4 is enabled
// (default 1 for 100% T=1 vs b=16 verify parity; override with AMPEREGEN_BLACKWELL_FP4_MIN_T=<int>).
int get_blackwell_fp4_min_t();

// Pre-allocate static Split-K & Blackwell activation scratch before CUDA graph capture (idempotent).
void muse_nvfp4_ensure_scratch();

// Pack row-major [N, K/2] E2M1 weights into native m16n8k64 A-fragment tile layout uint4[N/16, K/64, 32].
void muse_pack_nvfp4_u8_m16n8k64_launch(
    const uint8_t* src_u8,
    uint8_t* dst_u8,
    int N, int K,
    cudaStream_t stream);

// Dequantize m16n8k64-packed NVFP4 weights + packed scales into row-major BF16 [N, K].
void muse_dequant_nvfp4_m16n8k64_launch(
    const uint8_t* w_u8,
    const uint8_t* w_scale,
    float scale2,
    __nv_bfloat16* out_bf16,
    int N, int K,
    cudaStream_t stream);

// Fused dynamic activation quantizer: BF16 [T, K] -> E2M1 [T, K/2] + UE4M3 [T, K/16] + float act_scale2[T].
// Row-independent (token t is quantized identically regardless of batch size T) and 100% CUDA-graph safe.
void launch_muse_nvfp4_quantize_act(
    const __nv_bfloat16* x,            // [T, K]
    uint8_t* act_u8,                   // [T, K/2]
    uint8_t* act_scale,                // [T, K/16] UE4M3
    float* act_scale2,                 // [T] FP32 per-row global scale
    int T, int K,
    cudaStream_t stream);

// sm_80..sm_90 W4A16 packed NVFP4 GEMM (reads qwen4_pack_nvfp4_u8_mma_launch layout).
void launch_muse_nvfp4_gemm(
    const __nv_bfloat16* x,            // [T, K]
    const uint8_t* w_u8,               // packed warp-MMA tiles
    const uint8_t* w_scale,            // packed warp-MMA tiles
    const float* tile_scale2,          // [N/16]
    __nv_bfloat16* out,                // [T, N]
    int T, int N, int K,
    bool all_normal_scales,
    cudaStream_t stream);

// W4A16 dense NVFP4 GEMM directly on m16n8k64-packed weights (for T < min_t or non-Blackwell fallback).
void launch_muse_nvfp4_gemm_m16n8k64_w4a16(
    const __nv_bfloat16* x,            // [T, K]
    const uint8_t* w_u8,               // m16n8k64 packed tiles
    const uint8_t* w_scale,            // packed warp-MMA tiles
    const float* tile_scale2,          // [N/16]
    __nv_bfloat16* out,                // [T, N]
    int T, int N, int K,
    cudaStream_t stream);

// Native Blackwell sm_120a/sm_121a W4A4 block-scaled FP4 Tensor Core GEMM on pre-quantized activations.
// On non-Blackwell GPUs / builds without sm_120a/sm_121a, throws std::runtime_error.
void launch_muse_nvfp4_gemm_sm120_quantized(
    const uint8_t* act_u8,             // [T, K/2]
    const uint8_t* act_scale,          // [T, K/16] UE4M3
    const float* act_scale2,           // [T]
    const uint8_t* w_u8,               // m16n8k64 packed tiles
    const uint8_t* w_scale,            // packed warp-MMA tiles
    const float* tile_scale2,          // [N/16]
    __nv_bfloat16* out,                // [T, N]
    int T, int N, int K,
    cudaStream_t stream);

// End-to-end Blackwell sm_120a/sm_121a NVFP4 GEMM on BF16 activations + m16n8k64-packed weights:
// quantizes x into static pre-allocated scratch (chunking along T if needed, 0 cudaMalloc) and
// dispatches to native m16n8k64 block-scaled FP4 Tensor Core MMA (or W4A16 when T < min_t or unsupported).
void launch_muse_nvfp4_gemm_sm120(
    const __nv_bfloat16* x,            // [T, K]
    const uint8_t* w_u8,               // m16n8k64 packed tiles
    const uint8_t* w_scale,            // packed warp-MMA tiles
    const float* tile_scale2,          // [N/16]
    __nv_bfloat16* out,                // [T, N]
    int T, int N, int K,
    cudaStream_t stream);

// Row-major NVFP4 embedding lookup (embedding is stored UNPACKED:
// embed_u8 [V, K/2] + embed_scale [V, K/16] E4M3). Low nibble = even column.
// Bounds-checks token IDs to [0, vocab_size). When apply_rms_norm == true,
// applies weightless RMSNorm (MuseGlimmerTextNormedEmbedding) in a single launch.
void launch_muse_nvfp4_embed_lookup(
    const int32_t* ids,                // [T]
    const uint8_t* embed_u8,
    const uint8_t* embed_scale,
    float scale2,
    __nv_bfloat16* out,                // [T, K]
    int T, int K, int vocab_size,
    bool apply_rms_norm,
    float rms_eps,
    cudaStream_t stream);

// Convenience raw (un-normed) embed gather wrapper (used by tests & DFlash-2).
void launch_muse_nvfp4_embed_gather(
    const int32_t* ids,                // [T]
    const uint8_t* embed_u8,
    const uint8_t* embed_scale,
    float scale2,
    __nv_bfloat16* out,                // [T, K]
    int T, int K,
    cudaStream_t stream,
    int vocab_size = 0);

} // namespace amperegen
