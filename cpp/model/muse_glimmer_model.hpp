#pragma once
#include "kernels/muse_glimmer_kernels.cuh"
#include "loader/muse_glimmer_loader.hpp"
#include "model/muse_glimmer_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cstdint>
#include <string>
#include <vector>

namespace amperegen {

struct MuseGlimmerStatePools {
    GpuArena kv_arena;    // Paged BF16 KV cache for global NoPE attention layers
    GpuArena state_arena; // Per-slot BF16 SWA ring buffers for local attention layers

    // Global full-attention layers [num_global_layers]: [num_kv_blocks, KV_BLOCK_SIZE=16, num_kv_heads, 128] BF16
    std::vector<__nv_bfloat16*> global_k_cache;
    std::vector<__nv_bfloat16*> global_v_cache;
    int num_kv_blocks = 0;

    // Local SWA layers [num_local_layers]: [max_state_slots, sliding_window, num_kv_heads, 128] BF16
    std::vector<__nv_bfloat16*> swa_k_cache;
    std::vector<__nv_bfloat16*> swa_v_cache;
    int max_state_slots = 0;

    // Device pointer tables for single-launch prefix-cache & verify-commit copies
    __nv_bfloat16** d_global_k_ptrs = nullptr;
    __nv_bfloat16** d_global_v_ptrs = nullptr;
    __nv_bfloat16** d_swa_k_ptrs = nullptr;
    __nv_bfloat16** d_swa_v_ptrs = nullptr;

    void destroy() {
        kv_arena.release();
        state_arena.release();
        global_k_cache.clear();
        global_v_cache.clear();
        swa_k_cache.clear();
        swa_v_cache.clear();
        num_kv_blocks = 0;
        max_state_slots = 0;
        d_global_k_ptrs = nullptr;
        d_global_v_ptrs = nullptr;
        d_swa_k_ptrs = nullptr;
        d_swa_v_ptrs = nullptr;
    }
};

struct MuseGlimmerWorkspace {
    GpuArena arena;
    int max_tokens = 0;
    int max_logits_rows = 0;
    int max_verify_tokens = 0;
    int max_rope_pos = 0;

    __nv_bfloat16* residual = nullptr;    // [max_tokens, H]
    __nv_bfloat16* norm_out = nullptr;    // [max_tokens, H]
    __nv_bfloat16* sub_out = nullptr;     // [max_tokens, H]
    __nv_bfloat16* qkvg_buf = nullptr;    // [max_tokens, qkvg_dim]
    __nv_bfloat16* q_buf = nullptr;       // [max_tokens, q_dim]
    __nv_bfloat16* k_tmp = nullptr;       // [max_tokens, kv_dim] (SWA prefill chunk staging)
    __nv_bfloat16* v_tmp = nullptr;       // [max_tokens, kv_dim]
    __nv_bfloat16* attn_out = nullptr;    // [max_tokens, q_dim]
    __nv_bfloat16* gate_up_buf = nullptr; // [max_tokens, 2 * inter]
    __nv_bfloat16* mlp_mid = nullptr;     // [max_tokens, inter]
    __nv_bfloat16* gathered_h = nullptr;  // [max_logits_rows, H]
    __nv_bfloat16* logits = nullptr;      // [max_logits_rows, vocab_size]
    __nv_bfloat16* aux_hidden = nullptr;  // optional [max_tokens, num_capture * H] for DFlash-2

    // FlashDecoding split-K workspace
    float* fa_splitk_out = nullptr;       // [max_verify_tokens, num_q_heads, 64, 128]
    float* fa_splitk_lse = nullptr;       // [max_verify_tokens, num_q_heads, 64, 2]

    // Optional non-destructive SWA verify staging buffers (for future DFlash-2 verify)
    std::vector<__nv_bfloat16*> swa_verify_k;
    std::vector<__nv_bfloat16*> swa_verify_v;
    __nv_bfloat16** d_swa_ver_k_ptrs = nullptr;
    __nv_bfloat16** d_swa_ver_v_ptrs = nullptr;

    // Precomputed RoPE cos/sin tables [max_rope_pos, 64]
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    void destroy() {
        arena.release();
        max_tokens = max_logits_rows = max_verify_tokens = max_rope_pos = 0;
        residual = norm_out = sub_out = qkvg_buf = q_buf = k_tmp = v_tmp = nullptr;
        attn_out = gate_up_buf = mlp_mid = gathered_h = logits = aux_hidden = nullptr;
        fa_splitk_out = fa_splitk_lse = nullptr;
        swa_verify_k.clear();
        swa_verify_v.clear();
        d_swa_ver_k_ptrs = d_swa_ver_v_ptrs = nullptr;
        rope_cos = rope_sin = nullptr;
    }
};

class MuseGlimmerModel {
public:
    CudaContext ctx;
    MuseGlimmerWeights weights;
    MuseGlimmerStatePools pools;
    MuseGlimmerWorkspace ws;

    int num_capture_layers = 0;
    int capture_layer_ids[16] = {};

    void init_context();
    void load_weights(const std::string& model_dir, bool force_nvfp4_bf16_dequant = false);
    void init_workspace_and_pools(
        int max_prefill_chunk,
        int max_state_slots,
        int max_verify_bs,
        int max_block_size,
        size_t kv_pool_bytes,
        int max_rope_pos,
        bool alloc_aux_hidden = false);

    void set_dflash_capture_layers(const int* layer_ids, int count);

    void reset_state_slot(int slot, cudaStream_t stream);
    void copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream);
    void copy_kv_block(int dst_block, int src_block, cudaStream_t stream);
    void commit_verify(
        const int32_t* d_state_slots,
        const int32_t* d_positions,
        const int32_t* d_commit_lens,
        int B,
        int q_len,
        cudaStream_t stream);

    // Full L-layer Prefill / Extend forward
    void forward_prefill(
        const int32_t* d_token_ids,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_cu_seqlens,
        const int32_t* d_kv_lens,
        const int32_t* d_state_slots,
        int B,
        int total_T,
        int max_q_len,
        int max_blocks_per_seq,
        const int32_t* d_last_token_indices, // [B] (nullable; if null & d_logits_out != null -> all total_T logits)
        __nv_bfloat16* d_logits_out,         // [B or total_T, vocab_size] (nullable)
        cudaStream_t stream,
        bool capture_aux_hidden = false,
        const __nv_bfloat16* d_vis_embeds = nullptr, // [vis_count, H] projected + normed vision embeddings
        const int32_t* d_vis_indices = nullptr,      // [vis_count] token indices within [0, total_T)
        int vis_count = 0);

    // Full L-layer Decode / Spec-Verify forward (100% CUDA-graph safe!)
    void forward_decode(
        const int32_t* d_token_ids,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_seq_lens,
        const int32_t* d_state_slots,
        int B,
        int q_len,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        bool commit_inplace,
        __nv_bfloat16* d_logits_out,
        cudaStream_t stream,
        bool capture_aux_hidden = false);

    void destroy();

private:
    // Packed-NVFP4 GEMM helpers (no-op dispatch handled by call sites via
    // weights.nvfp4_packed). `prefill` versions dequantize the packed sources
    // into weights.nvfp4.scratch and reuse gemm_bf16_tn; non-prefill versions
    // run launch_muse_nvfp4_gemm directly on the packed tiles (CUDA-graph safe).
    void nvfp4_gemm_packed(
        const MuseGlimmerNvfp4Fused& m,
        const __nv_bfloat16* x, __nv_bfloat16* out, int M, cudaStream_t stream);
    void nvfp4_gemm_prefill(
        const MuseGlimmerNvfp4Fused& m,
        const __nv_bfloat16* x, __nv_bfloat16* out, int M, cudaStream_t stream);
};

} // namespace amperegen
