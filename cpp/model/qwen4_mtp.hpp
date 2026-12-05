#pragma once
#include "kernels/qwen4_kernels.cuh"
#include "loader/qwen4_loader.hpp"
#include "model/qwen4_config.hpp"
#include "model/qwen4_model.hpp"
#include "runtime/cuda_utils.cuh"
#include "weights/weight_backend.hpp"
#include <cstdint>
#include <string>

namespace amperegen {

struct Qwen4MTPPools {
    GpuArena kv_arena;
    GpuArena state_arena;
    int num_kv_blocks = 0;
    int max_slots = 0;

    // 1-layer paged FP8 KV + BF16 index_k_cache (shares target's block_tables!)
    __nv_fp8_e4m3* k_cache = nullptr;       // [num_kv_blocks, 16, 2, 256]
    __nv_fp8_e4m3* v_cache = nullptr;       // [num_kv_blocks, 16, 2, 256]
    __nv_bfloat16* index_k_cache = nullptr; // [num_kv_blocks, 4, 128]

    // Per-slot incomplete group-4 indexer tail & last target 4-stream HC hidden
    __nv_bfloat16* index_k_tail = nullptr;  // [max_slots, 3, 128]
    __nv_bfloat16* last_hc_pool = nullptr;  // [max_slots, 8192]

    // Length-1 device pointer arrays for copy_kv_block
    __nv_fp8_e4m3** d_k_ptr = nullptr;
    __nv_fp8_e4m3** d_v_ptr = nullptr;
    __nv_bfloat16** d_idx_k_ptr = nullptr;
};

struct Qwen4MTPWorkspace {
    GpuArena arena;
    int max_bs = 0;
    int max_block_size = 0;
    int max_ctx_chunk = 0;

    // Prefill / extend KV-only materialization buffers (B=1, up to max_ctx_chunk)
    __nv_bfloat16* pf_hc_in = nullptr;      // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_emb = nullptr;        // [max_ctx_chunk, 2048]
    __nv_bfloat16* pf_emb_n = nullptr;      // [max_ctx_chunk, 2048]
    __nv_bfloat16* pf_e_proj = nullptr;     // [max_ctx_chunk, 2048]
    __nv_bfloat16* pf_hn = nullptr;         // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_h_proj = nullptr;     // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_fused = nullptr;      // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_hc_normed = nullptr;  // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_hc_down = nullptr;    // [max_ctx_chunk, 256]
    __nv_bfloat16* pf_hc_up = nullptr;      // [max_ctx_chunk, 8192]
    __nv_bfloat16* pf_mixed = nullptr;      // [max_ctx_chunk, 2048]
    __nv_bfloat16* pf_qkv = nullptr;        // [max_ctx_chunk, 9216]
    __nv_bfloat16* pf_iqk = nullptr;        // [max_ctx_chunk, 640]
    int32_t* d_pf_pos = nullptr;            // [max_ctx_chunk]
    int32_t* d_pf_slot = nullptr;           // [max_ctx_chunk]
    int32_t* d_pf_cu_q = nullptr;           // [2]
    int32_t* d_pf_kv_len = nullptr;         // [1]
    int32_t* h_pf_pos = nullptr;            // pinned [max_ctx_chunk]
    int32_t* h_pf_slot = nullptr;           // pinned [max_ctx_chunk]

    // Autoregressive drafting + verify-commit buffers (CUDA-graph safe!)
    __nv_bfloat16* cur_hc = nullptr;        // [max_bs, 8192]
    __nv_bfloat16* hc_inj = nullptr;        // [max_bs, 4]
    __nv_bfloat16* sub_out = nullptr;       // [max_bs, 2048]
    float* hc_splitk_buf = nullptr;         // [8 * 17 * 128] FP32 (68 KB)
    int32_t* hc_splitk_cnt = nullptr;       // [32] int32 (zero-init once)
    __nv_bfloat16* qsa_q = nullptr;         // [max_bs, 4096]
    __nv_bfloat16* qsa_gate = nullptr;      // [max_bs, 4096]
    __nv_bfloat16* qsa_attn_o = nullptr;    // [max_bs, 4096]
    __nv_bfloat16* qsa_iq = nullptr;        // [max_bs, 512]
    float* qsa_score_scratch = nullptr;     // [max_bs * 65536] FP32
    size_t qsa_score_cap_floats = 0;
    int32_t* qsa_top_groups = nullptr;      // [max_bs, 512]
    float* fa_splitk_out = nullptr;         // [max_bs * 16 * 64 * 256]
    float* fa_splitk_lse = nullptr;         // [max_bs * 16 * 64 * 2]

    // MTP BF16 MoE scratch
    __nv_bfloat16* router_logits = nullptr; // [max_bs, 256] BF16
    int32_t* topk_ids_moe = nullptr;        // [max_bs, 8]
    float* topk_w_moe = nullptr;            // [max_bs, 8]
    __nv_bfloat16* sh_gate_up = nullptr;    // [max_bs, 1024]
    __nv_bfloat16* sh_mid = nullptr;        // [max_bs, 512]
    __nv_bfloat16* sh_down = nullptr;       // [max_bs, 2048]
    __nv_bfloat16* sh_gate_logit = nullptr; // [max_bs]
    __nv_bfloat16* moe_mid = nullptr;       // [max_bs * 8, 512]
    float* moe_partial_f32 = nullptr;       // [max_bs * 8, 2048]
    int32_t* moe_grp_buf = nullptr;         // [max_bs * 8 * 6]
    float* lm_argmax_vals = nullptr;        // [2048] FP32 block maxes for fused INT4 lm_head+argmax
    int32_t* lm_argmax_idxs = nullptr;      // [2048] int32 block argmaxes

    __nv_bfloat16* final_mixed = nullptr;   // [max_bs, 2048]
    __nv_bfloat16* step_logits = nullptr;   // [max_bs, 248320]
    __nv_bfloat16* temp_index_k_tail = nullptr; // [max_bs, 3, 128]

    // Step metadata (device, CUDA-graph safe)
    int32_t* cur_tok = nullptr;             // [max_bs]
    int32_t* next_tok = nullptr;            // [max_bs]
    int32_t* mtp_pos = nullptr;             // [max_bs]
    int32_t* mtp_seq_len = nullptr;         // [max_bs]
    int32_t* mtp_slot_map = nullptr;        // [max_bs]
    int32_t* temp_slots = nullptr;          // [max_bs]
    int32_t* step_topk_ids = nullptr;       // [max_bs, 16]
    float* step_topk_vals = nullptr;        // [max_bs, 16]

    // Verify commit buffers (for B * (max_block_size - 1) tokens)
    int32_t* commit_tok_ids = nullptr;      // [max_bs * max_block_size]
    __nv_bfloat16* commit_hc = nullptr;     // [max_bs * max_block_size, 8192]
    int32_t* commit_pos = nullptr;          // [max_bs * max_block_size]
    int32_t* commit_slot_map = nullptr;     // [max_bs * max_block_size]
    int32_t* active_lens = nullptr;         // [max_bs]

    // Sampling rejection buffers (compatible with launch_dflash_accept_sampling!)
    int32_t* topk_ids = nullptr;            // [max_bs * (max_block_size - 1), 16]
    float* q_rows = nullptr;                // [max_bs * (max_block_size - 1), 16]
};

struct Qwen4MTPProfileStats {
    double fusion_ms = 0.0;
    double hc_ms = 0.0;
    double qsa_ms = 0.0;
    double moe_route_ms = 0.0;
    double moe_bf16_ms = 0.0;
    double moe_shared_ms = 0.0;
    double final_hc_ms = 0.0;
    double lm_head_ms = 0.0;
    double select_ms = 0.0;
};

class Qwen4MTPModel {
public:
    Qwen4MTPWeights weights;
    Qwen4MTPPools pools;
    Qwen4MTPWorkspace ws;
    GpuArena draft_lm_arena;
    QuantLinearWeight draft_lm_head; // Lossless draft-only quantized lm_head (INT4/FP8; never affects target!)
    bool initialized = false;

    void init(
        const std::string& model_dir,
        Qwen4Model& target,
        int max_slots,
        int max_bs,
        int max_block_size,
        int max_ctx_chunk,
        cudaStream_t stream);

    // Materialize MTP KV cache + last_hc after a target prefill/extend chunk (B = 1).
    // Handles both initial prefill (prefix_len == 0) and chunked/prefix-cache extend (prefix_len > 0).
    void materialize_prefill(
        Qwen4Model& target,
        const int32_t* d_token_ids,
        const __nv_bfloat16* d_target_hc,
        const int32_t* h_block_table,
        const int32_t* d_block_table,
        const int32_t* d_state_slot,
        int slot_id,
        int prefix_len,
        int chunk_len,
        int max_blocks_per_seq,
        cudaStream_t stream);

    // Propose block_size-token candidate block [anchor, d1..d_{K-1}] into d_out_candidates [B * K]
    // and target positions into d_draft_positions [B * K]. 100% CUDA-graph safe!
    // If d_step0_logits_out != nullptr, copies step-0 logits [B, VOCAB] for parity verification.
    void propose_candidates(
        Qwen4Model& target,
        const int32_t* d_anchor_ids,
        const int32_t* d_prefix_lens,
        const int32_t* d_state_slots,
        const int32_t* d_block_tables,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        const float* d_temperatures,
        const uint8_t* d_greedy_mask,
        const float* d_uniforms,
        int32_t* d_draft_positions,
        int32_t* d_out_candidates,
        int B,
        int block_size,
        cudaStream_t stream,
        __nv_bfloat16* d_step0_logits_out = nullptr,
        Qwen4MTPProfileStats* prof = nullptr);

    // Commit accepted draft tokens (1 .. commit_len-1) into MTP KV cache using target's true
    // post-layer-39 HC hidden states, and save last_hc[slot] = hc_verify[commit_len - 1].
    // 100% CUDA-graph safe!
    void commit_verify(
        Qwen4Model& target,
        const int32_t* d_candidates,
        const __nv_bfloat16* d_hc_verify,
        const int32_t* d_prefix_lens_before,
        const int32_t* d_commit_lens,
        const int32_t* d_state_slots,
        const int32_t* d_block_tables,
        int B,
        int block_size,
        int max_blocks_per_seq,
        cudaStream_t stream);

    void reset_state_slot(int slot, cudaStream_t stream);
    void copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream);
    void copy_kv_block(int dst_block, int src_block, cudaStream_t stream);
    void destroy();
};

} // namespace amperegen
