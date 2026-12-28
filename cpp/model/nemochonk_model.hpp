#pragma once
#include "kernels/nemochonk_kernels.cuh"
#include "loader/nemochonk_loader.hpp"
#include "model/nemochonk_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cstdint>
#include <string>

namespace amperegen {

struct NemoChonkStatePools {
    GpuArena kv_arena;    // Paged BF16 KV + FP8 indexer K cache for 8 trunk DSA layers (+ optional 1 MTP layer)
    GpuArena state_arena; // Per-slot 32 GDP layers FP32 SSM [24,64,128] + BF16 conv [16896,3]

    // 8 trunk DSA layers:
    //   k_cache, v_cache: [num_kv_blocks, 16, 256] BF16
    //   idx_k_cache:      [num_kv_blocks, 16, 128] FP8 E4M3
    //   idx_k_scale:      [num_kv_blocks, 16] FP32
    __nv_bfloat16* k_cache[NemoChonkConfig::NUM_DSA_LAYERS] = {};
    __nv_bfloat16* v_cache[NemoChonkConfig::NUM_DSA_LAYERS] = {};
    __nv_fp8_e4m3* idx_k_cache[NemoChonkConfig::NUM_DSA_LAYERS] = {};
    float* idx_k_scale[NemoChonkConfig::NUM_DSA_LAYERS] = {};

    // Optional 1-layer MTP DSA KV cache (shares target block_tables!)
    __nv_bfloat16* mtp_k_cache = nullptr;
    __nv_bfloat16* mtp_v_cache = nullptr;
    __nv_fp8_e4m3* mtp_idx_k_cache = nullptr;
    float* mtp_idx_k_scale = nullptr;
    __nv_bfloat16* mtp_last_h_pool = nullptr; // [max_state_slots, 3072] BF16

    int num_kv_blocks = 0;

    // 32 GDP layers:
    //   gdp_ssm:  [max_state_slots, 24, 64, 128] FP32 (24 MiB/slot across 32L)
    //   gdp_conv: [max_state_slots, 16896, 3] BF16 (~3.1 MiB/slot across 32L)
    float* gdp_ssm[NemoChonkConfig::NUM_GDP_LAYERS] = {};
    __nv_bfloat16* gdp_conv[NemoChonkConfig::NUM_GDP_LAYERS] = {};
    int max_state_slots = 0;

    // Device pointer arrays for single-launch commit
    __nv_bfloat16** d_gdp_conv_ptrs = nullptr;
    float** d_gdp_ssm_ptrs = nullptr;

    void destroy() {
        kv_arena.release();
        state_arena.release();
        num_kv_blocks = 0;
        max_state_slots = 0;
        for (int i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
            k_cache[i] = v_cache[i] = nullptr;
            idx_k_cache[i] = nullptr;
            idx_k_scale[i] = nullptr;
        }
        mtp_k_cache = mtp_v_cache = mtp_last_h_pool = nullptr;
        mtp_idx_k_cache = nullptr;
        mtp_idx_k_scale = nullptr;
        for (int i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
            gdp_ssm[i] = nullptr;
            gdp_conv[i] = nullptr;
        }
        d_gdp_conv_ptrs = nullptr;
        d_gdp_ssm_ptrs = nullptr;
    }
};

struct NemoChonkWorkspace {
    GpuArena arena;
    int max_tokens = 0;
    int max_logits_rows = 0;
    int max_verify_bs = 0;
    int max_block_size = 0;

    // Wide residual & common buffers
    __nv_bfloat16* streams = nullptr;          // [max_tokens, 9216]
    __nv_bfloat16* normed_a = nullptr;         // [max_tokens, 3072]
    __nv_bfloat16* shortcut_in = nullptr;      // [max_tokens, 3072]
    __nv_bfloat16* sub_out = nullptr;          // [max_tokens, 3072]
    __nv_bfloat16* extra_out = nullptr;        // [max_tokens, 3072]
    __nv_bfloat16* final_h = nullptr;          // [max_tokens, 3072]
    __nv_bfloat16* gathered_h = nullptr;       // [max_logits_rows, 3072]
    __nv_bfloat16* logits = nullptr;           // [max_logits_rows, 262144]

    // MXFP8 dequant staging buffer for large-M cuBLAS prefill (4096 * 12288 BF16 = 96 MiB)
    __nv_bfloat16* dequant_scratch = nullptr;
    size_t dequant_scratch_elems = 0;

    // GDP scratch
    __nv_bfloat16* gdp_qkv_gate = nullptr;     // [max_tokens, 18432]
    __nv_bfloat16* gdp_decay_beta = nullptr;   // [max_tokens, 96]
    __nv_bfloat16* gdp_conv_out = nullptr;     // [max_tokens, 16896]
    __nv_bfloat16* gdp_out = nullptr;          // [max_tokens, 1536]
    __nv_bfloat16* gdp_normed = nullptr;       // [max_tokens, 1536]
    NemoChonkGdpChunkScratch gdp_chunk_scratch;

    // Non-destructive speculative verify intermediate states for 32 GDP layers
    __nv_bfloat16* gdp_conv_inter[NemoChonkConfig::NUM_GDP_LAYERS] = {};
    float* gdp_ssm_inter[NemoChonkConfig::NUM_GDP_LAYERS] = {};
    __nv_bfloat16** d_gdp_conv_inter_ptrs = nullptr;
    float** d_gdp_ssm_inter_ptrs = nullptr;

    // DSA scratch
    __nv_bfloat16* dsa_qkv = nullptr;          // [max_tokens, 4608]
    __nv_bfloat16* dsa_attn_out = nullptr;     // [max_tokens, 4096]
    __nv_bfloat16* dsa_idx_qin = nullptr;      // [max_tokens, 3072]
    __nv_bfloat16* dsa_idx_q = nullptr;        // [max_tokens, 512]
    __nv_bfloat16* dsa_idx_kw = nullptr;       // [max_tokens, 132]
    int32_t* dsa_q_seq_ids = nullptr;          // [max_tokens]
    float* dsa_score_scratch = nullptr;        // [16M floats = 64 MiB]
    size_t dsa_score_cap_floats = 0;
    int32_t* dsa_topk_pos = nullptr;           // [max_tokens, 2048]
    int dsa_splitk_max_tokens = 0;
    float* dsa_splitk_m = nullptr;             // [dsa_splitk_max_tokens, 16, 8]
    float* dsa_splitk_l = nullptr;             // [dsa_splitk_max_tokens, 16, 8]
    float* dsa_splitk_acc = nullptr;           // [dsa_splitk_max_tokens, 16, 8, 256]

    // Dense FFN & MoE scratch
    __nv_bfloat16* dense_mid = nullptr;        // [max_tokens, 12288]
    __nv_bfloat16* sh_mid = nullptr;           // [max_tokens, 4096]
    float* router_logits = nullptr;            // [max_tokens, 512]
    int32_t* topk_ids = nullptr;               // [max_tokens, 10]
    float* topk_weights = nullptr;             // [max_tokens, 10]
    __nv_bfloat16* latent_in = nullptr;        // [max_tokens, 768]
    __nv_bfloat16* moe_mid = nullptr;          // [max_tokens * 10, 4096]
    float* latent_accum_f32 = nullptr;         // [max_tokens, 768]
    __nv_bfloat16* latent_out = nullptr;       // [max_tokens, 768]
    NemoChonkMoeScratch moe_scratch;

    // MTP scratch
    __nv_bfloat16* mtp_emb = nullptr;          // [max_tokens, 3072]
    __nv_bfloat16* mtp_norm_e_out = nullptr;   // [max_tokens, 3072]
    __nv_bfloat16* mtp_norm_h_out = nullptr;   // [max_tokens, 3072]
    __nv_bfloat16* mtp_cat = nullptr;          // [max_tokens, 6144]
    __nv_bfloat16* mtp_res = nullptr;          // [max_tokens, 3072]
    __nv_bfloat16* mtp_cur_h = nullptr;        // [max_verify_bs, 3072]
    int32_t* mtp_step_tok = nullptr;           // [max_verify_bs]
    int32_t* mtp_step_pos = nullptr;           // [max_verify_bs]
    int32_t* mtp_step_slot = nullptr;          // [max_verify_bs]

    void destroy() {
        if (moe_scratch.h_expert_offsets) { cudaFreeHost(moe_scratch.h_expert_offsets); moe_scratch.h_expert_offsets = nullptr; }
        if (moe_scratch.h_active_experts) { cudaFreeHost(moe_scratch.h_active_experts); moe_scratch.h_active_experts = nullptr; }
        if (moe_scratch.h_A_ptrs) { cudaFreeHost(moe_scratch.h_A_ptrs); moe_scratch.h_A_ptrs = nullptr; }
        if (moe_scratch.h_B_ptrs) { cudaFreeHost(moe_scratch.h_B_ptrs); moe_scratch.h_B_ptrs = nullptr; }
        if (moe_scratch.h_C_ptrs) { cudaFreeHost(moe_scratch.h_C_ptrs); moe_scratch.h_C_ptrs = nullptr; }
        moe_scratch = NemoChonkMoeScratch{};
        gdp_chunk_scratch = NemoChonkGdpChunkScratch{};
        arena.release();
        max_tokens = max_logits_rows = max_verify_bs = max_block_size = 0;
        dsa_splitk_max_tokens = 0;
    }
};

class NemoChonkModel {
public:
    CudaContext ctx;
    NemoChonkWeights weights;
    NemoChonkMtpWeights mtp_weights;
    NemoChonkStatePools pools;
    NemoChonkWorkspace ws;

    void init_context();
    void load_weights(const std::string& model_dir, bool load_mtp = true);
    void init_workspace_and_pools(
        int max_prefill_chunk,
        int max_state_slots,
        int max_verify_bs,
        int max_block_size,
        size_t kv_pool_bytes);

    void reset_state_slot(int slot, cudaStream_t stream);
    void copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream);
    void copy_kv_block(int dst_block, int src_block, cudaStream_t stream);

    void commit_verify(
        const int32_t* d_state_slots,
        const int32_t* d_commit_lens,
        int B,
        int q_len,
        cudaStream_t stream);

    // Full 40-block Prefill / Extend forward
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
        int max_seq_len_hint,
        const int32_t* d_last_token_indices, // [B] (nullable -> all total_T logits)
        __nv_bfloat16* d_logits_out,         // [B or total_T, 262144] (nullable)
        cudaStream_t stream);

    // Full 40-block Decode / Spec-Verify forward (100% CUDA-graph safe!)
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
        cudaStream_t stream);

    // Built-in MTP: materialize 1-layer MTP DSA KV cache after prefill/extend (saves last target h)
    void mtp_materialize_prefill(
        const int32_t* d_next_token_ids, // [kv_T] shifted tokens: tok[off+1 .. off+kv_T]
        const __nv_bfloat16* d_target_h, // [T, 3072] target final_h
        const int32_t* d_positions,      // [T]
        const int32_t* d_slot_mapping,   // [T]
        int32_t state_slot,
        int T,
        int kv_T,                        // T when more chunks follow, T-1 on final chunk
        cudaStream_t stream);

    // Built-in MTP: propose `block_size - 1` draft tokens autoregressively (CUDA-graph safe!)
    // Writes candidates[b * block_size + 0] = anchor_tokens[b], and +1..+(block_size-1) = drafts.
    void mtp_propose_candidates(
        const int32_t* d_anchor_tokens, // [B]
        const int32_t* d_prefix_lens,   // [B] (position of anchor token)
        const int32_t* d_state_slots,   // [B]
        const int32_t* d_block_tables,  // [B, max_blocks_per_seq]
        int32_t* d_candidates_out,      // [B * block_size]
        int B,
        int block_size,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        cudaStream_t stream);

    // Built-in MTP: after target verify, advance MTP KV cache for accepted tokens and save last target h
    void mtp_commit_verify(
        const int32_t* d_candidates,     // [B * block_size]
        const __nv_bfloat16* d_target_h, // [B * block_size, 3072] (ws.final_h)
        const int32_t* d_prefix_lens,    // [B]
        const int32_t* d_commit_lens,    // [B]
        const int32_t* d_state_slots,    // [B]
        const int32_t* d_block_tables,   // [B, max_blocks_per_seq]
        int B,
        int block_size,
        int max_blocks_per_seq,
        cudaStream_t stream);

    void destroy();

private:
    void run_dsa_block(
        const NemoChonkBlockWeights& blk,
        __nv_bfloat16* k_cache,
        __nv_bfloat16* v_cache,
        __nv_fp8_e4m3* idx_k_cache,
        float* idx_k_scale,
        const __nv_bfloat16* x_in,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_seq_lens,
        const int32_t* d_q_seq_ids,
        const int32_t* d_positions,
        __nv_bfloat16* y_out,
        int T,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        cudaStream_t stream);

    void run_moe_ffn(
        const NemoChonkBlockWeights& blk,
        const __nv_bfloat16* ffn_in,
        const __nv_bfloat16* shortcut_in,
        __nv_bfloat16* routed_out,
        __nv_bfloat16* shared_out,
        int T,
        bool allow_host_sync,
        cudaStream_t stream);
};

} // namespace amperegen
