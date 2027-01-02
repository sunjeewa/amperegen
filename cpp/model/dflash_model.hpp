#pragma once
#include "kernels/fitq_kernels.cuh"
#include "kernels/kernels.cuh"
#include "loader/model_loader.hpp"
#include "model/model_config.hpp"
#include "model/qwen35_model.hpp"
#include "runtime/cuda_utils.cuh"

namespace amperegen {

class Qwen4Model;
class MuseGlimmerModel;

struct DraftKVPool {
    GpuArena arena;
    int max_slots = 0;
    // Per layer: [max_slots, SLIDING_WINDOW=2048, num_kv_heads, 128] BF16 (ring-indexed by pos & 2047!)
    __nv_bfloat16* k_cache[DFlash2Spec::MAX_LAYERS] = {};
    __nv_bfloat16* v_cache[DFlash2Spec::MAX_LAYERS] = {};
};

struct DraftWorkspace {
    GpuArena arena;
    int max_ctx_tokens = 0;   // e.g. 2048 for prefill materialization
    int max_draft_tokens = 0; // max_bs * max_block_size (e.g. 16 * 8 = 128)
    int max_rope_pos = 0;

    __nv_bfloat16* ctx_hidden = nullptr;   // [max_ctx_tokens, H]
    __nv_bfloat16* ctx_norm = nullptr;     // [max_ctx_tokens, H]
    __nv_bfloat16* ctx_kv = nullptr;       // [max_ctx_tokens, 2 * KV_DIM]

    __nv_bfloat16* residual = nullptr;     // [max_draft_tokens, H]
    __nv_bfloat16* norm_out = nullptr;     // [max_draft_tokens, H]
    __nv_bfloat16* conv_buf = nullptr;     // [max_draft_tokens, H]
    __nv_bfloat16* conv_delta = nullptr;   // [max_draft_tokens, CONV_PROJ_OUT]
    __nv_bfloat16* sub_out = nullptr;      // [max_draft_tokens, H]
    __nv_bfloat16* qkv_buf = nullptr;      // [max_draft_tokens, QKV_DIM]
    __nv_bfloat16* attn_out = nullptr;     // [max_draft_tokens, Q_DIM]
    __nv_bfloat16* gate_up_buf = nullptr;  // [max_draft_tokens, 2 * I]
    __nv_bfloat16* mlp_mid = nullptr;      // [max_draft_tokens, I]

    // CandidateSelector buffers
    __nv_bfloat16* pred_hidden = nullptr;  // [max_bs * (block_size-1), H]
    __nv_bfloat16* proj_hidden = nullptr;  // [max_bs * (block_size-1), 256]
    __nv_bfloat16* cand_logits = nullptr;  // [max_bs * (block_size-1), vocab_size]
    int32_t* topk_ids = nullptr;           // [max_bs * (block_size-1), 16]
    float* topk_vals = nullptr;            // [max_bs * (block_size-1), 16]
    int32_t* topk_partial_ids = nullptr;   // [max_bs * (block_size-1), 256] split-V scratch
    float* topk_partial_vals = nullptr;    // [max_bs * (block_size-1), 256] split-V scratch
    float* q_rows = nullptr;               // [max_bs * (block_size-1), 16] (selector q probs for rejection sampling)

    // Draft Split-K attention scratch ([max_draft_tokens, num_q_heads, 16, 128] + lse)
    float* attn_split_out = nullptr;
    float* attn_split_lse = nullptr;

    // Draft RoPE tables [max_rope_pos, 64] (full 128-dim NeoX!)
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    // Optional owned scratch for FP8/INT4/NVFP4 quantized linear GEMMs
    float* d_splitk_scratch = nullptr;
    __nv_bfloat16* d_bf16_w_scratch = nullptr;
    size_t d_bf16_w_scratch_bytes = 0;
};

struct DFlash2TargetView {
    cublasHandle_t cublas = nullptr;
    const __nv_bfloat16* embed_tokens = nullptr;
    const FitqInt8RowTable* embed_int8row = nullptr;
    const uint8_t* embed_u8 = nullptr;
    const uint8_t* embed_scale = nullptr;
    float embed_scale2 = 0.0f;
    bool norm_embed = false;
    float embed_rms_eps = 1e-5f;

    const __nv_bfloat16* lm_head_bf16 = nullptr;
    const QuantLinearWeight* lm_head_quant = nullptr;
    const FitqLinearWeight* lm_head_fitq = nullptr;
    FitqActScratch* fitq_act = nullptr;
    const MuseGlimmerNvfp4Fused* lm_head_nvfp4 = nullptr;
    bool lm_head_nvfp4_normal_scales = false;
    float lm_output_multiplier = 1.0f;
    float lm_logit_softcap = 0.0f;

    float* d_splitk_scratch = nullptr;
    __nv_bfloat16* d_bf16_w_scratch = nullptr;
    size_t d_bf16_w_scratch_bytes = 0;
};

class DFlash2Model {
public:
    DraftWeights weights;
    DraftKVPool kv_pool;
    DraftWorkspace ws;
    GpuArena draft_lm_arena;
    QuantLinearWeight draft_lm_head;

    void init(
        const std::string& draft_dir,
        bool quantize_to_fp8,
        int max_slots,
        int max_bs,
        int max_block_size,
        cudaStream_t stream);

    void init_for_qwen4(
        const std::string& draft_dir,
        Qwen4Model& target,
        bool quantize_to_fp8,
        bool build_quant_lm_head,
        int max_slots,
        int max_bs,
        int max_block_size,
        int max_rope_pos,
        cudaStream_t stream);

    void init_for_muse_glimmer(
        const std::string& draft_dir,
        MuseGlimmerModel& target,
        bool quantize_to_fp8,
        int max_slots,
        int max_bs,
        int max_block_size,
        int max_rope_pos,
        cudaStream_t stream);

    // Materialize target aux_hidden [num_tokens, fc_in_dim] into draft KV ring buffer!
    // Used both after prompt prefill (d_commit_lens=nullptr) and after verify commit (skips col >= commit_lens[b]!).
    void materialize_context_kv(
        Qwen35Model& target,
        const __nv_bfloat16* d_aux_hidden,
        const int32_t* d_positions,
        const int32_t* d_draft_slots,
        int num_tokens,
        cudaStream_t stream,
        const int32_t* d_commit_lens = nullptr,
        int block_size = 0);

    void materialize_context_kv(
        Qwen4Model& target,
        const __nv_bfloat16* d_aux_hidden,
        const int32_t* d_positions,
        const int32_t* d_draft_slots,
        int num_tokens,
        cudaStream_t stream,
        const int32_t* d_commit_lens = nullptr,
        int block_size = 0);

    void materialize_context_kv(
        MuseGlimmerModel& target,
        const __nv_bfloat16* d_aux_hidden,
        const int32_t* d_positions,
        const int32_t* d_draft_slots,
        int num_tokens,
        cudaStream_t stream,
        const int32_t* d_commit_lens = nullptr,
        int block_size = 0);

    // Run full DFlash2 draft forward + CandidateSelector top-16 + path walk -> writes candidate
    // block [B, block_size] = [anchor, cand_1..cand_{block_size-1}] into d_out_candidates!
    // 100% CUDA-graph compatible!
    void propose_candidates(
        Qwen35Model& target,
        const int32_t* d_anchor_ids,
        const int32_t* d_prefix_lens,
        const int32_t* d_draft_slots,
        const float* d_temperatures,
        const uint8_t* d_greedy_mask,
        const float* d_uniforms,
        int32_t* d_draft_block_ids_scratch,
        int32_t* d_draft_positions_scratch,
        int32_t* d_out_candidates,
        int B,
        int block_size,
        cudaStream_t stream);

    void propose_candidates(
        Qwen4Model& target,
        const int32_t* d_anchor_ids,
        const int32_t* d_prefix_lens,
        const int32_t* d_draft_slots,
        const float* d_temperatures,
        const uint8_t* d_greedy_mask,
        const float* d_uniforms,
        int32_t* d_draft_block_ids_scratch,
        int32_t* d_draft_positions_scratch,
        int32_t* d_out_candidates,
        int B,
        int block_size,
        cudaStream_t stream,
        float draft_conf_thresh = 0.0f,
        int32_t* d_out_verify_len = nullptr);

    void propose_candidates(
        MuseGlimmerModel& target,
        const int32_t* d_anchor_ids,
        const int32_t* d_prefix_lens,
        const int32_t* d_draft_slots,
        const float* d_temperatures,
        const uint8_t* d_greedy_mask,
        const float* d_uniforms,
        int32_t* d_draft_block_ids_scratch,
        int32_t* d_draft_positions_scratch,
        int32_t* d_out_candidates,
        int B,
        int block_size,
        cudaStream_t stream);

    void copy_kv_slot(int dst_slot, int src_slot, cudaStream_t stream);

    size_t total_weight_bytes() const { return weights.arena.used() + draft_lm_arena.used(); }
    size_t total_kv_bytes() const { return kv_pool.arena.used(); }

    void destroy();

private:
    void init_common(
        const std::string& draft_dir,
        bool quantize_to_fp8,
        int max_slots,
        int max_bs,
        int max_block_size,
        int max_rope_pos,
        bool alloc_quant_scratch,
        size_t nvfp4_tile_scratch_bytes,
        cudaStream_t stream);

    void materialize_context_kv_impl(
        const DFlash2TargetView& tv,
        const __nv_bfloat16* d_aux_hidden,
        const int32_t* d_positions,
        const int32_t* d_draft_slots,
        int num_tokens,
        cudaStream_t stream,
        const int32_t* d_commit_lens,
        int block_size);

    void propose_candidates_impl(
        const DFlash2TargetView& tv,
        const int32_t* d_anchor_ids,
        const int32_t* d_prefix_lens,
        const int32_t* d_draft_slots,
        const float* d_temperatures,
        const uint8_t* d_greedy_mask,
        const float* d_uniforms,
        int32_t* d_draft_block_ids_scratch,
        int32_t* d_draft_positions_scratch,
        int32_t* d_out_candidates,
        int B,
        int block_size,
        cudaStream_t stream,
        float draft_conf_thresh = 0.0f,
        int32_t* d_out_verify_len = nullptr);
};

} // namespace amperegen
