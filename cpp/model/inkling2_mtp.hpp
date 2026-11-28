#pragma once
#include "model/inkling2_config.hpp"
#include "model/inkling2_model.hpp"
#include "runtime/cuda_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <string>

namespace amperegen {

// ============================================================================
// MTP Kernel Launch Declarations (implemented in cpp/kernels/inkling2_mtp.cu)
// ============================================================================
void inkling2_mtp_mix_rmsnorm_launch(
    const __nv_bfloat16* targets,
    const float* alpha4,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void inkling2_mtp_qk_norm_rope_launch(
    __nv_bfloat16* qkv_buf,
    const __nv_bfloat16* q_norm,
    const __nv_bfloat16* k_norm,
    const int32_t* positions,
    int total_T,
    cudaStream_t stream);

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
    cudaStream_t stream);

void inkling2_mtp_slice_pred_launch(
    const __nv_bfloat16* norm_out,
    __nv_bfloat16* pred_hidden,
    int B,
    cudaStream_t stream);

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
    cudaStream_t stream);

void inkling2_mtp_rnn_gates_launch(
    const __nv_bfloat16* proj,
    const __nv_bfloat16* bias,
    __nv_bfloat16* state_inout,
    __nv_bfloat16* latent_out,
    int B,
    cudaStream_t stream);

void inkling2_mtp_markov_step_logits_launch(
    const __nv_bfloat16* latent,
    const __nv_bfloat16* fold_weight,
    const float* fold_bias,
    const __nv_bfloat16* base_logits,
    __nv_bfloat16* step_logits,
    int step,
    int B,
    cudaStream_t stream);

void inkling2_mtp_commit_greedy_step_launch(
    const int32_t* next_tok,
    int32_t* prev_tok,
    int32_t* out_candidates,
    int step,
    int B,
    cudaStream_t stream);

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
    cudaStream_t stream);

void inkling2_mtp_copy_global_kv_block_launch(
    __nv_fp8_e4m3* k_cache,
    __nv_fp8_e4m3* v_cache,
    int dst_block,
    int src_block,
    cudaStream_t stream);

// ============================================================================
// Built-in Inkling-2-Mini DSpark MTP Drafter (mtp.safetensors)
// ============================================================================
struct Inkling2MTPLayerWeights {
    __nv_bfloat16* dflare_norm = nullptr;             // [2304]
    __nv_bfloat16* input_layernorm = nullptr;         // [2304]
    __nv_bfloat16* post_attention_layernorm = nullptr;// [2304]
    __nv_bfloat16* w_qkv = nullptr;                   // [5120, 2304] (packed q, k, v)
    __nv_bfloat16* w_kv_ctx = nullptr;                // [2048, 2304] (packed k_ctx, v_ctx)
    __nv_bfloat16* w_o = nullptr;                     // [2304, 3072]
    __nv_bfloat16* q_norm = nullptr;                  // [128]
    __nv_bfloat16* k_norm = nullptr;                  // [128]
    __nv_bfloat16* k_norm_ctx = nullptr;              // [128]
    __nv_bfloat16* w_gate_up = nullptr;               // [18432, 2304] (packed gate, up)
    __nv_bfloat16* w_down = nullptr;                  // [2304, 9216]
};

struct Inkling2MTPWeights {
    GpuArena arena;
    float* fuse_alpha = nullptr;                      // [4, 4] FP32 (softmax(fuse_weight))
    __nv_bfloat16* mask_embed = nullptr;              // [2304]
    __nv_bfloat16* final_norm = nullptr;              // [2304]
    Inkling2MTPLayerWeights layers[Inkling2Config::MTP_NUM_LAYERS];

    // Markov RNN head + pre-folded unembed projection
    __nv_bfloat16* markov_dflare_norm = nullptr;      // [2304]
    __nv_bfloat16* markov_w1 = nullptr;               // [201024, 256]
    __nv_bfloat16* rnn_proj_w = nullptr;              // [768, 5120]
    __nv_bfloat16* rnn_proj_b = nullptr;              // [768]
    __nv_bfloat16* fold_weight = nullptr;             // [200058, 256] BF16 (unembed[:200058] @ hidden_out.w)
    float* fold_bias = nullptr;                       // [200058] FP32 (unembed[:200058] @ hidden_out.b)
};

struct Inkling2MTPPools {
    GpuArena arena;
    int max_slots = 0;
    int num_kv_blocks = 0;

    // Local MTP layers (L=0 -> idx 0, L=2 -> idx 1): [max_slots, 1024, 8, 128] BF16
    __nv_bfloat16* swa_k_cache[2] = {};
    __nv_bfloat16* swa_v_cache[2] = {};
    // Global MTP layer (L=1): [num_kv_blocks, 16, 8, 128] FP8 (shares target block_tables!)
    __nv_fp8_e4m3* global_k_cache = nullptr;
    __nv_fp8_e4m3* global_v_cache = nullptr;
    // Per-slot RNN feature context f_rnn: [max_slots, 2304] BF16
    __nv_bfloat16* f_rnn_buf = nullptr;
};

struct Inkling2MTPWorkspace {
    GpuArena arena;
    int max_ctx_chunk = 0;
    int max_bs = 0;

    __nv_bfloat16* ctx_norm = nullptr;      // [max_ctx_chunk, 2304]
    __nv_bfloat16* ctx_kv = nullptr;        // [max_ctx_chunk, 2048]

    __nv_bfloat16* residual = nullptr;      // [max_bs * 8, 2304]
    __nv_bfloat16* norm_out = nullptr;      // [max_bs * 8, 2304]
    __nv_bfloat16* qkv_buf = nullptr;       // [max_bs * 8, 5120]
    __nv_bfloat16* attn_out = nullptr;      // [max_bs * 8, 3072]
    __nv_bfloat16* sub_out = nullptr;       // [max_bs * 8, 2304]
    __nv_bfloat16* gate_up_buf = nullptr;   // [max_bs * 8, 18432]
    __nv_bfloat16* mlp_mid = nullptr;       // [max_bs * 8, 9216]
    float* splitk_out = nullptr;            // [max_bs * 8, 24, 32, 128]
    float* splitk_lse = nullptr;            // [max_bs * 8, 24, 32, 2]

    __nv_bfloat16* pred_hidden = nullptr;   // [max_bs * 7, 2304]
    __nv_bfloat16* base_logits = nullptr;   // [max_bs * 7, 200058]
    __nv_bfloat16* step_logits = nullptr;   // [max_bs, 200058]

    __nv_bfloat16* rnn_state = nullptr;     // [max_bs, 256]
    __nv_bfloat16* rnn_in = nullptr;        // [max_bs, 5120]
    __nv_bfloat16* rnn_proj = nullptr;      // [max_bs, 768]
    __nv_bfloat16* rnn_latent = nullptr;    // [max_bs, 256]
    int32_t* prev_tok = nullptr;            // [max_bs]
    int32_t* next_tok = nullptr;            // [max_bs]
    int32_t* step_topk_ids = nullptr;       // [max_bs, 16]
    float* step_topk_vals = nullptr;        // [max_bs, 16]

    // Sampling rejection buffers (compatible with launch_dflash_accept_sampling!)
    int32_t* topk_ids = nullptr;            // [max_bs * 7, 16]
    float* q_rows = nullptr;                // [max_bs * 7, 16]
};

class Inkling2MTPModel {
public:
    Inkling2MTPWeights weights;
    Inkling2MTPPools pools;
    Inkling2MTPWorkspace ws;
    bool initialized = false;

    void init(
        const std::string& model_dir,
        Inkling2Model& target,
        int max_slots,
        int max_bs,
        int max_ctx_chunk,
        cudaStream_t stream);

    // Materialize target aux_hidden [num_tokens, 4, 2304] into MTP KV caches + f_rnn_buf.
    // Prefill mode: d_commit_lens == nullptr; if d_last_indices != nullptr, also updates f_rnn_buf!
    // Verify commit mode: d_commit_lens != nullptr, block_size = 8; updates both KV (accepted only) & f_rnn_buf!
    void materialize_context_kv(
        Inkling2Model& target,
        const __nv_bfloat16* d_aux_hidden,
        const int32_t* d_positions,
        const int32_t* d_state_slots,
        const int32_t* d_slot_mapping,
        int num_tokens,
        int B,
        cudaStream_t stream,
        const int32_t* d_commit_lens = nullptr,
        const int32_t* d_last_indices = nullptr,
        int block_size = 0);

    // Propose 8-token candidate block [anchor, d1..d7] into d_out_candidates [B * 8]
    // and positions into d_draft_positions [B * 8]. 100% CUDA-graph compatible!
    void propose_candidates(
        Inkling2Model& target,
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
        cudaStream_t stream);

    void copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream);
    void copy_kv_block(int dst_block, int src_block, cudaStream_t stream);
    void destroy();
};

} // namespace amperegen
