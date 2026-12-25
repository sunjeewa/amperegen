#pragma once
#include "kernels/qwen4_kernels.cuh"
#include "loader/qwen4_loader.hpp"
#include "model/qwen4_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>

namespace amperegen {

struct Qwen4StatePools {
    GpuArena kv_arena;    // Paged FP8 KV cache + BF16 index_k_cache for 10 QSA layers
    GpuArena state_arena; // Per-slot GDN FP32 SSM + BF16 conv + QSA index_k_tail + PLE state

    // 10 QSA layers:
    //   k_cache, v_cache: [num_kv_blocks, 16, 2, 256] FP8 E4M3
    //   index_k_cache:    [num_kv_blocks, 4, 128] BF16
    __nv_fp8_e4m3* k_cache[Qwen4Config::NUM_QSA_LAYERS] = {};
    __nv_fp8_e4m3* v_cache[Qwen4Config::NUM_QSA_LAYERS] = {};
    __nv_bfloat16* index_k_cache[Qwen4Config::NUM_QSA_LAYERS] = {};
    int num_kv_blocks = 0;

    // 30 GDN layers:
    //   gdn_ssm:  [max_state_slots, 32, 128, 128] FP32 (60 MiB/slot across 30L)
    //   gdn_conv: [max_state_slots, 8192, 3] BF16
    float* gdn_ssm[Qwen4Config::NUM_GDN_LAYERS] = {};
    __nv_bfloat16* gdn_conv[Qwen4Config::NUM_GDN_LAYERS] = {};

    // 10 QSA layers per-slot incomplete group-4 tail: [max_state_slots, 3, 128] BF16
    __nv_bfloat16* qsa_index_k_tail[Qwen4Config::NUM_QSA_LAYERS] = {};

    // Multimodal 3D M-RoPE per-slot state (zeroed/disabled for text-only requests):
    //   slot_mrope_delta:   [max_state_slots] int32 (scalar offset added during decode/verify)
    //   qsa_tail_mrope_pos: [max_state_slots, 3] int32 per QSA layer (first token (t,h,w) of open tail group, -1 = scalar)
    int32_t* slot_mrope_delta = nullptr;
    int32_t* qsa_tail_mrope_pos[Qwen4Config::NUM_QSA_LAYERS] = {};
    int32_t** d_qsa_tail_mrope_ptrs = nullptr;

    // PLE per-slot state (layer 1):
    //   ple_tok_hist:   [max_state_slots, 2] int32 (init [EOS, EOS])
    //   ple_conv_state: [max_state_slots, 9, 8192] BF16 (init 0)
    int32_t* ple_tok_hist = nullptr;
    __nv_bfloat16* ple_conv_state = nullptr;

    int max_state_slots = 0;

    // Device pointer arrays for single-launch commit/copy/reset
    __nv_fp8_e4m3** d_k_ptrs = nullptr;
    __nv_fp8_e4m3** d_v_ptrs = nullptr;
    __nv_bfloat16** d_idx_k_ptrs = nullptr;
    float** d_gdn_ssm_ptrs = nullptr;
    __nv_bfloat16** d_gdn_conv_ptrs = nullptr;
    __nv_bfloat16** d_qsa_tail_ptrs = nullptr;
    const float** d_gdn_A_log_ptrs = nullptr;
    const float** d_gdn_dt_bias_ptrs = nullptr;
};

struct Qwen4Workspace {
    GpuArena arena;
    int max_tokens = 0;
    int max_logits_rows = 0;
    int max_verify_tokens = 0;
    int max_rope_pos = 0;

    // Precomputed RoPE tables [max_rope_pos, 32] FP32
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    // 4-stream Hyper-Connection buffers
    __nv_bfloat16* hc_hidden = nullptr;    // [max_tokens, 8192]
    __nv_bfloat16* hc_normed = nullptr;    // [max_tokens, 8192]
    __nv_bfloat16* hc_down = nullptr;      // [max_tokens, 256]
    __nv_bfloat16* hc_up = nullptr;        // [max_tokens, 8192]
    __nv_bfloat16* hc_inj = nullptr;       // [max_tokens, 4]
    __nv_bfloat16* mixed_in = nullptr;     // [max_tokens, 2048]
    __nv_bfloat16* sub_out = nullptr;      // [max_tokens, 2048]
    float* hc_splitk_buf = nullptr;        // [8 * 17 * 128] FP32 (68 KB)
    int32_t* hc_splitk_cnt = nullptr;      // [17] int32 (zero-init once)
    cudaEvent_t moe_ev_fork = nullptr;     // Pre-allocated events for graph-capturable L2 prefetch
    cudaEvent_t moe_ev_join = nullptr;

    // PLE layer-1 scratch
    __nv_bfloat16* ple_emb = nullptr;      // [max_tokens, 2048]
    __nv_bfloat16* ple_kv = nullptr;       // [max_tokens, 10240]
    __nv_bfloat16* ple_gv = nullptr;       // [max_tokens, 8192]
    __nv_bfloat16* ple_gv_norm = nullptr;  // [max_tokens, 8192]

    // GDN scratch
    __nv_bfloat16* gdn_qkvz = nullptr;     // [max_tokens, 12288]
    __nv_bfloat16* gdn_ba = nullptr;       // [max_tokens, 64]
    __nv_bfloat16* gdn_conv_out = nullptr; // [max_tokens, 8192]
    __nv_bfloat16* gdn_out = nullptr;      // [max_tokens, 4096]
    __nv_bfloat16* gdn_normed = nullptr;   // [max_tokens, 4096]
    Qwen4GdnPrefillWorkspace gdn_pf_ws;

    // QSA scratch
    __nv_bfloat16* qsa_qkv = nullptr;      // [max_tokens, 9216]
    __nv_bfloat16* qsa_q = nullptr;        // [max_tokens, 4096]
    __nv_bfloat16* qsa_gate = nullptr;     // [max_tokens, 4096]
    __nv_bfloat16* qsa_attn_o = nullptr;   // [max_tokens, 4096]
    __nv_bfloat16* qsa_iqk = nullptr;      // [max_tokens, 640]
    __nv_bfloat16* qsa_iq = nullptr;       // [max_tokens, 512]
    float* qsa_score_scratch = nullptr;    // [qsa_score_cap_floats] FP32 (64 MB)
    size_t qsa_score_cap_floats = 0;
    int32_t* qsa_top_groups = nullptr;     // [max_tokens, 512]
    float* fa_splitk_out = nullptr;        // [max_verify_tokens * 16 * 64 * 256]
    float* fa_splitk_lse = nullptr;        // [max_verify_tokens * 16 * 64 * 2]

    // MoE scratch (256 NVFP4 experts + shared expert)
    __nv_bfloat16* router_logits = nullptr;// [max_tokens, 256] BF16
    int32_t* topk_ids = nullptr;           // [max_tokens, 8]
    float* topk_weights = nullptr;         // [max_tokens, 8]
    __nv_bfloat16* sh_gate_up = nullptr;   // [max_tokens, 1024]
    __nv_bfloat16* sh_mid = nullptr;       // [max_tokens, 512]
    __nv_bfloat16* sh_down = nullptr;      // [max_tokens, 2048]
    __nv_bfloat16* sh_gate_logit = nullptr;// [max_tokens]
    __nv_bfloat16* moe_mid = nullptr;      // [max_tokens * 8, 512]
    float* moe_partial_f32 = nullptr;      // [max_verify_tokens * 8, 2048]
    int32_t* moe_grp_buf = nullptr;        // [max_verify_tokens * 8 * 6]
    // Prefill grouped MoE (100% GPU, zero sync, zero BF16 weight dequant!)
    uint2* moe_x_mma = nullptr;              // [max_tokens, 512] uint2 (FP16*8 MMA-B)
    __nv_bfloat16* moe_out_sorted = nullptr; // [max_tokens * 8, 2048]
    int32_t* moe_tok_idx = nullptr;          // [max_tokens * 8]
    int32_t* moe_src2dst = nullptr;          // [max_tokens * 8]
    float* moe_w_sorted = nullptr;           // [max_tokens * 8]
    int32_t* moe_pf_cur = nullptr;           // [256]
    int4* moe_pf_tile_meta = nullptr;        // [max_tokens * 8 / 16 + 256 + 16]
    int32_t* moe_pf_num_tiles = nullptr;     // [1]

    // Final logits
    __nv_bfloat16* final_mixed = nullptr;  // [max_tokens, 2048]
    __nv_bfloat16* gathered_h = nullptr;   // [max_logits_rows, 2048]
    __nv_bfloat16* logits = nullptr;       // [max_logits_rows, 248320]
    __nv_bfloat16* aux_hidden = nullptr;   // [max_tokens, 5 * 2048] optional DFlash2 aux hidden capture

    // Optional FP8 dense linear scratch (allocated only when weights.dense_fp8 == true: 12 MiB + 48 MiB)
    float* d_fp8_splitk_scratch = nullptr;
    __nv_bfloat16* d_fp8_bf16_scratch = nullptr;

    // Optional FITQ 2.0 block-A8 activation & MoE scratch (allocated only when weights.is_fitq == true)
    FitqActScratch fitq_act;
    __nv_bfloat16* moe_fitq_w13_out = nullptr; // [max_tokens * 8, 1024]
    int8_t* moe_fitq_mid_i8 = nullptr;         // [max_tokens * 8, 512]
    float* moe_fitq_mid_scale = nullptr;       // [max_tokens * 8, 32] (block-A8 scales for I=512, b_a8>=16)
    float* moe_fitq_mid_wsum = nullptr;        // [max_tokens * 8]
    int32_t* moe_fitq_expert_sorted = nullptr; // [max_tokens * 8]

    // Non-destructive spec verify staging (committed selectively by commit_verify!)
    __nv_bfloat16* gdn_ver_conv_out[Qwen4Config::NUM_GDN_LAYERS] = {};
    __nv_bfloat16* gdn_ver_ba[Qwen4Config::NUM_GDN_LAYERS] = {};
    __nv_bfloat16* gdn_ver_conv_inter[Qwen4Config::NUM_GDN_LAYERS] = {};
    __nv_bfloat16* qsa_ver_ik[Qwen4Config::NUM_QSA_LAYERS] = {};
    int32_t* ple_tok_hist_inter = nullptr; // [max_verify_tokens, 2]
    __nv_bfloat16* ple_ver_gv_norm = nullptr; // [max_verify_tokens, 8192]
    const __nv_bfloat16** d_gdn_ver_conv_out_ptrs = nullptr;
    const __nv_bfloat16** d_gdn_ver_ba_ptrs = nullptr;
    __nv_bfloat16** d_gdn_ver_conv_inter_ptrs = nullptr;
    const __nv_bfloat16** d_qsa_ver_ik_ptrs = nullptr;
};

struct Qwen4DebugCallback {
    std::function<void(const __nv_bfloat16*, int)> on_embed;       // [T, 8192]
    std::function<void(const __nv_bfloat16*, int)> on_ple;         // [T, 8192]
    std::function<void(int, const __nv_bfloat16*, int)> on_layer;  // (layer_idx, [T, 8192], T)
    std::function<void(const __nv_bfloat16*, int)> on_final_mixer; // [T, 2048]
};

struct Qwen4ProfileStats {
    double embed_ms = 0.0;
    double ple_ms = 0.0;
    double hc_norm_ms = 0.0;
    double hc_down_ms = 0.0;
    double hc_up_ms = 0.0;
    double hc_mix_ms = 0.0;
    double hc_inj_proj_ms = 0.0;
    double hc_inj_add_ms = 0.0;
    double gdn_qkvz_ms = 0.0;
    double gdn_ba_ms = 0.0;
    double gdn_conv_ms = 0.0;
    double gdn_ssm_ms = 0.0;
    double gdn_norm_ms = 0.0;
    double gdn_out_ms = 0.0;
    double qsa_qkv_ms = 0.0;
    double qsa_iqk_ms = 0.0;
    double qsa_idx_ms = 0.0;
    double qsa_attn_ms = 0.0;
    double qsa_o_ms = 0.0;
    double moe_route_ms = 0.0;
    double moe_nvfp4_ms = 0.0;
    double moe_shared_ms = 0.0;
    double final_hc_ms = 0.0;
    double lm_head_ms = 0.0;
};

class Qwen4Model {
public:
    CudaContext ctx;
    Qwen4Weights weights;
    Qwen4StatePools pools;
    Qwen4Workspace ws;
    int dflash_capture_layers[Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS] = {20, 24, 28, 32, 36};

    void set_dflash_capture_layers(const int* target_layer_ids, int count) {
        int n = std::min(count, Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS);
        for (int i = 0; i < n; ++i) {
            dflash_capture_layers[i] = target_layer_ids[i] + 1;
        }
    }

    int dflash_capture_slot(int layer_idx) const {
        for (int i = 0; i < Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS; ++i) {
            if (dflash_capture_layers[i] == layer_idx) return i;
        }
        return -1;
    }

    void init_context();
    void load_weights(
        const std::string& model_dir,
        const std::string& ple_offload = "auto",
        const std::string& embed_offload = "auto",
        const std::string& dense_fp8_mode = "auto",
        const std::string& ple_fp8_mode = "auto");
    void init_workspace_and_pools(
        int max_prefill_chunk,
        int max_state_slots,
        int max_verify_bs,
        int max_block_size,
        size_t kv_pool_bytes,
        int max_rope_pos = 262144,
        bool alloc_aux_hidden = false);

    void reset_state_slot(int slot, cudaStream_t stream);
    void copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream);
    void copy_kv_block(int dst_block, int src_block, cudaStream_t stream);
    void set_slot_mrope_delta(int slot, int32_t delta, cudaStream_t stream);

    // Prefill / Extend forward pass.
    // Returns logits [B, VOCAB] (or nullptr if compute_logits == false).
    // If out_hc_hidden != nullptr, copies post-layer-39 4-stream hidden [total_T, 8192] (for MTP).
    // Note: ws.hc_hidden ALSO holds post-layer-39 4-stream hidden [total_T, 8192] upon return!
    __nv_bfloat16* forward_prefill(
        const int32_t* d_token_ids,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_state_slots,
        const int32_t* d_cu_seqlens_q,
        const int32_t* d_kv_lens,
        const int32_t* d_last_indices,
        const int32_t* d_q_seq_idx,
        int B,
        int total_T,
        int max_q_len,
        int max_kv_len_hint,
        int max_blocks_per_seq,
        cudaStream_t stream,
        bool compute_logits = true,
        const Qwen4DebugCallback* debug = nullptr,
        bool capture_aux_hidden = false,
        Qwen4ProfileStats* prof = nullptr,
        const __nv_bfloat16* d_vision_embeds = nullptr,
        const int32_t* d_vision_indices = nullptr,
        int num_vision_in_chunk = 0,
        const int32_t* d_mrope_pos = nullptr);

    // Decode (q_len=1, commit_inplace=true) or Speculative Verify (q_len=2..8, commit_inplace=false).
    // Returns logits [B * q_len, VOCAB].
    // ws.hc_hidden holds post-layer-39 4-stream hidden [B * q_len, 8192] upon return!
    __nv_bfloat16* forward_decode(
        const int32_t* d_token_ids,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_state_slots,
        const int32_t* d_seq_lens,
        int B,
        int q_len,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        bool commit_inplace,
        cudaStream_t stream,
        Qwen4ProfileStats* prof = nullptr,
        bool capture_aux_hidden = false);

    // Selective commit of non-destructive spec verify states (GDN replay + PLE + QSA index_k_tail).
    // 100% CUDA-graph safe!
    void commit_verify(
        const int32_t* d_state_slots,
        const int32_t* d_seq_lens_before,
        const int32_t* d_commit_lens,
        int B,
        int q_len,
        cudaStream_t stream);

    // Standalone QSA layer test helper (used by --test-qwen4 for T=2200 sparse indexer parity!)
    void forward_qsa_layer_debug(
        int layer_idx,
        const __nv_bfloat16* d_x_in,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,
        const int32_t* d_block_tables,
        const int32_t* d_state_slots,
        const int32_t* d_cu_seqlens_q,
        const int32_t* d_kv_lens,
        const int32_t* d_q_seq_idx,
        __nv_bfloat16* d_out,
        int32_t* d_top_groups_out,
        int B,
        int T,
        int max_kv_len_hint,
        int max_blocks_per_seq,
        bool is_prefill,
        cudaStream_t stream);

    void destroy();

private:
    void run_hc_mix(
        const Qwen4HCWeights& hc,
        const __nv_bfloat16* h_in,
        __nv_bfloat16* mixed_out,
        __nv_bfloat16* inj_out,
        int T,
        bool use_combine,
        cudaStream_t stream,
        Qwen4ProfileStats* prof = nullptr,
        bool is_final = false,
        bool norm_already_done = false);

    void run_moe_layer(
        int layer_idx,
        const __nv_bfloat16* x_in,
        __nv_bfloat16* out,
        int T,
        cudaStream_t stream,
        bool force_decode_kernel = false,
        Qwen4ProfileStats* prof = nullptr);
};

} // namespace amperegen
