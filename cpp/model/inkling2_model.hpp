#pragma once
#include "kernels/inkling2_kernels.cuh"
#include "loader/inkling2_loader.hpp"
#include "model/inkling2_config.hpp"
#include "runtime/cuda_utils.cuh"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace amperegen {

struct Inkling2StatePools {
    GpuArena kv_arena;    // Paged FP8 KV cache for the 8 global full-attention visits
    GpuArena state_arena; // Per-slot SWA-1024 FP8 ring buffers (40 local visits) + sconv states (48 visits x 4)

    // 8 global full-attention layers: [num_kv_blocks, KV_BLOCK_SIZE=16, 8, 128] FP8
    __nv_fp8_e4m3* global_k_cache[Inkling2Config::NUM_GLOBAL_VISITS] = {};
    __nv_fp8_e4m3* global_v_cache[Inkling2Config::NUM_GLOBAL_VISITS] = {};
    int num_kv_blocks = 0;

    // 40 local SWA-1024 visits: [max_state_slots, 1024, 8, 128] FP8
    __nv_fp8_e4m3* swa_k_cache[Inkling2Config::NUM_LOCAL_VISITS] = {};
    __nv_fp8_e4m3* swa_v_cache[Inkling2Config::NUM_LOCAL_VISITS] = {};

    // 48 visits x 4 sconv states:
    //   k_sconv_state[v]:    [max_state_slots, 3, 1024] BF16
    //   v_sconv_state[v]:    [max_state_slots, 3, 1024] BF16
    //   attn_sconv_state[v]: [max_state_slots, 3, 2304] BF16
    //   mlp_sconv_state[v]:  [max_state_slots, 3, 2304] BF16
    __nv_bfloat16* k_sconv_state[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* v_sconv_state[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* attn_sconv_state[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* mlp_sconv_state[Inkling2Config::NUM_VISITS] = {};

    int max_state_slots = 0;

    // Device pointer arrays for single-launch KV block copy & speculative verify commit
    __nv_fp8_e4m3** d_global_k_ptrs = nullptr;
    __nv_fp8_e4m3** d_global_v_ptrs = nullptr;
    __nv_fp8_e4m3** d_swa_k_ptrs = nullptr;
    __nv_fp8_e4m3** d_swa_v_ptrs = nullptr;
    __nv_bfloat16** d_sconv_state_ptrs = nullptr; // [192] = k[48], v[48], attn[48], mlp[48]
};

struct Inkling2Workspace {
    GpuArena arena;
    int max_tokens = 0;
    int max_logits_rows = 0;

    // AttnRes & Loop state buffers (FP32 [max_tokens, 2304])
    // blocks_buf[0..4] hold committed blocks b0..b3 + partial;
    // prelude_partial & bank_buf[0..1] hold cross-pass loop states!
    float* partial = nullptr;            // [max_tokens, 2304]
    float* blocks_buf[4] = {};           // [max_tokens, 2304] x 4 (b0, b1, b2, b3)
    float* prelude_partial = nullptr;    // [max_tokens, 2304]
    float* bank_buf[2] = {};             // [max_tokens, 2304] x 2 (prev pass b2 and partial)
    float* attn_res_tmp = nullptr;       // [3, max_tokens, 2304] FP32
    float* loop_msg_tmp = nullptr;       // [3, max_tokens, 2304] FP32

    // Controller buffers
    __nv_bfloat16* ctrl_cat = nullptr;   // [3, max_tokens, 4608] BF16
    __nv_bfloat16* ctrl_rank = nullptr;  // [3, max_tokens, 64] BF16

    // Layer norm & attention buffers
    __nv_bfloat16* attn_in = nullptr;    // [3, max_tokens, 2304] BF16 (q_in, k_in, v_in)
    __nv_bfloat16* qkv_packed = nullptr; // [max_tokens, 8608] BF16
    __nv_bfloat16* k_raw = nullptr;      // [max_tokens, 1024] BF16
    __nv_bfloat16* v_raw = nullptr;      // [max_tokens, 1024] BF16
    __nv_bfloat16* k_dyn_w = nullptr;    // [max_tokens, 32] BF16
    __nv_bfloat16* v_dyn_w = nullptr;    // [max_tokens, 32] BF16
    __nv_bfloat16* k_conv = nullptr;     // [max_tokens, 1024] BF16
    __nv_bfloat16* v_conv = nullptr;     // [max_tokens, 1024] BF16
    __nv_bfloat16* q_ready = nullptr;    // [max_tokens, 3072] BF16
    __nv_bfloat16* k_ready = nullptr;    // [max_tokens, 1024] BF16 (used for SWA prefill)
    __nv_bfloat16* v_ready = nullptr;    // [max_tokens, 1024] BF16
    __nv_bfloat16* r_ready = nullptr;    // [max_tokens, 384] BF16
    __nv_bfloat16* rel_bias = nullptr;   // [max_tokens, 24 * 1024] BF16 (for max_tokens <= 1024; chunked if larger)
    int rel_bias_max_tokens = 0;
    __nv_bfloat16* attn_o = nullptr;     // [max_tokens, 3072] BF16
    __nv_bfloat16* attn_proj = nullptr;  // [max_tokens, 2304] BF16
    __nv_bfloat16* attn_out = nullptr;   // [max_tokens, 2304] BF16

    // FlashDecoding split-K workspace
    float* fa_splitk_out = nullptr;      // [max_verify_tokens * 24 * 32 * 128]
    float* fa_splitk_lse = nullptr;      // [max_verify_tokens * 24 * 32 * 2]

    // MoE buffers
    __nv_bfloat16* mlp_in = nullptr;     // [max_tokens, 2304] BF16
    float* router_logits = nullptr;      // [max_tokens, 128] FP32
    int32_t* topk_ids = nullptr;         // [max_tokens, 8]
    float* topk_weights = nullptr;       // [max_tokens, 8]
    // Decode fused MoE buffers (for T <= 16)
    __nv_bfloat16* moe_mid = nullptr;    // [max_tokens * 8, 1152] BF16
    float* moe_partial_f32 = nullptr;    // [16 * 8, 2304] FP32
    // Prefill grouped MoE buffers (for T > 16)
    __nv_bfloat16* moe_x_sorted = nullptr;   // [max_tokens * 8, 2304] BF16
    __nv_bfloat16* moe_gu_buf = nullptr;     // [max_tokens * 8, 2304] BF16
    __nv_bfloat16* moe_out_sorted = nullptr; // [max_tokens * 8, 2304] BF16
    __nv_bfloat16* moe_w_dequant = nullptr;  // [2304 * 2304] BF16 (10.6 MB!)
    int32_t* moe_tok_idx = nullptr;          // [max_tokens * 8]
    int32_t* moe_src2dst = nullptr;          // [max_tokens * 8]
    float* moe_gammas_sorted = nullptr;      // [max_tokens * 8]
    int32_t* moe_grp_buf = nullptr;          // [max_verify_tokens * 8 * 6] GPU expert grouping scratch

    __nv_bfloat16* mlp_raw = nullptr;    // [max_tokens, 2304] BF16
    __nv_bfloat16* mlp_out = nullptr;    // [max_tokens, 2304] BF16

    // Final logits
    __nv_bfloat16* final_hidden = nullptr; // [max_tokens, 2304] BF16
    __nv_bfloat16* aux_hidden = nullptr;   // [max_tokens, 4, 2304] BF16 (MTP target captures [5, 23, 41, 48])
    __nv_bfloat16* gathered_h = nullptr;   // [max_logits_rows, 2304] BF16
    float* logits_f32 = nullptr;           // [max_logits_rows, 200058] FP32
    __nv_bfloat16* logits = nullptr;       // [max_logits_rows, 200058] BF16

    // Speculative verify non-destructive staging buffers (committed selectively by commit_verify!)
    int max_verify_tokens = 0;
    __nv_fp8_e4m3* swa_verify_k[Inkling2Config::NUM_LOCAL_VISITS] = {};
    __nv_fp8_e4m3* swa_verify_v[Inkling2Config::NUM_LOCAL_VISITS] = {};
    __nv_bfloat16* sconv_verify_k[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* sconv_verify_v[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* sconv_verify_attn[Inkling2Config::NUM_VISITS] = {};
    __nv_bfloat16* sconv_verify_mlp[Inkling2Config::NUM_VISITS] = {};
    __nv_fp8_e4m3** d_swa_ver_k_ptrs = nullptr;
    __nv_fp8_e4m3** d_swa_ver_v_ptrs = nullptr;
    __nv_bfloat16** d_sconv_ver_ptrs = nullptr; // [192] = k[48], v[48], attn[48], mlp[48]

    // Pinned host staging for prefill MoE routing
    int32_t* h_topk_ids = nullptr;
    float* h_topk_weights = nullptr;
    int32_t* h_tok_idx = nullptr;
    int32_t* h_src2dst = nullptr;
    float* h_gammas_sorted = nullptr;
};

struct Inkling2DebugCallback {
    // Called after a visit with (visit, phys_layer, d_attn_out_bf16, d_mlp_out_bf16, d_partial_fp32, T)
    std::function<void(int, int, const __nv_bfloat16*, const __nv_bfloat16*, const float*, int)> on_visit;
    std::function<void(const float*, int)> on_embed;
};

struct Inkling2ProfileStats {
    double embed_ms = 0.0;
    double attn_res_ctrl_ms = 0.0;
    double qkv_proj_ms = 0.0;
    double sconv_kv_ms = 0.0;
    double attn_prologue_rel_ms = 0.0;
    double attn_core_ms = 0.0;
    double wo_sconv_ms = 0.0;
    double mlp_res_ctrl_ms = 0.0;
    double moe_route_ms = 0.0;
    double moe_nvfp4_ms = 0.0;
    double moe_mxfp8_ms = 0.0;
    double mlp_sconv_fin_ms = 0.0;
    double final_unembed_ms = 0.0;
};

class Inkling2Model {
public:
    CudaContext ctx;
    Inkling2Weights weights;
    Inkling2StatePools pools;
    Inkling2Workspace ws;

    void init_context();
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
        const int32_t* d_positions,
        const int32_t* d_commit_lens,
        int B,
        int q_len,
        cudaStream_t stream);

    // Full 48-visit Prefill / Extend forward
    void forward_prefill(
        const int32_t* d_token_ids,
        const int32_t* d_positions,
        const int32_t* d_slot_mapping,   // [total_T] global paged KV slots
        const int32_t* d_block_tables,   // [B, max_blocks_per_seq]
        const int32_t* d_cu_seqlens,     // [B + 1]
        const int32_t* d_kv_lens,        // [B]
        const int32_t* d_state_slots,    // [B]
        int B,
        int total_T,
        int max_q_len,
        int max_blocks_per_seq,
        const int32_t* d_last_token_indices, // [B] (nullable)
        __nv_bfloat16* d_logits_out,         // [B, UNPADDED_VOCAB_SIZE] (nullable)
        float* d_logits_f32_out,             // optional FP32 logits (for Stage-1 parity)
        cudaStream_t stream,
        const Inkling2DebugCallback* dbg = nullptr,
        bool capture_aux_hidden = false,
        Inkling2ProfileStats* prof = nullptr);

    // Full 48-visit Decode / Verify forward (100% CUDA-graph compatible!)
    void forward_decode(
        const int32_t* d_token_ids,      // [B * q_len]
        const int32_t* d_positions,      // [B * q_len]
        const int32_t* d_slot_mapping,   // [B * q_len] global paged KV slots
        const int32_t* d_block_tables,   // [B, max_blocks_per_seq]
        const int32_t* d_seq_lens,       // [B] total length INCLUDING q_len
        const int32_t* d_state_slots,    // [B]
        int B,
        int q_len,
        int max_blocks_per_seq,
        int max_seq_len_hint,
        bool commit_inplace,
        __nv_bfloat16* d_logits_out,     // [B * q_len, UNPADDED_VOCAB_SIZE]
        cudaStream_t stream,
        Inkling2ProfileStats* prof = nullptr,
        bool capture_aux_hidden = false);

    void destroy();

private:
    void gemm_bf16_tn(
        const __nv_bfloat16* A, // [M, K]
        const __nv_bfloat16* B, // [N, K]
        __nv_bfloat16* C,       // [M, N]
        int M, int N, int K,
        cudaStream_t stream);

    void gemm_bf16_nn(
        const __nv_bfloat16* A, // [M, K]
        const __nv_bfloat16* B, // [K, N]
        __nv_bfloat16* C,       // [M, N]
        int M, int N, int K,
        cudaStream_t stream);

    void gemm_bf16_tn_f32(
        const __nv_bfloat16* A, // [M, K]
        const __nv_bfloat16* B, // [N, K]
        float* C,               // [M, N] FP32
        int M, int N, int K,
        cudaStream_t stream);

    void run_moe(int phys_layer, int T, bool force_decode_path, cudaStream_t stream, Inkling2ProfileStats* prof = nullptr);

    void run_visit(
        int visit,
        int phys_layer,
        int pass_idx,
        int num_blocks,
        float* const* cur_blocks,
        bool has_bank,
        bool is_prefill,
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
        bool commit_inplace,
        cudaStream_t stream,
        const Inkling2DebugCallback* dbg,
        Inkling2ProfileStats* prof = nullptr);
};

} // namespace amperegen
