#include "model/nemochonk_model.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace amperegen {

namespace {

inline size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

void bf16_gemm(
    cublasHandle_t cublas,
    const __nv_bfloat16* A_row, // [M, K]
    const __nv_bfloat16* B_row, // [N, K]
    __nv_bfloat16* C_row,       // [M, N]
    int M,
    int N,
    int K,
    bool accumulate = false
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16 && (K & 63) == 0) {
        cudaStream_t st = nullptr;
        CUBLAS_CHECK(cublasGetStream(cublas, &st));
        bf16_tc_gemm_tn_launch(A_row, B_row, C_row, nullptr, M, N, K, st, accumulate);
        return;
    }
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B_row, CUDA_R_16BF, K,
        A_row, CUDA_R_16BF, K,
        &beta,
        C_row, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

void NemoChonkModel::init_context() {
    ctx.init();
    bf16_gemm_ensure_scratch();
}

void NemoChonkModel::load_weights(const std::string& model_dir, bool load_mtp) {
    load_nemochonk_weights(model_dir, weights, load_mtp ? &mtp_weights : nullptr, ctx.stream);
}

void NemoChonkModel::init_workspace_and_pools(
    int max_prefill_chunk,
    int max_state_slots,
    int max_verify_bs,
    int max_block_size,
    size_t kv_pool_bytes
) {
    pools.destroy();
    ws.destroy();

    int max_tokens = std::max(max_prefill_chunk, max_verify_bs * max_block_size);
    int max_logits_rows = std::max(max_verify_bs * max_block_size, max_state_slots);
    ws.max_tokens = max_tokens;
    ws.max_logits_rows = max_logits_rows;
    ws.max_verify_bs = max_verify_bs;
    ws.max_block_size = max_block_size;

    // 1) Paged KV + Indexer K pool (8 trunk DSA layers + optional 1 MTP DSA layer)
    const int num_kv_layers = NemoChonkConfig::NUM_DSA_LAYERS + (mtp_weights.loaded ? 1 : 0);
    // Per block of 16 tokens per layer:
    //   K: 16 * 256 * 2 = 8192 B, V: 8192 B, idx_K: 16 * 128 * 1 = 2048 B, idx_scale: 16 * 4 = 64 B -> 18,496 B
    constexpr size_t BYTES_PER_BLOCK_PER_LAYER =
        (NemoChonkConfig::KV_BLOCK_SIZE * NemoChonkConfig::DSA_HEAD_DIM * sizeof(__nv_bfloat16) * 2) +
        (NemoChonkConfig::KV_BLOCK_SIZE * NemoChonkConfig::DSA_INDEX_HEAD_DIM * sizeof(__nv_fp8_e4m3)) +
        (NemoChonkConfig::KV_BLOCK_SIZE * sizeof(float));
    const size_t bytes_per_block = BYTES_PER_BLOCK_PER_LAYER * static_cast<size_t>(num_kv_layers);

    int num_kv_blocks = static_cast<int>(kv_pool_bytes / std::max<size_t>(bytes_per_block, 1));
    if (num_kv_blocks < 16) num_kv_blocks = 16;
    pools.num_kv_blocks = num_kv_blocks;

    size_t kv_arena_bytes = static_cast<size_t>(num_kv_blocks) * bytes_per_block + 16 * 1024 * 1024;
    pools.kv_arena.init(kv_arena_bytes);
    for (int i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
        pools.k_cache[i]     = pools.kv_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(num_kv_blocks) * 16 * 256);
        pools.v_cache[i]     = pools.kv_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(num_kv_blocks) * 16 * 256);
        pools.idx_k_cache[i] = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(static_cast<size_t>(num_kv_blocks) * 16 * 128);
        pools.idx_k_scale[i] = pools.kv_arena.alloc_typed<float>(static_cast<size_t>(num_kv_blocks) * 16);
    }
    if (mtp_weights.loaded) {
        pools.mtp_k_cache     = pools.kv_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(num_kv_blocks) * 16 * 256);
        pools.mtp_v_cache     = pools.kv_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(num_kv_blocks) * 16 * 256);
        pools.mtp_idx_k_cache = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(static_cast<size_t>(num_kv_blocks) * 16 * 128);
        pools.mtp_idx_k_scale = pools.kv_arena.alloc_typed<float>(static_cast<size_t>(num_kv_blocks) * 16);
    }

    // 2) Per-slot GDP recurrent states (32 layers) + MTP last_h pool
    pools.max_state_slots = max_state_slots;
    constexpr size_t SSM_PER_SLOT = static_cast<size_t>(NemoChonkConfig::GDP_HEADS) *
                                    NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                                    NemoChonkConfig::GDP_K_DIM_PER_HEAD; // 196,608 floats = 768 KiB
    constexpr size_t CONV_PER_SLOT = static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * 3; // 50,688 BF16 = 99 KiB
    size_t state_bytes =
        static_cast<size_t>(NemoChonkConfig::NUM_GDP_LAYERS) * static_cast<size_t>(max_state_slots) *
            (SSM_PER_SLOT * sizeof(float) + CONV_PER_SLOT * sizeof(__nv_bfloat16)) +
        static_cast<size_t>(max_state_slots) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) +
        4 * 1024 * 1024;
    pools.state_arena.init(state_bytes);
    for (int i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
        pools.gdp_ssm[i]  = pools.state_arena.alloc_typed<float>(static_cast<size_t>(max_state_slots) * SSM_PER_SLOT);
        pools.gdp_conv[i] = pools.state_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_state_slots) * CONV_PER_SLOT);
        CUDA_CHECK(cudaMemsetAsync(pools.gdp_ssm[i], 0, static_cast<size_t>(max_state_slots) * SSM_PER_SLOT * sizeof(float), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(pools.gdp_conv[i], 0, static_cast<size_t>(max_state_slots) * CONV_PER_SLOT * sizeof(__nv_bfloat16), ctx.stream));
    }
    pools.mtp_last_h_pool = pools.state_arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_state_slots) * NemoChonkConfig::HIDDEN_SIZE);
    CUDA_CHECK(cudaMemsetAsync(pools.mtp_last_h_pool, 0,
                               static_cast<size_t>(max_state_slots) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), ctx.stream));

    pools.d_gdp_conv_ptrs = pools.state_arena.alloc_typed<__nv_bfloat16*>(NemoChonkConfig::NUM_GDP_LAYERS);
    pools.d_gdp_ssm_ptrs  = pools.state_arena.alloc_typed<float*>(NemoChonkConfig::NUM_GDP_LAYERS);
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdp_conv_ptrs, pools.gdp_conv, sizeof(pools.gdp_conv), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdp_ssm_ptrs,  pools.gdp_ssm,  sizeof(pools.gdp_ssm),  cudaMemcpyHostToDevice, ctx.stream));

    // 3) Workspace arena
    ws.dequant_scratch_elems = 4096ULL * NemoChonkConfig::DENSE_INTER; // 50.3M BF16 = 96 MiB (exact 16 experts!)
    ws.dsa_score_cap_floats  = 16ULL * 1024 * 1024;                    // 64 MiB
    ws.dsa_splitk_max_tokens = std::max(64, max_verify_bs * max_block_size);

    size_t ws_bytes = 0;
    auto add_w = [&](size_t b) { ws_bytes += align_up(b, 256); };
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::WIDE_HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 5); // normed_a, shortcut, sub, extra, final_h
    add_w(static_cast<size_t>(max_logits_rows) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_logits_rows) * NemoChonkConfig::VOCAB_SIZE * sizeof(__nv_bfloat16));
    add_w(ws.dequant_scratch_elems * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_QKV_GATE_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_DECAY_BETA_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_CONV_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_OUT_DIM * sizeof(__nv_bfloat16) * 2);
    // GDP chunked-WY prefill scratch (chunk=16 tokens = 48 Householder steps)
    const int gdp_max_chunks = (max_tokens + 15) / 16 + max_verify_bs + 2;
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_K_DIM_PER_HEAD * sizeof(__nv_bfloat16));       // q_norm
    add_w(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_K_DIM_PER_HEAD * sizeof(__nv_bfloat16) * 2); // k_norm, w_buf
    add_w(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD * sizeof(__nv_bfloat16) * 2); // u_buf, v_new
    add_w(static_cast<size_t>(gdp_max_chunks) * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD * NemoChonkConfig::GDP_K_DIM_PER_HEAD * sizeof(__nv_bfloat16)); // h_chunks
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_HEADS * sizeof(float)); // g_cum
    add_w(static_cast<size_t>(max_verify_bs + 4) * sizeof(int32_t)); // cu_chunks
    // GDP verify intermediate states (32L * max_verify_bs * max_block_size)
    size_t ver_slots = static_cast<size_t>(max_verify_bs) * max_block_size;
    add_w(static_cast<size_t>(NemoChonkConfig::NUM_GDP_LAYERS) * ver_slots * (SSM_PER_SLOT * sizeof(float) + CONV_PER_SLOT * sizeof(__nv_bfloat16)));
    // DSA scratch + Split-K FlashDecoding scratch
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_QKV_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_Q_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_INDEX_Q_DIM * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * (NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS) * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * sizeof(int32_t));
    add_w(ws.dsa_score_cap_floats * sizeof(float));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_INDEX_TOPK * sizeof(int32_t));
    add_w(static_cast<size_t>(ws.dsa_splitk_max_tokens) * NemoChonkConfig::DSA_Q_HEADS * 8 * sizeof(float) * 2);
    add_w(static_cast<size_t>(ws.dsa_splitk_max_tokens) * NemoChonkConfig::DSA_Q_HEADS * 8 * NemoChonkConfig::DSA_HEAD_DIM * sizeof(float));
    // Dense FFN & MoE scratch (including grouped prefill/decode buffers)
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::DENSE_INTER * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::SHARED_INTER * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::NUM_EXPERTS * sizeof(float));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * (sizeof(int32_t) + sizeof(float)));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::LATENT_DIM * (sizeof(__nv_bfloat16) * 2 + sizeof(float)));
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * NemoChonkConfig::MOE_INTER * sizeof(__nv_bfloat16));
    add_w(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS + 1) * sizeof(int32_t) * 5);
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * sizeof(int32_t) * 3);
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16) * 2);
    add_w(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * 2 * sizeof(void*) * 3);
    // MTP scratch
    add_w(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 6);
    add_w(static_cast<size_t>(max_verify_bs) * (NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) + 3 * sizeof(int32_t)));
    ws_bytes += 32 * 1024 * 1024;

    ws.arena.init(ws_bytes);

    ws.streams        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::WIDE_HIDDEN_SIZE);
    ws.normed_a       = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.shortcut_in    = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.sub_out        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.extra_out      = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.final_h        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.gathered_h     = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_logits_rows) * NemoChonkConfig::HIDDEN_SIZE);
    ws.logits         = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_logits_rows) * NemoChonkConfig::VOCAB_SIZE);
    ws.dequant_scratch = ws.arena.alloc_typed<__nv_bfloat16>(ws.dequant_scratch_elems);

    ws.gdp_qkv_gate   = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_QKV_GATE_DIM);
    ws.gdp_decay_beta = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_DECAY_BETA_DIM);
    ws.gdp_conv_out   = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_CONV_DIM);
    ws.gdp_out        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_OUT_DIM);
    ws.gdp_normed     = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_OUT_DIM);
    ws.gdp_chunk_scratch.max_chunks = gdp_max_chunks;
    ws.gdp_chunk_scratch.q_norm    = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_K_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.k_norm    = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_K_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.w_buf     = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_K_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.u_buf     = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.v_new     = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * 3 * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.h_chunks  = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(gdp_max_chunks) * NemoChonkConfig::GDP_HEADS * NemoChonkConfig::GDP_V_DIM_PER_HEAD * NemoChonkConfig::GDP_K_DIM_PER_HEAD);
    ws.gdp_chunk_scratch.g_cum     = ws.arena.alloc_typed<float>(static_cast<size_t>(max_tokens) * NemoChonkConfig::GDP_HEADS);
    ws.gdp_chunk_scratch.cu_chunks = ws.arena.alloc_typed<int32_t>(max_verify_bs + 4);

    for (int i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
        ws.gdp_conv_inter[i] = ws.arena.alloc_typed<__nv_bfloat16>(ver_slots * CONV_PER_SLOT);
        ws.gdp_ssm_inter[i]  = ws.arena.alloc_typed<float>(ver_slots * SSM_PER_SLOT);
    }
    ws.d_gdp_conv_inter_ptrs = ws.arena.alloc_typed<__nv_bfloat16*>(NemoChonkConfig::NUM_GDP_LAYERS);
    ws.d_gdp_ssm_inter_ptrs  = ws.arena.alloc_typed<float*>(NemoChonkConfig::NUM_GDP_LAYERS);
    CUDA_CHECK(cudaMemcpyAsync(ws.d_gdp_conv_inter_ptrs, ws.gdp_conv_inter, sizeof(ws.gdp_conv_inter), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_gdp_ssm_inter_ptrs,  ws.gdp_ssm_inter,  sizeof(ws.gdp_ssm_inter),  cudaMemcpyHostToDevice, ctx.stream));

    ws.dsa_qkv           = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_QKV_DIM);
    ws.dsa_attn_out      = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_Q_DIM);
    ws.dsa_idx_qin       = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.dsa_idx_q         = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_INDEX_Q_DIM);
    ws.dsa_idx_kw        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * (NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS));
    ws.dsa_q_seq_ids     = ws.arena.alloc_typed<int32_t>(max_tokens);
    ws.dsa_score_scratch = ws.arena.alloc_typed<float>(ws.dsa_score_cap_floats);
    ws.dsa_topk_pos      = ws.arena.alloc_typed<int32_t>(static_cast<size_t>(max_tokens) * NemoChonkConfig::DSA_INDEX_TOPK);
    ws.dsa_splitk_m      = ws.arena.alloc_typed<float>(static_cast<size_t>(ws.dsa_splitk_max_tokens) * NemoChonkConfig::DSA_Q_HEADS * 8);
    ws.dsa_splitk_l      = ws.arena.alloc_typed<float>(static_cast<size_t>(ws.dsa_splitk_max_tokens) * NemoChonkConfig::DSA_Q_HEADS * 8);
    ws.dsa_splitk_acc    = ws.arena.alloc_typed<float>(static_cast<size_t>(ws.dsa_splitk_max_tokens) * NemoChonkConfig::DSA_Q_HEADS * 8 * NemoChonkConfig::DSA_HEAD_DIM);

    ws.dense_mid        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::DENSE_INTER);
    ws.sh_mid           = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::SHARED_INTER);
    ws.router_logits    = ws.arena.alloc_typed<float>(static_cast<size_t>(max_tokens) * NemoChonkConfig::NUM_EXPERTS);
    ws.topk_ids         = ws.arena.alloc_typed<int32_t>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K);
    ws.topk_weights     = ws.arena.alloc_typed<float>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K);
    ws.latent_in        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::LATENT_DIM);
    ws.moe_mid          = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * NemoChonkConfig::MOE_INTER);
    ws.latent_accum_f32 = ws.arena.alloc_typed<float>(static_cast<size_t>(max_tokens) * NemoChonkConfig::LATENT_DIM);
    ws.latent_out       = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::LATENT_DIM);

    ws.moe_scratch.expert_counts    = ws.arena.alloc_typed<int32_t>(NemoChonkConfig::NUM_EXPERTS);
    ws.moe_scratch.expert_offsets   = ws.arena.alloc_typed<int32_t>(NemoChonkConfig::NUM_EXPERTS + 1);
    ws.moe_scratch.expert_write_pos = ws.arena.alloc_typed<int32_t>(NemoChonkConfig::NUM_EXPERTS);
    ws.moe_scratch.active_experts   = ws.arena.alloc_typed<int32_t>(NemoChonkConfig::NUM_EXPERTS);
    ws.moe_scratch.num_active       = ws.arena.alloc_typed<int32_t>(1);
    ws.moe_scratch.sorted_tk        = ws.arena.alloc_typed<int32_t>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K);
    ws.moe_scratch.sorted_t         = ws.arena.alloc_typed<int32_t>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K);
    ws.moe_scratch.inv_perm         = ws.arena.alloc_typed<int32_t>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K);
    ws.moe_scratch.grouped_in       = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM);
    ws.moe_scratch.grouped_out      = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::TOP_K * NemoChonkConfig::LATENT_DIM);
    ws.moe_scratch.d_A_ptrs         = ws.arena.alloc_typed<const void*>(NemoChonkConfig::NUM_EXPERTS * 2);
    ws.moe_scratch.d_B_ptrs         = ws.arena.alloc_typed<const void*>(NemoChonkConfig::NUM_EXPERTS * 2);
    ws.moe_scratch.d_C_ptrs         = ws.arena.alloc_typed<void*>(NemoChonkConfig::NUM_EXPERTS * 2);
    CUDA_CHECK(cudaMallocHost(&ws.moe_scratch.h_expert_offsets, (NemoChonkConfig::NUM_EXPERTS + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&ws.moe_scratch.h_active_experts, NemoChonkConfig::NUM_EXPERTS * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&ws.moe_scratch.h_A_ptrs, NemoChonkConfig::NUM_EXPERTS * 2 * sizeof(void*)));
    CUDA_CHECK(cudaMallocHost(&ws.moe_scratch.h_B_ptrs, NemoChonkConfig::NUM_EXPERTS * 2 * sizeof(void*)));
    CUDA_CHECK(cudaMallocHost(&ws.moe_scratch.h_C_ptrs, NemoChonkConfig::NUM_EXPERTS * 2 * sizeof(void*)));

    ws.mtp_emb        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.mtp_norm_e_out = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.mtp_norm_h_out = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.mtp_cat        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE * 2);
    ws.mtp_res        = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_tokens) * NemoChonkConfig::HIDDEN_SIZE);
    ws.mtp_cur_h      = ws.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(max_verify_bs) * NemoChonkConfig::HIDDEN_SIZE);
    ws.mtp_step_tok   = ws.arena.alloc_typed<int32_t>(max_verify_bs);
    ws.mtp_step_pos   = ws.arena.alloc_typed<int32_t>(max_verify_bs);
    ws.mtp_step_slot  = ws.arena.alloc_typed<int32_t>(max_verify_bs);

    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    printf("[nemochonk] Pools ready: %d KV blocks (%d tokens, %.2f GiB KV), %d state slots (%.2f GiB GDP state), %.2f GiB workspace\n",
           pools.num_kv_blocks, pools.num_kv_blocks * NemoChonkConfig::KV_BLOCK_SIZE,
           static_cast<double>(kv_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
           max_state_slots,
           static_cast<double>(state_bytes) / (1024.0 * 1024.0 * 1024.0),
           static_cast<double>(ws_bytes) / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
}

void NemoChonkModel::reset_state_slot(int slot, cudaStream_t stream) {
    if (slot < 0 || slot >= pools.max_state_slots) return;
    constexpr size_t SSM_BYTES = static_cast<size_t>(NemoChonkConfig::GDP_HEADS) *
                                 NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                                 NemoChonkConfig::GDP_K_DIM_PER_HEAD * sizeof(float);
    constexpr size_t CONV_BYTES = static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * 3 * sizeof(__nv_bfloat16);
    for (int i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
        CUDA_CHECK(cudaMemsetAsync(pools.gdp_ssm[i] + static_cast<size_t>(slot) * (SSM_BYTES / sizeof(float)), 0, SSM_BYTES, stream));
        CUDA_CHECK(cudaMemsetAsync(pools.gdp_conv[i] + static_cast<size_t>(slot) * (CONV_BYTES / sizeof(__nv_bfloat16)), 0, CONV_BYTES, stream));
    }
    CUDA_CHECK(cudaMemsetAsync(pools.mtp_last_h_pool + static_cast<size_t>(slot) * NemoChonkConfig::HIDDEN_SIZE,
                               0, NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), stream));
}

void NemoChonkModel::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (dst_slot == src_slot) return;
    constexpr size_t SSM_ELEMS = static_cast<size_t>(NemoChonkConfig::GDP_HEADS) *
                                 NemoChonkConfig::GDP_V_DIM_PER_HEAD *
                                 NemoChonkConfig::GDP_K_DIM_PER_HEAD;
    constexpr size_t CONV_ELEMS = static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * 3;
    for (int i = 0; i < NemoChonkConfig::NUM_GDP_LAYERS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(
            pools.gdp_ssm[i] + static_cast<size_t>(dst_slot) * SSM_ELEMS,
            pools.gdp_ssm[i] + static_cast<size_t>(src_slot) * SSM_ELEMS,
            SSM_ELEMS * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            pools.gdp_conv[i] + static_cast<size_t>(dst_slot) * CONV_ELEMS,
            pools.gdp_conv[i] + static_cast<size_t>(src_slot) * CONV_ELEMS,
            CONV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        pools.mtp_last_h_pool + static_cast<size_t>(dst_slot) * NemoChonkConfig::HIDDEN_SIZE,
        pools.mtp_last_h_pool + static_cast<size_t>(src_slot) * NemoChonkConfig::HIDDEN_SIZE,
        NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
}

void NemoChonkModel::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    if (dst_block == src_block) return;
    constexpr size_t KV_ELEMS = NemoChonkConfig::KV_BLOCK_SIZE * NemoChonkConfig::DSA_HEAD_DIM;
    constexpr size_t IDX_ELEMS = NemoChonkConfig::KV_BLOCK_SIZE * NemoChonkConfig::DSA_INDEX_HEAD_DIM;
    for (int i = 0; i < NemoChonkConfig::NUM_DSA_LAYERS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(pools.k_cache[i] + static_cast<size_t>(dst_block) * KV_ELEMS,
                                   pools.k_cache[i] + static_cast<size_t>(src_block) * KV_ELEMS,
                                   KV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.v_cache[i] + static_cast<size_t>(dst_block) * KV_ELEMS,
                                   pools.v_cache[i] + static_cast<size_t>(src_block) * KV_ELEMS,
                                   KV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.idx_k_cache[i] + static_cast<size_t>(dst_block) * IDX_ELEMS,
                                   pools.idx_k_cache[i] + static_cast<size_t>(src_block) * IDX_ELEMS,
                                   IDX_ELEMS * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.idx_k_scale[i] + static_cast<size_t>(dst_block) * NemoChonkConfig::KV_BLOCK_SIZE,
                                   pools.idx_k_scale[i] + static_cast<size_t>(src_block) * NemoChonkConfig::KV_BLOCK_SIZE,
                                   NemoChonkConfig::KV_BLOCK_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (mtp_weights.loaded && pools.mtp_k_cache) {
        CUDA_CHECK(cudaMemcpyAsync(pools.mtp_k_cache + static_cast<size_t>(dst_block) * KV_ELEMS,
                                   pools.mtp_k_cache + static_cast<size_t>(src_block) * KV_ELEMS,
                                   KV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.mtp_v_cache + static_cast<size_t>(dst_block) * KV_ELEMS,
                                   pools.mtp_v_cache + static_cast<size_t>(src_block) * KV_ELEMS,
                                   KV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.mtp_idx_k_cache + static_cast<size_t>(dst_block) * IDX_ELEMS,
                                   pools.mtp_idx_k_cache + static_cast<size_t>(src_block) * IDX_ELEMS,
                                   IDX_ELEMS * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.mtp_idx_k_scale + static_cast<size_t>(dst_block) * NemoChonkConfig::KV_BLOCK_SIZE,
                                   pools.mtp_idx_k_scale + static_cast<size_t>(src_block) * NemoChonkConfig::KV_BLOCK_SIZE,
                                   NemoChonkConfig::KV_BLOCK_SIZE * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
}

void NemoChonkModel::commit_verify(
    const int32_t* d_state_slots,
    const int32_t* d_commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    nemochonk_gdp_commit_states_launch(
        pools.d_gdp_conv_ptrs, pools.d_gdp_ssm_ptrs,
        ws.d_gdp_conv_inter_ptrs, ws.d_gdp_ssm_inter_ptrs,
        d_state_slots, d_commit_lens, B, q_len, stream);
}

void NemoChonkModel::run_dsa_block(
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
    cudaStream_t stream
) {
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));
    nemochonk_linear_launch(ctx.cublas, x_in, blk.dsa_wqkv, ws.dsa_qkv,
                            ws.dequant_scratch, ws.dequant_scratch_elems, T, stream);
    bf16_gemm(ctx.cublas, x_in, blk.idx_wk_wproj, ws.dsa_idx_kw,
              T, NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS,
              NemoChonkConfig::HIDDEN_SIZE);
    nemochonk_dsa_kv_and_indexer_write_launch(
        ws.dsa_qkv, ws.dsa_idx_kw, blk.idx_k_norm_w, blk.idx_k_norm_b,
        k_cache, v_cache, idx_k_cache, idx_k_scale, d_slot_mapping, T, stream);

    const int32_t* topk_ptr = nullptr;
    if (max_seq_len_hint > NemoChonkConfig::DSA_INDEX_TOPK) {
        nemochonk_layernorm_launch(x_in, blk.idx_q_norm_w, blk.idx_q_norm_b, ws.dsa_idx_qin,
                                   T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::INDEXER_NORM_EPS, stream);
        nemochonk_linear_launch(ctx.cublas, ws.dsa_idx_qin, blk.idx_wq_b, ws.dsa_idx_q,
                                ws.dequant_scratch, ws.dequant_scratch_elems, T, stream);
        nemochonk_dsa_select_topk_launch(
            ws.dsa_idx_q, ws.dsa_idx_kw, idx_k_cache, idx_k_scale,
            d_block_tables, d_seq_lens, d_q_seq_ids, d_positions,
            ws.dsa_score_scratch, ws.dsa_score_cap_floats, ws.dsa_topk_pos,
            T, max_blocks_per_seq, max_seq_len_hint, stream);
        topk_ptr = ws.dsa_topk_pos;
    }

    nemochonk_dsa_mqa_attn_splitk_launch(
        ws.dsa_qkv, k_cache, v_cache, d_block_tables, d_q_seq_ids, d_positions,
        topk_ptr, ws.dsa_splitk_m, ws.dsa_splitk_l, ws.dsa_splitk_acc, ws.dsa_splitk_max_tokens,
        ws.dsa_attn_out, T, max_blocks_per_seq, stream);
    nemochonk_linear_launch(ctx.cublas, ws.dsa_attn_out, blk.dsa_wo, y_out,
                            ws.dequant_scratch, ws.dequant_scratch_elems, T, stream);
}

void NemoChonkModel::run_moe_ffn(
    const NemoChonkBlockWeights& blk,
    const __nv_bfloat16* ffn_in,
    const __nv_bfloat16* shortcut_in,
    __nv_bfloat16* routed_out,
    __nv_bfloat16* shared_out,
    int T,
    bool allow_host_sync,
    cudaStream_t stream
) {
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));
    // 1) Shared expert (post-attention ffn_in)
    nemochonk_linear_launch(ctx.cublas, ffn_in, blk.shared_w1, ws.sh_mid,
                            ws.dequant_scratch, ws.dequant_scratch_elems, T, stream);
    nemochonk_clamped_relu2_launch(ws.sh_mid, ws.sh_mid,
                                   static_cast<size_t>(T) * NemoChonkConfig::SHARED_INTER,
                                   NemoChonkConfig::CLAMP_RELU2_SCALE, stream);
    nemochonk_linear_launch(ctx.cublas, ws.sh_mid, blk.shared_w2, shared_out,
                            ws.dequant_scratch, ws.dequant_scratch_elems, T, stream);

    // 2) Shortcut Latent MXFP4 MoE (pre-attention shortcut_in)
    nemochonk_router_gemm_f32_launch(ctx.cublas, shortcut_in, blk.gate_weight, ws.router_logits,
                                     T, NemoChonkConfig::NUM_EXPERTS, NemoChonkConfig::HIDDEN_SIZE, stream);
    nemochonk_moe_route_topk10_launch(ws.router_logits, blk.router_biases, ws.topk_ids, ws.topk_weights, T, stream);
    bf16_gemm(ctx.cublas, shortcut_in, blk.latent_down_proj, ws.latent_in,
              T, NemoChonkConfig::LATENT_DIM, NemoChonkConfig::HIDDEN_SIZE);
    nemochonk_moe_mxfp4_grouped_launch(
        ctx.cublas, ws.latent_in, blk.moe_w1_mxfp4, blk.moe_w1_scale,
        blk.moe_w2_mxfp4, blk.moe_w2_scale, ws.topk_ids, ws.topk_weights,
        blk.latent_norm, ws.moe_mid, ws.latent_accum_f32,
        ws.dequant_scratch, ws.dequant_scratch_elems, ws.moe_scratch,
        ws.latent_out, T, allow_host_sync, stream);
    bf16_gemm(ctx.cublas, ws.latent_out, blk.latent_up_proj, routed_out,
              T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::LATENT_DIM);
}

void NemoChonkModel::forward_prefill(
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
    const int32_t* d_last_token_indices,
    __nv_bfloat16* d_logits_out,
    cudaStream_t stream
) {
    if (B <= 0 || total_T <= 0) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));

    nemochonk_build_q_seq_ids_prefill_launch(d_cu_seqlens, ws.dsa_q_seq_ids, B, stream);
    nemochonk_embed_init_streams_launch(d_token_ids, weights.embed_weight, ws.streams, total_T, stream);

    if (max_seq_len_hint <= 0) {
        max_seq_len_hint = max_blocks_per_seq * NemoChonkConfig::KV_BLOCK_SIZE;
    }

    for (const auto& blk : weights.blocks) {
        const auto& sp = blk.spec;
        if (sp.ffn == NemoChonkFfnType::MoE) {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.attn_conn.read_logit, blk.attn_norm, ws.normed_a,
                blk.shortcut_read_logit, blk.shortcut_pre_norm, ws.shortcut_in,
                total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
        } else {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.attn_conn.read_logit, blk.attn_norm, ws.normed_a,
                nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
        }

        if (sp.mixer == NemoChonkMixerType::GDP) {
            int gi = sp.gdp_idx;
            bf16_gemm(ctx.cublas, ws.normed_a, blk.gdp_wqkv_gate, ws.gdp_qkv_gate,
                      total_T, NemoChonkConfig::GDP_QKV_GATE_DIM, NemoChonkConfig::HIDDEN_SIZE);
            bf16_gemm(ctx.cublas, ws.normed_a, blk.gdp_w_decay_beta, ws.gdp_decay_beta,
                      total_T, NemoChonkConfig::GDP_DECAY_BETA_DIM, NemoChonkConfig::HIDDEN_SIZE);
            nemochonk_gdp_conv1d_prefill_launch(
                ws.gdp_qkv_gate, blk.gdp_conv_w, pools.gdp_conv[gi], d_state_slots, d_cu_seqlens, ws.gdp_conv_out, B, stream, max_q_len);
            nemochonk_gdp_recurrence_prefill_launch(
                ws.gdp_conv_out, ws.gdp_decay_beta, blk.gdp_A_log, blk.gdp_dt_bias,
                pools.gdp_ssm[gi], d_state_slots, d_cu_seqlens, ws.gdp_out, B, stream,
                &ws.gdp_chunk_scratch, max_q_len);
            nemochonk_gdp_mamba2_norm_launch(ws.gdp_out, ws.gdp_qkv_gate, blk.gdp_o_norm, ws.gdp_normed, total_T, stream);
            bf16_gemm(ctx.cublas, ws.gdp_normed, blk.gdp_wo, ws.sub_out,
                      total_T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::GDP_OUT_DIM);
        } else {
            int di = sp.dsa_idx;
            run_dsa_block(blk, pools.k_cache[di], pools.v_cache[di], pools.idx_k_cache[di], pools.idx_k_scale[di],
                          ws.normed_a, d_slot_mapping, d_block_tables, d_kv_lens, ws.dsa_q_seq_ids, d_positions,
                          ws.sub_out, total_T, max_blocks_per_seq, max_seq_len_hint, stream);
        }

        nemochonk_wide_write_launch(ws.streams, ws.sub_out, nullptr,
                                    blk.attn_conn.write_logit, blk.attn_conn.retention_logit,
                                    total_T, NemoChonkConfig::HIDDEN_SIZE, stream);

        if (sp.ffn != NemoChonkFfnType::None) {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.ffn_conn.read_logit, blk.ffn_norm, ws.normed_a,
                nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            if (sp.ffn == NemoChonkFfnType::Dense) {
                nemochonk_linear_launch(ctx.cublas, ws.normed_a, blk.dense_w1, ws.dense_mid,
                                        ws.dequant_scratch, ws.dequant_scratch_elems, total_T, stream);
                nemochonk_clamped_relu2_launch(ws.dense_mid, ws.dense_mid,
                                               static_cast<size_t>(total_T) * NemoChonkConfig::DENSE_INTER,
                                               NemoChonkConfig::CLAMP_RELU2_SCALE, stream);
                nemochonk_linear_launch(ctx.cublas, ws.dense_mid, blk.dense_w2, ws.sub_out,
                                        ws.dequant_scratch, ws.dequant_scratch_elems, total_T, stream);
                nemochonk_wide_write_launch(ws.streams, ws.sub_out, nullptr,
                                            blk.ffn_conn.write_logit, blk.ffn_conn.retention_logit,
                                            total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            } else {
                run_moe_ffn(blk, ws.normed_a, ws.shortcut_in, ws.sub_out, ws.extra_out, total_T, /*allow_host_sync=*/true, stream);
                nemochonk_wide_write_launch(ws.streams, ws.sub_out, ws.extra_out,
                                            blk.ffn_conn.write_logit, blk.ffn_conn.retention_logit,
                                            total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            }
        }
    }

    // Final wide residual readout + RMSNorm -> ws.final_h [total_T, 3072]
    nemochonk_wide_read_norm_launch(
        ws.streams, weights.readout_logit, weights.final_norm, ws.final_h,
        nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);

    if (d_logits_out != nullptr) {
        if (d_last_token_indices != nullptr) {
            nemochonk_gather_rows_bf16_launch(
                ws.final_h, d_last_token_indices, ws.gathered_h, B, NemoChonkConfig::HIDDEN_SIZE, stream);
            bf16_gemm(ctx.cublas, ws.gathered_h, weights.lm_head, d_logits_out,
                      B, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::HIDDEN_SIZE);
        } else {
            bf16_gemm(ctx.cublas, ws.final_h, weights.lm_head, d_logits_out,
                      total_T, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::HIDDEN_SIZE);
        }
    }
}

void NemoChonkModel::forward_decode(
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
    cudaStream_t stream
) {
    int total_T = B * q_len;
    if (total_T <= 0) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));

    nemochonk_build_q_seq_ids_decode_launch(ws.dsa_q_seq_ids, B, q_len, stream);
    nemochonk_embed_init_streams_launch(d_token_ids, weights.embed_weight, ws.streams, total_T, stream);

    for (const auto& blk : weights.blocks) {
        const auto& sp = blk.spec;
        if (sp.ffn == NemoChonkFfnType::MoE) {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.attn_conn.read_logit, blk.attn_norm, ws.normed_a,
                blk.shortcut_read_logit, blk.shortcut_pre_norm, ws.shortcut_in,
                total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
        } else {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.attn_conn.read_logit, blk.attn_norm, ws.normed_a,
                nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
        }

        if (sp.mixer == NemoChonkMixerType::GDP) {
            int gi = sp.gdp_idx;
            bf16_gemm(ctx.cublas, ws.normed_a, blk.gdp_wqkv_gate, ws.gdp_qkv_gate,
                      total_T, NemoChonkConfig::GDP_QKV_GATE_DIM, NemoChonkConfig::HIDDEN_SIZE);
            bf16_gemm(ctx.cublas, ws.normed_a, blk.gdp_w_decay_beta, ws.gdp_decay_beta,
                      total_T, NemoChonkConfig::GDP_DECAY_BETA_DIM, NemoChonkConfig::HIDDEN_SIZE);
            nemochonk_gdp_conv1d_decode_verify_launch(
                ws.gdp_qkv_gate, blk.gdp_conv_w, pools.gdp_conv[gi],
                commit_inplace ? nullptr : ws.gdp_conv_inter[gi],
                d_state_slots, ws.gdp_conv_out, B, q_len, commit_inplace, stream);
            nemochonk_gdp_recurrence_decode_verify_launch(
                ws.gdp_conv_out, ws.gdp_decay_beta, blk.gdp_A_log, blk.gdp_dt_bias,
                pools.gdp_ssm[gi], commit_inplace ? nullptr : ws.gdp_ssm_inter[gi],
                d_state_slots, ws.gdp_out, B, q_len, commit_inplace, stream);
            nemochonk_gdp_mamba2_norm_launch(ws.gdp_out, ws.gdp_qkv_gate, blk.gdp_o_norm, ws.gdp_normed, total_T, stream);
            bf16_gemm(ctx.cublas, ws.gdp_normed, blk.gdp_wo, ws.sub_out,
                      total_T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::GDP_OUT_DIM);
        } else {
            int di = sp.dsa_idx;
            run_dsa_block(blk, pools.k_cache[di], pools.v_cache[di], pools.idx_k_cache[di], pools.idx_k_scale[di],
                          ws.normed_a, d_slot_mapping, d_block_tables, d_seq_lens, ws.dsa_q_seq_ids, d_positions,
                          ws.sub_out, total_T, max_blocks_per_seq, max_seq_len_hint, stream);
        }

        nemochonk_wide_write_launch(ws.streams, ws.sub_out, nullptr,
                                    blk.attn_conn.write_logit, blk.attn_conn.retention_logit,
                                    total_T, NemoChonkConfig::HIDDEN_SIZE, stream);

        if (sp.ffn != NemoChonkFfnType::None) {
            nemochonk_wide_read_norm_launch(
                ws.streams, blk.ffn_conn.read_logit, blk.ffn_norm, ws.normed_a,
                nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            if (sp.ffn == NemoChonkFfnType::Dense) {
                nemochonk_linear_launch(ctx.cublas, ws.normed_a, blk.dense_w1, ws.dense_mid,
                                        ws.dequant_scratch, ws.dequant_scratch_elems, total_T, stream);
                nemochonk_clamped_relu2_launch(ws.dense_mid, ws.dense_mid,
                                               static_cast<size_t>(total_T) * NemoChonkConfig::DENSE_INTER,
                                               NemoChonkConfig::CLAMP_RELU2_SCALE, stream);
                nemochonk_linear_launch(ctx.cublas, ws.dense_mid, blk.dense_w2, ws.sub_out,
                                        ws.dequant_scratch, ws.dequant_scratch_elems, total_T, stream);
                nemochonk_wide_write_launch(ws.streams, ws.sub_out, nullptr,
                                            blk.ffn_conn.write_logit, blk.ffn_conn.retention_logit,
                                            total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            } else {
                run_moe_ffn(blk, ws.normed_a, ws.shortcut_in, ws.sub_out, ws.extra_out, total_T, /*allow_host_sync=*/false, stream);
                nemochonk_wide_write_launch(ws.streams, ws.sub_out, ws.extra_out,
                                            blk.ffn_conn.write_logit, blk.ffn_conn.retention_logit,
                                            total_T, NemoChonkConfig::HIDDEN_SIZE, stream);
            }
        }
    }

    nemochonk_wide_read_norm_launch(
        ws.streams, weights.readout_logit, weights.final_norm, ws.final_h,
        nullptr, nullptr, nullptr, total_T, NemoChonkConfig::HIDDEN_SIZE, stream);

    if (d_logits_out != nullptr) {
        bf16_gemm(ctx.cublas, ws.final_h, weights.lm_head, d_logits_out,
                  total_T, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::HIDDEN_SIZE);
    }
}

void NemoChonkModel::mtp_materialize_prefill(
    const int32_t* d_next_token_ids,
    const __nv_bfloat16* d_target_h,
    const int32_t* d_positions,
    const int32_t* d_slot_mapping,
    int32_t state_slot,
    int T,
    int kv_T,
    cudaStream_t stream
) {
    if (!mtp_weights.loaded || T <= 0) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));

    // Save last target hidden state for the first draft step
    CUDA_CHECK(cudaMemcpyAsync(
        pools.mtp_last_h_pool + static_cast<size_t>(state_slot) * NemoChonkConfig::HIDDEN_SIZE,
        d_target_h + static_cast<size_t>(T - 1) * NemoChonkConfig::HIDDEN_SIZE,
        NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

    if (kv_T <= 0) return;

    // Populate 1-layer MTP DSA KV + indexer K cache for positions [0..T-2] using (tok[t+1], h[t])
    nemochonk_embed_single_launch(d_next_token_ids, weights.embed_weight, ws.mtp_emb, kv_T, stream);
    nemochonk_rmsnorm_launch(ws.mtp_emb, nullptr, mtp_weights.norm_e, ws.mtp_norm_e_out,
                             kv_T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
    nemochonk_rmsnorm_launch(d_target_h, nullptr, mtp_weights.norm_h, ws.mtp_norm_h_out,
                             kv_T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
    nemochonk_concat2_bf16_launch(ws.mtp_norm_e_out, ws.mtp_norm_h_out, ws.mtp_cat, kv_T, NemoChonkConfig::HIDDEN_SIZE, stream);
    nemochonk_linear_launch(ctx.cublas, ws.mtp_cat, mtp_weights.mtp_linear, ws.mtp_res,
                            ws.dequant_scratch, ws.dequant_scratch_elems, kv_T, stream);
    nemochonk_rmsnorm_launch(ws.mtp_res, nullptr, mtp_weights.block.attn_norm, ws.normed_a,
                             kv_T, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);

    nemochonk_linear_launch(ctx.cublas, ws.normed_a, mtp_weights.block.dsa_wqkv, ws.dsa_qkv,
                            ws.dequant_scratch, ws.dequant_scratch_elems, kv_T, stream);
    bf16_gemm(ctx.cublas, ws.normed_a, mtp_weights.block.idx_wk_wproj, ws.dsa_idx_kw,
              kv_T, NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS,
              NemoChonkConfig::HIDDEN_SIZE);
    nemochonk_dsa_kv_and_indexer_write_launch(
        ws.dsa_qkv, ws.dsa_idx_kw, mtp_weights.block.idx_k_norm_w, mtp_weights.block.idx_k_norm_b,
        pools.mtp_k_cache, pools.mtp_v_cache, pools.mtp_idx_k_cache, pools.mtp_idx_k_scale,
        d_slot_mapping, kv_T, stream);
    (void)d_positions;
}

void NemoChonkModel::mtp_propose_candidates(
    const int32_t* d_anchor_tokens,
    const int32_t* d_prefix_lens,
    const int32_t* d_state_slots,
    const int32_t* d_block_tables,
    int32_t* d_candidates_out,
    int B,
    int block_size,
    int max_blocks_per_seq,
    int max_seq_len_hint,
    cudaStream_t stream
) {
    if (!mtp_weights.loaded || B <= 0 || block_size <= 1) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));

    nemochonk_mtp_gather_slot_h_launch(
        pools.mtp_last_h_pool, d_state_slots, ws.mtp_cur_h, B, NemoChonkConfig::HIDDEN_SIZE, stream);
    nemochonk_mtp_init_step0_launch(
        d_anchor_tokens, d_prefix_lens, d_block_tables, d_candidates_out,
        ws.mtp_step_tok, ws.mtp_step_pos, ws.mtp_step_slot, B, block_size, max_blocks_per_seq, stream);
    nemochonk_build_q_seq_ids_decode_launch(ws.dsa_q_seq_ids, B, 1, stream);

    const auto& blk = mtp_weights.block;
    for (int d = 1; d < block_size; ++d) {
        // 1) Embed current token + norm_e/norm_h + concat -> mtp_linear -> ws.mtp_res [B, 3072]
        nemochonk_embed_single_launch(ws.mtp_step_tok, weights.embed_weight, ws.mtp_emb, B, stream);
        nemochonk_rmsnorm_launch(ws.mtp_emb, nullptr, mtp_weights.norm_e, ws.mtp_norm_e_out,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
        nemochonk_rmsnorm_launch(ws.mtp_cur_h, nullptr, mtp_weights.norm_h, ws.mtp_norm_h_out,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
        nemochonk_concat2_bf16_launch(ws.mtp_norm_e_out, ws.mtp_norm_h_out, ws.mtp_cat, B, NemoChonkConfig::HIDDEN_SIZE, stream);
        nemochonk_linear_launch(ctx.cublas, ws.mtp_cat, mtp_weights.mtp_linear, ws.mtp_res,
                                ws.dequant_scratch, ws.dequant_scratch_elems, B, stream);

        // 2) Pre-attention RMSNorm + shortcut MoE pre-norm (reads pre-attention residual!)
        nemochonk_rmsnorm_launch(ws.mtp_res, nullptr, blk.attn_norm, ws.normed_a,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
        nemochonk_rmsnorm_launch(ws.mtp_res, nullptr, blk.shortcut_pre_norm, ws.shortcut_in,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);

        // 3) Single-layer DSA attention
        run_dsa_block(blk, pools.mtp_k_cache, pools.mtp_v_cache, pools.mtp_idx_k_cache, pools.mtp_idx_k_scale,
                      ws.normed_a, ws.mtp_step_slot, d_block_tables, nullptr, ws.dsa_q_seq_ids, ws.mtp_step_pos,
                      ws.sub_out, B, max_blocks_per_seq, max_seq_len_hint + d, stream);

        // 4) Post-attention residual add + RMSNorm -> ffn_in
        nemochonk_rmsnorm_launch(ws.sub_out, ws.mtp_res, blk.ffn_norm, ws.normed_a,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);

        // 5) Shortcut Latent MXFP4 MoE + residual add + mtp final_norm -> ws.mtp_cur_h
        run_moe_ffn(blk, ws.normed_a, ws.shortcut_in, ws.sub_out, ws.extra_out, B, /*allow_host_sync=*/false, stream);
        // Add shared_out into sub_out, then residual add into mtp_res + mtp_norm -> mtp_cur_h
        // Use nemochonk_rmsnorm_launch after accumulating routed + shared into mtp_res:
        launch_bf16_add_inplace(ws.sub_out, ws.extra_out, static_cast<size_t>(B) * NemoChonkConfig::HIDDEN_SIZE, stream);
        nemochonk_rmsnorm_launch(ws.sub_out, ws.mtp_res, mtp_weights.final_norm, ws.mtp_cur_h,
                                 B, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);

        // 6) Shared target lm_head -> greedy argmax -> next draft token!
        bf16_gemm(ctx.cublas, ws.mtp_cur_h, weights.lm_head, ws.logits,
                  B, NemoChonkConfig::VOCAB_SIZE, NemoChonkConfig::HIDDEN_SIZE);
        launch_argmax(ws.logits, ws.mtp_step_tok, B, NemoChonkConfig::VOCAB_SIZE, stream);
        nemochonk_mtp_advance_step_launch(
            ws.mtp_step_tok, d_prefix_lens, d_block_tables, d_candidates_out,
            ws.mtp_step_tok, ws.mtp_step_pos, ws.mtp_step_slot, B, block_size, d, max_blocks_per_seq, stream);
    }
}

void NemoChonkModel::mtp_commit_verify(
    const int32_t* d_candidates,
    const __nv_bfloat16* d_target_h,
    const int32_t* d_prefix_lens,
    const int32_t* d_commit_lens,
    const int32_t* d_state_slots,
    const int32_t* d_block_tables,
    int B,
    int block_size,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (!mtp_weights.loaded || B <= 0) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));

    // Save the last accepted target hidden state for next step's MTP drafting
    nemochonk_mtp_save_verified_h_launch(
        d_target_h, d_commit_lens, d_state_slots, pools.mtp_last_h_pool,
        B, block_size, NemoChonkConfig::HIDDEN_SIZE, stream);

    // Refresh MTP DSA KV cache for the accepted positions [0..commit_len-2] (where qi=0..block_size-2 has next token at qi+1)
    int total_T = B * block_size;
    nemochonk_mtp_build_commit_slots_launch(
        d_prefix_lens, d_commit_lens, d_block_tables, ws.dsa_q_seq_ids, B, block_size, max_blocks_per_seq, stream);

    // Shifted token lookup: at index (b*block_size + qi), use d_candidates[b*block_size + min(qi+1, block_size-1)]
    // Note: slots with qi >= commit_len - 1 have slot_mapping == -1 and are skipped by kv_write!
    nemochonk_embed_single_launch(d_candidates + 1, weights.embed_weight, ws.mtp_emb, total_T - 1, stream);
    nemochonk_rmsnorm_launch(ws.mtp_emb, nullptr, mtp_weights.norm_e, ws.mtp_norm_e_out,
                             total_T - 1, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
    nemochonk_rmsnorm_launch(d_target_h, nullptr, mtp_weights.norm_h, ws.mtp_norm_h_out,
                             total_T - 1, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
    nemochonk_concat2_bf16_launch(ws.mtp_norm_e_out, ws.mtp_norm_h_out, ws.mtp_cat, total_T - 1, NemoChonkConfig::HIDDEN_SIZE, stream);
    nemochonk_linear_launch(ctx.cublas, ws.mtp_cat, mtp_weights.mtp_linear, ws.mtp_res,
                            ws.dequant_scratch, ws.dequant_scratch_elems, total_T - 1, stream);
    nemochonk_rmsnorm_launch(ws.mtp_res, nullptr, mtp_weights.block.attn_norm, ws.normed_a,
                             total_T - 1, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::RMS_EPS, stream);
    nemochonk_linear_launch(ctx.cublas, ws.normed_a, mtp_weights.block.dsa_wqkv, ws.dsa_qkv,
                            ws.dequant_scratch, ws.dequant_scratch_elems, total_T - 1, stream);
    bf16_gemm(ctx.cublas, ws.normed_a, mtp_weights.block.idx_wk_wproj, ws.dsa_idx_kw,
              total_T - 1, NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS,
              NemoChonkConfig::HIDDEN_SIZE);
    nemochonk_dsa_kv_and_indexer_write_launch(
        ws.dsa_qkv, ws.dsa_idx_kw, mtp_weights.block.idx_k_norm_w, mtp_weights.block.idx_k_norm_b,
        pools.mtp_k_cache, pools.mtp_v_cache, pools.mtp_idx_k_cache, pools.mtp_idx_k_scale,
        ws.dsa_q_seq_ids, total_T - 1, stream);
}

void NemoChonkModel::destroy() {
    ws.destroy();
    pools.destroy();
    mtp_weights.destroy();
    weights.destroy();
    ctx.destroy();
}

} // namespace amperegen
