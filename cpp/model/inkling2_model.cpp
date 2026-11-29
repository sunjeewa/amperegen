#include "model/inkling2_model.hpp"
#include "kernels/bf16_gemm.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace amperegen {

void Inkling2Model::init_context() {
    ctx.init();
    bf16_gemm_ensure_scratch();
}

void Inkling2Model::init_workspace_and_pools(
    int max_prefill_chunk,
    int max_state_slots,
    int max_verify_bs,
    int max_block_size,
    size_t kv_pool_bytes
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int Q_DIM = Inkling2Config::Q_DIM;
    constexpr int KV_DIM = Inkling2Config::KV_DIM;
    constexpr int R_DIM = Inkling2Config::R_DIM;
    constexpr int INTER = Inkling2Config::MOE_INTER;
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE;

    ws.max_tokens = max_prefill_chunk;
    ws.max_logits_rows = std::max(max_verify_bs * max_block_size, max_verify_bs);
    int max_verify_tokens = std::max(16, max_verify_bs * max_block_size);
    ws.max_verify_tokens = max_verify_tokens;
    // rel_bias is [T, 24, 1024] BF16 = 48 KB/token -> cap at max_prefill_chunk (for 4096 = 192 MB, for 8192 = 384 MB)
    ws.rel_bias_max_tokens = max_prefill_chunk;

    size_t ws_bytes = 0;
    ws_bytes += (size_t)max_prefill_chunk * H * 4 * 14; // partial, 4 blocks, prelude_partial, 2 bank, 3 attn_res_tmp, 3 loop_msg_tmp
    ws_bytes += (size_t)3 * max_prefill_chunk * (2 * H) * 2; // ctrl_cat
    ws_bytes += (size_t)3 * max_prefill_chunk * Inkling2Config::GATE_RANK * 2; // ctrl_rank
    ws_bytes += (size_t)3 * max_prefill_chunk * H * 2; // attn_in
    ws_bytes += (size_t)max_prefill_chunk * Inkling2Config::QKV_PACKED_DIM * 2; // qkv_packed
    ws_bytes += (size_t)max_prefill_chunk * KV_DIM * 2 * 6; // k_raw, v_raw, k_conv, v_conv, k_ready, v_ready
    ws_bytes += (size_t)max_prefill_chunk * 32 * 2 * 2; // k_dyn_w, v_dyn_w
    ws_bytes += (size_t)max_prefill_chunk * Q_DIM * 2 * 2; // q_ready, attn_o
    ws_bytes += (size_t)max_prefill_chunk * R_DIM * 2; // r_ready
    ws_bytes += (size_t)ws.rel_bias_max_tokens * Inkling2Config::NUM_Q_HEADS * Inkling2Config::REL_EXTENT * 2; // rel_bias
    ws_bytes += (size_t)max_prefill_chunk * H * 2 * 6; // attn_proj, attn_out, mlp_in, mlp_raw, mlp_out, final_hidden
    ws_bytes += (size_t)max_prefill_chunk * Inkling2Config::MTP_NUM_TARGETS * H * 2; // aux_hidden
    ws_bytes += (size_t)max_verify_tokens * 24 * 32 * 128 * 4; // fa_splitk_out
    ws_bytes += (size_t)max_verify_tokens * 24 * 32 * 2 * 4;   // fa_splitk_lse
    ws_bytes += (size_t)max_prefill_chunk * Inkling2Config::NUM_EXPERTS * 4; // router_logits
    ws_bytes += (size_t)max_prefill_chunk * 8 * (4 + 4); // topk_ids, topk_weights
    ws_bytes += (size_t)max_prefill_chunk * 8 * INTER * 2; // moe_mid
    ws_bytes += (size_t)max_verify_tokens * 8 * H * 4; // moe_partial_f32
    ws_bytes += (size_t)max_prefill_chunk * 8 * H * 2 * 3; // moe_x_sorted, moe_gu_buf, moe_out_sorted
    ws_bytes += (size_t)H * H * 2; // moe_w_dequant (10.6 MB)
    ws_bytes += (size_t)max_prefill_chunk * 8 * (4 + 4 + 4); // moe_tok_idx, moe_src2dst, moe_gammas_sorted
    ws_bytes += (size_t)ws.max_logits_rows * H * 2; // gathered_h
    ws_bytes += (size_t)ws.max_logits_rows * V_UNPAD * (4 + 2); // logits_f32, logits
    // Speculative verify non-destructive staging buffers (40 local SWA + 48x4 sconv)
    ws_bytes += (size_t)Inkling2Config::NUM_LOCAL_VISITS * 2 * max_verify_tokens * KV_DIM;
    ws_bytes += (size_t)Inkling2Config::NUM_VISITS * max_verify_tokens * (2 * KV_DIM + 2 * H) * 2;
    ws_bytes += 96ULL * 1024 * 1024;

    ws.arena.init(ws_bytes);
    ws.partial = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * H);
    for (int i = 0; i < 4; ++i) ws.blocks_buf[i] = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * H);
    ws.prelude_partial = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * H);
    for (int i = 0; i < 2; ++i) ws.bank_buf[i] = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * H);
    ws.attn_res_tmp = ws.arena.alloc_typed<float>((size_t)3 * max_prefill_chunk * H);
    ws.loop_msg_tmp = ws.arena.alloc_typed<float>((size_t)3 * max_prefill_chunk * H);

    ws.ctrl_cat = ws.arena.alloc_typed<__nv_bfloat16>((size_t)3 * max_prefill_chunk * (2 * H));
    ws.ctrl_rank = ws.arena.alloc_typed<__nv_bfloat16>((size_t)3 * max_prefill_chunk * Inkling2Config::GATE_RANK);
    ws.attn_in = ws.arena.alloc_typed<__nv_bfloat16>((size_t)3 * max_prefill_chunk * H);
    ws.qkv_packed = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Inkling2Config::QKV_PACKED_DIM);
    ws.k_raw = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.v_raw = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.k_dyn_w = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 32);
    ws.v_dyn_w = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 32);
    ws.k_conv = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.v_conv = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.q_ready = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Q_DIM);
    ws.k_ready = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.v_ready = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * KV_DIM);
    ws.r_ready = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * R_DIM);
    ws.rel_bias = ws.arena.alloc_typed<__nv_bfloat16>(
        (size_t)ws.rel_bias_max_tokens * Inkling2Config::NUM_Q_HEADS * Inkling2Config::REL_EXTENT);
    ws.attn_o = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Q_DIM);
    ws.attn_proj = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.attn_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);

    ws.fa_splitk_out = ws.arena.alloc_typed<float>((size_t)max_verify_tokens * 24 * 32 * 128);
    ws.fa_splitk_lse = ws.arena.alloc_typed<float>((size_t)max_verify_tokens * 24 * 32 * 2);

    ws.mlp_in = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.router_logits = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Inkling2Config::NUM_EXPERTS);
    ws.topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * 8);
    ws.topk_weights = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * 8);
    ws.moe_mid = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 8 * INTER);
    ws.moe_partial_f32 = ws.arena.alloc_typed<float>((size_t)max_verify_tokens * 8 * H);
    ws.moe_x_sorted = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 8 * H);
    ws.moe_gu_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 8 * H);
    ws.moe_out_sorted = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 8 * H);
    ws.moe_w_dequant = ws.arena.alloc_typed<__nv_bfloat16>((size_t)H * H);
    ws.moe_tok_idx = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * 8);
    ws.moe_src2dst = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * 8);
    ws.moe_gammas_sorted = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * 8);
    ws.moe_grp_buf = ws.arena.alloc_typed<int32_t>((size_t)max_verify_tokens * 8 * 6);

    ws.mlp_raw = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.mlp_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.final_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.aux_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Inkling2Config::MTP_NUM_TARGETS * H);
    ws.gathered_h = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * H);
    ws.logits_f32 = ws.arena.alloc_typed<float>((size_t)ws.max_logits_rows * V_UNPAD);
    ws.logits = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * V_UNPAD);

    for (int l = 0; l < Inkling2Config::NUM_LOCAL_VISITS; ++l) {
        ws.swa_verify_k[l] = ws.arena.alloc_typed<__nv_fp8_e4m3>((size_t)max_verify_tokens * KV_DIM);
        ws.swa_verify_v[l] = ws.arena.alloc_typed<__nv_fp8_e4m3>((size_t)max_verify_tokens * KV_DIM);
    }
    for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
        ws.sconv_verify_k[v] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_verify_tokens * KV_DIM);
        ws.sconv_verify_v[v] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_verify_tokens * KV_DIM);
        ws.sconv_verify_attn[v] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_verify_tokens * H);
        ws.sconv_verify_mlp[v] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_verify_tokens * H);
    }
    ws.d_swa_ver_k_ptrs = ws.arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_LOCAL_VISITS);
    ws.d_swa_ver_v_ptrs = ws.arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_LOCAL_VISITS);
    ws.d_sconv_ver_ptrs = ws.arena.alloc_typed<__nv_bfloat16*>(Inkling2Config::NUM_VISITS * 4);
    CUDA_CHECK(cudaMemcpyAsync(ws.d_swa_ver_k_ptrs, ws.swa_verify_k, sizeof(ws.swa_verify_k), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_swa_ver_v_ptrs, ws.swa_verify_v, sizeof(ws.swa_verify_v), cudaMemcpyHostToDevice, ctx.stream));
    {
        __nv_bfloat16* h_ver[Inkling2Config::NUM_VISITS * 4];
        for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
            h_ver[0 * Inkling2Config::NUM_VISITS + v] = ws.sconv_verify_k[v];
            h_ver[1 * Inkling2Config::NUM_VISITS + v] = ws.sconv_verify_v[v];
            h_ver[2 * Inkling2Config::NUM_VISITS + v] = ws.sconv_verify_attn[v];
            h_ver[3 * Inkling2Config::NUM_VISITS + v] = ws.sconv_verify_mlp[v];
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_sconv_ver_ptrs, h_ver, sizeof(h_ver), cudaMemcpyHostToDevice, ctx.stream));
    }

    // Pinned host staging for prefill MoE routing
    size_t max_pairs = (size_t)max_prefill_chunk * 8;
    CUDA_CHECK(cudaHostAlloc(&ws.h_topk_ids, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ws.h_topk_weights, max_pairs * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ws.h_tok_idx, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ws.h_src2dst, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ws.h_gammas_sorted, max_pairs * sizeof(float), cudaHostAllocDefault));

    // 2) Global Paged FP8 KV Cache Pool (8 global visits: 256 KB per 16-tok block!)
    size_t bytes_per_block_all = (size_t)Inkling2Config::NUM_GLOBAL_VISITS * 2 *
                                 Inkling2Config::KV_BLOCK_SIZE * KV_DIM;
    pools.num_kv_blocks = std::max(1, (int)(kv_pool_bytes / bytes_per_block_all));
    size_t per_layer_kv_elems = (size_t)pools.num_kv_blocks * Inkling2Config::KV_BLOCK_SIZE * KV_DIM;
    pools.kv_arena.init((size_t)pools.num_kv_blocks * bytes_per_block_all + 16ULL * 1024 * 1024);
    for (int g = 0; g < Inkling2Config::NUM_GLOBAL_VISITS; ++g) {
        pools.global_k_cache[g] = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(per_layer_kv_elems);
        pools.global_v_cache[g] = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(per_layer_kv_elems);
    }
    pools.d_global_k_ptrs = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_GLOBAL_VISITS);
    pools.d_global_v_ptrs = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_GLOBAL_VISITS);
    CUDA_CHECK(cudaMemcpyAsync(pools.d_global_k_ptrs, pools.global_k_cache,
                               sizeof(pools.global_k_cache), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_global_v_ptrs, pools.global_v_cache,
                               sizeof(pools.global_v_cache), cudaMemcpyHostToDevice, ctx.stream));

    // 3) Per-slot SWA-1024 FP8 Ring Buffers (40 local visits) + Sconv State Pool (48 visits x 4)
    pools.max_state_slots = max_state_slots;
    size_t swa_elems_per_visit = (size_t)max_state_slots * Inkling2Config::SWA_WINDOW * KV_DIM;
    size_t sconv_kv_per_visit = (size_t)max_state_slots * 3 * KV_DIM;
    size_t sconv_h_per_visit = (size_t)max_state_slots * 3 * H;

    size_t state_bytes = 0;
    state_bytes += (size_t)Inkling2Config::NUM_LOCAL_VISITS * 2 * swa_elems_per_visit; // FP8 K+V
    state_bytes += (size_t)Inkling2Config::NUM_VISITS * 2 * sconv_kv_per_visit * 2;    // BF16 k/v sconv
    state_bytes += (size_t)Inkling2Config::NUM_VISITS * 2 * sconv_h_per_visit * 2;     // BF16 attn/mlp sconv
    state_bytes += 32ULL * 1024 * 1024;
    pools.state_arena.init(state_bytes);

    for (int l = 0; l < Inkling2Config::NUM_LOCAL_VISITS; ++l) {
        pools.swa_k_cache[l] = pools.state_arena.alloc_typed<__nv_fp8_e4m3>(swa_elems_per_visit);
        pools.swa_v_cache[l] = pools.state_arena.alloc_typed<__nv_fp8_e4m3>(swa_elems_per_visit);
    }
    for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
        pools.k_sconv_state[v] = pools.state_arena.alloc_typed<__nv_bfloat16>(sconv_kv_per_visit);
        pools.v_sconv_state[v] = pools.state_arena.alloc_typed<__nv_bfloat16>(sconv_kv_per_visit);
        pools.attn_sconv_state[v] = pools.state_arena.alloc_typed<__nv_bfloat16>(sconv_h_per_visit);
        pools.mlp_sconv_state[v] = pools.state_arena.alloc_typed<__nv_bfloat16>(sconv_h_per_visit);
    }
    CUDA_CHECK(cudaMemsetAsync(pools.state_arena.base(), 0, pools.state_arena.used(), ctx.stream));

    pools.d_swa_k_ptrs = pools.state_arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_LOCAL_VISITS);
    pools.d_swa_v_ptrs = pools.state_arena.alloc_typed<__nv_fp8_e4m3*>(Inkling2Config::NUM_LOCAL_VISITS);
    pools.d_sconv_state_ptrs = pools.state_arena.alloc_typed<__nv_bfloat16*>(Inkling2Config::NUM_VISITS * 4);
    CUDA_CHECK(cudaMemcpyAsync(pools.d_swa_k_ptrs, pools.swa_k_cache, sizeof(pools.swa_k_cache), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_swa_v_ptrs, pools.swa_v_cache, sizeof(pools.swa_v_cache), cudaMemcpyHostToDevice, ctx.stream));
    {
        __nv_bfloat16* h_st[Inkling2Config::NUM_VISITS * 4];
        for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
            h_st[0 * Inkling2Config::NUM_VISITS + v] = pools.k_sconv_state[v];
            h_st[1 * Inkling2Config::NUM_VISITS + v] = pools.v_sconv_state[v];
            h_st[2 * Inkling2Config::NUM_VISITS + v] = pools.attn_sconv_state[v];
            h_st[3 * Inkling2Config::NUM_VISITS + v] = pools.mlp_sconv_state[v];
        }
        CUDA_CHECK(cudaMemcpyAsync(pools.d_sconv_state_ptrs, h_st, sizeof(h_st), cudaMemcpyHostToDevice, ctx.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    fprintf(stderr,
            "[inkling2] Pools ready: global KV=%d blocks (%d tokens, %.2f GB) | SWA+sconv=%d slots (%.2f GB) | ws=%.2f GB\n",
            pools.num_kv_blocks, pools.num_kv_blocks * Inkling2Config::KV_BLOCK_SIZE,
            (double)pools.kv_arena.used() / 1e9,
            max_state_slots, (double)pools.state_arena.used() / 1e9,
            (double)ws.arena.used() / 1e9);
}

void Inkling2Model::reset_state_slot(int slot, cudaStream_t stream) {
    if (slot < 0 || slot >= pools.max_state_slots) return;
    constexpr size_t kv_bytes = (size_t)3 * Inkling2Config::KV_DIM * 2;
    constexpr size_t h_bytes = (size_t)3 * Inkling2Config::HIDDEN_SIZE * 2;
    for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
        CUDA_CHECK(cudaMemsetAsync(pools.k_sconv_state[v] + (size_t)slot * 3 * Inkling2Config::KV_DIM, 0, kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(pools.v_sconv_state[v] + (size_t)slot * 3 * Inkling2Config::KV_DIM, 0, kv_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(pools.attn_sconv_state[v] + (size_t)slot * 3 * Inkling2Config::HIDDEN_SIZE, 0, h_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(pools.mlp_sconv_state[v] + (size_t)slot * 3 * Inkling2Config::HIDDEN_SIZE, 0, h_bytes, stream));
    }
}

void Inkling2Model::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (dst_slot == src_slot) return;
    constexpr size_t swa_bytes = (size_t)Inkling2Config::SWA_WINDOW * Inkling2Config::KV_DIM;
    for (int l = 0; l < Inkling2Config::NUM_LOCAL_VISITS; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(
            pools.swa_k_cache[l] + (size_t)dst_slot * swa_bytes,
            pools.swa_k_cache[l] + (size_t)src_slot * swa_bytes,
            swa_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            pools.swa_v_cache[l] + (size_t)dst_slot * swa_bytes,
            pools.swa_v_cache[l] + (size_t)src_slot * swa_bytes,
            swa_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    constexpr size_t kv_elems = 3 * Inkling2Config::KV_DIM;
    constexpr size_t h_elems = 3 * Inkling2Config::HIDDEN_SIZE;
    for (int v = 0; v < Inkling2Config::NUM_VISITS; ++v) {
        CUDA_CHECK(cudaMemcpyAsync(pools.k_sconv_state[v] + (size_t)dst_slot * kv_elems,
                                   pools.k_sconv_state[v] + (size_t)src_slot * kv_elems,
                                   kv_elems * 2, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.v_sconv_state[v] + (size_t)dst_slot * kv_elems,
                                   pools.v_sconv_state[v] + (size_t)src_slot * kv_elems,
                                   kv_elems * 2, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.attn_sconv_state[v] + (size_t)dst_slot * h_elems,
                                   pools.attn_sconv_state[v] + (size_t)src_slot * h_elems,
                                   h_elems * 2, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pools.mlp_sconv_state[v] + (size_t)dst_slot * h_elems,
                                   pools.mlp_sconv_state[v] + (size_t)src_slot * h_elems,
                                   h_elems * 2, cudaMemcpyDeviceToDevice, stream));
    }
}

void Inkling2Model::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    inkling2_copy_kv_block_launch(pools.d_global_k_ptrs, pools.d_global_v_ptrs, dst_block, src_block, stream);
}

void Inkling2Model::commit_verify(
    const int32_t* d_state_slots,
    const int32_t* d_positions,
    const int32_t* d_commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    inkling2_commit_verify_sconv_launch(
        pools.d_sconv_state_ptrs, ws.d_sconv_ver_ptrs,
        d_state_slots, d_positions, d_commit_lens, B, q_len, stream);
    inkling2_commit_verify_swa_launch(
        pools.d_swa_k_ptrs, pools.d_swa_v_ptrs,
        ws.d_swa_ver_k_ptrs, ws.d_swa_ver_v_ptrs,
        d_state_slots, d_positions, d_commit_lens, B, q_len, stream);
}

void Inkling2Model::gemm_bf16_tn(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(A, B, C, nullptr, M, N, K, stream);
        return;
    }
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Inkling2Model::gemm_bf16_nn(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Inkling2Model::gemm_bf16_tn_f32(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(A, B, nullptr, C, M, N, K, stream);
        return;
    }
    CUBLAS_CHECK(cublasSetStream(ctx.cublas, stream));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Inkling2Model::run_moe(int phys_layer, int T, bool force_decode_path, cudaStream_t stream, Inkling2ProfileStats* prof) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int E = Inkling2Config::NUM_EXPERTS;
    constexpr int I = Inkling2Config::MOE_INTER;
    const auto& lw = weights.layers[phys_layer];

    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    if (prof) {
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventCreate(&ev2));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
    }

    // 1) Router logits [T, 128] FP32 (single-launch Warp-K BF16 TC GEMM for T <= 16) + top-8 selection
    gemm_bf16_tn_f32(ws.mlp_in, lw.gate_weight, ws.router_logits, T, E, H, stream);
    inkling2_moe_route_topk8_launch(ws.router_logits, lw.gate_bias, ws.topk_ids, ws.topk_weights, T, stream);
    if (prof) CUDA_CHECK(cudaEventRecord(ev1, stream));

    // 2) Low-M / Decode path (100% CUDA-graph compatible, zero host sync!)
    if (force_decode_path || T <= 16) {
        if (lw.is_nvfp4) {
            inkling2_moe_nvfp4_decode_launch(
                ws.mlp_in, ws.topk_ids, ws.topk_weights,
                lw.w13_nvfp4, lw.w13_nvfp4_scale, lw.w13_nvfp4_outer,
                lw.w2_nvfp4, lw.w2_nvfp4_scale, lw.w2_nvfp4_outer,
                ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf, ws.mlp_raw, T, stream);
        } else {
            inkling2_moe_mxfp8_decode_launch(
                ws.mlp_in, ws.topk_ids, ws.topk_weights,
                lw.w13_mxfp8, lw.w13_mxfp8_scale,
                lw.w2_mxfp8, lw.w2_mxfp8_scale,
                ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf, ws.mlp_raw, T, stream);
        }
        if (prof) {
            CUDA_CHECK(cudaEventRecord(ev2, stream));
            CUDA_CHECK(cudaEventSynchronize(ev2));
            float t_route = 0.0f, t_exp = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&t_route, ev0, ev1));
            CUDA_CHECK(cudaEventElapsedTime(&t_exp, ev1, ev2));
            prof->moe_route_ms += t_route;
            if (lw.is_nvfp4) prof->moe_nvfp4_ms += t_exp;
            else prof->moe_mxfp8_ms += t_exp;
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        }
        return;
    }

    // 3) High-M Prefill Grouped Tensor Core MoE (cuBLASLt BF16 per active expert)
    int total_pairs = T * Inkling2Config::TOP_K;
    CUDA_CHECK(cudaMemcpyAsync(ws.h_topk_ids, ws.topk_ids, (size_t)total_pairs * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.h_topk_weights, ws.topk_weights, (size_t)total_pairs * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int counts[E] = {};
    for (int i = 0; i < total_pairs; ++i) counts[ws.h_topk_ids[i]]++;
    int offsets[E + 1];
    offsets[0] = 0;
    for (int e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];
    int cursor[E];
    std::memcpy(cursor, offsets, sizeof(cursor));
    for (int i = 0; i < total_pairs; ++i) {
        int e = ws.h_topk_ids[i];
        int dst = cursor[e]++;
        ws.h_tok_idx[dst] = i >> 3; // token index
        ws.h_src2dst[i] = dst;
        ws.h_gammas_sorted[dst] = ws.h_topk_weights[i];
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.moe_tok_idx, ws.h_tok_idx, (size_t)total_pairs * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.moe_src2dst, ws.h_src2dst, (size_t)total_pairs * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.moe_gammas_sorted, ws.h_gammas_sorted, (size_t)total_pairs * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    inkling2_moe_gather_rows_launch(ws.mlp_in, ws.moe_tok_idx, ws.moe_x_sorted, total_pairs, H, stream);

    for (int e = 0; e < E; ++e) {
        int cnt = counts[e];
        if (cnt == 0) continue;
        int off = offsets[e];
        const __nv_bfloat16* x_e = ws.moe_x_sorted + (size_t)off * H;
        __nv_bfloat16* gu_e = ws.moe_gu_buf + (size_t)off * (2 * I);
        __nv_bfloat16* mid_e = ws.moe_mid + (size_t)off * I;
        __nv_bfloat16* out_e = ws.moe_out_sorted + (size_t)off * H;

        // Dequant W13[e] -> ws.moe_w_dequant [2304, 2304] BF16
        if (lw.is_nvfp4) {
            inkling2_dequant_nvfp4_expert_launch(
                lw.w13_nvfp4 + (size_t)e * (2 * I) * (H / 2),
                lw.w13_nvfp4_scale + (size_t)e * (2 * I) * (H / 16),
                lw.h_w13_nvfp4_outer[e], ws.moe_w_dequant, 2 * I, H, stream);
        } else {
            inkling2_dequant_mxfp8_expert_launch(
                lw.w13_mxfp8 + (size_t)e * (2 * I) * H,
                lw.w13_mxfp8_scale + (size_t)e * (2 * I) * (H / 32),
                ws.moe_w_dequant, 2 * I, H, stream);
        }
        gemm_bf16_tn(x_e, ws.moe_w_dequant, gu_e, cnt, 2 * I, H, stream);
        inkling2_moe_swiglu_launch(gu_e, ws.moe_gammas_sorted + off, mid_e, cnt, stream);

        // Dequant W2[e] -> ws.moe_w_dequant [2304, 1152] BF16
        if (lw.is_nvfp4) {
            inkling2_dequant_nvfp4_expert_launch(
                lw.w2_nvfp4 + (size_t)e * H * (I / 2),
                lw.w2_nvfp4_scale + (size_t)e * H * (I / 16),
                lw.h_w2_nvfp4_outer[e], ws.moe_w_dequant, H, I, stream);
        } else {
            inkling2_dequant_mxfp8_expert_launch(
                lw.w2_mxfp8 + (size_t)e * H * I,
                lw.w2_mxfp8_scale + (size_t)e * H * (I / 32),
                ws.moe_w_dequant, H, I, stream);
        }
        gemm_bf16_tn(mid_e, ws.moe_w_dequant, out_e, cnt, H, I, stream);
    }

    inkling2_moe_scatter_reduce_launch(ws.moe_out_sorted, ws.moe_src2dst, ws.mlp_raw, T, stream);
    if (prof) {
        CUDA_CHECK(cudaEventRecord(ev2, stream));
        CUDA_CHECK(cudaEventSynchronize(ev2));
        float t_route = 0.0f, t_exp = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t_route, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&t_exp, ev1, ev2));
        prof->moe_route_ms += t_route;
        if (lw.is_nvfp4) prof->moe_nvfp4_ms += t_exp;
        else prof->moe_mxfp8_ms += t_exp;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    }
}

void Inkling2Model::run_visit(
    int visit,
    int phys_layer,
    int /*pass_idx*/,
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
    Inkling2ProfileStats* prof
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int R = Inkling2Config::GATE_RANK;
    const auto& lw = weights.layers[phys_layer];
    const bool is_local = lw.is_local;
    const bool is_boundary = Inkling2Config::is_block_boundary(phys_layer);

    cudaEvent_t pe[10] = {};
    if (prof) {
        for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaEventCreate(&pe[i]));
        CUDA_CHECK(cudaEventRecord(pe[0], stream));
    }

    // ------------------------------------------------------------------------
    // 1) Attention input: AttnRes -> optional cross-pass controller -> RMSNorm
    // ------------------------------------------------------------------------
    bool shared_qkv_input = (is_local && !has_bank);
    const __nv_bfloat16* q_in = ws.attn_in;
    const __nv_bfloat16* k_in = shared_qkv_input ? ws.attn_in : (ws.attn_in + (size_t)total_T * H);
    const __nv_bfloat16* v_in = shared_qkv_input ? ws.attn_in : (ws.attn_in + (size_t)2 * total_T * H);

    const float* ar_srcs[5];
    for (int i = 0; i < num_blocks; ++i) ar_srcs[i] = cur_blocks[i];
    ar_srcs[num_blocks] = ws.partial;
    int M_attn = num_blocks + 1;

    if (!has_bank) {
        if (num_blocks == 0) {
            // Layer 0: no AttnRes, direct RMSNorm(partial)
            inkling2_rms_norm_f32_to_bf16_launch(ws.partial, lw.attn_norm, ws.attn_in, total_T, H, stream);
        } else if (is_local) {
            const __nv_bfloat16* nw[1] = {lw.attn_norm};
            inkling2_attn_res_launch(
                ar_srcs, M_attn, nullptr, nullptr,
                weights.attn_res_attn_q[phys_layer - 1], 1,
                nullptr, nw, ws.attn_in, total_T, stream);
        } else {
            const __nv_bfloat16* nw[3] = {lw.q_input_norm, lw.k_input_norm, lw.v_input_norm};
            inkling2_attn_res_launch(
                ar_srcs, M_attn, nullptr, nullptr,
                weights.attn_res_attn_q[phys_layer - 1], 3,
                nullptr, nw, ws.attn_in, total_T, stream);
        }
    } else {
        // Cross-pass loop (pass 1 & 2, layers 6..17):
        // Fused AttnRes(dest) + AttnRes(bank) + CtrlNormConcat -> 1 launch instead of 3!
        int nq = is_local ? 1 : 3;
        int ci = phys_layer - Inkling2Config::CORE_START;
        int dest_stride = is_local ? 0 : (total_T * H);
        inkling2_attn_res_bank_ctrl_concat_launch(
            ar_srcs, M_attn, nullptr, nullptr,
            weights.attn_res_attn_q[phys_layer - 1], nq,
            ws.bank_buf[0], ws.bank_buf[1],
            weights.loop_queries + ((size_t)ci * 4 + 0) * H, 3,
            ws.attn_res_tmp, ws.loop_msg_tmp, ws.ctrl_cat,
            total_T, stream);
        if (total_T <= 16) {
            bf16_tc_gemm_tn_launch(
                ws.ctrl_cat, lw.ctrl_down, ws.ctrl_rank, nullptr,
                total_T, R, 2 * H, stream, false, 0.0f, 3);
        } else {
            for (int m = 0; m < 3; ++m) {
                gemm_bf16_tn(
                    ws.ctrl_cat + (size_t)m * total_T * (2 * H),
                    lw.ctrl_down + (size_t)m * R * (2 * H),
                    ws.ctrl_rank + (size_t)m * total_T * R,
                    total_T, R, 2 * H, stream);
            }
        }
        const __nv_bfloat16* nw[3] = {
            is_local ? lw.attn_norm : lw.q_input_norm,
            is_local ? lw.attn_norm : lw.k_input_norm,
            is_local ? lw.attn_norm : lw.v_input_norm,
        };
        inkling2_ctrl_mix_norm_launch(
            ws.ctrl_rank, lw.ctrl_gain, lw.ctrl_forget,
            ws.attn_res_tmp, dest_stride, ws.loop_msg_tmp,
            nw, ws.attn_in, 3, total_T, stream);
    }

    // ------------------------------------------------------------------------
    // 2) Q, R, Gate, Sink, K, V Projections
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[1], stream));
    int qrgs_stride = 0;
    const __nv_bfloat16* k_raw_ptr = nullptr;
    const __nv_bfloat16* v_raw_ptr = nullptr;
    int kv_raw_stride = 0;

    if (shared_qkv_input) {
        qrgs_stride = Inkling2Config::QKV_PACKED_DIM;
        gemm_bf16_tn(q_in, lw.w_qkv_packed, ws.qkv_packed, total_T, Inkling2Config::QKV_PACKED_DIM, H, stream);
        k_raw_ptr = ws.qkv_packed + Inkling2Config::OFF_K;
        v_raw_ptr = ws.qkv_packed + Inkling2Config::OFF_V;
        kv_raw_stride = Inkling2Config::QKV_PACKED_DIM;
    } else {
        qrgs_stride = Inkling2Config::QRGS_DIM;
        if (total_T <= 16) {
            bf16_tc_gemm_qkv3_launch(
                q_in, k_in, v_in, lw.w_qkv_packed,
                ws.qkv_packed, ws.k_raw, ws.v_raw,
                total_T, Inkling2Config::QRGS_DIM, Inkling2Config::KV_DIM, Inkling2Config::KV_DIM, H, stream);
        } else {
            gemm_bf16_tn(q_in, lw.w_qkv_packed, ws.qkv_packed, total_T, Inkling2Config::QRGS_DIM, H, stream);
            gemm_bf16_tn(k_in, lw.w_qkv_packed + (size_t)Inkling2Config::OFF_K * H, ws.k_raw, total_T, Inkling2Config::KV_DIM, H, stream);
            gemm_bf16_tn(v_in, lw.w_qkv_packed + (size_t)Inkling2Config::OFF_V * H, ws.v_raw, total_T, Inkling2Config::KV_DIM, H, stream);
        }
        k_raw_ptr = ws.k_raw;
        v_raw_ptr = ws.v_raw;
        kv_raw_stride = Inkling2Config::KV_DIM;
    }

    const __nv_bfloat16* q_raw = ws.qkv_packed + Inkling2Config::OFF_Q;
    const __nv_bfloat16* r_raw = ws.qkv_packed + Inkling2Config::OFF_R;
    const __nv_bfloat16* gate_raw = ws.qkv_packed + Inkling2Config::OFF_GATE;
    const __nv_bfloat16* sink_raw = ws.qkv_packed + Inkling2Config::OFF_SINK;

    // ------------------------------------------------------------------------
    // 3) K/V Sconv (static for local, dynamic for global)
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[2], stream));
    if (is_local) {
        if (is_prefill) {
            inkling2_sconv_static_prefill_launch(
                k_raw_ptr, kv_raw_stride, lw.k_sconv_w, pools.k_sconv_state[visit],
                d_state_slots, d_cu_seqlens, d_positions, ws.k_conv, B, total_T, Inkling2Config::KV_DIM, stream);
            inkling2_sconv_static_prefill_launch(
                v_raw_ptr, kv_raw_stride, lw.v_sconv_w, pools.v_sconv_state[visit],
                d_state_slots, d_cu_seqlens, d_positions, ws.v_conv, B, total_T, Inkling2Config::KV_DIM, stream);
        } else {
            inkling2_sconv_kv_static_decode_launch(
                k_raw_ptr, v_raw_ptr, kv_raw_stride,
                lw.k_sconv_w, lw.v_sconv_w,
                pools.k_sconv_state[visit], pools.v_sconv_state[visit],
                d_state_slots, d_positions, ws.k_conv, ws.v_conv,
                B, max_q_len, commit_inplace, stream,
                commit_inplace ? nullptr : ws.sconv_verify_k[visit],
                commit_inplace ? nullptr : ws.sconv_verify_v[visit]);
        }
    } else {
        gemm_bf16_tn(k_in, lw.k_sconv_wproj, ws.k_dyn_w, total_T, 32, H, stream);
        gemm_bf16_tn(v_in, lw.v_sconv_wproj, ws.v_dyn_w, total_T, 32, H, stream);
        if (is_prefill) {
            inkling2_sconv_dynamic_prefill_launch(
                k_raw_ptr, kv_raw_stride, ws.k_dyn_w, lw.k_sconv_static_w, pools.k_sconv_state[visit],
                d_state_slots, d_cu_seqlens, d_positions, ws.k_conv, B, total_T, stream);
            inkling2_sconv_dynamic_prefill_launch(
                v_raw_ptr, kv_raw_stride, ws.v_dyn_w, lw.v_sconv_static_w, pools.v_sconv_state[visit],
                d_state_slots, d_cu_seqlens, d_positions, ws.v_conv, B, total_T, stream);
        } else {
            inkling2_sconv_kv_dynamic_decode_launch(
                k_raw_ptr, v_raw_ptr, kv_raw_stride,
                ws.k_dyn_w, ws.v_dyn_w,
                lw.k_sconv_static_w, lw.v_sconv_static_w,
                pools.k_sconv_state[visit], pools.v_sconv_state[visit],
                d_state_slots, d_positions, ws.k_conv, ws.v_conv,
                B, max_q_len, commit_inplace, stream,
                commit_inplace ? nullptr : ws.sconv_verify_k[visit],
                commit_inplace ? nullptr : ws.sconv_verify_v[visit]);
        }
    }

    // ------------------------------------------------------------------------
    // 4) Attention Prologue (L2Clip, tau, V-RMSNorm, KV cache write) + RelBias
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[3], stream));
    const int local_idx = Inkling2Config::visit_to_local_idx(visit);
    const int global_idx = Inkling2Config::visit_to_global_idx(visit);

    __nv_fp8_e4m3* kc = is_local ? pools.swa_k_cache[local_idx] : pools.global_k_cache[global_idx];
    __nv_fp8_e4m3* vc = is_local ? pools.swa_v_cache[local_idx] : pools.global_v_cache[global_idx];

    // Local verify (!commit_inplace): write K/V into ws.swa_verify_k/v (never overwrite ring before attn!)
    const bool local_verify_stage = (is_local && !is_prefill && !commit_inplace);
    // Local prefill: write K/V to ws.k_ready/ws.v_ready first, commit to SWA ring AFTER attention!
    const bool write_cache_in_prologue = !(is_local && is_prefill) && !local_verify_stage;
    inkling2_attn_prologue_launch(
        q_raw, qrgs_stride,
        ws.k_conv, ws.v_conv,
        r_raw, qrgs_stride,
        lw.q_l2_scale, lw.rel_l2_scale,
        d_positions, !is_local,
        ws.q_ready,
        (is_local && is_prefill) ? ws.k_ready : nullptr,
        (is_local && is_prefill) ? ws.v_ready : nullptr,
        ws.r_ready,
        write_cache_in_prologue ? kc : nullptr,
        write_cache_in_prologue ? vc : nullptr,
        is_local ? nullptr : d_slot_mapping,
        nullptr,
        is_local ? d_state_slots : nullptr,
        B,
        is_prefill ? 0 : max_q_len,
        total_T,
        stream,
        local_verify_stage ? ws.swa_verify_k[local_idx] : nullptr,
        local_verify_stage ? ws.swa_verify_v[local_idx] : nullptr);

    // RelLogitsProj: [total_T * 24, 16] @ [16, 1024] -> [total_T * 24, 1024]
    bf16_tc_rel_proj_launch(ws.r_ready, lw.rel_proj, ws.rel_bias,
                            total_T * Inkling2Config::NUM_Q_HEADS, stream);

    // ------------------------------------------------------------------------
    // 5) Attention (Prefill or Decode) with fused Gate + Sink -> wo_ud -> attn_sconv
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[4], stream));
    if (is_prefill) {
        inkling2_attn_prefill_launch(
            ws.q_ready, ws.rel_bias, gate_raw, qrgs_stride, sink_raw, qrgs_stride,
            kc, vc,
            is_local ? ws.k_ready : nullptr,
            is_local ? ws.v_ready : nullptr,
            d_block_tables, d_state_slots, d_cu_seqlens, d_kv_lens,
            ws.attn_o, B, max_q_len, max_blocks_per_seq, is_local, stream);
        if (is_local) {
            inkling2_swa_ring_commit_prefill_launch(
                ws.k_ready, ws.v_ready, kc, vc, d_state_slots, d_cu_seqlens, d_positions, B, stream);
        }
    } else {
        inkling2_attn_decode_launch(
            ws.q_ready, ws.rel_bias, gate_raw, qrgs_stride, sink_raw, qrgs_stride,
            kc, vc,
            d_block_tables, d_state_slots, d_kv_lens,
            ws.fa_splitk_out, ws.fa_splitk_lse,
            ws.attn_o, B, max_q_len, max_blocks_per_seq, max_seq_len_hint, is_local, stream,
            local_verify_stage ? ws.swa_verify_k[local_idx] : nullptr,
            local_verify_stage ? ws.swa_verify_v[local_idx] : nullptr);
    }

    if (prof) CUDA_CHECK(cudaEventRecord(pe[5], stream));
    gemm_bf16_tn(ws.attn_o, lw.w_o, ws.attn_proj, total_T, H, Inkling2Config::Q_DIM, stream);
    if (is_prefill) {
        inkling2_sconv_static_prefill_launch(
            ws.attn_proj, H, lw.attn_sconv_w, pools.attn_sconv_state[visit],
            d_state_slots, d_cu_seqlens, d_positions, ws.attn_out, B, total_T, H, stream);
    } else {
        inkling2_sconv_static_decode_launch(
            ws.attn_proj, H, lw.attn_sconv_w, pools.attn_sconv_state[visit],
            d_state_slots, d_positions, ws.attn_out, B, max_q_len, H, commit_inplace, stream,
            commit_inplace ? nullptr : ws.sconv_verify_attn[visit]);
    }

    // ------------------------------------------------------------------------
    // 6) MLP input: AttnRes -> optional cross-pass controller -> mlp_norm
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[6], stream));
    const float* mlp_srcs[5];
    int M_mlp = 0;
    const __nv_bfloat16* addend_ptr = nullptr;
    const __nv_bfloat16* replace_ptr = nullptr;
    if (is_boundary) {
        for (int i = 0; i < num_blocks; ++i) mlp_srcs[i] = cur_blocks[i];
        mlp_srcs[num_blocks] = ws.partial;
        mlp_srcs[num_blocks + 1] = nullptr; // replaced by ws.attn_out BF16!
        M_mlp = num_blocks + 2;
        replace_ptr = ws.attn_out;
    } else {
        for (int i = 0; i < num_blocks; ++i) mlp_srcs[i] = cur_blocks[i];
        mlp_srcs[num_blocks] = ws.partial; // + ws.attn_out BF16!
        M_mlp = num_blocks + 1;
        addend_ptr = ws.attn_out;
    }

    if (!has_bank) {
        const __nv_bfloat16* nw[1] = {lw.mlp_norm};
        inkling2_attn_res_launch(
            mlp_srcs, M_mlp, addend_ptr, replace_ptr,
            weights.attn_res_mlp_q[phys_layer], 1,
            nullptr, nw, ws.mlp_in, total_T, stream);
    } else {
        int ci = phys_layer - Inkling2Config::CORE_START;
        inkling2_attn_res_bank_ctrl_concat_launch(
            mlp_srcs, M_mlp, addend_ptr, replace_ptr,
            weights.attn_res_mlp_q[phys_layer], 1,
            ws.bank_buf[0], ws.bank_buf[1],
            weights.loop_queries + ((size_t)ci * 4 + 3) * H, 1,
            ws.attn_res_tmp, ws.loop_msg_tmp, ws.ctrl_cat,
            total_T, stream);
        gemm_bf16_tn(
            ws.ctrl_cat,
            lw.ctrl_down + (size_t)3 * R * (2 * H),
            ws.ctrl_rank,
            total_T, R, 2 * H, stream);
        const __nv_bfloat16* nw[1] = {lw.mlp_norm};
        inkling2_ctrl_mix_norm_launch(
            ws.ctrl_rank,
            lw.ctrl_gain + (size_t)3 * H * R,
            lw.ctrl_forget + (size_t)3 * H * R,
            ws.attn_res_tmp, 0, ws.loop_msg_tmp,
            nw, ws.mlp_in, 1, total_T, stream);
    }

    // ------------------------------------------------------------------------
    // 7) Sparse MoE (128 experts, top-8, NVFP4 L0-19 / MXFP8 L20-23) -> mlp_sconv
    // ------------------------------------------------------------------------
    if (prof) CUDA_CHECK(cudaEventRecord(pe[7], stream));
    run_moe(phys_layer, total_T, !is_prefill, stream, prof);
    if (prof) CUDA_CHECK(cudaEventRecord(pe[8], stream));
    if (is_prefill) {
        inkling2_sconv_static_prefill_launch(
            ws.mlp_raw, H, lw.mlp_sconv_w, pools.mlp_sconv_state[visit],
            d_state_slots, d_cu_seqlens, d_positions, ws.mlp_out, B, total_T, H, stream);
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(
                ws.blocks_buf[num_blocks], ws.partial,
                (size_t)total_T * H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        inkling2_finalize_layer_launch(ws.partial, ws.attn_out, ws.mlp_out, is_boundary, total_T, stream);
    } else if (dbg && dbg->on_visit) {
        inkling2_sconv_static_decode_launch(
            ws.mlp_raw, H, lw.mlp_sconv_w, pools.mlp_sconv_state[visit],
            d_state_slots, d_positions, ws.mlp_out, B, max_q_len, H, commit_inplace, stream,
            commit_inplace ? nullptr : ws.sconv_verify_mlp[visit]);
        if (is_boundary) {
            CUDA_CHECK(cudaMemcpyAsync(
                ws.blocks_buf[num_blocks], ws.partial,
                (size_t)total_T * H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        inkling2_finalize_layer_launch(ws.partial, ws.attn_out, ws.mlp_out, is_boundary, total_T, stream);
    } else {
        inkling2_mlp_sconv_finalize_decode_launch(
            ws.mlp_raw, lw.mlp_sconv_w, pools.mlp_sconv_state[visit],
            d_state_slots, d_positions, ws.attn_out, ws.partial,
            is_boundary ? ws.blocks_buf[num_blocks] : nullptr,
            B, max_q_len, is_boundary, commit_inplace, stream,
            commit_inplace ? nullptr : ws.sconv_verify_mlp[visit]);
    }

    if (prof) {
        CUDA_CHECK(cudaEventRecord(pe[9], stream));
        CUDA_CHECK(cudaEventSynchronize(pe[9]));
        auto dt = [&](int a, int b) {
            float t = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&t, pe[a], pe[b]));
            return (double)t;
        };
        prof->attn_res_ctrl_ms     += dt(0, 1);
        prof->qkv_proj_ms          += dt(1, 2);
        prof->sconv_kv_ms          += dt(2, 3);
        prof->attn_prologue_rel_ms += dt(3, 4);
        prof->attn_core_ms         += dt(4, 5);
        prof->wo_sconv_ms          += dt(5, 6);
        prof->mlp_res_ctrl_ms      += dt(6, 7);
        prof->mlp_sconv_fin_ms     += dt(8, 9);
        for (int i = 0; i < 10; ++i) cudaEventDestroy(pe[i]);
    }

    if (dbg && dbg->on_visit) {
        dbg->on_visit(visit, phys_layer, ws.attn_out, ws.mlp_out, ws.partial, total_T);
    }
}

void Inkling2Model::forward_prefill(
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
    const int32_t* d_last_token_indices,
    __nv_bfloat16* d_logits_out,
    float* d_logits_f32_out,
    cudaStream_t stream,
    const Inkling2DebugCallback* dbg,
    bool capture_aux_hidden,
    Inkling2ProfileStats* prof
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE;
    size_t state_bytes = (size_t)total_T * H * sizeof(float);

    auto maybe_capture = [&](int v) {
        if (!capture_aux_hidden) return;
        for (int tap = 0; tap < 3; ++tap) {
            if (v == Inkling2Config::MTP_TARGET_VISITS[tap]) {
                inkling2_capture_aux_f32_launch(ws.partial, ws.aux_hidden, tap, total_T, stream);
            }
        }
    };

    // 0) Embed + embed_norm -> ws.partial (FP32)
    inkling2_embed_norm_launch(d_token_ids, weights.embed_weight, weights.embed_norm, ws.partial, total_T, stream);
    if (dbg && dbg->on_embed) dbg->on_embed(ws.partial, total_T);

    float* cur_blocks[4] = {};
    int num_blocks = 0;
    int visit = 0;

    // 1) Prelude: layers 0..5
    for (int l = 0; l < Inkling2Config::CORE_START; ++l) {
        maybe_capture(visit);
        run_visit(visit, l, 0, num_blocks, cur_blocks, false, true,
                  d_positions, d_slot_mapping, d_block_tables, d_cu_seqlens, d_kv_lens, d_state_slots,
                  B, total_T, max_q_len, max_blocks_per_seq, 0, true, stream, dbg, prof);
        if (Inkling2Config::is_block_boundary(l)) {
            cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
            ++num_blocks;
        }
        ++visit;
    }

    // Save prelude_partial (prelude_blocks is always [b0], which stays untouched in ws.blocks_buf[0]!)
    CUDA_CHECK(cudaMemcpyAsync(ws.prelude_partial, ws.partial, state_bytes, cudaMemcpyDeviceToDevice, stream));
    const int prelude_num_blocks = num_blocks; // 1

    // 2) Looped Core: 3 passes over layers 6..17
    for (int pass_idx = 0; pass_idx < Inkling2Config::NUM_PASSES; ++pass_idx) {
        bool has_bank = (pass_idx > 0);
        if (has_bank) {
            // bank = (b2, partial) where b2 == ws.blocks_buf[2] (skipping b0 and b1=prelude_partial)
            CUDA_CHECK(cudaMemcpyAsync(ws.bank_buf[0], ws.blocks_buf[prelude_num_blocks + 1], state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.bank_buf[1], ws.partial, state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            // Reset state back to prelude (blocks=[b0], partial=prelude_partial)
            num_blocks = prelude_num_blocks;
            CUDA_CHECK(cudaMemcpyAsync(ws.partial, ws.prelude_partial, state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        for (int l = Inkling2Config::CORE_START; l < Inkling2Config::CORE_END; ++l) {
            maybe_capture(visit);
            run_visit(visit, l, pass_idx, num_blocks, cur_blocks, has_bank, true,
                      d_positions, d_slot_mapping, d_block_tables, d_cu_seqlens, d_kv_lens, d_state_slots,
                      B, total_T, max_q_len, max_blocks_per_seq, 0, true, stream, dbg, prof);
            if (Inkling2Config::is_block_boundary(l)) {
                cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
                ++num_blocks;
            }
            ++visit;
        }
    }

    // 3) Coda: layers 18..23
    for (int l = Inkling2Config::CORE_END; l < Inkling2Config::NUM_LAYERS; ++l) {
        maybe_capture(visit);
        run_visit(visit, l, 0, num_blocks, cur_blocks, false, true,
                  d_positions, d_slot_mapping, d_block_tables, d_cu_seqlens, d_kv_lens, d_state_slots,
                  B, total_T, max_q_len, max_blocks_per_seq, 0, true, stream, dbg, prof);
        if (Inkling2Config::is_block_boundary(l)) {
            cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
            ++num_blocks;
        }
        ++visit;
    }

    // 4) Final AttnRes + final_norm -> BF16
    const float* fin_srcs[5];
    for (int i = 0; i < num_blocks; ++i) fin_srcs[i] = cur_blocks[i];
    fin_srcs[num_blocks] = ws.partial;
    const __nv_bfloat16* fnw[1] = {weights.final_norm};
    inkling2_attn_res_launch(
        fin_srcs, num_blocks + 1, nullptr, nullptr,
        weights.attn_res_output_q, 1,
        nullptr, fnw, ws.final_hidden, total_T, stream);
    if (capture_aux_hidden) {
        inkling2_capture_aux_bf16_launch(ws.final_hidden, ws.aux_hidden, 3, total_T, stream);
    }

    // 5) Unembed + final logit softcap (30.0)
    if ((d_logits_out != nullptr || d_logits_f32_out != nullptr) && d_last_token_indices != nullptr) {
        inkling2_gather_rows_bf16_launch(ws.final_hidden, d_last_token_indices, ws.gathered_h, B, H, stream);
        gemm_bf16_tn_f32(ws.gathered_h, weights.unembed_weight, ws.logits_f32, B, V_UNPAD, H, stream);
        inkling2_logit_softcap_launch(ws.logits_f32, d_logits_out, d_logits_f32_out,
                                      B, V_UNPAD, Inkling2Config::FINAL_LOGIT_SOFTCAP, stream);
    }
}

void Inkling2Model::forward_decode(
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
    Inkling2ProfileStats* prof,
    bool capture_aux_hidden
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE;
    int total_T = B * q_len;
    size_t state_bytes = (size_t)total_T * H * sizeof(float);

    auto maybe_capture = [&](int v) {
        if (!capture_aux_hidden) return;
        for (int tap = 0; tap < 3; ++tap) {
            if (v == Inkling2Config::MTP_TARGET_VISITS[tap]) {
                inkling2_capture_aux_f32_launch(ws.partial, ws.aux_hidden, tap, total_T, stream);
            }
        }
    };

    cudaEvent_t fe0 = nullptr, fe1 = nullptr;
    if (prof) {
        CUDA_CHECK(cudaEventCreate(&fe0));
        CUDA_CHECK(cudaEventCreate(&fe1));
        CUDA_CHECK(cudaEventRecord(fe0, stream));
    }

    inkling2_embed_norm_launch(d_token_ids, weights.embed_weight, weights.embed_norm, ws.partial, total_T, stream);
    if (prof) {
        CUDA_CHECK(cudaEventRecord(fe1, stream));
        CUDA_CHECK(cudaEventSynchronize(fe1));
        float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, fe0, fe1));
        prof->embed_ms += t;
    }

    float* cur_blocks[4] = {};
    int num_blocks = 0;
    int visit = 0;

    for (int l = 0; l < Inkling2Config::CORE_START; ++l) {
        maybe_capture(visit);
        run_visit(visit, l, 0, num_blocks, cur_blocks, false, false,
                  d_positions, d_slot_mapping, d_block_tables, nullptr, d_seq_lens, d_state_slots,
                  B, total_T, q_len, max_blocks_per_seq, max_seq_len_hint, commit_inplace, stream, nullptr, prof);
        if (Inkling2Config::is_block_boundary(l)) {
            cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
            ++num_blocks;
        }
        ++visit;
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.prelude_partial, ws.partial, state_bytes, cudaMemcpyDeviceToDevice, stream));
    const int prelude_num_blocks = num_blocks;

    for (int pass_idx = 0; pass_idx < Inkling2Config::NUM_PASSES; ++pass_idx) {
        bool has_bank = (pass_idx > 0);
        if (has_bank) {
            CUDA_CHECK(cudaMemcpyAsync(ws.bank_buf[0], ws.blocks_buf[prelude_num_blocks + 1], state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ws.bank_buf[1], ws.partial, state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            num_blocks = prelude_num_blocks;
            CUDA_CHECK(cudaMemcpyAsync(ws.partial, ws.prelude_partial, state_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        for (int l = Inkling2Config::CORE_START; l < Inkling2Config::CORE_END; ++l) {
            maybe_capture(visit);
            run_visit(visit, l, pass_idx, num_blocks, cur_blocks, has_bank, false,
                      d_positions, d_slot_mapping, d_block_tables, nullptr, d_seq_lens, d_state_slots,
                      B, total_T, q_len, max_blocks_per_seq, max_seq_len_hint, commit_inplace, stream, nullptr, prof);
            if (Inkling2Config::is_block_boundary(l)) {
                cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
                ++num_blocks;
            }
            ++visit;
        }
    }

    for (int l = Inkling2Config::CORE_END; l < Inkling2Config::NUM_LAYERS; ++l) {
        maybe_capture(visit);
        run_visit(visit, l, 0, num_blocks, cur_blocks, false, false,
                  d_positions, d_slot_mapping, d_block_tables, nullptr, d_seq_lens, d_state_slots,
                  B, total_T, q_len, max_blocks_per_seq, max_seq_len_hint, commit_inplace, stream, nullptr, prof);
        if (Inkling2Config::is_block_boundary(l)) {
            cur_blocks[num_blocks] = ws.blocks_buf[num_blocks];
            ++num_blocks;
        }
        ++visit;
    }

    if (prof) CUDA_CHECK(cudaEventRecord(fe0, stream));
    const float* fin_srcs[5];
    for (int i = 0; i < num_blocks; ++i) fin_srcs[i] = cur_blocks[i];
    fin_srcs[num_blocks] = ws.partial;
    const __nv_bfloat16* fnw[1] = {weights.final_norm};
    inkling2_attn_res_launch(
        fin_srcs, num_blocks + 1, nullptr, nullptr,
        weights.attn_res_output_q, 1,
        nullptr, fnw, ws.final_hidden, total_T, stream);
    if (capture_aux_hidden) {
        inkling2_capture_aux_bf16_launch(ws.final_hidden, ws.aux_hidden, 3, total_T, stream);
    }

    if (d_logits_out != nullptr) {
        if (total_T <= 16) {
            bf16_tc_gemm_tn_launch(
                ws.final_hidden, weights.unembed_weight, d_logits_out, nullptr,
                total_T, V_UNPAD, H, stream, false, Inkling2Config::FINAL_LOGIT_SOFTCAP, 1);
        } else {
            gemm_bf16_tn_f32(ws.final_hidden, weights.unembed_weight, ws.logits_f32, total_T, V_UNPAD, H, stream);
            inkling2_logit_softcap_launch(ws.logits_f32, d_logits_out, nullptr,
                                          total_T, V_UNPAD, Inkling2Config::FINAL_LOGIT_SOFTCAP, stream);
        }
    }
    if (prof) {
        CUDA_CHECK(cudaEventRecord(fe1, stream));
        CUDA_CHECK(cudaEventSynchronize(fe1));
        float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, fe0, fe1));
        prof->final_unembed_ms += t;
        cudaEventDestroy(fe0); cudaEventDestroy(fe1);
    }
}

void Inkling2Model::destroy() {
    if (ws.h_topk_ids) { cudaFreeHost(ws.h_topk_ids); ws.h_topk_ids = nullptr; }
    if (ws.h_topk_weights) { cudaFreeHost(ws.h_topk_weights); ws.h_topk_weights = nullptr; }
    if (ws.h_tok_idx) { cudaFreeHost(ws.h_tok_idx); ws.h_tok_idx = nullptr; }
    if (ws.h_src2dst) { cudaFreeHost(ws.h_src2dst); ws.h_src2dst = nullptr; }
    if (ws.h_gammas_sorted) { cudaFreeHost(ws.h_gammas_sorted); ws.h_gammas_sorted = nullptr; }
    pools.state_arena.release();
    pools.kv_arena.release();
    ws.arena.release();
    weights.destroy();
    ctx.destroy();
}

} // namespace amperegen
