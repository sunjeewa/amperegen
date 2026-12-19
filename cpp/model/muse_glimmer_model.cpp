#include "model/muse_glimmer_model.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace amperegen {

namespace {

void gemm_bf16_tn(
    cublasHandle_t cublas,
    const __nv_bfloat16* A, // [M, K]
    const __nv_bfloat16* B, // [N, K]
    __nv_bfloat16* C,       // [M, N]
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(A, B, C, nullptr, M, N, K, stream);
        return;
    }
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

void MuseGlimmerModel::init_context() {
    ctx.init();
    bf16_gemm_ensure_scratch();
}

void MuseGlimmerModel::load_weights(const std::string& model_dir) {
    load_muse_glimmer_weights(model_dir, weights, ctx.stream);
}

void MuseGlimmerModel::set_dflash_capture_layers(const int* layer_ids, int count) {
    num_capture_layers = std::min(count, 16);
    for (int i = 0; i < num_capture_layers; ++i) {
        capture_layer_ids[i] = layer_ids[i];
    }
}

void MuseGlimmerModel::init_workspace_and_pools(
    int max_prefill_chunk,
    int max_state_slots,
    int max_verify_bs,
    int max_block_size,
    size_t kv_pool_bytes,
    int max_rope_pos,
    bool alloc_aux_hidden
) {
    pools.destroy();
    ws.destroy();

    const auto& cfg = weights.cfg;
    const size_t H = (size_t)cfg.hidden_size;
    const size_t INTER = (size_t)cfg.intermediate_size;
    const size_t Q_DIM = (size_t)cfg.q_dim();
    const size_t KV_DIM = (size_t)cfg.kv_dim();
    const size_t QKVG_DIM = (size_t)cfg.qkvg_dim();
    const size_t V = (size_t)cfg.vocab_size;

    ws.max_verify_tokens = std::max(16, max_verify_bs * std::max(1, max_block_size));
    max_prefill_chunk = std::max(max_prefill_chunk, ws.max_verify_tokens);
    ws.max_tokens = max_prefill_chunk;
    ws.max_logits_rows = std::max(ws.max_verify_tokens, max_verify_bs);
    ws.max_rope_pos = std::max(4096, max_rope_pos);

    auto aligned256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    const size_t T = (size_t)ws.max_tokens;
    const bool alloc_swa_verify = (max_block_size > 1);
    const int n_cap = (num_capture_layers > 0) ? num_capture_layers : MuseGlimmerConfig::NUM_CAPTURE_LAYERS;

    // 1) Workspace arena sizing
    size_t ws_bytes = 0;
    ws_bytes += 2 * aligned256((size_t)ws.max_rope_pos * 64 * sizeof(float)); // rope_cos, rope_sin
    ws_bytes += 3 * aligned256(T * H * 2);                                    // residual, norm_out, sub_out
    ws_bytes += aligned256(T * QKVG_DIM * 2);                                 // qkvg_buf
    ws_bytes += aligned256(T * Q_DIM * 2);                                    // q_buf
    ws_bytes += 2 * aligned256(T * KV_DIM * 2);                               // k_tmp, v_tmp
    ws_bytes += aligned256(T * Q_DIM * 2);                                    // attn_out
    ws_bytes += aligned256(T * 2 * INTER * 2);                                // gate_up_buf
    ws_bytes += aligned256(T * INTER * 2);                                    // mlp_mid
    ws_bytes += aligned256((size_t)ws.max_logits_rows * H * 2);               // gathered_h
    ws_bytes += aligned256((size_t)ws.max_logits_rows * V * 2);               // logits
    if (alloc_aux_hidden) {
        ws_bytes += aligned256(T * (size_t)n_cap * H * 2);                    // aux_hidden
    }
    ws_bytes += aligned256((size_t)ws.max_verify_tokens * cfg.num_q_heads * 64 * 128 * sizeof(float));
    ws_bytes += aligned256((size_t)ws.max_verify_tokens * cfg.num_q_heads * 64 * 2 * sizeof(float));
    if (alloc_swa_verify && cfg.num_local_layers > 0) {
        ws_bytes += 2 * (size_t)cfg.num_local_layers * aligned256((size_t)ws.max_verify_tokens * KV_DIM * 2);
        ws_bytes += 2 * aligned256((size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*));
    }
    ws_bytes += 16ULL * 1024 * 1024;

    ws.arena.init(ws_bytes);
    ws.rope_cos = ws.arena.alloc_typed<float>((size_t)ws.max_rope_pos * 64);
    ws.rope_sin = ws.arena.alloc_typed<float>((size_t)ws.max_rope_pos * 64);
    ws.residual = ws.arena.alloc_typed<__nv_bfloat16>(T * H);
    ws.norm_out = ws.arena.alloc_typed<__nv_bfloat16>(T * H);
    ws.sub_out = ws.arena.alloc_typed<__nv_bfloat16>(T * H);
    ws.qkvg_buf = ws.arena.alloc_typed<__nv_bfloat16>(T * QKVG_DIM);
    ws.q_buf = ws.arena.alloc_typed<__nv_bfloat16>(T * Q_DIM);
    ws.k_tmp = ws.arena.alloc_typed<__nv_bfloat16>(T * KV_DIM);
    ws.v_tmp = ws.arena.alloc_typed<__nv_bfloat16>(T * KV_DIM);
    ws.attn_out = ws.arena.alloc_typed<__nv_bfloat16>(T * Q_DIM);
    ws.gate_up_buf = ws.arena.alloc_typed<__nv_bfloat16>(T * 2 * INTER);
    ws.mlp_mid = ws.arena.alloc_typed<__nv_bfloat16>(T * INTER);
    ws.gathered_h = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * H);
    ws.logits = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * V);
    if (alloc_aux_hidden) {
        ws.aux_hidden = ws.arena.alloc_typed<__nv_bfloat16>(T * (size_t)n_cap * H);
    }
    ws.fa_splitk_out = ws.arena.alloc_typed<float>((size_t)ws.max_verify_tokens * cfg.num_q_heads * 64 * 128);
    ws.fa_splitk_lse = ws.arena.alloc_typed<float>((size_t)ws.max_verify_tokens * cfg.num_q_heads * 64 * 2);

    if (alloc_swa_verify && cfg.num_local_layers > 0) {
        ws.swa_verify_k.resize(cfg.num_local_layers);
        ws.swa_verify_v.resize(cfg.num_local_layers);
        for (int i = 0; i < cfg.num_local_layers; ++i) {
            ws.swa_verify_k[i] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * KV_DIM);
            ws.swa_verify_v[i] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * KV_DIM);
        }
        ws.d_swa_ver_k_ptrs = ws.arena.alloc_typed<__nv_bfloat16*>(cfg.num_local_layers);
        ws.d_swa_ver_v_ptrs = ws.arena.alloc_typed<__nv_bfloat16*>(cfg.num_local_layers);
        CUDA_CHECK(cudaMemcpyAsync(
            ws.d_swa_ver_k_ptrs, ws.swa_verify_k.data(),
            (size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            ws.d_swa_ver_v_ptrs, ws.swa_verify_v.data(),
            (size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
    }

    // Precompute RoPE table (full head_dim = 128, theta = 500000.0)
    launch_init_rope_table(ws.rope_cos, ws.rope_sin, ws.max_rope_pos, 128, cfg.rope_theta, ctx.stream);

    // 2) Global paged BF16 KV pool
    pools.max_state_slots = max_state_slots;
    if (cfg.num_global_layers > 0) {
        size_t bytes_per_block_all =
            (size_t)cfg.num_global_layers * 2 * (size_t)MuseGlimmerConfig::KV_BLOCK_SIZE * KV_DIM * 2;
        pools.num_kv_blocks = std::max(16, (int)(kv_pool_bytes / bytes_per_block_all));
        size_t per_layer_elems = (size_t)pools.num_kv_blocks * MuseGlimmerConfig::KV_BLOCK_SIZE * KV_DIM;
        size_t kv_arena_bytes =
            (size_t)cfg.num_global_layers * 2 * aligned256(per_layer_elems * 2) +
            2 * aligned256((size_t)cfg.num_global_layers * sizeof(__nv_bfloat16*)) +
            (4ULL * 1024 * 1024);
        pools.kv_arena.init(kv_arena_bytes);
        pools.global_k_cache.resize(cfg.num_global_layers);
        pools.global_v_cache.resize(cfg.num_global_layers);
        for (int i = 0; i < cfg.num_global_layers; ++i) {
            pools.global_k_cache[i] = pools.kv_arena.alloc_typed<__nv_bfloat16>(per_layer_elems);
            pools.global_v_cache[i] = pools.kv_arena.alloc_typed<__nv_bfloat16>(per_layer_elems);
        }
        pools.d_global_k_ptrs = pools.kv_arena.alloc_typed<__nv_bfloat16*>(cfg.num_global_layers);
        pools.d_global_v_ptrs = pools.kv_arena.alloc_typed<__nv_bfloat16*>(cfg.num_global_layers);
        CUDA_CHECK(cudaMemcpyAsync(
            pools.d_global_k_ptrs, pools.global_k_cache.data(),
            (size_t)cfg.num_global_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            pools.d_global_v_ptrs, pools.global_v_cache.data(),
            (size_t)cfg.num_global_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
    } else {
        pools.num_kv_blocks = 16;
    }

    // 3) Per-slot SWA BF16 ring-buffer pool
    if (cfg.num_local_layers > 0 && max_state_slots > 0) {
        size_t per_layer_elems = (size_t)max_state_slots * (size_t)cfg.sliding_window * KV_DIM;
        size_t st_arena_bytes =
            (size_t)cfg.num_local_layers * 2 * aligned256(per_layer_elems * 2) +
            2 * aligned256((size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*)) +
            (4ULL * 1024 * 1024);
        pools.state_arena.init(st_arena_bytes);
        pools.swa_k_cache.resize(cfg.num_local_layers);
        pools.swa_v_cache.resize(cfg.num_local_layers);
        for (int i = 0; i < cfg.num_local_layers; ++i) {
            pools.swa_k_cache[i] = pools.state_arena.alloc_typed<__nv_bfloat16>(per_layer_elems);
            pools.swa_v_cache[i] = pools.state_arena.alloc_typed<__nv_bfloat16>(per_layer_elems);
        }
        pools.d_swa_k_ptrs = pools.state_arena.alloc_typed<__nv_bfloat16*>(cfg.num_local_layers);
        pools.d_swa_v_ptrs = pools.state_arena.alloc_typed<__nv_bfloat16*>(cfg.num_local_layers);
        CUDA_CHECK(cudaMemcpyAsync(
            pools.d_swa_k_ptrs, pools.swa_k_cache.data(),
            (size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            pools.d_swa_v_ptrs, pools.swa_v_cache.data(),
            (size_t)cfg.num_local_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, ctx.stream));
    }

    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    fprintf(stderr,
            "[muse_glimmer] Initialized pools: global_kv=%.2f GiB (%d blocks = %d tok, BF16), "
            "swa_state=%.2f GiB (%d slots x %d layers x W=%d, BF16), workspace=%.2f GiB (max_T=%d)\n",
            pools.kv_arena.used() / 1073741824.0,
            pools.num_kv_blocks, pools.num_kv_blocks * MuseGlimmerConfig::KV_BLOCK_SIZE,
            pools.state_arena.used() / 1073741824.0,
            max_state_slots, cfg.num_local_layers, cfg.sliding_window,
            ws.arena.used() / 1073741824.0, ws.max_tokens);
}

void MuseGlimmerModel::reset_state_slot(int slot, cudaStream_t stream) {
    // SWA ring buffers are indexed strictly by active [k_min, q_pos] positions written during
    // prefill/decode, so no zeroing is needed on slot reset (just like Inkling2 SWA).
    (void)slot;
    (void)stream;
}

void MuseGlimmerModel::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    const auto& cfg = weights.cfg;
    if (cfg.num_local_layers <= 0 || dst_slot == src_slot) return;
    launch_muse_copy_swa_slot(
        pools.d_swa_k_ptrs, pools.d_swa_v_ptrs,
        cfg.num_local_layers, dst_slot, src_slot,
        cfg.sliding_window, cfg.kv_dim(), stream);
}

void MuseGlimmerModel::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    const auto& cfg = weights.cfg;
    if (cfg.num_global_layers <= 0 || dst_block == src_block) return;
    launch_muse_copy_kv_block(
        pools.d_global_k_ptrs, pools.d_global_v_ptrs,
        cfg.num_global_layers, dst_block, src_block,
        cfg.kv_dim(), stream);
}

void MuseGlimmerModel::commit_verify(
    const int32_t* d_state_slots,
    const int32_t* d_positions,
    const int32_t* d_commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    const auto& cfg = weights.cfg;
    if (cfg.num_local_layers <= 0 || !ws.d_swa_ver_k_ptrs) return;
    launch_muse_commit_swa_verify(
        pools.d_swa_k_ptrs, pools.d_swa_v_ptrs,
        ws.d_swa_ver_k_ptrs, ws.d_swa_ver_v_ptrs,
        cfg.num_local_layers, d_state_slots, d_positions, d_commit_lens,
        B, q_len, cfg.sliding_window, cfg.kv_dim(), stream);
}

void MuseGlimmerModel::forward_prefill(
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
    cudaStream_t stream,
    bool capture_aux_hidden
) {
    if (total_T <= 0) return;
    if (total_T > ws.max_tokens) {
        throw std::runtime_error("MuseGlimmerModel::forward_prefill total_T exceeds ws.max_tokens");
    }

    const auto& cfg = weights.cfg;
    const int H = cfg.hidden_size;
    const int INTER = cfg.intermediate_size;
    const int Q_DIM = cfg.q_dim();
    const int KV_DIM = cfg.kv_dim();
    const int QKVG_DIM = cfg.qkvg_dim();
    const int V = cfg.vocab_size;
    const int gate_off = Q_DIM + 2 * KV_DIM;

    // 1) Weightless RMSNormed embedding lookup + layer 0 input_layernorm
    launch_muse_normed_embed_lookup(
        d_token_ids, weights.embed_tokens, ws.residual,
        total_T, H, V, cfg.rms_norm_eps, stream);
    launch_muse_rmsnorm(
        ws.residual, weights.layers[0].input_layernorm, ws.norm_out,
        total_T, H, cfg.rms_norm_eps, /*gemma_plus_one=*/true, stream);

    int cap_ptr = 0;

    // 2) 52 Decoder Layers
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        const bool is_swa = cfg.layer_is_swa[l];
        const bool apply_rope = (cfg.layer_rope_theta[l] > 0.0f);
        const int gidx = cfg.layer_global_idx[l];
        const int lidx = cfg.layer_local_idx[l];

        // 2a) Fused Q/K/V/Gate projection
        gemm_bf16_tn(ctx.cublas, ws.norm_out, lw.w_qkvg, ws.qkvg_buf, total_T, QKVG_DIM, H, stream);

        // 2b) Weightless QK RMSNorm (* qk_scale on Q) + Optional NeoX RoPE + KV write (staged to k_tmp/v_tmp for SWA)
        launch_muse_qkv_prep_and_kv_write(
            ws.qkvg_buf, ws.rope_cos, ws.rope_sin,
            d_positions, d_slot_mapping, d_state_slots,
            ws.q_buf,
            is_swa ? nullptr : pools.global_k_cache[gidx],
            is_swa ? nullptr : pools.global_v_cache[gidx],
            is_swa ? pools.swa_k_cache[lidx] : nullptr,
            is_swa ? pools.swa_v_cache[lidx] : nullptr,
            is_swa ? ws.k_tmp : nullptr,
            is_swa ? ws.v_tmp : nullptr,
            total_T, /*q_len=*/1, cfg.num_q_heads, cfg.num_kv_heads,
            cfg.sliding_window, cfg.rms_norm_eps, cfg.qk_scale_factor,
            apply_rope, is_swa, stream);

        // 2c) FlashAttention-2 Prefill + Fused output gating (attn * sigmoid(gate))
        launch_muse_attn_prefill_bf16(
            ws.q_buf, ws.qkvg_buf + gate_off, QKVG_DIM,
            is_swa ? nullptr : pools.global_k_cache[gidx],
            is_swa ? nullptr : pools.global_v_cache[gidx],
            is_swa ? pools.swa_k_cache[lidx] : nullptr,
            is_swa ? pools.swa_v_cache[lidx] : nullptr,
            is_swa ? ws.k_tmp : nullptr,
            is_swa ? ws.v_tmp : nullptr,
            d_block_tables, d_cu_seqlens, d_kv_lens, d_state_slots,
            ws.attn_out, B, max_q_len, max_blocks_per_seq,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.sliding_window, is_swa, stream);

        // Commit SWA ring buffer tail AFTER attention finishes (safe for arbitrary chunk > 2048!)
        if (is_swa) {
            launch_muse_swa_commit_prefill(
                ws.k_tmp, ws.v_tmp, d_positions, d_cu_seqlens, d_state_slots,
                pools.swa_k_cache[lidx], pools.swa_v_cache[lidx],
                B, max_q_len, cfg.num_kv_heads, cfg.sliding_window, stream);
        }

        // 2d) O projection + Fused post_attn_norm + residual add + pre_ffn_norm
        gemm_bf16_tn(ctx.cublas, ws.attn_out, lw.w_o, ws.sub_out, total_T, H, Q_DIM, stream);
        launch_muse_post_norm_add_next_norm(
            ws.sub_out, ws.residual,
            lw.post_attention_layernorm, lw.pre_feedforward_layernorm, ws.norm_out,
            total_T, H, cfg.post_norm_eps, cfg.rms_norm_eps, /*next_gemma_plus_one=*/true, stream);

        // 2e) Fused Gate+Up MLP -> SiLU*Mul -> Down projection
        gemm_bf16_tn(ctx.cublas, ws.norm_out, lw.w_gate_up, ws.gate_up_buf, total_T, 2 * INTER, H, stream);
        launch_silu_mul(ws.gate_up_buf, ws.mlp_mid, total_T, INTER, stream);
        gemm_bf16_tn(ctx.cublas, ws.mlp_mid, lw.w_down, ws.sub_out, total_T, H, INTER, stream);

        // 2f) Fused post_ffn_norm + residual add + next layer input_layernorm (or final plain RMSNorm)
        const bool has_next = (l + 1 < cfg.num_layers);
        const __nv_bfloat16* next_w = has_next ? weights.layers[l + 1].input_layernorm : weights.final_norm;
        launch_muse_post_norm_add_next_norm(
            ws.sub_out, ws.residual,
            lw.post_feedforward_layernorm, next_w, ws.norm_out,
            total_T, H, cfg.post_norm_eps, cfg.rms_norm_eps, /*next_gemma_plus_one=*/has_next, stream);

        if (capture_aux_hidden && ws.aux_hidden != nullptr &&
            cap_ptr < num_capture_layers && capture_layer_ids[cap_ptr] == l) {
            launch_copy_aux_hidden(ws.residual, ws.aux_hidden, total_T, cap_ptr, stream, H, num_capture_layers);
            ++cap_ptr;
        }
    }

    // 3) LM Head + Logit Softcap: T * tanh(logits * output_multiplier / T)
    if (d_logits_out != nullptr) {
        if (d_last_token_indices != nullptr) {
            launch_muse_gather_rows(ws.norm_out, d_last_token_indices, ws.gathered_h, B, H, stream);
            gemm_bf16_tn(ctx.cublas, ws.gathered_h, weights.lm_head, d_logits_out, B, V, H, stream);
            launch_muse_logit_softcap(d_logits_out, B, V, cfg.output_multiplier, cfg.final_logit_softcapping, stream);
        } else {
            gemm_bf16_tn(ctx.cublas, ws.norm_out, weights.lm_head, d_logits_out, total_T, V, H, stream);
            launch_muse_logit_softcap(d_logits_out, total_T, V, cfg.output_multiplier, cfg.final_logit_softcapping, stream);
        }
    }
}

void MuseGlimmerModel::forward_decode(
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
    bool capture_aux_hidden
) {
    const int T = B * q_len;
    if (T <= 0) return;

    const auto& cfg = weights.cfg;
    const int H = cfg.hidden_size;
    const int INTER = cfg.intermediate_size;
    const int Q_DIM = cfg.q_dim();
    const int KV_DIM = cfg.kv_dim();
    const int QKVG_DIM = cfg.qkvg_dim();
    const int V = cfg.vocab_size;
    const int gate_off = Q_DIM + 2 * KV_DIM;

    launch_muse_normed_embed_lookup(
        d_token_ids, weights.embed_tokens, ws.residual,
        T, H, V, cfg.rms_norm_eps, stream);
    launch_muse_rmsnorm(
        ws.residual, weights.layers[0].input_layernorm, ws.norm_out,
        T, H, cfg.rms_norm_eps, /*gemma_plus_one=*/true, stream);

    int cap_ptr = 0;

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        const bool is_swa = cfg.layer_is_swa[l];
        const bool apply_rope = (cfg.layer_rope_theta[l] > 0.0f);
        const int gidx = cfg.layer_global_idx[l];
        const int lidx = cfg.layer_local_idx[l];

        __nv_bfloat16* ver_k = (is_swa && !commit_inplace && lidx < (int)ws.swa_verify_k.size())
            ? ws.swa_verify_k[lidx] : nullptr;
        __nv_bfloat16* ver_v = (is_swa && !commit_inplace && lidx < (int)ws.swa_verify_v.size())
            ? ws.swa_verify_v[lidx] : nullptr;

        gemm_bf16_tn(ctx.cublas, ws.norm_out, lw.w_qkvg, ws.qkvg_buf, T, QKVG_DIM, H, stream);

        launch_muse_qkv_prep_and_kv_write(
            ws.qkvg_buf, ws.rope_cos, ws.rope_sin,
            d_positions, d_slot_mapping, d_state_slots,
            ws.q_buf,
            is_swa ? nullptr : pools.global_k_cache[gidx],
            is_swa ? nullptr : pools.global_v_cache[gidx],
            is_swa ? pools.swa_k_cache[lidx] : nullptr,
            is_swa ? pools.swa_v_cache[lidx] : nullptr,
            ver_k, ver_v,
            T, q_len, cfg.num_q_heads, cfg.num_kv_heads,
            cfg.sliding_window, cfg.rms_norm_eps, cfg.qk_scale_factor,
            apply_rope, is_swa, stream);

        launch_muse_attn_decode_bf16(
            ws.q_buf, ws.qkvg_buf + gate_off, QKVG_DIM,
            is_swa ? nullptr : pools.global_k_cache[gidx],
            is_swa ? nullptr : pools.global_v_cache[gidx],
            is_swa ? pools.swa_k_cache[lidx] : nullptr,
            is_swa ? pools.swa_v_cache[lidx] : nullptr,
            ver_k, ver_v,
            d_block_tables, d_seq_lens, d_state_slots,
            ws.attn_out, ws.fa_splitk_out, ws.fa_splitk_lse,
            B, q_len, max_blocks_per_seq, max_seq_len_hint,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.sliding_window,
            is_swa, commit_inplace, stream);

        gemm_bf16_tn(ctx.cublas, ws.attn_out, lw.w_o, ws.sub_out, T, H, Q_DIM, stream);
        launch_muse_post_norm_add_next_norm(
            ws.sub_out, ws.residual,
            lw.post_attention_layernorm, lw.pre_feedforward_layernorm, ws.norm_out,
            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, /*next_gemma_plus_one=*/true, stream);

        gemm_bf16_tn(ctx.cublas, ws.norm_out, lw.w_gate_up, ws.gate_up_buf, T, 2 * INTER, H, stream);
        launch_silu_mul(ws.gate_up_buf, ws.mlp_mid, T, INTER, stream);
        gemm_bf16_tn(ctx.cublas, ws.mlp_mid, lw.w_down, ws.sub_out, T, H, INTER, stream);

        const bool has_next = (l + 1 < cfg.num_layers);
        const __nv_bfloat16* next_w = has_next ? weights.layers[l + 1].input_layernorm : weights.final_norm;
        launch_muse_post_norm_add_next_norm(
            ws.sub_out, ws.residual,
            lw.post_feedforward_layernorm, next_w, ws.norm_out,
            T, H, cfg.post_norm_eps, cfg.rms_norm_eps, /*next_gemma_plus_one=*/has_next, stream);

        if (capture_aux_hidden && ws.aux_hidden != nullptr &&
            cap_ptr < num_capture_layers && capture_layer_ids[cap_ptr] == l) {
            launch_copy_aux_hidden(ws.residual, ws.aux_hidden, T, cap_ptr, stream, H, num_capture_layers);
            ++cap_ptr;
        }
    }

    if (d_logits_out != nullptr) {
        gemm_bf16_tn(ctx.cublas, ws.norm_out, weights.lm_head, d_logits_out, T, V, H, stream);
        launch_muse_logit_softcap(d_logits_out, T, V, cfg.output_multiplier, cfg.final_logit_softcapping, stream);
    }
}

void MuseGlimmerModel::destroy() {
    ws.destroy();
    pools.destroy();
    weights.destroy();
    ctx.destroy();
}

} // namespace amperegen
