#include "model/inkling2_mtp.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/inkling2_kernels.cuh"
#include "kernels/kernels.cuh"
#include "loader/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace amperegen {

namespace {

void gemm_bf16_tn_mtp(
    cublasHandle_t cublas,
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

void Inkling2MTPModel::init(
    const std::string& model_dir,
    Inkling2Model& target,
    int max_slots,
    int max_bs,
    int max_ctx_chunk,
    cudaStream_t stream
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;      // 2304
    constexpr int Q_DIM = Inkling2Config::Q_DIM;        // 3072
    constexpr int KV_DIM = Inkling2Config::KV_DIM;      // 1024
    constexpr int QKV_DIM = Inkling2Config::MTP_QKV_DIM;// 5120
    constexpr int INTER = Inkling2Config::MTP_INTER;    // 9216
    constexpr int R = Inkling2Config::MTP_MARKOV_RANK;  // 256
    constexpr int V_PAD = Inkling2Config::VOCAB_SIZE;   // 201024
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE; // 200058
    constexpr int NL = Inkling2Config::MTP_NUM_LAYERS;  // 3

    std::string mtp_path = model_dir + "/mtp.safetensors";
    SafetensorsFile sf;
    sf.open(mtp_path);

    // 1) Allocate weights arena (~720 MB: 607 MB checkpoint + 102 MB folded_weight + 0.8 MB folded_bias)
    size_t w_bytes = 0;
    w_bytes += 16 * sizeof(float); // fuse_alpha [4, 4]
    w_bytes += (size_t)H * 2 * 2;  // mask_embed, final_norm
    for (int L = 0; L < NL; ++L) {
        w_bytes += (size_t)H * 2 * 3;               // dflare, input_ln, post_ln
        w_bytes += (size_t)QKV_DIM * H * 2;         // w_qkv
        w_bytes += (size_t)(2 * KV_DIM) * H * 2;    // w_kv_ctx
        w_bytes += (size_t)H * Q_DIM * 2;           // w_o
        w_bytes += (size_t)128 * 2 * 3;             // q_norm, k_norm, k_norm_ctx
        w_bytes += (size_t)(2 * INTER) * H * 2;     // w_gate_up
        w_bytes += (size_t)H * INTER * 2;           // w_down
    }
    w_bytes += (size_t)H * 2;                       // markov_dflare_norm
    w_bytes += (size_t)V_PAD * R * 2;               // markov_w1
    w_bytes += (size_t)(3 * R) * (2 * R + 2 * H) * 2; // rnn_proj_w [768, 5120]
    w_bytes += (size_t)(3 * R) * 2;                 // rnn_proj_b [768]
    w_bytes += (size_t)V_UNPAD * R * 2;             // fold_weight [200058, 256] BF16
    w_bytes += (size_t)V_UNPAD * 4;                 // fold_bias [200058] FP32
    w_bytes += 32ULL * 1024 * 1024;
    weights.arena.init(w_bytes);

    auto upload_raw = [&](const std::string& name, void* dst, size_t bytes) {
        const void* src = sf.data_ptr(name);
        size_t actual = sf.info(name).nbytes();
        if (actual != bytes) {
            throw std::runtime_error("MTP tensor size mismatch for " + name +
                                     ": expected " + std::to_string(bytes) +
                                     ", got " + std::to_string(actual));
        }
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    };

    // Compute fuse_alpha = softmax(fuse_weight.float(), dim=-1) on host
    weights.fuse_alpha = weights.arena.alloc_typed<float>(16);
    {
        const __nv_bfloat16* fw = reinterpret_cast<const __nv_bfloat16*>(sf.data_ptr("fuse_weight"));
        float alpha[16];
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            float v[4];
            for (int c = 0; c < 4; ++c) {
                v[c] = __bfloat162float(fw[r * 4 + c]);
                if (v[c] > mx) mx = v[c];
            }
            float s = 0.0f;
            for (int c = 0; c < 4; ++c) { v[c] = expf(v[c] - mx); s += v[c]; }
            for (int c = 0; c < 4; ++c) alpha[r * 4 + c] = v[c] / s;
        }
        CUDA_CHECK(cudaMemcpyAsync(weights.fuse_alpha, alpha, sizeof(alpha), cudaMemcpyHostToDevice, stream));
    }

    weights.mask_embed = weights.arena.alloc_typed<__nv_bfloat16>(H);
    weights.final_norm = weights.arena.alloc_typed<__nv_bfloat16>(H);
    upload_raw("mask_embed", weights.mask_embed, (size_t)H * 2);
    upload_raw("norm.weight", weights.final_norm, (size_t)H * 2);

    for (int L = 0; L < NL; ++L) {
        auto& lw = weights.layers[L];
        std::string p = "layers." + std::to_string(L) + ".";

        lw.dflare_norm = weights.arena.alloc_typed<__nv_bfloat16>(H);
        lw.input_layernorm = weights.arena.alloc_typed<__nv_bfloat16>(H);
        lw.post_attention_layernorm = weights.arena.alloc_typed<__nv_bfloat16>(H);
        upload_raw(p + "dflare_norm.weight", lw.dflare_norm, (size_t)H * 2);
        upload_raw(p + "input_layernorm.weight", lw.input_layernorm, (size_t)H * 2);
        upload_raw(p + "post_attention_layernorm.weight", lw.post_attention_layernorm, (size_t)H * 2);

        lw.w_qkv = weights.arena.alloc_typed<__nv_bfloat16>((size_t)QKV_DIM * H);
        upload_raw(p + "self_attn.q_proj.weight", lw.w_qkv, (size_t)Q_DIM * H * 2);
        upload_raw(p + "self_attn.k_proj.weight", lw.w_qkv + (size_t)Q_DIM * H, (size_t)KV_DIM * H * 2);
        upload_raw(p + "self_attn.v_proj.weight", lw.w_qkv + (size_t)(Q_DIM + KV_DIM) * H, (size_t)KV_DIM * H * 2);

        lw.w_kv_ctx = weights.arena.alloc_typed<__nv_bfloat16>((size_t)(2 * KV_DIM) * H);
        upload_raw(p + "self_attn.k_proj_ctx.weight", lw.w_kv_ctx, (size_t)KV_DIM * H * 2);
        upload_raw(p + "self_attn.v_proj_ctx.weight", lw.w_kv_ctx + (size_t)KV_DIM * H, (size_t)KV_DIM * H * 2);

        lw.w_o = weights.arena.alloc_typed<__nv_bfloat16>((size_t)H * Q_DIM);
        upload_raw(p + "self_attn.o_proj.weight", lw.w_o, (size_t)H * Q_DIM * 2);

        lw.q_norm = weights.arena.alloc_typed<__nv_bfloat16>(128);
        lw.k_norm = weights.arena.alloc_typed<__nv_bfloat16>(128);
        lw.k_norm_ctx = weights.arena.alloc_typed<__nv_bfloat16>(128);
        upload_raw(p + "self_attn.q_norm.weight", lw.q_norm, 128 * 2);
        upload_raw(p + "self_attn.k_norm.weight", lw.k_norm, 128 * 2);
        upload_raw(p + "self_attn.k_norm_ctx.weight", lw.k_norm_ctx, 128 * 2);

        lw.w_gate_up = weights.arena.alloc_typed<__nv_bfloat16>((size_t)(2 * INTER) * H);
        upload_raw(p + "mlp.gate_proj.weight", lw.w_gate_up, (size_t)INTER * H * 2);
        upload_raw(p + "mlp.up_proj.weight", lw.w_gate_up + (size_t)INTER * H, (size_t)INTER * H * 2);

        lw.w_down = weights.arena.alloc_typed<__nv_bfloat16>((size_t)H * INTER);
        upload_raw(p + "mlp.down_proj.weight", lw.w_down, (size_t)H * INTER * 2);
    }

    weights.markov_dflare_norm = weights.arena.alloc_typed<__nv_bfloat16>(H);
    weights.markov_w1 = weights.arena.alloc_typed<__nv_bfloat16>((size_t)V_PAD * R);
    weights.rnn_proj_w = weights.arena.alloc_typed<__nv_bfloat16>((size_t)(3 * R) * (2 * R + 2 * H));
    weights.rnn_proj_b = weights.arena.alloc_typed<__nv_bfloat16>(3 * R);
    upload_raw("markov_head.dflare_norm.weight", weights.markov_dflare_norm, (size_t)H * 2);
    upload_raw("markov_head.markov_w1.weight", weights.markov_w1, (size_t)V_PAD * R * 2);
    upload_raw("markov_head.rnn_proj.weight", weights.rnn_proj_w, (size_t)(3 * R) * (2 * R + 2 * H) * 2);
    upload_raw("markov_head.rnn_proj.bias", weights.rnn_proj_b, (size_t)(3 * R) * 2);

    // Pre-fold markov_head.hidden_out through target.weights.unembed_weight[:200058] on GPU!
    //   fold_weight[200058, 256] BF16 = unembed[200058, 2304] @ hidden_out.weight[2304, 256]
    //   fold_bias[200058] FP32        = unembed[200058, 2304] @ hidden_out.bias[2304]
    weights.fold_weight = weights.arena.alloc_typed<__nv_bfloat16>((size_t)V_UNPAD * R);
    weights.fold_bias = weights.arena.alloc_typed<float>(V_UNPAD);
    {
        __nv_bfloat16* d_ho_w = nullptr;
        __nv_bfloat16* d_ho_b = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ho_w, (size_t)H * R * 2));
        CUDA_CHECK(cudaMalloc(&d_ho_b, (size_t)H * 2));
        upload_raw("markov_head.hidden_out.weight", d_ho_w, (size_t)H * R * 2);
        upload_raw("markov_head.hidden_out.bias", d_ho_b, (size_t)H * 2);

        CUBLAS_CHECK(cublasSetStream(target.ctx.cublas, stream));
        float alpha = 1.0f, beta = 0.0f;
        // Row-major C[V, R] = A[V, H] @ B[H, R] -> Col-major C_cm[R, V] = B_cm[R, H] @ A_cm[H, V]
        CUBLAS_CHECK(cublasGemmEx(
            target.ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            R, V_UNPAD, H,
            &alpha,
            d_ho_w, CUDA_R_16BF, R,
            target.weights.unembed_weight, CUDA_R_16BF, H,
            &beta,
            weights.fold_weight, CUDA_R_16BF, R,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(
            target.ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            1, V_UNPAD, H,
            &alpha,
            d_ho_b, CUDA_R_16BF, 1,
            target.weights.unembed_weight, CUDA_R_16BF, H,
            &beta,
            weights.fold_bias, CUDA_R_32F, 1,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_ho_w);
        cudaFree(d_ho_b);
    }

    // 2) Allocate MTP KV pools & f_rnn buffer
    pools.max_slots = max_slots;
    pools.num_kv_blocks = target.pools.num_kv_blocks;
    size_t swa_elems = (size_t)max_slots * Inkling2Config::MTP_SWA_WINDOW * KV_DIM;
    size_t glob_elems = (size_t)pools.num_kv_blocks * Inkling2Config::KV_BLOCK_SIZE * KV_DIM;
    size_t p_bytes = 2 * 2 * swa_elems * 2 + 2 * glob_elems + (size_t)max_slots * H * 2 + 16ULL * 1024 * 1024;
    pools.arena.init(p_bytes);
    for (int i = 0; i < 2; ++i) {
        pools.swa_k_cache[i] = pools.arena.alloc_typed<__nv_bfloat16>(swa_elems);
        pools.swa_v_cache[i] = pools.arena.alloc_typed<__nv_bfloat16>(swa_elems);
    }
    pools.global_k_cache = pools.arena.alloc_typed<__nv_fp8_e4m3>(glob_elems);
    pools.global_v_cache = pools.arena.alloc_typed<__nv_fp8_e4m3>(glob_elems);
    pools.f_rnn_buf = pools.arena.alloc_typed<__nv_bfloat16>((size_t)max_slots * H);
    CUDA_CHECK(cudaMemsetAsync(pools.f_rnn_buf, 0, (size_t)max_slots * H * 2, stream));

    // 3) Allocate MTP workspace
    ws.max_ctx_chunk = std::max(max_ctx_chunk, max_bs * Inkling2Config::MTP_BLOCK_SIZE);
    ws.max_bs = max_bs;
    int max_draft_tok = max_bs * Inkling2Config::MTP_BLOCK_SIZE;
    int max_pred_tok = max_bs * Inkling2Config::MTP_GAMMA;

    size_t ws_bytes = 0;
    ws_bytes += (size_t)ws.max_ctx_chunk * H * 2;
    ws_bytes += (size_t)ws.max_ctx_chunk * (2 * KV_DIM) * 2;
    ws_bytes += (size_t)max_draft_tok * H * 2 * 3;
    ws_bytes += (size_t)max_draft_tok * QKV_DIM * 2;
    ws_bytes += (size_t)max_draft_tok * Q_DIM * 2;
    ws_bytes += (size_t)max_draft_tok * (2 * INTER + INTER) * 2;
    ws_bytes += (size_t)max_draft_tok * 24 * 32 * 128 * 4;
    ws_bytes += (size_t)max_draft_tok * 24 * 32 * 2 * 4;
    ws_bytes += (size_t)max_pred_tok * H * 2;
    ws_bytes += (size_t)(max_pred_tok + max_bs) * V_UNPAD * 2;
    ws_bytes += (size_t)max_bs * (R * 2 + (2 * R + 2 * H) + 3 * R) * 2;
    ws_bytes += (size_t)max_bs * (2 + 16) * 4 + (size_t)max_bs * 16 * 4;
    ws_bytes += (size_t)max_pred_tok * 16 * (4 + 4);
    ws_bytes += 32ULL * 1024 * 1024;
    ws.arena.init(ws_bytes);

    ws.ctx_norm = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_ctx_chunk * H);
    ws.ctx_kv = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_ctx_chunk * (2 * KV_DIM));
    ws.residual = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * H);
    ws.norm_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * H);
    ws.qkv_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * QKV_DIM);
    ws.attn_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * Q_DIM);
    ws.sub_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * H);
    ws.gate_up_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * (2 * INTER));
    ws.mlp_mid = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_draft_tok * INTER);
    ws.splitk_out = ws.arena.alloc_typed<float>((size_t)max_draft_tok * 24 * 32 * 128);
    ws.splitk_lse = ws.arena.alloc_typed<float>((size_t)max_draft_tok * 24 * 32 * 2);

    ws.pred_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_pred_tok * H);
    ws.base_logits = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_pred_tok * V_UNPAD);
    ws.step_logits = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * V_UNPAD);
    ws.rnn_state = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * R);
    ws.rnn_in = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * (2 * R + 2 * H));
    ws.rnn_proj = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * (3 * R));
    ws.rnn_latent = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * R);
    ws.prev_tok = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.next_tok = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.step_topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_bs * 16);
    ws.step_topk_vals = ws.arena.alloc_typed<float>((size_t)max_bs * 16);
    ws.topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_pred_tok * 16);
    ws.q_rows = ws.arena.alloc_typed<float>((size_t)max_pred_tok * 16);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    initialized = true;
    fprintf(stderr,
            "[inkling2_mtp] Ready (DSpark 3L BF16 + folded RNN Markov head): weights=%.2f GB | KV=%.2f GB | ws=%.2f GB\n",
            weights.arena.used() / 1e9, pools.arena.used() / 1e9, ws.arena.used() / 1e9);
}

void Inkling2MTPModel::materialize_context_kv(
    Inkling2Model& target,
    const __nv_bfloat16* d_aux_hidden,
    const int32_t* d_positions,
    const int32_t* d_state_slots,
    const int32_t* d_slot_mapping,
    int num_tokens,
    int B,
    cudaStream_t stream,
    const int32_t* d_commit_lens,
    const int32_t* d_last_indices,
    int block_size
) {
    if (!initialized || num_tokens <= 0) return;
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int KV_DIM = Inkling2Config::KV_DIM;

    for (int off = 0; off < num_tokens; off += ws.max_ctx_chunk) {
        int chunk = std::min(ws.max_ctx_chunk, num_tokens - off);
        const __nv_bfloat16* aux_c = d_aux_hidden + (size_t)off * Inkling2Config::MTP_NUM_TARGETS * H;
        const int32_t* pos_c = d_positions + off;
        const int32_t* slot_c = (d_commit_lens != nullptr) ? d_state_slots : (d_state_slots + off);
        const int32_t* smap_c = d_slot_mapping + off;

        for (int L = 0; L < Inkling2Config::MTP_NUM_LAYERS; ++L) {
            const auto& lw = weights.layers[L];
            inkling2_mtp_mix_rmsnorm_launch(
                aux_c, weights.fuse_alpha + L * 4, lw.dflare_norm, ws.ctx_norm, chunk, stream);
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.ctx_norm, lw.w_kv_ctx, ws.ctx_kv, chunk, 2 * KV_DIM, H, stream);

            bool is_local = Inkling2Config::is_mtp_local_layer(L);
            int loc_idx = (L == 0) ? 0 : 1;
            inkling2_mtp_ctx_kv_write_launch(
                ws.ctx_kv, lw.k_norm_ctx, pos_c, slot_c, smap_c,
                (off == 0) ? d_commit_lens : nullptr,
                is_local ? pools.swa_k_cache[loc_idx] : nullptr,
                is_local ? pools.swa_v_cache[loc_idx] : nullptr,
                is_local ? nullptr : pools.global_k_cache,
                is_local ? nullptr : pools.global_v_cache,
                chunk, block_size, is_local, stream);
        }
    }

    // Update f_rnn_buf for the last committed token of each sequence
    if (d_commit_lens != nullptr || d_last_indices != nullptr) {
        inkling2_mtp_store_f_rnn_launch(
            d_aux_hidden, weights.fuse_alpha + 3 * 4, weights.markov_dflare_norm,
            d_state_slots, d_commit_lens, d_last_indices, pools.f_rnn_buf,
            B, block_size, stream);
    }
}

void Inkling2MTPModel::propose_candidates(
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
    cudaStream_t stream
) {
    constexpr int H = Inkling2Config::HIDDEN_SIZE;
    constexpr int Q_DIM = Inkling2Config::Q_DIM;
    constexpr int QKV_DIM = Inkling2Config::MTP_QKV_DIM;
    constexpr int INTER = Inkling2Config::MTP_INTER;
    constexpr int R = Inkling2Config::MTP_MARKOV_RANK;
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE;
    constexpr int BS = Inkling2Config::MTP_BLOCK_SIZE;
    constexpr int GAMMA = Inkling2Config::MTP_GAMMA;

    int total_T = B * BS;
    int pred_T = B * GAMMA;

    // 1) Embed anchor (with target embed_norm!) + mask_embed for slots 1..7 + build positions
    inkling2_mtp_embed_block_launch(
        d_anchor_ids, d_prefix_lens,
        target.weights.embed_weight, target.weights.embed_norm, weights.mask_embed,
        d_draft_positions, d_out_candidates, ws.residual, B, stream);

    // 2) 3 BF16 MTP Transformer Layers (L=0,2 local SWA-1024; L=1 global paged FP8!)
    for (int L = 0; L < Inkling2Config::MTP_NUM_LAYERS; ++L) {
        const auto& lw = weights.layers[L];
        if (L == 0) {
            launch_rmsnorm(ws.residual, lw.input_layernorm, ws.norm_out, total_T, H, Inkling2Config::RMS_NORM_EPS, false, stream);
        } else {
            launch_fused_add_rmsnorm(ws.sub_out, ws.residual, lw.input_layernorm, ws.norm_out, total_T, H, Inkling2Config::RMS_NORM_EPS, false, stream);
        }

        gemm_bf16_tn_mtp(target.ctx.cublas, ws.norm_out, lw.w_qkv, ws.qkv_buf, total_T, QKV_DIM, H, stream);
        inkling2_mtp_qk_norm_rope_launch(ws.qkv_buf, lw.q_norm, lw.k_norm, d_draft_positions, total_T, stream);

        bool is_local = Inkling2Config::is_mtp_local_layer(L);
        int loc_idx = (L == 0) ? 0 : 1;
        inkling2_mtp_bidir_attn_launch(
            ws.qkv_buf,
            is_local ? pools.swa_k_cache[loc_idx] : nullptr,
            is_local ? pools.swa_v_cache[loc_idx] : nullptr,
            is_local ? nullptr : pools.global_k_cache,
            is_local ? nullptr : pools.global_v_cache,
            d_block_tables, d_state_slots, d_prefix_lens,
            ws.splitk_out, ws.splitk_lse, ws.attn_out,
            B, max_blocks_per_seq, max_seq_len_hint, is_local, stream);

        gemm_bf16_tn_mtp(target.ctx.cublas, ws.attn_out, lw.w_o, ws.sub_out, total_T, H, Q_DIM, stream);
        launch_fused_add_rmsnorm(ws.sub_out, ws.residual, lw.post_attention_layernorm, ws.norm_out, total_T, H, Inkling2Config::RMS_NORM_EPS, false, stream);

        gemm_bf16_tn_mtp(target.ctx.cublas, ws.norm_out, lw.w_gate_up, ws.gate_up_buf, total_T, 2 * INTER, H, stream);
        launch_silu_mul(ws.gate_up_buf, ws.mlp_mid, total_T, INTER, stream);
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.mlp_mid, lw.w_down, ws.sub_out, total_T, H, INTER, stream);
    }

    // 3) Final RMSNorm -> slice mask positions [1..7] -> base_logits via shared unembed_weight
    launch_fused_add_rmsnorm(ws.sub_out, ws.residual, weights.final_norm, ws.norm_out, total_T, H, Inkling2Config::RMS_NORM_EPS, false, stream);
    inkling2_mtp_slice_pred_launch(ws.norm_out, ws.pred_hidden, B, stream);
    gemm_bf16_tn_mtp(target.ctx.cublas, ws.pred_hidden, target.weights.unembed_weight, ws.base_logits, pred_T, V_UNPAD, H, stream);

    // 4) Autoregressive 7-step RNN Markov Head (exact match to Inkling2MTPHead!)
    CUDA_CHECK(cudaMemsetAsync(ws.rnn_state, 0, (size_t)B * R * sizeof(__nv_bfloat16), stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.prev_tok, d_anchor_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));

    for (int step = 0; step < GAMMA; ++step) {
        inkling2_mtp_rnn_inputs_launch(
            ws.rnn_state, ws.prev_tok, weights.markov_w1, ws.pred_hidden,
            pools.f_rnn_buf, d_state_slots, ws.rnn_in, step, B, stream);
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.rnn_in, weights.rnn_proj_w, ws.rnn_proj, B, 3 * R, 2 * R + 2 * H, stream);
        inkling2_mtp_rnn_gates_launch(ws.rnn_proj, weights.rnn_proj_b, ws.rnn_state, ws.rnn_latent, B, stream);
        inkling2_mtp_markov_step_logits_launch(
            ws.rnn_latent, weights.fold_weight, weights.fold_bias,
            ws.base_logits, ws.step_logits, step, B, stream);

        if (d_temperatures == nullptr) {
            launch_argmax(ws.step_logits, ws.next_tok, B, V_UNPAD, stream);
            inkling2_mtp_commit_greedy_step_launch(ws.next_tok, ws.prev_tok, d_out_candidates, step, B, stream);
        } else {
            launch_dflash_topk16(ws.step_logits, ws.step_topk_ids, ws.step_topk_vals, B, V_UNPAD, stream);
            inkling2_mtp_sample_step_top16_launch(
                ws.step_topk_ids, ws.step_topk_vals, d_temperatures, d_greedy_mask, d_uniforms,
                ws.topk_ids, ws.q_rows, ws.prev_tok, d_out_candidates, step, B, stream);
        }
    }
}

void Inkling2MTPModel::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (!initialized || dst_slot == src_slot) return;
    size_t swa_elems = (size_t)Inkling2Config::MTP_SWA_WINDOW * Inkling2Config::KV_DIM;
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(
            pools.swa_k_cache[i] + (size_t)dst_slot * swa_elems,
            pools.swa_k_cache[i] + (size_t)src_slot * swa_elems,
            swa_elems * 2, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            pools.swa_v_cache[i] + (size_t)dst_slot * swa_elems,
            pools.swa_v_cache[i] + (size_t)src_slot * swa_elems,
            swa_elems * 2, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        pools.f_rnn_buf + (size_t)dst_slot * Inkling2Config::HIDDEN_SIZE,
        pools.f_rnn_buf + (size_t)src_slot * Inkling2Config::HIDDEN_SIZE,
        Inkling2Config::HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, stream));
}

void Inkling2MTPModel::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    if (!initialized) return;
    inkling2_mtp_copy_global_kv_block_launch(pools.global_k_cache, pools.global_v_cache, dst_block, src_block, stream);
}

void Inkling2MTPModel::destroy() {
    ws.arena.release();
    pools.arena.release();
    weights.arena.release();
    initialized = false;
}

} // namespace amperegen
