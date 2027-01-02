#include "model/dflash_model.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "model/muse_glimmer_model.hpp"
#include "model/qwen4_model.hpp"
#include "weights/weight_backend.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace amperegen {

namespace {

inline void dflash_bf16_linear(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(X, W, Y, nullptr, M, N, K, stream);
    } else {
        launch_bf16_linear(cublas, X, W, Y, M, N, K, stream, false);
    }
}

inline void dflash_nvfp4_linear(
    cublasHandle_t cublas,
    const MuseGlimmerNvfp4Fused& m,
    const __nv_bfloat16* X,
    __nv_bfloat16* Y,
    int M,
    bool all_normal_scales,
    __nv_bfloat16* bf16_scratch,
    size_t bf16_scratch_bytes,
    cudaStream_t stream
) {
    if (M <= 0) return;
    if (m.m16n8k64_layout) {
        launch_muse_nvfp4_gemm_sm120(
            X, m.u8, m.scale, m.tile_s2, Y,
            M, (int)m.N, (int)m.K, stream);
        return;
    }
    if (M <= 32) {
        launch_muse_nvfp4_gemm(
            X, m.u8, m.scale, m.tile_s2, Y,
            M, (int)m.N, (int)m.K, all_normal_scales, stream);
        return;
    }
    const size_t N = m.N;
    const size_t K = m.K;
    const size_t KT = K / 64;
    const size_t scratch_elems = bf16_scratch_bytes / sizeof(__nv_bfloat16);
    if (N * K <= scratch_elems) {
        size_t tile_begin = 0;
        for (const auto& s : m.sources) {
            qwen4_dequant_nvfp4_matrix_launch(
                m.u8 + tile_begin * 512, m.scale + tile_begin * 64,
                s.scale2, bf16_scratch + s.row_begin * K,
                (int)s.rows, (int)K, stream);
            tile_begin += (s.rows / 16) * KT;
        }
        launch_bf16_linear(cublas, X, bf16_scratch, Y, M, (int)N, (int)K, stream, false);
        return;
    }

    const size_t max_rows = (scratch_elems / K) & ~15ULL;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;
    size_t tile_begin = 0;
    for (const auto& s : m.sources) {
        size_t done = 0;
        while (done < s.rows) {
            const size_t chunk = std::min(max_rows, s.rows - done);
            const size_t t_off = tile_begin + (done / 16) * KT;
            qwen4_dequant_nvfp4_matrix_launch(
                m.u8 + t_off * 512, m.scale + t_off * 64,
                s.scale2, bf16_scratch, (int)chunk, (int)K, stream);
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)chunk, M, (int)K,
                &alpha,
                bf16_scratch, CUDA_R_16BF, (int)K,
                X, CUDA_R_16BF, (int)K,
                &beta,
                Y + s.row_begin + done, CUDA_R_16BF, (int)N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            done += chunk;
        }
        tile_begin += (s.rows / 16) * KT;
    }
}

inline DFlash2TargetView make_muse_target_view(MuseGlimmerModel& target, const DraftWorkspace& dws) {
    DFlash2TargetView tv;
    tv.cublas = target.ctx.cublas;
    const auto& mc = target.weights.cfg;

    // Muse Glimmer DFlash-2: target.embed_tokens is MuseGlimmerTextNormedEmbedding (norm ON),
    // while CandidateSelector consumes raw target.lm_head logits (softcap OFF -> 10.9 vs 6.7 accept_len!).
    const char* env_ne = std::getenv("AMPEREGEN_MUSE_DFLASH_NORM_EMBED");
    tv.norm_embed = !(env_ne && std::strcmp(env_ne, "0") == 0);
    tv.embed_rms_eps = mc.rms_norm_eps;

    const char* env_sc = std::getenv("AMPEREGEN_MUSE_DFLASH_SOFTCAP");
    const bool use_softcap = (env_sc && std::strcmp(env_sc, "1") == 0);
    tv.lm_output_multiplier = use_softcap ? mc.output_multiplier : 1.0f;
    tv.lm_logit_softcap = use_softcap ? mc.final_logit_softcapping : 0.0f;

    if (target.weights.nvfp4_packed) {
        tv.embed_u8 = target.weights.nvfp4.embed_u8;
        tv.embed_scale = target.weights.nvfp4.embed_scale;
        tv.embed_scale2 = target.weights.nvfp4.embed_scale2;
        tv.lm_head_nvfp4 = &target.weights.nvfp4.lm_head;
        tv.lm_head_nvfp4_normal_scales = target.weights.nvfp4.all_normal_scales;
        tv.d_bf16_w_scratch = target.weights.nvfp4.scratch;
        tv.d_bf16_w_scratch_bytes = target.weights.nvfp4.scratch_bytes;
    } else {
        tv.embed_tokens = target.weights.embed_tokens;
        tv.lm_head_bf16 = target.weights.lm_head;
        tv.d_bf16_w_scratch = dws.d_bf16_w_scratch;
        tv.d_bf16_w_scratch_bytes = dws.d_bf16_w_scratch_bytes;
    }
    tv.d_splitk_scratch = dws.d_splitk_scratch;
    return tv;
}

} // namespace

void DFlash2Model::init_common(
    const std::string& draft_dir,
    bool quantize_to_fp8,
    int max_slots,
    int max_bs,
    int max_block_size,
    int max_rope_pos,
    bool alloc_quant_scratch,
    size_t nvfp4_tile_scratch_bytes,
    cudaStream_t stream
) {
    load_draft_weights(draft_dir, weights, quantize_to_fp8, stream);
    bf16_gemm_ensure_scratch();
    if (weights.use_nvfp4) {
        muse_nvfp4_ensure_scratch();
    }
    const auto& spec = weights.spec;

    const int H = spec.hidden_size;
    const int I = spec.intermediate_size;
    const int Q_DIM = spec.q_dim();
    const int KV_DIM = spec.kv_dim();
    const int QKV_DIM = spec.qkv_dim();
    const int CONV_PROJ_OUT = spec.conv_proj_out();
    const int VOCAB = spec.vocab_size;

    // 1) Draft KV ring-buffer pool: [max_slots, SLIDING_WINDOW, num_kv_heads, head_dim] BF16 x 2 x num_layers
    kv_pool.max_slots = max_slots;
    size_t elems_per_layer = (size_t)max_slots * spec.sliding_window * spec.num_kv_heads * spec.head_dim;
    size_t kv_bytes = (size_t)spec.num_layers * 2 * elems_per_layer * 2 + 16ULL * 1024 * 1024;
    kv_pool.arena.init(kv_bytes);
    for (int L = 0; L < spec.num_layers; ++L) {
        kv_pool.k_cache[L] = kv_pool.arena.alloc_typed<__nv_bfloat16>(elems_per_layer);
        kv_pool.v_cache[L] = kv_pool.arena.alloc_typed<__nv_bfloat16>(elems_per_layer);
    }

    // 2) Draft workspace
    ws.max_ctx_tokens = spec.sliding_window;
    ws.max_draft_tokens = max_bs * max_block_size;
    ws.max_rope_pos = max_rope_pos;
    int max_pred_tokens = std::max(1, max_bs * (max_block_size - 1));

    const size_t max_layer_N = (size_t)std::max({2 * I, QKV_DIM, H});
    const size_t max_draft_w_elems = std::max({
        (size_t)H * spec.fc_in_dim(),
        (size_t)(2 * I) * H,
        (size_t)QKV_DIM * H
    });

    size_t ws_bytes = 0;
    ws_bytes += (size_t)ws.max_ctx_tokens * H * 2 * 2;                     // ctx_hidden, ctx_norm
    ws_bytes += (size_t)ws.max_ctx_tokens * (2 * KV_DIM) * 2;              // ctx_kv
    ws_bytes += (size_t)ws.max_draft_tokens * H * 2 * 4;                   // residual, norm_out, conv_buf, sub_out
    ws_bytes += (size_t)ws.max_draft_tokens * CONV_PROJ_OUT * 2;           // conv_delta
    ws_bytes += (size_t)ws.max_draft_tokens * QKV_DIM * 2;                 // qkv_buf
    ws_bytes += (size_t)ws.max_draft_tokens * Q_DIM * 2;                   // attn_out
    ws_bytes += (size_t)ws.max_draft_tokens * (2 * I) * 2;                 // gate_up_buf
    ws_bytes += (size_t)ws.max_draft_tokens * I * 2;                       // mlp_mid
    ws_bytes += (size_t)max_pred_tokens * H * 2;                           // pred_hidden
    ws_bytes += (size_t)max_pred_tokens * spec.selector_rank * 2;          // proj_hidden
    ws_bytes += (size_t)max_pred_tokens * VOCAB * 2;                       // cand_logits
    ws_bytes += (size_t)max_pred_tokens * spec.selector_top_k * 12;        // topk_ids + topk_vals + q_rows
    ws_bytes += (size_t)max_pred_tokens * 256 * 8;                         // topk_partial_ids + topk_partial_vals
    ws_bytes += (size_t)ws.max_draft_tokens * spec.num_q_heads * 16 * 128 * 4; // attn_split_out
    ws_bytes += (size_t)ws.max_draft_tokens * spec.num_q_heads * 16 * 2 * 4;   // attn_split_lse
    ws_bytes += (size_t)max_rope_pos * 64 * 4 * 2;                         // RoPE cos/sin
    if (alloc_quant_scratch) {
        ws_bytes += (size_t)8 * 32 * max_layer_N * sizeof(float);          // d_splitk_scratch
        ws_bytes += max_draft_w_elems * sizeof(__nv_bfloat16);             // d_bf16_w_scratch
    } else if (nvfp4_tile_scratch_bytes > 0) {
        ws_bytes += nvfp4_tile_scratch_bytes;
    }
    ws_bytes += 32ULL * 1024 * 1024;

    ws.arena.init(ws_bytes);
    ws.ctx_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_ctx_tokens * H);
    ws.ctx_norm = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_ctx_tokens * H);
    ws.ctx_kv = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_ctx_tokens * (2 * KV_DIM));

    ws.residual = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * H);
    ws.norm_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * H);
    ws.conv_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * H);
    ws.conv_delta = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * CONV_PROJ_OUT);
    ws.sub_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * H);
    ws.qkv_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * QKV_DIM);
    ws.attn_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * Q_DIM);
    ws.gate_up_buf = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * (2 * I));
    ws.mlp_mid = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_draft_tokens * I);

    ws.pred_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_pred_tokens * H);
    ws.proj_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_pred_tokens * spec.selector_rank);
    ws.cand_logits = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_pred_tokens * VOCAB);
    ws.topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_pred_tokens * spec.selector_top_k);
    ws.topk_vals = ws.arena.alloc_typed<float>((size_t)max_pred_tokens * spec.selector_top_k);
    ws.topk_partial_ids = ws.arena.alloc_typed<int32_t>((size_t)max_pred_tokens * 256);
    ws.topk_partial_vals = ws.arena.alloc_typed<float>((size_t)max_pred_tokens * 256);
    ws.q_rows = ws.arena.alloc_typed<float>((size_t)max_pred_tokens * spec.selector_top_k);
    ws.attn_split_out = ws.arena.alloc_typed<float>((size_t)ws.max_draft_tokens * spec.num_q_heads * 16 * 128);
    ws.attn_split_lse = ws.arena.alloc_typed<float>((size_t)ws.max_draft_tokens * spec.num_q_heads * 16 * 2);

    ws.rope_cos = ws.arena.alloc_typed<float>((size_t)max_rope_pos * 64);
    ws.rope_sin = ws.arena.alloc_typed<float>((size_t)max_rope_pos * 64);
    if (alloc_quant_scratch) {
        ws.d_splitk_scratch = ws.arena.alloc_typed<float>((size_t)8 * 32 * max_layer_N);
        ws.d_bf16_w_scratch = ws.arena.alloc_typed<__nv_bfloat16>(max_draft_w_elems);
        ws.d_bf16_w_scratch_bytes = max_draft_w_elems * sizeof(__nv_bfloat16);
    } else if (nvfp4_tile_scratch_bytes > 0) {
        ws.d_bf16_w_scratch = ws.arena.alloc_typed<__nv_bfloat16>(nvfp4_tile_scratch_bytes / sizeof(__nv_bfloat16));
        ws.d_bf16_w_scratch_bytes = nvfp4_tile_scratch_bytes;
    }

    launch_init_rope_table(
        ws.rope_cos, ws.rope_sin,
        max_rope_pos,
        spec.head_dim,
        spec.rope_theta,
        stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void DFlash2Model::init(
    const std::string& draft_dir,
    bool quantize_to_fp8,
    int max_slots,
    int max_bs,
    int max_block_size,
    cudaStream_t stream
) {
    init_common(
        draft_dir, quantize_to_fp8, max_slots, max_bs, max_block_size,
        Qwen35Config::MAX_POSITION_EMBEDDINGS, /*alloc_quant_scratch=*/false, 0, stream);
    fprintf(stderr, "[dflash] Initialized: KV pool=%d slots (%.2f GB), WS=%.2f GB\n",
            max_slots, kv_pool.arena.used() / 1e9, ws.arena.used() / 1e9);
}

void DFlash2Model::init_for_qwen4(
    const std::string& draft_dir,
    Qwen4Model& target,
    bool quantize_to_fp8,
    bool build_quant_lm_head,
    int max_slots,
    int max_bs,
    int max_block_size,
    int max_rope_pos,
    cudaStream_t stream
) {
    init_common(
        draft_dir, quantize_to_fp8, max_slots, max_bs, max_block_size,
        max_rope_pos, /*alloc_quant_scratch=*/true, 0, stream);

    const auto& spec = weights.spec;
    if (spec.hidden_size != Qwen4Config::HIDDEN_SIZE ||
        spec.vocab_size != Qwen4Config::VOCAB_SIZE ||
        spec.num_capture_layers != Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS) {
        throw std::runtime_error(
            "DFlash2 checkpoint in " + draft_dir + " does not match Qwen4-35B-A3B (got H=" +
            std::to_string(spec.hidden_size) + ", vocab=" + std::to_string(spec.vocab_size) +
            ", captures=" + std::to_string(spec.num_capture_layers) + ")");
    }

    // Build lossless draft-only quantized lm_head from target's BF16 lm_head, or share target's FP8 lm_head
    // (0 extra VRAM in Qwen4 dense_fp8 mode!).
    const char* lm_mode_env = std::getenv("AMPEREGEN_QWEN4_DFLASH_LM_HEAD");
    std::string lm_mode = build_quant_lm_head
        ? ((lm_mode_env && lm_mode_env[0]) ? std::string(lm_mode_env) : std::string("int4"))
        : std::string("bf16");
    const char* draft_lm_label = "bf16";
    if (target.weights.lm_head == nullptr && target.weights.lm_head_fitq.valid()) {
        draft_lm_label = "shared-fitq2";
    } else if (target.weights.lm_head == nullptr && target.weights.lm_head_fp8.valid()) {
        draft_lm_label = "shared-fp8";
    } else if (lm_mode != "bf16" && target.weights.lm_head != nullptr) {
        const char* want_id = (lm_mode == "fp8") ? "qwen_fp8" : "redhat_int4";
        const WeightBackend* qb = WeightRegistry::find(want_id);
        if (!qb && lm_mode != "fp8") qb = WeightRegistry::find("qwen_fp8");
        if (qb) {
            constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;
            constexpr int H = Qwen4Config::HIDDEN_SIZE;
            size_t lm_arena_bytes = (std::string(qb->id()) == "qwen_fp8")
                ? ((size_t)VOCAB * H + 8ULL * 1024 * 1024)
                : ((size_t)VOCAB * (H / 2) + (size_t)VOCAB * (H / 128) * 2 + 8ULL * 1024 * 1024);
            draft_lm_arena.init(lm_arena_bytes);
            if (qb->quantize_from_bf16_device(target.weights.lm_head, VOCAB, H, draft_lm_arena, draft_lm_head, stream)) {
                draft_lm_label = (std::string(qb->id()) == "qwen_fp8") ? "fp8" : "int4";
            } else {
                draft_lm_arena.release();
                draft_lm_head = {};
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    fprintf(stderr,
            "[dflash] Ready (Qwen4): weights=%.2f GB | draft_lm=%s (%.2f GB) | KV pool=%d slots (%.2f GB) | WS=%.2f GB\n",
            weights.arena.used() / 1e9, draft_lm_label, draft_lm_arena.used() / 1e9,
            max_slots, kv_pool.arena.used() / 1e9, ws.arena.used() / 1e9);
}

void DFlash2Model::init_for_muse_glimmer(
    const std::string& draft_dir,
    MuseGlimmerModel& target,
    bool quantize_to_fp8,
    int max_slots,
    int max_bs,
    int max_block_size,
    int max_rope_pos,
    cudaStream_t stream
) {
    // If target is BF16 (no target NVFP4 scratch), allocate a 128 MiB BF16 tile scratch for NVFP4 draft prefill.
    const size_t own_nvfp4_scratch = target.weights.nvfp4_packed ? 0ULL : (128ULL * 1024 * 1024);
    init_common(
        draft_dir, quantize_to_fp8, max_slots, max_bs, max_block_size,
        max_rope_pos, /*alloc_quant_scratch=*/false, own_nvfp4_scratch, stream);

    const auto& spec = weights.spec;
    const auto& mc = target.weights.cfg;
    if (spec.hidden_size != mc.hidden_size ||
        spec.vocab_size != mc.vocab_size) {
        throw std::runtime_error(
            "DFlash2 checkpoint in " + draft_dir + " does not match MuseGlimmer (got H=" +
            std::to_string(spec.hidden_size) + ", vocab=" + std::to_string(spec.vocab_size) + ")");
    }

    const char* draft_fmt = weights.use_nvfp4 ? "nvfp4" : (weights.use_fp8 ? "fp8" : "bf16");
    const char* lm_fmt = target.weights.nvfp4_packed ? "shared-nvfp4" : "shared-bf16";
    fprintf(stderr,
            "[dflash] Ready (MuseGlimmer): weights=%s (%.2f GB) | draft_lm=%s | block_size=%d | KV pool=%d slots (%.2f GB) | WS=%.2f GB\n",
            draft_fmt, weights.arena.used() / 1e9, lm_fmt, spec.block_size,
            max_slots, kv_pool.arena.used() / 1e9, ws.arena.used() / 1e9);
}

void DFlash2Model::materialize_context_kv_impl(
    const DFlash2TargetView& tv,
    const __nv_bfloat16* d_aux_hidden,
    const int32_t* d_positions,
    const int32_t* d_draft_slots,
    int num_tokens,
    cudaStream_t stream,
    const int32_t* d_commit_lens,
    int block_size
) {
    if (num_tokens <= 0) return;
    const auto& spec = weights.spec;
    const int H = spec.hidden_size;
    const int FC_IN = spec.fc_in_dim();
    const int KV_DIM2 = spec.kv_dim() * 2;

    // Process in chunks of <= ws.max_ctx_tokens (2048)
    for (int off = 0; off < num_tokens; off += ws.max_ctx_tokens) {
        int chunk = std::min(ws.max_ctx_tokens, num_tokens - off);
        const __nv_bfloat16* aux_c = d_aux_hidden + (size_t)off * FC_IN;
        const int32_t* pos_c = d_positions + off;
        const int32_t* slot_c = d_draft_slots + off;

        // 1) fc: [chunk, fc_in_dim] -> [chunk, H], then plain RMSNorm (hidden_norm)!
        if (weights.use_nvfp4) {
            dflash_nvfp4_linear(
                tv.cublas, weights.fc_nvfp4, aux_c, ws.ctx_hidden,
                chunk, weights.nvfp4_all_normal_scales,
                tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
        } else if (weights.use_fp8) {
            launch_quant_linear(
                tv.cublas, aux_c, weights.fc_fp8, ws.ctx_hidden,
                tv.d_splitk_scratch, tv.d_bf16_w_scratch, chunk, stream);
        } else {
            dflash_bf16_linear(
                tv.cublas, aux_c, weights.fc_bf16, ws.ctx_hidden,
                chunk, H, FC_IN, stream);
        }
        launch_rmsnorm(ws.ctx_hidden, weights.hidden_norm, ws.ctx_norm, chunk, H, spec.rms_eps, false, stream);

        // 2) For each draft layer: kv_proj_only -> plain k_norm -> RoPE -> ring-buffer store!
        for (int L = 0; L < spec.num_layers; ++L) {
            const auto& lw = weights.layers[L];
            if (weights.use_nvfp4) {
                dflash_nvfp4_linear(
                    tv.cublas, lw.kv_only_nvfp4, ws.ctx_norm, ws.ctx_kv,
                    chunk, weights.nvfp4_all_normal_scales,
                    tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
            } else if (weights.use_fp8) {
                launch_quant_linear(
                    tv.cublas, ws.ctx_norm, lw.kv_only_fp8, ws.ctx_kv,
                    tv.d_splitk_scratch, tv.d_bf16_w_scratch, chunk, stream);
            } else {
                dflash_bf16_linear(
                    tv.cublas, ws.ctx_norm, lw.kv_only_bf16, ws.ctx_kv,
                    chunk, KV_DIM2, H, stream);
            }
            launch_dflash_append_ctx_kv(
                ws.ctx_kv, lw.k_norm, ws.rope_cos, ws.rope_sin, pos_c, slot_c,
                (off == 0) ? d_commit_lens : nullptr,
                kv_pool.k_cache[L], kv_pool.v_cache[L], chunk, block_size, spec.rms_eps, stream,
                spec.num_kv_heads);
        }
    }
}

void DFlash2Model::materialize_context_kv(
    Qwen35Model& target,
    const __nv_bfloat16* d_aux_hidden,
    const int32_t* d_positions,
    const int32_t* d_draft_slots,
    int num_tokens,
    cudaStream_t stream,
    const int32_t* d_commit_lens,
    int block_size
) {
    DFlash2TargetView tv;
    tv.cublas = target.ctx.cublas;
    tv.embed_tokens = target.weights.embed_tokens;
    tv.lm_head_bf16 = target.weights.lm_head;
    tv.lm_head_quant = target.weights.has_fp8_lm_head ? &target.weights.lm_head_fp8 : nullptr;
    tv.d_splitk_scratch = target.ws.d_splitk_scratch;
    tv.d_bf16_w_scratch = target.ws.d_bf16_w_scratch;
    materialize_context_kv_impl(tv, d_aux_hidden, d_positions, d_draft_slots, num_tokens, stream, d_commit_lens, block_size);
}

void DFlash2Model::materialize_context_kv(
    Qwen4Model& target,
    const __nv_bfloat16* d_aux_hidden,
    const int32_t* d_positions,
    const int32_t* d_draft_slots,
    int num_tokens,
    cudaStream_t stream,
    const int32_t* d_commit_lens,
    int block_size
) {
    DFlash2TargetView tv;
    tv.cublas = target.ctx.cublas;
    tv.embed_tokens = target.weights.embed_tokens;
    tv.embed_int8row = target.weights.embed_int8row.valid() ? &target.weights.embed_int8row : nullptr;
    tv.lm_head_bf16 = target.weights.lm_head;
    tv.lm_head_quant = draft_lm_head.valid()
        ? &draft_lm_head
        : (target.weights.lm_head_fp8.valid() ? &target.weights.lm_head_fp8 : nullptr);
    tv.lm_head_fitq = (!draft_lm_head.valid() && target.weights.lm_head_fitq.valid())
        ? &target.weights.lm_head_fitq : nullptr;
    tv.fitq_act = target.weights.is_fitq ? &target.ws.fitq_act : nullptr;
    tv.d_splitk_scratch = ws.d_splitk_scratch;
    tv.d_bf16_w_scratch = ws.d_bf16_w_scratch;
    materialize_context_kv_impl(tv, d_aux_hidden, d_positions, d_draft_slots, num_tokens, stream, d_commit_lens, block_size);
}

void DFlash2Model::materialize_context_kv(
    MuseGlimmerModel& target,
    const __nv_bfloat16* d_aux_hidden,
    const int32_t* d_positions,
    const int32_t* d_draft_slots,
    int num_tokens,
    cudaStream_t stream,
    const int32_t* d_commit_lens,
    int block_size
) {
    DFlash2TargetView tv = make_muse_target_view(target, ws);
    materialize_context_kv_impl(tv, d_aux_hidden, d_positions, d_draft_slots, num_tokens, stream, d_commit_lens, block_size);
}

void DFlash2Model::propose_candidates_impl(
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
    float draft_conf_thresh,
    int32_t* d_out_verify_len
) {
    const auto& spec = weights.spec;
    const int H = spec.hidden_size;
    const int I = spec.intermediate_size;
    const int Q_DIM = spec.q_dim();
    const int QKV_DIM = spec.qkv_dim();
    const int CONV_PROJ_OUT = spec.conv_proj_out();
    const int VOCAB = spec.vocab_size;

    int total_T = B * block_size;
    int num_pred = block_size - 1;
    int pred_T = B * num_pred;

    // 1) Build draft block inputs [anchor, MASK, ..., MASK] and positions [prefix_len + 0..block_size-1]
    launch_prepare_draft_block(
        d_anchor_ids, d_prefix_lens,
        d_draft_block_ids_scratch, d_draft_positions_scratch,
        B, block_size, spec.mask_token_id, stream);

    // 2) Embed using shared target embed_tokens!
    if (tv.embed_int8row != nullptr && tv.embed_int8row->valid()) {
        fitq_embed_int8row_lookup_launch(
            d_draft_block_ids_scratch, *tv.embed_int8row, ws.residual, total_T, stream);
    } else if (tv.embed_u8 != nullptr) {
        launch_muse_nvfp4_embed_lookup(
            d_draft_block_ids_scratch, tv.embed_u8, tv.embed_scale, tv.embed_scale2,
            ws.residual, total_T, H, VOCAB, tv.norm_embed, tv.embed_rms_eps, stream);
    } else if (tv.norm_embed) {
        launch_muse_normed_embed_lookup(
            d_draft_block_ids_scratch, tv.embed_tokens,
            ws.residual, total_T, H, VOCAB, tv.embed_rms_eps, stream);
    } else {
        launch_embed_lookup(
            d_draft_block_ids_scratch, tv.embed_tokens,
            ws.residual, total_T, H, stream);
    }

    // 3) DFlashDecoderLayers (plain RMSNorm, dynamic 2-tap grouped conv on attn & MLP, sliding attn!)
    for (int L = 0; L < spec.num_layers; ++L) {
        const auto& lw = weights.layers[L];

        // Input plain RMSNorm (fused with previous layer's residual add for L > 0!)
        if (L == 0) {
            launch_rmsnorm(ws.residual, lw.input_layernorm, ws.norm_out, total_T, H, spec.rms_eps, false, stream);
        } else {
            launch_fused_add_rmsnorm(ws.sub_out, ws.residual, lw.input_layernorm, ws.norm_out, total_T, H, spec.rms_eps, false, stream);
        }

        // Attention grouped conv prepare
        dflash_bf16_linear(tv.cublas, ws.norm_out, lw.attn_conv_proj, ws.conv_delta, total_T, CONV_PROJ_OUT, H, stream);
        launch_dflash_grouped_conv(ws.norm_out, ws.conv_delta, lw.attn_conv_base, ws.conv_buf, B, block_size, 0, stream, H);

        // QKV proj + plain QK-norm + full 128-dim RoPE + sliding attention (bidirectional or causal) + O proj
        if (weights.use_nvfp4) {
            dflash_nvfp4_linear(
                tv.cublas, lw.qkv_nvfp4, ws.conv_buf, ws.qkv_buf, total_T,
                weights.nvfp4_all_normal_scales, tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
        } else if (weights.use_fp8) {
            launch_quant_linear(tv.cublas, ws.conv_buf, lw.qkv_fp8, ws.qkv_buf, tv.d_splitk_scratch, tv.d_bf16_w_scratch, total_T, stream);
        } else {
            dflash_bf16_linear(tv.cublas, ws.conv_buf, lw.qkv_bf16, ws.qkv_buf, total_T, QKV_DIM, H, stream);
        }
        launch_dflash_qk_norm_rope(
            ws.qkv_buf, lw.q_norm, lw.k_norm, ws.rope_cos, ws.rope_sin,
            d_draft_positions_scratch, total_T, spec.rms_eps, stream,
            spec.num_q_heads, spec.num_kv_heads);
        launch_dflash_bidirectional_attn(
            ws.qkv_buf, kv_pool.k_cache[L], kv_pool.v_cache[L], d_draft_slots, d_prefix_lens,
            ws.attn_out, ws.attn_split_out, ws.attn_split_lse, B, block_size, stream,
            spec.num_q_heads, spec.num_kv_heads, spec.is_causal);
        if (weights.use_nvfp4) {
            dflash_nvfp4_linear(
                tv.cublas, lw.o_nvfp4, ws.attn_out, ws.conv_buf, total_T,
                weights.nvfp4_all_normal_scales, tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
        } else if (weights.use_fp8) {
            launch_quant_linear(tv.cublas, ws.attn_out, lw.o_fp8, ws.conv_buf, tv.d_splitk_scratch, tv.d_bf16_w_scratch, total_T, stream);
        } else {
            dflash_bf16_linear(tv.cublas, ws.attn_out, lw.o_bf16, ws.conv_buf, total_T, H, Q_DIM, stream);
        }

        // Attention grouped conv finish (side = 1 -> base_kernel + 2 * H)
        launch_dflash_grouped_conv(ws.conv_buf, ws.conv_delta, lw.attn_conv_base + 2 * H, ws.sub_out, B, block_size, 1, stream, H);

        // Post-attention residual add + plain RMSNorm
        launch_fused_add_rmsnorm(ws.sub_out, ws.residual, lw.post_attention_layernorm, ws.norm_out, total_T, H, spec.rms_eps, false, stream);

        // MLP grouped conv prepare
        dflash_bf16_linear(tv.cublas, ws.norm_out, lw.mlp_conv_proj, ws.conv_delta, total_T, CONV_PROJ_OUT, H, stream);
        launch_dflash_grouped_conv(ws.norm_out, ws.conv_delta, lw.mlp_conv_base, ws.conv_buf, B, block_size, 0, stream, H);

        // MLP SwiGLU
        if (weights.use_nvfp4) {
            dflash_nvfp4_linear(
                tv.cublas, lw.gate_up_nvfp4, ws.conv_buf, ws.gate_up_buf, total_T,
                weights.nvfp4_all_normal_scales, tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
        } else if (weights.use_fp8) {
            launch_quant_linear(tv.cublas, ws.conv_buf, lw.gate_up_fp8, ws.gate_up_buf, tv.d_splitk_scratch, tv.d_bf16_w_scratch, total_T, stream);
        } else {
            dflash_bf16_linear(tv.cublas, ws.conv_buf, lw.gate_up_bf16, ws.gate_up_buf, total_T, I * 2, H, stream);
        }
        launch_silu_mul(ws.gate_up_buf, ws.mlp_mid, total_T, I, stream);
        if (weights.use_nvfp4) {
            dflash_nvfp4_linear(
                tv.cublas, lw.down_nvfp4, ws.mlp_mid, ws.conv_buf, total_T,
                weights.nvfp4_all_normal_scales, tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
        } else if (weights.use_fp8) {
            launch_quant_linear(tv.cublas, ws.mlp_mid, lw.down_fp8, ws.conv_buf, tv.d_splitk_scratch, tv.d_bf16_w_scratch, total_T, stream);
        } else {
            dflash_bf16_linear(tv.cublas, ws.mlp_mid, lw.down_bf16, ws.conv_buf, total_T, H, I, stream);
        }

        // MLP grouped conv finish (side = 1)
        launch_dflash_grouped_conv(ws.conv_buf, ws.conv_delta, lw.mlp_conv_base + 2 * H, ws.sub_out, B, block_size, 1, stream, H);
    }

    // 4) Final residual add + plain RMSNorm
    launch_fused_add_rmsnorm(ws.sub_out, ws.residual, weights.final_norm, ws.norm_out, total_T, H, spec.rms_eps, false, stream);

    // 5) Slice predicted slots [:, 1:, :] -> pred_hidden [B * num_pred, H]
    launch_slice_pred_hidden(ws.norm_out, ws.pred_hidden, B, block_size, stream, H);

    // 6) Unary logits via shared target lm_head (with optional Muse Glimmer softcap)
    if (tv.lm_head_nvfp4 != nullptr) {
        dflash_nvfp4_linear(
            tv.cublas, *tv.lm_head_nvfp4, ws.pred_hidden, ws.cand_logits, pred_T,
            tv.lm_head_nvfp4_normal_scales, tv.d_bf16_w_scratch, tv.d_bf16_w_scratch_bytes, stream);
    } else if (tv.lm_head_fitq != nullptr && tv.lm_head_fitq->valid() && tv.fitq_act != nullptr) {
        fitq_linear_launch(
            ws.pred_hidden, *tv.lm_head_fitq, ws.cand_logits, *tv.fitq_act, pred_T, stream, 0, tv.cublas);
    } else if (tv.lm_head_quant && tv.lm_head_quant->valid() && pred_T <= 64) {
        launch_quant_linear(
            tv.cublas, ws.pred_hidden, *tv.lm_head_quant, ws.cand_logits,
            tv.d_splitk_scratch, tv.d_bf16_w_scratch, pred_T, stream);
    } else {
        dflash_bf16_linear(
            tv.cublas, ws.pred_hidden, tv.lm_head_bf16, ws.cand_logits,
            pred_T, VOCAB, H, stream);
    }
    if (tv.lm_logit_softcap > 0.0f) {
        launch_muse_logit_softcap(ws.cand_logits, pred_T, VOCAB, tv.lm_output_multiplier, tv.lm_logit_softcap, stream);
    }

    // 7) Exact Top-16 unary candidates + hidden projection (H->256) + CandidateSelector walk!
    launch_dflash_topk16(
        ws.cand_logits, ws.topk_ids, ws.topk_vals, pred_T, VOCAB, stream,
        ws.topk_partial_ids, ws.topk_partial_vals);
    dflash_bf16_linear(
        tv.cublas, ws.pred_hidden, weights.selector_hidden_proj, ws.proj_hidden,
        pred_T, spec.selector_rank, H, stream);

    launch_dflash_selector_walk(
        ws.topk_ids, ws.topk_vals, ws.proj_hidden,
        weights.pred_codebook, weights.succ_codebook,
        d_anchor_ids, d_temperatures, d_greedy_mask, d_uniforms,
        d_out_candidates, (d_temperatures != nullptr) ? ws.q_rows : nullptr,
        B, block_size, stream, draft_conf_thresh, d_out_verify_len);
}

void DFlash2Model::propose_candidates(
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
    cudaStream_t stream
) {
    DFlash2TargetView tv;
    tv.cublas = target.ctx.cublas;
    tv.embed_tokens = target.weights.embed_tokens;
    tv.lm_head_bf16 = target.weights.lm_head;
    tv.lm_head_quant = target.weights.has_fp8_lm_head ? &target.weights.lm_head_fp8 : nullptr;
    tv.d_splitk_scratch = target.ws.d_splitk_scratch;
    tv.d_bf16_w_scratch = target.ws.d_bf16_w_scratch;
    propose_candidates_impl(
        tv, d_anchor_ids, d_prefix_lens, d_draft_slots,
        d_temperatures, d_greedy_mask, d_uniforms,
        d_draft_block_ids_scratch, d_draft_positions_scratch, d_out_candidates,
        B, block_size, stream);
}

void DFlash2Model::propose_candidates(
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
    float draft_conf_thresh,
    int32_t* d_out_verify_len
) {
    DFlash2TargetView tv;
    tv.cublas = target.ctx.cublas;
    tv.embed_tokens = target.weights.embed_tokens;
    tv.embed_int8row = target.weights.embed_int8row.valid() ? &target.weights.embed_int8row : nullptr;
    tv.lm_head_bf16 = target.weights.lm_head;
    tv.lm_head_quant = draft_lm_head.valid()
        ? &draft_lm_head
        : (target.weights.lm_head_fp8.valid() ? &target.weights.lm_head_fp8 : nullptr);
    tv.lm_head_fitq = (!draft_lm_head.valid() && target.weights.lm_head_fitq.valid())
        ? &target.weights.lm_head_fitq : nullptr;
    tv.fitq_act = target.weights.is_fitq ? &target.ws.fitq_act : nullptr;
    tv.d_splitk_scratch = ws.d_splitk_scratch;
    tv.d_bf16_w_scratch = ws.d_bf16_w_scratch;
    propose_candidates_impl(
        tv, d_anchor_ids, d_prefix_lens, d_draft_slots,
        d_temperatures, d_greedy_mask, d_uniforms,
        d_draft_block_ids_scratch, d_draft_positions_scratch, d_out_candidates,
        B, block_size, stream, draft_conf_thresh, d_out_verify_len);
}

void DFlash2Model::propose_candidates(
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
    cudaStream_t stream
) {
    DFlash2TargetView tv = make_muse_target_view(target, ws);
    propose_candidates_impl(
        tv, d_anchor_ids, d_prefix_lens, d_draft_slots,
        d_temperatures, d_greedy_mask, d_uniforms,
        d_draft_block_ids_scratch, d_draft_positions_scratch, d_out_candidates,
        B, block_size, stream);
}

void DFlash2Model::copy_kv_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (dst_slot == src_slot) return;
    const auto& spec = weights.spec;
    size_t slot_elems = (size_t)spec.sliding_window * spec.num_kv_heads * spec.head_dim;
    size_t slot_bytes = slot_elems * sizeof(__nv_bfloat16);
    for (int L = 0; L < spec.num_layers; ++L) {
        CUDA_CHECK(cudaMemcpyAsync(
            kv_pool.k_cache[L] + (size_t)dst_slot * slot_elems,
            kv_pool.k_cache[L] + (size_t)src_slot * slot_elems,
            slot_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            kv_pool.v_cache[L] + (size_t)dst_slot * slot_elems,
            kv_pool.v_cache[L] + (size_t)src_slot * slot_elems,
            slot_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void DFlash2Model::destroy() {
    draft_lm_arena.release();
    draft_lm_head = {};
    ws.arena.release();
    kv_pool.arena.release();
    weights.arena.release();
}

} // namespace amperegen
