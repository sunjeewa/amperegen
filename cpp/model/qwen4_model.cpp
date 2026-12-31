#include "model/qwen4_model.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/kernels.cuh"
#include "kernels/qwen4_vision.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace amperegen {

namespace {

struct Q4EventProf {
    struct Rec { cudaEvent_t a, b; double* dst; };
    std::vector<Rec> recs;
    cudaStream_t st = nullptr;
    void begin(cudaStream_t s) { recs.clear(); st = s; }
    cudaEvent_t mark() {
        cudaEvent_t e;
        CUDA_CHECK(cudaEventCreate(&e));
        CUDA_CHECK(cudaEventRecord(e, st));
        return e;
    }
    void add(cudaEvent_t a, cudaEvent_t b, double* dst) { recs.push_back({a, b, dst}); }
    void flush() {
        if (recs.empty()) return;
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (auto& r : recs) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, r.a, r.b));
            *r.dst += (double)ms;
            cudaEventDestroy(r.a);
            cudaEventDestroy(r.b);
        }
        recs.clear();
    }
};

thread_local Q4EventProf* g_q4_prof = nullptr;

#define Q4_PROF_BEGIN(dst_ptr, st_expr) \
    cudaEvent_t _q4_ev0 = nullptr; \
    if (g_q4_prof && (dst_ptr)) _q4_ev0 = g_q4_prof->mark();
#define Q4_PROF_END(dst_ptr) \
    if (_q4_ev0) { cudaEvent_t _q4_ev1 = g_q4_prof->mark(); g_q4_prof->add(_q4_ev0, _q4_ev1, (dst_ptr)); }

void gemm_bf16_tn(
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

void gemm_bf16_tn_strided(
    cublasHandle_t cublas,
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    int ld_c,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 16 && (K & 63) == 0) {
        bf16_tc_gemm_tn_launch(A, B, C, nullptr, M, N, K, stream, false, 0.0f, 1, ld_c);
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
        C, CUDA_R_16BF, ld_c,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void q4_dense_linear(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_bf16,
    const QuantLinearWeight& W_fp8,
    const FitqLinearWeight& W_fitq,
    __nv_bfloat16* Y,
    Qwen4Workspace& ws,
    int M, int N, int K,
    cudaStream_t stream,
    int ld_y = 0
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (W_fitq.valid()) {
        fitq_linear_launch(X, W_fitq, Y, ws.fitq_act, M, stream, ld_y, cublas);
    } else if (W_fp8.valid()) {
        launch_quant_linear(cublas, X, W_fp8, Y, ws.d_fp8_splitk_scratch, ws.d_fp8_bf16_scratch, M, stream);
    } else if (ld_y > 0 && ld_y != N) {
        gemm_bf16_tn_strided(cublas, X, W_bf16, Y, M, N, K, ld_y, stream);
    } else {
        gemm_bf16_tn(cublas, X, W_bf16, Y, M, N, K, stream);
    }
}

void q4_fitq_linear_pair_strided(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const FitqLinearWeight& W1,
    const FitqLinearWeight& W2,
    __nv_bfloat16* Y1,
    __nv_bfloat16* Y2,
    FitqActScratch& scratch,
    int M,
    int ld_y,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const bool use_bf16_pf = (M >= 128 && cublas != nullptr && scratch.bf16_w_scratch != nullptr &&
                              scratch.x_rot_bf16 != nullptr &&
                              (size_t)W1.N * W1.K <= scratch.bf16_w_scratch_elems &&
                              (size_t)W2.N * W2.K <= scratch.bf16_w_scratch_elems);
    if (W1.K == W2.K && W1.rot_in == W2.rot_in && W1.in_signs == W2.in_signs &&
        W1.a8_block_size == W2.a8_block_size) {
        if (use_bf16_pf) {
            const __nv_bfloat16* xr = (W1.rot_in > 1) ? scratch.x_rot_bf16 : X;
            if (W1.rot_in > 1) {
                fitq_rot_in_bf16_launch(X, W1.in_signs, scratch.x_rot_bf16, M, W1.K, W1.rot_in, stream);
            }
            fitq_gemm_prefill_bf16_prerot_launch(cublas, xr, W1, Y1, scratch.bf16_w_scratch, M, stream, ld_y);
            fitq_gemm_prefill_bf16_prerot_launch(cublas, xr, W2, Y2, scratch.bf16_w_scratch, M, stream, ld_y);
            return;
        }
        fitq_rot_in_quant_a8_launch(
            X, W1.in_signs, scratch.a_i8, scratch.act_scale, scratch.act_wsum,
            M, W1.K, W1.rot_in, W1.a8_block_size, stream);
        fitq_gemm_prequant_launch(
            scratch.a_i8, scratch.act_scale, scratch.act_wsum, W1, Y1,
            scratch.splitk_buf, M, stream, ld_y, scratch.splitk_floats);
        fitq_gemm_prequant_launch(
            scratch.a_i8, scratch.act_scale, scratch.act_wsum, W2, Y2,
            scratch.splitk_buf, M, stream, ld_y, scratch.splitk_floats);
    } else {
        fitq_linear_launch(X, W1, Y1, scratch, M, stream, ld_y, cublas);
        fitq_linear_launch(X, W2, Y2, scratch, M, stream, ld_y, cublas);
    }
}

// Run QSA Q/K/V and optionally reuse the already-rotated input (A8 or BF16 prefill) across Q/K/V/index_qk_proj!
void q4_run_qsa_qkv(
    cublasHandle_t cublas,
    const __nv_bfloat16* X,
    const Qwen4QsaLayerWeights& qw,
    __nv_bfloat16* qsa_qkv,
    __nv_bfloat16* qsa_iqk, // optional: if non-null, also computes qsa_iqk reusing rotated input when signs match
    Qwen4Workspace& ws,
    int M,
    cudaStream_t stream
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int QKV = Qwen4Config::ATTN_QKV_DIM;
    constexpr int Q2  = Qwen4Config::ATTN_Q_DIM * 2; // 8192
    constexpr int KV  = Qwen4Config::ATTN_KV_DIM;    // 512
    const FitqLinearWeight* last_rot = nullptr;
    const bool bf16_pf = (M >= 128 && cublas != nullptr && ws.fitq_act.bf16_w_scratch != nullptr &&
                          ws.fitq_act.x_rot_bf16 != nullptr);

    auto run_one_fitq = [&](const FitqLinearWeight& W, __nv_bfloat16* dst, int ld_y) {
        const bool same_rot = (last_rot != nullptr &&
                               W.in_signs == last_rot->in_signs && W.rot_in == last_rot->rot_in &&
                               W.a8_block_size == last_rot->a8_block_size && W.K == last_rot->K);
        if (bf16_pf && (size_t)W.N * W.K <= ws.fitq_act.bf16_w_scratch_elems) {
            const __nv_bfloat16* xr = (W.rot_in > 1) ? ws.fitq_act.x_rot_bf16 : X;
            if (!same_rot && W.rot_in > 1) {
                fitq_rot_in_bf16_launch(X, W.in_signs, ws.fitq_act.x_rot_bf16, M, W.K, W.rot_in, stream);
            }
            fitq_gemm_prefill_bf16_prerot_launch(cublas, xr, W, dst, ws.fitq_act.bf16_w_scratch, M, stream, ld_y);
            last_rot = &W;
        } else if (same_rot && !bf16_pf) {
            fitq_gemm_prequant_launch(
                ws.fitq_act.a_i8, ws.fitq_act.act_scale, ws.fitq_act.act_wsum,
                W, dst, ws.fitq_act.splitk_buf, M, stream, ld_y, ws.fitq_act.splitk_floats);
        } else {
            fitq_linear_launch(X, W, dst, ws.fitq_act, M, stream, ld_y, cublas);
            last_rot = &W;
        }
    };

    if (qw.w_q_fitq.valid()) {
        run_one_fitq(qw.w_q_fitq, qsa_qkv, QKV);
        if (qw.w_k_fitq.valid() && qw.w_v_fitq.valid()) {
            run_one_fitq(qw.w_k_fitq, qsa_qkv + Q2, QKV);
            run_one_fitq(qw.w_v_fitq, qsa_qkv + Q2 + KV, QKV);
        } else {
            gemm_bf16_tn_strided(cublas, X, qw.w_kv_bf16, qsa_qkv + Q2, M, KV * 2, H, QKV, stream);
        }
    } else if (qw.w_qkv_fp8.valid()) {
        launch_quant_linear(cublas, X, qw.w_qkv_fp8, qsa_qkv, ws.d_fp8_splitk_scratch, ws.d_fp8_bf16_scratch, M, stream);
    } else {
        gemm_bf16_tn(cublas, X, qw.w_qkv, qsa_qkv, M, QKV, H, stream);
    }

    if (qsa_iqk != nullptr) {
        if (qw.w_index_qk_fitq.valid()) {
            run_one_fitq(qw.w_index_qk_fitq, qsa_iqk, 0);
        } else {
            gemm_bf16_tn(cublas, X, qw.w_index_qk, qsa_iqk, M, Qwen4Config::INDEX_QK_DIM, H, stream);
        }
    }
}

} // namespace

void Qwen4Model::init_context() {
    ctx.init();
    bf16_gemm_ensure_scratch();
    qwen4_moe_ensure_scratch();
}

void Qwen4Model::load_weights(
    const std::string& model_dir,
    const std::string& ple_offload,
    const std::string& embed_offload,
    const std::string& dense_fp8_mode,
    const std::string& ple_fp8_mode
) {
    load_qwen4_weights(model_dir, weights, ple_offload, ctx.stream, embed_offload, dense_fp8_mode, ple_fp8_mode);
}

void Qwen4Model::init_workspace_and_pools(
    int max_prefill_chunk,
    int max_state_slots,
    int max_verify_bs,
    int max_block_size,
    size_t kv_pool_bytes,
    int max_rope_pos,
    bool alloc_aux_hidden
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;            // 2048
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;      // 8192
    constexpr int INTER = Qwen4Config::MOE_INTER;          // 512
    constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;         // 248320

    ws.max_verify_tokens = std::max(16, max_verify_bs * max_block_size);
    max_prefill_chunk = std::max(max_prefill_chunk, ws.max_verify_tokens);
    ws.max_tokens = max_prefill_chunk;
    ws.max_logits_rows = std::max(ws.max_verify_tokens, max_verify_bs);
    ws.max_rope_pos = max_rope_pos;
    ws.qsa_score_cap_floats = 16ULL * 1024 * 1024; // 64 MiB FP32 score scratch

    int max_chunks = (max_prefill_chunk + 63) / 64 + 16;

    // 1) Compute workspace arena bytes
    size_t ws_bytes = 0;
    ws_bytes += (size_t)max_rope_pos * 32 * 4 * 2; // rope_cos, rope_sin
    ws_bytes += (size_t)max_prefill_chunk * (HC_H * 3 + Qwen4Config::HC_LOWRANK + 4 + H * 2) * 2; // HC
    ws_bytes += (size_t)max_prefill_chunk * (H + (HC_H + H) + HC_H * 2) * 2; // PLE
    ws_bytes += (size_t)max_prefill_chunk * (Qwen4Config::GDN_QKVZ_DIM + Qwen4Config::GDN_BA_DIM + Qwen4Config::GDN_CONV_DIM + Qwen4Config::GDN_V_DIM * 2) * 2; // GDN
    // GDN prefill workspace
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS * 4; // g_cum
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::GDN_K_HEADS * 128 * 2 * 2; // q_norm, k_norm
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS * 128 * 2 * 3; // w, u, v_new
    ws_bytes += (size_t)max_chunks * Qwen4Config::GDN_V_HEADS * 128 * 128 * 2; // h_chunks
    ws_bytes += 64 * sizeof(int32_t); // cu_chunks
    // QSA
    ws_bytes += (size_t)max_prefill_chunk * (Qwen4Config::ATTN_QKV_DIM + Qwen4Config::ATTN_Q_DIM * 3 + Qwen4Config::INDEX_QK_DIM + Qwen4Config::INDEX_Q_HEADS * 128) * 2;
    ws_bytes += ws.qsa_score_cap_floats * sizeof(float);
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::INDEX_GROUP_BUDGET * sizeof(int32_t);
    ws_bytes += (size_t)ws.max_verify_tokens * Qwen4Config::ATTN_Q_HEADS * 64 * 256 * sizeof(float); // splitk_out
    ws_bytes += (size_t)ws.max_verify_tokens * Qwen4Config::ATTN_Q_HEADS * 64 * 2 * sizeof(float);   // splitk_lse
    // MoE
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::NUM_EXPERTS * sizeof(__nv_bfloat16);
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * (sizeof(int32_t) + sizeof(float));
    ws_bytes += (size_t)max_prefill_chunk * (2 * Qwen4Config::SHARED_INTER + Qwen4Config::SHARED_INTER + H + 1) * 2;
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * INTER * 2;
    ws_bytes += (size_t)ws.max_verify_tokens * Qwen4Config::TOP_K * H * sizeof(float);
    ws_bytes += (size_t)ws.max_verify_tokens * Qwen4Config::TOP_K * 6 * sizeof(int32_t);
    ws_bytes += (size_t)max_prefill_chunk * (H / 4) * sizeof(uint2); // moe_x_mma
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * H * 2; // moe_out_sorted
    ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * (sizeof(int32_t) * 2 + sizeof(float));
    size_t max_pf_tiles = std::max(
        (size_t)max_prefill_chunk * Qwen4Config::TOP_K / 8 + Qwen4Config::NUM_EXPERTS + 16,
        (size_t)ws.max_verify_tokens * Qwen4Config::TOP_K / 8 + Qwen4Config::NUM_EXPERTS + 16);
    ws_bytes += (size_t)Qwen4Config::NUM_EXPERTS * sizeof(int32_t) + max_pf_tiles * sizeof(int4) + sizeof(int32_t);
    // Logits
    ws_bytes += (size_t)max_prefill_chunk * H * 2;
    ws_bytes += (size_t)ws.max_logits_rows * H * 2;
    ws_bytes += (size_t)ws.max_logits_rows * VOCAB * 2;
    if (alloc_aux_hidden) {
        ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS * H * 2;
    }
    // Non-destructive verify staging
    ws_bytes += (size_t)Qwen4Config::NUM_GDN_LAYERS * ws.max_verify_tokens * (Qwen4Config::GDN_CONV_DIM * 4 + Qwen4Config::GDN_BA_DIM) * 2;
    ws_bytes += (size_t)Qwen4Config::NUM_QSA_LAYERS * ws.max_verify_tokens * Qwen4Config::INDEX_HEAD_DIM * 2;
    ws_bytes += (size_t)ws.max_verify_tokens * (2 * sizeof(int32_t) + HC_H * 2);
    if (weights.dense_fp8) {
        // FP8 split-K scratch (8 * 32 * 12288 * 4 = 12 MiB) + BF16 unpack scratch (12288 * 2048 * 2 = 48 MiB)
        ws_bytes += (size_t)8 * 32 * Qwen4Config::GDN_QKVZ_DIM * sizeof(float);
        ws_bytes += (size_t)Qwen4Config::GDN_QKVZ_DIM * H * sizeof(__nv_bfloat16);
    }
    if (weights.is_fitq) {
        ws_bytes += (size_t)max_prefill_chunk * HC_H;                                              // fitq_act.a_i8
        ws_bytes += (size_t)max_prefill_chunk * 512 * sizeof(float);                               // act_scale [M, <=512]
        ws_bytes += (size_t)max_prefill_chunk * sizeof(float);                                     // act_wsum [M]
        ws_bytes += (size_t)4 * 64 * 8192 * sizeof(float);                                         // splitk_buf (8 MiB, M<=64)
        ws_bytes += (size_t)Qwen4Config::GDN_CONV_DIM * H * sizeof(__nv_bfloat16);                 // bf16_w_scratch (32 MiB)
        ws_bytes += (size_t)max_prefill_chunk * HC_H * sizeof(__nv_bfloat16);                      // x_rot_bf16
        ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * Qwen4Config::MOE_W13_ROWS * 2;// moe_fitq_w13_out
        ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * INTER;                        // moe_fitq_mid_i8
        ws_bytes += (size_t)max_prefill_chunk * Qwen4Config::TOP_K * (32 * sizeof(float) + sizeof(float) + sizeof(int32_t));
    }
    ws_bytes += 64ULL * 1024 * 1024;

    ws.arena.init(ws_bytes);

    ws.rope_cos = ws.arena.alloc_typed<float>((size_t)max_rope_pos * 32);
    ws.rope_sin = ws.arena.alloc_typed<float>((size_t)max_rope_pos * 32);
    launch_init_rope_table(ws.rope_cos, ws.rope_sin, max_rope_pos, Qwen4Config::ATTN_ROTARY_DIM, Qwen4Config::ROPE_THETA, ctx.stream);

    ws.hc_hidden = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);
    ws.hc_normed = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);
    ws.hc_down   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::HC_LOWRANK);
    ws.hc_up     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);
    ws.hc_inj    = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::HC_COUNT);
    ws.mixed_in  = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.sub_out   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.hc_splitk_buf = ws.arena.alloc_typed<float>(8 * 17 * 128);
    ws.hc_splitk_cnt = ws.arena.alloc_typed<int32_t>(64);
    CUDA_CHECK(cudaMemsetAsync(ws.hc_splitk_cnt, 0, 64 * sizeof(int32_t), ctx.stream));
    if (!ws.moe_ev_fork) CUDA_CHECK(cudaEventCreateWithFlags(&ws.moe_ev_fork, cudaEventDisableTiming));
    if (!ws.moe_ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&ws.moe_ev_join, cudaEventDisableTiming));

    ws.ple_emb     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.ple_kv      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * (HC_H + H));
    ws.ple_gv      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);
    ws.ple_gv_norm = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);

    ws.gdn_qkvz     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_QKVZ_DIM);
    ws.gdn_ba       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_BA_DIM);
    ws.gdn_conv_out = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_CONV_DIM);
    ws.gdn_out      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_DIM);
    ws.gdn_normed   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_DIM);

    ws.gdn_pf_ws.max_T    = max_prefill_chunk;
    ws.gdn_pf_ws.g_cum    = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS);
    ws.gdn_pf_ws.q_norm   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_K_HEADS * 128);
    ws.gdn_pf_ws.k_norm   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_K_HEADS * 128);
    ws.gdn_pf_ws.w        = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS * 128);
    ws.gdn_pf_ws.u        = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS * 128);
    ws.gdn_pf_ws.v_new    = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::GDN_V_HEADS * 128);
    ws.gdn_pf_ws.h_chunks = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_chunks * Qwen4Config::GDN_V_HEADS * 128 * 128);
    ws.gdn_pf_ws.cu_chunks = ws.arena.alloc_typed<int32_t>(64);

    ws.qsa_qkv           = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::ATTN_QKV_DIM);
    ws.qsa_q             = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_gate          = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_attn_o        = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_iqk           = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::INDEX_QK_DIM);
    ws.qsa_iq            = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::INDEX_Q_HEADS * 128);
    ws.qsa_score_scratch = ws.arena.alloc_typed<float>(ws.qsa_score_cap_floats);
    ws.qsa_top_groups    = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * Qwen4Config::INDEX_GROUP_BUDGET);
    ws.fa_splitk_out     = ws.arena.alloc_typed<float>((size_t)ws.max_verify_tokens * Qwen4Config::ATTN_Q_HEADS * 64 * 256);
    ws.fa_splitk_lse     = ws.arena.alloc_typed<float>((size_t)ws.max_verify_tokens * Qwen4Config::ATTN_Q_HEADS * 64 * 2);

    ws.router_logits   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::NUM_EXPERTS);
    ws.topk_ids        = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    ws.topk_weights    = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    ws.sh_gate_up      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * 2 * Qwen4Config::SHARED_INTER);
    ws.sh_mid          = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::SHARED_INTER);
    ws.sh_down         = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.sh_gate_logit   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk);
    ws.moe_mid         = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::TOP_K * INTER);
    ws.moe_partial_f32 = ws.arena.alloc_typed<float>((size_t)ws.max_verify_tokens * Qwen4Config::TOP_K * H);
    ws.moe_grp_buf     = ws.arena.alloc_typed<int32_t>((size_t)ws.max_verify_tokens * Qwen4Config::TOP_K * 6);
    ws.moe_x_mma       = ws.arena.alloc_typed<uint2>((size_t)max_prefill_chunk * (H / 4));
    ws.moe_out_sorted  = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::TOP_K * H);
    ws.moe_tok_idx     = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    ws.moe_src2dst     = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    ws.moe_w_sorted    = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    ws.moe_pf_cur      = ws.arena.alloc_typed<int32_t>(Qwen4Config::NUM_EXPERTS);
    ws.moe_pf_tile_meta = ws.arena.alloc_typed<int4>(max_pf_tiles);
    ws.moe_pf_num_tiles = ws.arena.alloc_typed<int32_t>(1);

    ws.final_mixed = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * H);
    ws.gathered_h  = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * H);
    ws.logits      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_logits_rows * VOCAB);
    ws.aux_hidden  = alloc_aux_hidden
        ? ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS * H)
        : nullptr;
    if (weights.dense_fp8) {
        ws.d_fp8_splitk_scratch = ws.arena.alloc_typed<float>((size_t)8 * 32 * Qwen4Config::GDN_QKVZ_DIM);
        ws.d_fp8_bf16_scratch   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)Qwen4Config::GDN_QKVZ_DIM * H);
    } else {
        ws.d_fp8_splitk_scratch = nullptr;
        ws.d_fp8_bf16_scratch   = nullptr;
    }
    if (weights.is_fitq) {
        ws.fitq_act.a_i8                 = ws.arena.alloc_typed<int8_t>((size_t)max_prefill_chunk * HC_H);
        ws.fitq_act.act_scale            = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * 512);
        ws.fitq_act.act_wsum             = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk);
        ws.fitq_act.splitk_floats        = (size_t)4 * 64 * 8192;
        ws.fitq_act.splitk_buf           = ws.arena.alloc_typed<float>(ws.fitq_act.splitk_floats);
        ws.fitq_act.bf16_w_scratch_elems = (size_t)Qwen4Config::GDN_CONV_DIM * H;
        ws.fitq_act.bf16_w_scratch       = ws.arena.alloc_typed<__nv_bfloat16>(ws.fitq_act.bf16_w_scratch_elems);
        ws.fitq_act.x_rot_bf16           = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * HC_H);
        ws.moe_fitq_w13_out              = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_prefill_chunk * Qwen4Config::TOP_K * Qwen4Config::MOE_W13_ROWS);
        ws.moe_fitq_mid_i8               = ws.arena.alloc_typed<int8_t>((size_t)max_prefill_chunk * Qwen4Config::TOP_K * INTER);
        ws.moe_fitq_mid_scale            = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Qwen4Config::TOP_K * 32);
        ws.moe_fitq_mid_wsum             = ws.arena.alloc_typed<float>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
        ws.moe_fitq_expert_sorted        = ws.arena.alloc_typed<int32_t>((size_t)max_prefill_chunk * Qwen4Config::TOP_K);
    } else {
        ws.fitq_act = {};
        ws.moe_fitq_w13_out       = nullptr;
        ws.moe_fitq_mid_i8        = nullptr;
        ws.moe_fitq_mid_scale     = nullptr;
        ws.moe_fitq_mid_wsum      = nullptr;
        ws.moe_fitq_expert_sorted = nullptr;
    }

    for (int g = 0; g < Qwen4Config::NUM_GDN_LAYERS; ++g) {
        ws.gdn_ver_conv_out[g]   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * Qwen4Config::GDN_CONV_DIM);
        ws.gdn_ver_ba[g]         = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * Qwen4Config::GDN_BA_DIM);
        ws.gdn_ver_conv_inter[g] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * Qwen4Config::GDN_CONV_DIM * 3);
    }
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        ws.qsa_ver_ik[q] = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * Qwen4Config::INDEX_HEAD_DIM);
    }
    ws.ple_tok_hist_inter = ws.arena.alloc_typed<int32_t>((size_t)ws.max_verify_tokens * 2);
    ws.ple_ver_gv_norm    = ws.arena.alloc_typed<__nv_bfloat16>((size_t)ws.max_verify_tokens * HC_H);

    ws.d_gdn_ver_conv_out_ptrs   = ws.arena.alloc_typed<const __nv_bfloat16*>(Qwen4Config::NUM_GDN_LAYERS);
    ws.d_gdn_ver_ba_ptrs         = ws.arena.alloc_typed<const __nv_bfloat16*>(Qwen4Config::NUM_GDN_LAYERS);
    ws.d_gdn_ver_conv_inter_ptrs = ws.arena.alloc_typed<__nv_bfloat16*>(Qwen4Config::NUM_GDN_LAYERS);
    ws.d_qsa_ver_ik_ptrs         = ws.arena.alloc_typed<const __nv_bfloat16*>(Qwen4Config::NUM_QSA_LAYERS);
    CUDA_CHECK(cudaMemcpyAsync(ws.d_gdn_ver_conv_out_ptrs, ws.gdn_ver_conv_out, sizeof(ws.gdn_ver_conv_out), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_gdn_ver_ba_ptrs, ws.gdn_ver_ba, sizeof(ws.gdn_ver_ba), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_gdn_ver_conv_inter_ptrs, ws.gdn_ver_conv_inter, sizeof(ws.gdn_ver_conv_inter), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_qsa_ver_ik_ptrs, ws.qsa_ver_ik, sizeof(ws.qsa_ver_ik), cudaMemcpyHostToDevice, ctx.stream));

    // 2) Paged FP8 KV + BF16 Indexer K Cache Pool (10 QSA layers: 170 KiB per 16-tok block!)
    constexpr size_t KV_BLK_BYTES = (size_t)Qwen4Config::KV_BLOCK_SIZE * Qwen4Config::ATTN_KV_DIM * 2;       // 16,384 B (K+V FP8)
    constexpr size_t IDX_BLK_BYTES = (size_t)Qwen4Config::GROUPS_PER_KV_BLOCK * Qwen4Config::INDEX_HEAD_DIM * 2; // 1,024 B (BF16)
    constexpr size_t BYTES_PER_BLK_ALL = (size_t)Qwen4Config::NUM_QSA_LAYERS * (KV_BLK_BYTES + IDX_BLK_BYTES);   // 174,080 B
    pools.num_kv_blocks = std::max(1, (int)(kv_pool_bytes / BYTES_PER_BLK_ALL));
    pools.kv_arena.init((size_t)pools.num_kv_blocks * BYTES_PER_BLK_ALL + 16ULL * 1024 * 1024);

    size_t per_layer_kv_elems  = (size_t)pools.num_kv_blocks * Qwen4Config::KV_BLOCK_SIZE * Qwen4Config::ATTN_KV_DIM;
    size_t per_layer_idx_elems = (size_t)pools.num_kv_blocks * Qwen4Config::GROUPS_PER_KV_BLOCK * Qwen4Config::INDEX_HEAD_DIM;
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        pools.k_cache[q]       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(per_layer_kv_elems);
        pools.v_cache[q]       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(per_layer_kv_elems);
        pools.index_k_cache[q] = pools.kv_arena.alloc_typed<__nv_bfloat16>(per_layer_idx_elems);
    }
    pools.d_k_ptrs     = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(Qwen4Config::NUM_QSA_LAYERS);
    pools.d_v_ptrs     = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(Qwen4Config::NUM_QSA_LAYERS);
    pools.d_idx_k_ptrs = pools.kv_arena.alloc_typed<__nv_bfloat16*>(Qwen4Config::NUM_QSA_LAYERS);
    CUDA_CHECK(cudaMemcpyAsync(pools.d_k_ptrs, pools.k_cache, sizeof(pools.k_cache), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_v_ptrs, pools.v_cache, sizeof(pools.v_cache), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_idx_k_ptrs, pools.index_k_cache, sizeof(pools.index_k_cache), cudaMemcpyHostToDevice, ctx.stream));

    // 3) Per-slot State Pools (GDN FP32 SSM + BF16 conv + QSA index_k_tail + PLE state)
    pools.max_state_slots = max_state_slots;
    size_t gdn_ssm_per_layer  = (size_t)max_state_slots * Qwen4Config::GDN_V_HEADS * 128 * 128;
    size_t gdn_conv_per_layer = (size_t)max_state_slots * Qwen4Config::GDN_CONV_DIM * 3;
    size_t qsa_tail_per_layer = (size_t)max_state_slots * 3 * Qwen4Config::INDEX_HEAD_DIM;
    size_t ple_conv_elems     = (size_t)max_state_slots * Qwen4Config::PLE_CONV_STATE_LEN * HC_H;

    size_t state_bytes = 0;
    state_bytes += (size_t)Qwen4Config::NUM_GDN_LAYERS * (gdn_ssm_per_layer * sizeof(float) + gdn_conv_per_layer * 2);
    state_bytes += (size_t)Qwen4Config::NUM_QSA_LAYERS * qsa_tail_per_layer * 2;
    state_bytes += (size_t)max_state_slots * 2 * sizeof(int32_t) + ple_conv_elems * 2;
    state_bytes += 32ULL * 1024 * 1024;
    pools.state_arena.init(state_bytes);

    for (int g = 0; g < Qwen4Config::NUM_GDN_LAYERS; ++g) {
        pools.gdn_ssm[g]  = pools.state_arena.alloc_typed<float>(gdn_ssm_per_layer);
        pools.gdn_conv[g] = pools.state_arena.alloc_typed<__nv_bfloat16>(gdn_conv_per_layer);
    }
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        pools.qsa_index_k_tail[q] = pools.state_arena.alloc_typed<__nv_bfloat16>(qsa_tail_per_layer);
        pools.qsa_tail_mrope_pos[q] = pools.state_arena.alloc_typed<int32_t>((size_t)max_state_slots * 3);
    }
    pools.slot_mrope_delta = pools.state_arena.alloc_typed<int32_t>(max_state_slots);
    pools.ple_tok_hist   = pools.state_arena.alloc_typed<int32_t>((size_t)max_state_slots * 2);
    pools.ple_conv_state = pools.state_arena.alloc_typed<__nv_bfloat16>(ple_conv_elems);

    CUDA_CHECK(cudaMemsetAsync(pools.state_arena.base(), 0, pools.state_arena.used(), ctx.stream));
    // Initialize all qsa_tail_mrope_pos entries to -1 (scalar 1D RoPE)
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        CUDA_CHECK(cudaMemsetAsync(pools.qsa_tail_mrope_pos[q], 0xFF, (size_t)max_state_slots * 3 * sizeof(int32_t), ctx.stream));
    }
    // Initialize all ple_tok_hist entries to EOS_TOKEN_0 (248044)
    {
        std::vector<int32_t> h_eos((size_t)max_state_slots * 2, Qwen4Config::EOS_TOKEN_0);
        CUDA_CHECK(cudaMemcpyAsync(pools.ple_tok_hist, h_eos.data(), h_eos.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream));
    }

    pools.d_gdn_ssm_ptrs       = pools.state_arena.alloc_typed<float*>(Qwen4Config::NUM_GDN_LAYERS);
    pools.d_gdn_conv_ptrs      = pools.state_arena.alloc_typed<__nv_bfloat16*>(Qwen4Config::NUM_GDN_LAYERS);
    pools.d_qsa_tail_ptrs      = pools.state_arena.alloc_typed<__nv_bfloat16*>(Qwen4Config::NUM_QSA_LAYERS);
    pools.d_qsa_tail_mrope_ptrs = pools.state_arena.alloc_typed<int32_t*>(Qwen4Config::NUM_QSA_LAYERS);
    pools.d_gdn_A_log_ptrs     = pools.state_arena.alloc_typed<const float*>(Qwen4Config::NUM_GDN_LAYERS);
    pools.d_gdn_dt_bias_ptrs   = pools.state_arena.alloc_typed<const float*>(Qwen4Config::NUM_GDN_LAYERS);

    const float* h_alog[Qwen4Config::NUM_GDN_LAYERS];
    const float* h_dt[Qwen4Config::NUM_GDN_LAYERS];
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        if (!Qwen4Config::is_qsa_layer(l)) {
            int gi = Qwen4Config::gdn_idx(l);
            h_alog[gi] = weights.layers[l].gdn.A_log;
            h_dt[gi]   = weights.layers[l].gdn.dt_bias;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdn_ssm_ptrs, pools.gdn_ssm, sizeof(pools.gdn_ssm), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdn_conv_ptrs, pools.gdn_conv, sizeof(pools.gdn_conv), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_qsa_tail_ptrs, pools.qsa_index_k_tail, sizeof(pools.qsa_index_k_tail), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_qsa_tail_mrope_ptrs, pools.qsa_tail_mrope_pos, sizeof(pools.qsa_tail_mrope_pos), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdn_A_log_ptrs, h_alog, sizeof(h_alog), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_gdn_dt_bias_ptrs, h_dt, sizeof(h_dt), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    // Phase 3: Pin hot state arena (GDN SSM/conv + QSA tail + PLE states) in L2 on >=48 MiB L2 GPUs.
    if (pools.state_arena.base() != nullptr && pools.state_arena.used() > 0) {
        pin_l2_window(ctx.stream, pools.state_arena.base(), pools.state_arena.used(), 1.0f,
                      "Qwen4 state_arena (GDN/QSA/PLE)");
    }

    fprintf(stderr,
            "[qwen4] Pools ready: KV+idx=%d blocks (%d tokens, %.2f GB) | states=%d slots (%.2f GB) | ws=%.2f GB\n",
            pools.num_kv_blocks, pools.num_kv_blocks * Qwen4Config::KV_BLOCK_SIZE,
            (double)pools.kv_arena.used() / 1e9,
            max_state_slots, (double)pools.state_arena.used() / 1e9,
            (double)ws.arena.used() / 1e9);
}

void Qwen4Model::reset_state_slot(int slot, cudaStream_t stream) {
    if (slot < 0 || slot >= pools.max_state_slots) return;
    qwen4_reset_state_slot_launch(
        pools.d_gdn_ssm_ptrs, pools.d_gdn_conv_ptrs, pools.d_qsa_tail_ptrs,
        pools.ple_tok_hist, pools.ple_conv_state, slot, stream);
    if (pools.slot_mrope_delta) {
        CUDA_CHECK(cudaMemsetAsync(pools.slot_mrope_delta + slot, 0, sizeof(int32_t), stream));
    }
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        if (pools.qsa_tail_mrope_pos[q]) {
            CUDA_CHECK(cudaMemsetAsync(pools.qsa_tail_mrope_pos[q] + (size_t)slot * 3, 0xFF, 3 * sizeof(int32_t), stream));
        }
    }
}

void Qwen4Model::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (dst_slot == src_slot || dst_slot < 0 || src_slot < 0) return;
    qwen4_copy_state_slot_launch(
        pools.d_gdn_ssm_ptrs, pools.d_gdn_conv_ptrs, pools.d_qsa_tail_ptrs,
        pools.ple_tok_hist, pools.ple_conv_state, dst_slot, src_slot, stream);
    if (pools.slot_mrope_delta) {
        CUDA_CHECK(cudaMemcpyAsync(pools.slot_mrope_delta + dst_slot, pools.slot_mrope_delta + src_slot,
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    }
    for (int q = 0; q < Qwen4Config::NUM_QSA_LAYERS; ++q) {
        if (pools.qsa_tail_mrope_pos[q]) {
            CUDA_CHECK(cudaMemcpyAsync(pools.qsa_tail_mrope_pos[q] + (size_t)dst_slot * 3,
                                       pools.qsa_tail_mrope_pos[q] + (size_t)src_slot * 3,
                                       3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        }
    }
}

void Qwen4Model::set_slot_mrope_delta(int slot, int32_t delta, cudaStream_t stream) {
    if (slot < 0 || slot >= pools.max_state_slots || !pools.slot_mrope_delta) return;
    CUDA_CHECK(cudaMemcpyAsync(pools.slot_mrope_delta + slot, &delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    if (dst_block == src_block || dst_block < 0 || src_block < 0) return;
    qwen4_copy_kv_block_launch(
        pools.d_k_ptrs, pools.d_v_ptrs, pools.d_idx_k_ptrs,
        Qwen4Config::NUM_QSA_LAYERS, dst_block, src_block, stream);
}

void Qwen4Model::run_hc_mix(
    const Qwen4HCWeights& hc,
    const __nv_bfloat16* h_in,
    __nv_bfloat16* mixed_out,
    __nv_bfloat16* inj_out,
    int T,
    bool use_combine,
    cudaStream_t stream,
    Qwen4ProfileStats* prof,
    bool is_final,
    bool norm_already_done
) {
    const bool do_inj = (use_combine && inj_out != nullptr && hc.w_inject != nullptr);
    const bool use_fp8 = hc.w_down_fp8.valid();
    const bool use_fitq = hc.w_down_fitq.valid() || hc.w_up_fitq.valid();
    const bool fast_small_t = (T <= 8 && !use_fp8 && !use_fitq);
    const bool fuse_inj_in_norm = (!fast_small_t && do_inj);

    auto run_fp8_hc_up = [&]() {
        if (T > 64 && hc.w_up_fp8.backend && ws.d_fp8_bf16_scratch &&
            hc.w_up_fp8.backend->dequant_to_bf16(hc.w_up_fp8, ws.d_fp8_bf16_scratch, stream)) {
            qwen4_hc_up_mix_prefill_launch(ws.hc_down, ws.d_fp8_bf16_scratch, ws.hc_normed, mixed_out, T, stream);
        } else {
            launch_quant_linear(ctx.cublas, ws.hc_down, hc.w_up_fp8, ws.hc_up,
                                ws.d_fp8_splitk_scratch, ws.d_fp8_bf16_scratch, T, stream);
            qwen4_hc_mix_launch(ws.hc_normed, ws.hc_up, mixed_out, T, stream);
        }
    };

    if (!prof || !g_q4_prof) {
        if (!norm_already_done) {
            qwen4_group_rmsnorm_plus1_launch(
                h_in, hc.hc_norm, ws.hc_normed, T,
                Qwen4Config::HC_HIDDEN_SIZE, Qwen4Config::HIDDEN_SIZE, Qwen4Config::RMS_EPS, stream,
                fuse_inj_in_norm ? hc.w_inject : nullptr,
                fuse_inj_in_norm ? inj_out : nullptr);
        }
        if (fast_small_t) {
            qwen4_hc_down_inj_fused_launch(
                ws.hc_normed, do_inj ? hc.w_down_inj : hc.w_down,
                ws.hc_down, do_inj ? inj_out : nullptr,
                ws.hc_splitk_buf, ws.hc_splitk_cnt, T, stream);
            qwen4_hc_up_mix_fused_launch(ws.hc_down, hc.w_up, ws.hc_normed, mixed_out, T, stream);
        } else if (use_fitq) {
            q4_dense_linear(ctx.cublas, ws.hc_normed, hc.w_down, hc.w_down_fp8, hc.w_down_fitq, ws.hc_down, ws,
                            T, Qwen4Config::HC_LOWRANK, Qwen4Config::HC_HIDDEN_SIZE, stream);
            qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
            q4_dense_linear(ctx.cublas, ws.hc_down, hc.w_up, hc.w_up_fp8, hc.w_up_fitq, ws.hc_up, ws,
                            T, Qwen4Config::HC_HIDDEN_SIZE, Qwen4Config::HC_LOWRANK, stream);
            qwen4_hc_mix_launch(ws.hc_normed, ws.hc_up, mixed_out, T, stream);
        } else if (use_fp8) {
            launch_quant_linear(ctx.cublas, ws.hc_normed, hc.w_down_fp8, ws.hc_down,
                                ws.d_fp8_splitk_scratch, ws.d_fp8_bf16_scratch, T, stream);
            qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
            run_fp8_hc_up();
        } else {
            gemm_bf16_tn(ctx.cublas, ws.hc_normed, hc.w_down, ws.hc_down,
                         T, Qwen4Config::HC_LOWRANK, Qwen4Config::HC_HIDDEN_SIZE, stream);
            qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
            qwen4_hc_up_mix_prefill_launch(ws.hc_down, hc.w_up, ws.hc_normed, mixed_out, T, stream);
        }
        return;
    }
    double* d_norm = is_final ? &prof->final_hc_ms : &prof->hc_norm_ms;
    double* d_down = is_final ? &prof->final_hc_ms : &prof->hc_down_ms;
    double* d_up   = is_final ? &prof->final_hc_ms : &prof->hc_up_ms;
    if (!norm_already_done) {
        Q4_PROF_BEGIN(d_norm, stream);
        qwen4_group_rmsnorm_plus1_launch(
            h_in, hc.hc_norm, ws.hc_normed, T,
            Qwen4Config::HC_HIDDEN_SIZE, Qwen4Config::HIDDEN_SIZE, Qwen4Config::RMS_EPS, stream,
            fuse_inj_in_norm ? hc.w_inject : nullptr,
            fuse_inj_in_norm ? inj_out : nullptr);
        Q4_PROF_END(d_norm);
    }
    if (fast_small_t) {
        { Q4_PROF_BEGIN(d_down, stream);
          qwen4_hc_down_inj_fused_launch(
              ws.hc_normed, do_inj ? hc.w_down_inj : hc.w_down,
              ws.hc_down, do_inj ? inj_out : nullptr,
              ws.hc_splitk_buf, ws.hc_splitk_cnt, T, stream);
          Q4_PROF_END(d_down); }
        { Q4_PROF_BEGIN(d_up, stream);
          qwen4_hc_up_mix_fused_launch(ws.hc_down, hc.w_up, ws.hc_normed, mixed_out, T, stream);
          Q4_PROF_END(d_up); }
    } else if (use_fitq) {
        { Q4_PROF_BEGIN(d_down, stream);
          q4_dense_linear(ctx.cublas, ws.hc_normed, hc.w_down, hc.w_down_fp8, hc.w_down_fitq, ws.hc_down, ws,
                          T, Qwen4Config::HC_LOWRANK, Qwen4Config::HC_HIDDEN_SIZE, stream);
          qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
          Q4_PROF_END(d_down); }
        { Q4_PROF_BEGIN(d_up, stream);
          q4_dense_linear(ctx.cublas, ws.hc_down, hc.w_up, hc.w_up_fp8, hc.w_up_fitq, ws.hc_up, ws,
                          T, Qwen4Config::HC_HIDDEN_SIZE, Qwen4Config::HC_LOWRANK, stream);
          qwen4_hc_mix_launch(ws.hc_normed, ws.hc_up, mixed_out, T, stream);
          Q4_PROF_END(d_up); }
    } else if (use_fp8) {
        { Q4_PROF_BEGIN(d_down, stream);
          launch_quant_linear(ctx.cublas, ws.hc_normed, hc.w_down_fp8, ws.hc_down,
                              ws.d_fp8_splitk_scratch, ws.d_fp8_bf16_scratch, T, stream);
          qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
          Q4_PROF_END(d_down); }
        { Q4_PROF_BEGIN(d_up, stream);
          run_fp8_hc_up();
          Q4_PROF_END(d_up); }
    } else {
        { Q4_PROF_BEGIN(d_down, stream);
          gemm_bf16_tn(ctx.cublas, ws.hc_normed, hc.w_down, ws.hc_down,
                       T, Qwen4Config::HC_LOWRANK, Qwen4Config::HC_HIDDEN_SIZE, stream);
          qwen4_hc_down_silu_scale_launch(ws.hc_down, T, stream);
          Q4_PROF_END(d_down); }
        { Q4_PROF_BEGIN(d_up, stream);
          qwen4_hc_up_mix_prefill_launch(ws.hc_down, hc.w_up, ws.hc_normed, mixed_out, T, stream);
          Q4_PROF_END(d_up); }
    }
}

void Qwen4Model::run_moe_layer(
    int layer_idx,
    const __nv_bfloat16* x_in,
    __nv_bfloat16* out,
    int T,
    cudaStream_t stream,
    bool force_decode_kernel,
    Qwen4ProfileStats* prof
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int E = Qwen4Config::NUM_EXPERTS;
    const auto& mw = weights.layers[layer_idx].moe;
    const bool sh_fitq = mw.w_sh_gate_fitq.valid();

    auto run_shared_expert = [&]() {
        if (sh_fitq) {
            q4_fitq_linear_pair_strided(
                ctx.cublas, x_in, mw.w_sh_gate_fitq, mw.w_sh_up_fitq,
                ws.sh_gate_up, ws.sh_gate_up + Qwen4Config::SHARED_INTER,
                ws.fitq_act, T, 2 * Qwen4Config::SHARED_INTER, stream);
            launch_silu_mul(ws.sh_gate_up, ws.sh_mid, T, Qwen4Config::SHARED_INTER, stream);
            fitq_linear_launch(ws.sh_mid, mw.w_sh_down_fitq, ws.sh_down, ws.fitq_act, T, stream, 0, ctx.cublas);
        } else {
            q4_dense_linear(ctx.cublas, x_in, mw.w_sh_gate_up, mw.w_sh_gate_up_fp8, mw.w_sh_gate_fitq,
                            ws.sh_gate_up, ws, T, 2 * Qwen4Config::SHARED_INTER, H, stream);
            launch_silu_mul(ws.sh_gate_up, ws.sh_mid, T, Qwen4Config::SHARED_INTER, stream);
            q4_dense_linear(ctx.cublas, ws.sh_mid, mw.w_sh_down, mw.w_sh_down_fp8, mw.w_sh_down_fitq,
                            ws.sh_down, ws, T, H, Qwen4Config::SHARED_INTER, stream);
        }
    };

    // FITQ 2.0 mixed-code 256-expert routed MoE path!
    if (mw.is_fitq_moe) {
        if (!sh_fitq && T <= 8 && (force_decode_kernel || T <= 16)) {
            { Q4_PROF_BEGIN(prof ? &prof->moe_route_ms : nullptr, stream);
              qwen4_moe_route_sh_fused_launch(
                  x_in, mw.w_route_sh, ws.router_logits, ws.sh_gate_up, ws.sh_gate_logit,
                  ws.topk_ids, ws.topk_weights, (T >= 2) ? ws.moe_grp_buf : nullptr,
                  ws.hc_splitk_cnt + 32, T, stream);
              Q4_PROF_END(prof ? &prof->moe_route_ms : nullptr); }

            { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
              qwen4_moe_fitq_decode_launch(
                  x_in, ws.topk_ids, ws.topk_weights,
                  mw.fitq_w13_in_signs, mw.fitq_w13_rot_in, weights.fitq_a8_block_size,
                  mw.fitq_w13_descs, mw.fitq_w2_descs,
                  ws.fitq_act.a_i8, ws.fitq_act.act_scale, ws.fitq_act.act_wsum,
                  ws.moe_fitq_w13_out, ws.moe_fitq_mid_i8, ws.moe_fitq_mid_scale, ws.moe_fitq_mid_wsum,
                  ws.moe_partial_f32, ws.moe_grp_buf, nullptr, T, stream, /*already_grouped=*/true);
              Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }

            { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
              qwen4_moe_sh_down_sum8_tc_launch(
                  ws.sh_gate_up, mw.w_sh_down, ws.sh_gate_logit, ws.moe_partial_f32, out, T, stream);
              Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }
            return;
        }

        { Q4_PROF_BEGIN(prof ? &prof->moe_route_ms : nullptr, stream);
          gemm_bf16_tn(ctx.cublas, x_in, mw.w_router, ws.router_logits, T, E, H, stream);
          qwen4_moe_route_topk8_launch(ws.router_logits, ws.topk_ids, ws.topk_weights, T, stream);
          Q4_PROF_END(prof ? &prof->moe_route_ms : nullptr); }

        if (T <= 16) {
            { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
              qwen4_moe_fitq_decode_launch(
                  x_in, ws.topk_ids, ws.topk_weights,
                  mw.fitq_w13_in_signs, mw.fitq_w13_rot_in, weights.fitq_a8_block_size,
                  mw.fitq_w13_descs, mw.fitq_w2_descs,
                  ws.fitq_act.a_i8, ws.fitq_act.act_scale, ws.fitq_act.act_wsum,
                  ws.moe_fitq_w13_out, ws.moe_fitq_mid_i8, ws.moe_fitq_mid_scale, ws.moe_fitq_mid_wsum,
                  ws.moe_partial_f32, ws.moe_grp_buf, out, T, stream, false);
              Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }

            { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
              run_shared_expert();
              gemm_bf16_tn(ctx.cublas, x_in, mw.w_sh_gate, ws.sh_gate_logit, T, 1, H, stream);
              qwen4_moe_add_shared_gated_launch(out, ws.sh_down, ws.sh_gate_logit, T, stream);
              Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }
        } else {
            { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
              run_shared_expert();
              Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }

            { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
              qwen4_moe_fitq_prefill_launch(
                  x_in, ws.topk_ids, ws.topk_weights,
                  mw.fitq_w13_in_signs, mw.fitq_w13_rot_in, weights.fitq_a8_block_size,
                  mw.fitq_w13_descs, mw.fitq_w2_descs,
                  ws.moe_pf_cur, ws.moe_pf_tile_meta, ws.moe_pf_num_tiles,
                  ws.moe_tok_idx, ws.moe_src2dst, ws.moe_w_sorted,
                  ws.fitq_act.a_i8, ws.fitq_act.act_scale, ws.fitq_act.act_wsum,
                  ws.moe_fitq_w13_out, ws.moe_fitq_mid_i8, ws.moe_fitq_mid_scale, ws.moe_fitq_mid_wsum,
                  ws.moe_out_sorted, out, T, stream,
                  ws.sh_down, mw.w_sh_gate, ws.moe_fitq_expert_sorted);
              Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }
        }
        return;
    }

    // Fast fused BF16 decode/spec-verify path (T <= 8): 4 launches total instead of 11!
    if (!mw.w_sh_gate_up_fp8.valid() && T <= 8 && (force_decode_kernel || T <= 16)) {
        { Q4_PROF_BEGIN(prof ? &prof->moe_route_ms : nullptr, stream);
          qwen4_moe_route_sh_fused_launch(
              x_in, mw.w_route_sh, ws.router_logits, ws.sh_gate_up, ws.sh_gate_logit,
              ws.topk_ids, ws.topk_weights, (T >= 2) ? ws.moe_grp_buf : nullptr,
              ws.hc_splitk_cnt + 32, T, stream);
          Q4_PROF_END(prof ? &prof->moe_route_ms : nullptr); }

        { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
          qwen4_moe_nvfp4_decode_launch(
              x_in, ws.topk_ids, ws.topk_weights,
              mw.w13_u8, mw.w13_scale, mw.w13_scale2,
              mw.w2_u8, mw.w2_scale, mw.w2_scale2,
              ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf,
              nullptr, T, stream, /*already_grouped=*/true, mw.all_normal_scales, mw.m16n8k64_layout);
          Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }

        { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
          qwen4_moe_sh_down_sum8_tc_launch(
              ws.sh_gate_up, mw.w_sh_down, ws.sh_gate_logit, ws.moe_partial_f32, out, T, stream);
          Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }
        return;
    }

    // 1) Router logits (BF16, matching canonical Qwen4MoeTextTopKRouter) + FP32 softmax top-8 renorm
    { Q4_PROF_BEGIN(prof ? &prof->moe_route_ms : nullptr, stream);
      gemm_bf16_tn(ctx.cublas, x_in, mw.w_router, ws.router_logits, T, E, H, stream);
      qwen4_moe_route_topk8_launch(ws.router_logits, ws.topk_ids, ws.topk_weights, T, stream);
      Q4_PROF_END(prof ? &prof->moe_route_ms : nullptr); }

    // 2) Routed NVFP4 experts + BF16 Shared Expert:
    //    - Small T (T <= 16 on sm_80, T < 16 on Blackwell): grouped decode kernel (MAX_CNT=4) + separate shared expert
    //    - Large T / batched verify (T >= 16 on Blackwell, T > 16 on sm_80):
    //      100%-GPU, zero-sync, CUDA-graph-safe Grouped NVFP4 TC kernel (BM=8/16/32/64),
    //      with graph-capturable aux_stream L2 expert weight prefetch overlapped with shared expert
    //      and fused shared-gate dot + add inside scatter_reduce!
    (void)force_decode_kernel;
    const bool use_decode = mw.m16n8k64_layout ? (T < 16) : (T <= 16);
    if (use_decode) {
        { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
          qwen4_moe_nvfp4_decode_launch(
              x_in, ws.topk_ids, ws.topk_weights,
              mw.w13_u8, mw.w13_scale, mw.w13_scale2,
              mw.w2_u8, mw.w2_scale, mw.w2_scale2,
              ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf,
              out, T, stream, false, mw.all_normal_scales, mw.m16n8k64_layout);
          Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }

        { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
          run_shared_expert();
          gemm_bf16_tn(ctx.cublas, x_in, mw.w_sh_gate, ws.sh_gate_logit, T, 1, H, stream);
          qwen4_moe_add_shared_gated_launch(out, ws.sh_down, ws.sh_gate_logit, T, stream);
          Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }
    } else {
        // Overlap graph-capturable L2 prefetch of selected experts' W13 on aux_stream
        // with Shared Expert GEMMs when active expert working set fits cleanly in L2 (T <= 512),
        // then fuse shared-gate dot & add into scatter_reduce!
        { Q4_PROF_BEGIN(prof ? &prof->moe_shared_ms : nullptr, stream);
          const bool do_l2_pf = (T <= 512 && ctx.aux_stream && ws.moe_ev_fork && ws.moe_ev_join);
          if (do_l2_pf) {
              CUDA_CHECK(cudaEventRecord(ws.moe_ev_fork, stream));
              CUDA_CHECK(cudaStreamWaitEvent(ctx.aux_stream, ws.moe_ev_fork, 0));
              qwen4_moe_l2_prefetch_experts_launch(
                  ws.topk_ids, mw.w13_u8, (size_t)2 * Qwen4Config::MOE_INTER * (H / 2), T, ctx.aux_stream);
          }
          run_shared_expert();
          if (do_l2_pf) {
              CUDA_CHECK(cudaEventRecord(ws.moe_ev_join, ctx.aux_stream));
              CUDA_CHECK(cudaStreamWaitEvent(stream, ws.moe_ev_join, 0));
          }
          Q4_PROF_END(prof ? &prof->moe_shared_ms : nullptr); }

        { Q4_PROF_BEGIN(prof ? &prof->moe_nvfp4_ms : nullptr, stream);
          qwen4_moe_nvfp4_prefill_launch(
              x_in, ws.topk_ids, ws.topk_weights,
              mw.w13_u8, mw.w13_scale, mw.w13_scale2,
              mw.w2_u8, mw.w2_scale, mw.w2_scale2,
              ws.moe_pf_cur, ws.moe_pf_tile_meta, ws.moe_pf_num_tiles,
              ws.moe_tok_idx, ws.moe_src2dst, ws.moe_w_sorted,
              ws.moe_x_mma,
              reinterpret_cast<uint2*>(ws.moe_mid),
              ws.moe_out_sorted, out,
              T, stream, mw.all_normal_scales,
              ws.sh_down, mw.w_sh_gate, mw.m16n8k64_layout);
          Q4_PROF_END(prof ? &prof->moe_nvfp4_ms : nullptr); }
    }
}

__nv_bfloat16* Qwen4Model::forward_prefill(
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
    bool compute_logits,
    const Qwen4DebugCallback* debug,
    bool capture_aux_hidden,
    Qwen4ProfileStats* prof,
    const __nv_bfloat16* d_vision_embeds,
    const int32_t* d_vision_indices,
    int num_vision_in_chunk,
    const int32_t* d_mrope_pos
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;

    Q4EventProf local_prof;
    if (prof) { local_prof.begin(stream); g_q4_prof = &local_prof; }

    // 0) Embed lookup repeated 4x into ws.hc_hidden [total_T, 8192] (+ scatter visual embeddings if multimodal)
    { Q4_PROF_BEGIN(prof ? &prof->embed_ms : nullptr, stream);
      if (weights.embed_int8row.valid()) {
          qwen4_fitq_embed_int8row_repeat_hc_launch(d_token_ids, weights.embed_int8row, ws.hc_hidden, total_T, stream);
      } else {
          qwen4_embed_repeat_hc_launch(d_token_ids, weights.embed_tokens, ws.hc_hidden, total_T, stream);
      }
      if (num_vision_in_chunk > 0 && d_vision_embeds != nullptr && d_vision_indices != nullptr) {
          qwen4_scatter_vision_embeds_hc_launch(
              d_vision_embeds, d_vision_indices, ws.hc_hidden, num_vision_in_chunk, H, stream);
      }
      Q4_PROF_END(prof ? &prof->embed_ms : nullptr); }
    if (debug && debug->on_embed) debug->on_embed(ws.hc_hidden, total_T);

    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX; // 2051
    bool attn_norm_done = false;

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = weights.layers[l];

        // Layer 1 starts with PLE N-gram module!
        if (l == Qwen4Config::PLE_LAYER_IDX) {
            Q4_PROF_BEGIN(prof ? &prof->ple_ms : nullptr, stream);
            if (weights.ple.d_ngram_table_bf16 != nullptr) {
                qwen4_fitq_ple_ngram_gather_bf16_prefill_launch(
                    d_token_ids, d_cu_seqlens_q, d_state_slots, pools.ple_tok_hist,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.d_ngram_table_bf16, ws.ple_emb, B, total_T, stream);
            } else if (weights.ple.ngram_int8row.valid()) {
                qwen4_fitq_ple_ngram_gather_prefill_launch(
                    d_token_ids, d_cu_seqlens_q, d_state_slots, pools.ple_tok_hist,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.ngram_int8row, ws.ple_emb, B, total_T, stream);
            } else if (weights.ple.ngram_packedrow.valid()) {
                qwen4_fitq_ple_ngram_gather_packedrow_prefill_launch(
                    d_token_ids, d_cu_seqlens_q, d_state_slots, pools.ple_tok_hist,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.ngram_packedrow, ws.ple_emb, B, total_T, stream);
            } else {
                qwen4_ple_ngram_gather_prefill_launch(
                    d_token_ids, d_cu_seqlens_q, d_state_slots, pools.ple_tok_hist,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.d_ngram_table, weights.ple.ngram_weight_scale,
                    ws.ple_emb, B, total_T, stream);
            }
            if (weights.ple.w_key_fitq.valid()) {
                q4_fitq_linear_pair_strided(
                    ctx.cublas, ws.ple_emb, weights.ple.w_key_fitq, weights.ple.w_val_fitq,
                    ws.ple_kv, ws.ple_kv + HC_H, ws.fitq_act, total_T, HC_H + H, stream);
            } else {
                gemm_bf16_tn(ctx.cublas, ws.ple_emb, weights.ple.w_kv, ws.ple_kv,
                             total_T, HC_H + H, Qwen4Config::PLE_EMBED_DIM, stream);
            }
            qwen4_ple_gate_and_norm_launch(
                ws.ple_kv, ws.hc_hidden, weights.ple.norm_key, weights.ple.norm_query, weights.ple.norm_conv,
                ws.ple_gv, ws.ple_gv_norm, total_T, Qwen4Config::RMS_EPS, stream);
            qwen4_ple_dilated_conv_prefill_launch(
                ws.ple_gv_norm, ws.ple_gv, weights.ple.conv1d_w, pools.ple_conv_state,
                d_state_slots, d_cu_seqlens_q, ws.hc_hidden, B, total_T, stream);
            Q4_PROF_END(prof ? &prof->ple_ms : nullptr);
            if (debug && debug->on_ple) debug->on_ple(ws.hc_hidden, total_T);
            attn_norm_done = false;
        }

        // Attention sublayer (GDN or QSA)
        run_hc_mix(lw.attn_hc, ws.hc_hidden, ws.mixed_in, ws.hc_inj, total_T, true, stream, prof, false, attn_norm_done);
        if (capture_aux_hidden && ws.aux_hidden) {
            int cap_slot = dflash_capture_slot(l);
            if (cap_slot >= 0) {
                launch_copy_aux_hidden(
                    ws.mixed_in, ws.aux_hidden, total_T, cap_slot, stream,
                    H, Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS);
            }
        }

        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_idx(l);
            { Q4_PROF_BEGIN(prof ? &prof->gdn_qkvz_ms : nullptr, stream);
              if (lw.gdn.w_qkv_fitq.valid()) {
                  q4_fitq_linear_pair_strided(
                      ctx.cublas, ws.mixed_in, lw.gdn.w_qkv_fitq, lw.gdn.w_z_fitq,
                      ws.gdn_qkvz, ws.gdn_qkvz + Qwen4Config::GDN_CONV_DIM,
                      ws.fitq_act, total_T, Qwen4Config::GDN_QKVZ_DIM, stream);
              } else {
                  q4_dense_linear(ctx.cublas, ws.mixed_in, lw.gdn.w_qkvz, lw.gdn.w_qkvz_fp8, lw.gdn.w_qkv_fitq,
                                  ws.gdn_qkvz, ws, total_T, Qwen4Config::GDN_QKVZ_DIM, H, stream);
              }
              Q4_PROF_END(prof ? &prof->gdn_qkvz_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_ba_ms : nullptr, stream);
              gemm_bf16_tn(ctx.cublas, ws.mixed_in, lw.gdn.w_ba, ws.gdn_ba,
                           total_T, Qwen4Config::GDN_BA_DIM, H, stream);
              Q4_PROF_END(prof ? &prof->gdn_ba_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_conv_ms : nullptr, stream);
              qwen4_gdn_conv1d_prefill_launch(
                  ws.gdn_qkvz, lw.gdn.conv1d_w, pools.gdn_conv[gi],
                  d_state_slots, d_cu_seqlens_q, ws.gdn_conv_out, B, total_T, stream);
              Q4_PROF_END(prof ? &prof->gdn_conv_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_ssm_ms : nullptr, stream);
              qwen4_gdn_chunked_prefill_launch(
                  ws.gdn_conv_out, ws.gdn_ba, lw.gdn.A_log, lw.gdn.dt_bias,
                  pools.gdn_ssm[gi], d_state_slots, d_cu_seqlens_q, ws.gdn_normed,
                  ws.gdn_pf_ws, B, total_T, stream,
                  ws.gdn_qkvz, lw.gdn.norm_w, Qwen4Config::RMS_EPS);
              Q4_PROF_END(prof ? &prof->gdn_ssm_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_out_ms : nullptr, stream);
              q4_dense_linear(ctx.cublas, ws.gdn_normed, lw.gdn.w_out, lw.gdn.w_out_fp8, lw.gdn.w_out_fitq,
                              ws.sub_out, ws, total_T, H, Qwen4Config::GDN_V_DIM, stream);
              Q4_PROF_END(prof ? &prof->gdn_out_ms : nullptr); }
        } else {
            int qi = Qwen4Config::qsa_idx(l);
            { Q4_PROF_BEGIN(prof ? &prof->qsa_qkv_ms : nullptr, stream);
              q4_run_qsa_qkv(ctx.cublas, ws.mixed_in, lw.qsa, ws.qsa_qkv, ws.qsa_iqk, ws, total_T, stream);
              qwen4_qsa_qkv_prep_and_kv_write_launch(
                  ws.qsa_qkv, lw.qsa.q_norm, lw.qsa.k_norm, ws.rope_cos, ws.rope_sin, d_positions,
                  ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
                  d_slot_mapping, total_T, Qwen4Config::RMS_EPS, stream,
                  nullptr, 0, d_mrope_pos);
              Q4_PROF_END(prof ? &prof->qsa_qkv_ms : nullptr); }

            // Always update QSA indexer K (needed for future turns > 2048!)
            { Q4_PROF_BEGIN(prof ? &prof->qsa_iqk_ms : nullptr, stream);
              qwen4_qsa_indexer_k_prefill_launch(
                  ws.qsa_iqk, lw.qsa.index_k_norm, ws.rope_cos, ws.rope_sin,
                  d_block_tables, d_state_slots, d_cu_seqlens_q, d_kv_lens,
                  pools.index_k_cache[qi], pools.qsa_index_k_tail[qi],
                  B, max_q_len, max_blocks_per_seq, Qwen4Config::RMS_EPS, stream,
                  d_mrope_pos, pools.qsa_tail_mrope_pos[qi]);
              Q4_PROF_END(prof ? &prof->qsa_iqk_ms : nullptr); }

            int32_t* top_groups_ptr = nullptr;
            if (max_kv_len_hint > DENSE_MAX_LEN) {
                Q4_PROF_BEGIN(prof ? &prof->qsa_idx_ms : nullptr, stream);
                qwen4_qsa_indexer_q_prep_launch(
                    ws.qsa_iqk, lw.qsa.index_q_norm, ws.rope_cos, ws.rope_sin, d_positions,
                    ws.qsa_iq, total_T, Qwen4Config::RMS_EPS, stream, d_mrope_pos);

                int stride = std::max(Qwen4Config::INDEX_GROUP_BUDGET + 1, (max_kv_len_hint + 3) / 4);
                int q_chunk = std::min(total_T, std::max(1, (int)(ws.qsa_score_cap_floats / (size_t)stride)));
                for (int q_off = 0; q_off < total_T; q_off += q_chunk) {
                    int nq = std::min(q_chunk, total_T - q_off);
                    qwen4_qsa_select_topk_groups_launch(
                        ws.qsa_iq + (size_t)q_off * Qwen4Config::INDEX_Q_HEADS * 128,
                        pools.index_k_cache[qi], d_block_tables,
                        d_q_seq_idx ? (d_q_seq_idx + q_off) : nullptr,
                        d_positions + q_off,
                        ws.qsa_score_scratch,
                        ws.qsa_top_groups + (size_t)q_off * Qwen4Config::INDEX_GROUP_BUDGET,
                        nq, d_q_seq_idx ? 0 : total_T, max_blocks_per_seq, stride, stream);
                }
                top_groups_ptr = ws.qsa_top_groups;
                Q4_PROF_END(prof ? &prof->qsa_idx_ms : nullptr);
            }

            { Q4_PROF_BEGIN(prof ? &prof->qsa_attn_ms : nullptr, stream);
              qwen4_qsa_attn_prefill_fp8_launch(
                  ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
                  d_block_tables, d_cu_seqlens_q, d_kv_lens, top_groups_ptr,
                  ws.qsa_attn_o, B, max_q_len, max_kv_len_hint, max_blocks_per_seq, stream);
              Q4_PROF_END(prof ? &prof->qsa_attn_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->qsa_o_ms : nullptr, stream);
              q4_dense_linear(ctx.cublas, ws.qsa_attn_o, lw.qsa.w_o, lw.qsa.w_o_fp8, lw.qsa.w_o_fitq,
                              ws.sub_out, ws, total_T, H, Qwen4Config::ATTN_Q_DIM, stream);
              Q4_PROF_END(prof ? &prof->qsa_o_ms : nullptr); }
        }

        // Fused Attention inject_add + MLP GroupRMSNorm(+1) (+ MLP w_inject dot when total_T > 8 or HC FP8/FITQ!)
        const bool fuse_inj_pf = (total_T > 8 || lw.mlp_hc.w_down_fp8.valid() || lw.mlp_hc.w_down_fitq.valid());
        { Q4_PROF_BEGIN(prof ? &prof->hc_inj_add_ms : nullptr, stream);
          qwen4_hc_inject_add_rmsnorm_launch(
              ws.hc_hidden, ws.sub_out, ws.hc_inj, lw.mlp_hc.hc_norm, ws.hc_normed,
              total_T, Qwen4Config::RMS_EPS, stream,
              fuse_inj_pf ? lw.mlp_hc.w_inject : nullptr,
              fuse_inj_pf ? ws.hc_inj : nullptr);
          Q4_PROF_END(prof ? &prof->hc_inj_add_ms : nullptr); }

        // MLP MoE sublayer (norm_already_done=true!)
        run_hc_mix(lw.mlp_hc, ws.hc_hidden, ws.mixed_in, ws.hc_inj, total_T, true, stream, prof, false, true);
        run_moe_layer(l, ws.mixed_in, ws.sub_out, total_T, stream, false, prof);

        bool fuse_next_norm = (l + 1 < Qwen4Config::NUM_LAYERS && (l + 1) != Qwen4Config::PLE_LAYER_IDX);
        { Q4_PROF_BEGIN(prof ? &prof->hc_inj_add_ms : nullptr, stream);
          if (fuse_next_norm) {
              const bool fuse_next_inj = (total_T > 8 || weights.layers[l + 1].attn_hc.w_down_fp8.valid() ||
                                          weights.layers[l + 1].attn_hc.w_down_fitq.valid());
              qwen4_hc_inject_add_rmsnorm_launch(
                  ws.hc_hidden, ws.sub_out, ws.hc_inj, weights.layers[l + 1].attn_hc.hc_norm, ws.hc_normed,
                  total_T, Qwen4Config::RMS_EPS, stream,
                  fuse_next_inj ? weights.layers[l + 1].attn_hc.w_inject : nullptr,
                  fuse_next_inj ? ws.hc_inj : nullptr);
          } else {
              qwen4_hc_inject_add_launch(ws.hc_hidden, ws.sub_out, ws.hc_inj, total_T, stream);
          }
          Q4_PROF_END(prof ? &prof->hc_inj_add_ms : nullptr); }
        attn_norm_done = fuse_next_norm;

        if (debug && debug->on_layer) debug->on_layer(l, ws.hc_hidden, total_T);
    }

    if (!compute_logits) {
        if (prof) { local_prof.flush(); g_q4_prof = nullptr; }
        return nullptr;
    }

    // Final HC mixer (use_combine=false) + lm_head on last token of each seq
    if (debug && debug->on_final_mixer) {
        run_hc_mix(weights.final_mixer, ws.hc_hidden, ws.final_mixed, nullptr, total_T, false, stream, prof, true);
        debug->on_final_mixer(ws.final_mixed, total_T);
        qwen4_gather_last_rows_launch(ws.final_mixed, d_last_indices, ws.gathered_h, B, H, stream);
    } else {
        // Fast path: gather last HC rows [B, 8192] first, then run final mixer on just B tokens!
        qwen4_gather_last_rows_launch(ws.hc_hidden, d_last_indices, ws.hc_up, B, HC_H, stream);
        run_hc_mix(weights.final_mixer, ws.hc_up, ws.gathered_h, nullptr, B, false, stream, prof, true);
    }

    { Q4_PROF_BEGIN(prof ? &prof->lm_head_ms : nullptr, stream);
      q4_dense_linear(ctx.cublas, ws.gathered_h, weights.lm_head, weights.lm_head_fp8, weights.lm_head_fitq,
                      ws.logits, ws, B, Qwen4Config::VOCAB_SIZE, H, stream);
      Q4_PROF_END(prof ? &prof->lm_head_ms : nullptr); }
    if (prof) { local_prof.flush(); g_q4_prof = nullptr; }
    return ws.logits;
}

__nv_bfloat16* Qwen4Model::forward_decode(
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
    Qwen4ProfileStats* prof,
    bool capture_aux_hidden
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;
    const int T = B * q_len;
    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX; // 2051

    Q4EventProf local_prof;
    if (prof) { local_prof.begin(stream); g_q4_prof = &local_prof; }

    { Q4_PROF_BEGIN(prof ? &prof->embed_ms : nullptr, stream);
      if (weights.embed_int8row.valid()) {
          qwen4_fitq_embed_int8row_repeat_hc_launch(d_token_ids, weights.embed_int8row, ws.hc_hidden, T, stream);
      } else {
          qwen4_embed_repeat_hc_launch(d_token_ids, weights.embed_tokens, ws.hc_hidden, T, stream);
      }
      Q4_PROF_END(prof ? &prof->embed_ms : nullptr); }

    bool norm_done = false;
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = weights.layers[l];

        if (l == Qwen4Config::PLE_LAYER_IDX) {
            Q4_PROF_BEGIN(prof ? &prof->ple_ms : nullptr, stream);
            if (weights.ple.d_ngram_table_bf16 != nullptr) {
                qwen4_fitq_ple_ngram_gather_bf16_decode_verify_launch(
                    d_token_ids, d_state_slots, pools.ple_tok_hist,
                    commit_inplace ? nullptr : ws.ple_tok_hist_inter,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.d_ngram_table_bf16, ws.ple_emb, B, q_len, commit_inplace, stream);
            } else if (weights.ple.ngram_int8row.valid()) {
                qwen4_fitq_ple_ngram_gather_decode_verify_launch(
                    d_token_ids, d_state_slots, pools.ple_tok_hist,
                    commit_inplace ? nullptr : ws.ple_tok_hist_inter,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.ngram_int8row, ws.ple_emb, B, q_len, commit_inplace, stream);
            } else if (weights.ple.ngram_packedrow.valid()) {
                qwen4_fitq_ple_ngram_gather_packedrow_decode_verify_launch(
                    d_token_ids, d_state_slots, pools.ple_tok_hist,
                    commit_inplace ? nullptr : ws.ple_tok_hist_inter,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.ngram_packedrow, ws.ple_emb, B, q_len, commit_inplace, stream);
            } else {
                qwen4_ple_ngram_gather_decode_verify_launch(
                    d_token_ids, d_state_slots, pools.ple_tok_hist,
                    commit_inplace ? nullptr : ws.ple_tok_hist_inter,
                    weights.ple.d_multipliers, weights.ple.d_head_offsets, weights.ple.d_head_vocab_sizes,
                    weights.ple.d_ngram_table, weights.ple.ngram_weight_scale,
                    ws.ple_emb, B, q_len, commit_inplace, stream);
            }
            if (weights.ple.w_key_fitq.valid()) {
                q4_fitq_linear_pair_strided(
                    ctx.cublas, ws.ple_emb, weights.ple.w_key_fitq, weights.ple.w_val_fitq,
                    ws.ple_kv, ws.ple_kv + HC_H, ws.fitq_act, T, HC_H + H, stream);
            } else {
                gemm_bf16_tn(ctx.cublas, ws.ple_emb, weights.ple.w_kv, ws.ple_kv,
                             T, HC_H + H, Qwen4Config::PLE_EMBED_DIM, stream);
            }
            __nv_bfloat16* gv_norm_dst = commit_inplace ? ws.ple_gv_norm : ws.ple_ver_gv_norm;
            qwen4_ple_gate_and_norm_launch(
                ws.ple_kv, ws.hc_hidden, weights.ple.norm_key, weights.ple.norm_query, weights.ple.norm_conv,
                ws.ple_gv, gv_norm_dst, T, Qwen4Config::RMS_EPS, stream);
            qwen4_ple_dilated_conv_decode_verify_launch(
                gv_norm_dst, ws.ple_gv, weights.ple.conv1d_w, pools.ple_conv_state,
                d_state_slots, ws.hc_hidden, B, q_len, commit_inplace, stream);
            norm_done = false;
            Q4_PROF_END(prof ? &prof->ple_ms : nullptr);
        }

        run_hc_mix(lw.attn_hc, ws.hc_hidden, ws.mixed_in, ws.hc_inj, T, true, stream, prof, false, norm_done);
        if (capture_aux_hidden && ws.aux_hidden) {
            int cap_slot = dflash_capture_slot(l);
            if (cap_slot >= 0) {
                launch_copy_aux_hidden(
                    ws.mixed_in, ws.aux_hidden, T, cap_slot, stream,
                    H, Qwen4Config::DFLASH_NUM_CAPTURE_LAYERS);
            }
        }

        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_idx(l);
            __nv_bfloat16* conv_out_dst = commit_inplace ? ws.gdn_conv_out : ws.gdn_ver_conv_out[gi];
            __nv_bfloat16* ba_dst       = commit_inplace ? ws.gdn_ba       : ws.gdn_ver_ba[gi];
            __nv_bfloat16* conv_inter   = commit_inplace ? nullptr         : ws.gdn_ver_conv_inter[gi];

            if (!lw.gdn.w_qkvz_fp8.valid() && !lw.gdn.w_qkv_fitq.valid() && T <= 16) {
                Q4_PROF_BEGIN(prof ? &prof->gdn_qkvz_ms : nullptr, stream);
                bf16_tc_gemm_split2_launch(
                    ws.mixed_in, lw.gdn.w_qkvz_ba, ws.gdn_qkvz, ba_dst,
                    T, Qwen4Config::GDN_QKVZ_DIM, Qwen4Config::GDN_BA_DIM, H, stream);
                Q4_PROF_END(prof ? &prof->gdn_qkvz_ms : nullptr);
            } else {
                { Q4_PROF_BEGIN(prof ? &prof->gdn_qkvz_ms : nullptr, stream);
                  if (lw.gdn.w_qkv_fitq.valid()) {
                      q4_fitq_linear_pair_strided(
                          ctx.cublas, ws.mixed_in, lw.gdn.w_qkv_fitq, lw.gdn.w_z_fitq,
                          ws.gdn_qkvz, ws.gdn_qkvz + Qwen4Config::GDN_CONV_DIM,
                          ws.fitq_act, T, Qwen4Config::GDN_QKVZ_DIM, stream);
                  } else {
                      q4_dense_linear(ctx.cublas, ws.mixed_in, lw.gdn.w_qkvz, lw.gdn.w_qkvz_fp8, lw.gdn.w_qkv_fitq,
                                      ws.gdn_qkvz, ws, T, Qwen4Config::GDN_QKVZ_DIM, H, stream);
                  }
                  Q4_PROF_END(prof ? &prof->gdn_qkvz_ms : nullptr); }
                { Q4_PROF_BEGIN(prof ? &prof->gdn_ba_ms : nullptr, stream);
                  gemm_bf16_tn(ctx.cublas, ws.mixed_in, lw.gdn.w_ba, ba_dst,
                               T, Qwen4Config::GDN_BA_DIM, H, stream);
                  Q4_PROF_END(prof ? &prof->gdn_ba_ms : nullptr); }
            }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_conv_ms : nullptr, stream);
              qwen4_gdn_conv1d_decode_verify_launch(
                  ws.gdn_qkvz, lw.gdn.conv1d_w, pools.gdn_conv[gi], conv_inter,
                  d_state_slots, conv_out_dst, B, q_len, commit_inplace, stream);
              Q4_PROF_END(prof ? &prof->gdn_conv_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_ssm_ms : nullptr, stream);
              qwen4_gdn_recurrent_decode_verify_launch(
                  conv_out_dst, ba_dst, lw.gdn.A_log, lw.gdn.dt_bias,
                  pools.gdn_ssm[gi], d_state_slots, ws.gdn_out, B, q_len, commit_inplace, stream);
              Q4_PROF_END(prof ? &prof->gdn_ssm_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_norm_ms : nullptr, stream);
              qwen4_gdn_rmsnorm_sigmoid_gated_launch(
                  ws.gdn_out, ws.gdn_qkvz, lw.gdn.norm_w, ws.gdn_normed,
                  T, Qwen4Config::RMS_EPS, stream);
              Q4_PROF_END(prof ? &prof->gdn_norm_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->gdn_out_ms : nullptr, stream);
              q4_dense_linear(ctx.cublas, ws.gdn_normed, lw.gdn.w_out, lw.gdn.w_out_fp8, lw.gdn.w_out_fitq,
                              ws.sub_out, ws, T, H, Qwen4Config::GDN_V_DIM, stream);
              Q4_PROF_END(prof ? &prof->gdn_out_ms : nullptr); }
        } else {
            int qi = Qwen4Config::qsa_idx(l);
            if (!lw.qsa.w_qkv_fp8.valid() && !lw.qsa.w_q_fitq.valid() && !lw.qsa.w_index_qk_fitq.valid() && T <= 16) {
                { Q4_PROF_BEGIN(prof ? &prof->qsa_qkv_ms : nullptr, stream);
                  bf16_tc_gemm_split2_launch(
                      ws.mixed_in, lw.qsa.w_qkv_iqk, ws.qsa_qkv, ws.qsa_iqk,
                      T, Qwen4Config::ATTN_QKV_DIM, Qwen4Config::INDEX_QK_DIM, H, stream);
                  qwen4_qsa_qkv_prep_and_kv_write_launch(
                      ws.qsa_qkv, lw.qsa.q_norm, lw.qsa.k_norm, ws.rope_cos, ws.rope_sin, d_positions,
                      ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
                      d_slot_mapping, T, Qwen4Config::RMS_EPS, stream,
                      nullptr, 0, nullptr, d_state_slots, pools.slot_mrope_delta, q_len);
                  Q4_PROF_END(prof ? &prof->qsa_qkv_ms : nullptr); }
                { Q4_PROF_BEGIN(prof ? &prof->qsa_iqk_ms : nullptr, stream);
                  qwen4_qsa_indexer_k_decode_verify_launch(
                      ws.qsa_iqk, lw.qsa.index_k_norm, ws.rope_cos, ws.rope_sin,
                      d_block_tables, d_state_slots, d_seq_lens,
                      pools.index_k_cache[qi], pools.qsa_index_k_tail[qi],
                      commit_inplace ? nullptr : ws.qsa_ver_ik[qi],
                      B, q_len, max_blocks_per_seq, commit_inplace, Qwen4Config::RMS_EPS, stream,
                      nullptr, nullptr, pools.slot_mrope_delta, pools.qsa_tail_mrope_pos[qi]);
                  Q4_PROF_END(prof ? &prof->qsa_iqk_ms : nullptr); }
            } else {
                { Q4_PROF_BEGIN(prof ? &prof->qsa_qkv_ms : nullptr, stream);
                  q4_run_qsa_qkv(ctx.cublas, ws.mixed_in, lw.qsa, ws.qsa_qkv, ws.qsa_iqk, ws, T, stream);
                  qwen4_qsa_qkv_prep_and_kv_write_launch(
                      ws.qsa_qkv, lw.qsa.q_norm, lw.qsa.k_norm, ws.rope_cos, ws.rope_sin, d_positions,
                      ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
                      d_slot_mapping, T, Qwen4Config::RMS_EPS, stream,
                      nullptr, 0, nullptr, d_state_slots, pools.slot_mrope_delta, q_len);
                  Q4_PROF_END(prof ? &prof->qsa_qkv_ms : nullptr); }

                { Q4_PROF_BEGIN(prof ? &prof->qsa_iqk_ms : nullptr, stream);
                  qwen4_qsa_indexer_k_decode_verify_launch(
                      ws.qsa_iqk, lw.qsa.index_k_norm, ws.rope_cos, ws.rope_sin,
                      d_block_tables, d_state_slots, d_seq_lens,
                      pools.index_k_cache[qi], pools.qsa_index_k_tail[qi],
                      commit_inplace ? nullptr : ws.qsa_ver_ik[qi],
                      B, q_len, max_blocks_per_seq, commit_inplace, Qwen4Config::RMS_EPS, stream,
                      nullptr, nullptr, pools.slot_mrope_delta, pools.qsa_tail_mrope_pos[qi]);
                  Q4_PROF_END(prof ? &prof->qsa_iqk_ms : nullptr); }
            }

            int32_t* top_groups_ptr = nullptr;
            { Q4_PROF_BEGIN(prof ? &prof->qsa_attn_ms : nullptr, stream);
              if (max_seq_len_hint > DENSE_MAX_LEN) {
                  qwen4_qsa_indexer_q_prep_launch(
                      ws.qsa_iqk, lw.qsa.index_q_norm, ws.rope_cos, ws.rope_sin, d_positions,
                      ws.qsa_iq, T, Qwen4Config::RMS_EPS, stream,
                      nullptr, d_state_slots, pools.slot_mrope_delta, q_len);
                  int stride = std::max(Qwen4Config::INDEX_GROUP_BUDGET + 1, (max_seq_len_hint + 3) / 4);
                  // Chunk cleanly by sequence batch so >256K/512K/1M decode never overflows qsa_score_scratch!
                  // 100% CUDA-graph safe (b_chunk depends only on static B, q_len, max_seq_len_hint).
                  int b_chunk = std::min(B, std::max(1, (int)(ws.qsa_score_cap_floats / ((size_t)q_len * (size_t)stride))));
                  for (int b_off = 0; b_off < B; b_off += b_chunk) {
                      int nb = std::min(b_chunk, B - b_off);
                      int q_off = b_off * q_len;
                      qwen4_qsa_select_topk_groups_launch(
                          ws.qsa_iq + (size_t)q_off * Qwen4Config::INDEX_Q_HEADS * 128,
                          pools.index_k_cache[qi],
                          d_block_tables + (size_t)b_off * max_blocks_per_seq,
                          nullptr,
                          d_positions + q_off,
                          ws.qsa_score_scratch,
                          ws.qsa_top_groups + (size_t)q_off * Qwen4Config::INDEX_GROUP_BUDGET,
                          nb * q_len, q_len, max_blocks_per_seq, stride, stream);
                  }
                  top_groups_ptr = ws.qsa_top_groups;
              }

              qwen4_qsa_attn_decode_fp8_launch(
                  ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
                  d_block_tables, d_seq_lens, top_groups_ptr,
                  ws.qsa_attn_o, ws.fa_splitk_out, ws.fa_splitk_lse,
                  B, q_len, max_blocks_per_seq, max_seq_len_hint, stream);
              Q4_PROF_END(prof ? &prof->qsa_attn_ms : nullptr); }
            { Q4_PROF_BEGIN(prof ? &prof->qsa_o_ms : nullptr, stream);
              q4_dense_linear(ctx.cublas, ws.qsa_attn_o, lw.qsa.w_o, lw.qsa.w_o_fp8, lw.qsa.w_o_fitq,
                              ws.sub_out, ws, T, H, Qwen4Config::ATTN_Q_DIM, stream);
              Q4_PROF_END(prof ? &prof->qsa_o_ms : nullptr); }
        }

        // Fused attn inject_add + mlp_hc GroupRMSNorm(+1) (+ mlp_hc w_inject when T > 8 or HC FP8/FITQ)
        const bool fuse_inj_dec = (T > 8 || lw.mlp_hc.w_down_fp8.valid() || lw.mlp_hc.w_down_fitq.valid());
        { Q4_PROF_BEGIN(prof ? &prof->hc_inj_add_ms : nullptr, stream);
          qwen4_hc_inject_add_rmsnorm_launch(
              ws.hc_hidden, ws.sub_out, ws.hc_inj,
              lw.mlp_hc.hc_norm, ws.hc_normed, T, Qwen4Config::RMS_EPS, stream,
              fuse_inj_dec ? lw.mlp_hc.w_inject : nullptr,
              fuse_inj_dec ? ws.hc_inj : nullptr);
          Q4_PROF_END(prof ? &prof->hc_inj_add_ms : nullptr); }

        run_hc_mix(lw.mlp_hc, ws.hc_hidden, ws.mixed_in, ws.hc_inj, T, true, stream, prof, false, /*norm_already_done=*/true);
        run_moe_layer(l, ws.mixed_in, ws.sub_out, T, stream, /*force_decode_kernel=*/true, prof);

        // Fused mlp inject_add + next sublayer GroupRMSNorm(+1) (except before PLE at layer 1!)
        if (l + 1 == Qwen4Config::PLE_LAYER_IDX) {
            Q4_PROF_BEGIN(prof ? &prof->hc_inj_add_ms : nullptr, stream);
            qwen4_hc_inject_add_launch(ws.hc_hidden, ws.sub_out, ws.hc_inj, T, stream);
            Q4_PROF_END(prof ? &prof->hc_inj_add_ms : nullptr);
            norm_done = false;
        } else {
            const bool has_next_layer = (l + 1 < Qwen4Config::NUM_LAYERS);
            const __nv_bfloat16* next_norm_w = has_next_layer
                ? weights.layers[l + 1].attn_hc.hc_norm
                : weights.final_mixer.hc_norm;
            const __nv_bfloat16* next_w_inj =
                (has_next_layer && (T > 8 || weights.layers[l + 1].attn_hc.w_down_fp8.valid() ||
                                    weights.layers[l + 1].attn_hc.w_down_fitq.valid()))
                ? weights.layers[l + 1].attn_hc.w_inject
                : nullptr;
            Q4_PROF_BEGIN(prof ? &prof->hc_inj_add_ms : nullptr, stream);
            qwen4_hc_inject_add_rmsnorm_launch(
                ws.hc_hidden, ws.sub_out, ws.hc_inj,
                next_norm_w, ws.hc_normed, T, Qwen4Config::RMS_EPS, stream,
                next_w_inj, next_w_inj ? ws.hc_inj : nullptr);
            Q4_PROF_END(prof ? &prof->hc_inj_add_ms : nullptr);
            norm_done = true;
        }
    }

    run_hc_mix(weights.final_mixer, ws.hc_hidden, ws.final_mixed, nullptr, T, false, stream, prof, true, norm_done);
    { Q4_PROF_BEGIN(prof ? &prof->lm_head_ms : nullptr, stream);
      q4_dense_linear(ctx.cublas, ws.final_mixed, weights.lm_head, weights.lm_head_fp8, weights.lm_head_fitq,
                      ws.logits, ws, T, Qwen4Config::VOCAB_SIZE, H, stream);
      Q4_PROF_END(prof ? &prof->lm_head_ms : nullptr); }
    if (prof) {
        local_prof.flush();
        g_q4_prof = nullptr;
    }
    return ws.logits;
}

void Qwen4Model::commit_verify(
    const int32_t* d_state_slots,
    const int32_t* d_seq_lens_before,
    const int32_t* d_commit_lens,
    int B,
    int q_len,
    cudaStream_t stream
) {
    // 1) Replay accepted steps on all 30 GDN layers + commit conv states (2 launches total)
    qwen4_gdn_commit_replay_states_launch(
        pools.d_gdn_ssm_ptrs, pools.d_gdn_conv_ptrs, ws.d_gdn_ver_conv_inter_ptrs,
        ws.d_gdn_ver_conv_out_ptrs, ws.d_gdn_ver_ba_ptrs,
        pools.d_gdn_A_log_ptrs, pools.d_gdn_dt_bias_ptrs,
        d_state_slots, d_commit_lens, B, q_len, stream);

    // 2) Commit PLE token history + dilated conv state (1 launch)
    qwen4_ple_commit_verify_launch(
        pools.ple_tok_hist, ws.ple_tok_hist_inter,
        pools.ple_conv_state, ws.ple_ver_gv_norm,
        d_state_slots, d_commit_lens, B, q_len, stream);

    // 3) Commit QSA index_k_tail (+ tail M-RoPE pos) across all 10 QSA layers (1 launch)
    qwen4_qsa_indexer_commit_tail_launch(
        pools.d_qsa_tail_ptrs, ws.d_qsa_ver_ik_ptrs,
        d_state_slots, d_seq_lens_before, d_commit_lens, B, q_len, stream,
        pools.d_qsa_tail_mrope_ptrs);
}

void Qwen4Model::forward_qsa_layer_debug(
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
    cudaStream_t stream
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX;
    const auto& lw = weights.layers[layer_idx];
    int qi = Qwen4Config::qsa_idx(layer_idx);

    q4_run_qsa_qkv(ctx.cublas, d_x_in, lw.qsa, ws.qsa_qkv, ws.qsa_iqk, ws, T, stream);
    qwen4_qsa_qkv_prep_and_kv_write_launch(
        ws.qsa_qkv, lw.qsa.q_norm, lw.qsa.k_norm, ws.rope_cos, ws.rope_sin, d_positions,
        ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
        d_slot_mapping, T, Qwen4Config::RMS_EPS, stream);

    if (is_prefill) {
        qwen4_qsa_indexer_k_prefill_launch(
            ws.qsa_iqk, lw.qsa.index_k_norm, ws.rope_cos, ws.rope_sin,
            d_block_tables, d_state_slots, d_cu_seqlens_q, d_kv_lens,
            pools.index_k_cache[qi], pools.qsa_index_k_tail[qi],
            B, T, max_blocks_per_seq, Qwen4Config::RMS_EPS, stream);
    } else {
        qwen4_qsa_indexer_k_decode_verify_launch(
            ws.qsa_iqk, lw.qsa.index_k_norm, ws.rope_cos, ws.rope_sin,
            d_block_tables, d_state_slots, d_kv_lens,
            pools.index_k_cache[qi], pools.qsa_index_k_tail[qi], nullptr,
            B, T / B, max_blocks_per_seq, true, Qwen4Config::RMS_EPS, stream);
    }

    int32_t* top_groups_ptr = nullptr;
    if (max_kv_len_hint > DENSE_MAX_LEN) {
        qwen4_qsa_indexer_q_prep_launch(
            ws.qsa_iqk, lw.qsa.index_q_norm, ws.rope_cos, ws.rope_sin, d_positions,
            ws.qsa_iq, T, Qwen4Config::RMS_EPS, stream);
        int stride = std::max(Qwen4Config::INDEX_GROUP_BUDGET + 1, (max_kv_len_hint + 3) / 4);
        int q_chunk = std::min(T, std::max(1, (int)(ws.qsa_score_cap_floats / (size_t)stride)));
        for (int q_off = 0; q_off < T; q_off += q_chunk) {
            int nq = std::min(q_chunk, T - q_off);
            qwen4_qsa_select_topk_groups_launch(
                ws.qsa_iq + (size_t)q_off * Qwen4Config::INDEX_Q_HEADS * 128,
                pools.index_k_cache[qi], d_block_tables,
                d_q_seq_idx ? (d_q_seq_idx + q_off) : nullptr,
                d_positions + q_off,
                ws.qsa_score_scratch,
                ws.qsa_top_groups + (size_t)q_off * Qwen4Config::INDEX_GROUP_BUDGET,
                nq, d_q_seq_idx ? 0 : (is_prefill ? T : (T / B)), max_blocks_per_seq, stride, stream);
        }
        top_groups_ptr = ws.qsa_top_groups;
        if (d_top_groups_out != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_top_groups_out, ws.qsa_top_groups,
                                       (size_t)T * Qwen4Config::INDEX_GROUP_BUDGET * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    if (is_prefill) {
        qwen4_qsa_attn_prefill_fp8_launch(
            ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
            d_block_tables, d_cu_seqlens_q, d_kv_lens, top_groups_ptr,
            ws.qsa_attn_o, B, T, max_kv_len_hint, max_blocks_per_seq, stream);
    } else {
        qwen4_qsa_attn_decode_fp8_launch(
            ws.qsa_q, ws.qsa_gate, pools.k_cache[qi], pools.v_cache[qi],
            d_block_tables, d_kv_lens, top_groups_ptr,
            ws.qsa_attn_o, ws.fa_splitk_out, ws.fa_splitk_lse,
            B, T / B, max_blocks_per_seq, max_kv_len_hint, stream);
    }
    q4_dense_linear(ctx.cublas, ws.qsa_attn_o, lw.qsa.w_o, lw.qsa.w_o_fp8, lw.qsa.w_o_fitq,
                    d_out, ws, T, H, Qwen4Config::ATTN_Q_DIM, stream);
}

void Qwen4Model::destroy() {
    if (ws.moe_ev_fork) { cudaEventDestroy(ws.moe_ev_fork); ws.moe_ev_fork = nullptr; }
    if (ws.moe_ev_join) { cudaEventDestroy(ws.moe_ev_join); ws.moe_ev_join = nullptr; }
    pools.state_arena.release();
    pools.kv_arena.release();
    ws.arena.release();
    weights.destroy();
    ctx.destroy();
}

} // namespace amperegen
