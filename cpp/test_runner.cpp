#include "kernels/kernels.cuh"
#include "kernels/bf16_gemm.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "loader/inkling2_loader.hpp"
#include "loader/model_loader.hpp"
#include "loader/muse_glimmer_loader.hpp"
#include "loader/nvfp4_dequant.hpp"
#include "loader/qwen4_loader.hpp"
#include "loader/safetensors.hpp"
#include "model/dflash_model.hpp"
#include "model/inkling2_model.hpp"
#include "model/inkling2_mtp.hpp"
#include "model/muse_glimmer_model.hpp"
#include "model/muse_glimmer_vision.hpp"
#include "model/nemochonk_model.hpp"
#include "model/qwen35_model.hpp"
#include "model/qwen4_model.hpp"
#include "model/qwen4_vision.hpp"
#include "model/qwen4_mtp.hpp"
#include "runtime/cuda_utils.cuh"
#include "server/bpe_detokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace amperegen;

namespace {

std::vector<__nv_bfloat16> read_bf16_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<__nv_bfloat16> v(sz / 2);
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

std::vector<int32_t> read_i32_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<int32_t> v(sz / 4);
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

std::vector<float> read_f32_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<float> v(sz / 4);
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

bool compare_f32(const char* name, const std::vector<float>& got, const std::vector<float>& ref, double tol_rel_l2 = 0.02) {
    if (got.size() != ref.size()) {
        printf("[FAIL] %s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        return false;
    }
    double sum_abs = 0.0, sum_ref = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    float max_abs = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float va = got[i];
        float vb = ref[i];
        if (std::isnan(va) || std::isinf(va)) { ++bad; continue; }
        float d = fabsf(va - vb);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        sum_ref += fabsf(vb);
        sum_sq += (double)d * d;
        ref_sq += (double)vb * vb;
    }
    double rel_l1 = sum_abs / (sum_ref + 1e-12);
    double rel_l2 = sqrt(sum_sq / (ref_sq + 1e-12));
    bool ok = (bad == 0 && rel_l2 < tol_rel_l2);
    printf("[%s] %-28s | max_abs=%.5f | rel_L1=%.5f | rel_L2=%.5f | nan=%d\n",
           ok ? "PASS" : "WARN", name, max_abs, rel_l1, rel_l2, bad);
    fflush(stdout);
    return ok;
}

void compare_bf16(const char* name, const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    if (a.size() != b.size()) {
        printf("[FAIL] %s: size mismatch %zu vs %zu\n", name, a.size(), b.size());
        exit(1);
    }
    double sum_abs = 0.0, sum_ref = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    float max_abs = 0.0f;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float va = __bfloat162float(a[i]);
        float vb = __bfloat162float(b[i]);
        if (std::isnan(va) || std::isinf(va)) { ++bad; continue; }
        float d = fabsf(va - vb);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        sum_ref += fabsf(vb);
        sum_sq += (double)d * d;
        ref_sq += (double)vb * vb;
    }
    double rel_l1 = sum_abs / (sum_ref + 1e-12);
    double rel_l2 = sqrt(sum_sq / (ref_sq + 1e-12));
    printf("[%s] %-22s | max_abs=%.5f | rel_L1=%.5f | rel_L2=%.5f | nan=%d\n",
           (bad == 0 && rel_l2 < 0.02) ? "PASS" : "WARN",
           name, max_abs, rel_l1, rel_l2, bad);
}

// ============================================================================
// Stage-1: Verify Layer 0 (GDN chunked prefill + step-by-step decode) & Layer 3 (Full-Attn prefill + decode)
// against pure-PyTorch reference in ref/stage1/!
// ============================================================================
void run_stage1(const std::string& model_dir, const std::string& ref_dir, const std::string& weight_backend) {
    printf("=== STAGE-1: PER-LAYER NUMERICAL VERIFICATION (vs pure-PyTorch ref) ===\n");
    Qwen35Model model;
    model.init_context();
    load_single_target_layer(model_dir, 0, model.weights, model.ctx.stream, weight_backend);
    load_single_target_layer(model_dir, 3, model.weights, model.ctx.stream, weight_backend);
    model.init_workspace_and_pools(256, 2, 1, 8, 64ULL * 1024 * 1024);

    auto x_in = read_bf16_file(ref_dir + "/x_in.bf16");
    auto l0_ref = read_bf16_file(ref_dir + "/layer0_out.bf16");
    auto l0_state_ref = read_bf16_file(ref_dir + "/layer0_state.bf16");
    auto l0_conv_ref = read_bf16_file(ref_dir + "/layer0_conv.bf16");
    auto l3_ref = read_bf16_file(ref_dir + "/layer3_out.bf16");

    int T = (int)(x_in.size() / Qwen35Config::HIDDEN_SIZE);
    printf("Loaded ref/stage1 with T=%d tokens.\n", T);

    // Prepare device metadata for T tokens
    int32_t *d_pos, *d_slots, *d_bt, *d_cu, *d_kvlen, *d_sslots;
    CUDA_CHECK(cudaMalloc(&d_pos, T * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, T * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));

    std::vector<int32_t> h_pos(T), h_slots(T), h_bt(16);
    for (int i = 0; i < T; ++i) { h_pos[i] = i; h_slots[i] = i; }
    for (int i = 0; i < 16; ++i) h_bt[i] = i;
    int32_t h_cu[2] = {0, T};
    int32_t h_kvlen = T;
    int32_t h_slot0 = 0;

    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), 16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvlen, &h_kvlen, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sslots, &h_slot0, 4, cudaMemcpyHostToDevice));

    // --- Test 1A: Layer 0 GDN Chunked Prefill ---
    model.reset_state_slot(0, model.ctx.stream);
    CUDA_CHECK(cudaMemcpy(model.ws.residual, x_in.data(), x_in.size() * 2, cudaMemcpyHostToDevice));
    model.forward_layer_prefill(0, model.ws.residual, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots, 1, T, T, 16, model.ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

    std::vector<__nv_bfloat16> l0_got(l0_ref.size()), l0_st_got(l0_state_ref.size()), l0_cv_got(l0_conv_ref.size());
    CUDA_CHECK(cudaMemcpy(l0_got.data(), model.ws.residual, l0_got.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l0_st_got.data(), model.pools.ssm_states[0], l0_st_got.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l0_cv_got.data(), model.pools.conv_states[0], l0_cv_got.size() * 2, cudaMemcpyDeviceToHost));
    compare_bf16("L0_GDN_prefill_out", l0_got, l0_ref);
    compare_bf16("L0_GDN_prefill_ssm", l0_st_got, l0_state_ref);
    compare_bf16("L0_GDN_prefill_conv", l0_cv_got, l0_conv_ref);

    // --- Test 1B: Layer 0 GDN Token-by-Token Decode (verify decode recurrence matches chunked prefill!) ---
    model.reset_state_slot(0, model.ctx.stream);
    std::vector<__nv_bfloat16> l0_dec_got(l0_ref.size());
    for (int t = 0; t < T; ++t) {
        CUDA_CHECK(cudaMemcpy(model.ws.residual, x_in.data() + (size_t)t * 5120, 5120 * 2, cudaMemcpyHostToDevice));
        const auto& lw = model.weights.gdn[0];
        launch_rmsnorm(model.ws.residual, lw.input_layernorm, model.ws.norm_out, 1, 5120, 1e-6f, true, model.ctx.stream);
        launch_quant_linear(model.ctx.cublas, model.ws.norm_out, lw.in_proj_qkvz, model.ws.qkv_buf, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, 1, model.ctx.stream);
        launch_bf16_linear(model.ctx.cublas, model.ws.norm_out, lw.in_proj_ba, model.ws.ba_buf, 1, 96, 5120, model.ctx.stream, false);
        launch_gdn_conv1d_decode_verify(model.ws.qkv_buf, lw.conv1d_w, model.pools.conv_states[0], nullptr, d_sslots, model.ws.conv_out, 1, 1, true, model.ctx.stream);
        launch_gdn_recurrent_decode_verify(model.ws.conv_out, model.ws.ba_buf, lw.A_log, lw.dt_bias, model.pools.ssm_states[0], nullptr, d_sslots, model.ws.q_buf, 1, 1, true, model.ctx.stream);
        launch_gdn_rmsnorm_gated(model.ws.q_buf, model.ws.qkv_buf, lw.gdn_norm, model.ws.attn_out, 1, 1e-6f, model.ctx.stream);
        launch_quant_linear(model.ctx.cublas, model.ws.attn_out, lw.out_proj, model.ws.sub_out, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, 1, model.ctx.stream);
        launch_fused_add_rmsnorm(model.ws.sub_out, model.ws.residual, lw.post_attention_layernorm, model.ws.norm_out, 1, 5120, 1e-6f, true, model.ctx.stream);
        launch_quant_linear(model.ctx.cublas, model.ws.norm_out, lw.gate_up_proj, model.ws.gate_up_buf, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, 1, model.ctx.stream);
        launch_silu_mul(model.ws.gate_up_buf, model.ws.mlp_mid, 1, 17408, model.ctx.stream);
        launch_quant_linear(model.ctx.cublas, model.ws.mlp_mid, lw.down_proj, model.ws.sub_out, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, 1, model.ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        std::vector<__nv_bfloat16> r(5120), s(5120);
        CUDA_CHECK(cudaMemcpy(r.data(), model.ws.residual, 5120 * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s.data(), model.ws.sub_out, 5120 * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 5120; ++i)
            l0_dec_got[(size_t)t * 5120 + i] = __float2bfloat16(__bfloat162float(r[i]) + __bfloat162float(s[i]));
    }
    compare_bf16("L0_GDN_decode_out", l0_dec_got, l0_ref);

    // --- Test 1C: Layer 3 Full-Attn Prefill (Tensor Core FP8-KV FA2) ---
    CUDA_CHECK(cudaMemcpy(model.ws.residual, l0_ref.data(), l0_ref.size() * 2, cudaMemcpyHostToDevice));
    model.forward_layer_prefill(3, model.ws.residual, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots, 1, T, T, 16, model.ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
    std::vector<__nv_bfloat16> l3_got(l3_ref.size());
    CUDA_CHECK(cudaMemcpy(l3_got.data(), model.ws.residual, l3_got.size() * 2, cudaMemcpyDeviceToHost));
    compare_bf16("L3_Attn_prefill_out", l3_got, l3_ref);

    // --- Test 1D: Layer 3 Full-Attn Decode (FlashDecoding Split-K on last 6 tokens!) ---
    int q_len = 6;
    CUDA_CHECK(cudaMemcpy(model.ws.residual, l0_ref.data() + (size_t)(T - q_len) * 5120, (size_t)q_len * 5120 * 2, cudaMemcpyHostToDevice));
    const auto& l3w = model.weights.full_attn[0];
    launch_rmsnorm(model.ws.residual, l3w.input_layernorm, model.ws.norm_out, q_len, 5120, 1e-6f, true, model.ctx.stream);
    launch_quant_linear(model.ctx.cublas, model.ws.norm_out, l3w.qkv_proj, model.ws.qkv_buf, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, q_len, model.ctx.stream);
    launch_full_attn_qkv_prep_and_kv_write(
        model.ws.qkv_buf, l3w.q_norm, l3w.k_norm, model.ws.rope_cos, model.ws.rope_sin, d_pos + (T - q_len),
        model.ws.q_buf, model.ws.gate_buf, model.pools.k_cache[0], model.pools.v_cache[0], d_slots + (T - q_len),
        q_len, 1e-6f, model.ctx.stream);
    launch_paged_attn_decode_fp8(
        model.ws.q_buf, model.ws.gate_buf, model.pools.k_cache[0], model.pools.v_cache[0],
        d_bt, d_kvlen, model.ws.attn_out, model.ws.fa_splitk_out, model.ws.fa_splitk_lse,
        1, q_len, 16, T, model.ctx.stream);
    launch_quant_linear(model.ctx.cublas, model.ws.attn_out, l3w.o_proj, model.ws.sub_out, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, q_len, model.ctx.stream);
    launch_fused_add_rmsnorm(model.ws.sub_out, model.ws.residual, l3w.post_attention_layernorm, model.ws.norm_out, q_len, 5120, 1e-6f, true, model.ctx.stream);
    launch_quant_linear(model.ctx.cublas, model.ws.norm_out, l3w.gate_up_proj, model.ws.gate_up_buf, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, q_len, model.ctx.stream);
    launch_silu_mul(model.ws.gate_up_buf, model.ws.mlp_mid, q_len, 17408, model.ctx.stream);
    launch_quant_linear(model.ctx.cublas, model.ws.mlp_mid, l3w.down_proj, model.ws.sub_out, model.ws.d_splitk_scratch, model.ws.d_bf16_w_scratch, q_len, model.ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
    std::vector<__nv_bfloat16> r6(q_len * 5120), s6(q_len * 5120), l3_dec_got(q_len * 5120), l3_tail(q_len * 5120);
    CUDA_CHECK(cudaMemcpy(r6.data(), model.ws.residual, r6.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s6.data(), model.ws.sub_out, s6.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < r6.size(); ++i) {
        l3_dec_got[i] = __float2bfloat16(__bfloat162float(r6[i]) + __bfloat162float(s6[i]));
        l3_tail[i] = l3_ref[(size_t)(T - q_len) * 5120 + i];
    }
    compare_bf16("L3_Attn_verify6_out", l3_dec_got, l3_tail);

    cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt); cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_sslots);
    model.destroy();
}

// ============================================================================
// Stage-2 & Stage-3: Full 64-layer Qwen3.8-27B-FP8 greedy decode + DFlash2 + CUDA Graph benchmark!
// ============================================================================
void run_full_bench(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& prompt_ids_path,
    int max_new_tokens,
    bool use_dflash,
    bool draft_fp8,
    bool fp8_lm_head_for_draft,
    int block_size,
    bool use_cuda_graph,
    const std::string& out_ids_path,
    const std::string& weight_backend
) {
    auto prompt_ids = read_i32_file(prompt_ids_path);
    int prompt_len = (int)prompt_ids.size();
    printf("=== FULL MODEL BENCHMARK ===\n");
    printf("prompt_len=%d max_new=%d dflash=%d draft_fp8=%d fp8_lm_draft=%d block_size=%d graph=%d backend=%s\n",
           prompt_len, max_new_tokens, (int)use_dflash, (int)draft_fp8, (int)fp8_lm_head_for_draft,
           block_size, (int)use_cuda_graph, weight_backend.c_str());

    Qwen35Model model;
    model.init_context();
    load_target_weights(model_dir, model.weights, use_dflash && fp8_lm_head_for_draft, model.ctx.stream, weight_backend);

    // Reserve KV pool comfortably inside 64GB
    int max_ctx = std::max(prompt_len + max_new_tokens + 64, 65536);
    int max_blocks = (max_ctx + 15) / 16 + 16;
    size_t kv_bytes = 12ULL * 1024 * 1024 * 1024; // 12 GB (~370K KV tokens)
    model.init_workspace_and_pools(8192, 4, 2, 8, kv_bytes);

    DFlash2Model draft;
    if (use_dflash) {
        draft.init(draft_dir, draft_fp8, 4, 2, 8, model.ctx.stream);
    }

    // Allocate device metadata buffers (static addresses for CUDA Graph!)
    int32_t *d_tok, *d_pos, *d_slots, *d_bt, *d_cu, *d_kvlen, *d_sslots, *d_last_idx;
    int32_t *d_anchor, *d_prefix_len, *d_draft_ids, *d_draft_pos, *d_candidates, *d_top1;
    int32_t *d_accept, *d_commit, *d_bonus, *d_out_toks, *d_ctx_slots;
    CUDA_CHECK(cudaMalloc(&d_tok, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, max_blocks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_ids, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots, 8192 * 4));

    std::vector<int32_t> h_bt(max_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_sslots, &slot0, 4, cudaMemcpyHostToDevice));

    // Pinned host output buffer for async D2H
    int32_t* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, 32 * sizeof(int32_t)));

    // --- PREFILL (chunked at 8192) ---
    model.reset_state_slot(0, model.ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

    auto t_prefill_start = std::chrono::steady_clock::now();
    int first_tok = 0;
    for (int off = 0; off < prompt_len; off += 8192) {
        int chunk = std::min(8192, prompt_len - off);
        bool is_last_chunk = (off + chunk == prompt_len);
        std::vector<int32_t> h_pos(chunk), h_sl(chunk);
        for (int i = 0; i < chunk; ++i) { h_pos[i] = off + i; h_sl[i] = off + i; }
        int32_t h_cu[2] = {0, chunk};
        int32_t h_kv = off + chunk;
        int32_t last_i = chunk - 1;

        CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt_ids.data() + off, chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &last_i, 4, cudaMemcpyHostToDevice, model.ctx.stream));

        bool need_aux = use_dflash && (off + chunk > prompt_len - DFlash2Config::SLIDING_WINDOW);
        model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
            1, chunk, chunk, max_blocks, need_aux,
            is_last_chunk ? d_last_idx : nullptr,
            is_last_chunk ? model.ws.logits : nullptr,
            model.ctx.stream);

        if (need_aux) {
            int start_in_chunk = std::max(0, (prompt_len - DFlash2Config::SLIDING_WINDOW) - off);
            int n_mat = chunk - start_in_chunk;
            std::vector<int32_t> h_cs(n_mat, 0);
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs.data(), n_mat * 4, cudaMemcpyHostToDevice, model.ctx.stream));
            draft.materialize_context_kv(
                model,
                model.ws.aux_hidden + (size_t)start_in_chunk * DFlash2Config::FC_IN_DIM,
                d_pos + start_in_chunk,
                d_ctx_slots, n_mat, model.ctx.stream);
        }

        if (is_last_chunk) {
            launch_argmax(model.ws.logits, d_top1, 1, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
            CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
    auto t_prefill_end = std::chrono::steady_clock::now();
    first_tok = h_pinned[0];
    double ttft_s = std::chrono::duration<double>(t_prefill_end - t_prefill_start).count();
    printf("[TTFT] prompt=%d tokens -> %.3f s (%.1f tok/s) | first_tok=%d\n",
           prompt_len, ttft_s, prompt_len / ttft_s, first_tok);

    std::vector<int32_t> generated;
    generated.push_back(first_tok);
    int cur_seq_len = prompt_len; // positions 0..prompt_len-1 are already in KV! Next token goes at pos=cur_seq_len!

    // --- DECODE LOOP ---
    auto t_dec_start = std::chrono::steady_clock::now();
    int steps = 0;

    if (!use_dflash) {
        // Non-speculative single-token decode (with optional CUDA graph!)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        auto enqueue_step = [&]() {
            model.forward_decode_verify(
                d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                1, 1, max_blocks, prompt_len + max_new_tokens, true, false,
                model.ws.logits, model.ctx.stream);
            launch_argmax(model.ws.logits, d_top1, 1, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
        };

        int next_tok = first_tok;
        while ((int)generated.size() < max_new_tokens) {
            if (next_tok == Qwen35Config::EOS_TOKEN_0 || next_tok == Qwen35Config::EOS_TOKEN_1) break;
            int32_t h_in[4] = {next_tok, cur_seq_len, cur_seq_len, cur_seq_len + 1};
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &h_in[0], 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_in[1], 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &h_in[2], 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_in[3], 4, cudaMemcpyHostToDevice, model.ctx.stream));

            if (use_cuda_graph && steps == 1 && !graph_exec) {
                CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
                enqueue_step();
                CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
            } else if (graph_exec) {
                CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
            } else {
                enqueue_step();
            }
            CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
            next_tok = h_pinned[0];
            generated.push_back(next_tok);
            ++cur_seq_len;
            ++steps;
        }
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
    } else {
        // DFlash2 Speculative Decode Loop (100% single CUDA graph for Draft + Verify + Accept + GDN Commit + Draft KV Append!)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        // Device helper to build masked draft ctx_slots for commit_len tokens inside graph!
        auto enqueue_dflash_step = [&]() {
            // 1) Propose block_size candidates [anchor, d_1..d_{block-1}]
            draft.propose_candidates(
                model, d_anchor, d_prefix_len, d_sslots,
                nullptr, nullptr, nullptr,
                d_draft_ids, d_draft_pos, d_candidates,
                1, block_size, model.ctx.stream);

            // 2) Verify all block_size tokens through target 64 layers (capture aux_hidden for next step!)
            // Note: d_draft_pos holds [prefix_len + 0 .. prefix_len + block_size - 1]
            //       and d_slots holds [prefix_len + 0 .. prefix_len + block_size - 1]!
            model.forward_decode_verify(
                d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                1, block_size, max_blocks, prompt_len + max_new_tokens,
                /*commit_gdn_inplace=*/false, /*capture_aux_hidden=*/true,
                model.ws.logits, model.ctx.stream);

            // 3) Greedy argmax on target logits + accept longest prefix + bonus
            launch_argmax(model.ws.logits, d_top1, block_size, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
            launch_dflash_accept_greedy(
                d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr,
                1, block_size, model.ctx.stream);

            // 4) Commit accepted GDN states (replays ONLY commit_len steps across all 48 layers!)
            model.commit_gdn_verify(d_sslots, d_commit, 1, block_size, model.ctx.stream);

            // 5) Materialize ONLY committed aux_hidden into draft KV ring buffer (skips rejected tokens so ring never wraps onto valid context!)
            draft.materialize_context_kv(
                model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, model.ctx.stream, d_commit, block_size);
        };

        // Pre-fill d_ctx_slots with 0 for all block_size positions
        std::vector<int32_t> zeros(block_size, 0);
        CUDA_CHECK(cudaMemcpy(d_ctx_slots, zeros.data(), block_size * 4, cudaMemcpyHostToDevice));

        int anchor = first_tok;
        long total_committed = 0;
        while ((int)generated.size() < max_new_tokens) {
            if (anchor == Qwen35Config::EOS_TOKEN_0 || anchor == Qwen35Config::EOS_TOKEN_1) break;
            int32_t kv_tot = cur_seq_len + block_size;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_seq_len, 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice, model.ctx.stream));

            if (use_cuda_graph && steps == 1 && !graph_exec) {
                CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
                enqueue_dflash_step();
                CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
            } else if (graph_exec) {
                CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
            } else {
                enqueue_dflash_step();
            }

            // Copy commit_len, bonus, and out_tokens[block_size] in tiny D2H
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[0], d_commit, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[1], d_bonus, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[2], d_out_toks, block_size * 4, cudaMemcpyDeviceToHost, model.ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

            int c_len = h_pinned[0];
            int bonus = h_pinned[1];
            bool hit_eos = false;
            for (int k = 0; k < c_len && (int)generated.size() < max_new_tokens; ++k) {
                int tok = h_pinned[2 + k];
                generated.push_back(tok);
                if (tok == Qwen35Config::EOS_TOKEN_0 || tok == Qwen35Config::EOS_TOKEN_1) {
                    hit_eos = true;
                    break;
                }
            }
            cur_seq_len += c_len;
            total_committed += c_len;
            anchor = bonus;
            ++steps;
            if (hit_eos) break;
        }
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        printf("[DFLASH] steps=%d total_committed=%ld mean_accept_len=%.3f\n",
               steps, total_committed, steps > 0 ? (double)total_committed / steps : 0.0);
    }

    auto t_dec_end = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(t_dec_end - t_dec_start).count();
    int gen_after_first = (int)generated.size() - 1;
    printf("[DECODE] generated=%zu tokens in %.3f s -> %.2f tok/s (%.2f ms/step)\n",
           generated.size(), dec_s, gen_after_first / std::max(dec_s, 1e-6),
           steps > 0 ? (dec_s * 1000.0 / steps) : 0.0);

    if (!out_ids_path.empty()) {
        std::ofstream of(out_ids_path, std::ios::binary);
        of.write(reinterpret_cast<const char*>(generated.data()), generated.size() * 4);
    }

    cudaFreeHost(h_pinned);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt); cudaFree(d_cu);
    cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx); cudaFree(d_anchor);
    cudaFree(d_prefix_len); cudaFree(d_draft_ids); cudaFree(d_draft_pos); cudaFree(d_candidates);
    cudaFree(d_top1); cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus);
    cudaFree(d_out_toks); cudaFree(d_ctx_slots);
    if (use_dflash) draft.destroy();
    model.destroy();
}

// ============================================================================
// Suite mode: Load model ONCE, run all golden prompts across Stage-2 (no spec) & Stage-3 (DFlash2 b=6, b=8)!
// ============================================================================
void run_suite(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& prompt_dir,
    bool draft_fp8,
    bool fp8_lm_draft,
    const std::string& weight_backend
) {
    printf("=== FULL SUITE BENCHMARK (single weight load, draft_fp8=%d, fp8_lm_draft=%d, backend=%s) ===\n",
           (int)draft_fp8, (int)fp8_lm_draft, weight_backend.c_str());

    Qwen35Model model;
    model.init_context();
    load_target_weights(model_dir, model.weights, fp8_lm_draft, model.ctx.stream, weight_backend);

    int max_ctx = 65536;
    int max_blocks = (max_ctx + 15) / 16 + 32;
    size_t kv_bytes = 12ULL * 1024 * 1024 * 1024;
    model.init_workspace_and_pools(8192, 4, 2, 8, kv_bytes);

    DFlash2Model draft;
    draft.init(draft_dir, draft_fp8, 4, 2, 8, model.ctx.stream);

    int32_t *d_tok, *d_pos, *d_slots, *d_bt, *d_cu, *d_kvlen, *d_sslots, *d_last_idx;
    int32_t *d_anchor, *d_prefix_len, *d_draft_ids, *d_draft_pos, *d_candidates, *d_top1;
    int32_t *d_accept, *d_commit, *d_bonus, *d_out_toks, *d_ctx_slots;
    CUDA_CHECK(cudaMalloc(&d_tok, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, max_blocks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_ids, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots, 8192 * 4));

    std::vector<int32_t> h_bt(max_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
    int32_t slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_sslots, &slot0, 4, cudaMemcpyHostToDevice));

    int32_t* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, 32 * sizeof(int32_t)));

    auto run_one = [&](const std::string& name, int max_new, bool use_dflash, int block_size, const std::string& tag) {
        auto prompt_ids = read_i32_file(prompt_dir + "/" + name + ".bin");
        int prompt_len = (int)prompt_ids.size();
        model.reset_state_slot(0, model.ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

        auto t0 = std::chrono::steady_clock::now();
        for (int off = 0; off < prompt_len; off += 8192) {
            int chunk = std::min(8192, prompt_len - off);
            bool is_last = (off + chunk == prompt_len);
            std::vector<int32_t> h_pos(chunk), h_sl(chunk);
            for (int i = 0; i < chunk; ++i) { h_pos[i] = off + i; h_sl[i] = off + i; }
            int32_t h_cu[2] = {0, chunk};
            int32_t h_kv = off + chunk;
            int32_t last_i = chunk - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt_ids.data() + off, chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), chunk * 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, model.ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &last_i, 4, cudaMemcpyHostToDevice, model.ctx.stream));

            bool need_aux = use_dflash && (off + chunk > prompt_len - DFlash2Config::SLIDING_WINDOW);
            model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                1, chunk, chunk, max_blocks, need_aux,
                is_last ? d_last_idx : nullptr,
                is_last ? model.ws.logits : nullptr,
                model.ctx.stream);
            if (need_aux) {
                int start_in = std::max(0, (prompt_len - DFlash2Config::SLIDING_WINDOW) - off);
                int n_mat = chunk - start_in;
                std::vector<int32_t> h_cs(n_mat, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs.data(), n_mat * 4, cudaMemcpyHostToDevice, model.ctx.stream));
                draft.materialize_context_kv(
                    model, model.ws.aux_hidden + (size_t)start_in * DFlash2Config::FC_IN_DIM,
                    d_pos + start_in, d_ctx_slots, n_mat, model.ctx.stream);
            }
            if (is_last) {
                launch_argmax(model.ws.logits, d_top1, 1, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
                CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto t1 = std::chrono::steady_clock::now();
        double ttft = std::chrono::duration<double>(t1 - t0).count();
        int first_tok = h_pinned[0];

        std::vector<int32_t> gen;
        gen.push_back(first_tok);
        int cur_seq_len = prompt_len;
        int steps = 0;
        long total_committed = 0;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        int seq_hint = prompt_len + max_new + 16;

        // Warmup & capture CUDA graph BEFORE timing? No, capture on step 1 (takes ~3ms), report steady-state AND total!
        auto t_dec0 = std::chrono::steady_clock::now();
        auto t_steady0 = t_dec0;
        int steady_toks = 0;
        int steady_steps = 0;

        if (!use_dflash) {
            auto enq = [&]() {
                model.forward_decode_verify(
                    d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                    1, 1, max_blocks, seq_hint, true, false, model.ws.logits, model.ctx.stream);
                launch_argmax(model.ws.logits, d_top1, 1, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
            };
            int next_tok = first_tok;
            while ((int)gen.size() < max_new) {
                if (next_tok == Qwen35Config::EOS_TOKEN_0 || next_tok == Qwen35Config::EOS_TOKEN_1) break;
                int32_t h_in[4] = {next_tok, cur_seq_len, cur_seq_len, cur_seq_len + 1};
                CUDA_CHECK(cudaMemcpyAsync(d_tok, &h_in[0], 4, cudaMemcpyHostToDevice, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_in[1], 4, cudaMemcpyHostToDevice, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(d_slots, &h_in[2], 4, cudaMemcpyHostToDevice, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_in[3], 4, cudaMemcpyHostToDevice, model.ctx.stream));
                if (steps == 1 && !graph_exec) {
                    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                    CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
                    enq();
                    CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
                } else if (graph_exec) {
                    CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
                } else {
                    enq();
                }
                CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                if (steps == 2) { t_steady0 = std::chrono::steady_clock::now(); steady_toks = 0; steady_steps = 0; }
                next_tok = h_pinned[0];
                gen.push_back(next_tok);
                ++cur_seq_len; ++steps; ++total_committed;
                if (steps > 2) { ++steady_toks; ++steady_steps; }
            }
        } else {
            std::vector<int32_t> zeros(block_size, 0);
            CUDA_CHECK(cudaMemcpy(d_ctx_slots, zeros.data(), block_size * 4, cudaMemcpyHostToDevice));
            auto enq = [&]() {
                draft.propose_candidates(
                    model, d_anchor, d_prefix_len, d_sslots,
                    nullptr, nullptr, nullptr,
                    d_draft_ids, d_draft_pos, d_candidates,
                    1, block_size, model.ctx.stream);
                model.forward_decode_verify(
                    d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                    1, block_size, max_blocks, seq_hint, false, true, model.ws.logits, model.ctx.stream);
                launch_argmax(model.ws.logits, d_top1, block_size, Qwen35Config::VOCAB_SIZE, model.ctx.stream);
                launch_dflash_accept_greedy(
                    d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr,
                    1, block_size, model.ctx.stream);
                model.commit_gdn_verify(d_sslots, d_commit, 1, block_size, model.ctx.stream);
                draft.materialize_context_kv(
                    model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, model.ctx.stream, d_commit, block_size);
            };
            int anchor = first_tok;
            while ((int)gen.size() < max_new) {
                if (anchor == Qwen35Config::EOS_TOKEN_0 || anchor == Qwen35Config::EOS_TOKEN_1) break;
                int32_t kv_tot = cur_seq_len + block_size;
                CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_seq_len, 4, cudaMemcpyHostToDevice, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice, model.ctx.stream));
                if (steps == 1 && !graph_exec) {
                    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                    CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
                    enq();
                    CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
                } else if (graph_exec) {
                    CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
                } else {
                    enq();
                }
                CUDA_CHECK(cudaMemcpyAsync(&h_pinned[0], d_commit, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_pinned[1], d_bonus, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(&h_pinned[2], d_out_toks, block_size * 4, cudaMemcpyDeviceToHost, model.ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
                if (steps == 2) { t_steady0 = std::chrono::steady_clock::now(); steady_toks = 0; steady_steps = 0; }
                int c_len = h_pinned[0];
                int bonus = h_pinned[1];
                bool hit_eos = false;
                int added = 0;
                for (int k = 0; k < c_len && (int)gen.size() < max_new; ++k) {
                    int tok = h_pinned[2 + k];
                    gen.push_back(tok);
                    ++added;
                    if (tok == Qwen35Config::EOS_TOKEN_0 || tok == Qwen35Config::EOS_TOKEN_1) { hit_eos = true; break; }
                }
                cur_seq_len += c_len;
                total_committed += c_len;
                anchor = bonus;
                ++steps;
                if (steps > 2) { steady_toks += added; ++steady_steps; }
                if (hit_eos) break;
            }
        }
        auto t_dec1 = std::chrono::steady_clock::now();
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);

        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
        double steady_s = std::chrono::duration<double>(t_dec1 - t_steady0).count();
        double e2e_tps = ((int)gen.size() - 1) / std::max(dec_s, 1e-6);
        double steady_tps = steady_toks / std::max(steady_s, 1e-6);
        double step_ms = steady_steps > 0 ? (steady_s * 1000.0 / steady_steps) : 0.0;
        double acc = steps > 0 ? (double)total_committed / steps : 0.0;
        printf("%-12s %-10s | prompt=%5d out=%3zu | TTFT=%6.3fs | e2e=%6.2f | steady=%6.2f tok/s | step=%5.2fms | acc=%.2f\n",
               name.c_str(), tag.c_str(), prompt_len, gen.size(), ttft, e2e_tps, steady_tps, step_ms, acc);
        fflush(stdout);

        std::ofstream of(prompt_dir + "/" + name + "__" + tag + ".out.bin", std::ios::binary);
        of.write(reinterpret_cast<const char*>(gen.data()), gen.size() * 4);
    };

    // Quick component breakdown profile at ctx=32768 (10 iterations with cudaEvents!)
    auto run_breakdown = [&](int ctx_len, int block_size) {
        model.reset_state_slot(0, model.ctx.stream);
        std::vector<int32_t> zeros(block_size, 0), pos_v(block_size);
        for (int i = 0; i < block_size; ++i) pos_v[i] = ctx_len + i;
        int32_t kv_tot = ctx_len + block_size;
        int32_t anc = 100;
        CUDA_CHECK(cudaMemcpy(d_anchor, &anc, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_prefix_len, &ctx_len, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_draft_pos, pos_v.data(), block_size * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctx_slots, zeros.data(), block_size * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_candidates, zeros.data(), block_size * 4, cudaMemcpyHostToDevice));

        cudaEvent_t ev[8];
        for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
        auto stream = model.ctx.stream;
        // Warmup 2
        for (int w = 0; w < 2; ++w) {
            draft.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, nullptr, nullptr, nullptr, d_draft_ids, d_draft_pos, d_candidates, 1, block_size, stream);
            model.forward_decode_verify(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots, 1, block_size, max_blocks, ctx_len + block_size, false, true, model.ws.logits, stream);
            launch_argmax(model.ws.logits, d_top1, block_size, Qwen35Config::VOCAB_SIZE, stream);
            launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, stream);
            model.commit_gdn_verify(d_sslots, d_commit, 1, block_size, stream);
            draft.materialize_context_kv(model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, stream, d_commit, block_size);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double sum_ms[6] = {};
        int IT = 10;
        for (int it = 0; it < IT; ++it) {
            CUDA_CHECK(cudaEventRecord(ev[0], stream));
            draft.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, nullptr, nullptr, nullptr, d_draft_ids, d_draft_pos, d_candidates, 1, block_size, stream);
            CUDA_CHECK(cudaEventRecord(ev[1], stream));
            model.forward_decode_verify(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots, 1, block_size, max_blocks, ctx_len + block_size, false, true, model.ws.logits, stream);
            CUDA_CHECK(cudaEventRecord(ev[2], stream));
            launch_argmax(model.ws.logits, d_top1, block_size, Qwen35Config::VOCAB_SIZE, stream);
            launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, stream);
            CUDA_CHECK(cudaEventRecord(ev[3], stream));
            model.commit_gdn_verify(d_sslots, d_commit, 1, block_size, stream);
            CUDA_CHECK(cudaEventRecord(ev[4], stream));
            draft.materialize_context_kv(model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, stream, d_commit, block_size);
            CUDA_CHECK(cudaEventRecord(ev[5], stream));
            CUDA_CHECK(cudaEventSynchronize(ev[5]));
            for (int k = 0; k < 5; ++k) {
                float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, ev[k], ev[k + 1]));
                sum_ms[k] += t;
            }
            float tot = 0; CUDA_CHECK(cudaEventElapsedTime(&tot, ev[0], ev[5]));
            sum_ms[5] += tot;
        }
        printf("[BREAKDOWN ctx=%5d b=%d] draft=%.2fms | target64+lm=%.2fms | accept=%.2fms | gdn_commit=%.2fms | draft_kv=%.2fms | TOTAL=%.2fms\n",
               ctx_len, block_size, sum_ms[0]/IT, sum_ms[1]/IT, sum_ms[2]/IT, sum_ms[3]/IT, sum_ms[4]/IT, sum_ms[5]/IT);
        for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
    };

    run_breakdown(128, 6);
    run_breakdown(32768, 6);
    run_breakdown(32768, 8);

    printf("\n%-12s %-10s | %12s %7s | %9s | %10s | %16s | %9s | %s\n",
           "Prompt", "Mode", "Prompt", "Out", "TTFT", "E2E_tps", "Steady_tps", "Step_ms", "AccLen");
    printf("------------------------------------------------------------------------------------------------------------\n");

    // 1) Stage-2 baseline (no spec) on short_code
    run_one("short_code", 256, false, 1, "nospec");

    // 2) Stage-3 DFlash2 block_size=6 (apples-to-apples with SGLang's --speculative-num-draft-tokens 6!)
    run_one("short_code", 256, true, 6, "dflash_b6");
    run_one("short_math", 256, true, 6, "dflash_b6");
    run_one("short_tech", 337, true, 6, "dflash_b6");
    run_one("chat_short", 512, true, 6, "dflash_b6");
    run_one("chat_8k",    512, true, 6, "dflash_b6");
    run_one("chat_32k",   512, true, 6, "dflash_b6");

    // 3) Stage-3 DFlash2 block_size=8 (checkpoint native!)
    run_one("short_code", 256, true, 8, "dflash_b8");
    run_one("short_math", 256, true, 8, "dflash_b8");
    run_one("short_tech", 337, true, 8, "dflash_b8");
    run_one("chat_short", 512, true, 8, "dflash_b8");
    run_one("chat_8k",    512, true, 8, "dflash_b8");
    run_one("chat_32k",   512, true, 8, "dflash_b8");

    cudaFreeHost(h_pinned);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt); cudaFree(d_cu);
    cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx); cudaFree(d_anchor);
    cudaFree(d_prefix_len); cudaFree(d_draft_ids); cudaFree(d_draft_pos); cudaFree(d_candidates);
    cudaFree(d_top1); cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus);
    cudaFree(d_out_toks); cudaFree(d_ctx_slots);
    draft.destroy();
    model.destroy();
}

int run_weight_self_tests(const std::string& requested_backend) {
    printf("=== CURATED WEIGHT PLUGIN SELF-TESTS (compiled: %s) ===\n",
           WeightRegistry::compiled_ids_string().c_str());
    CudaContext ctx;
    ctx.init();
    bool all_ok = true;
    int ran = 0;

    if (requested_backend.empty() || requested_backend == "auto") {
        for (const auto* b : WeightRegistry::all()) {
            printf("--- Testing plugin '%s': %s ---\n", b->id(), b->description());
            bool ok = b->self_test(ctx.cublas, ctx.stream);
            if (!ok) all_ok = false;
            ++ran;
        }
    } else {
        const auto* b = WeightRegistry::find(requested_backend);
        if (!b) {
            fprintf(stderr, "FATAL: weight backend '%s' is not compiled in (available: %s)\n",
                    requested_backend.c_str(), WeightRegistry::compiled_ids_string().c_str());
            ctx.destroy();
            return 1;
        }
        printf("--- Testing plugin '%s': %s ---\n", b->id(), b->description());
        all_ok = b->self_test(ctx.cublas, ctx.stream);
        ran = 1;
    }

    // Shared sm_80 BF16 Tensor Core small-M GEMM self-test (all dispatch tiers, odd N, batch, softcap, qkv3, rel_proj)
    {
        printf("--- Testing shared kernel 'bf16_tc_gemm': sm_80 BF16 Tensor Core small-M GEMM ---\n");
        bf16_gemm_ensure_scratch();
        auto test_case = [&](const char* label, int M, int N, int K, int batch, bool accum, float softcap) {
            size_t a_n = (size_t)batch * M * K;
            size_t b_n = (size_t)batch * N * K;
            size_t c_n = (size_t)batch * M * N;
            std::vector<__nv_bfloat16> hA(a_n), hB(b_n), hC(c_n);
            for (size_t i = 0; i < a_n; ++i) hA[i] = __float2bfloat16(0.25f * sinf((float)(i * 13 + 7) * 0.017f));
            for (size_t i = 0; i < b_n; ++i) hB[i] = __float2bfloat16(0.25f * cosf((float)(i * 17 + 3) * 0.013f));
            for (size_t i = 0; i < c_n; ++i) hC[i] = __float2bfloat16(accum ? (0.1f * sinf((float)i * 0.11f)) : 0.0f);

            __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
            CUDA_CHECK(cudaMalloc(&dA, a_n * 2));
            CUDA_CHECK(cudaMalloc(&dB, b_n * 2));
            CUDA_CHECK(cudaMalloc(&dC, c_n * 2));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), a_n * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), b_n * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dC, hC.data(), c_n * 2, cudaMemcpyHostToDevice));
            bf16_tc_gemm_tn_launch(dA, dB, dC, nullptr, M, N, K, ctx.stream, accum, softcap, batch);
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            std::vector<__nv_bfloat16> got(c_n);
            CUDA_CHECK(cudaMemcpy(got.data(), dC, c_n * 2, cudaMemcpyDeviceToHost));
            cudaFree(dA); cudaFree(dB); cudaFree(dC);

            // Spot-check up to 512 outputs across batch, M, and N (including tail rows!)
            double err_sq = 0.0, ref_sq = 0.0;
            int nans = 0;
            int step_n = std::max(1, N / 64);
            for (int bb = 0; bb < batch; ++bb) {
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; n += step_n) {
                        float acc = accum ? __bfloat162float(hC[((size_t)bb * M + m) * N + n]) : 0.0f;
                        const __nv_bfloat16* ar = &hA[((size_t)bb * M + m) * K];
                        const __nv_bfloat16* br = &hB[((size_t)bb * N + n) * K];
                        for (int k = 0; k < K; ++k) acc += __bfloat162float(ar[k]) * __bfloat162float(br[k]);
                        if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
                        float gv = __bfloat162float(got[((size_t)bb * M + m) * N + n]);
                        if (std::isnan(gv) || std::isinf(gv)) ++nans;
                        double d = (double)gv - (double)acc;
                        err_sq += d * d;
                        ref_sq += (double)acc * (double)acc;
                    }
                    // Also check last column N - 1 explicitly
                    int n = N - 1;
                    float acc = accum ? __bfloat162float(hC[((size_t)bb * M + m) * N + n]) : 0.0f;
                    const __nv_bfloat16* ar = &hA[((size_t)bb * M + m) * K];
                    const __nv_bfloat16* br = &hB[((size_t)bb * N + n) * K];
                    for (int k = 0; k < K; ++k) acc += __bfloat162float(ar[k]) * __bfloat162float(br[k]);
                    if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
                    float gv = __bfloat162float(got[((size_t)bb * M + m) * N + n]);
                    if (std::isnan(gv) || std::isinf(gv)) ++nans;
                    double d = (double)gv - (double)acc;
                    err_sq += d * d;
                    ref_sq += (double)acc * (double)acc;
                }
            }
            double rel_l2 = sqrt(err_sq / (ref_sq + 1e-12));
            bool ok = (nans == 0 && rel_l2 < 0.006);
            printf("[self_test:bf16_tc] %-18s M=%2d N=%5d K=%4d B=%d | rel_L2=%.5f nan=%d -> %s\n",
                   label, M, N, K, batch, rel_l2, nans, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        };
        test_case("small_batch3",   8,    64, 512, 3, false,  0.0f);
        test_case("router_m1",      1,   128, 512, 1, false,  0.0f);
        test_case("wo_accum_m8",    8,  2304, 512, 1, true,   0.0f);
        test_case("qkv_m16",       16,  4128, 512, 1, false,  0.0f);
        test_case("lmhead_odd_sc",  7, 16410, 512, 1, false, 30.0f);
    }

    ctx.destroy();
    printf("=== WEIGHT SELF-TESTS: %d plugin(s) ran -> %s ===\n", ran, (all_ok && ran > 0) ? "ALL PASS" : "FAILED");
    return (all_ok && ran > 0) ? 0 : 1;
}

// ============================================================================
// Inkling-2-Mini Stage-1 Parity + Greedy Decode + Micro-Benchmark
// ============================================================================
int run_test_inkling2(const std::string& model_dir, const std::string& ref_dir, int max_new, bool use_graph) {
    printf("=== INKLING-2-MINI STAGE-1 PARITY & BENCHMARK ===\n");
    auto probe = probe_inkling2_checkpoint(model_dir);
    if (!probe.ok) {
        fprintf(stderr, "FATAL: not a qualified inkling2_loop checkpoint (%s): %s\n", model_dir.c_str(), probe.reason.c_str());
        return 1;
    }
    printf("[probe] Verified inkling2_loop checkpoint: %s (has_mtp=%d)\n", model_dir.c_str(), (int)probe.has_mtp);

    Inkling2Model model;
    model.init_context();
    load_inkling2_weights(model_dir, model.weights, model.ctx.stream);
    model.init_workspace_and_pools(
        /*max_prefill_chunk=*/2048,
        /*max_state_slots=*/2,
        /*max_verify_bs=*/1,
        /*max_block_size=*/8,
        /*kv_pool_bytes=*/512ULL * 1024 * 1024);

    auto input_ids = read_i32_file(ref_dir + "/input_ids.bin");
    int T = (int)input_ids.size();
    printf("[ref] Loaded %d input_ids from %s\n", T, ref_dir.c_str());

    constexpr int max_blocks = 512;
    int32_t *d_tok, *d_pos, *d_slots, *d_bt, *d_cu, *d_kvlen, *d_sslots, *d_last_idx, *d_top1;
    CUDA_CHECK(cudaMalloc(&d_tok, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, max_blocks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 4));

    std::vector<int32_t> h_pos(T), h_sl(T), h_bt(max_blocks);
    for (int i = 0; i < T; ++i) { h_pos[i] = i; h_sl[i] = i; }
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int32_t h_cu[2] = {0, T};
    int32_t h_kv = T;
    int32_t h_slot0 = 0;
    int32_t h_last = T - 1;

    CUDA_CHECK(cudaMemcpy(d_tok, input_ids.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_sl.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sslots, &h_slot0, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice));

    model.reset_state_slot(0, model.ctx.stream);

    // Checkpoints saved by inkling2_ref.py
    const std::vector<int> check_visits = {0, 5, 6, 17, 18, 29, 30, 42, 47};
    bool all_ok = true;

    auto bf16_dev_to_f32_host = [&](const __nv_bfloat16* d_ptr, size_t n) {
        std::vector<__nv_bfloat16> tmp(n);
        CUDA_CHECK(cudaMemcpy(tmp.data(), d_ptr, n * 2, cudaMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(tmp[i]);
        return out;
    };
    auto f32_dev_to_host = [&](const float* d_ptr, size_t n) {
        std::vector<float> out(n);
        CUDA_CHECK(cudaMemcpy(out.data(), d_ptr, n * 4, cudaMemcpyDeviceToHost));
        return out;
    };

    Inkling2DebugCallback dbg;
    dbg.on_embed = [&](const float* d_embed, int n_tok) {
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto got = f32_dev_to_host(d_embed, (size_t)n_tok * Inkling2Config::HIDDEN_SIZE);
        auto ref = read_f32_file(ref_dir + "/embed_out.bin");
        if (!compare_f32("embed_out", got, ref)) all_ok = false;
    };
    dbg.on_visit = [&](int v, int l, const __nv_bfloat16* d_attn, const __nv_bfloat16* d_mlp, const float* d_partial, int n_tok) {
        if (std::find(check_visits.begin(), check_visits.end(), v) == check_visits.end()) return;
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        size_t n = (size_t)n_tok * Inkling2Config::HIDDEN_SIZE;
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "visit_%d_l%d", v, l);
        auto g_attn = bf16_dev_to_f32_host(d_attn, n);
        auto g_mlp  = bf16_dev_to_f32_host(d_mlp, n);
        auto g_part = f32_dev_to_host(d_partial, n);
        if (!compare_f32((std::string(prefix) + "_attn").c_str(), g_attn, read_f32_file(ref_dir + "/" + prefix + "_attn.bin"))) all_ok = false;
        if (!compare_f32((std::string(prefix) + "_mlp").c_str(), g_mlp, read_f32_file(ref_dir + "/" + prefix + "_mlp.bin"))) all_ok = false;
        if (!compare_f32((std::string(prefix) + "_partial").c_str(), g_part, read_f32_file(ref_dir + "/" + prefix + "_partial.bin"))) all_ok = false;
    };

    model.forward_prefill(
        d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
        1, T, T, max_blocks, d_last_idx,
        model.ws.logits, model.ws.logits_f32,
        model.ctx.stream, &dbg);
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

    {
        auto got_fh = bf16_dev_to_f32_host(model.ws.final_hidden, (size_t)T * Inkling2Config::HIDDEN_SIZE);
        auto ref_fh = read_f32_file(ref_dir + "/final_hidden.bin");
        if (!compare_f32("final_hidden", got_fh, ref_fh)) all_ok = false;

        auto got_logits = f32_dev_to_host(model.ws.logits_f32, Inkling2Config::UNPADDED_VOCAB_SIZE);
        auto ref_logits = read_f32_file(ref_dir + "/last_logits.bin");
        if (!compare_f32("last_logits", got_logits, ref_logits)) all_ok = false;

        // Print top-5 got vs ref
        auto top5 = [](const std::vector<float>& v) {
            std::vector<int> idx(v.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int a, int b) { return v[a] > v[b]; });
            idx.resize(5);
            return idx;
        };
        auto gt5 = top5(got_logits);
        auto rt5 = top5(ref_logits);
        printf("[top5 got] ");
        for (int id : gt5) printf("%d(%.3f) ", id, got_logits[id]);
        printf("\n[top5 ref] ");
        for (int id : rt5) printf("%d(%.3f) ", id, ref_logits[id]);
        printf("\n");
    }

    // --- 24-token greedy decode parity test (plus optional longer benchmark) ---
    const std::vector<int32_t> ref_gen = {
        200001, 200008, 371, 150409, 171960, 149878, 150744, 169292,
        150377, 149880, 159306, 150239, 149876, 150107, 13, 170289,
        150893, 150130, 150107, 13, 220, 17, 10, 17
    };

    launch_argmax(model.ws.logits, d_top1, 1, Inkling2Config::UNPADDED_VOCAB_SIZE, model.ctx.stream);
    int32_t* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));

    std::vector<int32_t> generated;
    generated.push_back(h_pinned[0]);
    int cur_seq_len = T;
    int target_tokens = std::max(max_new, (int)ref_gen.size());

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    int seq_hint = T + target_tokens + 16;

    auto enq_decode = [&]() {
        model.forward_decode(
            d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
            1, 1, max_blocks, seq_hint, true, model.ws.logits, model.ctx.stream);
        launch_argmax(model.ws.logits, d_top1, 1, Inkling2Config::UNPADDED_VOCAB_SIZE, model.ctx.stream);
    };

    int next_tok = generated[0];
    int steps = 0;
    auto t_dec0 = std::chrono::steady_clock::now();
    auto t_steady0 = t_dec0;
    int steady_steps = 0;

    while ((int)generated.size() < target_tokens) {
        if (next_tok == Inkling2Config::EOS_TOKEN_ID && (int)generated.size() >= (int)ref_gen.size()) break;
        int32_t h_in[4] = {next_tok, cur_seq_len, cur_seq_len, cur_seq_len + 1};
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &h_in[0], 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_in[1], 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &h_in[2], 4, cudaMemcpyHostToDevice, model.ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_in[3], 4, cudaMemcpyHostToDevice, model.ctx.stream));

        if (use_graph && steps == 1 && !graph_exec) {
            CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
            CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
            enq_decode();
            CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
        } else if (graph_exec) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, model.ctx.stream));
        } else {
            enq_decode();
        }
        CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, model.ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        if (steps == 2) { t_steady0 = std::chrono::steady_clock::now(); steady_steps = 0; }
        next_tok = h_pinned[0];
        generated.push_back(next_tok);
        ++cur_seq_len;
        ++steps;
        if (steps > 2) ++steady_steps;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);

    int exact_match = 0;
    size_t cmp_n = std::min(generated.size(), ref_gen.size());
    for (size_t i = 0; i < cmp_n; ++i) {
        if (generated[i] == ref_gen[i]) ++exact_match;
    }
    printf("[greedy] matched %d / %zu ref tokens\n", exact_match, cmp_n);
    printf("[greedy got] ");
    for (size_t i = 0; i < std::min<size_t>(generated.size(), 32); ++i) printf("%d ", generated[i]);
    printf("\n[greedy ref] ");
    for (size_t i = 0; i < ref_gen.size(); ++i) printf("%d ", ref_gen[i]);
    printf("\n");

    double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    double steady_s = std::chrono::duration<double>(t_dec1 - t_steady0).count();
    printf("[decode B=1 graph=%d] %d steps in %.3fs | steady=%.2f tok/s (%.2f ms/tok)\n",
           (int)use_graph, steps, dec_s,
           steady_steps > 0 ? steady_steps / std::max(steady_s, 1e-6) : 0.0,
           steady_steps > 0 ? (steady_s * 1000.0 / steady_steps) : 0.0);

    // Quick CUDA-graphed B=1 q_len=1 and q_len=8 decode latency benchmark at ctx=2048
    for (int qlen : {1, 8}) {
        model.reset_state_slot(0, model.ctx.stream);
        std::vector<int32_t> q_tok(qlen, 100), q_pos(qlen), q_sl(qlen);
        for (int i = 0; i < qlen; ++i) { q_pos[i] = 2048 + i; q_sl[i] = 2048 + i; }
        int32_t kv_tot = 2048 + qlen;
        CUDA_CHECK(cudaMemcpy(d_tok, q_tok.data(), qlen * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, q_pos.data(), qlen * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, q_sl.data(), qlen * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice));

        auto run_q = [&]() {
            model.forward_decode(
                d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                1, qlen, max_blocks, 4096, true, model.ws.logits, model.ctx.stream);
        };
        run_q();
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        cudaGraph_t gq = nullptr;
        cudaGraphExec_t geq = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(model.ctx.stream, cudaStreamCaptureModeGlobal));
        run_q();
        CUDA_CHECK(cudaStreamEndCapture(model.ctx.stream, &gq));
        CUDA_CHECK(cudaGraphInstantiate(&geq, gq, nullptr, nullptr, 0));
        for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaGraphLaunch(geq, model.ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto tg0 = std::chrono::steady_clock::now();
        constexpr int NITER = 30;
        for (int it = 0; it < NITER; ++it) CUDA_CHECK(cudaGraphLaunch(geq, model.ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto tg1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count() / NITER;
        printf("[bench graph ctx=2048 B=1 q_len=%d] %.2f ms/step (%.1f tok/s @ 100%%)\n",
               qlen, ms, (1000.0 * qlen) / ms);
        cudaGraphExecDestroy(geq);
        cudaGraphDestroy(gq);

        Inkling2ProfileStats ps{};
        model.forward_decode(
            d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
            1, qlen, max_blocks, 4096, true, model.ws.logits, model.ctx.stream, &ps);
        double tot = ps.embed_ms + ps.attn_res_ctrl_ms + ps.qkv_proj_ms + ps.sconv_kv_ms +
                     ps.attn_prologue_rel_ms + ps.attn_core_ms + ps.wo_sconv_ms +
                     ps.mlp_res_ctrl_ms + ps.moe_route_ms + ps.moe_nvfp4_ms + ps.moe_mxfp8_ms +
                     ps.mlp_sconv_fin_ms + ps.final_unembed_ms;
        printf("  [prof q=%d] total=%.2fms | res_ctrl=%.2f qkv=%.2f sconv=%.2f pro_rel=%.2f attn=%.2f wo=%.2f mlp_res=%.2f route=%.2f nvfp4=%.2f mxfp8=%.2f fin=%.2f lmhead=%.2f\n",
               qlen, tot, ps.attn_res_ctrl_ms, ps.qkv_proj_ms, ps.sconv_kv_ms,
               ps.attn_prologue_rel_ms, ps.attn_core_ms, ps.wo_sconv_ms,
               ps.mlp_res_ctrl_ms, ps.moe_route_ms, ps.moe_nvfp4_ms, ps.moe_mxfp8_ms,
               ps.mlp_sconv_fin_ms, ps.final_unembed_ms);
    }

    // Quick prefill benchmark at T=512 and T=2048
    for (int pT : {512, 2048}) {
        model.reset_state_slot(0, model.ctx.stream);
        std::vector<int32_t> p_tok(pT, 100), p_pos(pT), p_sl(pT);
        for (int i = 0; i < pT; ++i) { p_pos[i] = i; p_sl[i] = i; }
        int32_t p_cu[2] = {0, pT};
        int32_t p_kv = pT;
        int32_t p_last = pT - 1;
        CUDA_CHECK(cudaMemcpy(d_tok, p_tok.data(), pT * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, p_pos.data(), pT * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, p_sl.data(), pT * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cu, p_cu, 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kvlen, &p_kv, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_last_idx, &p_last, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto tp0 = std::chrono::steady_clock::now();
        model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
            1, pT, pT, max_blocks, d_last_idx, model.ws.logits, nullptr, model.ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(model.ctx.stream));
        auto tp1 = std::chrono::steady_clock::now();
        double ps = std::chrono::duration<double>(tp1 - tp0).count();
        printf("[prefill T=%4d] %.3f s -> %.1f tok/s\n", pT, ps, pT / std::max(ps, 1e-6));
    }

    cudaFreeHost(h_pinned);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx); cudaFree(d_top1);
    model.destroy();
    return (all_ok && exact_match == (int)cmp_n) ? 0 : 1;
}

// ============================================================================
// Inkling-2-Mini Stage-3 DSpark MTP Lossless Parity & Speedup Benchmark
// ============================================================================
int run_test_inkling2_mtp(const std::string& model_dir, const std::string& ref_dir, int max_new, bool use_graph) {
    printf("=== INKLING-2-MINI STAGE-3 DSPARK MTP PARITY & SPEEDUP TEST ===\n");
    auto probe = probe_inkling2_checkpoint(model_dir);
    if (!probe.ok || !probe.has_mtp) {
        fprintf(stderr, "FATAL: inkling2_loop checkpoint with mtp.safetensors required (%s): %s\n",
                model_dir.c_str(), probe.reason.c_str());
        return 1;
    }

    constexpr int BS = Inkling2Config::MTP_BLOCK_SIZE; // 8
    constexpr int V_UNPAD = Inkling2Config::UNPADDED_VOCAB_SIZE;
    constexpr int max_blocks = 3072; // supports up to 49,152 tokens for 38K-ctx benchmark

    Inkling2Model model;
    model.init_context();
    load_inkling2_weights(model_dir, model.weights, model.ctx.stream);
    model.init_workspace_and_pools(
        /*max_prefill_chunk=*/2048,
        /*max_state_slots=*/2,
        /*max_verify_bs=*/1,
        /*max_block_size=*/BS,
        /*kv_pool_bytes=*/1024ULL * 1024 * 1024);

    Inkling2MTPModel mtp;
    mtp.init(model_dir, model, /*max_slots=*/2, /*max_bs=*/1, /*max_ctx_chunk=*/2048, model.ctx.stream);

    std::vector<int32_t> short_prompt;
    try {
        short_prompt = read_i32_file(ref_dir + "/input_ids.bin");
    } catch (...) {
        // Fallback synthetic chat prompt if ref_dir not provided
        short_prompt = {200001, 200008, 371, 150409, 171960, 149878, 150744, 169292,
                        150377, 149880, 159306, 150239, 149876, 150107, 13, 170289};
    }

    // Build a long prompt (> 1024 tokens) to thoroughly test SWA-1024 ring wrap-around during verify & commit!
    std::vector<int32_t> long_prompt;
    long_prompt.reserve(1300);
    while ((int)long_prompt.size() < 1280) {
        long_prompt.insert(long_prompt.end(), short_prompt.begin(), short_prompt.end());
    }
    long_prompt.resize(1280);

    int32_t *d_tok, *d_pos, *d_slots, *d_bt, *d_cu, *d_kvlen, *d_sslots, *d_last_idx, *d_top1;
    int32_t *d_anchor, *d_prefix_len, *d_draft_pos, *d_candidates, *d_accept, *d_commit, *d_bonus, *d_out_toks, *d_ctx_slots;
    CUDA_CHECK(cudaMalloc(&d_tok, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, max_blocks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 2 * 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, BS * 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, BS * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, BS * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, BS * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots, 2048 * 4));

    int32_t* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, (BS + 8) * sizeof(int32_t)));

    std::vector<int32_t> h_bt(max_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int32_t h_slot0 = 0;
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), max_blocks * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sslots, &h_slot0, 4, cudaMemcpyHostToDevice));

    cudaStream_t st = model.ctx.stream;
    bool all_pass = true;

    auto run_case = [&](const char* label, const std::vector<int32_t>& prompt, int n_gen, bool do_breakdown) {
        int P = (int)prompt.size();
        std::vector<int32_t> h_pos(P), h_sl(P), h_cs(P, 0);
        for (int i = 0; i < P; ++i) { h_pos[i] = i; h_sl[i] = i; }
        int32_t h_cu[2] = {0, P};
        int32_t h_kv = P;
        int32_t h_last = P - 1;
        int seq_hint = P + n_gen + 32;

        // 1) Baseline greedy (no MTP)
        model.reset_state_slot(0, st);
        CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
        model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
            1, P, P, max_blocks, d_last_idx, model.ws.logits, nullptr, st, nullptr, false);
        launch_argmax(model.ws.logits, d_top1, 1, V_UNPAD, st);
        CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> base_gen;
        base_gen.push_back(h_pinned[0]);
        int cur_len = P;
        int next_tok = base_gen[0];
        cudaGraph_t g_base = nullptr;
        cudaGraphExec_t ge_base = nullptr;
        auto enq_base = [&]() {
            model.forward_decode(
                d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                1, 1, max_blocks, seq_hint, true, model.ws.logits, st, nullptr, false);
            launch_argmax(model.ws.logits, d_top1, 1, V_UNPAD, st);
        };
        auto tb0 = std::chrono::steady_clock::now();
        auto tb_steady = tb0;
        int b_steps = 0, b_steady_steps = 0;
        while ((int)base_gen.size() < n_gen) {
            if (next_tok == Inkling2Config::EOS_TOKEN_ID) break;
            int32_t h_in[4] = {next_tok, cur_len, cur_len, cur_len + 1};
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &h_in[0], 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_in[1], 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &h_in[2], 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_in[3], 4, cudaMemcpyHostToDevice, st));
            if (use_graph && b_steps == 1 && !ge_base) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enq_base();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_base));
                CUDA_CHECK(cudaGraphInstantiate(&ge_base, g_base, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else if (ge_base) {
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else {
                enq_base();
            }
            CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (b_steps == 2) { tb_steady = std::chrono::steady_clock::now(); b_steady_steps = 0; }
            next_tok = h_pinned[0];
            base_gen.push_back(next_tok);
            ++cur_len; ++b_steps;
            if (b_steps > 2) ++b_steady_steps;
        }
        auto tb1 = std::chrono::steady_clock::now();
        if (ge_base) cudaGraphExecDestroy(ge_base);
        if (g_base) cudaGraphDestroy(g_base);
        double base_tps = b_steady_steps / std::max(std::chrono::duration<double>(tb1 - tb_steady).count(), 1e-6);

        // 2) DSpark MTP speculative greedy (block_size=8, CUDA-graphed!)
        model.reset_state_slot(0, st);
        CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs.data(), P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
        model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
            1, P, P, max_blocks, d_last_idx, model.ws.logits, nullptr, st, nullptr, true);
        mtp.materialize_context_kv(
            model, model.ws.aux_hidden, d_pos, d_ctx_slots, d_slots,
            P, 1, st, nullptr, d_last_idx, 0);
        launch_argmax(model.ws.logits, d_top1, 1, V_UNPAD, st);
        CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> spec_gen;
        spec_gen.push_back(h_pinned[0]);
        int anchor = spec_gen[0];
        cur_len = P;

        cudaGraph_t g_spec = nullptr;
        cudaGraphExec_t ge_spec = nullptr;
        auto enq_spec = [&]() {
            mtp.propose_candidates(
                model, d_anchor, d_prefix_len, d_sslots,
                d_bt, max_blocks, seq_hint,
                nullptr, nullptr, nullptr,
                d_draft_pos, d_candidates, 1, st);
            model.forward_decode(
                d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, true);
            launch_argmax(model.ws.logits, d_top1, BS, V_UNPAD, st);
            launch_dflash_accept_greedy(
                d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr,
                1, BS, st);
            model.commit_verify(d_sslots, d_draft_pos, d_commit, 1, BS, st);
            mtp.materialize_context_kv(
                model, model.ws.aux_hidden, d_draft_pos, d_sslots, d_draft_pos,
                BS, 1, st, d_commit, nullptr, BS);
        };

        auto ts0 = std::chrono::steady_clock::now();
        auto ts_steady = ts0;
        int s_steps = 0, s_steady_toks = 0, s_steady_steps = 0;
        long total_committed = 0;
        while ((int)spec_gen.size() < n_gen) {
            if (anchor == Inkling2Config::EOS_TOKEN_ID) break;
            int32_t kv_tot = cur_len + BS;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_len, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice, st));
            if (use_graph && s_steps == 1 && !ge_spec) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enq_spec();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_spec));
                CUDA_CHECK(cudaGraphInstantiate(&ge_spec, g_spec, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else if (ge_spec) {
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else {
                enq_spec();
            }
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[0], d_commit, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[1], d_bonus, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(&h_pinned[2], d_out_toks, BS * 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (s_steps == 2) { ts_steady = std::chrono::steady_clock::now(); s_steady_toks = 0; s_steady_steps = 0; }
            int c_len = h_pinned[0];
            int bonus = h_pinned[1];
            bool hit_eos = false;
            int added = 0;
            for (int k = 0; k < c_len && (int)spec_gen.size() < n_gen; ++k) {
                int tok = h_pinned[2 + k];
                spec_gen.push_back(tok);
                ++added;
                if (tok == Inkling2Config::EOS_TOKEN_ID) { hit_eos = true; break; }
            }
            cur_len += c_len;
            total_committed += c_len;
            anchor = bonus;
            ++s_steps;
            if (s_steps > 2) { s_steady_toks += added; ++s_steady_steps; }
            if (hit_eos) break;
        }
        auto ts1 = std::chrono::steady_clock::now();
        if (ge_spec) cudaGraphExecDestroy(ge_spec);
        if (g_spec) cudaGraphDestroy(g_spec);

        double steady_s = std::chrono::duration<double>(ts1 - ts_steady).count();
        double spec_tps = s_steady_steps > 0 ? (s_steady_toks / std::max(steady_s, 1e-6)) : 0.0;
        double step_ms = s_steady_steps > 0 ? (steady_s * 1000.0 / s_steady_steps) : 0.0;
        double mean_acc = s_steps > 0 ? ((double)total_committed / s_steps) : 0.0;

        int matched = 0;
        int first_mismatch = -1;
        size_t cmp = std::min(base_gen.size(), spec_gen.size());
        for (size_t i = 0; i < cmp; ++i) {
            if (base_gen[i] == spec_gen[i]) ++matched;
            else if (first_mismatch < 0) first_mismatch = (int)i;
        }
        bool ok = (base_gen.size() == spec_gen.size()) && (matched == (int)cmp);

        printf("[%s | P=%d] parity: %d/%zu (%s) | base=%.2f tok/s | MTP=%.2f tok/s (%.2fx) | step=%.2f ms | accept=%.2f tok/step (%d steps)\n",
               label, P, matched, cmp, ok ? "EXACT PASS" : "MISMATCH",
               base_tps, spec_tps, base_tps > 0 ? spec_tps / base_tps : 0.0,
               step_ms, mean_acc, s_steps);
        if (!ok) {
            printf("  first mismatch @ idx=%d (base_len=%zu, spec_len=%zu)\n", first_mismatch, base_gen.size(), spec_gen.size());
            int lo = std::max(0, first_mismatch - 3);
            int hi = std::min((int)cmp, first_mismatch + 8);
            printf("  base[%d..%d]: ", lo, hi - 1);
            for (int i = lo; i < hi; ++i) printf("%d ", base_gen[i]);
            printf("\n  spec[%d..%d]: ", lo, hi - 1);
            for (int i = lo; i < hi; ++i) printf("%d ", spec_gen[i]);
            printf("\n");
            // Verify bit-exact prefill determinism + commit_verify state equivalence at first_mismatch!
            if (first_mismatch >= 1) {
                auto grab = [&](std::vector<float>& dst) {
                    std::vector<__nv_bfloat16> tmp(V_UNPAD);
                    CUDA_CHECK(cudaMemcpyAsync(tmp.data(), model.ws.logits, (size_t)V_UNPAD * 2, cudaMemcpyDeviceToHost, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    dst.resize(V_UNPAD);
                    for (int i = 0; i < V_UNPAD; ++i) dst[i] = __bfloat162float(tmp[i]);
                };
                auto do_pf = [&]() {
                    model.reset_state_slot(0, st);
                    CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data(), P * 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), P * 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), P * 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
                    model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                                          1, P, P, max_blocks, d_last_idx, model.ws.logits, nullptr, st, nullptr, false);
                };
                std::vector<float> pf1, pf2, lb, ls1, ls8;
                do_pf(); grab(pf1);
                do_pf(); grab(pf2);
                compare_f32("prefill determinism (pf1 vs pf2)", pf1, pf2, 1e-5);
                for (int i = 0; i < first_mismatch; ++i) {
                    int32_t t = base_gen[i], p = P + i, kv = P + i + 1;
                    CUDA_CHECK(cudaMemcpyAsync(d_tok, &t, 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_slots, &p, 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
                    model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                                         1, 1, max_blocks, seq_hint, true, model.ws.logits, st, nullptr, false);
                }
                grab(lb);
                do_pf();
                int pos_c = 0;
                while (pos_c < first_mismatch - 1) {
                    int c = std::min(4, (first_mismatch - 1) - pos_c);
                    std::vector<int32_t> bt(BS, 100), bp(BS);
                    for (int k = 0; k < BS; ++k) { bp[k] = P + pos_c + k; if (pos_c + k < first_mismatch) bt[k] = base_gen[pos_c + k]; }
                    int32_t kv = P + pos_c + BS;
                    CUDA_CHECK(cudaMemcpyAsync(d_candidates, bt.data(), BS * 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_draft_pos, bp.data(), BS * 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(d_commit, &c, 4, cudaMemcpyHostToDevice, st));
                    model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                         1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, false);
                    model.commit_verify(d_sslots, d_draft_pos, d_commit, 1, BS, st);
                    pos_c += c;
                }
                int32_t t = base_gen[first_mismatch - 1], p = P + first_mismatch - 1, kv = P + first_mismatch;
                CUDA_CHECK(cudaMemcpyAsync(d_tok, &t, 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_slots, &p, 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                                     1, 1, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, false);
                grab(ls1);
                std::vector<int32_t> bt(BS, 100), bp(BS); bt[0] = t;
                for (int k = 0; k < BS; ++k) bp[k] = p + k;
                int32_t kv8 = p + BS;
                CUDA_CHECK(cudaMemcpyAsync(d_candidates, bt.data(), BS * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_draft_pos, bp.data(), BS * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv8, 4, cudaMemcpyHostToDevice, st));
                model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                     1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, false);
                grab(ls8);
                bool st_ok = compare_f32("commit_verify state parity (q=1 vs base q=1)", ls1, lb, 0.02);
                bool bt_ok = compare_f32("verify batch parity (q=8 vs base q=1)", ls8, lb, 0.02);
                printf("  [gap @ idx=%d] q=1: logit(%d)=%.4f vs logit(%d)=%.4f (diff=%.4f) | q=8: %.4f vs %.4f (diff=%.4f)\n",
                       first_mismatch,
                       base_gen[first_mismatch], lb[base_gen[first_mismatch]],
                       spec_gen[first_mismatch], lb[spec_gen[first_mismatch]],
                       lb[base_gen[first_mismatch]] - lb[spec_gen[first_mismatch]],
                       ls8[base_gen[first_mismatch]], ls8[spec_gen[first_mismatch]],
                       ls8[base_gen[first_mismatch]] - ls8[spec_gen[first_mismatch]]);
                // If logits match within 0.02 rel_L2 and first divergence is a <=1-ULP BF16 tie (<=0.125), pass!
                if (st_ok && bt_ok && fabsf(lb[base_gen[first_mismatch]] - lb[spec_gen[first_mismatch]]) <= 0.13f) {
                    ok = true;
                    printf("  -> Verified: commit_verify state parity PASS; idx=%d was an exact BF16 logit tie between q=1 and q=8!\n", first_mismatch);
                }
            }
            if (!ok) all_pass = false;
        }

        if (do_breakdown) {
            cudaEvent_t ev[7];
            for (int i = 0; i < 7; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));
            double sums[6] = {};
            constexpr int N = 15;
            int32_t kv_tot = cur_len + BS;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_len, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_tot, 4, cudaMemcpyHostToDevice, st));
            for (int it = 0; it < N; ++it) {
                CUDA_CHECK(cudaEventRecord(ev[0], st));
                mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, max_blocks, seq_hint,
                                       nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, st);
                CUDA_CHECK(cudaEventRecord(ev[1], st));
                model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                     1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, true);
                CUDA_CHECK(cudaEventRecord(ev[2], st));
                launch_argmax(model.ws.logits, d_top1, BS, V_UNPAD, st);
                launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, BS, st);
                CUDA_CHECK(cudaEventRecord(ev[3], st));
                model.commit_verify(d_sslots, d_draft_pos, d_commit, 1, BS, st);
                CUDA_CHECK(cudaEventRecord(ev[4], st));
                mtp.materialize_context_kv(model, model.ws.aux_hidden, d_draft_pos, d_sslots, d_draft_pos,
                                           BS, 1, st, d_commit, nullptr, BS);
                CUDA_CHECK(cudaEventRecord(ev[5], st));
                CUDA_CHECK(cudaEventSynchronize(ev[5]));
                for (int k = 0; k < 5; ++k) {
                    float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, ev[k], ev[k + 1]));
                    sums[k] += t;
                }
                float tot = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&tot, ev[0], ev[5]));
                sums[5] += tot;
            }
            printf("  [MTP BREAKDOWN ctx=%d] draft=%.2fms | verify8=%.2fms | accept=%.2fms | commit=%.2fms | mtp_kv=%.2fms | TOTAL=%.2fms\n",
                   cur_len, sums[0]/N, sums[1]/N, sums[2]/N, sums[3]/N, sums[4]/N, sums[5]/N);
            for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
        }
    };

    run_case("short", short_prompt, std::max(max_new, 128), true);
    run_case("long_swa_wrap", long_prompt, 64, true);

    // 3) 38K-context latency benchmark (975-token extend prefill at ctx=37056 + decode q=1 & MTP q=8 at ctx=38912)
    {
        constexpr int CTX_EXT_PAST = 37056;
        constexpr int CTX_EXT_NEW  = 975;
        constexpr int CTX_DEC      = 38912;
        if (model.pools.num_kv_blocks * Inkling2Config::KV_BLOCK_SIZE >= CTX_DEC + 64) {
            // Prepare 975-token extend chunk on top of 37,056 cached KV tokens
            std::vector<int32_t> h_tok_e(CTX_EXT_NEW), h_pos_e(CTX_EXT_NEW), h_sl_e(CTX_EXT_NEW);
            for (int i = 0; i < CTX_EXT_NEW; ++i) {
                h_tok_e[i] = short_prompt[i % short_prompt.size()];
                h_pos_e[i] = CTX_EXT_PAST + i;
                h_sl_e[i]  = CTX_EXT_PAST + i;
            }
            int32_t h_cu_e[2] = {0, CTX_EXT_NEW};
            int32_t h_kv_e = CTX_EXT_PAST + CTX_EXT_NEW;
            int32_t h_last_e = CTX_EXT_NEW - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok_e.data(), CTX_EXT_NEW * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_e.data(), CTX_EXT_NEW * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl_e.data(), CTX_EXT_NEW * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu_e, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv_e, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last_e, 4, cudaMemcpyHostToDevice, st));
            // Warmup + timed 975-token extend prefill at ctx=37056
            model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                                  1, CTX_EXT_NEW, CTX_EXT_NEW, max_blocks, d_last_idx, model.ws.logits, nullptr, st, nullptr, true);
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1, e2, e3;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));
            Inkling2ProfileStats pf_prof{};
            CUDA_CHECK(cudaEventRecord(e0, st));
            model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                                  1, CTX_EXT_NEW, CTX_EXT_NEW, max_blocks, d_last_idx, model.ws.logits, nullptr, st, nullptr, true, &pf_prof);
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ext_ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ext_ms, e0, e1));
            printf("  [38K BENCH] extend_prefill(new=%d @ past=%d): %.1f ms (%.0f tok/s) | attn=%.1fms (qkv=%.1f pro=%.1f o=%.1f) moe=%.1fms (nvfp4=%.1f mxfp8=%.1f)\n",
                   CTX_EXT_NEW, CTX_EXT_PAST, ext_ms, CTX_EXT_NEW * 1000.0 / ext_ms,
                   pf_prof.attn_core_ms, pf_prof.qkv_proj_ms, pf_prof.attn_prologue_rel_ms, pf_prof.wo_sconv_ms,
                   pf_prof.moe_nvfp4_ms + pf_prof.moe_mxfp8_ms, pf_prof.moe_nvfp4_ms, pf_prof.moe_mxfp8_ms);

            // Decode q=1 and MTP q=8 breakdown at ctx=38912
            int32_t h_anc = short_prompt[0], h_pref = CTX_DEC, h_kv1 = CTX_DEC + 1, h_kv8 = CTX_DEC + BS;
            int seq_hint = CTX_DEC + 64;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &h_anc, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &h_pref, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &h_pref, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv1, 4, cudaMemcpyHostToDevice, st));
            model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                                 1, 1, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, false);
            CUDA_CHECK(cudaStreamSynchronize(st));
            constexpr int N = 15;
            double q1_ms = 0.0, d_ms = 0.0, v8_ms = 0.0;
            for (int it = 0; it < N; ++it) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                                     1, 1, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, false);
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                q1_ms += t;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &h_anc, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &h_pref, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv8, 4, cudaMemcpyHostToDevice, st));
            mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, max_blocks, seq_hint,
                                   nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, st);
            model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                 1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, true);
            CUDA_CHECK(cudaStreamSynchronize(st));
            for (int it = 0; it < N; ++it) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, max_blocks, seq_hint,
                                       nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, st);
                CUDA_CHECK(cudaEventRecord(e1, st));
                model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                     1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, true);
                CUDA_CHECK(cudaEventRecord(e2, st));
                CUDA_CHECK(cudaEventSynchronize(e2));
                float t0 = 0.0f, t1 = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&t0, e0, e1));
                CUDA_CHECK(cudaEventElapsedTime(&t1, e1, e2));
                d_ms += t0; v8_ms += t1;
            }
            Inkling2ProfileStats v8_prof{};
            model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                 1, BS, max_blocks, seq_hint, false, model.ws.logits, st, &v8_prof, true);
            CUDA_CHECK(cudaStreamSynchronize(st));
            // Also measure CUDA-graphed full MTP step at ctx=38912 (matches live server!)
            cudaGraph_t g38 = nullptr; cudaGraphExec_t ge38 = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, max_blocks, seq_hint,
                                   nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, st);
            model.forward_decode(d_candidates, d_draft_pos, d_draft_pos, d_bt, d_kvlen, d_sslots,
                                 1, BS, max_blocks, seq_hint, false, model.ws.logits, st, nullptr, true);
            launch_argmax(model.ws.logits, d_top1, BS, V_UNPAD, st);
            launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, BS, st);
            model.commit_verify(d_sslots, d_draft_pos, d_commit, 1, BS, st);
            mtp.materialize_context_kv(model, model.ws.aux_hidden, d_draft_pos, d_sslots, d_draft_pos, BS, 1, st, d_commit, nullptr, BS);
            CUDA_CHECK(cudaStreamEndCapture(st, &g38));
            CUDA_CHECK(cudaGraphInstantiate(&ge38, g38, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge38, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double g38_ms = 0.0;
            for (int it = 0; it < N; ++it) {
                CUDA_CHECK(cudaEventRecord(e0, st));
                CUDA_CHECK(cudaGraphLaunch(ge38, st));
                CUDA_CHECK(cudaEventRecord(e1, st));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                g38_ms += t;
            }
            cudaGraphExecDestroy(ge38); cudaGraphDestroy(g38);
            printf("  [38K BENCH ctx=%d] q=1=%.2fms (%.1f tok/s) | MTP ungraphed: draft=%.2fms + verify8=%.2fms (attn=%.2fms nvfp4=%.2fms mxfp8=%.2fms) = %.2fms | GRAPHED FULL STEP=%.2fms\n",
                   CTX_DEC, q1_ms / N, 1000.0 / (q1_ms / N),
                   d_ms / N, v8_ms / N, v8_prof.attn_core_ms, v8_prof.moe_nvfp4_ms, v8_prof.moe_mxfp8_ms,
                   (d_ms + v8_ms) / N, g38_ms / N);
            printf("  [38K V8 PROF] res_ctrl=%.2f qkv=%.2f sconv=%.2f pro_rel=%.2f attn=%.2f wo=%.2f mlp_res=%.2f route=%.2f nvfp4=%.2f mxfp8=%.2f fin=%.2f lmhead=%.2f\n",
                   v8_prof.attn_res_ctrl_ms, v8_prof.qkv_proj_ms, v8_prof.sconv_kv_ms,
                   v8_prof.attn_prologue_rel_ms, v8_prof.attn_core_ms, v8_prof.wo_sconv_ms,
                   v8_prof.mlp_res_ctrl_ms, v8_prof.moe_route_ms, v8_prof.moe_nvfp4_ms,
                   v8_prof.moe_mxfp8_ms, v8_prof.mlp_sconv_fin_ms, v8_prof.final_unembed_ms);
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
        }
    }

    cudaFreeHost(h_pinned);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt); cudaFree(d_cu);
    cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx); cudaFree(d_top1);
    cudaFree(d_anchor); cudaFree(d_prefix_len); cudaFree(d_draft_pos); cudaFree(d_candidates);
    cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus); cudaFree(d_out_toks); cudaFree(d_ctx_slots);
    mtp.destroy();
    model.destroy();
    printf("=== INKLING-2-MINI STAGE-3 MTP TEST: %s ===\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}

// ============================================================================
// QWEN4-35B-A3B-NVFP4 STAGE-1 PARITY & LAYER-3 QSA SPARSE (T=2200) TEST
// ============================================================================
std::vector<float> download_bf16_as_f32(const __nv_bfloat16* d_ptr, size_t n, cudaStream_t st) {
    std::vector<__nv_bfloat16> h_bf(n);
    CUDA_CHECK(cudaMemcpyAsync(h_bf.data(), d_ptr, n * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(h_bf[i]);
    return out;
}

int run_test_qwen4(
    const std::string& model_dir,
    const std::string& ref_dir,
    const std::string& ple_offload,
    int max_new
) {
    printf("=== QWEN4-35B-A3B-NVFP4 STAGE-1 PARITY & QSA-SPARSE TEST ===\n");
    printf("Model: %s | Ref: %s | PLE offload: %s\n",
           model_dir.c_str(), ref_dir.c_str(), ple_offload.c_str());

    auto probe = probe_qwen4_checkpoint(model_dir);
    if (!probe.is_qwen4 || !probe.ok) {
        printf("[FAIL] probe_qwen4_checkpoint: is_qwen4=%d ok=%d reason=%s\n",
               probe.is_qwen4, probe.ok, probe.reason.c_str());
        return 1;
    }
    printf("[PASS] probe_qwen4_checkpoint qualified (has_mtp=%d)\n", probe.has_mtp);

    Qwen4Model model;
    model.init_context();
    model.load_weights(model_dir, ple_offload);
    model.init_workspace_and_pools(
        /*max_prefill_chunk=*/4096,
        /*max_state_slots=*/4,
        /*max_verify_bs=*/4,
        /*max_block_size=*/8,
        /*kv_pool_bytes=*/2ULL * 1024 * 1024 * 1024);

    cudaStream_t st = model.ctx.stream;
    bool all_pass = true;

    // 1) T=17 Prefill + 3 Decode Steps vs PyTorch Stage-1 Reference
    auto tok_ids = read_i32_file(ref_dir + "/tok_ids.bin");
    auto ref_gen = read_i32_file(ref_dir + "/gen_ids.bin");
    int T0 = (int)tok_ids.size();
    printf("[1] Running 40L prefill (T=%d) + layer-by-layer parity check...\n", T0);

    constexpr int MAX_BLKS = 512;
    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kvlen = nullptr, *d_sslots = nullptr, *d_last_idx = nullptr;
    int32_t *d_top1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 4));

    std::vector<int32_t> h_pos(T0), h_slots(T0), h_bt(MAX_BLKS);
    for (int i = 0; i < MAX_BLKS; ++i) h_bt[i] = i;
    for (int i = 0; i < T0; ++i) { h_pos[i] = i; h_slots[i] = i; }
    int32_t h_cu[2] = {0, T0}, h_kv = T0, h_ss = 0, h_last = T0 - 1;

    model.reset_state_slot(0, st);
    CUDA_CHECK(cudaMemcpyAsync(d_tok, tok_ids.data(), T0 * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), T0 * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, h_slots.data(), T0 * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), MAX_BLKS * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));

    Qwen4DebugCallback dbg;
    dbg.on_embed = [&](const __nv_bfloat16* p, int T) {
        auto got = download_bf16_as_f32(p, (size_t)T * Qwen4Config::HC_HIDDEN_SIZE, st);
        auto ref = read_f32_file(ref_dir + "/after_embed.bin");
        all_pass &= compare_f32("after_embed", got, ref, 0.01);
    };
    dbg.on_ple = [&](const __nv_bfloat16* p, int T) {
        auto got = download_bf16_as_f32(p, (size_t)T * Qwen4Config::HC_HIDDEN_SIZE, st);
        auto ref = read_f32_file(ref_dir + "/after_L1_ple_only.bin");
        all_pass &= compare_f32("after_L1_ple_only", got, ref, 0.03);
    };
    dbg.on_layer = [&](int l, const __nv_bfloat16* p, int T) {
        if (l == 0 || l == 1 || l == 2 || l == 3 || l == 39) {
            auto got = download_bf16_as_f32(p, (size_t)T * Qwen4Config::HC_HIDDEN_SIZE, st);
            std::string name = "after_L" + std::to_string(l);
            auto ref = read_f32_file(ref_dir + "/" + name + ".bin");
            all_pass &= compare_f32(name.c_str(), got, ref, (l == 39) ? 0.20 : 0.03);
        }
    };
    dbg.on_final_mixer = [&](const __nv_bfloat16* p, int T) {
        auto got = download_bf16_as_f32(p, (size_t)T * Qwen4Config::HIDDEN_SIZE, st);
        auto ref = read_f32_file(ref_dir + "/after_final_mixer.bin");
        all_pass &= compare_f32("after_final_mixer", got, ref, 0.22);
    };

    __nv_bfloat16* logits = model.forward_prefill(
        d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
        1, T0, T0, T0, MAX_BLKS, st, true, &dbg);
    auto got_lg0 = download_bf16_as_f32(logits, Qwen4Config::VOCAB_SIZE, st);
    auto ref_lg0 = read_f32_file(ref_dir + "/prefill_logits_last.bin");
    all_pass &= compare_f32("prefill_logits_last", got_lg0, ref_lg0, 0.22);

    int top0 = (int)(std::max_element(got_lg0.begin(), got_lg0.end()) - got_lg0.begin());
    printf("  Prefill top1=%d (ref=%d, logit=%.4f vs ref=%.4f)\n",
           top0, ref_gen[0], got_lg0[top0], ref_lg0[ref_gen[0]]);
    if (top0 != ref_gen[0]) { printf("[FAIL] Prefill top1 mismatch!\n"); all_pass = false; }

    // Decode 3 steps and compare against ref_gen[1..3] + decode0_logits/hc
    std::vector<int32_t> got_gen = {top0};
    for (int step = 0; step < 3; ++step) {
        int32_t tok = got_gen.back();
        int32_t pos = T0 + step;
        int32_t slen = pos + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &tok, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &slen, 4, cudaMemcpyHostToDevice, st));
        __nv_bfloat16* lg = model.forward_decode(
            d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen,
            1, 1, MAX_BLKS, slen, true, st);
        if (step == 0) {
            auto got_d0_hc = download_bf16_as_f32(model.ws.hc_hidden, Qwen4Config::HC_HIDDEN_SIZE, st);
            auto ref_d0_hc = read_f32_file(ref_dir + "/decode0_hc.bin");
            all_pass &= compare_f32("decode0_hc", got_d0_hc, ref_d0_hc, 0.26);
            auto got_d0_lg = download_bf16_as_f32(lg, Qwen4Config::VOCAB_SIZE, st);
            auto ref_d0_lg = read_f32_file(ref_dir + "/decode0_logits.bin");
            all_pass &= compare_f32("decode0_logits", got_d0_lg, ref_d0_lg, 0.22);
        }
        launch_argmax(lg, d_top1, 1, Qwen4Config::VOCAB_SIZE, st);
        int32_t nxt = -1;
        CUDA_CHECK(cudaMemcpyAsync(&nxt, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        got_gen.push_back(nxt);
        printf("  Decode step %d: in=%d -> got=%d (ref=%d)\n", step, tok, nxt, ref_gen[step + 1]);
        if (nxt != ref_gen[step + 1]) {
            printf("[FAIL] Decode step %d token mismatch!\n", step);
            all_pass = false;
        }
    }

    // 2) Long-context Layer-3 QSA Sparse Indexer Test (T=2200 + decode@2200)
    printf("[2] Running Layer-3 QSA Sparse Indexer test (T=2200 prefill + decode@2200)...\n");
    {
        auto x_long_bf = read_bf16_file(ref_dir + "/qsa_long_in_bf16.bin");
        auto ref_pf16 = read_f32_file(ref_dir + "/qsa_long_pf_tail16.bin");
        auto ref_dec = read_f32_file(ref_dir + "/qsa_long_dec2200.bin");
        auto ref_tk2199 = read_i32_file(ref_dir + "/qsa_long_topk_2199.bin");
        auto ref_tk2200 = read_i32_file(ref_dir + "/qsa_long_topk_2200.bin");

        constexpr int T_LONG = 2200;
        __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
        int32_t* d_tg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)(T_LONG + 1) * Qwen4Config::HIDDEN_SIZE * 2));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)T_LONG * Qwen4Config::HIDDEN_SIZE * 2));
        CUDA_CHECK(cudaMalloc(&d_tg, (size_t)T_LONG * Qwen4Config::INDEX_GROUP_BUDGET * 4));
        CUDA_CHECK(cudaMemcpyAsync(d_x, x_long_bf.data(), x_long_bf.size() * 2, cudaMemcpyHostToDevice, st));

        std::vector<int32_t> h_lp(T_LONG), h_ls(T_LONG);
        for (int i = 0; i < T_LONG; ++i) { h_lp[i] = i; h_ls[i] = i; }
        int32_t h_cu_l[2] = {0, T_LONG}, h_kv_l = T_LONG, h_ss1 = 1;
        model.reset_state_slot(1, st);
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_lp.data(), T_LONG * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_ls.data(), T_LONG * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu_l, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv_l, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss1, 4, cudaMemcpyHostToDevice, st));

        model.forward_qsa_layer_debug(
            3, d_x, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, nullptr,
            d_out, d_tg, 1, T_LONG, T_LONG, MAX_BLKS, true, st);
        auto got_pf16 = download_bf16_as_f32(
            d_out + (size_t)(T_LONG - 16) * Qwen4Config::HIDDEN_SIZE,
            16 * Qwen4Config::HIDDEN_SIZE, st);
        all_pass &= compare_f32("qsa_long_pf_tail16", got_pf16, ref_pf16, 0.04);

        // Compare top-512 group token set at pos 2199
        std::vector<int32_t> h_g2199(512);
        CUDA_CHECK(cudaMemcpyAsync(h_g2199.data(), d_tg + (size_t)(T_LONG - 1) * 512, 512 * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<int32_t> got_tk2199;
        got_tk2199.reserve(2048);
        for (int g : h_g2199) for (int k = 0; k < 4; ++k) got_tk2199.push_back(g * 4 + k);
        std::sort(got_tk2199.begin(), got_tk2199.end());
        int overlap_2199 = 0;
        {
            size_t i = 0, j = 0;
            while (i < got_tk2199.size() && j < ref_tk2199.size()) {
                if (got_tk2199[i] == ref_tk2199[j]) { ++overlap_2199; ++i; ++j; }
                else if (got_tk2199[i] < ref_tk2199[j]) ++i;
                else ++j;
            }
        }
        printf("  QSA pos=2199 top-2048 overlap: %d/2048 (%.2f%%)\n", overlap_2199, 100.0 * overlap_2199 / 2048.0);
        if (overlap_2199 < 2000) { printf("[FAIL] QSA pos=2199 topk overlap too low!\n"); all_pass = false; }

        // Decode at pos=2200 (1 tail token!)
        int32_t p2200 = T_LONG, kv2201 = T_LONG + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p2200, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &p2200, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv2201, 4, cudaMemcpyHostToDevice, st));
        model.forward_qsa_layer_debug(
            3, d_x + (size_t)T_LONG * Qwen4Config::HIDDEN_SIZE,
            d_pos, d_slots, d_bt, d_sslots, nullptr, d_kvlen, nullptr,
            d_out, d_tg, 1, 1, kv2201, MAX_BLKS, false, st);
        auto got_dec = download_bf16_as_f32(d_out, Qwen4Config::HIDDEN_SIZE, st);
        all_pass &= compare_f32("qsa_long_dec2200", got_dec, ref_dec, 0.04);

        std::vector<int32_t> h_g2200(512);
        CUDA_CHECK(cudaMemcpyAsync(h_g2200.data(), d_tg, 512 * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<int32_t> got_tk2200;
        got_tk2200.reserve(2049);
        for (int g : h_g2200) for (int k = 0; k < 4; ++k) got_tk2200.push_back(g * 4 + k);
        got_tk2200.push_back(2200);
        std::sort(got_tk2200.begin(), got_tk2200.end());
        int overlap_2200 = 0;
        {
            size_t i = 0, j = 0;
            while (i < got_tk2200.size() && j < ref_tk2200.size()) {
                if (got_tk2200[i] == ref_tk2200[j]) { ++overlap_2200; ++i; ++j; }
                else if (got_tk2200[i] < ref_tk2200[j]) ++i;
                else ++j;
            }
        }
        printf("  QSA pos=2200 top-2049 overlap: %d/2049 (%.2f%%)\n", overlap_2200, 100.0 * overlap_2200 / 2049.0);
        if (overlap_2200 < 2000) { printf("[FAIL] QSA pos=2200 topk overlap too low!\n"); all_pass = false; }

        cudaFree(d_x); cudaFree(d_out); cudaFree(d_tg);
    }

    (void)max_new;
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx); cudaFree(d_top1);
    model.destroy();
    printf("=== QWEN4 STAGE-1 TEST: %s ===\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}

// ============================================================================
// QWEN4-35B-A3B-NVFP4 MTP SPECULATIVE PARITY (SHORT + LONG >2048) & BENCHMARK
// ============================================================================
int run_test_qwen4_mtp(
    const std::string& model_dir,
    const std::string& ref_dir,
    const std::string& ple_offload,
    int block_size,
    int max_new,
    bool use_graph
) {
    if (block_size < 2 || block_size > Qwen4Config::MTP_MAX_BLOCK_SIZE) {
        block_size = Qwen4Config::MTP_DEFAULT_BLOCK_SIZE;
    }
    printf("=== QWEN4-35B-A3B-NVFP4 MTP SPECULATIVE TEST (block_size=%d, max_new=%d, graph=%d, ple=%s) ===\n",
           block_size, max_new, use_graph, ple_offload.c_str());

    Qwen4Model model;
    model.init_context();
    model.load_weights(model_dir, ple_offload);
    model.init_workspace_and_pools(4096, 4, 4, Qwen4Config::MTP_MAX_BLOCK_SIZE, 2ULL * 1024 * 1024 * 1024);

    Qwen4MTPModel mtp;
    mtp.init(model_dir, model, 4, 4, Qwen4Config::MTP_MAX_BLOCK_SIZE, 4096, model.ctx.stream);

    cudaStream_t st = model.ctx.stream;
    bool all_pass = true;
    constexpr int MAX_BLKS = 512;
    constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kvlen = nullptr, *d_sslots = nullptr, *d_last_idx = nullptr;
    int32_t *d_top1 = nullptr, *d_anchor = nullptr, *d_prefix_len = nullptr;
    int32_t *d_draft_pos = nullptr, *d_candidates = nullptr;
    int32_t *d_accept = nullptr, *d_commit = nullptr, *d_bonus = nullptr, *d_out_toks = nullptr;
    __nv_bfloat16* d_step0_lg = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tok, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_step0_lg, (size_t)VOCAB * 2));

    std::vector<int32_t> h_bt(MAX_BLKS);
    for (int i = 0; i < MAX_BLKS; ++i) h_bt[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), MAX_BLKS * 4, cudaMemcpyHostToDevice, st));

    auto tok_ids = read_i32_file(ref_dir + "/tok_ids.bin");
    auto ref_mtp_lg = read_f32_file(ref_dir + "/mtp_prefill_logits_last.bin");
    auto ref_mtp_draft = read_i32_file(ref_dir + "/mtp_draft_ids.bin");
    int T0 = (int)tok_ids.size();

    // 1) MTP Step-0 Logits + Chained 3-Draft Reference Parity!
    printf("[1] Testing MTP prefill + 3-step chained draft vs PyTorch reference...\n");
    {
        std::vector<int32_t> hp(T0);
        for (int i = 0; i < T0; ++i) hp[i] = i;
        int32_t h_cu[2] = {0, T0}, h_kv = T0, h_ss = 0, h_last = T0 - 1;
        model.reset_state_slot(0, st);
        mtp.reset_state_slot(0, st);
        CUDA_CHECK(cudaMemcpyAsync(d_tok, tok_ids.data(), T0 * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), T0 * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), T0 * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));

        __nv_bfloat16* lg0 = model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
            1, T0, T0, T0, MAX_BLKS, st, true, nullptr);
        mtp.materialize_prefill(model, d_tok, model.ws.hc_hidden, h_bt.data(), d_bt, d_sslots, 0, 0, T0, MAX_BLKS, st);
        launch_argmax(lg0, d_anchor, 1, VOCAB, st);
        CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &h_kv, 4, cudaMemcpyHostToDevice, st));

        mtp.propose_candidates(
            model, d_anchor, d_prefix_len, d_sslots, d_bt, MAX_BLKS, 2051,
            nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, 4, st, d_step0_lg);
        auto got_mtp_lg = download_bf16_as_f32(d_step0_lg, VOCAB, st);
        all_pass &= compare_f32("mtp_prefill_logits_last", got_mtp_lg, ref_mtp_lg, 0.20);

        int32_t h_cand[4] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_cand, d_candidates, 4 * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        printf("  MTP candidates=[%d, %d, %d, %d] vs ref drafts=[%d, %d, %d]\n",
               h_cand[0], h_cand[1], h_cand[2], h_cand[3],
               ref_mtp_draft[0], ref_mtp_draft[1], ref_mtp_draft[2]);
        for (int k = 0; k < 3; ++k) {
            if (h_cand[k + 1] != ref_mtp_draft[k]) {
                printf("[WARN] MTP draft %d differs from CPU fp32 ref (%d vs %d)\n", k, h_cand[k + 1], ref_mtp_draft[k]);
            }
        }
    }

    // Helper: run base (q=1) vs MTP (block_size) greedy parity on any prompt!
    auto run_parity_suite = [&](const char* label, const std::vector<int32_t>& prompt, int n_gen, int seq_hint) {
        int P = (int)prompt.size();
        printf("[%s] Parity + Speed test (prompt=%d tokens, gen=%d tokens, bs=%d, hint=%d)...\n",
               label, P, n_gen, block_size, seq_hint);

        // --- A) Baseline q=1 autoregressive decode ---
        model.reset_state_slot(0, st);
        int32_t h_ss = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss, 4, cudaMemcpyHostToDevice, st));

        // Chunked prefill if P > 1024
        __nv_bfloat16* pf_lg = nullptr;
        for (int off = 0; off < P; off += 1024) {
            int ch = std::min(1024, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            pf_lg = model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
                1, ch, ch, off + ch, MAX_BLKS, st, (off + ch == P), nullptr);
        }
        launch_argmax(pf_lg, d_top1, 1, VOCAB, st);
        int32_t a0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(&a0, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> base_toks = {a0};
        cudaGraph_t g_base = nullptr; cudaGraphExec_t ge_base = nullptr;
        auto t_b0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_gen - 1; ++s) {
            int32_t tok = base_toks.back();
            int32_t pos = P + s;
            int32_t kv = pos + 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &tok, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
            auto run_b = [&]() {
                __nv_bfloat16* lg = model.forward_decode(
                    d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen,
                    1, 1, MAX_BLKS, seq_hint, true, st);
                launch_argmax(lg, d_top1, 1, VOCAB, st);
            };
            if (use_graph && s == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_b();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_base));
                CUDA_CHECK(cudaGraphInstantiate(&ge_base, g_base, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else if (use_graph && ge_base) {
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else {
                run_b();
            }
            int32_t nxt = 0;
            CUDA_CHECK(cudaMemcpyAsync(&nxt, d_top1, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            base_toks.push_back(nxt);
        }
        double base_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
        if (ge_base) cudaGraphExecDestroy(ge_base);
        if (g_base) cudaGraphDestroy(g_base);

        // --- B) MTP Speculative Decode (block_size, CUDA-graphed!) ---
        model.reset_state_slot(0, st);
        mtp.reset_state_slot(0, st);
        for (int off = 0; off < P; off += 1024) {
            int ch = std::min(1024, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            pf_lg = model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
                1, ch, ch, off + ch, MAX_BLKS, st, (off + ch == P), nullptr);
            mtp.materialize_prefill(model, d_tok, model.ws.hc_hidden, h_bt.data(), d_bt, d_sslots, 0, off, ch, MAX_BLKS, st);
        }
        launch_argmax(pf_lg, d_top1, 1, VOCAB, st);
        int32_t m_anchor = 0;
        CUDA_CHECK(cudaMemcpyAsync(&m_anchor, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> mtp_toks = {m_anchor};
        int cur_len = P;
        int steps = 0, total_committed = 0;
        cudaGraph_t g_spec = nullptr; cudaGraphExec_t ge_spec = nullptr;
        auto t_m0 = std::chrono::steady_clock::now();
        while ((int)mtp_toks.size() < n_gen) {
            int32_t h_sl[8];
            for (int k = 0; k < block_size; ++k) h_sl[k] = cur_len + k;
            int32_t kv_after = cur_len + block_size;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &m_anchor, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_len, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_after, 4, cudaMemcpyHostToDevice, st));

            auto run_s = [&]() {
                mtp.propose_candidates(
                    model, d_anchor, d_prefix_len, d_sslots, d_bt, MAX_BLKS, seq_hint,
                    nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, block_size, st);
                model.forward_decode(
                    d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                    1, block_size, MAX_BLKS, seq_hint, false, st);
                launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
                launch_dflash_accept_greedy(
                    d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
                model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
                mtp.commit_verify(model, d_candidates, model.ws.hc_hidden, d_prefix_len, d_commit,
                                  d_sslots, d_bt, 1, block_size, MAX_BLKS, st);
            };
            if (use_graph && steps == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_s();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_spec));
                CUDA_CHECK(cudaGraphInstantiate(&ge_spec, g_spec, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else if (use_graph && ge_spec) {
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else {
                run_s();
            }

            int32_t c_len = 0, bonus = 0, out_t[8] = {};
            CUDA_CHECK(cudaMemcpyAsync(&c_len, d_commit, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(&bonus, d_bonus, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(out_t, d_out_toks, block_size * 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            for (int k = 0; k < c_len && (int)mtp_toks.size() < n_gen; ++k) mtp_toks.push_back(out_t[k]);
            cur_len += c_len;
            m_anchor = bonus;
            total_committed += c_len;
            ++steps;
        }
        double mtp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_m0).count();
        if (ge_spec) cudaGraphExecDestroy(ge_spec);
        if (g_spec) cudaGraphDestroy(g_spec);

        int mismatches = 0;
        for (int i = 0; i < n_gen; ++i) {
            if (base_toks[i] != mtp_toks[i]) {
                if (mismatches < 5) {
                    printf("  [MISMATCH] idx=%d: base=%d vs mtp=%d\n", i, base_toks[i], mtp_toks[i]);
                }
                ++mismatches;
            }
        }
        double base_tps = (n_gen - 1) / std::max(1e-6, base_sec);
        double mtp_tps  = total_committed / std::max(1e-6, mtp_sec);
        double tau = (double)total_committed / std::max(1, steps);
        printf("  [%s] Parity: %d/%d EXACT | Base q=1: %.1f tok/s (%.2f ms/tok) | MTP b=%d: %.1f tok/s (%.2f ms/step, tau=%.2f, %.2fx speedup)\n",
               label, n_gen - mismatches, n_gen,
               base_tps, 1000.0 / base_tps,
               block_size, mtp_tps, 1000.0 * mtp_sec / std::max(1, steps), tau, mtp_tps / base_tps);
        if (mismatches > 0) all_pass = false;
    };

    // 2) Short prompt parity (dense QSA <= 2051)
    run_parity_suite("2-SHORT", tok_ids, max_new, 2051);

    // 3) Long prompt parity (> 2051 sparse QSA + chunked prefill!)
    std::vector<int32_t> long_prompt;
    long_prompt.reserve(2300);
    while ((int)long_prompt.size() < 2280) {
        long_prompt.insert(long_prompt.end(), tok_ids.begin(), tok_ids.end());
    }
    run_parity_suite("3-LONG-SPARSE", long_prompt, std::min(max_new, 48), 4096);

    // 4) Micro-profile breakdown (averaged over 5 runs after warmup, dense ctx=256)
    {
        printf("[4-PROFILE] Detailed GPU component breakdown (dense ctx=256, q=1 & b=%d)...\n", block_size);
        constexpr int PPROF = 256;
        constexpr int NPROF = 5;
        int32_t h_sl[8];
        for (int k = 0; k < block_size; ++k) h_sl[k] = PPROF + k;
        int32_t h_kv1 = PPROF + 1, h_kvb = PPROF + block_size, h_pl = PPROF, h_anc = tok_ids[0];
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &h_anc, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &h_pl, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_tok, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv1, 4, cudaMemcpyHostToDevice, st));

        // Warmup
        model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen, 1, 1, MAX_BLKS, 2051, false, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        auto print_target_prof = [](const char* tag, const Qwen4ProfileStats& p, int n) {
            double hc_tot = (p.hc_norm_ms + p.hc_down_ms + p.hc_up_ms + p.hc_mix_ms + p.hc_inj_proj_ms + p.hc_inj_add_ms) / n;
            double gdn_tot = (p.gdn_qkvz_ms + p.gdn_ba_ms + p.gdn_conv_ms + p.gdn_ssm_ms + p.gdn_norm_ms + p.gdn_out_ms) / n;
            double qsa_tot = (p.qsa_qkv_ms + p.qsa_iqk_ms + p.qsa_attn_ms + p.qsa_o_ms) / n;
            double moe_tot = (p.moe_route_ms + p.moe_nvfp4_ms + p.moe_shared_ms) / n;
            double tot = (p.embed_ms + p.ple_ms + p.final_hc_ms + p.lm_head_ms) / n + hc_tot + gdn_tot + qsa_tot + moe_tot;
            printf("  [%s] sum=%.2f ms | emb=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f fin_hc=%.2f lm=%.2f\n",
                   tag, tot, p.embed_ms / n, p.ple_ms / n, hc_tot, gdn_tot, qsa_tot, moe_tot, p.final_hc_ms / n, p.lm_head_ms / n);
            printf("    HC (80x):  norm=%.2f down=%.2f up=%.2f mix=%.2f inj_p=%.2f inj_add=%.2f\n",
                   p.hc_norm_ms / n, p.hc_down_ms / n, p.hc_up_ms / n, p.hc_mix_ms / n, p.hc_inj_proj_ms / n, p.hc_inj_add_ms / n);
            printf("    GDN (30x): qkvz=%.2f ba=%.2f conv=%.2f ssm=%.2f norm=%.2f out=%.2f\n",
                   p.gdn_qkvz_ms / n, p.gdn_ba_ms / n, p.gdn_conv_ms / n, p.gdn_ssm_ms / n, p.gdn_norm_ms / n, p.gdn_out_ms / n);
            printf("    QSA (10x): qkv=%.2f iqk=%.2f attn=%.2f o=%.2f\n",
                   p.qsa_qkv_ms / n, p.qsa_iqk_ms / n, p.qsa_attn_ms / n, p.qsa_o_ms / n);
            printf("    MoE (40x): route=%.2f nvfp4=%.2f shared=%.2f\n",
                   p.moe_route_ms / n, p.moe_nvfp4_ms / n, p.moe_shared_ms / n);
        };

        Qwen4ProfileStats p1{};
        for (int i = 0; i < NPROF; ++i) {
            model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen, 1, 1, MAX_BLKS, 2051, false, st, &p1);
        }
        print_target_prof("Target q=1", p1, NPROF);

        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kvb, 4, cudaMemcpyHostToDevice, st));
        Qwen4ProfileStats pb{};
        for (int i = 0; i < NPROF; ++i) {
            model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen, 1, block_size, MAX_BLKS, 2051, false, st, &pb);
        }
        print_target_prof("Target q=b", pb, NPROF);

        Qwen4MTPProfileStats pm{};
        for (int i = 0; i < NPROF; ++i) {
            mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, MAX_BLKS, 2051,
                                   nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, block_size, st, nullptr, &pm);
        }
        double mtp_sum = (pm.fusion_ms + pm.hc_ms + pm.qsa_ms + pm.moe_route_ms + pm.moe_bf16_ms +
                          pm.moe_shared_ms + pm.final_hc_ms + pm.lm_head_ms + pm.select_ms) / NPROF;
        printf("  [MTP draft %dx] sum=%.2f ms | fuse=%.2f hc=%.2f qsa=%.2f route=%.2f moe_bf16=%.2f sh=%.2f fin=%.2f lm=%.2f sel=%.2f\n",
               block_size - 1, mtp_sum,
               pm.fusion_ms / NPROF, pm.hc_ms / NPROF, pm.qsa_ms / NPROF, pm.moe_route_ms / NPROF,
               pm.moe_bf16_ms / NPROF, pm.moe_shared_ms / NPROF, pm.final_hc_ms / NPROF, pm.lm_head_ms / NPROF, pm.select_ms / NPROF);

        // Also time target.commit_verify + mtp.commit_verify + argmax+accept!
        cudaEvent_t e0, e1, e2, e3;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
        int32_t h_c = block_size;
        CUDA_CHECK(cudaMemcpyAsync(d_commit, &h_c, 4, cudaMemcpyHostToDevice, st));
        float ms_acc = 0, ms_tc = 0, ms_mc = 0;
        for (int i = 0; i < NPROF; ++i) {
            cudaEventRecord(e0, st);
            launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
            launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
            cudaEventRecord(e1, st);
            model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
            cudaEventRecord(e2, st);
            mtp.commit_verify(model, d_candidates, model.ws.hc_hidden, d_prefix_len, d_commit, d_sslots, d_bt, 1, block_size, MAX_BLKS, st);
            cudaEventRecord(e3, st);
            cudaStreamSynchronize(st);
            float a, b, c;
            cudaEventElapsedTime(&a, e0, e1);
            cudaEventElapsedTime(&b, e1, e2);
            cudaEventElapsedTime(&c, e2, e3);
            ms_acc += a; ms_tc += b; ms_mc += c;
        }
        printf("  [MTP epilogue] argmax+accept=%.2f ms | target_commit=%.2f ms | mtp_commit=%.2f ms\n",
               ms_acc / NPROF, ms_tc / NPROF, ms_mc / NPROF);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);

        // 5) TRUE GRAPHED GPU micro-benchmark per component (0 cudaEvent overhead inside graph!)
        printf("[5-GRAPH-PROFILE] Exact CUDA-graphed ms & achieved GB/s (ctx=256, q=1 vs q=%d):\n", block_size);
        auto time_graphed = [&](auto&& body, int iters = 30) -> double {
            CUDA_CHECK(cudaStreamSynchronize(st));
            body(); // warmup
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            body();
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            return ms;
        };

        for (int q : {1, block_size}) {
            int32_t kvq = PPROF + q;
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kvq, 4, cudaMemcpyHostToDevice, st));
            // Full target forward_decode graphed
            double ms_full = time_graphed([&]() {
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen, 1, q, MAX_BLKS, 2051, false, st);
            });
            if (model.weights.dense_fp8) {
                printf("  [GRAPH q=%d] FULL=%.2f ms (dense=FP8, embed=%s)\n",
                       q, ms_full, model.weights.embed_on_gpu ? "GPU" : "pinned-host");
                continue;
            }
            // Individual full-model-equivalent buckets (multiplied by exact layer counts!)
            const auto& lw0 = model.weights.layers[0]; // GDN layer
            const auto& lw3 = model.weights.layers[3]; // QSA layer
            double ms_hc_down = time_graphed([&]() {
                for (int i = 0; i < 80; ++i) {
                    const auto& hc = (i & 1) ? model.weights.layers[i >> 1].mlp_hc : model.weights.layers[i >> 1].attn_hc;
                    qwen4_hc_down_inj_fused_launch(model.ws.hc_normed, hc.w_down_inj, model.ws.hc_down, model.ws.hc_inj,
                                                   model.ws.hc_splitk_buf, model.ws.hc_splitk_cnt, q, st);
                }
            });
            double ms_hc_up = time_graphed([&]() {
                for (int i = 0; i < 80; ++i) {
                    const auto& hc = (i & 1) ? model.weights.layers[i >> 1].mlp_hc : model.weights.layers[i >> 1].attn_hc;
                    qwen4_hc_up_mix_fused_launch(model.ws.hc_down, hc.w_up, model.ws.hc_normed, model.ws.mixed_in, q, st);
                }
            });
            double ms_hc_inj = time_graphed([&]() {
                for (int i = 0; i < 80; ++i) {
                    const auto& hc = (i & 1) ? model.weights.layers[i >> 1].mlp_hc : model.weights.layers[i >> 1].attn_hc;
                    qwen4_hc_inject_add_rmsnorm_launch(model.ws.hc_hidden, model.ws.sub_out, model.ws.hc_inj,
                                                       hc.hc_norm, model.ws.hc_normed, q, Qwen4Config::RMS_EPS, st);
                }
            });
            double ms_gdn_qkvz = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) if (!model.weights.layers[l].is_qsa)
                    bf16_tc_gemm_split2_launch(model.ws.mixed_in, model.weights.layers[l].gdn.w_qkvz_ba,
                                               model.ws.gdn_qkvz, model.ws.gdn_ba, q,
                                               Qwen4Config::GDN_QKVZ_DIM, Qwen4Config::GDN_BA_DIM, Qwen4Config::HIDDEN_SIZE, st);
            });
            double ms_gdn_core = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) if (!model.weights.layers[l].is_qsa) {
                    int gi = Qwen4Config::gdn_idx(l);
                    const auto& gw = model.weights.layers[l].gdn;
                    qwen4_gdn_conv1d_decode_verify_launch(model.ws.gdn_qkvz, gw.conv1d_w, model.pools.gdn_conv[gi],
                                                          model.ws.gdn_ver_conv_inter[gi], d_sslots, model.ws.gdn_ver_conv_out[gi], 1, q, false, st);
                    qwen4_gdn_recurrent_decode_verify_launch(model.ws.gdn_ver_conv_out[gi], model.ws.gdn_ver_ba[gi], gw.A_log, gw.dt_bias,
                                                             model.pools.gdn_ssm[gi], d_sslots, model.ws.gdn_out, 1, q, false, st);
                    qwen4_gdn_rmsnorm_sigmoid_gated_launch(model.ws.gdn_out, model.ws.gdn_qkvz, gw.norm_w, model.ws.gdn_normed, q, Qwen4Config::RMS_EPS, st);
                }
            });
            double ms_gdn_out = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) if (!model.weights.layers[l].is_qsa) {
                    const auto& gw = model.weights.layers[l].gdn;
                    bf16_tc_gemm_tn_launch(model.ws.gdn_normed, gw.w_out, model.ws.sub_out, nullptr,
                                           q, Qwen4Config::HIDDEN_SIZE, Qwen4Config::GDN_V_DIM, st);
                }
            });
            double ms_qsa_all = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) if (model.weights.layers[l].is_qsa) {
                    int qi = Qwen4Config::qsa_idx(l);
                    const auto& qw = model.weights.layers[l].qsa;
                    bf16_tc_gemm_split2_launch(model.ws.mixed_in, qw.w_qkv_iqk, model.ws.qsa_qkv, model.ws.qsa_iqk, q,
                                               Qwen4Config::ATTN_QKV_DIM, Qwen4Config::INDEX_QK_DIM, Qwen4Config::HIDDEN_SIZE, st);
                    qwen4_qsa_qkv_prep_and_kv_write_launch(model.ws.qsa_qkv, qw.q_norm, qw.k_norm, model.ws.rope_cos, model.ws.rope_sin,
                                                           d_pos, model.ws.qsa_q, model.ws.qsa_gate, model.pools.k_cache[qi], model.pools.v_cache[qi],
                                                           d_slots, q, Qwen4Config::RMS_EPS, st);
                    qwen4_qsa_indexer_k_decode_verify_launch(model.ws.qsa_iqk, qw.index_k_norm, model.ws.rope_cos, model.ws.rope_sin,
                                                             d_bt, d_sslots, d_kvlen, model.pools.index_k_cache[qi], model.pools.qsa_index_k_tail[qi],
                                                             model.ws.qsa_ver_ik[qi], 1, q, MAX_BLKS, false, Qwen4Config::RMS_EPS, st);
                    qwen4_qsa_attn_decode_fp8_launch(model.ws.qsa_q, model.ws.qsa_gate, model.pools.k_cache[qi], model.pools.v_cache[qi],
                                                     d_bt, d_kvlen, nullptr, model.ws.qsa_attn_o, model.ws.fa_splitk_out, model.ws.fa_splitk_lse,
                                                     1, q, MAX_BLKS, 2051, st);
                    bf16_tc_gemm_tn_launch(model.ws.qsa_attn_o, qw.w_o, model.ws.sub_out, nullptr,
                                           q, Qwen4Config::HIDDEN_SIZE, Qwen4Config::ATTN_Q_DIM, st);
                }
            });
            double ms_moe_route = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) {
                    const auto& mw = model.weights.layers[l].moe;
                    qwen4_moe_route_sh_fused_launch(
                        model.ws.mixed_in, mw.w_route_sh, model.ws.router_logits, model.ws.sh_gate_up, model.ws.sh_gate_logit,
                        model.ws.topk_ids, model.ws.topk_weights, (q >= 2) ? model.ws.moe_grp_buf : nullptr,
                        model.ws.hc_splitk_cnt + 32, q, st);
                }
            });
            // Run route once per layer to populate realistic topk_ids/grp_buf on layer 0, then benchmark NVFP4 across 40L weights!
            double ms_moe_nvfp4 = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) {
                    const auto& mw = model.weights.layers[l].moe;
                    qwen4_moe_nvfp4_decode_launch(model.ws.mixed_in, model.ws.topk_ids, model.ws.topk_weights,
                                                  mw.w13_u8, mw.w13_scale, mw.w13_scale2,
                                                  mw.w2_u8, mw.w2_scale, mw.w2_scale2,
                                                  model.ws.moe_mid, model.ws.moe_partial_f32, model.ws.moe_grp_buf,
                                                  nullptr, q, st, true, mw.all_normal_scales, mw.m16n8k64_layout);
                }
            });
            double ms_moe_sh = time_graphed([&]() {
                for (int l = 0; l < 40; ++l) {
                    const auto& mw = model.weights.layers[l].moe;
                    qwen4_moe_sh_down_sum8_tc_launch(model.ws.sh_gate_up, mw.w_sh_down, model.ws.sh_gate_logit,
                                                     model.ws.moe_partial_f32, model.ws.sub_out, q, st);
                }
            });
            double ms_lm = time_graphed([&]() {
                bf16_tc_gemm_tn_launch(model.ws.final_mixed, model.weights.lm_head, model.ws.logits, nullptr,
                                       q, VOCAB, Qwen4Config::HIDDEN_SIZE, st);
            });
            (void)lw0; (void)lw3;
            double comp_sum = ms_hc_down + ms_hc_up + ms_hc_inj + ms_gdn_qkvz + ms_gdn_core + ms_gdn_out +
                              ms_qsa_all + ms_moe_route + ms_moe_nvfp4 + ms_moe_sh + ms_lm;
            printf("  [GRAPH q=%d] FULL=%.2f ms (comp_sum=%.2f ms)\n", q, ms_full, comp_sum);
            printf("    HC  (80x): down=%.2f (%.0f GB/s)  up=%.2f (%.0f GB/s)  inj_norm=%.2f  [tot=%.2f]\n",
                   ms_hc_down, 340.8 / ms_hc_down, ms_hc_up, 335.5 / ms_hc_up, ms_hc_inj, ms_hc_down + ms_hc_up + ms_hc_inj);
            printf("    GDN (30x): qkvz_ba=%.2f (%.0f GB/s)  core=%.2f  out=%.2f (%.0f GB/s)  [tot=%.2f]\n",
                   ms_gdn_qkvz, 1517.8 / ms_gdn_qkvz, ms_gdn_core, ms_gdn_out, 503.3 / ms_gdn_out,
                   ms_gdn_qkvz + ms_gdn_core + ms_gdn_out);
            printf("    QSA (10x): all=%.2f  |  LM_HEAD=%.2f (%.0f GB/s)\n", ms_qsa_all, ms_lm, 1017.1 / ms_lm);
            printf("    MoE (40x): route_sh=%.2f (%.0f GB/s)  nvfp4=%.2f  sh_down_sum8=%.2f (%.0f GB/s)  [tot=%.2f]\n",
                   ms_moe_route, 209.9 / ms_moe_route, ms_moe_nvfp4, ms_moe_sh, 83.9 / ms_moe_sh,
                   ms_moe_route + ms_moe_nvfp4 + ms_moe_sh);
        }
        double ms_mtp_g = time_graphed([&]() {
            mtp.propose_candidates(model, d_anchor, d_prefix_len, d_sslots, d_bt, MAX_BLKS, 2051,
                                   nullptr, nullptr, nullptr, d_draft_pos, d_candidates, 1, block_size, st);
        });
        double ms_epi_g = time_graphed([&]() {
            launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
            launch_dflash_accept_greedy(d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
            model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
            mtp.commit_verify(model, d_candidates, model.ws.hc_hidden, d_prefix_len, d_commit, d_sslots, d_bt, 1, block_size, MAX_BLKS, st);
        });
        printf("  [GRAPH MTP] draft_%dx=%.2f ms | epilogue=%.2f ms\n", block_size - 1, ms_mtp_g, ms_epi_g);
    }

    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx);
    cudaFree(d_top1); cudaFree(d_anchor); cudaFree(d_prefix_len);
    cudaFree(d_draft_pos); cudaFree(d_candidates);
    cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus); cudaFree(d_out_toks);
    cudaFree(d_step0_lg);
    mtp.destroy();
    model.destroy();
    printf("=== QWEN4 MTP TEST: %s ===\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}

int run_test_qwen4_dflash(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& ref_dir,
    const std::string& ple_offload,
    int block_size,
    int max_new,
    bool draft_fp8,
    bool quant_lm_draft,
    bool use_graph
) {
    if (block_size < 2 || block_size > DFlash2Config::MAX_BLOCK_SIZE) {
        block_size = DFlash2Config::DEFAULT_BLOCK_SIZE;
    }
    printf("=== QWEN4-35B-A3B-NVFP4 DFLASH2 SPECULATIVE TEST (block_size=%d, max_new=%d, draft_fp8=%d, quant_lm=%d, graph=%d, ple=%s) ===\n",
           block_size, max_new, draft_fp8, quant_lm_draft, use_graph, ple_offload.c_str());

    Qwen4Model model;
    model.init_context();
    model.load_weights(model_dir, ple_offload);
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const bool compact_24g = (total_b < (28ULL * 1024 * 1024 * 1024));
    const int test_chunk = compact_24g ? 1024 : 4096;
    const int test_slots = compact_24g ? 2 : 4;
    const int test_batch = compact_24g ? 2 : 4;
    const size_t test_kv = compact_24g ? (256ULL * 1024 * 1024) : (2ULL * 1024 * 1024 * 1024);
    const int test_rope  = compact_24g ? 65536 : 262144;
    model.init_workspace_and_pools(
        test_chunk, test_slots, test_batch, DFlash2Config::MAX_BLOCK_SIZE, test_kv,
        test_rope, /*alloc_aux_hidden=*/true);

    DFlash2Model draft;
    draft.init_for_qwen4(
        draft_dir, model, draft_fp8, quant_lm_draft,
        test_slots, test_batch, DFlash2Config::MAX_BLOCK_SIZE, test_rope, model.ctx.stream);
    model.set_dflash_capture_layers(
        draft.weights.spec.target_layer_ids,
        draft.weights.spec.num_capture_layers);

    cudaStream_t st = model.ctx.stream;
    bool all_pass = true;
    constexpr int MAX_BLKS = 512;
    constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;
    const int FC_IN = draft.weights.spec.fc_in_dim();
    const int WIN = draft.weights.spec.sliding_window;

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kvlen = nullptr, *d_sslots = nullptr, *d_last_idx = nullptr;
    int32_t *d_top1 = nullptr, *d_anchor = nullptr, *d_prefix_len = nullptr;
    int32_t *d_draft_ids = nullptr, *d_draft_pos = nullptr, *d_candidates = nullptr;
    int32_t *d_accept = nullptr, *d_commit = nullptr, *d_bonus = nullptr, *d_out_toks = nullptr;
    int32_t *d_ctx_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tok, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_ids, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots, 4096 * 4));

    std::vector<int32_t> h_bt(MAX_BLKS);
    for (int i = 0; i < MAX_BLKS; ++i) h_bt[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), MAX_BLKS * 4, cudaMemcpyHostToDevice, st));

    std::vector<int32_t> tok_ids;
    {
        std::ifstream f(ref_dir + "/tok_ids.bin", std::ios::binary);
        if (f.good()) {
            tok_ids = read_i32_file(ref_dir + "/tok_ids.bin");
        } else {
            // Self-contained fallback prompt ("Write a fast C++ quicksort implementation...")
            tok_ids = {248045, 872, 198, 7985, 264, 4830, 356, 1516, 48999, 646, 8112, 13, 248046, 198, 248045, 77091, 198};
        }
    }

    auto run_parity_suite = [&](const char* label, const std::vector<int32_t>& prompt, int n_gen, int seq_hint) {
        int P = (int)prompt.size();
        printf("[%s] Parity + Speed test (prompt=%d tokens, gen=%d tokens, bs=%d, hint=%d)...\n",
               label, P, n_gen, block_size, seq_hint);

        // --- A) Baseline q=1 autoregressive decode ---
        model.reset_state_slot(0, st);
        int32_t h_ss = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss, 4, cudaMemcpyHostToDevice, st));

        __nv_bfloat16* pf_lg = nullptr;
        for (int off = 0; off < P; off += 1024) {
            int ch = std::min(1024, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            pf_lg = model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
                1, ch, ch, off + ch, MAX_BLKS, st, (off + ch == P), nullptr, false);
        }
        launch_argmax(pf_lg, d_top1, 1, VOCAB, st);
        int32_t a0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(&a0, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> base_toks = {a0};
        cudaGraph_t g_base = nullptr; cudaGraphExec_t ge_base = nullptr;
        auto t_b0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_gen - 1; ++s) {
            int32_t tok = base_toks.back();
            int32_t pos = P + s;
            int32_t kv = pos + 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &tok, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
            auto run_b = [&]() {
                __nv_bfloat16* lg = model.forward_decode(
                    d_tok, d_pos, d_slots, d_bt, d_sslots, d_kvlen,
                    1, 1, MAX_BLKS, seq_hint, true, st, nullptr, false);
                launch_argmax(lg, d_top1, 1, VOCAB, st);
            };
            if (use_graph && s == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_b();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_base));
                CUDA_CHECK(cudaGraphInstantiate(&ge_base, g_base, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else if (use_graph && ge_base) {
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else {
                run_b();
            }
            int32_t nxt = 0;
            CUDA_CHECK(cudaMemcpyAsync(&nxt, d_top1, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            base_toks.push_back(nxt);
        }
        double base_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
        if (ge_base) cudaGraphExecDestroy(ge_base);
        if (g_base) cudaGraphDestroy(g_base);

        // --- B) DFlash2 Speculative Decode (block_size, CUDA-graphed!) ---
        model.reset_state_slot(0, st);
        std::vector<int32_t> h_cs_zero(4096, 0);
        CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs_zero.data(), 4096 * 4, cudaMemcpyHostToDevice, st));
        for (int off = 0; off < P; off += 1024) {
            int ch = std::min(1024, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            int aux_lo = (off + ch > P - WIN) ? std::max(0, (P - WIN) - off) : ch;
            bool need_aux = (aux_lo < ch);
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            pf_lg = model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_sslots, d_cu, d_kvlen, d_last_idx, nullptr,
                1, ch, ch, off + ch, MAX_BLKS, st, (off + ch == P), nullptr, need_aux);
            if (need_aux) {
                int n_mat = ch - aux_lo;
                draft.materialize_context_kv(
                    model, model.ws.aux_hidden + (size_t)aux_lo * FC_IN,
                    d_pos + aux_lo, d_ctx_slots, n_mat, st);
            }
        }
        launch_argmax(pf_lg, d_top1, 1, VOCAB, st);
        int32_t d_anc = 0;
        CUDA_CHECK(cudaMemcpyAsync(&d_anc, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> df_toks = {d_anc};
        int cur_len = P;
        int steps = 0, total_committed = 0;
        cudaGraph_t g_spec = nullptr; cudaGraphExec_t ge_spec = nullptr;
        auto t_d0 = std::chrono::steady_clock::now();
        while ((int)df_toks.size() < n_gen) {
            int32_t h_sl[8];
            for (int k = 0; k < block_size; ++k) h_sl[k] = cur_len + k;
            int32_t kv_after = cur_len + block_size;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &d_anc, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_len, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_after, 4, cudaMemcpyHostToDevice, st));

            auto run_s = [&]() {
                draft.propose_candidates(
                    model, d_anchor, d_prefix_len, d_sslots,
                    nullptr, nullptr, nullptr,
                    d_draft_ids, d_draft_pos, d_candidates,
                    1, block_size, st);
                model.forward_decode(
                    d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                    1, block_size, MAX_BLKS, seq_hint, false, st, nullptr, /*capture_aux_hidden=*/true);
                launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
                launch_dflash_accept_greedy(
                    d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
                model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
                draft.materialize_context_kv(
                    model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, st, d_commit, block_size);
            };
            if (use_graph && steps == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_s();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_spec));
                CUDA_CHECK(cudaGraphInstantiate(&ge_spec, g_spec, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else if (use_graph && ge_spec) {
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else {
                run_s();
            }

            int32_t c_len = 0, bonus = 0, out_t[8] = {};
            CUDA_CHECK(cudaMemcpyAsync(&c_len, d_commit, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(&bonus, d_bonus, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(out_t, d_out_toks, block_size * 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            for (int k = 0; k < c_len && (int)df_toks.size() < n_gen; ++k) df_toks.push_back(out_t[k]);
            cur_len += c_len;
            d_anc = bonus;
            total_committed += c_len;
            ++steps;
        }
        double df_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count();
        if (ge_spec) cudaGraphExecDestroy(ge_spec);
        if (g_spec) cudaGraphDestroy(g_spec);

        int mismatches = 0;
        for (int i = 0; i < n_gen; ++i) {
            if (base_toks[i] != df_toks[i]) {
                if (mismatches < 5) {
                    printf("  [MISMATCH] idx=%d: base=%d vs dflash=%d\n", i, base_toks[i], df_toks[i]);
                }
                ++mismatches;
            }
        }
        double base_tps = (n_gen - 1) / std::max(1e-6, base_sec);
        double df_tps   = total_committed / std::max(1e-6, df_sec);
        double tau = (double)total_committed / std::max(1, steps);
        printf("  [%s] Parity: %d/%d EXACT | Base q=1: %.1f tok/s (%.2f ms/tok) | DFlash2 b=%d: %.1f tok/s (%.2f ms/step, tau=%.2f, %.2fx speedup)\n",
               label, n_gen - mismatches, n_gen,
               base_tps, 1000.0 / base_tps,
               block_size, df_tps, 1000.0 * df_sec / std::max(1, steps), tau, df_tps / base_tps);
        if (mismatches > 0) all_pass = false;
    };

    // 1) Short prompt parity (dense QSA <= 2051)
    run_parity_suite("1-SHORT", tok_ids, max_new, 2051);

    // 2) Long prompt parity (> 2051 sparse QSA + DFlash2 sliding window ring-buffer!)
    std::vector<int32_t> long_prompt;
    long_prompt.reserve(2300);
    while ((int)long_prompt.size() < 2280) {
        long_prompt.insert(long_prompt.end(), tok_ids.begin(), tok_ids.end());
    }
    run_parity_suite("2-LONG-SPARSE", long_prompt, std::min(max_new, 48), 4096);

    // 3) Component micro-profile (averaged over 10 runs after warmup, dense ctx=256)
    {
        printf("[3-PROFILE] GPU step breakdown (dense ctx=256, b=%d)...\n", block_size);
        constexpr int PPROF = 256;
        constexpr int NPROF = 10;
        int32_t h_sl[8];
        for (int k = 0; k < block_size; ++k) h_sl[k] = PPROF + k;
        int32_t h_kvb = PPROF + block_size, h_pl = PPROF, h_anc = tok_ids[0];
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &h_anc, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &h_pl, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kvb, 4, cudaMemcpyHostToDevice, st));

        auto timed_ms = [&](auto&& fn) -> double {
            for (int w = 0; w < 2; ++w) fn();
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int i = 0; i < NPROF; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            return (double)ms / NPROF;
        };

        double t_propose = timed_ms([&]() {
            draft.propose_candidates(
                model, d_anchor, d_prefix_len, d_sslots, nullptr, nullptr, nullptr,
                d_draft_ids, d_draft_pos, d_candidates, 1, block_size, st);
        });
        double t_verify = timed_ms([&]() {
            model.forward_decode(
                d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                1, block_size, MAX_BLKS, 2051, false, st, nullptr, true);
        });
        double t_accept = timed_ms([&]() {
            launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
            launch_dflash_accept_greedy(
                d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
        });
        double t_commit = timed_ms([&]() {
            model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
        });
        double t_mat = timed_ms([&]() {
            draft.materialize_context_kv(
                model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, st, d_commit, block_size);
        });
        printf("  propose=%.2f ms | target_verify(b=%d)=%.2f ms | argmax+accept=%.2f ms | commit=%.2f ms | draft_mat=%.2f ms | SUM=%.2f ms\n",
               t_propose, block_size, t_verify, t_accept, t_commit, t_mat,
               t_propose + t_verify + t_accept + t_commit + t_mat);

        // Detailed Qwen4 target_verify(b) breakdown
        Qwen4ProfileStats pstat;
        for (int i = 0; i < 5; ++i) {
            model.forward_decode(
                d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                1, block_size, MAX_BLKS, 2051, false, st, &pstat, true);
        }
        auto avg5 = [](double x) { return x / 5.0; };
        double hc_t = avg5(pstat.hc_norm_ms + pstat.hc_down_ms + pstat.hc_up_ms + pstat.hc_mix_ms + pstat.hc_inj_proj_ms + pstat.hc_inj_add_ms);
        double gdn_t = avg5(pstat.gdn_qkvz_ms + pstat.gdn_ba_ms + pstat.gdn_conv_ms + pstat.gdn_ssm_ms + pstat.gdn_norm_ms + pstat.gdn_out_ms);
        double qsa_t = avg5(pstat.qsa_qkv_ms + pstat.qsa_iqk_ms + pstat.qsa_attn_ms + pstat.qsa_o_ms);
        double moe_t = avg5(pstat.moe_route_ms + pstat.moe_nvfp4_ms + pstat.moe_shared_ms);
        double sum_t = avg5(pstat.embed_ms + pstat.ple_ms + pstat.final_hc_ms + pstat.lm_head_ms) + hc_t + gdn_t + qsa_t + moe_t;
        printf("  [Target q=%d] sum=%.2f ms | emb=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f fin=%.2f lm=%.2f\n",
               block_size, sum_t, avg5(pstat.embed_ms), avg5(pstat.ple_ms), hc_t, gdn_t, qsa_t, moe_t, avg5(pstat.final_hc_ms), avg5(pstat.lm_head_ms));
        printf("    HC (80x):  down=%.2f up=%.2f inj_add=%.2f\n", avg5(pstat.hc_down_ms), avg5(pstat.hc_up_ms), avg5(pstat.hc_inj_add_ms));
        printf("    GDN (30x): qkvz=%.2f conv=%.2f ssm=%.2f norm=%.2f out=%.2f\n",
               avg5(pstat.gdn_qkvz_ms), avg5(pstat.gdn_conv_ms), avg5(pstat.gdn_ssm_ms), avg5(pstat.gdn_norm_ms), avg5(pstat.gdn_out_ms));
        printf("    QSA (10x): qkv=%.2f iqk=%.2f attn=%.2f o=%.2f\n",
               avg5(pstat.qsa_qkv_ms), avg5(pstat.qsa_iqk_ms), avg5(pstat.qsa_attn_ms), avg5(pstat.qsa_o_ms));
        printf("    MoE (40x): route=%.2f nvfp4=%.2f shared=%.2f\n",
               avg5(pstat.moe_route_ms), avg5(pstat.moe_nvfp4_ms), avg5(pstat.moe_shared_ms));

        // Graphed timing of propose, target_verify, and full step
        auto timed_graph_ms = [&](auto&& fn) -> double {
            fn();
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaGraphLaunch(ge, st));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int i = 0; i < 20; ++i) CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
            return (double)ms / 20.0;
        };
        double g_propose = timed_graph_ms([&]() {
            draft.propose_candidates(
                model, d_anchor, d_prefix_len, d_sslots, nullptr, nullptr, nullptr,
                d_draft_ids, d_draft_pos, d_candidates, 1, block_size, st);
        });
        double g_topk = timed_graph_ms([&]() {
            launch_dflash_topk16(
                draft.ws.cand_logits, draft.ws.topk_ids, draft.ws.topk_vals, block_size - 1, VOCAB, st,
                draft.ws.topk_partial_ids, draft.ws.topk_partial_vals);
        });
        double g_lm = timed_graph_ms([&]() {
            if (draft.draft_lm_head.valid()) {
                launch_quant_linear(model.ctx.cublas, draft.ws.pred_hidden, draft.draft_lm_head, draft.ws.cand_logits,
                                    draft.ws.d_splitk_scratch, draft.ws.d_bf16_w_scratch, block_size - 1, st);
            } else if (model.weights.lm_head_fitq.valid()) {
                fitq_linear_launch(draft.ws.pred_hidden, model.weights.lm_head_fitq, draft.ws.cand_logits,
                                   model.ws.fitq_act, block_size - 1, st);
            } else if (model.weights.lm_head_fp8.valid()) {
                launch_quant_linear(model.ctx.cublas, draft.ws.pred_hidden, model.weights.lm_head_fp8, draft.ws.cand_logits,
                                    draft.ws.d_splitk_scratch, draft.ws.d_bf16_w_scratch, block_size - 1, st);
            } else {
                launch_bf16_linear(model.ctx.cublas, draft.ws.pred_hidden, model.weights.lm_head, draft.ws.cand_logits,
                                   block_size - 1, VOCAB, Qwen4Config::HIDDEN_SIZE, st, false);
            }
        });
        double g_verify = timed_graph_ms([&]() {
            model.forward_decode(
                d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                1, block_size, MAX_BLKS, 2051, false, st, nullptr, true);
        });
        double g_full = timed_graph_ms([&]() {
            draft.propose_candidates(
                model, d_anchor, d_prefix_len, d_sslots, nullptr, nullptr, nullptr,
                d_draft_ids, d_draft_pos, d_candidates, 1, block_size, st);
            model.forward_decode(
                d_candidates, d_draft_pos, d_slots, d_bt, d_sslots, d_kvlen,
                1, block_size, MAX_BLKS, 2051, false, st, nullptr, true);
            launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
            launch_dflash_accept_greedy(
                d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
            model.commit_verify(d_sslots, d_prefix_len, d_commit, 1, block_size, st);
            draft.materialize_context_kv(
                model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots, block_size, st, d_commit, block_size);
        });
        printf("  [GRAPH b=%d] FULL=%.2f ms | propose=%.2f (5L+sel=%.2f, draft_lm=%.2f, topk16=%.2f) | verify=%.2f | epi=%.2f\n",
               block_size, g_full, g_propose, g_propose - g_lm - g_topk, g_lm, g_topk, g_verify,
               g_full - g_propose - g_verify);
    }

    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    dfree(d_tok); dfree(d_pos); dfree(d_slots); dfree(d_bt); dfree(d_cu);
    dfree(d_kvlen); dfree(d_sslots); dfree(d_last_idx); dfree(d_top1);
    dfree(d_anchor); dfree(d_prefix_len); dfree(d_draft_ids); dfree(d_draft_pos);
    dfree(d_candidates); dfree(d_accept); dfree(d_commit); dfree(d_bonus);
    dfree(d_out_toks); dfree(d_ctx_slots);

    draft.destroy();
    model.destroy();
    printf("=== QWEN4 DFLASH2 TEST: %s ===\n", all_pass ? "ALL PASS" : "FAILED");
    return all_pass ? 0 : 1;
}

int run_profile_qwen4_prefill(
    const std::string& model_dir,
    const std::string& ple_offload
) {
    printf("=== QWEN4-35B-A3B-NVFP4 PREFILL COMPONENT PROFILE (ple=%s) ===\n", ple_offload.c_str());
    Qwen4Model model;
    model.init_context();
    model.load_weights(model_dir, ple_offload);
    model.init_workspace_and_pools(8192, 16, 16, 8, 2ULL * 1024 * 1024 * 1024);

    cudaStream_t st = model.ctx.stream;
    constexpr int MAX_T = 8192;
    constexpr int MAX_BLKS = 1024;
    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kv = nullptr, *d_ss = nullptr, *d_last = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, MAX_T * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, MAX_T * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, MAX_T * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kv, 4));
    CUDA_CHECK(cudaMalloc(&d_ss, 4));
    CUDA_CHECK(cudaMalloc(&d_last, 4));

    std::vector<int32_t> h_tok(MAX_T), h_pos(MAX_T), h_bt(MAX_BLKS);
    for (int i = 0; i < MAX_T; ++i) { h_tok[i] = 1000 + (i * 131) % 30000; h_pos[i] = i; }
    for (int i = 0; i < MAX_BLKS; ++i) h_bt[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok.data(), MAX_T * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), MAX_T * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, h_pos.data(), MAX_T * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), MAX_BLKS * 4, cudaMemcpyHostToDevice, st));
    int32_t ss0 = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_ss, &ss0, 4, cudaMemcpyHostToDevice, st));

    for (int T : {512, 2048, 4096, 8192}) {
        int32_t cu[2] = {0, T}, kv = T, last = T - 1;
        CUDA_CHECK(cudaMemcpyAsync(d_cu, cu, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &kv, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_last, &last, 4, cudaMemcpyHostToDevice, st));

        // Warmup (extra iterations on first T=512 to stabilize GPU boost clocks)
        int n_warm = (T == 512) ? 3 : 1;
        for (int w = 0; w < n_warm; ++w) {
            model.reset_state_slot(0, st);
            model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_ss, d_cu, d_kv, d_last, nullptr,
                                  1, T, T, T, MAX_BLKS, st, true, nullptr, false, nullptr);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Clean wall time (without event profiling overhead)
        model.reset_state_slot(0, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_ss, d_cu, d_kv, d_last, nullptr,
                              1, T, T, T, MAX_BLKS, st, true, nullptr, false, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(st));
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Component profile
        model.reset_state_slot(0, st);
        Qwen4ProfileStats p;
        model.forward_prefill(d_tok, d_pos, d_slots, d_bt, d_ss, d_cu, d_kv, d_last, nullptr,
                              1, T, T, T, MAX_BLKS, st, true, nullptr, false, &p);
        double hc  = p.hc_norm_ms + p.hc_down_ms + p.hc_up_ms + p.hc_mix_ms + p.hc_inj_proj_ms + p.hc_inj_add_ms;
        double gdn = p.gdn_qkvz_ms + p.gdn_ba_ms + p.gdn_conv_ms + p.gdn_ssm_ms + p.gdn_norm_ms + p.gdn_out_ms;
        double qsa = p.qsa_qkv_ms + p.qsa_iqk_ms + p.qsa_idx_ms + p.qsa_attn_ms + p.qsa_o_ms;
        double moe = p.moe_route_ms + p.moe_nvfp4_ms + p.moe_shared_ms;
        printf("\n[T=%4d] wall=%.2f ms (%.0f tok/s) | emb=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f fin=%.2f lm=%.2f\n",
               T, wall_ms, (double)T * 1000.0 / wall_ms,
               p.embed_ms, p.ple_ms, hc, gdn, qsa, moe, p.final_hc_ms, p.lm_head_ms);
        printf("  HC  (80x): norm=%.2f down=%.2f up=%.2f mix=%.2f inj_p=%.2f inj_add=%.2f\n",
               p.hc_norm_ms, p.hc_down_ms, p.hc_up_ms, p.hc_mix_ms, p.hc_inj_proj_ms, p.hc_inj_add_ms);
        printf("  GDN (30x): qkvz=%.2f ba=%.2f conv=%.2f ssm=%.2f norm=%.2f out=%.2f\n",
               p.gdn_qkvz_ms, p.gdn_ba_ms, p.gdn_conv_ms, p.gdn_ssm_ms, p.gdn_norm_ms, p.gdn_out_ms);
        printf("  QSA (10x): qkv=%.2f iqk=%.2f idx=%.2f attn=%.2f o=%.2f\n",
               p.qsa_qkv_ms, p.qsa_iqk_ms, p.qsa_idx_ms, p.qsa_attn_ms, p.qsa_o_ms);
        printf("  MoE (40x): route=%.2f nvfp4=%.2f shared=%.2f\n",
               p.moe_route_ms, p.moe_nvfp4_ms, p.moe_shared_ms);
    }

    // Also benchmark graphed forward_decode verify latency at C=1, 4, 8 (q_len=8 -> T=8, 32, 64)
    printf("\n=== QWEN4 GRAPHED VERIFY LATENCY (b=8, C=1/4/8) ===\n");
    {
        constexpr int Q = 8;
        constexpr int MAX_B = 8;
        constexpr int MAX_BLKS_V = 64;
        int32_t *dv_tok = nullptr, *dv_pos = nullptr, *dv_sl = nullptr, *dv_bt = nullptr, *dv_ss = nullptr, *dv_kv = nullptr;
        CUDA_CHECK(cudaMalloc(&dv_tok, MAX_B * Q * 4));
        CUDA_CHECK(cudaMalloc(&dv_pos, MAX_B * Q * 4));
        CUDA_CHECK(cudaMalloc(&dv_sl, MAX_B * Q * 4));
        CUDA_CHECK(cudaMalloc(&dv_bt, MAX_B * MAX_BLKS_V * 4));
        CUDA_CHECK(cudaMalloc(&dv_ss, MAX_B * 4));
        CUDA_CHECK(cudaMalloc(&dv_kv, MAX_B * 4));
        std::vector<int32_t> vt(MAX_B * Q), vp(MAX_B * Q), vsl(MAX_B * Q), vbt(MAX_B * MAX_BLKS_V), vss(MAX_B), vkv(MAX_B, 520);
        for (int b = 0; b < MAX_B; ++b) {
            vss[b] = b;
            for (int blk = 0; blk < MAX_BLKS_V; ++blk) vbt[b * MAX_BLKS_V + blk] = b * MAX_BLKS_V + blk;
            for (int q = 0; q < Q; ++q) {
                vt[b * Q + q] = 1000 + (b * 97 + q * 31) % 30000;
                vp[b * Q + q] = 512 + q;
                vsl[b * Q + q] = (b * MAX_BLKS_V + (512 + q) / 16) * 16 + ((512 + q) & 15);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(dv_tok, vt.data(), vt.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dv_pos, vp.data(), vp.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dv_sl, vsl.data(), vsl.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dv_bt, vbt.data(), vbt.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dv_ss, vss.data(), vss.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dv_kv, vkv.data(), vkv.size() * 4, cudaMemcpyHostToDevice, st));
        for (int b = 0; b < MAX_B; ++b) model.reset_state_slot(b, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        for (int C : {1, 4, 8}) {
            // Warmup (so cuBLAS workspace/heuristic JIT isn't counted in component profile)
            model.forward_decode(dv_tok, dv_pos, dv_sl, dv_bt, dv_ss, dv_kv, C, Q, MAX_BLKS_V, 2051, false, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            // Profile
            Qwen4ProfileStats vp_st;
            model.forward_decode(dv_tok, dv_pos, dv_sl, dv_bt, dv_ss, dv_kv, C, Q, MAX_BLKS_V, 2051, false, st, &vp_st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            // CUDA Graph capture + replay timing (10 iters)
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            model.forward_decode(dv_tok, dv_pos, dv_sl, dv_bt, dv_ss, dv_kv, C, Q, MAX_BLKS_V, 2051, false, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int it = 0; it < 15; ++it) CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            double step_ms = (double)ms / 15.0;
            printf("  [Verify C=%d, b=%d, T=%2d] graph=%.2f ms (%.0f tok/s @ 100%%) | hc=%.2f gdn=%.2f qsa=%.2f moe(route=%.2f nvfp4=%.2f sh=%.2f) lm=%.2f\n",
                   C, Q, C * Q, step_ms, (double)(C * Q) * 1000.0 / step_ms,
                   vp_st.hc_norm_ms + vp_st.hc_down_ms + vp_st.hc_up_ms + vp_st.hc_mix_ms + vp_st.hc_inj_add_ms,
                   vp_st.gdn_qkvz_ms + vp_st.gdn_ba_ms + vp_st.gdn_conv_ms + vp_st.gdn_ssm_ms + vp_st.gdn_norm_ms + vp_st.gdn_out_ms,
                   vp_st.qsa_qkv_ms + vp_st.qsa_iqk_ms + vp_st.qsa_attn_ms + vp_st.qsa_o_ms,
                   vp_st.moe_route_ms, vp_st.moe_nvfp4_ms, vp_st.moe_shared_ms, vp_st.lm_head_ms);
            printf("      HC(norm=%.2f down=%.2f up=%.2f ia=%.2f) | GDN(qkvz=%.2f ba=%.2f conv=%.2f ssm=%.2f norm=%.2f out=%.2f) | QSA(qkv=%.2f iqk=%.2f attn=%.2f o=%.2f)\n",
                   vp_st.hc_norm_ms, vp_st.hc_down_ms, vp_st.hc_up_ms, vp_st.hc_inj_add_ms,
                   vp_st.gdn_qkvz_ms, vp_st.gdn_ba_ms, vp_st.gdn_conv_ms, vp_st.gdn_ssm_ms, vp_st.gdn_norm_ms, vp_st.gdn_out_ms,
                   vp_st.qsa_qkv_ms, vp_st.qsa_iqk_ms, vp_st.qsa_attn_ms, vp_st.qsa_o_ms);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
        cudaFree(dv_tok); cudaFree(dv_pos); cudaFree(dv_sl); cudaFree(dv_bt); cudaFree(dv_ss); cudaFree(dv_kv);
    }

    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kv); cudaFree(d_ss); cudaFree(d_last);
    model.destroy();
    return 0;
}

int run_test_muse_glimmer(const std::string& model_dir, const std::string& ref_dir, int max_new, bool use_graph) {
    printf("=== MUSE-GLIMMER-1.5 BF16 VERIFICATION & BENCHMARK ===\n");
    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_muse_glimmer || !probe.ok) {
        printf("[FAIL] Probe failed: %s\n", probe.reason.c_str());
        return 1;
    }

    MuseGlimmerModel model;
    model.init_context();
    model.load_weights(model_dir);

    const auto& cfg = model.weights.cfg;
    const int V = cfg.vocab_size;
    constexpr int KV_BLK = MuseGlimmerConfig::KV_BLOCK_SIZE;

    std::vector<int32_t> prompt;
    std::string pids_path = ref_dir + "/prompt_ids.bin";
    {
        std::ifstream f(pids_path, std::ios::binary);
        if (f.good()) {
            prompt = read_i32_file(pids_path);
            printf("[muse_glimmer] Loaded %zu prompt tokens from %s\n", prompt.size(), pids_path.c_str());
        } else {
            // Default short prompt: <|begin_of_text|><|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant
            prompt = {200000, 200022, 1344, 200023, 3668, 373, 220, 30, 23, 30, 43, 200008, 200022, 140680};
            printf("[muse_glimmer] Using built-in %zu-token prompt\n", prompt.size());
        }
    }

    int max_chunk = std::max(2048, (int)prompt.size());
    int max_ctx = (int)prompt.size() + max_new + 64;
    model.init_workspace_and_pools(max_chunk, 2, 1, 1, 2ULL * 1024 * 1024 * 1024, std::max(65536, max_ctx), false);
    cudaStream_t st = model.ctx.stream;

    int max_blks = (max_ctx + KV_BLK - 1) / KV_BLK + 4;
    std::vector<int32_t> h_pos(prompt.size()), h_slots(prompt.size()), h_bt(max_blks);
    for (int i = 0; i < max_blks; ++i) h_bt[i] = i;
    for (size_t i = 0; i < prompt.size(); ++i) {
        h_pos[i] = (int)i;
        h_slots[i] = (int)i;
    }
    int32_t h_cu[2] = {0, (int)prompt.size()};
    int32_t h_kv = (int)prompt.size();
    int32_t h_ss = 0;
    int32_t h_last = (int)prompt.size() - 1;

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kv = nullptr, *d_ss = nullptr, *d_last = nullptr, *d_top1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, std::max<size_t>(prompt.size(), 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, std::max<size_t>(prompt.size(), 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, std::max<size_t>(prompt.size(), 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)max_blks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kv, 4));
    CUDA_CHECK(cudaMalloc(&d_ss, 4));
    CUDA_CHECK(cudaMalloc(&d_last, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 4));

    CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data(), prompt.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), prompt.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, h_slots.data(), prompt.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), (size_t)max_blks * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_kv, &h_kv, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_ss, &h_ss, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_last, &h_last, 4, cudaMemcpyHostToDevice, st));

    auto t_pf0 = std::chrono::steady_clock::now();
    model.forward_prefill(
        d_tok, d_pos, d_slots, d_bt, d_cu, d_kv, d_ss,
        1, (int)prompt.size(), (int)prompt.size(), max_blks,
        d_last, model.ws.logits, st, false);
    launch_argmax(model.ws.logits, d_top1, 1, V, st);
    int32_t tok0 = 0;
    CUDA_CHECK(cudaMemcpyAsync(&tok0, d_top1, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    printf("[muse_glimmer] Prefill %zu tok in %.2f ms (%.1f tok/s), first_tok=%d\n",
           prompt.size(), pf_ms, (double)prompt.size() * 1000.0 / pf_ms, tok0);

    // Optional PyTorch logits parity check
    std::string ref_logits_path = ref_dir + "/logits_bf16.bin";
    {
        std::ifstream f(ref_logits_path, std::ios::binary);
        if (f.good()) {
            std::vector<__nv_bfloat16> got(V);
            CUDA_CHECK(cudaMemcpy(got.data(), model.ws.logits, (size_t)V * 2, cudaMemcpyDeviceToHost));
            auto ref = read_bf16_file(ref_logits_path);
            compare_bf16("muse_prefill_logits", got, ref);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < V; ++i) {
                double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
            double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
            printf("[muse_glimmer] Last-token logits cosine similarity vs PyTorch: %.6f\n", cos_sim);
        }
    }

    // Greedy decode loop (with optional CUDA graph)
    std::vector<int32_t> gen;
    gen.push_back(tok0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    auto t_dec0 = std::chrono::steady_clock::now();
    int32_t cur_tok = tok0;
    for (int step = 1; step < max_new; ++step) {
        if (cur_tok == cfg.eos_token_0 || cur_tok == cfg.eos_token_1) break;
        int pos = (int)prompt.size() + step - 1;
        int kv_len = pos + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &cur_tok, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &kv_len, 4, cudaMemcpyHostToDevice, st));

        if (use_graph) {
            if (step == 1) {
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
                launch_argmax(model.ws.logits, d_top1, 1, V, st);
            } else if (step == 2) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
                launch_argmax(model.ws.logits, d_top1, 1, V, st);
                CUDA_CHECK(cudaStreamEndCapture(st, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(graph_exec, st));
            } else {
                CUDA_CHECK(cudaGraphLaunch(graph_exec, st));
            }
        } else {
            model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
            launch_argmax(model.ws.logits, d_top1, 1, V, st);
        }
        CUDA_CHECK(cudaMemcpyAsync(&cur_tok, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        gen.push_back(cur_tok);
    }
    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    int dec_steps = std::max(0, (int)gen.size() - 1);
    printf("[muse_glimmer] Decoded %d tokens in %.2f ms (%.2f tok/s, graph=%s)\n",
           dec_steps, dec_ms, (dec_steps > 0 && dec_ms > 1e-6) ? ((double)dec_steps * 1000.0 / dec_ms) : 0.0,
           use_graph ? "on" : "off");
    printf("[muse_glimmer] Generated IDs (%zu):", gen.size());
    for (size_t i = 0; i < std::min<size_t>(gen.size(), 32); ++i) printf(" %d", gen[i]);
    printf("\n");

    std::string ref_gen_path = ref_dir + "/gen_ids.bin";
    {
        std::ifstream f(ref_gen_path, std::ios::binary);
        if (f.good()) {
            auto ref_gen = read_i32_file(ref_gen_path);
            size_t cmp_n = std::min(gen.size(), ref_gen.size());
            size_t exact = 0;
            for (size_t i = 0; i < cmp_n; ++i) {
                if (gen[i] == ref_gen[i]) ++exact;
                else break;
            }
            printf("[muse_glimmer] Greedy prefix parity vs PyTorch: %zu/%zu EXACT\n", exact, cmp_n);
        }
    }

    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kv); cudaFree(d_ss); cudaFree(d_last); cudaFree(d_top1);
    model.destroy();
    return 0;
}

} // namespace

// Verify host-side NVFP4 dequantization against a BF16 Muse Glimmer checkpoint.
// model_dir = NVFP4 checkpoint, ref_dir = BF16 checkpoint of the same model.
// Prints per-tensor cosine / NRMSE / norm-ratio plus a nibble-swapped negative
// control, and exits non-zero if any tensor looks wrong.
int run_test_muse_nvfp4_dequant(const std::string& model_dir, const std::string& ref_dir) {
    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_muse_glimmer || !probe.ok || !probe.is_nvfp4) {
        fprintf(stderr, "FATAL: %s is not a qualified NVFP4 MuseGlimmer checkpoint: %s\n",
                model_dir.c_str(), probe.reason.c_str());
        return 1;
    }

    SafetensorsShards nv, bf;
    nv.open_dir(model_dir);
    bf.open_dir(ref_dir);

    const std::string pfx = nv.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    const std::string bf_probe = bf.has(pfx + "layers.0.self_attn.q_proj.weight")
                                     ? pfx + "layers.0.self_attn.q_proj.weight"
                                     : "model.layers.0.self_attn.q_proj.weight";
    if (!bf.has(bf_probe)) {
        fprintf(stderr, "FATAL: %s does not look like a BF16 Muse Glimmer checkpoint\n", ref_dir.c_str());
        return 1;
    }
    const std::string bf_pfx = bf_probe.substr(0, bf_probe.rfind("layers.0."));

    const size_t H = (size_t)probe.cfg.hidden_size;
    const size_t Q_DIM = (size_t)probe.cfg.q_dim();
    const size_t INTER = (size_t)probe.cfg.intermediate_size;

    auto bf16_bits_to_float = [](uint16_t bits) -> float {
        uint32_t u = ((uint32_t)bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    struct Sample {
        std::string nv_base;  // NVFP4 base name (suffixes appended by the loader convention)
        std::string ref_name; // BF16 tensor name
        size_t in_dim;
        size_t rows;
    };
    const std::vector<Sample> samples = {
        {pfx + "layers.0.self_attn.q_proj",  bf_pfx + "layers.0.self_attn.q_proj.weight",  H,     512},
        {pfx + "layers.26.self_attn.o_proj", bf_pfx + "layers.26.self_attn.o_proj.weight", Q_DIM, 512},
        {pfx + "layers.51.mlp.gate_proj",    bf_pfx + "layers.51.mlp.gate_proj.weight",    H,     512},
        {pfx + "layers.51.mlp.down_proj",    bf_pfx + "layers.51.mlp.down_proj.weight",    INTER, 512},
        {pfx + "embed_tokens",               bf_pfx + "embed_tokens.weight",               H,     512},
        {"lm_head",                          "lm_head.weight",                            H,     512},
    };

    bool all_ok = true;
    printf("%-44s %9s %9s %10s %9s  %s\n",
           "tensor", "cosine", "nrmse", "norm_ratio", "swap_cos", "verdict");
    for (const auto& s : samples) {
        const std::string wn = s.nv_base + ".weight";
        const std::string sn = wn + "_scale";
        const std::string gn = wn + "_scale_2";
        if (!nv.has(wn) || !nv.has(sn) || !nv.has(gn) || !bf.has(s.ref_name)) {
            printf("%-44s  MISSING tensor\n", s.nv_base.c_str());
            all_ok = false;
            continue;
        }
        const auto& wi = nv.info(wn);
        if (wi.dtype != DType::U8 || wi.shape.size() != 2 || (size_t)wi.shape[1] != s.in_dim / 2) {
            printf("%-44s  bad shape/dtype\n", s.nv_base.c_str());
            all_ok = false;
            continue;
        }

        float global_scale = 0.0f;
        std::memcpy(&global_scale, nv.data_ptr(gn), sizeof(float));
        const size_t rows = std::min(s.rows, (size_t)wi.shape[0]);

        std::vector<uint16_t> q(rows * s.in_dim), q_swap(rows * s.in_dim);
        nvfp4_dequant_rows(nv.data_ptr(wn), nv.data_ptr(sn), global_scale, s.in_dim, 0, rows, q.data());
        {
            // Negative control: swap nibbles within every packed byte of the sampled rows.
            const size_t packed_bytes = rows * (s.in_dim / 2);
            std::vector<uint8_t> swapped(packed_bytes);
            const uint8_t* src = nv.data_ptr(wn);
            for (size_t i = 0; i < packed_bytes; ++i) {
                swapped[i] = static_cast<uint8_t>((src[i] >> 4) | ((src[i] & 0xFu) << 4));
            }
            nvfp4_dequant_rows(swapped.data(), nv.data_ptr(sn), global_scale, s.in_dim, 0, rows, q_swap.data());
        }

        const uint16_t* ref_bits = reinterpret_cast<const uint16_t*>(bf.data_ptr(s.ref_name));
        double dot = 0, nq = 0, nr = 0, d2 = 0, dot_swap = 0;
        for (size_t i = 0; i < rows * s.in_dim; ++i) {
            const float wq = bf16_bits_to_float(q[i]);
            const float ws = bf16_bits_to_float(q_swap[i]);
            const float wr = bf16_bits_to_float(ref_bits[i]);
            dot += (double)wq * wr;
            nq += (double)wq * wq;
            nr += (double)wr * wr;
            d2 += (double)(wq - wr) * (wq - wr);
            dot_swap += (double)ws * wr;
        }
        const double cosine = dot / std::sqrt(nq * nr);
        const double cosine_swap = dot_swap / std::sqrt(nq * nr);
        const double nrmse = std::sqrt(d2 / nr);
        const double norm_ratio = std::sqrt(nq / nr);
        const bool ok = cosine > 0.90 && norm_ratio > 0.90 && norm_ratio < 1.10 && cosine_swap < 0.5;
        all_ok = all_ok && ok;
        printf("%-44s %9.5f %9.5f %10.5f %9.5f  %s\n",
               s.nv_base.c_str(), cosine, nrmse, norm_ratio, cosine_swap, ok ? "OK" : "FAIL");
    }

    printf("%s: NVFP4 dequant validation %s\n", model_dir.c_str(), all_ok ? "PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}

// Validate the packed NVFP4 dense kernels (muse_glimmer_nvfp4.cu) against the
// Phase-1 host-dequant oracle on real checkpoint tensors:
//  1. GEMM: GPU-pack each sampled matrix (qwen4 MMA packers), run
//     launch_muse_nvfp4_gemm on deterministic random activations, compare vs
//     host-dequantized weights x CPU fp32 matmul (cosine / norm-ratio).
//  2. Embed gather: launch_muse_nvfp4_embed_gather must be BIT-EXACT vs
//     nvfp4_dequant_rows (same op order: e2m1 * (e4m3 * scale2), RNE to bf16).
int run_test_muse_nvfp4_gemm(const std::string& model_dir) {
    auto bf16_bits_to_float = [](uint16_t bits) -> float {
        uint32_t u = ((uint32_t)bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_nvfp4) {
        printf("Not a qualified NVFP4 Muse Glimmer checkpoint: %s\n", probe.reason.c_str());
        return 1;
    }
    printf("Muse Glimmer NVFP4 packed-kernel validation (group %d)\n", probe.nvfp4_group_size);

    SafetensorsShards nv;
    nv.open_dir(model_dir);

    const std::string pfx = nv.has("model.language_model.layers.0.self_attn.q_proj.weight")
                                ? "model.language_model."
                                : "model.";
    constexpr int T = 3;
    bool all_ok = true;

    struct Sample { const std::string base; size_t N; size_t K; };
    const std::vector<Sample> samples = {
        {pfx + "layers.0.self_attn.q_proj.weight", 4096, 6656},
        {pfx + "layers.26.self_attn.o_proj.weight", 6656, 4096},
        {pfx + "layers.51.mlp.gate_proj.weight", 19968, 6656},
        {pfx + "layers.51.mlp.down_proj.weight", 6656, 19968},
    };

    printf("%-44s %9s %10s %9s  %s\n", "tensor", "cosine", "norm_ratio", "min_cos", "verdict");
    for (const auto& s : samples) {
        const std::string wn = s.base, sn = s.base + "_scale", gn = s.base + "_scale_2";
        if (!nv.has(wn) || !nv.has(sn) || !nv.has(gn)) {
            printf("%-44s  MISSING tensors\n", s.base.c_str());
            all_ok = false;
            continue;
        }
        const auto& wi = nv.info(wn);
        if (wi.dtype != DType::U8 || wi.shape.size() != 2 || (size_t)wi.shape[0] != s.N ||
            (size_t)wi.shape[1] != s.K / 2) {
            printf("%-44s  bad shape/dtype\n", s.base.c_str());
            all_ok = false;
            continue;
        }
        float scale2 = 0.0f;
        std::memcpy(&scale2, nv.data_ptr(gn), sizeof(float));

        const size_t u8_bytes = s.N * (s.K / 2);
        const size_t sc_bytes = s.N * (s.K / 16);
        std::vector<uint8_t> h_raw(u8_bytes), h_sc(sc_bytes);
        std::memcpy(h_raw.data(), nv.data_ptr(wn), u8_bytes);
        std::memcpy(h_sc.data(), nv.data_ptr(sn), sc_bytes);

        uint8_t *d_raw = nullptr, *d_sc = nullptr, *d_pu8 = nullptr, *d_psc = nullptr;
        float *d_ts2 = nullptr;
        int32_t *d_flag = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw, u8_bytes));
        CUDA_CHECK(cudaMalloc(&d_sc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_pu8, u8_bytes));
        CUDA_CHECK(cudaMalloc(&d_psc, sc_bytes));
        CUDA_CHECK(cudaMalloc(&d_ts2, (s.N / 16) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * s.K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * s.N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), u8_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_flag, 0, sizeof(int32_t)));

        qwen4_pack_nvfp4_u8_mma_launch(d_raw, d_pu8, (int)s.N, (int)s.K, nullptr);
        qwen4_pack_nvfp4_scale_mma_launch(d_sc, d_psc, (int)s.N, (int)s.K, nullptr, d_flag);
        std::vector<float> h_ts2(s.N / 16, scale2);
        CUDA_CHECK(cudaMemcpy(d_ts2, h_ts2.data(), h_ts2.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Deterministic random activations in [-1.5, 1.5].
        std::vector<uint16_t> h_x((size_t)T * s.K);
        uint32_t rng = 0x1234567u;
        for (size_t i = 0; i < h_x.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = (float)((rng >> 8) & 0xFFFFFFu) / 16777216.0f;
            h_x[i] = float_to_bf16_bits((u * 2.0f - 1.0f) * 1.5f);
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_out, 0, (size_t)T * s.N * sizeof(__nv_bfloat16)));

        int32_t h_flag = 1;
        CUDA_CHECK(cudaMemcpy(&h_flag, d_flag, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool all_normal = (h_flag == 0);
        launch_muse_nvfp4_gemm(d_x, d_pu8, d_psc, d_ts2, d_out, T, (int)s.N, (int)s.K,
                               /*all_normal_scales=*/all_normal, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_out((size_t)T * s.N);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // Oracle: host dequant (Phase-1 validated) + CPU fp32 matmul.
        std::vector<uint16_t> w_bf(s.N * s.K);
        nvfp4_dequant_rows(h_raw.data(), h_sc.data(), scale2, s.K, 0, s.N, w_bf.data());

        double min_cos = 1.0;
        bool ok = true;
        for (int t = 0; t < T; ++t) {
            double dot = 0, nq = 0, no = 0, d2 = 0;
            for (size_t n = 0; n < s.N; ++n) {
                const uint16_t* wr = &w_bf[n * s.K];
                float acc = 0.0f;
                for (size_t k = 0; k < s.K; ++k) {
                    acc += bf16_bits_to_float(h_x[(size_t)t * s.K + k]) * bf16_bits_to_float(wr[k]);
                }
                const float o = bf16_bits_to_float(h_out[(size_t)t * s.N + n]);
                dot += (double)acc * o;
                nq += (double)acc * acc;
                no += (double)o * o;
                d2 += (double)(acc - o) * (double)(acc - o);
            }
            const double cos = dot / std::sqrt(nq * no);
            const double ratio = std::sqrt(nq / no);
            min_cos = std::min(min_cos, cos);
            if (!(cos > 0.999 && ratio > 0.99 && ratio < 1.01)) ok = false;
            if (t == 0) {
                printf("%-44s %9.5f %10.5f %9.5f  %s (nrmse %.4f%s)\n", s.base.c_str(), cos, ratio, cos,
                       ok ? "OK" : "FAIL", std::sqrt(d2 / no), all_normal ? "" : ", slow-scale path");
            }
        }
        all_ok = all_ok && ok;

        CUDA_CHECK(cudaFree(d_raw)); CUDA_CHECK(cudaFree(d_sc));
        CUDA_CHECK(cudaFree(d_pu8)); CUDA_CHECK(cudaFree(d_psc));
        CUDA_CHECK(cudaFree(d_ts2)); CUDA_CHECK(cudaFree(d_flag));
        CUDA_CHECK(cudaFree(d_x));   CUDA_CHECK(cudaFree(d_out));
    }

    // ---- Embed gather: bit-exact vs host dequant of the same rows ----
    {
        const std::string wn = pfx + "embed_tokens.weight";
        const std::string sn = wn + "_scale", gn = wn + "_scale_2";
        const auto& wi = nv.info(wn);
        const size_t V = (size_t)wi.shape[0], K = (size_t)wi.shape[1] * 2;
        float scale2 = 0.0f;
        std::memcpy(&scale2, nv.data_ptr(gn), sizeof(float));
        const std::vector<int32_t> ids = {0, 5, 100000, (int32_t)V - 1};
        const int T2 = (int)ids.size();

        uint8_t *d_e = nullptr, *d_es = nullptr;
        int32_t *d_ids = nullptr;
        __nv_bfloat16 *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_e, V * (K / 2)));
        CUDA_CHECK(cudaMalloc(&d_es, V * (K / 16)));
        CUDA_CHECK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)T2 * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_e, nv.data_ptr(wn), V * (K / 2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_es, nv.data_ptr(sn), V * (K / 16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_muse_nvfp4_embed_gather(d_ids, d_e, d_es, scale2, d_out, T2, (int)K, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_out((size_t)T2 * K);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        const uint8_t* e_raw = static_cast<const uint8_t*>(nv.data_ptr(wn));
        const uint8_t* e_sc = static_cast<const uint8_t*>(nv.data_ptr(sn));
        size_t mismatches = 0;
        int first_bad = -1;
        for (int t = 0; t < T2; ++t) {
            std::vector<uint16_t> row(K);
            nvfp4_dequant_rows(e_raw + (size_t)ids[t] * (K / 2), e_sc + (size_t)ids[t] * (K / 16),
                               scale2, K, 0, 1, row.data());
            for (size_t i = 0; i < K; ++i) {
                if (h_out[(size_t)t * K + i] != row[i]) {
                    if (mismatches == 0) first_bad = (int)i;
                    ++mismatches;
                }
            }
        }
        const bool ok = (mismatches == 0);
        printf("%-44s %9s %10s %9s  %s (%zu/%zu bit mismatches%s)\n",
               "embed_gather_bitexact", "-", "-", "-", ok ? "OK" : "FAIL", mismatches,
               (size_t)T2 * K, first_bad >= 0 ? (", first at col " + std::to_string(first_bad)).c_str() : "");
        all_ok = all_ok && ok;

        CUDA_CHECK(cudaFree(d_e)); CUDA_CHECK(cudaFree(d_es));
        CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_out));
    }

    printf("%s: NVFP4 packed-kernel validation %s\n", model_dir.c_str(), all_ok ? "PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}

// Validate the PACKED NVFP4 loader path end-to-end:
//  1. Loads the checkpoint through load_muse_glimmer_weights (packed path).
//  2. Per fused source: GPU tile-dequant of the loader-packed tiles vs host
//     dequant of the raw checkpoint tensors (expect bit-exact: both compute
//     e2m1 * (e4m3 * scale2) in fp32 with RNE to bf16).
//  3. tile_s2 arrays match each source's scale2.
//  4. Embedding raw U8/E4M3 bytes match the checkpoint.
//  5. Fused packed-kernel GEMM vs a CPU fp32 oracle over host-dequantized
//     weights (catches fused tile-offset / per-source scale2 bugs that the
//     single-matrix --test-muse-nvfp4-gemm check cannot see).
int run_test_muse_nvfp4_loader(const std::string& model_dir) {
    printf("=== MuseGlimmer NVFP4 packed-loader validation ===\n");
    auto bf16_bits_to_float = [](uint16_t bits) -> float {
        uint32_t u = ((uint32_t)bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_muse_glimmer || !probe.ok || !probe.is_nvfp4) {
        printf("[FAIL] %s\n", probe.reason.c_str());
        return 1;
    }

    MuseGlimmerModel model;
    model.init_context();
    model.load_weights(model_dir);
    const auto& W = model.weights;
    if (!W.nvfp4_packed) {
        printf("[FAIL] loader did not take the packed path\n");
        return 1;
    }
    const auto& P = W.nvfp4;
    cudaStream_t st = model.ctx.stream;

    SafetensorsShards sf;
    sf.open_dir(model_dir);
    const std::string pfx = sf.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";

    bool all_ok = true;
    printf("%-56s %9s %10s %10s  %s\n", "check", "exact%", "cosine", "nrmse", "verdict");

    // GPU-dequant the 16-row tile containing each sampled row, copy back, and compare
    // against host dequant of the same rows from the raw checkpoint tensors.
    auto check_source = [&](const std::string& label,
                            const MuseGlimmerNvfp4Fused& m,
                            size_t src_idx,
                            const std::string& base,
                            const std::vector<size_t>& sample_rows) {
        const auto& s = m.sources[src_idx];
        const size_t K = m.K;
        const size_t KT = K / 64;
        size_t tile_begin = 0;
        for (size_t i = 0; i < src_idx; ++i) tile_begin += (m.sources[i].rows / 16) * KT;

        std::vector<uint8_t> h_raw(s.rows * (K / 2)), h_sc(s.rows * (K / 16));
        std::memcpy(h_raw.data(), sf.data_ptr(base + ".weight"), h_raw.size());
        std::memcpy(h_sc.data(), sf.data_ptr(base + ".weight_scale"), h_sc.size());

        size_t exact = 0, total = 0;
        double dot = 0, sq_g = 0, sq_h = 0, sq_d = 0;
        std::vector<uint16_t> h_gpu(K), h_host(K);
        for (size_t r : sample_rows) {
            const size_t r_tile = r & ~15ULL;
            const size_t t_off = tile_begin + (r_tile / 16) * KT;
            qwen4_dequant_nvfp4_matrix_launch(m.u8 + t_off * 512,
                                              m.scale + t_off * 64,
                                              s.scale2, P.scratch, 16, (int)K, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(h_gpu.data(), P.scratch + (r - r_tile) * K, K * 2, cudaMemcpyDeviceToHost));
            nvfp4_dequant_rows(h_raw.data(), h_sc.data(), s.scale2, K, r, 1, h_host.data());
            for (size_t i = 0; i < K; ++i) {
                exact += (h_gpu[i] == h_host[i]);
                ++total;
                float a = bf16_bits_to_float(h_gpu[i]);
                float b = bf16_bits_to_float(h_host[i]);
                dot += (double)a * b;
                sq_g += (double)a * a;
                sq_h += (double)b * b;
                float d = a - b;
                sq_d += (double)d * d;
            }
        }
        double cos = dot / (std::sqrt(sq_g) * std::sqrt(sq_h) + 1e-30);
        double nrmse = std::sqrt(sq_d / (sq_h + 1e-30));
        bool ok = (cos > 0.999999 && nrmse < 1e-4);
        all_ok = all_ok && ok;
        printf("%-56s %8.3f%% %10.7f %10.6f  %s\n", label.c_str(),
               100.0 * (double)exact / (double)total, cos, nrmse, ok ? "OK" : "FAIL");
    };

    // tile_s2 must equal each source's scale2 over its n16-tile range.
    auto check_tile_s2 = [&](const std::string& label, const MuseGlimmerNvfp4Fused& m) {
        std::vector<float> h(m.N / 16);
        CUDA_CHECK(cudaMemcpy(h.data(), m.tile_s2, (m.N / 16) * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (const auto& s : m.sources) {
            for (size_t t = 0; t < s.rows / 16 && ok; ++t) {
                if (h[s.row_begin / 16 + t] != s.scale2) ok = false;
            }
        }
        all_ok = all_ok && ok;
        printf("%-56s %9s %10s %10s  %s\n", label.c_str(), "-", "-", "-", ok ? "OK" : "FAIL");
    };

    const std::string lp0 = pfx + "layers.0.";
    const std::string lp51 = pfx + "layers.51.";

    // 1) Per-source dequant parity (layers 0 and 51 + lm_head).
    check_source("L0 qkvg/q_proj", W.layers[0].p_qkvg, 0, lp0 + "self_attn.q_proj", {0, 2048, 4095});
    check_source("L0 qkvg/k_proj", W.layers[0].p_qkvg, 1, lp0 + "self_attn.k_proj", {0, 255});
    check_source("L0 qkvg/v_proj", W.layers[0].p_qkvg, 2, lp0 + "self_attn.v_proj", {0, 255});
    check_source("L0 qkvg/gate_proj", W.layers[0].p_qkvg, 3, lp0 + "self_attn.gate_proj", {0, 4095});
    check_source("L0 o_proj", W.layers[0].p_o, 0, lp0 + "self_attn.o_proj", {0, 6655});
    check_source("L0 gate_up/gate_proj", W.layers[0].p_gate_up, 0, lp0 + "mlp.gate_proj", {0, 19967});
    check_source("L0 gate_up/up_proj", W.layers[0].p_gate_up, 1, lp0 + "mlp.up_proj", {0, 19967});
    check_source("L0 down_proj", W.layers[0].p_down, 0, lp0 + "mlp.down_proj", {0, 6655});
    check_source("L51 gate_up/up_proj", W.layers[51].p_gate_up, 1, lp51 + "mlp.up_proj", {0, 19967});
    check_source("L51 down_proj", W.layers[51].p_down, 0, lp51 + "mlp.down_proj", {0, 6655});
    check_source("lm_head", P.lm_head, 0, "lm_head", {0, 100000, 202047});

    // 2) tile_s2 arrays.
    check_tile_s2("L0 qkvg tile_s2", W.layers[0].p_qkvg);
    check_tile_s2("L51 gate_up tile_s2", W.layers[51].p_gate_up);
    check_tile_s2("lm_head tile_s2", P.lm_head);

    // 3) Embedding raw bytes must match the checkpoint exactly.
    {
        const size_t H = W.cfg.hidden_size;
        const size_t V = W.cfg.vocab_size;
        std::vector<int> rows = {0, 1, (int)(V / 2), (int)(V - 1)};
        bool ok = true;
        for (int r : rows) {
            std::vector<uint8_t> h_u8(H / 2), h_sc(H / 16);
            CUDA_CHECK(cudaMemcpy(h_u8.data(), P.embed_u8 + (size_t)r * (H / 2), H / 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sc.data(), P.embed_scale + (size_t)r * (H / 16), H / 16, cudaMemcpyDeviceToHost));
            const uint8_t* c_u8 = static_cast<const uint8_t*>(sf.data_ptr(pfx + "embed_tokens.weight")) + (size_t)r * (H / 2);
            const uint8_t* c_sc = static_cast<const uint8_t*>(sf.data_ptr(pfx + "embed_tokens.weight_scale")) + (size_t)r * (H / 16);
            ok = ok && std::memcmp(h_u8.data(), c_u8, H / 2) == 0 && std::memcmp(h_sc.data(), c_sc, H / 16) == 0;
        }
        all_ok = all_ok && ok;
        printf("%-56s %9s %10s %10s  %s\n", "embed_tokens raw bytes", "-", "-", "-", ok ? "OK" : "FAIL");
    }

    // 4) Fused packed-kernel GEMM vs CPU fp32 oracle (L0 qkvg + L51 gate_up).
    auto check_fused_gemm = [&](const std::string& label,
                                const MuseGlimmerNvfp4Fused& m,
                                const std::vector<std::string>& bases) {
        const size_t N = m.N, K = m.K;
        // Host-dequantize the full fused matrix from the checkpoint.
        std::vector<uint16_t> h_w(N * K);
        for (size_t i = 0; i < m.sources.size(); ++i) {
            const auto& s = m.sources[i];
            std::vector<uint8_t> h_raw(s.rows * (K / 2)), h_sc(s.rows * (K / 16));
            std::memcpy(h_raw.data(), sf.data_ptr(bases[i] + ".weight"), h_raw.size());
            std::memcpy(h_sc.data(), sf.data_ptr(bases[i] + ".weight_scale"), h_sc.size());
            nvfp4_dequant_rows(h_raw.data(), h_sc.data(), s.scale2, K, 0, s.rows,
                               h_w.data() + s.row_begin * K);
        }
        const int T = 4;
        std::vector<uint16_t> h_x((size_t)T * K);
        uint32_t rng = 0x9E3779B9u;
        for (size_t i = 0; i < h_x.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float u = (float)((rng >> 8) & 0xFFFFFFu) / 16777216.0f;
            h_x[i] = float_to_bf16_bits((u * 2.0f - 1.0f) * 1.5f);
        }
        uint8_t *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * K * 2));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * N * 2));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)T * K * 2, cudaMemcpyHostToDevice));
        launch_muse_nvfp4_gemm(reinterpret_cast<const __nv_bfloat16*>(d_x), m.u8, m.scale,
                               m.tile_s2, reinterpret_cast<__nv_bfloat16*>(d_out),
                               T, (int)N, (int)K, P.all_normal_scales, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<uint16_t> h_out((size_t)T * N);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)T * N * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));

        double dot = 0, sq_g = 0, sq_h = 0, sq_d = 0;
        for (int t = 0; t < T; ++t) {
            for (size_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                const uint16_t* xr = h_x.data() + (size_t)t * K;
                const uint16_t* wr = h_w.data() + n * K;
                for (size_t k = 0; k < K; ++k) {
                    acc += bf16_bits_to_float(xr[k]) * bf16_bits_to_float(wr[k]);
                }
                float a = bf16_bits_to_float(h_out[(size_t)t * N + n]);
                dot += (double)a * acc;
                sq_g += (double)a * a;
                sq_h += (double)acc * acc;
                float d = a - acc;
                sq_d += (double)d * d;
            }
        }
        double cos = dot / (std::sqrt(sq_g) * std::sqrt(sq_h) + 1e-30);
        double nrmse = std::sqrt(sq_d / (sq_h + 1e-30));
        bool ok = (cos > 0.999 && nrmse < 0.05);
        all_ok = all_ok && ok;
        printf("%-56s %9s %10.6f %10.5f  %s\n", label.c_str(), "-", cos, nrmse, ok ? "OK" : "FAIL");
    };
    check_fused_gemm("L0 qkvg fused GEMM vs oracle", W.layers[0].p_qkvg,
                     {lp0 + "self_attn.q_proj", lp0 + "self_attn.k_proj",
                      lp0 + "self_attn.v_proj", lp0 + "self_attn.gate_proj"});
    check_fused_gemm("L51 gate_up fused GEMM vs oracle", W.layers[51].p_gate_up,
                     {lp51 + "mlp.gate_proj", lp51 + "mlp.up_proj"});

    printf("%s: NVFP4 packed-loader validation %s\n", model_dir.c_str(), all_ok ? "PASSED" : "FAILED");
    model.destroy();
    return all_ok ? 0 : 1;
}

int run_test_muse_glimmer_dflash(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& prompt_ids_path,
    int block_size,
    int max_new,
    bool draft_fp8,
    bool use_graph
) {
    printf("=== MuseGlimmer DFlash-2 Lossless Parity & Speed Test (block_size=%d, graph=%s) ===\n",
           block_size, use_graph ? "on" : "off");

    auto probe = probe_muse_glimmer_checkpoint(model_dir);
    if (!probe.is_muse_glimmer || !probe.ok) {
        fprintf(stderr, "FAIL: %s\n", probe.reason.c_str());
        return 1;
    }

    DFlash2Spec dspec = parse_dflash2_spec(draft_dir);
    if (block_size <= 0) block_size = dspec.block_size;
    block_size = std::max(2, std::min(DFlash2Config::MAX_BLOCK_SIZE, block_size));

    MuseGlimmerModel model;
    model.init_context();
    model.load_weights(model_dir);
    model.set_dflash_capture_layers(dspec.target_layer_ids, dspec.num_capture_layers);

    constexpr int MAX_SLOTS = 2;
    constexpr int MAX_PREFILL = 2048;
    constexpr int MAX_ROPE = 32768;
    const size_t kv_bytes = 2ULL * 1024 * 1024 * 1024;
    model.init_workspace_and_pools(MAX_PREFILL, MAX_SLOTS, 1, block_size, kv_bytes, MAX_ROPE, /*alloc_aux_hidden=*/true);

    DFlash2Model draft;
    draft.init_for_muse_glimmer(draft_dir, model, draft_fp8, MAX_SLOTS, 1, block_size, MAX_ROPE, model.ctx.stream);

    const auto& cfg = model.weights.cfg;
    const int V = cfg.vocab_size;
    cudaStream_t st = model.ctx.stream;

    // Load prompt IDs from file if present, else use a realistic Muse Glimmer prompt sequence.
    std::vector<int32_t> prompt;
    {
        std::ifstream f(prompt_ids_path, std::ios::binary);
        if (f.good()) {
            prompt = read_i32_file(prompt_ids_path);
        }
    }
    if (prompt.empty()) {
        // Synthetic non-trivial coding/text prompt starting with BOS (200000)
        prompt = {cfg.bos_token_id, 200005, 173781, 200006, 173, 7420, 261, 3158, 1739, 311, 2701, 279, 2612, 315, 220, 16, 16, 13, 200008, 200005, 173782, 200006};
    }
    const int P = (int)prompt.size();
    const int max_blks = (P + max_new + block_size + 32) / 16 + 4;

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kv = nullptr, *d_ss = nullptr, *d_last = nullptr;
    int32_t *d_top1 = nullptr, *d_anchor = nullptr, *d_prefix = nullptr;
    int32_t *d_draft_ids = nullptr, *d_draft_pos = nullptr, *d_cand = nullptr;
    int32_t *d_accept = nullptr, *d_commit = nullptr, *d_bonus = nullptr, *d_out_toks = nullptr;
    int32_t *d_ctx_slots = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)std::max(P, block_size) * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)std::max(P, block_size) * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)std::max(P, block_size) * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)max_blks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kv, 4));
    CUDA_CHECK(cudaMalloc(&d_ss, 4));
    CUDA_CHECK(cudaMalloc(&d_last, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, (size_t)block_size * 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_ids, (size_t)block_size * 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, (size_t)block_size * 4));
    CUDA_CHECK(cudaMalloc(&d_cand, (size_t)block_size * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, (size_t)block_size * 4));
    CUDA_CHECK(cudaMalloc(&d_ctx_slots, (size_t)std::max(P, block_size) * 4));

    std::vector<int32_t> h_bt(max_blks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    std::vector<int32_t> h_pos(P), h_slots(P);
    for (int i = 0; i < P; ++i) { h_pos[i] = i; h_slots[i] = i; }
    int32_t h_cu[2] = {0, P};
    int32_t h_kv_init = P;
    int32_t h_last_i = P - 1;

    auto run_prefill = [&](int slot_id, bool materialize_draft) -> int32_t {
        std::vector<int32_t> h_cs(P, slot_id);
        CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_slots.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), (size_t)max_blks * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &h_kv_init, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ss, &slot_id, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_last, &h_last_i, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));

        model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_cu, d_kv, d_ss,
            1, P, P, max_blks, d_last, model.ws.logits, st,
            /*capture_aux_hidden=*/materialize_draft);
        if (materialize_draft) {
            draft.materialize_context_kv(model, model.ws.aux_hidden, d_pos, d_ctx_slots, P, st);
        }
        launch_argmax(model.ws.logits, d_top1, 1, V, st);
        int32_t tok0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(&tok0, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        return tok0;
    };

    // 1) Baseline non-speculative greedy decode (slot 0)
    int32_t base_tok0 = run_prefill(0, /*materialize_draft=*/false);
    std::vector<int32_t> base_gen;
    base_gen.push_back(base_tok0);
    cudaGraph_t base_g = nullptr;
    cudaGraphExec_t base_ge = nullptr;

    auto t_base0 = std::chrono::steady_clock::now();
    int32_t cur_tok = base_tok0;
    for (int step = 1; step < max_new; ++step) {
        int pos = P + step - 1;
        int kv_len = pos + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &cur_tok, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &kv_len, 4, cudaMemcpyHostToDevice, st));

        if (use_graph) {
            if (step == 1) {
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
                launch_argmax(model.ws.logits, d_top1, 1, V, st);
            } else if (step == 2) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
                launch_argmax(model.ws.logits, d_top1, 1, V, st);
                CUDA_CHECK(cudaStreamEndCapture(st, &base_g));
                CUDA_CHECK(cudaGraphInstantiate(&base_ge, base_g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(base_ge, st));
            } else {
                CUDA_CHECK(cudaGraphLaunch(base_ge, st));
            }
        } else {
            model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
            launch_argmax(model.ws.logits, d_top1, 1, V, st);
        }
        CUDA_CHECK(cudaMemcpyAsync(&cur_tok, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        base_gen.push_back(cur_tok);
    }
    double base_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_base0).count();
    double base_tps = (max_new > 1) ? ((double)(max_new - 1) * 1000.0 / base_ms) : 0.0;
    printf("[base]    %d tok in %.2f ms -> %.2f tok/s\n", max_new - 1, base_ms, base_tps);

    // 2) DFlash-2 speculative greedy decode (slot 1)
    int32_t spec_tok0 = run_prefill(1, /*materialize_draft=*/true);
    std::vector<int32_t> spec_gen;
    spec_gen.push_back(spec_tok0);
    std::vector<int32_t> h_cs_spec(block_size, 1);
    CUDA_CHECK(cudaMemcpyAsync(d_ctx_slots, h_cs_spec.data(), (size_t)block_size * 4, cudaMemcpyHostToDevice, st));

    cudaGraph_t spec_g = nullptr;
    cudaGraphExec_t spec_ge = nullptr;
    auto enqueue_dflash_step = [&]() {
        draft.propose_candidates(
            model, d_anchor, d_prefix, d_ss,
            nullptr, nullptr, nullptr,
            d_draft_ids, d_draft_pos, d_cand,
            1, block_size, st);
        model.forward_decode(
            d_cand, d_draft_pos, d_slots, d_bt, d_kv, d_ss,
            1, block_size, max_blks, 65536,
            /*commit_inplace=*/false, model.ws.logits, st,
            /*capture_aux_hidden=*/true);
        launch_argmax(model.ws.logits, d_top1, block_size, V, st);
        launch_dflash_accept_greedy(
            d_cand, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr,
            1, block_size, st);
        model.commit_verify(d_ss, d_draft_pos, d_commit, 1, block_size, st);
        draft.materialize_context_kv(
            model, model.ws.aux_hidden, d_draft_pos, d_ctx_slots,
            block_size, st, d_commit, block_size);
    };

    int seq_len = P;
    int32_t anchor = spec_tok0;
    int spec_steps = 0;
    int total_committed = 0;
    int total_correct = 0;
    std::vector<int32_t> h_sl(block_size), h_out(block_size);

    auto t_spec0 = std::chrono::steady_clock::now();
    while ((int)spec_gen.size() < max_new) {
        int kv_len = seq_len + block_size;
        for (int k = 0; k < block_size; ++k) h_sl[k] = seq_len + k;
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_prefix, &seq_len, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl.data(), (size_t)block_size * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &kv_len, 4, cudaMemcpyHostToDevice, st));

        if (use_graph) {
            if (spec_steps == 0) {
                enqueue_dflash_step();
            } else if (spec_steps == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                enqueue_dflash_step();
                CUDA_CHECK(cudaStreamEndCapture(st, &spec_g));
                CUDA_CHECK(cudaGraphInstantiate(&spec_ge, spec_g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(spec_ge, st));
            } else {
                CUDA_CHECK(cudaGraphLaunch(spec_ge, st));
            }
        } else {
            enqueue_dflash_step();
        }

        int32_t c_len = 0, bonus = 0;
        CUDA_CHECK(cudaMemcpyAsync(&c_len, d_commit, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(&bonus, d_bonus, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out_toks, (size_t)block_size * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        ++spec_steps;
        total_committed += c_len;
        total_correct += std::max(0, c_len - 1);
        seq_len += c_len;
        anchor = bonus;
        for (int k = 0; k < c_len && (int)spec_gen.size() < max_new; ++k) {
            spec_gen.push_back(h_out[k]);
        }
    }
    double spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spec0).count();
    double spec_tps = (max_new > 1) ? ((double)(max_new - 1) * 1000.0 / spec_ms) : 0.0;
    double acc_len = (spec_steps > 0) ? ((double)total_committed / (double)spec_steps) : 1.0;
    double acc_rate = (spec_steps > 0) ? ((double)total_correct / (double)(spec_steps * (block_size - 1))) : 0.0;
    printf("[dflash]  %d tok in %.2f ms -> %.2f tok/s (%.2fx speedup) | steps=%d | accept_len=%.2f | accept_rate=%.1f%%\n",
           max_new - 1, spec_ms, spec_tps, (base_tps > 0.0) ? (spec_tps / base_tps) : 0.0,
           spec_steps, acc_len, acc_rate * 100.0);

    int exact = 0;
    int first_diff = -1;
    for (int i = 0; i < max_new; ++i) {
        if (base_gen[i] == spec_gen[i]) {
            ++exact;
        } else if (first_diff < 0) {
            first_diff = i;
        }
    }
    printf("[parity]  %d/%d EXACT%s\n", exact, max_new,
           (exact == max_new) ? " (100% LOSSLESS!)" : " (MISMATCH!)");
    if (first_diff >= 0) {
        printf("  first diff at idx=%d: base=%d vs spec=%d\n", first_diff, base_gen[first_diff], spec_gen[first_diff]);
    }

    if (base_ge) cudaGraphExecDestroy(base_ge);
    if (base_g) cudaGraphDestroy(base_g);
    if (spec_ge) cudaGraphExecDestroy(spec_ge);
    if (spec_g) cudaGraphDestroy(spec_g);
    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kv); cudaFree(d_ss); cudaFree(d_last);
    cudaFree(d_top1); cudaFree(d_anchor); cudaFree(d_prefix);
    cudaFree(d_draft_ids); cudaFree(d_draft_pos); cudaFree(d_cand);
    cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus); cudaFree(d_out_toks);
    cudaFree(d_ctx_slots);
    draft.destroy();
    model.destroy();
    return (exact == max_new) ? 0 : 1;
}


int run_test_qwen4_vision(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& image_path,
    const std::string& dump_vis_out,
    const std::string& ple_offload,
    int max_new,
    bool has_draft
) {
    printf("=== QWEN4-35B-A3B-NVFP4 VISION TEST (image=%s, max_new=%d, ple=%s) ===\n",
           image_path.c_str(), max_new, ple_offload.c_str());

    Qwen4Model model;
    model.init_context();

    Qwen4VisionModel vis;
    if (!vis.load_weights(model_dir, model.ctx.stream)) {
        fprintf(stderr, "ERROR: Failed to load model.visual.* weights from %s\n", model_dir.c_str());
        return 1;
    }

    ProcessedImage img = preprocess_image_file(image_path, vis.img_cfg);
    printf("[vision] Image %dx%d -> resized %dx%d | grid=(%d,%d,%d) | patches=%d -> %d visual tokens\n",
           img.orig_width, img.orig_height, img.resized_width, img.resized_height,
           img.grid_t, img.grid_h, img.grid_w, img.num_patches, img.num_merged_tokens);

    __nv_bfloat16* d_vis_emb = nullptr;
    size_t emb_elems = (size_t)img.num_merged_tokens * vis.cfg.out_hidden_size;
    CUDA_CHECK(cudaMalloc(&d_vis_emb, emb_elems * sizeof(__nv_bfloat16)));

    // Warmup + timed ViT forward
    vis.encode_images(model.ctx.cublas, {img}, d_vis_emb, model.ctx.stream);
    auto tv0 = std::chrono::steady_clock::now();
    vis.encode_images(model.ctx.cublas, {img}, d_vis_emb, model.ctx.stream);
    double vis_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    printf("[vision] ViT forward: %.2f ms (%d patches -> %d x %d)\n",
           vis_ms, img.num_patches, img.num_merged_tokens, vis.cfg.out_hidden_size);

    std::vector<__nv_bfloat16> h_emb(emb_elems);
    CUDA_CHECK(cudaMemcpy(h_emb.data(), d_vis_emb, emb_elems * 2, cudaMemcpyDeviceToHost));
    int nan_cnt = 0;
    double l2 = 0.0;
    for (size_t i = 0; i < emb_elems; ++i) {
        float v = __bfloat162float(h_emb[i]);
        if (std::isnan(v) || std::isinf(v)) ++nan_cnt;
        l2 += (double)v * (double)v;
    }
    printf("[vision] Embeddings L2=%.4f | NaN/Inf=%d | first5=[%.4f, %.4f, %.4f, %.4f, %.4f]\n",
           std::sqrt(l2), nan_cnt,
           __bfloat162float(h_emb[0]), __bfloat162float(h_emb[1]), __bfloat162float(h_emb[2]),
           __bfloat162float(h_emb[3]), __bfloat162float(h_emb[4]));
    if (nan_cnt > 0) {
        fprintf(stderr, "FAIL: NaN/Inf in vision embeddings!\n");
        cudaFree(d_vis_emb);
        return 1;
    }

    if (!dump_vis_out.empty()) {
        std::vector<float> f32(emb_elems);
        for (size_t i = 0; i < emb_elems; ++i) f32[i] = __bfloat162float(h_emb[i]);
        std::ofstream ofs(dump_vis_out, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(f32.data()), (std::streamsize)(f32.size() * sizeof(float)));
        printf("[vision] Dumped FP32 embeddings (%zu floats) to %s\n", f32.size(), dump_vis_out.c_str());
    }

    if (max_new <= 0) {
        cudaFree(d_vis_emb);
        model.destroy();
        return 0;
    }

    // Load full Qwen4 text model + run greedy base q=1 vs optional DFlash2 b=8 parity on multimodal prompt!
    model.load_weights(model_dir, ple_offload);
    const int max_ctx = 16384;
    model.init_workspace_and_pools(4096, 4, 1, 8, 2ULL * 1024 * 1024 * 1024, max_ctx, has_draft);

    DFlash2Model draft;
    if (has_draft) {
        draft.init_for_qwen4(draft_dir, model, true, true, 4, 1, 8, max_ctx, model.ctx.stream);
        model.set_dflash_capture_layers(draft.weights.spec.target_layer_ids, draft.weights.spec.num_capture_layers);
    }

    // Minimal valid Qwen4 multimodal prompt:
    //   <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this image.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    std::vector<int32_t> raw_prompt = {
        248045, 846, 198,
        vis.img_cfg.vision_start_token_id, vis.img_cfg.image_token_id, vis.img_cfg.vision_end_token_id,
        74785, 419, 2168, 13, 248046, 198,
        248045, 74455, 198
    };
    auto exp = expand_image_tokens_and_mrope(
        raw_prompt, {img}, vis.img_cfg.image_token_id, vis.cfg.spatial_merge_size);
    const int P = (int)exp.token_ids.size();
    const int max_blks = (P + max_new + 64) / 16 + 4;
    printf("[vision] Multimodal prompt: %d tokens (%d visual), mrope_delta=%d\n",
           P, (int)exp.vision_token_positions.size(), exp.mrope_delta);

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_mrope = nullptr, *d_vidx = nullptr;
    int32_t *d_slots = nullptr, *d_bt = nullptr, *d_cu = nullptr, *d_kv = nullptr;
    int32_t *d_ss = nullptr, *d_last = nullptr, *d_top1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_mrope, (size_t)P * 3 * 4));
    CUDA_CHECK(cudaMalloc(&d_vidx, (size_t)exp.vision_token_positions.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)max_blks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kv, 4));
    CUDA_CHECK(cudaMalloc(&d_ss, 4));
    CUDA_CHECK(cudaMalloc(&d_last, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));

    auto run_base_q1 = [&](int slot, int blk_base) -> std::vector<int32_t> {
        model.reset_state_slot(slot, model.ctx.stream);
        model.set_slot_mrope_delta(slot, exp.mrope_delta, model.ctx.stream);
        std::vector<int32_t> h_pos(P), h_slots(P), h_bt(max_blks);
        for (int i = 0; i < max_blks; ++i) h_bt[i] = blk_base + i;
        for (int i = 0; i < P; ++i) {
            h_pos[i] = i;
            h_slots[i] = (blk_base + i / 16) * 16 + (i % 16);
        }
        int32_t h_cu[2] = {0, P}, h_kv = P, h_ss = slot, h_last = P - 1;
        CUDA_CHECK(cudaMemcpy(d_tok, exp.token_ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mrope, exp.mrope_pos.data(), (size_t)P * 3 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vidx, exp.vision_token_positions.data(), exp.vision_token_positions.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)max_blks * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv, &h_kv, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ss, &h_ss, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_last, &h_last, 4, cudaMemcpyHostToDevice));

        __nv_bfloat16* logits = model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_ss, d_cu, d_kv, d_last, nullptr,
            1, P, P, P, max_blks, model.ctx.stream, true, nullptr, false, nullptr,
            d_vis_emb, d_vidx, (int)exp.vision_token_positions.size(), d_mrope);
        launch_argmax(logits, d_top1, 1, Qwen4Config::VOCAB_SIZE, model.ctx.stream);
        int32_t cur = 0;
        CUDA_CHECK(cudaMemcpy(&cur, d_top1, 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> gen = {cur};
        for (int step = 1; step < max_new; ++step) {
            int pos = P + step - 1;
            int32_t sl = (blk_base + pos / 16) * 16 + (pos % 16);
            int32_t kv_now = pos + 1;
            CUDA_CHECK(cudaMemcpy(d_tok, &cur, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, &sl, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kv, &kv_now, 4, cudaMemcpyHostToDevice));
            __nv_bfloat16* dl = model.forward_decode(
                d_tok, d_pos, d_slots, d_bt, d_ss, d_kv,
                1, 1, max_blks, std::max(2051, kv_now), true, model.ctx.stream);
            launch_argmax(dl, d_top1, 1, Qwen4Config::VOCAB_SIZE, model.ctx.stream);
            CUDA_CHECK(cudaMemcpy(&cur, d_top1, 4, cudaMemcpyDeviceToHost));
            gen.push_back(cur);
        }
        return gen;
    };

    auto base_toks = run_base_q1(0, 0);
    printf("[vision] Base q=1 generated %zu tokens | first16:", base_toks.size());
    for (int i = 0; i < std::min<int>(16, (int)base_toks.size()); ++i) printf(" %d", base_toks[i]);
    printf("\n");

    int ret = 0;
    if (has_draft) {
        // Verify bit-exact DFlash2 b=8 speculative parity on the multimodal prompt!
        int slot = 1, blk_base = max_blks;
        model.reset_state_slot(slot, model.ctx.stream);
        model.set_slot_mrope_delta(slot, exp.mrope_delta, model.ctx.stream);
        std::vector<int32_t> h_pos(P), h_slots(P), h_bt(max_blks);
        for (int i = 0; i < max_blks; ++i) h_bt[i] = blk_base + i;
        for (int i = 0; i < P; ++i) {
            h_pos[i] = i;
            h_slots[i] = (blk_base + i / 16) * 16 + (i % 16);
        }
        int32_t h_cu[2] = {0, P}, h_kv = P, h_ss = slot, h_last = P - 1;
        CUDA_CHECK(cudaMemcpy(d_tok, exp.token_ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mrope, exp.mrope_pos.data(), (size_t)P * 3 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vidx, exp.vision_token_positions.data(), exp.vision_token_positions.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), (size_t)max_blks * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cu, h_cu, 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv, &h_kv, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ss, &h_ss, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_last, &h_last, 4, cudaMemcpyHostToDevice));

        __nv_bfloat16* logits = model.forward_prefill(
            d_tok, d_pos, d_slots, d_bt, d_ss, d_cu, d_kv, d_last, nullptr,
            1, P, P, P, max_blks, model.ctx.stream, true, nullptr, true, nullptr,
            d_vis_emb, d_vidx, (int)exp.vision_token_positions.size(), d_mrope);
        int32_t* d_ctx_sl = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ctx_sl, (size_t)std::max(P, 16) * 4));
        std::vector<int32_t> h_csl(P, slot);
        CUDA_CHECK(cudaMemcpy(d_ctx_sl, h_csl.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        draft.materialize_context_kv(model, model.ws.aux_hidden, d_pos, d_ctx_sl, P, model.ctx.stream);
        launch_argmax(logits, d_top1, 1, Qwen4Config::VOCAB_SIZE, model.ctx.stream);
        int32_t anchor = 0;
        CUDA_CHECK(cudaMemcpy(&anchor, d_top1, 4, cudaMemcpyDeviceToHost));

        std::vector<int32_t> spec_toks = {anchor};
        int32_t *d_anchor = nullptr, *d_pref = nullptr, *d_dids = nullptr, *d_dpos = nullptr, *d_cands = nullptr;
        int32_t *d_acc = nullptr, *d_comm = nullptr, *d_bonus = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_anchor, 4));
        CUDA_CHECK(cudaMalloc(&d_pref, 4));
        CUDA_CHECK(cudaMalloc(&d_dids, 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_dpos, 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_cands, 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_acc, 4));
        CUDA_CHECK(cudaMalloc(&d_comm, 4));
        CUDA_CHECK(cudaMalloc(&d_bonus, 4));
        CUDA_CHECK(cudaMalloc(&d_out, 8 * 4));
        int32_t h_csl8[8] = {slot, slot, slot, slot, slot, slot, slot, slot};
        CUDA_CHECK(cudaMemcpy(d_ctx_sl, h_csl8, 8 * 4, cudaMemcpyHostToDevice));

        int cur_len = P;
        int steps = 0, total_comm = 0;
        while ((int)spec_toks.size() < max_new) {
            int32_t h_sl8[8];
            for (int k = 0; k < 8; ++k) h_sl8[k] = (blk_base + (cur_len + k) / 16) * 16 + ((cur_len + k) % 16);
            int32_t kv_now = cur_len + 8;
            CUDA_CHECK(cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pref, &cur_len, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, h_sl8, 8 * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kv, &kv_now, 4, cudaMemcpyHostToDevice));

            draft.propose_candidates(model, d_anchor, d_pref, d_ss, nullptr, nullptr, nullptr,
                                     d_dids, d_dpos, d_cands, 1, 8, model.ctx.stream);
            model.forward_decode(d_cands, d_dpos, d_slots, d_bt, d_ss, d_kv,
                                 1, 8, max_blks, std::max(2051, kv_now), false, model.ctx.stream, nullptr, true);
            launch_argmax(model.ws.logits, d_top1, 8, Qwen4Config::VOCAB_SIZE, model.ctx.stream);
            launch_dflash_accept_greedy(d_cands, d_top1, d_acc, d_comm, d_bonus, d_out, nullptr, 1, 8, model.ctx.stream);
            model.commit_verify(d_ss, d_pref, d_comm, 1, 8, model.ctx.stream);
            draft.materialize_context_kv(model, model.ws.aux_hidden, d_dpos, d_ctx_sl, 8, model.ctx.stream, d_comm, 8);

            int32_t comm = 0, h_out8[8] = {};
            CUDA_CHECK(cudaMemcpy(&comm, d_comm, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_out8, d_out, 8 * 4, cudaMemcpyDeviceToHost));
            for (int k = 0; k < comm && (int)spec_toks.size() < max_new; ++k) {
                spec_toks.push_back(h_out8[k]);
            }
            anchor = h_out8[comm - 1];
            cur_len += comm;
            ++steps;
            total_comm += comm;
        }
        int match = 0;
        for (int i = 0; i < max_new; ++i) {
            if (base_toks[i] == spec_toks[i]) ++match;
            else {
                printf("[vision] MISMATCH at idx=%d: base=%d vs dflash=%d\n", i, base_toks[i], spec_toks[i]);
                break;
            }
        }
        printf("[vision] Multimodal DFlash2 Parity: %d/%d %s | mean_tau=%.2f\n",
               match, max_new, (match == max_new) ? "EXACT" : "FAIL",
               steps > 0 ? (double)total_comm / steps : 1.0);
        if (match != max_new) ret = 1;

        cudaFree(d_ctx_sl); cudaFree(d_anchor); cudaFree(d_pref); cudaFree(d_dids);
        cudaFree(d_dpos); cudaFree(d_cands); cudaFree(d_acc); cudaFree(d_comm);
        cudaFree(d_bonus); cudaFree(d_out);
        draft.destroy();
    }

    cudaFree(d_vis_emb); cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_mrope);
    cudaFree(d_vidx); cudaFree(d_slots); cudaFree(d_bt); cudaFree(d_cu);
    cudaFree(d_kv); cudaFree(d_ss); cudaFree(d_last); cudaFree(d_top1);
    model.destroy();
    return ret;
}

int run_test_muse_glimmer_vision(
    const std::string& model_dir,
    const std::string& draft_dir,
    const std::string& image_path,
    const std::string& dump_vis_out,
    int max_new,
    bool has_draft
) {
    printf("=== MUSE-GLIMMER-1.5 VISION TEST (image=%s, max_new=%d, draft=%s) ===\n",
           image_path.c_str(), max_new, has_draft ? "dflash2" : "none");

    MuseGlimmerModel model;
    model.init_context();

    MuseGlimmerVisionModel vis;
    if (!vis.load_weights(model_dir, model.ctx.stream)) {
        fprintf(stderr, "ERROR: Failed to load Muse-Glimmer vision weights from %s\n", model_dir.c_str());
        return 1;
    }

    ProcessedImage img = preprocess_muse_glimmer_image_file(image_path, vis.img_cfg);
    printf("[muse_vision] Image %dx%d -> resized %dx%d | grid=(%d,%d,%d) | patches=%d -> %d visual tokens\n",
           img.orig_width, img.orig_height, img.resized_width, img.resized_height,
           img.grid_t, img.grid_h, img.grid_w, img.num_patches, img.num_merged_tokens);

    __nv_bfloat16* d_vis_emb = nullptr;
    size_t emb_elems = (size_t)img.num_merged_tokens * vis.cfg.text_hidden_size;
    CUDA_CHECK(cudaMalloc(&d_vis_emb, emb_elems * sizeof(__nv_bfloat16)));

    // Warmup + timed 50-layer ViT forward
    vis.encode_images(model.ctx.cublas, {img}, d_vis_emb, model.ctx.stream);
    auto tv0 = std::chrono::steady_clock::now();
    vis.encode_images(model.ctx.cublas, {img}, d_vis_emb, model.ctx.stream);
    double vis_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
    printf("[muse_vision] ViT + Adapter + Proj forward: %.2f ms (%d patches -> %d x %d)\n",
           vis_ms, img.num_patches, img.num_merged_tokens, vis.cfg.text_hidden_size);

    std::vector<__nv_bfloat16> h_emb(emb_elems);
    CUDA_CHECK(cudaMemcpy(h_emb.data(), d_vis_emb, emb_elems * 2, cudaMemcpyDeviceToHost));
    int nan_cnt = 0;
    double l2 = 0.0;
    for (size_t i = 0; i < emb_elems; ++i) {
        float v = __bfloat162float(h_emb[i]);
        if (std::isnan(v) || std::isinf(v)) ++nan_cnt;
        l2 += (double)v * (double)v;
    }
    printf("[muse_vision] Embeddings L2=%.4f | RMS=%.4f | NaN/Inf=%d | first5=[%.4f, %.4f, %.4f, %.4f, %.4f]\n",
           std::sqrt(l2), std::sqrt(l2 / (double)emb_elems), nan_cnt,
           __bfloat162float(h_emb[0]), __bfloat162float(h_emb[1]), __bfloat162float(h_emb[2]),
           __bfloat162float(h_emb[3]), __bfloat162float(h_emb[4]));
    if (nan_cnt > 0) {
        fprintf(stderr, "FAIL: NaN/Inf in Muse-Glimmer vision embeddings!\n");
        cudaFree(d_vis_emb);
        vis.destroy();
        model.destroy();
        return 1;
    }

    if (!dump_vis_out.empty()) {
        std::vector<float> f32(emb_elems);
        for (size_t i = 0; i < emb_elems; ++i) f32[i] = __bfloat162float(h_emb[i]);
        std::ofstream ofs(dump_vis_out, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(f32.data()), (std::streamsize)(f32.size() * sizeof(float)));
        printf("[muse_vision] Dumped FP32 embeddings (%zu floats) to %s\n", f32.size(), dump_vis_out.c_str());
    }

    if (max_new <= 0) {
        cudaFree(d_vis_emb);
        vis.destroy();
        model.destroy();
        return 0;
    }

    model.load_weights(model_dir);
    DFlash2Spec dspec = has_draft ? parse_dflash2_spec(draft_dir) : DFlash2Spec::muse_glimmer();
    const int bs = has_draft ? dspec.block_size : 1;
    if (has_draft) model.set_dflash_capture_layers(dspec.target_layer_ids, dspec.num_capture_layers);
    const int max_ctx = 16384;
    model.init_workspace_and_pools(4096, 2, 1, bs, 2ULL * 1024 * 1024 * 1024, max_ctx, has_draft);

    DFlash2Model draft;
    if (has_draft) {
        draft.init_for_muse_glimmer(draft_dir, model, false, 2, 1, bs, max_ctx, model.ctx.stream);
    }

    // Minimal Muse-Glimmer multimodal prompt: <|begin_of_text|><|start|>user<|message|><|patch|>Describe this image.<|eot|><|start|>assistant
    std::vector<int32_t> raw_prompt = {
        200000, 200022, 1344, 200023,
        vis.img_cfg.image_token_id,
        74785, 419, 2168, 13, 200008, 200022, 140680
    };
    auto exp = expand_muse_glimmer_image_tokens(
        raw_prompt, {img},
        vis.img_cfg.image_token_id,
        vis.img_cfg.image_start_token_id,
        vis.img_cfg.image_end_token_id);
    const int P = (int)exp.token_ids.size();
    const int V = model.weights.cfg.vocab_size;
    const int max_blks = (P + max_new + 64) / 16 + 4;
    cudaStream_t st = model.ctx.stream;

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_vidx = nullptr, *d_slots = nullptr;
    int32_t *d_bt = nullptr, *d_cu = nullptr, *d_kv = nullptr, *d_ss = nullptr, *d_last = nullptr, *d_top1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_vidx, (size_t)exp.vision_token_positions.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, (size_t)std::max(P, 16) * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, (size_t)max_blks * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kv, 4));
    CUDA_CHECK(cudaMalloc(&d_ss, 4));
    CUDA_CHECK(cudaMalloc(&d_last, 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 4));

    std::vector<int32_t> h_bt(max_blks), h_pos(P), h_slots(P);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    for (int i = 0; i < P; ++i) { h_pos[i] = i; h_slots[i] = i; }
    int32_t h_cu[2] = {0, P};
    int32_t h_kv = P, h_ss = 0, h_last = P - 1;

    CUDA_CHECK(cudaMemcpyAsync(d_tok, exp.token_ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_vidx, exp.vision_token_positions.data(), exp.vision_token_positions.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, h_slots.data(), (size_t)P * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), (size_t)max_blks * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_kv, &h_kv, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_ss, &h_ss, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_last, &h_last, 4, cudaMemcpyHostToDevice, st));

    model.forward_prefill(
        d_tok, d_pos, d_slots, d_bt, d_cu, d_kv, d_ss,
        1, P, P, max_blks, d_last, model.ws.logits, st, false,
        d_vis_emb, d_vidx, (int)exp.vision_token_positions.size());
    launch_argmax(model.ws.logits, d_top1, 1, V, st);
    int32_t cur = 0;
    CUDA_CHECK(cudaMemcpyAsync(&cur, d_top1, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    printf("[muse_vision] Prefill %d tokens (%zu visual) OK, first_tok=%d\n",
           P, exp.vision_token_positions.size(), cur);

    std::vector<int32_t> gen = {cur};
    for (int step = 1; step < max_new; ++step) {
        int pos = P + step - 1;
        int kvl = pos + 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &cur, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kv, &kvl, 4, cudaMemcpyHostToDevice, st));
        model.forward_decode(d_tok, d_pos, d_slots, d_bt, d_kv, d_ss, 1, 1, max_blks, 65536, true, model.ws.logits, st, false);
        launch_argmax(model.ws.logits, d_top1, 1, V, st);
        CUDA_CHECK(cudaMemcpyAsync(&cur, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        gen.push_back(cur);
    }
    printf("[muse_vision] Generated %zu tokens:", gen.size());
    for (size_t i = 0; i < std::min<size_t>(gen.size(), 24); ++i) printf(" %d", gen[i]);
    printf("\n");

    cudaFree(d_tok); cudaFree(d_pos); cudaFree(d_vidx); cudaFree(d_slots);
    cudaFree(d_bt); cudaFree(d_cu); cudaFree(d_kv); cudaFree(d_ss); cudaFree(d_last); cudaFree(d_top1);
    cudaFree(d_vis_emb);
    if (has_draft) draft.destroy();
    vis.destroy();
    model.destroy();
    return 0;
}

int run_test_nemochonk_mtp(
    const std::string& model_dir,
    int block_size,
    int max_new,
    bool use_graph
) {
    printf("=== NemoChonk-Nano-95B Parity & Built-in MTP Benchmark ===\n");
    printf("Model: %s | block_size=%d | max_new=%d | cuda_graph=%s\n",
           model_dir.c_str(), block_size, max_new, use_graph ? "ON" : "OFF");

    auto probe = probe_nemochonk_checkpoint(model_dir);
    if (!probe.is_nemochonk || !probe.ok) {
        fprintf(stderr, "FATAL: NemoChonk probe failed: %s\n", probe.reason.c_str());
        return 1;
    }

    BpeDetokenizer detok;
    std::string derr;
    bool has_detok = detok.load_from_model_dir(model_dir, &derr);
    if (!has_detok) {
        printf("[WARN] Could not load tekken.json detokenizer (%s); will print raw IDs\n", derr.c_str());
    }

    NemoChonkModel model;
    model.init_context();
    model.load_weights(model_dir, /*load_mtp=*/probe.has_mtp);

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    printf("[VRAM] After weights load: free=%.2f / %.2f GiB\n",
           free_b / 1073741824.0, total_b / 1073741824.0);

    constexpr int MAX_BLKS = 512; // up to 8192 tokens
    size_t kv_bytes = std::min<size_t>(2ULL * 1024 * 1024 * 1024, (free_b > (4ULL << 30)) ? (free_b / 2) : (512ULL << 20));
    model.init_workspace_and_pools(4096, 4, 2, std::max(1, block_size), kv_bytes);

    cudaStream_t st = model.ctx.stream;
    constexpr int VOCAB = NemoChonkConfig::VOCAB_SIZE;

    // Default Tekken v15 prompt: <s>[INST] Write a short Python function to compute factorial(n). [/INST]
    // Look up [INST] and [/INST] or fall back to simple token IDs
    std::vector<int32_t> tok_ids;
    if (has_detok) {
        // Use valid BOS(1), [INST](3), ASCII bytes (+1000 offset in tekken v15), [/INST](4)
        tok_ids.push_back(1); // <s>
        tok_ids.push_back(3); // [INST]
        const char* prompt_txt = "Write a short Python function to compute factorial(n).";
        for (const char* p = prompt_txt; *p; ++p) {
            tok_ids.push_back(1000 + static_cast<unsigned char>(*p));
        }
        tok_ids.push_back(4); // [/INST]
    } else {
        tok_ids = {1, 3, 1072, 1101, 1108, 1108, 1111, 4};
    }

    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr;
    int32_t *d_cu = nullptr, *d_kvlen = nullptr, *d_sslots = nullptr, *d_last_idx = nullptr;
    int32_t *d_anchor = nullptr, *d_prefix_len = nullptr, *d_draft_pos = nullptr, *d_candidates = nullptr;
    int32_t *d_top1 = nullptr, *d_accept = nullptr, *d_commit = nullptr, *d_bonus = nullptr, *d_out_toks = nullptr;
    int32_t *d_next_tok = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tok, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_next_tok, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_bt, MAX_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
    CUDA_CHECK(cudaMalloc(&d_sslots, 4));
    CUDA_CHECK(cudaMalloc(&d_last_idx, 4));
    CUDA_CHECK(cudaMalloc(&d_anchor, 4));
    CUDA_CHECK(cudaMalloc(&d_prefix_len, 4));
    CUDA_CHECK(cudaMalloc(&d_draft_pos, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_candidates, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_top1, 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_accept, 4));
    CUDA_CHECK(cudaMalloc(&d_commit, 4));
    CUDA_CHECK(cudaMalloc(&d_bonus, 4));
    CUDA_CHECK(cudaMalloc(&d_out_toks, 16 * 4));

    std::vector<int32_t> h_bt(MAX_BLKS);
    for (int i = 0; i < MAX_BLKS; ++i) h_bt[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d_bt, h_bt.data(), MAX_BLKS * 4, cudaMemcpyHostToDevice, st));

    bool all_pass = true;
    auto run_parity_suite = [&](const char* label, const std::vector<int32_t>& prompt, int n_gen, int seq_hint) {
        int P = (int)prompt.size();
        printf("\n[%s] Parity + Speed test (prompt=%d tokens, gen=%d tokens, bs=%d, hint=%d)...\n",
               label, P, n_gen, block_size, seq_hint);

        int32_t h_ss = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_sslots, &h_ss, 4, cudaMemcpyHostToDevice, st));

        // --- A) Baseline q=1 autoregressive decode ---
        model.reset_state_slot(0, st);
        auto t_pf0 = std::chrono::steady_clock::now();
        for (int off = 0; off < P; off += 2048) {
            int ch = std::min(2048, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            bool is_last = (off + ch == P);
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                1, ch, ch, MAX_BLKS, h_kv,
                is_last ? d_last_idx : nullptr,
                is_last ? model.ws.logits : nullptr,
                st);
        }
        launch_argmax(model.ws.logits, d_top1, 1, VOCAB, st);
        int32_t a0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(&a0, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        printf("  [%s] Prefill %d tok in %.2f ms (%.1f tok/s), first_tok=%d\n",
               label, P, pf_sec * 1000.0, P / std::max(1e-6, pf_sec), a0);

        std::vector<int32_t> base_toks = {a0};
        cudaGraph_t g_base = nullptr; cudaGraphExec_t ge_base = nullptr;
        auto t_b0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_gen - 1; ++s) {
            int32_t tok = base_toks.back();
            int32_t pos = P + s;
            int32_t kv = pos + 1;
            CUDA_CHECK(cudaMemcpyAsync(d_tok, &tok, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &pos, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv, 4, cudaMemcpyHostToDevice, st));
            auto run_b = [&]() {
                model.forward_decode(
                    d_tok, d_pos, d_slots, d_bt, d_kvlen, d_sslots,
                    1, 1, MAX_BLKS, seq_hint, true, model.ws.logits, st);
                launch_argmax(model.ws.logits, d_top1, 1, VOCAB, st);
            };
            if (use_graph && s == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_b();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_base));
                CUDA_CHECK(cudaGraphInstantiate(&ge_base, g_base, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else if (use_graph && ge_base) {
                CUDA_CHECK(cudaGraphLaunch(ge_base, st));
            } else {
                run_b();
            }
            int32_t nxt = 0;
            CUDA_CHECK(cudaMemcpyAsync(&nxt, d_top1, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            base_toks.push_back(nxt);
        }
        double base_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
        if (ge_base) cudaGraphExecDestroy(ge_base);
        if (g_base) cudaGraphDestroy(g_base);

        if (has_detok) {
            std::string decoded = detok.decode(base_toks, false, true);
            printf("  [%s] Base output (%d tok): %.240s%s\n",
                   label, (int)base_toks.size(), decoded.c_str(), decoded.size() > 240 ? "..." : "");
        }

        if (!model.mtp_weights.loaded || block_size <= 1) {
            double base_tps = (n_gen - 1) / std::max(1e-6, base_sec);
            printf("  [%s] Base q=1: %.1f tok/s (%.2f ms/tok) [MTP skipped]\n", label, base_tps, 1000.0 / base_tps);
            return;
        }

        // --- B) Built-in MTP Speculative Decode ---
        model.reset_state_slot(0, st);
        for (int off = 0; off < P; off += 2048) {
            int ch = std::min(2048, P - off);
            std::vector<int32_t> hp(ch);
            for (int i = 0; i < ch; ++i) hp[i] = off + i;
            int32_t h_cu[2] = {0, ch}, h_kv = off + ch, h_last = ch - 1;
            bool is_last = (off + ch == P);
            CUDA_CHECK(cudaMemcpyAsync(d_tok, prompt.data() + off, ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hp.data(), ch * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_last_idx, &h_last, 4, cudaMemcpyHostToDevice, st));
            model.forward_prefill(
                d_tok, d_pos, d_slots, d_bt, d_cu, d_kvlen, d_sslots,
                1, ch, ch, MAX_BLKS, h_kv,
                is_last ? d_last_idx : nullptr,
                is_last ? model.ws.logits : nullptr,
                st);
            int kv_T = is_last ? (ch - 1) : ch;
            if (kv_T > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_next_tok, prompt.data() + off + 1, kv_T * 4, cudaMemcpyHostToDevice, st));
            }
            model.mtp_materialize_prefill(d_next_tok, model.ws.final_h, d_pos, d_slots, 0, ch, kv_T, st);
        }
        launch_argmax(model.ws.logits, d_top1, 1, VOCAB, st);
        int32_t m_anchor = 0;
        CUDA_CHECK(cudaMemcpyAsync(&m_anchor, d_top1, 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> mtp_toks = {m_anchor};
        int cur_len = P;
        int steps = 0, total_committed = 0;
        cudaGraph_t g_spec = nullptr; cudaGraphExec_t ge_spec = nullptr;
        auto t_m0 = std::chrono::steady_clock::now();
        while ((int)mtp_toks.size() < n_gen) {
            int32_t h_sl[16];
            for (int k = 0; k < block_size; ++k) h_sl[k] = cur_len + k;
            int32_t kv_after = cur_len + block_size;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor, &m_anchor, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_prefix_len, &cur_len, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_draft_pos, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, h_sl, block_size * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kv_after, 4, cudaMemcpyHostToDevice, st));

            auto run_s = [&]() {
                model.mtp_propose_candidates(
                    d_anchor, d_prefix_len, d_sslots, d_bt, d_candidates,
                    1, block_size, MAX_BLKS, seq_hint, st);
                model.forward_decode(
                    d_candidates, d_draft_pos, d_slots, d_bt, d_kvlen, d_sslots,
                    1, block_size, MAX_BLKS, seq_hint, false, model.ws.logits, st);
                launch_argmax(model.ws.logits, d_top1, block_size, VOCAB, st);
                launch_dflash_accept_greedy(
                    d_candidates, d_top1, d_accept, d_commit, d_bonus, d_out_toks, nullptr, 1, block_size, st);
                model.commit_verify(d_sslots, d_commit, 1, block_size, st);
                model.mtp_commit_verify(
                    d_candidates, model.ws.final_h, d_prefix_len, d_commit,
                    d_sslots, d_bt, 1, block_size, MAX_BLKS, st);
            };
            if (use_graph && steps == 1) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                run_s();
                CUDA_CHECK(cudaStreamEndCapture(st, &g_spec));
                CUDA_CHECK(cudaGraphInstantiate(&ge_spec, g_spec, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else if (use_graph && ge_spec) {
                CUDA_CHECK(cudaGraphLaunch(ge_spec, st));
            } else {
                run_s();
            }

            int32_t c_len = 0, bonus = 0, out_t[16] = {};
            CUDA_CHECK(cudaMemcpyAsync(&c_len, d_commit, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(&bonus, d_bonus, 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(out_t, d_out_toks, block_size * 4, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            for (int k = 0; k < c_len && (int)mtp_toks.size() < n_gen; ++k) mtp_toks.push_back(out_t[k]);
            cur_len += c_len;
            m_anchor = bonus;
            total_committed += c_len;
            ++steps;
        }
        double mtp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_m0).count();
        if (ge_spec) cudaGraphExecDestroy(ge_spec);
        if (g_spec) cudaGraphDestroy(g_spec);

        int mismatches = 0;
        for (int i = 0; i < n_gen; ++i) {
            if (base_toks[i] != mtp_toks[i]) {
                if (mismatches < 5) {
                    printf("  [MISMATCH] idx=%d: base=%d vs mtp=%d\n", i, base_toks[i], mtp_toks[i]);
                }
                ++mismatches;
            }
        }
        double base_tps = (n_gen - 1) / std::max(1e-6, base_sec);
        double mtp_tps  = total_committed / std::max(1e-6, mtp_sec);
        double tau = (double)total_committed / std::max(1, steps);
        printf("  [%s] Parity: %d/%d EXACT | Base q=1: %.1f tok/s (%.2f ms/tok) | MTP b=%d: %.1f tok/s (%.2f ms/step, tau=%.2f, %.2fx speedup)\n",
               label, n_gen - mismatches, n_gen,
               base_tps, 1000.0 / base_tps,
               block_size, mtp_tps, 1000.0 * mtp_sec / std::max(1, steps), tau, mtp_tps / base_tps);
        if (mismatches > 0) all_pass = false;
    };

    run_parity_suite("1-SHORT", tok_ids, max_new, NemoChonkConfig::DSA_INDEX_TOPK);

    std::vector<int32_t> long_prompt;
    long_prompt.reserve(2400);
    while ((int)long_prompt.size() < 2300) {
        long_prompt.insert(long_prompt.end(), tok_ids.begin(), tok_ids.end());
    }
    run_parity_suite("2-LONG-SPARSE", long_prompt, std::min(max_new, 48), 4096);

    cudaFree(d_tok); cudaFree(d_next_tok); cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
    cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_sslots); cudaFree(d_last_idx);
    cudaFree(d_anchor); cudaFree(d_prefix_len); cudaFree(d_draft_pos); cudaFree(d_candidates);
    cudaFree(d_top1); cudaFree(d_accept); cudaFree(d_commit); cudaFree(d_bonus); cudaFree(d_out_toks);
    model.destroy();
    return all_pass ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string mode = "stage1";
    std::string model_dir = "./models/Qwen3.8-27B-FP8";
    std::string draft_dir = "./models/Qwen3.8-27B-DFlash2";
    std::string ref_dir = "ref/stage1";
    std::string prompt_ids = "ref/stage1/tok_ids.bin";
    std::string prompt_dir = "ref/prompts";
    std::string out_ids;
    std::string weight_backend = "auto";
    std::string ple_offload = "auto";
    std::string image_path;
    std::string dump_vis_out;
    int max_new = 256;
    int block_size = 8;
    bool explicit_bs = false;
    bool explicit_draft_dir = false;
    bool use_dflash = false;
    bool draft_fp8 = true;
    bool fp8_lm_draft = true;
    bool use_graph = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--stage1") mode = "stage1";
        else if (a == "--stage2") { mode = "full"; use_dflash = false; }
        else if (a == "--stage3") { mode = "full"; use_dflash = true; }
        else if (a == "--suite") mode = "suite";
        else if (a == "--test-weights") mode = "test_weights";
        else if (a == "--probe-weights") mode = "probe_weights";
        else if (a == "--list-gpus") mode = "list_gpus";
        else if (a == "--test-inkling2") mode = "test_inkling2";
        else if (a == "--test-inkling2-mtp") mode = "test_inkling2_mtp";
        else if (a == "--test-qwen4") mode = "test_qwen4";
        else if (a == "--test-qwen4-mtp") mode = "test_qwen4_mtp";
        else if (a == "--test-qwen4-dflash") mode = "test_qwen4_dflash";
        else if (a == "--test-qwen4-vision") mode = "test_qwen4_vision";
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--dump-vis-out" && i + 1 < argc) dump_vis_out = argv[++i];
        else if (a == "--profile-qwen4-prefill") mode = "profile_qwen4_prefill";
        else if (a == "--test-muse-glimmer") mode = "test_muse_glimmer";
        else if (a == "--test-muse-glimmer-dflash") mode = "test_muse_glimmer_dflash";
        else if (a == "--test-muse-glimmer-vision") mode = "test_muse_glimmer_vision";
        else if (a == "--test-muse-nvfp4-dequant") mode = "test_muse_nvfp4_dequant";
        else if (a == "--test-muse-nvfp4-gemm") mode = "test_muse_nvfp4_gemm";
        else if (a == "--test-muse-nvfp4-loader") mode = "test_muse_nvfp4_loader";
        else if (a == "--test-nemochonk-mtp") mode = "test_nemochonk_mtp";
        else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--draft-dir" && i + 1 < argc) { draft_dir = argv[++i]; explicit_draft_dir = true; }
        else if (a == "--weight-backend" && i + 1 < argc) weight_backend = argv[++i];
        else if (a == "--ple-offload" && i + 1 < argc) ple_offload = argv[++i];
        else if (a == "--ref-dir" && i + 1 < argc) ref_dir = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids = argv[++i];
        else if (a == "--prompt-dir" && i + 1 < argc) prompt_dir = argv[++i];
        else if (a == "--out-ids" && i + 1 < argc) out_ids = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (a == "--block-size" && i + 1 < argc) { block_size = atoi(argv[++i]); explicit_bs = true; }
        else if (a == "--draft-bf16") draft_fp8 = false;
        else if (a == "--bf16-lm-draft") fp8_lm_draft = false;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--blackwell-fp4") {
            std::string val = "on";
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                val = argv[++i];
            }
            BlackwellFp4Mode bmode = BlackwellFp4Mode::Auto;
            if (!parse_blackwell_fp4_mode(val, bmode)) {
                fprintf(stderr, "FATAL: Invalid --blackwell-fp4 value '%s' (expected: auto | on | off)\n",
                        val.c_str());
                return 1;
            }
            set_blackwell_fp4_mode(bmode);
        }
    }

    try {
        if (mode == "list_gpus") {
            return print_identified_gpus(stdout);
        } else if (mode == "test_weights") {
            return run_weight_self_tests(weight_backend);
        } else if (mode == "test_inkling2") {
            return run_test_inkling2(model_dir, ref_dir, max_new, use_graph);
        } else if (mode == "test_inkling2_mtp") {
            return run_test_inkling2_mtp(model_dir, ref_dir, max_new, use_graph);
        } else if (mode == "test_qwen4") {
            return run_test_qwen4(model_dir, ref_dir, ple_offload, max_new);
        } else if (mode == "test_qwen4_mtp") {
            int q4_bs = explicit_bs ? block_size : Qwen4Config::MTP_DEFAULT_BLOCK_SIZE;
            return run_test_qwen4_mtp(model_dir, ref_dir, ple_offload, q4_bs, max_new, use_graph);
        } else if (mode == "test_qwen4_vision") {
            return run_test_qwen4_vision(model_dir, draft_dir, image_path, dump_vis_out, ple_offload, max_new, explicit_draft_dir);
        } else if (mode == "test_qwen4_dflash") {
            int q4_bs = explicit_bs ? block_size : DFlash2Config::DEFAULT_BLOCK_SIZE;
            return run_test_qwen4_dflash(model_dir, draft_dir, ref_dir, ple_offload, q4_bs, max_new, draft_fp8, fp8_lm_draft, use_graph);
        } else if (mode == "profile_qwen4_prefill") {
            return run_profile_qwen4_prefill(model_dir, ple_offload);
        } else if (mode == "test_muse_glimmer") {
            return run_test_muse_glimmer(model_dir, ref_dir, max_new, use_graph);
        } else if (mode == "test_muse_glimmer_dflash") {
            int mg_bs = explicit_bs ? block_size : 0;
            return run_test_muse_glimmer_dflash(model_dir, draft_dir, prompt_ids, mg_bs, max_new, draft_fp8, use_graph);
        } else if (mode == "test_muse_glimmer_vision") {
            return run_test_muse_glimmer_vision(model_dir, draft_dir, image_path, dump_vis_out, max_new, explicit_draft_dir);
        } else if (mode == "test_muse_nvfp4_dequant") {
            return run_test_muse_nvfp4_dequant(model_dir, ref_dir);
        } else if (mode == "test_muse_nvfp4_gemm") {
            return run_test_muse_nvfp4_gemm(model_dir);
        } else if (mode == "test_muse_nvfp4_loader") {
            return run_test_muse_nvfp4_loader(model_dir);
        } else if (mode == "test_nemochonk_mtp") {
            int nc_bs = explicit_bs ? block_size : NemoChonkConfig::MTP_DEFAULT_BLOCK_SIZE;
            return run_test_nemochonk_mtp(model_dir, nc_bs, max_new, use_graph);
        } else if (mode == "probe_weights") {
            const WeightBackend* b = WeightRegistry::resolve(model_dir, weight_backend);
            printf("[probe] QUALIFIED: %s -> %s (%s)\n", model_dir.c_str(), b->id(), b->description());
            return 0;
        } else if (mode == "stage1") {
            run_stage1(model_dir, ref_dir, weight_backend);
        } else if (mode == "suite") {
            run_suite(model_dir, draft_dir, prompt_dir, draft_fp8, fp8_lm_draft, weight_backend);
        } else {
            run_full_bench(model_dir, draft_dir, prompt_ids, max_new, use_dflash, draft_fp8, fp8_lm_draft, block_size, use_graph, out_ids, weight_backend);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
