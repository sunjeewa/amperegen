#include "model/qwen4_mtp.hpp"
#include "kernels/bf16_gemm.cuh"
#include "kernels/kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace amperegen {

namespace {

struct MtpEventProf {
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

void Qwen4MTPModel::init(
    const std::string& model_dir,
    Qwen4Model& target,
    int max_slots,
    int max_bs,
    int max_block_size,
    int max_ctx_chunk,
    cudaStream_t stream
) {
    constexpr int H = Qwen4Config::HIDDEN_SIZE;       // 2048
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE; // 8192
    constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;    // 248320

    // 1) Load 1-layer BF16 MTP weights (~1.72 GB)
    load_qwen4_mtp_weights(model_dir, weights, stream);

    // 2) Allocate 1-layer paged FP8 KV + BF16 index_k_cache matching target.pools.num_kv_blocks
    pools.num_kv_blocks = target.pools.num_kv_blocks;
    pools.max_slots = max_slots;

    size_t kv_elems  = (size_t)pools.num_kv_blocks * Qwen4Config::KV_BLOCK_SIZE * Qwen4Config::ATTN_KV_DIM;
    size_t idx_elems = (size_t)pools.num_kv_blocks * Qwen4Config::GROUPS_PER_KV_BLOCK * Qwen4Config::INDEX_HEAD_DIM;
    size_t kv_bytes  = kv_elems * 2 + idx_elems * 2 + 8ULL * 1024 * 1024;
    pools.kv_arena.init(kv_bytes);

    pools.k_cache       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(kv_elems);
    pools.v_cache       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3>(kv_elems);
    pools.index_k_cache = pools.kv_arena.alloc_typed<__nv_bfloat16>(idx_elems);
    pools.d_k_ptr       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(1);
    pools.d_v_ptr       = pools.kv_arena.alloc_typed<__nv_fp8_e4m3*>(1);
    pools.d_idx_k_ptr   = pools.kv_arena.alloc_typed<__nv_bfloat16*>(1);
    CUDA_CHECK(cudaMemcpyAsync(pools.d_k_ptr, &pools.k_cache, sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_v_ptr, &pools.v_cache, sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pools.d_idx_k_ptr, &pools.index_k_cache, sizeof(void*), cudaMemcpyHostToDevice, stream));

    size_t st_bytes = (size_t)max_slots * (3 * Qwen4Config::INDEX_HEAD_DIM + HC_H) * 2 + 4ULL * 1024 * 1024;
    pools.state_arena.init(st_bytes);
    pools.index_k_tail = pools.state_arena.alloc_typed<__nv_bfloat16>((size_t)max_slots * 3 * Qwen4Config::INDEX_HEAD_DIM);
    pools.last_hc_pool = pools.state_arena.alloc_typed<__nv_bfloat16>((size_t)max_slots * HC_H);
    CUDA_CHECK(cudaMemsetAsync(pools.state_arena.base(), 0, pools.state_arena.used(), stream));

    // 3) Workspace (sub-chunked at 1024 tokens for KV-only prefill -> compact ~180 MB total!)
    ws.max_bs = max_bs;
    ws.max_block_size = max_block_size;
    int sub_chunk = std::min(std::max(max_ctx_chunk, max_bs * max_block_size), 1024);
    ws.max_ctx_chunk = sub_chunk;
    int max_host_chunk = std::max(max_ctx_chunk, sub_chunk);
    ws.qsa_score_cap_floats = std::max<size_t>((size_t)max_bs * 65536ULL, 262144ULL); // >= 1M ctx (262144 groups) per seq!

    size_t ws_bytes = 0;
    ws_bytes += (size_t)sub_chunk * (HC_H * 6 + H * 4 + Qwen4Config::HC_LOWRANK + Qwen4Config::ATTN_QKV_DIM + Qwen4Config::INDEX_QK_DIM) * 2;
    ws_bytes += (size_t)max_host_chunk * 2 * sizeof(int32_t); // d_pf_pos, d_pf_slot
    ws_bytes += 64 * 3 * sizeof(int32_t); // d_pf_cu_q, d_pf_kv_len
    ws_bytes += (size_t)max_bs * (HC_H + 4 + H + Qwen4Config::ATTN_Q_DIM * 3 + Qwen4Config::INDEX_Q_HEADS * 128) * 2;
    ws_bytes += ws.qsa_score_cap_floats * sizeof(float);
    ws_bytes += (size_t)max_bs * Qwen4Config::INDEX_GROUP_BUDGET * sizeof(int32_t);
    ws_bytes += (size_t)max_bs * Qwen4Config::ATTN_Q_HEADS * 64 * (256 + 2) * sizeof(float);
    ws_bytes += (size_t)max_bs * Qwen4Config::NUM_EXPERTS * sizeof(float);
    ws_bytes += (size_t)max_bs * Qwen4Config::TOP_K * (sizeof(int32_t) + sizeof(float));
    ws_bytes += (size_t)max_bs * (2 * Qwen4Config::SHARED_INTER + Qwen4Config::SHARED_INTER + H + 1) * 2;
    ws_bytes += (size_t)max_bs * Qwen4Config::TOP_K * Qwen4Config::MOE_INTER * 2;
    ws_bytes += (size_t)max_bs * Qwen4Config::TOP_K * H * sizeof(float);
    ws_bytes += (size_t)max_bs * (H + VOCAB + 3 * Qwen4Config::INDEX_HEAD_DIM) * 2;
    ws_bytes += (size_t)max_bs * (6 + 16) * sizeof(int32_t) + (size_t)max_bs * 16 * sizeof(float);
    ws_bytes += (size_t)max_bs * max_block_size * (HC_H * 2 + 3 * sizeof(int32_t)) + (size_t)max_bs * sizeof(int32_t);
    ws_bytes += (size_t)max_bs * max_block_size * 16 * (sizeof(int32_t) + sizeof(float));
    ws_bytes += 32ULL * 1024 * 1024;

    ws.arena.init(ws_bytes);

    ws.pf_hc_in     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_emb       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * H);
    ws.pf_emb_n     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * H);
    ws.pf_e_proj    = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * H);
    ws.pf_hn        = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_h_proj    = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_fused     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_hc_normed = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_hc_down   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * Qwen4Config::HC_LOWRANK);
    ws.pf_hc_up     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * HC_H);
    ws.pf_mixed     = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * H);
    ws.pf_qkv       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * Qwen4Config::ATTN_QKV_DIM);
    ws.pf_iqk       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)sub_chunk * Qwen4Config::INDEX_QK_DIM);

    ws.d_pf_pos    = ws.arena.alloc_typed<int32_t>(max_host_chunk);
    ws.d_pf_slot   = ws.arena.alloc_typed<int32_t>(max_host_chunk);
    ws.d_pf_cu_q   = ws.arena.alloc_typed<int32_t>(64 * 2);
    ws.d_pf_kv_len = ws.arena.alloc_typed<int32_t>(64);
    CUDA_CHECK(cudaHostAlloc(&ws.h_pf_pos, (size_t)max_host_chunk * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ws.h_pf_slot, (size_t)max_host_chunk * sizeof(int32_t), cudaHostAllocDefault));

    ws.cur_hc            = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * HC_H);
    ws.hc_inj            = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::HC_COUNT);
    ws.sub_out           = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * H);
    ws.hc_splitk_buf     = ws.arena.alloc_typed<float>(8 * 17 * 128);
    ws.hc_splitk_cnt     = ws.arena.alloc_typed<int32_t>(64);
    CUDA_CHECK(cudaMemsetAsync(ws.hc_splitk_cnt, 0, 64 * sizeof(int32_t), stream));
    ws.qsa_q             = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_gate          = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_attn_o        = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::ATTN_Q_DIM);
    ws.qsa_iq            = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::INDEX_Q_HEADS * 128);
    ws.qsa_score_scratch = ws.arena.alloc_typed<float>(ws.qsa_score_cap_floats);
    ws.qsa_top_groups    = ws.arena.alloc_typed<int32_t>((size_t)max_bs * Qwen4Config::INDEX_GROUP_BUDGET);
    ws.fa_splitk_out     = ws.arena.alloc_typed<float>((size_t)max_bs * Qwen4Config::ATTN_Q_HEADS * 64 * 256);
    ws.fa_splitk_lse     = ws.arena.alloc_typed<float>((size_t)max_bs * Qwen4Config::ATTN_Q_HEADS * 64 * 2);

    ws.router_logits   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::NUM_EXPERTS);
    ws.topk_ids_moe    = ws.arena.alloc_typed<int32_t>((size_t)max_bs * Qwen4Config::TOP_K);
    ws.topk_w_moe      = ws.arena.alloc_typed<float>((size_t)max_bs * Qwen4Config::TOP_K);
    ws.sh_gate_up      = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * 2 * Qwen4Config::SHARED_INTER);
    ws.sh_mid          = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::SHARED_INTER);
    ws.sh_down         = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * H);
    ws.sh_gate_logit   = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs);
    ws.moe_mid         = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * Qwen4Config::TOP_K * Qwen4Config::MOE_INTER);
    ws.moe_partial_f32 = ws.arena.alloc_typed<float>((size_t)max_bs * Qwen4Config::TOP_K * H);
    ws.moe_grp_buf     = ws.arena.alloc_typed<int32_t>((size_t)max_bs * Qwen4Config::TOP_K * 6);
    ws.lm_argmax_vals  = ws.arena.alloc_typed<float>(2048);
    ws.lm_argmax_idxs  = ws.arena.alloc_typed<int32_t>(2048);

    ws.final_mixed       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * H);
    ws.step_logits       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * VOCAB);
    ws.temp_index_k_tail = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * 3 * Qwen4Config::INDEX_HEAD_DIM);

    ws.cur_tok       = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.next_tok      = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.mtp_pos       = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.mtp_seq_len   = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.mtp_slot_map  = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.temp_slots    = ws.arena.alloc_typed<int32_t>(max_bs);
    ws.step_topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_bs * 16);
    ws.step_topk_vals= ws.arena.alloc_typed<float>((size_t)max_bs * 16);

    ws.commit_tok_ids  = ws.arena.alloc_typed<int32_t>((size_t)max_bs * max_block_size);
    ws.commit_hc       = ws.arena.alloc_typed<__nv_bfloat16>((size_t)max_bs * max_block_size * HC_H);
    ws.commit_pos      = ws.arena.alloc_typed<int32_t>((size_t)max_bs * max_block_size);
    ws.commit_slot_map = ws.arena.alloc_typed<int32_t>((size_t)max_bs * max_block_size);
    ws.active_lens     = ws.arena.alloc_typed<int32_t>(max_bs);

    int max_draft = std::max(1, max_block_size - 1);
    ws.topk_ids = ws.arena.alloc_typed<int32_t>((size_t)max_bs * max_draft * 16);
    ws.q_rows   = ws.arena.alloc_typed<float>((size_t)max_bs * max_draft * 16);

    // 4) Build draft-only quantized lm_head from target's BF16 lm_head, or share target's FP8 lm_head!
    const char* lm_mode_env = std::getenv("AMPEREGEN_QWEN4_MTP_LM_HEAD");
    std::string lm_mode = (lm_mode_env && lm_mode_env[0]) ? std::string(lm_mode_env) : std::string("int4");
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
    initialized = true;

    fprintf(stderr,
            "[qwen4_mtp] Ready: weights=%.2f GB | draft_lm=%s (%.2f GB) | KV+idx=%d blocks (%.2f GB) | ws=%.2f GB\n",
            (double)weights.arena.used() / 1e9,
            draft_lm_label, (double)draft_lm_arena.used() / 1e9,
            pools.num_kv_blocks, (double)pools.kv_arena.used() / 1e9,
            (double)ws.arena.used() / 1e9);
}

void Qwen4MTPModel::materialize_prefill(
    Qwen4Model& target,
    const int32_t* d_token_ids,
    const __nv_bfloat16* d_target_hc,
    const int32_t* h_block_table,
    const int32_t* d_block_table,
    const int32_t* d_state_slot,
    int slot_id,
    int prefix_len,
    int chunk_len,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (!initialized || chunk_len <= 0) return;

    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;

    // Determine exact MTP positions to materialize:
    //   If prefix_len == 0: materialize (tok[1..chunk-1], hc[0..chunk-2]) at MTP pos 0..chunk-2 (mtp_T = chunk-1).
    //   If prefix_len >  0: materialize (tok[0], last_hc[slot]) at MTP pos prefix_len-1,
    //                       then (tok[1..chunk-1], hc[0..chunk-2]) at MTP pos prefix_len..prefix_len+chunk-2 (mtp_T = chunk).
    const int mtp_T = (prefix_len == 0) ? (chunk_len - 1) : chunk_len;
    const int mtp_pos_start = (prefix_len == 0) ? 0 : (prefix_len - 1);

    if (mtp_T > 0) {
        for (int i = 0; i < mtp_T; ++i) {
            int p = mtp_pos_start + i;
            ws.h_pf_pos[i] = p;
            ws.h_pf_slot[i] = h_block_table[p >> 4] * Qwen4Config::KV_BLOCK_SIZE + (p & 15);
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pf_pos, ws.h_pf_pos, (size_t)mtp_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pf_slot, ws.h_pf_slot, (size_t)mtp_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        int sub_cap = ws.max_ctx_chunk;
        int n_subs = (mtp_T + sub_cap - 1) / sub_cap;
        std::vector<int32_t> h_cu(n_subs * 2);
        std::vector<int32_t> h_kv(n_subs);
        for (int si = 0; si < n_subs; ++si) {
            int off = si * sub_cap;
            int slen = std::min(sub_cap, mtp_T - off);
            h_cu[si * 2 + 0] = 0;
            h_cu[si * 2 + 1] = slen;
            h_kv[si] = mtp_pos_start + off + slen;
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pf_cu_q, h_cu.data(), h_cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pf_kv_len, h_kv.data(), h_kv.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        const int32_t* tok_base = (prefix_len == 0) ? (d_token_ids + 1) : d_token_ids;

        for (int si = 0; si < n_subs; ++si) {
            int off = si * sub_cap;
            int slen = std::min(sub_cap, mtp_T - off);

            // Assemble HC input for this sub-chunk
            const __nv_bfloat16* hc_src = nullptr;
            if (prefix_len == 0) {
                hc_src = d_target_hc + (size_t)off * HC_H;
            } else if (off == 0) {
                // Row 0 is last_hc_pool[slot], rows 1..slen-1 are d_target_hc[0..slen-2]
                CUDA_CHECK(cudaMemcpyAsync(
                    ws.pf_hc_in, pools.last_hc_pool + (size_t)slot_id * HC_H,
                    (size_t)HC_H * 2, cudaMemcpyDeviceToDevice, stream));
                if (slen > 1) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        ws.pf_hc_in + HC_H, d_target_hc,
                        (size_t)(slen - 1) * HC_H * 2, cudaMemcpyDeviceToDevice, stream));
                }
                hc_src = ws.pf_hc_in;
            } else {
                hc_src = d_target_hc + (size_t)(off - 1) * HC_H;
            }

            // 1) MTP Input Fusion
            if (target.weights.embed_int8row.valid()) {
                fitq_embed_int8row_lookup_launch(tok_base + off, target.weights.embed_int8row, ws.pf_emb, slen, stream);
            } else {
                launch_embed_lookup(tok_base + off, target.weights.embed_tokens, ws.pf_emb, slen, H, stream);
            }
            qwen4_group_rmsnorm_plus1_launch(
                ws.pf_emb, weights.pre_fc_norm_embedding, ws.pf_emb_n, slen, H, H, Qwen4Config::RMS_EPS, stream);
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_emb_n, weights.fc_embedding, ws.pf_e_proj, slen, H, H, stream);

            qwen4_group_rmsnorm_plus1_launch(
                hc_src, weights.pre_fc_norm_hidden, ws.pf_hn, slen, HC_H, HC_H, Qwen4Config::RMS_EPS, stream);
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hn, weights.fc_hidden, ws.pf_h_proj, slen * 4, H, H, stream);
            qwen4_mtp_fuse_add_launch(ws.pf_e_proj, ws.pf_h_proj, ws.pf_fused, slen, stream);

            // 2) MTP Layer 0 attn_hc mix (no inject needed for KV-only!)
            qwen4_group_rmsnorm_plus1_launch(
                ws.pf_fused, weights.attn_hc.hc_norm, ws.pf_hc_normed, slen, HC_H, H, Qwen4Config::RMS_EPS, stream);
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.attn_hc.w_down, ws.pf_hc_down,
                             slen, Qwen4Config::HC_LOWRANK, HC_H, stream);
            qwen4_hc_down_silu_scale_launch(ws.pf_hc_down, slen, stream);
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_down, weights.attn_hc.w_up, ws.pf_hc_up,
                             slen, HC_H, Qwen4Config::HC_LOWRANK, stream);
            qwen4_hc_mix_launch(ws.pf_hc_normed, ws.pf_hc_up, ws.pf_mixed, slen, stream);

            // 3) KV-only QKV projection + FP8 KV write + Indexer K update!
            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_qkv, ws.pf_qkv,
                             slen, Qwen4Config::ATTN_QKV_DIM, H, stream);
            qwen4_qsa_qkv_prep_and_kv_write_launch(
                ws.pf_qkv, weights.qsa.q_norm, weights.qsa.k_norm,
                target.ws.rope_cos, target.ws.rope_sin, ws.d_pf_pos + off,
                nullptr, nullptr, pools.k_cache, pools.v_cache,
                ws.d_pf_slot + off, slen, Qwen4Config::RMS_EPS, stream);

            gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_index_qk, ws.pf_iqk,
                             slen, Qwen4Config::INDEX_QK_DIM, H, stream);
            qwen4_qsa_indexer_k_prefill_launch(
                ws.pf_iqk, weights.qsa.index_k_norm, target.ws.rope_cos, target.ws.rope_sin,
                d_block_table, d_state_slot, ws.d_pf_cu_q + si * 2, ws.d_pf_kv_len + si,
                pools.index_k_cache, pools.index_k_tail,
                1, slen, max_blocks_per_seq, Qwen4Config::RMS_EPS, stream);
        }
    }

    // Always save the chunk's final target HC row into pools.last_hc_pool[slot_id]
    CUDA_CHECK(cudaMemcpyAsync(
        pools.last_hc_pool + (size_t)slot_id * HC_H,
        d_target_hc + (size_t)(chunk_len - 1) * HC_H,
        (size_t)HC_H * 2, cudaMemcpyDeviceToDevice, stream));
}

void Qwen4MTPModel::propose_candidates(
    Qwen4Model& target,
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
    int block_size,
    cudaStream_t stream,
    __nv_bfloat16* d_step0_logits_out,
    Qwen4MTPProfileStats* prof
) {
    if (!initialized || B <= 0 || block_size <= 1) return;

    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;
    constexpr int VOCAB = Qwen4Config::VOCAB_SIZE;
    constexpr int DENSE_MAX_LEN = Qwen4Config::INDEX_BUDGET + Qwen4Config::INDEX_TAIL_MAX;
    const int num_draft = block_size - 1;

    MtpEventProf mp;
    if (prof) mp.begin(stream);
    auto m_begin = [&]() -> cudaEvent_t { return prof ? mp.mark() : nullptr; };
    auto m_end   = [&](cudaEvent_t a, double* dst) { if (prof && a) mp.add(a, mp.mark(), dst); };

    // Initialize cur_hc = last_hc_pool[slot], cur_tok = anchor, draft_positions, out_candidates[b, 0] = anchor
    qwen4_mtp_propose_init_launch(
        d_anchor_ids, d_prefix_lens, d_state_slots, pools.last_hc_pool,
        ws.cur_hc, ws.cur_tok, d_draft_positions, d_out_candidates, B, block_size, stream);

    for (int step = 0; step < num_draft; ++step) {
        // Compute MTP step positions, seq_lens, and slot_mapping (100% GPU, CUDA-graph safe)
        qwen4_mtp_prep_step_meta_launch(
            d_prefix_lens, d_block_tables, ws.mtp_pos, ws.mtp_seq_len, ws.mtp_slot_map,
            ws.temp_slots, B, max_blocks_per_seq, step, stream);

        // Step 1 copies committed index_k_tail -> temp_index_k_tail so speculative steps never mutate committed tail!
        if (step == 1) {
            qwen4_mtp_copy_tail_to_temp_launch(pools.index_k_tail, d_state_slots, ws.temp_index_k_tail, B, stream);
        }

        // 1) MTP Input Fusion (fused embed+rmsnorm + fused fuse_add+attn_hc_rmsnorm + zero cur_hc memcpy!)
        const __nv_bfloat16* cur_hc_ptr = (step == 0) ? ws.cur_hc : ws.pf_fused;
        { cudaEvent_t ev = m_begin();
          if (target.weights.embed_int8row.valid()) {
              fitq_embed_int8row_lookup_launch(ws.cur_tok, target.weights.embed_int8row, ws.pf_emb, B, stream);
              qwen4_group_rmsnorm_plus1_launch(
                  ws.pf_emb, weights.pre_fc_norm_embedding, ws.pf_emb_n, B, H, H, Qwen4Config::RMS_EPS, stream);
          } else {
              qwen4_embed_rmsnorm_plus1_launch(
                  ws.cur_tok, target.weights.embed_tokens, weights.pre_fc_norm_embedding,
                  ws.pf_emb_n, B, Qwen4Config::RMS_EPS, stream);
          }
          gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_emb_n, weights.fc_embedding, ws.pf_e_proj, B, H, H, stream);

          qwen4_group_rmsnorm_plus1_launch(
              cur_hc_ptr, weights.pre_fc_norm_hidden, ws.pf_hn, B, HC_H, HC_H, Qwen4Config::RMS_EPS, stream);
          gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hn, weights.fc_hidden, ws.pf_h_proj, B * 4, H, H, stream);
          qwen4_mtp_fuse_add_rmsnorm_launch(
              ws.pf_e_proj, ws.pf_h_proj, weights.attn_hc.hc_norm,
              ws.pf_fused, ws.pf_hc_normed, B, Qwen4Config::RMS_EPS, stream);
          m_end(ev, &prof->fusion_ms); }

        // 2) MTP Layer 0 QSA Attention
        { cudaEvent_t ev = m_begin();
          if (B <= 8) {
              qwen4_hc_down_inj_fused_launch(
                  ws.pf_hc_normed, weights.attn_hc.w_down_inj, ws.pf_hc_down, ws.hc_inj,
                  ws.hc_splitk_buf, ws.hc_splitk_cnt, B, stream);
              qwen4_hc_up_mix_fused_launch(
                  ws.pf_hc_down, weights.attn_hc.w_up, ws.pf_hc_normed, ws.pf_mixed, B, stream);
          } else {
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.attn_hc.w_down, ws.pf_hc_down,
                               B, Qwen4Config::HC_LOWRANK, HC_H, stream);
              qwen4_hc_down_silu_scale_launch(ws.pf_hc_down, B, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_down, weights.attn_hc.w_up, ws.pf_hc_up,
                               B, HC_H, Qwen4Config::HC_LOWRANK, stream);
              qwen4_hc_mix_launch(ws.pf_hc_normed, ws.pf_hc_up, ws.pf_mixed, B, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.attn_hc.w_inject, ws.hc_inj,
                               B, Qwen4Config::HC_COUNT, HC_H, stream);
          }
          m_end(ev, &prof->hc_ms); }

        { cudaEvent_t ev = m_begin();
          if (B <= 16) {
              bf16_tc_gemm_split2_launch(
                  ws.pf_mixed, weights.qsa.w_qkv_iqk, ws.pf_qkv, ws.pf_iqk,
                  B, Qwen4Config::ATTN_QKV_DIM, Qwen4Config::INDEX_QK_DIM, H, stream);
          } else {
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_qkv, ws.pf_qkv,
                               B, Qwen4Config::ATTN_QKV_DIM, H, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_index_qk, ws.pf_iqk,
                               B, Qwen4Config::INDEX_QK_DIM, H, stream);
          }
          qwen4_qsa_qkv_prep_and_kv_write_launch(
              ws.pf_qkv, weights.qsa.q_norm, weights.qsa.k_norm,
              target.ws.rope_cos, target.ws.rope_sin, ws.mtp_pos,
              ws.qsa_q, ws.qsa_gate, pools.k_cache, pools.v_cache,
              ws.mtp_slot_map, B, Qwen4Config::RMS_EPS, stream);

          qwen4_qsa_indexer_k_decode_verify_launch(
              ws.pf_iqk, weights.qsa.index_k_norm, target.ws.rope_cos, target.ws.rope_sin,
              d_block_tables,
              (step == 0) ? d_state_slots : ws.temp_slots,
              ws.mtp_seq_len,
              pools.index_k_cache,
              (step == 0) ? pools.index_k_tail : ws.temp_index_k_tail,
              nullptr, B, 1, max_blocks_per_seq, true, Qwen4Config::RMS_EPS, stream);

          int32_t* top_groups_ptr = nullptr;
          if (max_seq_len_hint > DENSE_MAX_LEN) {
              qwen4_qsa_indexer_q_prep_launch(
                  ws.pf_iqk, weights.qsa.index_q_norm, target.ws.rope_cos, target.ws.rope_sin,
                  ws.mtp_pos, ws.qsa_iq, B, Qwen4Config::RMS_EPS, stream);
              int stride = std::max(Qwen4Config::INDEX_GROUP_BUDGET + 1, (max_seq_len_hint + 3) / 4);
              int b_chunk = std::min(B, std::max(1, (int)(ws.qsa_score_cap_floats / (size_t)stride)));
              for (int b_off = 0; b_off < B; b_off += b_chunk) {
                  int nb = std::min(b_chunk, B - b_off);
                  qwen4_qsa_select_topk_groups_launch(
                      ws.qsa_iq + (size_t)b_off * Qwen4Config::INDEX_Q_HEADS * 128,
                      pools.index_k_cache,
                      d_block_tables + (size_t)b_off * max_blocks_per_seq,
                      nullptr,
                      ws.mtp_pos + b_off,
                      ws.qsa_score_scratch,
                      ws.qsa_top_groups + (size_t)b_off * Qwen4Config::INDEX_GROUP_BUDGET,
                      nb, 1, max_blocks_per_seq, stride, stream);
              }
              top_groups_ptr = ws.qsa_top_groups;
          }

          qwen4_qsa_attn_decode_fp8_launch(
              ws.qsa_q, ws.qsa_gate, pools.k_cache, pools.v_cache,
              d_block_tables, ws.mtp_seq_len, top_groups_ptr,
              ws.qsa_attn_o, ws.fa_splitk_out, ws.fa_splitk_lse,
              B, 1, max_blocks_per_seq, max_seq_len_hint, stream);
          gemm_bf16_tn_mtp(target.ctx.cublas, ws.qsa_attn_o, weights.qsa.w_o, ws.sub_out,
                           B, H, Qwen4Config::ATTN_Q_DIM, stream);
          qwen4_hc_inject_add_rmsnorm_launch(
              ws.pf_fused, ws.sub_out, ws.hc_inj,
              weights.mlp_hc.hc_norm, ws.pf_hc_normed, B, Qwen4Config::RMS_EPS, stream);
          m_end(ev, &prof->qsa_ms); }

        // 3) MTP Layer 0 BF16 MoE + Shared Expert
        { cudaEvent_t ev = m_begin();
          if (B <= 8) {
              qwen4_hc_down_inj_fused_launch(
                  ws.pf_hc_normed, weights.mlp_hc.w_down_inj, ws.pf_hc_down, ws.hc_inj,
                  ws.hc_splitk_buf, ws.hc_splitk_cnt, B, stream);
              qwen4_hc_up_mix_fused_launch(
                  ws.pf_hc_down, weights.mlp_hc.w_up, ws.pf_hc_normed, ws.pf_mixed, B, stream);
          } else {
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.mlp_hc.w_down, ws.pf_hc_down,
                               B, Qwen4Config::HC_LOWRANK, HC_H, stream);
              qwen4_hc_down_silu_scale_launch(ws.pf_hc_down, B, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_down, weights.mlp_hc.w_up, ws.pf_hc_up,
                               B, HC_H, Qwen4Config::HC_LOWRANK, stream);
              qwen4_hc_mix_launch(ws.pf_hc_normed, ws.pf_hc_up, ws.pf_mixed, B, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.mlp_hc.w_inject, ws.hc_inj,
                               B, Qwen4Config::HC_COUNT, HC_H, stream);
          }
          m_end(ev, &prof->hc_ms); }

        if (B <= 8) {
            { cudaEvent_t ev = m_begin();
              qwen4_moe_route_sh_fused_launch(
                  ws.pf_mixed, weights.w_route_sh, ws.router_logits, ws.sh_gate_up, ws.sh_gate_logit,
                  ws.topk_ids_moe, ws.topk_w_moe, (B >= 2) ? ws.moe_grp_buf : nullptr,
                  ws.hc_splitk_cnt + 32, B, stream);
              m_end(ev, &prof->moe_route_ms); }
            { cudaEvent_t ev = m_begin();
              if (weights.w13_u8 != nullptr) {
                  qwen4_moe_nvfp4_decode_launch(
                      ws.pf_mixed, ws.topk_ids_moe, ws.topk_w_moe,
                      weights.w13_u8, weights.w13_scale, weights.w13_scale2,
                      weights.w2_u8, weights.w2_scale, weights.w2_scale2,
                      ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf,
                      nullptr, B, stream, /*already_grouped=*/(B >= 2), weights.all_normal_scales);
              } else {
                  qwen4_moe_bf16_decode_launch(
                      ws.pf_mixed, ws.topk_ids_moe, ws.topk_w_moe,
                      weights.w_experts_gate_up, weights.w_experts_down,
                      ws.moe_mid, ws.moe_partial_f32, nullptr, B, stream);
              }
              m_end(ev, &prof->moe_bf16_ms); }
            { cudaEvent_t ev = m_begin();
              qwen4_moe_sh_down_sum8_tc_launch(
                  ws.sh_gate_up, weights.w_sh_down, ws.sh_gate_logit, ws.moe_partial_f32, ws.sub_out, B, stream);
              qwen4_hc_inject_add_rmsnorm_launch(
                  ws.pf_fused, ws.sub_out, ws.hc_inj,
                  weights.final_mixer.hc_norm, ws.pf_hc_normed, B, Qwen4Config::RMS_EPS, stream);
              m_end(ev, &prof->moe_shared_ms); }
        } else {
            { cudaEvent_t ev = m_begin();
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.w_router, ws.router_logits,
                               B, Qwen4Config::NUM_EXPERTS, H, stream);
              qwen4_moe_route_topk8_launch(ws.router_logits, ws.topk_ids_moe, ws.topk_w_moe, B, stream);
              m_end(ev, &prof->moe_route_ms); }
            { cudaEvent_t ev = m_begin();
              if (weights.w13_u8 != nullptr) {
                  qwen4_moe_nvfp4_decode_launch(
                      ws.pf_mixed, ws.topk_ids_moe, ws.topk_w_moe,
                      weights.w13_u8, weights.w13_scale, weights.w13_scale2,
                      weights.w2_u8, weights.w2_scale, weights.w2_scale2,
                      ws.moe_mid, ws.moe_partial_f32, ws.moe_grp_buf,
                      ws.sub_out, B, stream, false, weights.all_normal_scales);
              } else {
                  qwen4_moe_bf16_decode_launch(
                      ws.pf_mixed, ws.topk_ids_moe, ws.topk_w_moe,
                      weights.w_experts_gate_up, weights.w_experts_down,
                      ws.moe_mid, ws.moe_partial_f32, ws.sub_out, B, stream);
              }
              m_end(ev, &prof->moe_bf16_ms); }
            { cudaEvent_t ev = m_begin();
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.w_sh_gate_up, ws.sh_gate_up,
                               B, 2 * Qwen4Config::SHARED_INTER, H, stream);
              launch_silu_mul(ws.sh_gate_up, ws.sh_mid, B, Qwen4Config::SHARED_INTER, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.sh_mid, weights.w_sh_down, ws.sh_down,
                               B, H, Qwen4Config::SHARED_INTER, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.w_sh_gate, ws.sh_gate_logit, B, 1, H, stream);
              qwen4_moe_add_shared_gated_launch(ws.sub_out, ws.sh_down, ws.sh_gate_logit, B, stream);
              qwen4_hc_inject_add_rmsnorm_launch(
                  ws.pf_fused, ws.sub_out, ws.hc_inj,
                  weights.final_mixer.hc_norm, ws.pf_hc_normed, B, Qwen4Config::RMS_EPS, stream);
              m_end(ev, &prof->moe_shared_ms); }
        }

        // (Next draft step reads ws.pf_fused directly via cur_hc_ptr -> zero D2D memcpy!)

        // 4) MTP Final Mixer + Draft LM Head (lossless draft-only quantized INT4/FP8 when built!)
        { cudaEvent_t ev = m_begin();
          if (B <= 8) {
              qwen4_hc_down_inj_fused_launch(
                  ws.pf_hc_normed, weights.final_mixer.w_down, ws.pf_hc_down, nullptr,
                  ws.hc_splitk_buf, ws.hc_splitk_cnt, B, stream);
              qwen4_hc_up_mix_fused_launch(
                  ws.pf_hc_down, weights.final_mixer.w_up, ws.pf_hc_normed, ws.final_mixed, B, stream);
          } else {
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.final_mixer.w_down, ws.pf_hc_down,
                               B, Qwen4Config::HC_LOWRANK, HC_H, stream);
              qwen4_hc_down_silu_scale_launch(ws.pf_hc_down, B, stream);
              gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_down, weights.final_mixer.w_up, ws.pf_hc_up,
                               B, HC_H, Qwen4Config::HC_LOWRANK, stream);
              qwen4_hc_mix_launch(ws.pf_hc_normed, ws.pf_hc_up, ws.final_mixed, B, stream);
          }
          m_end(ev, &prof->final_hc_ms); }

        // 5) Draft LM Head + Greedy/Sampling Selection
        bool fused_lm_argmax_done = false;
        { cudaEvent_t ev = m_begin();
          if (B == 1 && d_temperatures == nullptr && d_step0_logits_out == nullptr && draft_lm_head.valid()) {
              fused_lm_argmax_done = draft_lm_head.backend->launch_linear_argmax_step(
                  ws.final_mixed, draft_lm_head,
                  ws.lm_argmax_vals, ws.lm_argmax_idxs, ws.hc_splitk_cnt + 48,
                  ws.cur_tok, d_out_candidates, step, stream);
          }
          if (!fused_lm_argmax_done) {
              if (draft_lm_head.valid()) {
                  launch_quant_linear(target.ctx.cublas, ws.final_mixed, draft_lm_head, ws.step_logits,
                                      nullptr, nullptr, B, stream);
              } else if (target.weights.lm_head_fitq.valid()) {
                  fitq_linear_launch(ws.final_mixed, target.weights.lm_head_fitq, ws.step_logits,
                                     target.ws.fitq_act, B, stream, 0, target.ctx.cublas);
              } else if (target.weights.lm_head_fp8.valid()) {
                  launch_quant_linear(target.ctx.cublas, ws.final_mixed, target.weights.lm_head_fp8, ws.step_logits,
                                      nullptr, nullptr, B, stream);
              } else {
                  gemm_bf16_tn_mtp(target.ctx.cublas, ws.final_mixed, target.weights.lm_head, ws.step_logits,
                                   B, VOCAB, H, stream);
              }
              if (step == 0 && d_step0_logits_out != nullptr) {
                  CUDA_CHECK(cudaMemcpyAsync(
                      d_step0_logits_out, ws.step_logits, (size_t)B * VOCAB * 2, cudaMemcpyDeviceToDevice, stream));
              }
          }
          m_end(ev, &prof->lm_head_ms); }

        if (!fused_lm_argmax_done) {
            cudaEvent_t ev = m_begin();
            if (d_temperatures == nullptr) {
                launch_argmax(ws.step_logits, ws.next_tok, B, VOCAB, stream);
                qwen4_mtp_commit_greedy_step_launch(
                    ws.next_tok, ws.cur_tok, d_out_candidates, step, B, block_size, stream);
            } else {
                launch_dflash_topk16(ws.step_logits, ws.step_topk_ids, ws.step_topk_vals, B, VOCAB, stream);
                qwen4_mtp_sample_step_top16_launch(
                    ws.step_topk_ids, ws.step_topk_vals, d_temperatures, d_greedy_mask, d_uniforms,
                    ws.topk_ids, ws.q_rows, ws.cur_tok, d_out_candidates, step, B, block_size, stream);
            }
            m_end(ev, &prof->select_ms);
        }
    }
    if (prof) mp.flush();
}

void Qwen4MTPModel::commit_verify(
    Qwen4Model& target,
    const int32_t* d_candidates,
    const __nv_bfloat16* d_hc_verify,
    const int32_t* d_prefix_lens_before,
    const int32_t* d_commit_lens,
    const int32_t* d_state_slots,
    const int32_t* d_block_tables,
    int B,
    int block_size,
    int max_blocks_per_seq,
    cudaStream_t stream
) {
    if (!initialized || B <= 0 || block_size <= 1) return;

    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int HC_H = Qwen4Config::HC_HIDDEN_SIZE;
    const int num_draft = block_size - 1;
    const int total_tok = B * num_draft;

    // 1) Prepare B * (block_size - 1) candidate pairs (d_{j+1}, hc_verify[j]) at MTP pos = prefix_before + j
    qwen4_mtp_prep_verify_commit_launch(
        d_candidates, d_hc_verify, d_prefix_lens_before, d_commit_lens, d_block_tables,
        ws.commit_tok_ids, ws.commit_hc, ws.commit_pos, ws.commit_slot_map, ws.active_lens,
        B, block_size, max_blocks_per_seq, stream);

    // 2) KV-only MTP layer-0 prefix masked to active_lens[b] = commit_lens[b] - 1
    if (target.weights.embed_int8row.valid()) {
        fitq_embed_int8row_lookup_launch(ws.commit_tok_ids, target.weights.embed_int8row, ws.pf_emb, total_tok, stream);
    } else {
        launch_embed_lookup(ws.commit_tok_ids, target.weights.embed_tokens, ws.pf_emb, total_tok, H, stream);
    }
    qwen4_group_rmsnorm_plus1_launch(
        ws.pf_emb, weights.pre_fc_norm_embedding, ws.pf_emb_n, total_tok, H, H, Qwen4Config::RMS_EPS, stream);
    gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_emb_n, weights.fc_embedding, ws.pf_e_proj, total_tok, H, H, stream);

    qwen4_group_rmsnorm_plus1_launch(
        ws.commit_hc, weights.pre_fc_norm_hidden, ws.pf_hn, total_tok, HC_H, HC_H, Qwen4Config::RMS_EPS, stream);
    gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hn, weights.fc_hidden, ws.pf_h_proj, total_tok * 4, H, H, stream);
    qwen4_mtp_fuse_add_launch(ws.pf_e_proj, ws.pf_h_proj, ws.pf_fused, total_tok, stream);

    qwen4_group_rmsnorm_plus1_launch(
        ws.pf_fused, weights.attn_hc.hc_norm, ws.pf_hc_normed, total_tok, HC_H, H, Qwen4Config::RMS_EPS, stream);
    if (total_tok <= 8) {
        qwen4_hc_down_inj_fused_launch(
            ws.pf_hc_normed, weights.attn_hc.w_down, ws.pf_hc_down, nullptr,
            ws.hc_splitk_buf, ws.hc_splitk_cnt, total_tok, stream);
        qwen4_hc_up_mix_fused_launch(
            ws.pf_hc_down, weights.attn_hc.w_up, ws.pf_hc_normed, ws.pf_mixed, total_tok, stream);
    } else {
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_normed, weights.attn_hc.w_down, ws.pf_hc_down,
                         total_tok, Qwen4Config::HC_LOWRANK, HC_H, stream);
        qwen4_hc_down_silu_scale_launch(ws.pf_hc_down, total_tok, stream);
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_hc_down, weights.attn_hc.w_up, ws.pf_hc_up,
                         total_tok, HC_H, Qwen4Config::HC_LOWRANK, stream);
        qwen4_hc_mix_launch(ws.pf_hc_normed, ws.pf_hc_up, ws.pf_mixed, total_tok, stream);
    }

    if (total_tok <= 16) {
        bf16_tc_gemm_split2_launch(
            ws.pf_mixed, weights.qsa.w_qkv_iqk, ws.pf_qkv, ws.pf_iqk,
            total_tok, Qwen4Config::ATTN_QKV_DIM, Qwen4Config::INDEX_QK_DIM, H, stream);
    } else {
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_qkv, ws.pf_qkv,
                         total_tok, Qwen4Config::ATTN_QKV_DIM, H, stream);
        gemm_bf16_tn_mtp(target.ctx.cublas, ws.pf_mixed, weights.qsa.w_index_qk, ws.pf_iqk,
                         total_tok, Qwen4Config::INDEX_QK_DIM, H, stream);
    }
    qwen4_qsa_qkv_prep_and_kv_write_launch(
        ws.pf_qkv, weights.qsa.q_norm, weights.qsa.k_norm,
        target.ws.rope_cos, target.ws.rope_sin, ws.commit_pos,
        nullptr, nullptr, pools.k_cache, pools.v_cache,
        ws.commit_slot_map, total_tok, Qwen4Config::RMS_EPS, stream,
        ws.active_lens, num_draft);

    qwen4_qsa_indexer_k_decode_verify_launch(
        ws.pf_iqk, weights.qsa.index_k_norm, target.ws.rope_cos, target.ws.rope_sin,
        d_block_tables, d_state_slots, nullptr,
        pools.index_k_cache, pools.index_k_tail, nullptr,
        B, num_draft, max_blocks_per_seq, true, Qwen4Config::RMS_EPS, stream,
        ws.active_lens, d_prefix_lens_before);

    // 3) Save last committed target HC row into pools.last_hc_pool[slot]
    qwen4_mtp_save_last_hc_verify_launch(
        d_hc_verify, d_state_slots, d_commit_lens, pools.last_hc_pool, B, block_size, stream);
}

void Qwen4MTPModel::reset_state_slot(int slot, cudaStream_t stream) {
    if (!initialized || slot < 0 || slot >= pools.max_slots) return;
    CUDA_CHECK(cudaMemsetAsync(
        pools.index_k_tail + (size_t)slot * 3 * Qwen4Config::INDEX_HEAD_DIM,
        0, 3 * Qwen4Config::INDEX_HEAD_DIM * 2, stream));
    CUDA_CHECK(cudaMemsetAsync(
        pools.last_hc_pool + (size_t)slot * Qwen4Config::HC_HIDDEN_SIZE,
        0, Qwen4Config::HC_HIDDEN_SIZE * 2, stream));
}

void Qwen4MTPModel::copy_state_slot(int dst_slot, int src_slot, cudaStream_t stream) {
    if (!initialized || dst_slot == src_slot || dst_slot < 0 || src_slot < 0) return;
    CUDA_CHECK(cudaMemcpyAsync(
        pools.index_k_tail + (size_t)dst_slot * 3 * Qwen4Config::INDEX_HEAD_DIM,
        pools.index_k_tail + (size_t)src_slot * 3 * Qwen4Config::INDEX_HEAD_DIM,
        3 * Qwen4Config::INDEX_HEAD_DIM * 2, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        pools.last_hc_pool + (size_t)dst_slot * Qwen4Config::HC_HIDDEN_SIZE,
        pools.last_hc_pool + (size_t)src_slot * Qwen4Config::HC_HIDDEN_SIZE,
        Qwen4Config::HC_HIDDEN_SIZE * 2, cudaMemcpyDeviceToDevice, stream));
}

void Qwen4MTPModel::copy_kv_block(int dst_block, int src_block, cudaStream_t stream) {
    if (!initialized || dst_block == src_block || dst_block < 0 || src_block < 0) return;
    qwen4_copy_kv_block_launch(pools.d_k_ptr, pools.d_v_ptr, pools.d_idx_k_ptr, 1, dst_block, src_block, stream);
}

void Qwen4MTPModel::destroy() {
    if (ws.h_pf_pos)  { cudaFreeHost(ws.h_pf_pos);  ws.h_pf_pos = nullptr; }
    if (ws.h_pf_slot) { cudaFreeHost(ws.h_pf_slot); ws.h_pf_slot = nullptr; }
    pools.state_arena.release();
    pools.kv_arena.release();
    ws.arena.release();
    draft_lm_arena.release();
    draft_lm_head = {};
    weights.arena.release();
    initialized = false;
}

} // namespace amperegen
