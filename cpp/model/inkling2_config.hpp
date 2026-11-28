#pragma once
#include <cstdint>

namespace amperegen {

// ============================================================================
// Inkling-2-Mini (thinkingmachines/Inkling-2-Mini, Inkling2LoopForConditionalGeneration)
// Compile-time architectural constants for dedicated Ampere sm_80 inference.
// ============================================================================
struct Inkling2Config {
    static constexpr int VOCAB_SIZE          = 201024;
    static constexpr int UNPADDED_VOCAB_SIZE = 200058;
    static constexpr int EOS_TOKEN_ID        = 200006; // <|content_model_end_sampling|>
    static constexpr int PAD_TOKEN_ID        = 199999; // <|endoftext|>

    static constexpr int HIDDEN_SIZE         = 2304;
    static constexpr int NUM_LAYERS          = 24;
    static constexpr int MAX_POSITION_EMBEDDINGS = 1048576;
    static constexpr float RMS_NORM_EPS      = 1e-6f;
    static constexpr float FINAL_LOGIT_SOFTCAP = 30.0f;

    // Looped core schedule: prelude [0..5], core [6..17] x 3 passes, coda [18..23] -> 48 visits
    static constexpr int CORE_START          = 6;
    static constexpr int CORE_END            = 18;
    static constexpr int CORE_LEN            = CORE_END - CORE_START; // 12
    static constexpr int NUM_PASSES          = 3;
    static constexpr int NUM_VISITS          = NUM_LAYERS + (NUM_PASSES - 1) * CORE_LEN; // 48
    static constexpr int GATE_RANK           = 64;

    // Attention Residuals (block size = 6)
    static constexpr int ATTN_RES_BLOCK_SIZE = 6;
    static constexpr int MAX_ATTN_RES_BLOCKS = 5; // max blocks + partial = 5 (at coda layers 18..23 and final)

    // Attention (24 Q / 8 KV heads, head_dim = 128, GQA = 3)
    static constexpr int NUM_Q_HEADS         = 24;
    static constexpr int NUM_KV_HEADS        = 8;
    static constexpr int HEAD_DIM            = 128;
    static constexpr int GQA_GROUP           = NUM_Q_HEADS / NUM_KV_HEADS; // 3
    static constexpr int Q_DIM               = NUM_Q_HEADS * HEAD_DIM;     // 3072
    static constexpr int KV_DIM              = NUM_KV_HEADS * HEAD_DIM;    // 1024
    static constexpr int D_REL               = 16;
    static constexpr int R_DIM               = NUM_Q_HEADS * D_REL;        // 384
    static constexpr int REL_EXTENT          = 1024;
    static constexpr int SWA_WINDOW          = 1024;
    static constexpr int SCONV_K             = 4;
    static constexpr int SCONV_STATE_LEN     = SCONV_K - 1;                // 3

    // Packed Q/R/Gate/Sink/K/V contiguous projection dimensions (total = 8576):
    // [0..3072) Q, [3072..3456) R, [3456..6528) Gate, [6528..6552) Sink, [6552..7576) K, [7576..8600) V
    // Wait: pad Sink by 0 (or 8 for 16-byte alignment!) -> check exact offsets:
    // Q: 3072, R: 384, Gate: 3072, Sink: 24 (aligned to 32 -> 8 pad rows so K/V rows are 16-byte aligned!),
    // K: 1024, V: 1024 -> QRGS_DIM = 6560 (6552 + 8 pad), TOTAL_QKV_DIM = 8608!
    static constexpr int OFF_Q               = 0;
    static constexpr int OFF_R               = 3072;
    static constexpr int OFF_GATE            = 3456;
    static constexpr int OFF_SINK            = 6528;
    static constexpr int QRGS_DIM            = 6560; // 3072 + 384 + 3072 + 24 + 8 pad (mult of 16)
    static constexpr int OFF_K               = 6560;
    static constexpr int OFF_V               = 7584;
    static constexpr int QKV_PACKED_DIM      = 8608; // 6560 + 1024 + 1024 (mult of 16)

    static constexpr float QK_L2_CLIP_THRESH  = 22.627416997969522f; // 16 * sqrt(2)
    static constexpr float REL_L2_CLIP_THRESH = 8.0f;
    static constexpr float L2_CLIP_EPS        = 1e-6f;
    static constexpr float LOG_SCALING_FLOOR  = 8192.0f;
    static constexpr float LOG_SCALING_ALPHA  = 0.1f;

    // Sparse MoE (128 routed experts, top-8, intermediate = 1152)
    static constexpr int NUM_EXPERTS         = 128;
    static constexpr int TOP_K               = 8;
    static constexpr int MOE_INTER           = 1152;
    static constexpr int MOE_W13_ROWS        = 2 * MOE_INTER; // 2304 (interleaved gate, up!)
    static constexpr float ROUTE_SCALE       = 8.0f;
    static constexpr float MLP_GATE_SOFTCAP  = 4.0f;
    static constexpr float MLP_UP_SOFTCAP    = 25.0f;

    // Quantization split: layers 0..19 NVFP4 (group 16), layers 20..23 MXFP8 (group 32)
    static constexpr int NVFP4_NUM_LAYERS    = 20;
    static constexpr int NVFP4_GROUP_SIZE    = 16;
    static constexpr int MXFP8_GROUP_SIZE    = 32;

    // KV Cache layout: 40 local SWA-1024 visits (ring buffer per slot) + 8 global visits (paged FP8 blocks)
    static constexpr int NUM_LOCAL_VISITS    = 40;
    static constexpr int NUM_GLOBAL_VISITS   = 8;
    static constexpr int KV_BLOCK_SIZE       = 16;

    // Built-in DSpark MTP drafter (mtp.safetensors)
    static constexpr int MTP_NUM_LAYERS      = 3;
    static constexpr int MTP_INTER           = 9216;
    static constexpr int MTP_BLOCK_SIZE      = 8;
    static constexpr int MTP_GAMMA           = MTP_BLOCK_SIZE - 1; // 7
    static constexpr int MTP_QKV_DIM         = Q_DIM + 2 * KV_DIM; // 5120
    static constexpr int MTP_SWA_WINDOW      = 1024;
    static constexpr int MTP_MARKOV_RANK     = 256;
    static constexpr int MTP_NUM_TARGETS     = 4;
    static constexpr int MTP_TARGET_VISITS[4] = {5, 23, 41, 48};
    static constexpr float MTP_ROPE_THETA    = 1000000.0f;

    static constexpr bool is_mtp_local_layer(int mtp_layer) {
        return mtp_layer == 0 || mtp_layer == 2;
    }

    // Physical layer type: global layers are 5, 11, 17, 23 ((l + 1) % 6 == 0)
    static constexpr bool is_global_layer(int phys_layer) {
        return ((phys_layer + 1) % 6) == 0;
    }
    static constexpr bool is_local_layer(int phys_layer) {
        return !is_global_layer(phys_layer);
    }
    static constexpr bool is_core_layer(int phys_layer) {
        return phys_layer >= CORE_START && phys_layer < CORE_END;
    }
    static constexpr bool is_nvfp4_layer(int phys_layer) {
        return phys_layer < NVFP4_NUM_LAYERS;
    }
    static constexpr bool is_block_boundary(int phys_layer) {
        return (phys_layer % ATTN_RES_BLOCK_SIZE) == 0;
    }

    // Visit index 0..47 -> physical layer 0..23
    static constexpr int visit_to_layer(int visit) {
        if (visit < CORE_START) return visit; // 0..5
        if (visit < CORE_START + NUM_PASSES * CORE_LEN) {
            return CORE_START + ((visit - CORE_START) % CORE_LEN); // 6..17 x 3
        }
        return CORE_END + (visit - CORE_START - NUM_PASSES * CORE_LEN); // 18..23
    }

    // Visit index 0..47 -> pass_idx (0 for prelude/pass0/coda, 1 for pass1, 2 for pass2)
    static constexpr int visit_to_pass(int visit) {
        if (visit < CORE_START) return 0;
        if (visit < CORE_START + NUM_PASSES * CORE_LEN) {
            return (visit - CORE_START) / CORE_LEN;
        }
        return 0;
    }

    // Visit index 0..47 -> local visit idx [0..39] or -1 if global
    static constexpr int visit_to_local_idx(int visit) {
        int idx = 0;
        for (int v = 0; v < visit; ++v) {
            if (is_local_layer(visit_to_layer(v))) ++idx;
        }
        return is_local_layer(visit_to_layer(visit)) ? idx : -1;
    }

    // Visit index 0..47 -> global visit idx [0..7] or -1 if local
    static constexpr int visit_to_global_idx(int visit) {
        int idx = 0;
        for (int v = 0; v < visit; ++v) {
            if (is_global_layer(visit_to_layer(v))) ++idx;
        }
        return is_global_layer(visit_to_layer(visit)) ? idx : -1;
    }
};

} // namespace amperegen
