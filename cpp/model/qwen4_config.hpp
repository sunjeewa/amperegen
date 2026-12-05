#pragma once
#include <cstdint>

namespace amperegen {

// ============================================================================
// Qwen4-35B-A3B-NVFP4 (Qwen4MoeForConditionalGeneration / qwen4_moe)
// Compile-time architectural constants for dedicated sm_80+ CUDA inference.
//   - 40 layers: 30 Gated DeltaNet (linear_attention) + 10 Qwen Sparse Attention (QSA)
//   - 4-stream Gated Residual Hyper-Connections (hc_count=4, hc_lowrank=256)
//   - 128-shard FP8 PLE n-gram embedding at layer 1 (ple_layer_ids=[2], 1-indexed)
//   - 256 routed NVFP4 experts (top-8, inter=512) + 1 BF16 shared expert per layer
//   - Native 1-layer BF16 QSA+MoE MTP speculative drafter (mtp.*)
// ============================================================================
struct Qwen4Config {
    static constexpr int VOCAB_SIZE              = 248320;
    static constexpr int EOS_TOKEN_0             = 248044; // <|endoftext|> (also PLE segment reset token)
    static constexpr int EOS_TOKEN_1             = 248046; // <|im_end|>
    static constexpr int BOS_TOKEN               = 248044;

    static constexpr int HIDDEN_SIZE             = 2048;
    static constexpr int HC_COUNT                = 4;
    static constexpr int HC_HIDDEN_SIZE          = HIDDEN_SIZE * HC_COUNT; // 8192
    static constexpr int HC_LOWRANK              = 256;

    static constexpr int NUM_LAYERS              = 40;
    static constexpr int FULL_ATTN_INTERVAL      = 4;
    static constexpr int NUM_QSA_LAYERS          = 10; // indices 3, 7, 11, ..., 39
    static constexpr int NUM_GDN_LAYERS          = 30; // all other indices
    static constexpr int MAX_POSITION_EMBEDDINGS = 1048576;
    static constexpr float RMS_EPS               = 1e-6f;

    // Gated DeltaNet (30 layers: 16 K heads, 32 V heads, GQA 2x, head_dim 128, conv k=4, sigmoid output gate)
    static constexpr int GDN_K_HEADS             = 16;
    static constexpr int GDN_V_HEADS             = 32;
    static constexpr int GDN_GQA_RATIO           = GDN_V_HEADS / GDN_K_HEADS; // 2
    static constexpr int GDN_HEAD_DIM            = 128;
    static constexpr int GDN_Q_DIM               = GDN_K_HEADS * GDN_HEAD_DIM; // 2048
    static constexpr int GDN_K_DIM               = GDN_K_HEADS * GDN_HEAD_DIM; // 2048
    static constexpr int GDN_V_DIM               = GDN_V_HEADS * GDN_HEAD_DIM; // 4096
    static constexpr int GDN_Z_DIM               = GDN_V_DIM;                  // 4096
    static constexpr int GDN_CONV_DIM            = GDN_Q_DIM + GDN_K_DIM + GDN_V_DIM; // 8192
    static constexpr int GDN_QKVZ_DIM            = GDN_CONV_DIM + GDN_Z_DIM;   // 12288
    static constexpr int GDN_BA_DIM              = GDN_V_HEADS * 2;            // 64
    static constexpr int GDN_CONV_K              = 4;
    static constexpr int GDN_CONV_STATE_LEN      = GDN_CONV_K - 1;             // 3

    // Qwen Sparse Attention (QSA: 10 layers: 16 Q / 2 KV heads, GQA 8x, head_dim 256, output gate, RoPE 64/256)
    static constexpr int ATTN_Q_HEADS            = 16;
    static constexpr int ATTN_KV_HEADS           = 2;
    static constexpr int ATTN_GQA_RATIO          = ATTN_Q_HEADS / ATTN_KV_HEADS; // 8
    static constexpr int ATTN_HEAD_DIM           = 256;
    static constexpr int ATTN_Q_DIM              = ATTN_Q_HEADS * ATTN_HEAD_DIM;   // 4096
    static constexpr int ATTN_QGATE_DIM          = ATTN_Q_DIM * 2;                 // 8192
    static constexpr int ATTN_KV_DIM             = ATTN_KV_HEADS * ATTN_HEAD_DIM;  // 512
    static constexpr int ATTN_QKV_DIM            = ATTN_QGATE_DIM + 2 * ATTN_KV_DIM; // 9216
    static constexpr int ATTN_ROTARY_DIM         = 64;
    static constexpr float ROPE_THETA            = 10000000.0f;

    // QSA Indexer (4 Q heads, 1 KV head, dim 128, compress_ratio 4, budget 2048 -> 512 groups)
    static constexpr int INDEX_Q_HEADS           = 4;
    static constexpr int INDEX_KV_HEADS          = 1;
    static constexpr int INDEX_HEAD_DIM          = 128;
    static constexpr int INDEX_QK_DIM            = (INDEX_Q_HEADS + INDEX_KV_HEADS) * INDEX_HEAD_DIM; // 640
    static constexpr int INDEX_COMPRESS_RATIO    = 4;
    static constexpr int INDEX_BUDGET            = 2048;
    static constexpr int INDEX_GROUP_BUDGET      = INDEX_BUDGET / INDEX_COMPRESS_RATIO; // 512
    static constexpr int INDEX_TAIL_MAX          = INDEX_COMPRESS_RATIO - 1;            // 3

    // Paged KV cache (16 tokens/block = exactly 4 QSA compression groups per block!)
    static constexpr int KV_BLOCK_SIZE           = 16;
    static constexpr int GROUPS_PER_KV_BLOCK     = KV_BLOCK_SIZE / INDEX_COMPRESS_RATIO; // 4

    // PLE N-gram embedding (runs at start of layer_idx == 1, i.e., 1-indexed ple_layer_ids=[2])
    static constexpr int PLE_LAYER_IDX           = 1;
    static constexpr int PLE_NGRAM_SIZE          = 3;
    static constexpr int PLE_CONTEXT_LEN         = PLE_NGRAM_SIZE - 1; // 2
    static constexpr int PLE_HEADS_PER_NGRAM     = 8;
    static constexpr int PLE_NUM_HEADS           = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM; // 16
    static constexpr int PLE_EMBED_DIM           = 2048;
    static constexpr int PLE_HEAD_DIM            = PLE_EMBED_DIM / PLE_NUM_HEADS; // 128
    static constexpr int PLE_NUM_SHARDS          = 128;
    static constexpr int PLE_CONV_K              = 4;
    static constexpr int PLE_CONV_DILATION       = 3;
    static constexpr int PLE_CONV_STATE_LEN      = (PLE_CONV_K - 1) * PLE_CONV_DILATION; // 9

    // Sparse MoE (256 routed NVFP4 experts, top-8, inter=512 + 1 BF16 shared expert, inter=512)
    static constexpr int NUM_EXPERTS             = 256;
    static constexpr int TOP_K                   = 8;
    static constexpr int MOE_INTER               = 512;
    static constexpr int MOE_W13_ROWS            = 2 * MOE_INTER; // 1024 (rows 0..511 gate, 512..1023 up)
    static constexpr int SHARED_INTER            = 512;
    static constexpr int NVFP4_GROUP_SIZE        = 16;

    // Native 1-layer MTP speculative drafter (chained autoregressive steps, default block_size=4 -> 1 anchor + 3 drafts)
    static constexpr int MTP_DEFAULT_BLOCK_SIZE  = 4;
    static constexpr int MTP_MAX_BLOCK_SIZE      = 8;

    // External DFlash2 speculative drafter (e.g. RadixArk/Qwen4-35B-A3B-Dflash2, block_size=8)
    // Draft target_layer_ids=[19,23,27,31,35] map to layer_id+1=[20,24,28,32,36] attn_hc mixed_in captures.
    static constexpr int DFLASH_NUM_CAPTURE_LAYERS = 5;
    static constexpr int DFLASH_DEFAULT_CAPTURE_INPUT_LAYERS[DFLASH_NUM_CAPTURE_LAYERS] = {20, 24, 28, 32, 36};

    static constexpr bool is_qsa_layer(int layer_idx) {
        return (layer_idx % FULL_ATTN_INTERVAL) == (FULL_ATTN_INTERVAL - 1);
    }
    static constexpr int qsa_idx(int layer_idx) {
        return layer_idx / FULL_ATTN_INTERVAL;
    }
    static constexpr int gdn_idx(int layer_idx) {
        return layer_idx - (layer_idx / FULL_ATTN_INTERVAL);
    }
};

} // namespace amperegen
