#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace amperegen {

// ============================================================================
// Mistral 5 Nano ("NemoChonk-Nano-95B-A7B-Preview")
// Architectural constants and hybrid_layer_pattern parser for sm_80+ CUDA.
//   - 72 sublayers fused into 40 primary decoder blocks:
//       32 GDP (Gated DeltaProduct, H=3 Householder) + 8 DSA (Sparse MQA, NoPE)
//       28 Latent MXFP4 MoE (512E, Top-10, latent=768, inter=4096) + 4 Dense FFN + 8 mixer-only
//   - 3-stream Wide Residual (max_forget=0.1)
//   - Clamped squared-ReLU activation (tanh clamp scale = 16.0)
//   - Built-in 1-layer DSA+MoE MTP speculative drafter (depth=3)
//   - Tekken v15 tokenizer (vocab_size = 262,144)
// ============================================================================
struct NemoChonkConfig {
    static constexpr int VOCAB_SIZE              = 262144;
    static constexpr int BOS_TOKEN               = 1;  // <s>
    static constexpr int EOS_TOKEN               = 2;  // </s>
    static constexpr int THINK_START_TOKEN       = 34; // [THINK]
    static constexpr int THINK_END_TOKEN         = 35; // [/THINK]

    static constexpr int HIDDEN_SIZE             = 3072;
    static constexpr int WIDE_STREAMS            = 3;
    static constexpr int WIDE_HIDDEN_SIZE        = HIDDEN_SIZE * WIDE_STREAMS; // 9216
    static constexpr float WIDE_MAX_FORGET       = 0.1f;
    static constexpr float RMS_EPS               = 1e-5f;
    static constexpr float INDEXER_NORM_EPS      = 1e-6f;
    static constexpr float CLAMP_RELU2_SCALE     = 16.0f;

    static constexpr int NUM_SUBLAYERS           = 72;
    static constexpr int NUM_BLOCKS              = 40;
    static constexpr int NUM_GDP_LAYERS          = 32;
    static constexpr int NUM_DSA_LAYERS          = 8;
    static constexpr int NUM_MOE_LAYERS          = 28;
    static constexpr int NUM_DENSE_FFN_LAYERS    = 4;
    static constexpr int DENSE_INTER             = 12288;
    static constexpr int MAX_POSITION_EMBEDDINGS = 1048576;

    // Gated DeltaProduct (32 layers): 24 QK/V heads, K=128, V=64, H=3 Householder, conv_k=4
    static constexpr int GDP_HEADS               = 24;
    static constexpr int GDP_K_DIM_PER_HEAD      = 128;
    static constexpr int GDP_V_DIM_PER_HEAD      = 64;
    static constexpr int GDP_HOUSEHOLDER         = 3;
    static constexpr int GDP_CONV_K              = 4;
    static constexpr int GDP_CONV_STATE_LEN      = GDP_CONV_K - 1; // 3
    static constexpr int GDP_Q_DIM               = GDP_HEADS * GDP_K_DIM_PER_HEAD;                     // 3072
    static constexpr int GDP_K_DIM               = GDP_HEADS * GDP_HOUSEHOLDER * GDP_K_DIM_PER_HEAD;   // 9216
    static constexpr int GDP_V_DIM               = GDP_HEADS * GDP_HOUSEHOLDER * GDP_V_DIM_PER_HEAD;   // 4608
    static constexpr int GDP_OUT_DIM             = GDP_HEADS * GDP_V_DIM_PER_HEAD;                     // 1536
    static constexpr int GDP_CONV_DIM            = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM;                  // 16896
    static constexpr int GDP_QKV_GATE_DIM        = GDP_CONV_DIM + GDP_OUT_DIM;                         // 18432
    static constexpr int GDP_DECAY_DIM           = GDP_HEADS;                                          // 24
    static constexpr int GDP_BETA_DIM            = GDP_HEADS * GDP_HOUSEHOLDER;                        // 72
    static constexpr int GDP_DECAY_BETA_DIM      = GDP_DECAY_DIM + GDP_BETA_DIM;                       // 96

    // DSA Sparse MQA (8 trunk layers + 1 MTP layer): 16 Q / 1 KV head, head_dim=256, NoPE
    static constexpr int DSA_Q_HEADS             = 16;
    static constexpr int DSA_KV_HEADS            = 1;
    static constexpr int DSA_HEAD_DIM            = 256;
    static constexpr int DSA_Q_DIM               = DSA_Q_HEADS * DSA_HEAD_DIM;  // 4096
    static constexpr int DSA_KV_DIM              = DSA_KV_HEADS * DSA_HEAD_DIM; // 256
    static constexpr int DSA_QKV_DIM             = DSA_Q_DIM + 2 * DSA_KV_DIM;  // 4608
    static constexpr int DSA_INDEX_HEADS         = 4;
    static constexpr int DSA_INDEX_HEAD_DIM      = 128;
    static constexpr int DSA_INDEX_Q_DIM         = DSA_INDEX_HEADS * DSA_INDEX_HEAD_DIM; // 512
    static constexpr int DSA_INDEX_TOPK          = 2048;
    static constexpr int KV_BLOCK_SIZE           = 16;

    // Latent MXFP4 MoE (28 trunk layers + 1 MTP layer)
    static constexpr int NUM_EXPERTS             = 512;
    static constexpr int TOP_K                   = 10;
    static constexpr float ROUTED_SCALE          = 3.16f;
    static constexpr int LATENT_DIM              = 768;
    static constexpr int MOE_INTER               = 4096;
    static constexpr int SHARED_INTER            = 4096;
    static constexpr int MX_BLOCK_SIZE           = 32;
    static constexpr int MOE_W1_PACKED_COLS      = LATENT_DIM / 2;              // 384
    static constexpr int MOE_W1_SCALE_COLS       = LATENT_DIM / MX_BLOCK_SIZE;  // 24
    static constexpr int MOE_W2_PACKED_COLS      = MOE_INTER / 2;               // 2048
    static constexpr int MOE_W2_SCALE_COLS       = MOE_INTER / MX_BLOCK_SIZE;   // 128

    // Built-in MTP speculative drafter (1 DSA+MoE layer, depth=3 -> default block_size=4)
    static constexpr int MTP_DEFAULT_BLOCK_SIZE  = 4;
    static constexpr int MTP_MAX_BLOCK_SIZE      = 6;

    static constexpr const char* NANO_95B_PATTERN =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
};

enum class NemoChonkMixerType : uint8_t { GDP = 0, DSA = 1 };
enum class NemoChonkFfnType   : uint8_t { None = 0, Dense = 1, MoE = 2 };

struct NemoChonkBlockSpec {
    int block_idx = 0;
    int mixer_sublayer_idx = -1; // index into checkpoint `layers.<N>.*` for attention/GDP
    int ffn_sublayer_idx   = -1; // index into checkpoint `layers.<N>.*` for FFN/MoE (-1 if None)
    NemoChonkMixerType mixer = NemoChonkMixerType::GDP;
    NemoChonkFfnType ffn = NemoChonkFfnType::None;
    int gdp_idx = -1;            // 0..31 if GDP
    int dsa_idx = -1;            // 0..7  if DSA
    int moe_idx = -1;            // 0..27 if MoE
};

// Parse Mistral 5 hybrid_layer_pattern (`M`, `*`, `-`, `E`) into fused decoder block specs.
// Every mixer (`M` or `*`) starts a block; an immediately following `-` or `E` attaches as its FFN.
inline std::vector<NemoChonkBlockSpec> parse_nemochonk_pattern(const std::string& pattern) {
    std::vector<NemoChonkBlockSpec> blocks;
    int gdp_n = 0, dsa_n = 0, moe_n = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        char c = pattern[i];
        if (c == 'M' || c == '*') {
            NemoChonkBlockSpec sp;
            sp.block_idx = static_cast<int>(blocks.size());
            sp.mixer_sublayer_idx = static_cast<int>(i);
            sp.mixer = (c == 'M') ? NemoChonkMixerType::GDP : NemoChonkMixerType::DSA;
            if (c == 'M') sp.gdp_idx = gdp_n++;
            else          sp.dsa_idx = dsa_n++;
            blocks.push_back(sp);
        } else if ((c == '-' || c == 'E') && !blocks.empty() && blocks.back().ffn == NemoChonkFfnType::None) {
            // With shortcut_moe_pos1=true, MoE ('E') tensors live under the SAME layers.<mixer_idx>.* prefix
            // as their fused mixer, while Dense FFNs ('-') live under their own layers.<i>.* sublayer index.
            blocks.back().ffn_sublayer_idx = (c == 'E') ? blocks.back().mixer_sublayer_idx : static_cast<int>(i);
            blocks.back().ffn = (c == 'E') ? NemoChonkFfnType::MoE : NemoChonkFfnType::Dense;
            if (c == 'E') blocks.back().moe_idx = moe_n++;
        } else {
            throw std::runtime_error(
                "Invalid NemoChonk hybrid_layer_pattern symbol '" + std::string(1, c) +
                "' at position " + std::to_string(i));
        }
    }
    return blocks;
}

} // namespace amperegen
