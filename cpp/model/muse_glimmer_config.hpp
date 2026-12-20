#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace amperegen {

struct MuseGlimmerConfig {
    static constexpr int MAX_LAYERS = 128;
    static constexpr int KV_BLOCK_SIZE = 16;

    // Default Muse-Glimmer-1.5-30B dimensions (overridden from config.json when loaded)
    static constexpr int DEFAULT_HIDDEN_SIZE = 6656;
    static constexpr int DEFAULT_INTERMEDIATE_SIZE = 19968;
    static constexpr int DEFAULT_NUM_LAYERS = 52;
    static constexpr int DEFAULT_NUM_Q_HEADS = 32;
    static constexpr int DEFAULT_NUM_KV_HEADS = 2;
    static constexpr int DEFAULT_HEAD_DIM = 128;
    static constexpr int DEFAULT_SLIDING_WINDOW = 2048;
    static constexpr int DEFAULT_VOCAB_SIZE = 202048;
    static constexpr int DEFAULT_MAX_POS = 1048576;

    static constexpr int BOS_TOKEN_ID = 200000;
    static constexpr int EOS_TOKEN_0  = 200001; // <|end_of_text|>
    static constexpr int EOS_TOKEN_1  = 200008; // <|eot|>
    static constexpr int PAD_TOKEN_ID = 200018;

    // Future DFlash-2 assistant default tap layers
    static constexpr int NUM_CAPTURE_LAYERS = 5;
    static constexpr int DEFAULT_CAPTURE_LAYERS[NUM_CAPTURE_LAYERS] = {1, 13, 25, 37, 49};

    int hidden_size = DEFAULT_HIDDEN_SIZE;
    int intermediate_size = DEFAULT_INTERMEDIATE_SIZE;
    int num_layers = DEFAULT_NUM_LAYERS;
    int num_q_heads = DEFAULT_NUM_Q_HEADS;
    int num_kv_heads = DEFAULT_NUM_KV_HEADS;
    int head_dim = DEFAULT_HEAD_DIM;
    int sliding_window = DEFAULT_SLIDING_WINDOW;
    int vocab_size = DEFAULT_VOCAB_SIZE;
    int max_position_embeddings = DEFAULT_MAX_POS;
    int bos_token_id = BOS_TOKEN_ID;
    int eos_token_0 = EOS_TOKEN_0;
    int eos_token_1 = EOS_TOKEN_1;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;
    bool tie_word_embeddings = false;

    std::vector<bool> layer_is_swa;
    std::vector<float> layer_rope_theta;
    std::vector<int> layer_local_idx;  // 0..num_local_layers-1, or -1 if global
    std::vector<int> layer_global_idx; // 0..num_global_layers-1, or -1 if local
    int num_local_layers = 0;
    int num_global_layers = 0;

    int q_dim() const { return num_q_heads * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }
    int qkvg_dim() const { return q_dim() + 2 * kv_dim() + q_dim(); } // [Q | K | V | Gate] = 8704
    int gqa_ratio() const { return num_q_heads / num_kv_heads; }      // 16

    void finalize_layer_maps() {
        if ((int)layer_is_swa.size() != num_layers) {
            layer_is_swa.resize(num_layers);
            for (int i = 0; i < num_layers; ++i) {
                layer_is_swa[i] = ((i % 4) != 3);
            }
        }
        if ((int)layer_rope_theta.size() != num_layers) {
            layer_rope_theta.resize(num_layers);
            for (int i = 0; i < num_layers; ++i) {
                layer_rope_theta[i] = layer_is_swa[i] ? rope_theta : 0.0f;
            }
        }
        layer_local_idx.assign(num_layers, -1);
        layer_global_idx.assign(num_layers, -1);
        num_local_layers = 0;
        num_global_layers = 0;
        for (int i = 0; i < num_layers; ++i) {
            if (layer_is_swa[i]) {
                layer_local_idx[i] = num_local_layers++;
            } else {
                layer_global_idx[i] = num_global_layers++;
            }
        }
    }

    static MuseGlimmerConfig default_30b() {
        MuseGlimmerConfig c;
        c.finalize_layer_maps();
        return c;
    }
};

} // namespace amperegen
