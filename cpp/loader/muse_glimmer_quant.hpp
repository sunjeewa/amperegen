#pragma once
// Pure-JSON qualification of a modelopt `hf_quant_config.json` for NVFP4 text-LM
// loading (Muse Glimmer). Kept header-only and CUDA-free so it is unit-testable
// in CPU-only builds; the checkpoint probe in muse_glimmer_loader.cpp calls it.

#include "server/json_lite.hpp"

#include <string>

namespace amperegen {

// Returns true when every text-LM entry (model.language_model.* / lm_head) in
// quantization.quantized_layers uses a supported NVFP4 algo (W4A16_NVFP4 or
// NVFP4) with group_size 16. Vision-tower / adapter entries are ignored because
// only the text LM is loaded. On failure, out_reason explains the first problem.
inline bool muse_glimmer_hf_quant_qualifies_nvfp4(const Json& hf_root, std::string& out_reason) {
    if (!hf_root.is_object()) {
        out_reason = "hf_quant_config.json is not a JSON object";
        return false;
    }
    if (!hf_root.contains("quantization") || !hf_root.at("quantization").is_object()) {
        out_reason = "hf_quant_config.json missing 'quantization' object";
        return false;
    }
    const Json& q = hf_root.at("quantization");
    if (!q.contains("quantized_layers") || !q.at("quantized_layers").is_object()) {
        out_reason = "hf_quant_config.json missing 'quantization.quantized_layers' object";
        return false;
    }
    const Json::Object& layers = q.at("quantized_layers").as_object();
    size_t lm_entries = 0;
    for (const auto& [key, val] : layers) {
        const bool is_lm = key.rfind("model.language_model", 0) == 0 ||
                           key.rfind("model.layers.", 0) == 0 ||
                           key == "model.embed_tokens" ||
                           key == "lm_head";
        if (!is_lm) continue; // vision tower / adapter entries are not loaded
        if (!val.is_object()) {
            out_reason = "quant entry for '" + key + "' is not an object";
            return false;
        }
        const std::string algo =
            val.contains("quant_algo") ? val.at("quant_algo").as_string_or("") : std::string();
        const bool algo_ok = (algo == "W4A16_NVFP4" || algo == "NVFP4");
        const bool gs_ok = val.contains("group_size") && val.at("group_size").is_number() &&
                           val.at("group_size").as_int() == 16;
        if (!algo_ok || !gs_ok) {
            out_reason = "unsupported quantization for '" + key + "': quant_algo='" + algo +
                         "', group_size=" + (gs_ok ? "16" : "not 16");
            return false;
        }
        ++lm_entries;
    }
    if (lm_entries == 0) {
        out_reason = "no model.language_model/lm_head entries in quantized_layers";
        return false;
    }
    return true;
}

} // namespace amperegen