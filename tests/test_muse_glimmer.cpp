#include "loader/muse_glimmer_quant.hpp"
#include "loader/nvfp4_dequant.hpp"
#include "model/muse_glimmer_config.hpp"
#include "server/muse_glimmer_parser.hpp"
#include "server/tokenizer.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace amperegen {
namespace {

TEST(MuseGlimmerCpuTest, ConfigDefault30BLayout) {
    MuseGlimmerConfig c = MuseGlimmerConfig::default_30b();
    EXPECT_EQ(c.num_layers, 52);
    EXPECT_EQ(c.num_local_layers, 39);
    EXPECT_EQ(c.num_global_layers, 13);
    EXPECT_EQ(c.hidden_size, 6656);
    EXPECT_EQ(c.intermediate_size, 19968);
    EXPECT_EQ(c.q_dim(), 4096);
    EXPECT_EQ(c.kv_dim(), 256);
    EXPECT_EQ(c.qkvg_dim(), 8704);
    EXPECT_EQ(c.gqa_ratio(), 16);
    EXPECT_TRUE(c.layer_is_swa[0]);
    EXPECT_TRUE(c.layer_is_swa[1]);
    EXPECT_TRUE(c.layer_is_swa[2]);
    EXPECT_FALSE(c.layer_is_swa[3]);
    EXPECT_GT(c.layer_rope_theta[0], 0.0f);
    EXPECT_EQ(c.layer_rope_theta[3], 0.0f);
    EXPECT_EQ(c.layer_local_idx[0], 0);
    EXPECT_EQ(c.layer_local_idx[3], -1);
    EXPECT_EQ(c.layer_global_idx[3], 0);
    EXPECT_EQ(c.layer_global_idx[51], 12);
}

TEST(MuseGlimmerCpuTest, StreamAndNonStreamReasoningAndContent) {
    const std::string raw =
        " to=self<|message|>Let me add 2 + 2 = 4.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>";

    auto non_stream = parse_muse_glimmer_non_stream(raw, false, nullptr, "call_test_");
    EXPECT_EQ(non_stream.reasoning_content, "Let me add 2 + 2 = 4.");
    EXPECT_EQ(non_stream.content, "The answer is 4.");
    EXPECT_TRUE(non_stream.tool_calls.empty());

    // Byte-by-byte streaming must match non-streaming exactly!
    MuseGlimmerStreamParser sp(false, nullptr, "call_test_");
    std::string r_acc, c_acc;
    for (size_t i = 0; i < raw.size(); ++i) {
        auto d = sp.feed(std::string_view(&raw[i], 1));
        r_acc += d.reasoning_delta;
        c_acc += d.content_delta;
    }
    auto fin = sp.finish();
    r_acc += fin.reasoning_delta;
    c_acc += fin.content_delta;

    EXPECT_EQ(r_acc, non_stream.reasoning_content);
    EXPECT_EQ(c_acc, non_stream.content);
}

TEST(MuseGlimmerCpuTest, AtemToolCallsAndSchemaCoercion) {
    const std::string tools_json_str = R"([
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "env": {"type": "object"}
                    }
                }
            }
        }
    ])";
    Json tools = Json::parse(tools_json_str);

    const std::string raw =
        " to=self<|message|>Need to list files.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Running command...<|eom|>"
        "<|start|>assistant to=run_shell<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"run_shell\">\n"
        "<atem:parameter name=\"cmd\">  ls -la  </atem:parameter>\n"
        "<atem:parameter name=\"timeout\">30</atem:parameter>\n"
        "<atem:parameter name=\"dry_run\">true</atem:parameter>\n"
        "<atem:parameter name=\"env\">{\"A\": 1}</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eot|>";

    auto parsed = parse_muse_glimmer_non_stream(raw, true, &tools, "call_mg_");
    EXPECT_EQ(parsed.reasoning_content, "Need to list files.");
    EXPECT_EQ(parsed.content, "Running command...");
    ASSERT_EQ(parsed.tool_calls.size(), 1u);
    EXPECT_EQ(parsed.tool_calls[0].name, "run_shell");

    Json args = Json::parse(parsed.tool_calls[0].arguments);
    EXPECT_EQ(args.at("cmd").as_string(), "  ls -la  "); // spaces preserved per Muse Glimmer spec
    EXPECT_EQ(args.at("timeout").as_int(), 30);
    EXPECT_TRUE(args.at("dry_run").as_bool());
    EXPECT_EQ(args.at("env").at("A").as_int(), 1);
}

TEST(MuseGlimmerCpuTest, Nvfp4E2M1NibbleDecode) {
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x0), 0.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x1), 0.5f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x2), 1.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x3), 1.5f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x4), 2.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x5), 3.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x6), 4.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x7), 6.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x8), -0.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0x9), -0.5f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xA), -1.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xB), -1.5f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xC), -2.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xD), -3.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xE), -4.0f);
    EXPECT_FLOAT_EQ(e2m1_nibble_to_float(0xF), -6.0f);
}

TEST(MuseGlimmerCpuTest, Nvfp4E4M3DecodeKnownValues) {
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x00), 0.0f);
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x38), 1.0f);   // e=7 (bias), m=0
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x40), 2.0f);   // e=8, m=0
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x7E), 448.0f); // max finite
    EXPECT_TRUE(std::isnan(e4m3_byte_to_float(0x7F)));
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0xB8), -1.0f);
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x01), 0.001953125f); // subnormal 2^-9
    EXPECT_FLOAT_EQ(e4m3_byte_to_float(0x80), -0.0f);
}

TEST(MuseGlimmerCpuTest, FloatToBf16BitsRoundToNearestEven) {
    EXPECT_EQ(float_to_bf16_bits(1.0f), 0x3F80);
    EXPECT_EQ(float_to_bf16_bits(-2.5f), 0xC020);
    EXPECT_EQ(float_to_bf16_bits(0.0f), 0x0000);
    EXPECT_EQ(float_to_bf16_bits(0.5f), 0x3F00);
    // Exact tie (1 + 2^-8): round down to even mantissa
    EXPECT_EQ(float_to_bf16_bits(1.0f + 0.00390625f), 0x3F80);
    // Tie + sticky (1 + 2^-8 + 2^-9): round up
    EXPECT_EQ(float_to_bf16_bits(1.0f + 0.00390625f + 0.001953125f), 0x3F81);
}

TEST(MuseGlimmerCpuTest, Nvfp4DequantRowsSynthetic) {
    // One group of 16 inputs: scale byte 0x38 (1.0), global 2.0 -> s = 2.0.
    // Packed bytes carry nibble pairs (even=low, odd=high):
    // (0,1) (2,3) (4,5) (6,7) (8,9) (A,B) (C,D) (E,F)
    const size_t in_dim = 16;
    const uint8_t scales[1] = {0x38};
    const uint8_t packed[8] = {0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE};
    uint16_t out[16] = {};
    nvfp4_dequant_rows(packed, scales, 2.0f, in_dim, 0, 1, out);

    const float expected[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.f, -1, -2, -3, -4, -6, -8, -12};
    for (int i = 0; i < 16; ++i) {
        uint32_t u = ((uint32_t)out[i]) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        EXPECT_FLOAT_EQ(f, expected[i]) << "element " << i;
    }
}

TEST(MuseGlimmerCpuTest, Nvfp4DequantRowsMultiGroupOffsets) {
    // in_dim=32 (2 groups): group 0 scale 1.0, group 1 scale 0.5 (0x30), global 1.0
    const size_t in_dim = 32;
    const uint8_t scales[2] = {0x38, 0x30};
    // Group 0: all nibbles 2 (value 1.0) -> bytes 0x22; group 1: all nibbles 4 (2.0) -> 0x44 * 0.5 = 1.0
    uint8_t packed[16] = {};
    for (int i = 0; i < 8; ++i) packed[i] = 0x22;
    for (int i = 8; i < 16; ++i) packed[i] = 0x44;
    uint16_t out[32] = {};
    nvfp4_dequant_rows(packed, scales, 1.0f, in_dim, 0, 1, out);
    auto to_float = [&](uint16_t bits) {
        uint32_t u = ((uint32_t)bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    for (int i = 0; i < 16; ++i) EXPECT_FLOAT_EQ(to_float(out[i]), 1.0f) << "g0 " << i;
    for (int i = 16; i < 32; ++i) EXPECT_FLOAT_EQ(to_float(out[i]), 1.0f) << "g1 " << i;
}

TEST(MuseGlimmerCpuTest, HfQuantQualifyNvfp4) {
    std::string reason;

    const std::string good = R"({"quantization":{"quantized_layers":{
        "model.language_model.layers.0.self_attn.q_proj":{"quant_algo":"W4A16_NVFP4","group_size":16},
        "model.language_model.layers.0.mlp.gate_proj":{"quant_algo":"NVFP4","group_size":16},
        "model.language_model.embed_tokens":{"quant_algo":"W4A16_NVFP4","group_size":16},
        "lm_head":{"quant_algo":"W4A16_NVFP4","group_size":16},
        "model.vision_tower.layers.0.attn.q_proj":{"quant_algo":"MXFP8","group_size":32}
    }}})";
    EXPECT_TRUE(muse_glimmer_hf_quant_qualifies_nvfp4(Json::parse(good), reason)) << reason;

    const std::string bad_algo = R"({"quantization":{"quantized_layers":{
        "model.language_model.layers.0.self_attn.q_proj":{"quant_algo":"W4A8INT8","group_size":128}
    }}})";
    EXPECT_FALSE(muse_glimmer_hf_quant_qualifies_nvfp4(Json::parse(bad_algo), reason));

    const std::string bad_group = R"({"quantization":{"quantized_layers":{
        "model.language_model.layers.0.self_attn.q_proj":{"quant_algo":"NVFP4","group_size":32}
    }}})";
    EXPECT_FALSE(muse_glimmer_hf_quant_qualifies_nvfp4(Json::parse(bad_group), reason));

    const std::string vision_only = R"({"quantization":{"quantized_layers":{
        "model.vision_tower.layers.0.attn.q_proj":{"quant_algo":"MXFP8","group_size":32}
    }}})";
    EXPECT_FALSE(muse_glimmer_hf_quant_qualifies_nvfp4(Json::parse(vision_only), reason));

    EXPECT_FALSE(muse_glimmer_hf_quant_qualifies_nvfp4(Json::parse("{}"), reason));
}

TEST(MuseGlimmerCpuTest, MinjaSameAsUniqueSortAndSystemPrefix) {
    // Minimal synthetic ByteLevel tokenizer with Muse Glimmer special tokens
    std::string vocab_entries;
    // Build all 256 single-byte ByteLevel tokens (GPT-2 mapping)
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string s;
        if (cp < 0x80) s.push_back((char)cp);
        else {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    Json vocab = Json::Object{};
    for (size_t i = 0; i < bs.size(); ++i) {
        vocab[cp_to_utf8(cs[i])] = (int64_t)i;
    }
    Json tok_json;
    tok_json["version"] = "1.0";
    tok_json["model"]["type"] = "BPE";
    tok_json["model"]["vocab"] = std::move(vocab);
    tok_json["model"]["merges"] = Json::Array{};
    tok_json["decoder"]["type"] = "ByteLevel";
    tok_json["added_tokens"] = Json::Array{
        Json::Object{{"id", (int64_t)256}, {"content", "<|begin_of_text|>"}, {"special", true}},
        Json::Object{{"id", (int64_t)257}, {"content", "<|start|>"}, {"special", true}},
        Json::Object{{"id", (int64_t)258}, {"content", "<|message|>"}, {"special", true}},
        Json::Object{{"id", (int64_t)259}, {"content", "<|eot|>"}, {"special", true}},
    };

    const std::string tpl =
        "{%- set items = ['b', 'A', 'a', 'b'] -%}"
        "{%- set sorted = items | unique(case_sensitive=true) | sort(case_sensitive=true) -%}"
        "{%- set x = none -%}"
        "{%- set y = false -%}"
        "{%- set a = x is sameas false -%}"
        "{%- set b = x is not sameas false -%}"
        "{%- set c = y is sameas false -%}"
        "{{- '<|begin_of_text|><|start|>system<|message|>' ~ (sorted | join(',')) ~ ':' ~ (a|string) ~ ',' ~ (b|string) ~ ',' ~ (c|string) ~ '<|eot|><|start|>user<|message|>' ~ messages[0]['content'] ~ '<|eot|>' -}}";

    NativeTokenizer tok;
    std::string err;
    ASSERT_TRUE(tok.load_from_strings(tok_json.dump(), "{}", tpl, &err)) << err;
    Json msgs = Json::Array{Json::Object{{"role", "user"}, {"content", "hi"}}};
    std::string out = tok.render_chat_text(msgs, nullptr, nullptr, true);
    EXPECT_EQ(out, "<|begin_of_text|><|start|>system<|message|>A,a,b:False,True,True<|eot|><|start|>user<|message|>hi<|eot|>");
}

TEST(MuseGlimmerCpuTest, BlackwellFp4E2M1AndUe4m3QuantMathAndModeParsing) {
    // 1) Runtime mode parser
    BlackwellFp4Mode m = BlackwellFp4Mode::Off;
    EXPECT_TRUE(parse_blackwell_fp4_mode("auto", m));
    EXPECT_EQ(m, BlackwellFp4Mode::Auto);
    EXPECT_STREQ(blackwell_fp4_mode_name(m), "auto");

    EXPECT_TRUE(parse_blackwell_fp4_mode("ON", m));
    EXPECT_EQ(m, BlackwellFp4Mode::On);
    EXPECT_STREQ(blackwell_fp4_mode_name(m), "on");
    EXPECT_TRUE(parse_blackwell_fp4_mode("1", m));
    EXPECT_EQ(m, BlackwellFp4Mode::On);
    EXPECT_TRUE(parse_blackwell_fp4_mode("true", m));
    EXPECT_EQ(m, BlackwellFp4Mode::On);

    EXPECT_TRUE(parse_blackwell_fp4_mode("off", m));
    EXPECT_EQ(m, BlackwellFp4Mode::Off);
    EXPECT_STREQ(blackwell_fp4_mode_name(m), "off");
    EXPECT_TRUE(parse_blackwell_fp4_mode("0", m));
    EXPECT_EQ(m, BlackwellFp4Mode::Off);
    EXPECT_TRUE(parse_blackwell_fp4_mode("FALSE", m));
    EXPECT_EQ(m, BlackwellFp4Mode::Off);

    EXPECT_FALSE(parse_blackwell_fp4_mode("", m));
    EXPECT_FALSE(parse_blackwell_fp4_mode("maybe", m));
    EXPECT_FALSE(parse_blackwell_fp4_mode("2", m));

    // 2) E2M1 RNE encoder: exact round-trip for all 16 codes including -0.0f
    for (uint8_t nib = 0; nib < 16; ++nib) {
        EXPECT_EQ(float_to_e2m1_nibble_rne(e2m1_nibble_to_float(nib)), nib) << "nib=" << (int)nib;
    }
    // Exact tie-to-even midpoints (positive & negative)
    struct MidCase { float val; uint8_t pos_nib; uint8_t neg_nib; };
    const MidCase mids[] = {
        {0.25f, 0x0u, 0x8u}, // tie between 0 (even) and 0.5 (odd) -> 0
        {0.75f, 0x2u, 0xAu}, // tie between 0.5 (odd) and 1.0 (even) -> 1.0
        {1.25f, 0x2u, 0xAu}, // tie between 1.0 (even) and 1.5 (odd) -> 1.0
        {1.75f, 0x4u, 0xCu}, // tie between 1.5 (odd) and 2.0 (even) -> 2.0
        {2.50f, 0x4u, 0xCu}, // tie between 2.0 (even) and 3.0 (odd) -> 2.0
        {3.50f, 0x6u, 0xEu}, // tie between 3.0 (odd) and 4.0 (even) -> 4.0
        {5.00f, 0x6u, 0xEu}, // tie between 4.0 (even) and 6.0 (odd) -> 4.0
    };
    for (const auto& mc : mids) {
        EXPECT_EQ(float_to_e2m1_nibble_rne(mc.val), mc.pos_nib) << "val=" << mc.val;
        EXPECT_EQ(float_to_e2m1_nibble_rne(-mc.val), mc.neg_nib) << "val=" << -mc.val;
        // 1 ULP above any midpoint must always move to the upper code
        const float up = std::nextafter(mc.val, 10.0f);
        EXPECT_GT(float_to_e2m1_nibble_rne(up) & 7u, (mc.val == 0.25f || mc.val == 1.25f || mc.val == 2.5f || mc.val == 5.0f) ? (mc.pos_nib & 7u) : ((mc.pos_nib & 7u) - 1u));
    }
    // Saturation at +/-6.0
    EXPECT_EQ(float_to_e2m1_nibble_rne(6.01f), 0x7u);
    EXPECT_EQ(float_to_e2m1_nibble_rne(1000.0f), 0x7u);
    EXPECT_EQ(float_to_e2m1_nibble_rne(-6.01f), 0xFu);
    EXPECT_EQ(float_to_e2m1_nibble_rne(-1000.0f), 0xFu);

    // 3) UE4M3 RNE encoder: exact round-trip for all 127 finite non-negative codes 0x00..0x7E
    for (uint8_t code = 0; code <= 0x7Eu; ++code) {
        EXPECT_EQ(float_to_ue4m3_byte_rne(e4m3_byte_to_float(code)), code) << "code=" << (int)code;
    }
    // Non-positive, NaN, and overflow clamping (never produces 0x7F NaN!)
    EXPECT_EQ(float_to_ue4m3_byte_rne(0.0f), 0x00u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(-0.0f), 0x00u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(-5.0f), 0x00u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(std::numeric_limits<float>::quiet_NaN()), 0x00u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(448.0f), 0x7Eu);
    EXPECT_EQ(float_to_ue4m3_byte_rne(449.0f), 0x7Eu);
    EXPECT_EQ(float_to_ue4m3_byte_rne(1e12f), 0x7Eu);
    EXPECT_EQ(float_to_ue4m3_byte_rne(std::numeric_limits<float>::infinity()), 0x7Eu);
    // Subnormal RNE midpoints & subnormal->normal carry (7.5 * 2^-9 -> 0x08)
    constexpr float kSubUlp = 1.0f / 512.0f; // 2^-9
    EXPECT_EQ(float_to_ue4m3_byte_rne(0.5f * kSubUlp), 0x00u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(std::nextafter(0.5f * kSubUlp, 1.0f)), 0x01u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(1.5f * kSubUlp), 0x02u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(6.5f * kSubUlp), 0x06u);
    EXPECT_EQ(float_to_ue4m3_byte_rne(7.5f * kSubUlp), 0x08u);
}

} // namespace
} // namespace amperegen
