#include "model/muse_glimmer_config.hpp"
#include "server/muse_glimmer_parser.hpp"
#include "server/tokenizer.hpp"

#include <gtest/gtest.h>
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

} // namespace
} // namespace amperegen
