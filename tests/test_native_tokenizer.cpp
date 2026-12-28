// Native C++20 tokenizer (PCRE2 + utf8proc + ByteLevel BPE) + minja chat-template GoogleTest suite
// and live HuggingFace AutoTokenizer parity harness (--parity <model_dir>).

#include "server/json_lite.hpp"
#include "server/tokenizer.hpp"
#include "server/mistral_parser.hpp"
#include "model/nemochonk_config.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace amperegen {
namespace {

// Build a minimal valid ByteLevel tokenizer.json containing all 256 byte tokens plus custom merges & added tokens.
std::string make_synthetic_tokenizer_json(bool array_merges) {
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    auto encode_cp = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };

    std::string b2u[256];
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        b2u[b] = encode_cp(cp);
    }

    auto j_vocab = Json::Object{};
    for (int b = 0; b < 256; ++b) {
        j_vocab[b2u[b]] = b;
    }
    // Merged tokens:
    // 256: "  " (Ġ + Ġ)
    // 257: "    " (ĠĠ + ĠĠ)
    // 258: "he"
    // 259: "ll"
    // 260: "hell"
    // 261: "hello"
    // 262: "é" (UTF-8 bytes 0xC3 0xA9)
    std::string sp = b2u[static_cast<unsigned char>(' ')];
    std::string sp2 = sp + sp;
    std::string sp4 = sp2 + sp2;
    std::string e_acute = b2u[0xC3] + b2u[0xA9];
    j_vocab[sp2] = 256;
    j_vocab[sp4] = 257;
    j_vocab["he"] = 258;
    j_vocab["ll"] = 259;
    j_vocab["hell"] = 260;
    j_vocab["hello"] = 261;
    j_vocab[e_acute] = 262;

    Json::Array merges;
    auto add_merge = [&](const std::string& a, const std::string& b) {
        if (array_merges) {
            Json::Array pair;
            pair.emplace_back(a);
            pair.emplace_back(b);
            merges.emplace_back(std::move(pair));
        } else {
            merges.emplace_back(a + " " + b);
        }
    };
    add_merge(sp, sp);
    add_merge(sp2, sp2);
    add_merge("h", "e");
    add_merge("l", "l");
    add_merge("he", "ll");
    add_merge("hell", "o");
    add_merge(b2u[0xC3], b2u[0xA9]);

    Json::Array added;
    auto add_tok = [&](int id, const std::string& content, bool special) {
        Json o;
        o["id"] = id;
        o["content"] = content;
        o["single_word"] = false;
        o["lstrip"] = false;
        o["rstrip"] = false;
        o["normalized"] = false;
        o["special"] = special;
        added.push_back(std::move(o));
    };
    add_tok(300, "<|im_start|>", true);
    add_tok(301, "<|im_end|>", true);
    add_tok(302, "<|im_start|>extended", true); // tests LeftmostLongest over <|im_start|>
    add_tok(303, "<think>", false);
    add_tok(304, "</think>", false);

    Json root;
    root["normalizer"]["type"] = "NFC";
    Json split_pt;
    split_pt["type"] = "Split";
    split_pt["pattern"]["Regex"] =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    split_pt["behavior"] = "Isolated";
    split_pt["invert"] = false;
    Json bl_pt;
    bl_pt["type"] = "ByteLevel";
    bl_pt["add_prefix_space"] = false;
    bl_pt["trim_offsets"] = true;
    bl_pt["use_regex"] = false;
    root["pre_tokenizer"]["type"] = "Sequence";
    root["pre_tokenizer"]["pretokenizers"] = Json::Array{std::move(split_pt), std::move(bl_pt)};
    root["decoder"]["type"] = "ByteLevel";
    root["added_tokens"] = std::move(added);
    root["model"]["type"] = "BPE";
    root["model"]["vocab"] = std::move(j_vocab);
    root["model"]["merges"] = std::move(merges);
    return root.dump();
}

const char* kMiniQwenTemplate = R"JINJA(
{%- if enable_thinking is undefined or enable_thinking is true -%}
  {%- set r_inst = 'THINK_ON' -%}
{%- else -%}
  {%- set r_inst = '' -%}
{%- endif -%}
{%- if tools and tools is iterable and tools is not mapping -%}
{{- '<|im_start|>system\n' -}}
{%- if r_inst -%}{{- r_inst + '\n' -}}{%- endif -%}
{{- '<tools>' -}}
{%- for t in tools -%}{{- '\n' -}}{{- t | tojson -}}{%- endfor -%}
{{- '\n</tools>' -}}
{%- if messages[0].role == 'system' -%}{{- '\n' + (messages[0].content | trim) -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- elif messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + (messages[0].content | trim) + '<|im_end|>\n' -}}
{%- endif -%}
{%- for m in messages -%}
  {%- if m.role == 'user' -%}
    {{- '<|im_start|>user\n' + (m.content | trim) + '<|im_end|>\n' -}}
  {%- elif m.role == 'assistant' -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if m.reasoning_content is string and m.reasoning_content -%}
      {{- '<think>\n' + (m.reasoning_content | trim) + '\n</think>\n' -}}
    {%- endif -%}
    {%- if m.content is string -%}{{- m.content | trim -}}{%- endif -%}
    {%- if m.tool_calls -%}
      {%- for tc in m.tool_calls -%}
        {%- set fn = tc.function if tc.function is defined else tc -%}
        {{- '<tool_call><fn=' + fn.name + '>' -}}
        {%- for k, v in fn.arguments | items -%}
          {{- k + '=' + (v | string if v is string else v | tojson | safe) + ';' -}}
        {%- endfor -%}
        {{- '</tool_call>' -}}
      {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
  {%- elif m.role == 'tool' -%}
    {{- '<|im_start|>user\n<tool_response>' + (m.content | trim) + '</tool_response><|im_end|>\n' -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- '<|im_start|>assistant\n' -}}
  {%- if enable_thinking is defined and enable_thinking is false -%}
    {{- '<think>\n\n</think>\n\n' -}}
  {%- else -%}
    {{- '<think>\n' -}}
  {%- endif -%}
{%- endif -%}
)JINJA";

class NativeTokenizerTest : public ::testing::TestWithParam<bool> {
protected:
    void SetUp() override {
        std::string tj = make_synthetic_tokenizer_json(GetParam());
        std::string err;
        ASSERT_TRUE(tok_.load_from_strings(
            tj,
            R"({"eos_token":"<|im_end|>","clean_up_tokenization_spaces":false})",
            kMiniQwenTemplate,
            &err))
            << "load_from_strings failed: " << err;
    }

    NativeTokenizer tok_;
};

TEST_P(NativeTokenizerTest, LoadsExpectedMetadata) {
    EXPECT_TRUE(tok_.loaded());
    EXPECT_TRUE(tok_.has_chat_template());
    EXPECT_EQ(tok_.merge_count(), 7u);
    EXPECT_EQ(tok_.added_token_count(), 5u);
}

TEST_P(NativeTokenizerTest, BasicBpeMergeOrder) {
    auto ids = tok_.encode("hello");
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0], 261);
    EXPECT_EQ(tok_.decode(ids), "hello");
}

TEST_P(NativeTokenizerTest, LeftmostFirstTieBreakingSmallStackPath) {
    auto ids = tok_.encode("    ");
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0], 257);
    EXPECT_EQ(tok_.decode(ids), "    ");
}

TEST_P(NativeTokenizerTest, LongPieceMinHeapPath) {
    std::string sp40(40, ' ');
    auto ids = tok_.encode(sp40);
    ASSERT_EQ(ids.size(), 10u);
    for (int32_t id : ids) {
        EXPECT_EQ(id, 257);
    }
    EXPECT_EQ(tok_.decode(ids), sp40);
}

TEST_P(NativeTokenizerTest, NfcNormalizationEquivalence) {
    auto ids_nfc = tok_.encode("\xC3\xA9");
    auto ids_nfd = tok_.encode("e\xCC\x81");
    ASSERT_EQ(ids_nfc.size(), 1u);
    EXPECT_EQ(ids_nfc[0], 262);
    EXPECT_EQ(ids_nfd, ids_nfc);
}

TEST_P(NativeTokenizerTest, AddedTokenLeftmostLongestMatching) {
    auto ids = tok_.encode("<|im_start|>extended<|im_start|>hello<|im_end|>");
    ASSERT_EQ(ids.size(), 4u);
    EXPECT_EQ(ids[0], 302);
    EXPECT_EQ(ids[1], 300);
    EXPECT_EQ(ids[2], 261);
    EXPECT_EQ(ids[3], 301);
    EXPECT_EQ(tok_.decode(ids, true), "hello");
    EXPECT_EQ(tok_.decode(ids, false), "<|im_start|>extended<|im_start|>hello<|im_end|>");
}

TEST_P(NativeTokenizerTest, UnicodeAndEmojiRoundTrip) {
    const std::string uni = "Hello 世界 🚀 café 're 12345\n  indented";
    auto ids = tok_.encode(uni);
    EXPECT_EQ(tok_.decode(ids), uni);
}

TEST_P(NativeTokenizerTest, MinjaChatTemplateThinkingAndTools) {
    Json msgs = Json::parse(R"JSON([
        {"role": "developer", "content": "Rule A"},
        {"role": "system", "content": "Rule B"},
        {"role": "user", "content": "Check weather"},
        {"role": "assistant", "reasoning": "Need tool", "content": null,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\":\"Melbourne\",\"days\":3}"}}]},
        {"role": "tool", "content": "22C sunny"}
    ])JSON");
    Json tools = Json::parse(R"JSON([{"type":"function","function":{"name":"get_weather"}}])JSON");

    ChatRenderResult r_think = tok_.render_chat(msgs, &tools, nullptr, true);
    EXPECT_TRUE(r_think.in_think);
    EXPECT_NE(r_think.rendered_text.find("Rule A\n\nRule B"), std::string::npos);
    EXPECT_NE(r_think.rendered_text.find("THINK_ON"), std::string::npos);
    EXPECT_NE(r_think.rendered_text.find("<think>\nNeed tool\n</think>"), std::string::npos);
    EXPECT_NE(r_think.rendered_text.find("city=Melbourne;"), std::string::npos);
    EXPECT_NE(r_think.rendered_text.find("days=3;"), std::string::npos);
    EXPECT_NE(r_think.rendered_text.find("<tool_response>22C sunny</tool_response>"), std::string::npos);
    EXPECT_FALSE(r_think.token_ids.empty());

    Json kw_none = Json::parse(R"({"reasoning_effort": "none"})");
    ChatRenderResult r_nothink = tok_.render_chat(msgs, &tools, &kw_none, true);
    EXPECT_FALSE(r_nothink.in_think);
    EXPECT_EQ(r_nothink.rendered_text.find("THINK_ON"), std::string::npos);
    EXPECT_NE(r_nothink.rendered_text.find("<think>\n\n</think>\n\n"), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(
    MergeFormats,
    NativeTokenizerTest,
    ::testing::Bool(),
    [](const ::testing::TestParamInfo<bool>& info) {
        return info.param ? "ArrayMerges" : "StringMerges";
    });

TEST(NativeTokenizerTiktokenTest, LoadsTiktokenModelAndChatFallback) {
    auto b64_enc = [](const std::string& in) -> std::string {
        static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        int val = 0, valb = -6;
        for (unsigned char c : in) {
            val = (val << 8) + c;
            valb += 8;
            while (valb >= 0) {
                out.push_back(kB64[(val >> valb) & 0x3F]);
                valb -= 6;
            }
        }
        if (valb > -6) out.push_back(kB64[((val << 8) >> (valb + 8)) & 0x3F]);
        while (out.size() % 4) out.push_back('=');
        return out;
    };

    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "amperegen_tiktoken_unit_test";
    fs::create_directories(dir);

    {
        std::ofstream mf(dir / "tiktoken.model", std::ios::binary);
        for (int b = 0; b < 256; ++b) {
            std::string s(1, static_cast<char>(b));
            mf << b64_enc(s) << " " << b << "\n";
        }
        mf << b64_enc("he") << " 256\n";
        mf << b64_enc("ll") << " 257\n";
        mf << b64_enc("hell") << " 258\n";
        mf << b64_enc("hello") << " 259\n";
    }
    {
        std::ofstream cf(dir / "tokenizer_config.json", std::ios::binary);
        cf << R"JSON({
            "eos_token": "<|im_end|>",
            "clean_up_tokenization_spaces": false,
            "added_tokens_decoder": {
                "300": {"content": "<|im_start|>", "special": true},
                "301": {"content": "<|im_end|>", "special": true},
                "302": {"content": "<|vision_start|>", "special": true},
                "303": {"content": "<|image_pad|>", "special": true},
                "304": {"content": "<|vision_end|>", "special": true}
            }
        })JSON";
    }

    NativeTokenizer tok;
    std::string err;
    ASSERT_TRUE(tok.load_from_model_dir(dir.string(), &err)) << err;
    EXPECT_TRUE(tok.loaded());
    EXPECT_TRUE(tok.has_chat_template());

    auto ids = tok.encode("<|im_start|>hello<|im_end|>");
    ASSERT_EQ(ids.size(), 3u);
    EXPECT_EQ(ids[0], 300);
    EXPECT_EQ(ids[1], 259);
    EXPECT_EQ(ids[2], 301);
    EXPECT_EQ(tok.decode(ids, true), "hello");
    EXPECT_EQ(tok.decode(ids, false), "<|im_start|>hello<|im_end|>");

    Json msgs = Json::parse(R"([{"role":"user","content":"hello"}])");
    auto cr = tok.render_chat(msgs, nullptr, nullptr, true);
    EXPECT_NE(cr.rendered_text.find("<|im_start|>user\nhello<|im_end|>"), std::string::npos);
    EXPECT_NE(cr.rendered_text.find("<|im_start|>assistant\n"), std::string::npos);

    Json mm_msgs = Json::parse(R"([{"role":"user","content":[{"type":"image_url"},{"type":"text","text":"hello"}]}])");
    auto mm_cr = tok.render_chat(mm_msgs, nullptr, nullptr, true);
    EXPECT_NE(mm_cr.rendered_text.find("<|vision_start|><|image_pad|><|vision_end|>hello"), std::string::npos);
    int img_pad_count = 0;
    for (int32_t id : mm_cr.token_ids) {
        if (id == 303) ++img_pad_count;
    }
    EXPECT_EQ(img_pad_count, 1);

    // Fallback Qwen4 template must also render tools, assistant tool_calls, tool responses, and thinking controls
    Json tool_msgs = Json::parse(R"JSON([
        {"role":"system","content":"You are a coding agent."},
        {"role":"user","content":"Read /etc/hostname"},
        {"role":"assistant","reasoning_content":"Need read_file","content":null,
         "tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/etc/hostname\"}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"myhost"}
    ])JSON");
    Json tools = Json::parse(R"JSON([{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])JSON");
    auto tool_cr = tok.render_chat(tool_msgs, &tools, nullptr, true);
    EXPECT_TRUE(tool_cr.in_think);
    EXPECT_NE(tool_cr.rendered_text.find("<tools>"), std::string::npos);
    EXPECT_NE(tool_cr.rendered_text.find("\"read_file\""), std::string::npos);
    EXPECT_NE(tool_cr.rendered_text.find("<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n</function>\n</tool_call>"), std::string::npos);
    EXPECT_NE(tool_cr.rendered_text.find("<|im_start|>tool\nmyhost\n<|im_end|>\n"), std::string::npos);

    Json kw_off = Json::parse(R"({"enable_thinking": false})");
    auto nothink_cr = tok.render_chat(msgs, &tools, &kw_off, true);
    EXPECT_FALSE(nothink_cr.in_think);
    EXPECT_NE(nothink_cr.rendered_text.find("Reasoning effort is set to off."), std::string::npos);
    EXPECT_NE(nothink_cr.rendered_text.find("<|im_start|>assistant\n<think></think>"), std::string::npos);

    fs::remove_all(dir);
}

TEST(NativeTokenizerTest, TekkenV15LoadEncodeDecodeAndChatTemplate) {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / "amperegen_test_tekken_v15";
    fs::remove_all(dir);
    fs::create_directories(dir);

    auto b64_encode = [](std::string_view in) -> std::string {
        static const char* kT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        int val = 0, valb = -6;
        for (unsigned char c : in) {
            val = (val << 8) + c;
            valb += 8;
            while (valb >= 0) {
                out.push_back(kT[(val >> valb) & 0x3F]);
                valb -= 6;
            }
        }
        if (valb > -6) out.push_back(kT[((val << 8) >> (valb + 8)) & 0x3F]);
        while (out.size() % 4) out.push_back('=');
        return out;
    };

    // Build synthetic tekken.json (num_special=100, 256 byte tokens + merged pieces + Mistral v15 specials)
    std::string tk = R"JSON({
        "config": {
            "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+|\\s+",
            "default_num_special_tokens": 100,
            "version": "v15"
        },
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]}
        },
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
            {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
            {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 10, "token_str": "[IMG]", "is_control": true},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
            {"rank": 32, "token_str": "[ARGS]", "is_control": true},
            {"rank": 34, "token_str": "[THINK]", "is_control": false},
            {"rank": 35, "token_str": "[/THINK]", "is_control": false},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
        ],
        "vocab": [)JSON";
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        if (b > 0) tk += ",";
        tk += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_encode(s) + "\"}";
    }
    tk += ",{\"rank\":256,\"token_bytes\":\"" + b64_encode("he") + "\"}";
    tk += ",{\"rank\":257,\"token_bytes\":\"" + b64_encode("ll") + "\"}";
    tk += ",{\"rank\":258,\"token_bytes\":\"" + b64_encode("hell") + "\"}";
    tk += ",{\"rank\":259,\"token_bytes\":\"" + b64_encode("hello") + "\"}";
    tk += "]}";

    {
        std::ofstream f(dir / "tekken.json", std::ios::binary);
        f << tk;
    }

    // 1) Standalone BpeDetokenizer tekken.json loader
    BpeDetokenizer detok;
    std::string derr;
    ASSERT_TRUE(detok.load_from_model_dir(dir.string(), &derr)) << derr;
    EXPECT_EQ(detok.decode({1, 3, 359, 4, 2}, true), "hello");
    EXPECT_EQ(detok.decode({34, 359, 35}, true, true), "[THINK]hello[/THINK]");

    // 2) NativeTokenizer tekken.json encode/decode + Mistral v15 chat template
    NativeTokenizer tok;
    std::string err;
    ASSERT_TRUE(tok.load_from_model_dir(dir.string(), &err)) << err;
    EXPECT_TRUE(tok.loaded());
    EXPECT_TRUE(tok.has_chat_template());

    auto ids = tok.encode("<s>[INST]hello[/INST]</s>");
    ASSERT_EQ(ids.size(), 5u);
    EXPECT_EQ(ids[0], 1);
    EXPECT_EQ(ids[1], 3);
    EXPECT_EQ(ids[2], 359); // rank 259 + num_special 100
    EXPECT_EQ(ids[3], 4);
    EXPECT_EQ(ids[4], 2);
    EXPECT_EQ(tok.decode(ids, true), "hello");
    EXPECT_EQ(tok.decode(ids, false), "<s>[INST]hello[/INST]</s>");

    Json msgs = Json::parse(R"JSON([
        {"role":"system","content":"Be concise."},
        {"role":"user","content":"hello"}
    ])JSON");
    Json tools = Json::parse(R"JSON([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])JSON");
    auto cr = tok.render_chat(msgs, &tools, nullptr, true);
    EXPECT_NE(cr.rendered_text.find("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"), std::string::npos);
    EXPECT_NE(cr.rendered_text.find("[AVAILABLE_TOOLS]"), std::string::npos);
    EXPECT_NE(cr.rendered_text.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"), std::string::npos);
    EXPECT_NE(cr.rendered_text.find("[INST]hello[/INST]"), std::string::npos);
    ASSERT_FALSE(cr.token_ids.empty());
    EXPECT_EQ(cr.token_ids[0], 1); // <s>

    Json kw_low = Json::parse(R"({"reasoning_effort": "low"})");
    auto cr_low = tok.render_chat(msgs, nullptr, &kw_low, true);
    EXPECT_NE(cr_low.rendered_text.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"), std::string::npos);

    Json kw_off = Json::parse(R"({"enable_thinking": false})");
    auto cr_off = tok.render_chat(msgs, nullptr, &kw_off, true);
    EXPECT_EQ(cr_off.rendered_text.find("[MODEL_SETTINGS]"), std::string::npos);
    EXPECT_NE(cr_off.rendered_text.find("[/INST][THINK][/THINK]"), std::string::npos);

    fs::remove_all(dir);
}

TEST(MistralParserTest, StreamingAndNonStreamingThinkAndToolCalls) {
    const std::string raw =
        "[THINK]Let me check the weather.[/THINK]\n"
        "Calling tool now.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}[TOOL_CALLS]get_time[ARGS]{\"tz\":\"JST\"}";

    // Non-streaming
    auto ns = parse_mistral_non_stream(raw, /*start_in_think=*/false, /*enable_tools=*/true, "call_t_");
    EXPECT_EQ(ns.reasoning_content, "Let me check the weather.");
    EXPECT_EQ(ns.content, "Calling tool now.");
    ASSERT_EQ(ns.tool_calls.size(), 2u);
    EXPECT_EQ(ns.tool_calls[0].name, "get_weather");
    EXPECT_EQ(ns.tool_calls[0].arguments, "{\"city\":\"Tokyo\"}");
    EXPECT_EQ(ns.tool_calls[1].name, "get_time");
    EXPECT_EQ(ns.tool_calls[1].arguments, "{\"tz\":\"JST\"}");

    // Streaming with 2-char chunks (splits across every structural tag!)
    MistralStreamParser sp(/*start_in_think=*/false, /*enable_tools=*/true, "call_s_");
    std::string r_acc, c_acc;
    std::vector<ToolCallDelta> tds;
    for (size_t i = 0; i < raw.size(); i += 2) {
        auto d = sp.feed(std::string_view(raw).substr(i, std::min<size_t>(2, raw.size() - i)));
        r_acc += d.reasoning_delta;
        c_acc += d.content_delta;
        for (auto& td : d.tool_deltas) tds.push_back(std::move(td));
    }
    auto tail = sp.finish();
    r_acc += tail.reasoning_delta;
    c_acc += tail.content_delta;
    for (auto& td : tail.tool_deltas) tds.push_back(std::move(td));

    EXPECT_EQ(r_acc, ns.reasoning_content);
    EXPECT_EQ(c_acc, ns.content);
    ASSERT_EQ(tds.size(), 2u);
    EXPECT_EQ(tds[0].name, "get_weather");
    EXPECT_EQ(tds[1].name, "get_time");
    EXPECT_TRUE(sp.has_tool_calls());

    // Prompt-opened [THINK] mode
    auto ns2 = parse_mistral_non_stream("2+2=4[/THINK]\n4", /*start_in_think=*/true, /*enable_tools=*/false, "call_");
    EXPECT_EQ(ns2.reasoning_content, "2+2=4");
    EXPECT_EQ(ns2.content, "4");
}

TEST(NemoChonkConfigTest, HybridLayerPatternMatchesSpec) {
    auto blocks = parse_nemochonk_pattern(NemoChonkConfig::NANO_95B_PATTERN);
    ASSERT_EQ(blocks.size(), static_cast<size_t>(NemoChonkConfig::NUM_BLOCKS));
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const auto& b : blocks) {
        if (b.mixer == NemoChonkMixerType::GDP) ++n_gdp;
        else ++n_dsa;
        if (b.ffn == NemoChonkFfnType::MoE) ++n_moe;
        else if (b.ffn == NemoChonkFfnType::Dense) ++n_dense;
        else ++n_none;
    }
    EXPECT_EQ(n_gdp, NemoChonkConfig::NUM_GDP_LAYERS);
    EXPECT_EQ(n_dsa, NemoChonkConfig::NUM_DSA_LAYERS);
    EXPECT_EQ(n_moe, NemoChonkConfig::NUM_MOE_LAYERS);
    EXPECT_EQ(n_dense, NemoChonkConfig::NUM_DENSE_FFN_LAYERS);
    EXPECT_EQ(n_none, 8);
    // Block 0: M- (GDP@0 + Dense@1), Block 2: M (GDP@4 + None), Block 3: *E (DSA@5 + MoE@5), Block 39: M- (GDP@70 + Dense@71)
    EXPECT_EQ(blocks[0].mixer, NemoChonkMixerType::GDP);
    EXPECT_EQ(blocks[0].mixer_sublayer_idx, 0);
    EXPECT_EQ(blocks[0].ffn, NemoChonkFfnType::Dense);
    EXPECT_EQ(blocks[0].ffn_sublayer_idx, 1);
    EXPECT_EQ(blocks[2].mixer, NemoChonkMixerType::GDP);
    EXPECT_EQ(blocks[2].mixer_sublayer_idx, 4);
    EXPECT_EQ(blocks[2].ffn, NemoChonkFfnType::None);
    EXPECT_EQ(blocks[3].mixer, NemoChonkMixerType::DSA);
    EXPECT_EQ(blocks[3].mixer_sublayer_idx, 5);
    EXPECT_EQ(blocks[3].ffn, NemoChonkFfnType::MoE);
    EXPECT_EQ(blocks[3].ffn_sublayer_idx, 5);
    EXPECT_EQ(blocks[39].mixer, NemoChonkMixerType::GDP);
    EXPECT_EQ(blocks[39].mixer_sublayer_idx, 70);
    EXPECT_EQ(blocks[39].ffn, NemoChonkFfnType::Dense);
    EXPECT_EQ(blocks[39].ffn_sublayer_idx, 71);
}

int run_parity_server(const std::string& model_dir) {
    NativeTokenizer tok;
    std::string err;
    if (!tok.load_from_model_dir(model_dir, &err)) {
        fprintf(stderr, "FATAL: failed to load %s: %s\n", model_dir.c_str(), err.c_str());
        return 1;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        Json resp;
        try {
            Json req = Json::parse(line);
            std::string op = req.at("op").as_string();
            if (op == "encode") {
                bool add_sp = req.contains("add_special_tokens") && req.at("add_special_tokens").as_bool(false);
                auto ids = tok.encode(req.at("text").as_string(), add_sp);
                Json::Array arr;
                arr.reserve(ids.size());
                for (int32_t id : ids) arr.emplace_back(static_cast<int64_t>(id));
                resp["ids"] = std::move(arr);
            } else if (op == "decode") {
                bool skip_sp = !req.contains("skip_special_tokens") || req.at("skip_special_tokens").as_bool(true);
                std::vector<int32_t> ids;
                for (const auto& x : req.at("ids").as_array()) ids.push_back(static_cast<int32_t>(x.as_int()));
                resp["text"] = tok.decode(ids, skip_sp);
            } else if (op == "render_chat") {
                const Json* tools = (req.contains("tools") && !req.at("tools").is_null()) ? &req.at("tools") : nullptr;
                const Json* kw = (req.contains("kwargs") && req.at("kwargs").is_object()) ? &req.at("kwargs") : nullptr;
                bool add_gen = !req.contains("add_generation_prompt") || req.at("add_generation_prompt").as_bool(true);
                ChatRenderResult cr = tok.render_chat(req.at("messages"), tools, kw, add_gen);
                resp["rendered"] = cr.rendered_text;
                resp["in_think"] = cr.in_think;
                resp["sys_prefix_len"] = cr.sys_prefix_len;
                Json::Array arr;
                arr.reserve(cr.token_ids.size());
                for (int32_t id : cr.token_ids) arr.emplace_back(static_cast<int64_t>(id));
                resp["ids"] = std::move(arr);
            } else {
                resp["error"] = "unknown op";
            }
        } catch (const std::exception& e) {
            resp["error"] = std::string(e.what());
        }
        std::cout << resp.dump() << "\n" << std::flush;
    }
    return 0;
}

} // namespace
} // namespace amperegen

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--parity") {
        return amperegen::run_parity_server(argv[2]);
    }
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
