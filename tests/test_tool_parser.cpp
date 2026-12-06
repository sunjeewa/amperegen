#include "server/inkling2_parser.hpp"
#include "server/tool_parser.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace amperegen {
namespace {

class Qwen3CoderToolParserTest : public ::testing::Test {
protected:
    void SetUp() override {
        tools_ = Json::parse(R"([
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer"},
                            "cwd": {"type": ["string", "null"]}
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "offset": {"type": "integer"},
                            "limit": {"type": "integer"},
                            "raw": {"type": "boolean"},
                            "scale": {"type": "number"},
                            "tags": {"type": "array"},
                            "meta": {"type": "object"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ])");
    }

    void ExpectStreamMatchesNonStream(const std::string& text, NonStreamParseResult& ns) const {
        ns = parse_qwen3_coder_non_stream(text, &tools_, "call_test_");

        for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(11), size_t(37)}) {
            SCOPED_TRACE("chunk_step=" + std::to_string(step));
            Qwen3CoderStreamParser p(&tools_, "call_test_");
            std::string streamed_text;
            std::vector<ParsedToolCall> streamed_calls;

            auto apply = [&](const StreamParseOutput& o) {
                streamed_text += o.normal_text;
                for (const auto& d : o.tool_deltas) {
                    if (d.is_header) {
                        ASSERT_EQ(static_cast<int>(streamed_calls.size()), d.index);
                        streamed_calls.push_back(ParsedToolCall{d.index, d.id, d.name, d.arguments_delta});
                    } else {
                        ASSERT_GE(d.index, 0);
                        ASSERT_LT(d.index, static_cast<int>(streamed_calls.size()));
                        streamed_calls[static_cast<size_t>(d.index)].arguments += d.arguments_delta;
                    }
                }
            };

            for (size_t i = 0; i < text.size(); i += step) {
                apply(p.feed(std::string_view(text).substr(i, std::min(step, text.size() - i))));
            }
            apply(p.finish());

            std::string st_trim = streamed_text;
            if (!streamed_calls.empty()) {
                while (!st_trim.empty() && std::isspace(static_cast<unsigned char>(st_trim.back()))) {
                    st_trim.pop_back();
                }
            }
            EXPECT_EQ(st_trim, ns.normal_text);
            ASSERT_EQ(streamed_calls.size(), ns.tool_calls.size());
            for (size_t i = 0; i < streamed_calls.size(); ++i) {
                EXPECT_EQ(streamed_calls[i].id, ns.tool_calls[i].id);
                EXPECT_EQ(streamed_calls[i].name, ns.tool_calls[i].name);
                EXPECT_EQ(streamed_calls[i].arguments, ns.tool_calls[i].arguments);
                Json parsed_args = Json::parse(streamed_calls[i].arguments);
                EXPECT_TRUE(parsed_args.is_object());
            }
        }
    }

    Json tools_;
};

TEST_F(Qwen3CoderToolParserTest, SingleBashCallWithPrecedingProse) {
    const std::string s =
        "Let's inspect the directory layout and build files.\n\n"
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>\n"
        "ls -la && find . -maxdepth 2 -type f | head -50\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";

    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    EXPECT_EQ(ns.normal_text, "Let's inspect the directory layout and build files.");
    ASSERT_EQ(ns.tool_calls.size(), 1u);
    EXPECT_EQ(ns.tool_calls[0].name, "bash");
    Json args = Json::parse(ns.tool_calls[0].arguments);
    EXPECT_EQ(args.at("command").as_string(), "ls -la && find . -maxdepth 2 -type f | head -50");
}

TEST_F(Qwen3CoderToolParserTest, ParallelTypedParamsAndMultilineCode) {
    const std::string s =
        "<tool_call>\n"
        "<function=read>\n"
        "<parameter=path>\n"
        "src/main.cpp\n"
        "</parameter>\n"
        "<parameter=offset>\n"
        "42\n"
        "</parameter>\n"
        "<parameter=raw>\n"
        "true\n"
        "</parameter>\n"
        "<parameter=scale>\n"
        "1.5\n"
        "</parameter>\n"
        "<parameter=tags>\n"
        "[\"a\", \"b\"]\n"
        "</parameter>\n"
        "<parameter=meta>\n"
        "{\"k\": 123}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>\n"
        "cat <<'EOF' > /tmp/x.cpp\n"
        "#include <vector>\n"
        "int main() { return 1 < 2 ? 0 : 1; }\n"
        "EOF\n"
        "</parameter>\n"
        "<parameter=timeout>\n"
        "30\n"
        "</parameter>\n"
        "<parameter=cwd>\n"
        "null\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=noop>\n"
        "</function>\n"
        "</tool_call>";

    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    EXPECT_TRUE(ns.normal_text.empty());
    ASSERT_EQ(ns.tool_calls.size(), 3u);

    Json a0 = Json::parse(ns.tool_calls[0].arguments);
    EXPECT_EQ(a0.at("path").as_string(), "src/main.cpp");
    EXPECT_EQ(a0.at("offset").as_int(), 42);
    EXPECT_TRUE(a0.at("raw").as_bool());
    EXPECT_DOUBLE_EQ(a0.at("scale").as_double(), 1.5);
    EXPECT_EQ(a0.at("tags").as_array().size(), 2u);
    EXPECT_EQ(a0.at("meta").at("k").as_int(), 123);

    Json a1 = Json::parse(ns.tool_calls[1].arguments);
    EXPECT_EQ(a1.at("timeout").as_int(), 30);
    EXPECT_TRUE(a1.at("cwd").is_null());
    EXPECT_NE(a1.at("command").as_string().find("#include <vector>"), std::string::npos);

    EXPECT_EQ(ns.tool_calls[2].name, "noop");
    EXPECT_EQ(ns.tool_calls[2].arguments, "{}");
}

TEST_F(Qwen3CoderToolParserTest, PlainTextAngleBracketsAndPartialTagAtEof) {
    const std::string s = "Check if a < b and <div>ok</div> or ends with <tool";
    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    EXPECT_TRUE(ns.tool_calls.empty());
    EXPECT_EQ(ns.normal_text, s);
}

TEST_F(Qwen3CoderToolParserTest, JsonFallbackInsideToolCall) {
    const std::string s =
        "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"pwd\"}}\n</tool_call>";
    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    ASSERT_EQ(ns.tool_calls.size(), 1u);
    EXPECT_EQ(ns.tool_calls[0].name, "bash");
    EXPECT_EQ(Json::parse(ns.tool_calls[0].arguments).at("command").as_string(), "pwd");
}

TEST_F(Qwen3CoderToolParserTest, TruncatedMidParameterProducesValidClosedJson) {
    const std::string s = "<tool_call>\n<function=bash>\n<parameter=command>\necho hi";
    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    ASSERT_EQ(ns.tool_calls.size(), 1u);
    EXPECT_EQ(Json::parse(ns.tool_calls[0].arguments).at("command").as_string(), "echo hi");
}

TEST_F(Qwen3CoderToolParserTest, UnicodeAndQuotesInsideParameter) {
    const std::string s =
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>\n"
        "printf \"hello \\\"世界\\\" 🚀\\n\"\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    NonStreamParseResult ns;
    ExpectStreamMatchesNonStream(s, ns);
    ASSERT_EQ(ns.tool_calls.size(), 1u);
    EXPECT_EQ(Json::parse(ns.tool_calls[0].arguments).at("command").as_string(),
              "printf \"hello \\\"世界\\\" 🚀\\n\"");
}

void ExpectInkling2StreamParity(const std::string& raw, bool enable_tools, Inkling2ParsedMessage& ns) {
    ns = parse_inkling2_non_stream(raw, enable_tools, "call_ink_");
    for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(19), size_t(64)}) {
        SCOPED_TRACE("chunk_step=" + std::to_string(step));
        Inkling2StreamParser p(enable_tools, "call_ink_");
        std::string r_acc;
        std::string c_acc;
        std::vector<ParsedToolCall> tc_acc;
        auto apply = [&](const Inkling2StreamDelta& d) {
            r_acc += d.reasoning_delta;
            c_acc += d.content_delta;
            for (const auto& td : d.tool_deltas) {
                if (td.is_header) {
                    ASSERT_EQ(static_cast<int>(tc_acc.size()), td.index);
                    tc_acc.push_back(ParsedToolCall{td.index, td.id, td.name, td.arguments_delta});
                } else {
                    ASSERT_FALSE(tc_acc.empty());
                    tc_acc.back().arguments += td.arguments_delta;
                }
            }
        };
        for (size_t i = 0; i < raw.size(); i += step) {
            apply(p.feed(std::string_view(raw).substr(i, std::min(step, raw.size() - i))));
        }
        apply(p.finish());
        EXPECT_EQ(r_acc, ns.reasoning_content);
        EXPECT_EQ(c_acc, ns.content);
        ASSERT_EQ(tc_acc.size(), ns.tool_calls.size());
        for (size_t i = 0; i < tc_acc.size(); ++i) {
            EXPECT_EQ(tc_acc[i].id, ns.tool_calls[i].id);
            EXPECT_EQ(tc_acc[i].name, ns.tool_calls[i].name);
            EXPECT_EQ(tc_acc[i].arguments, ns.tool_calls[i].arguments);
        }
    }
}

TEST(Inkling2ParserTest, ThinkingAndFinalTextAnswer) {
    const std::string raw =
        "<|message_model|><|content_thinking|>2 + 2 = 4.<|end_message|>"
        "<|message_model|><|content_text|>4<|end_message|>"
        "<|content_model_end_sampling|>";
    Inkling2ParsedMessage ns;
    ExpectInkling2StreamParity(raw, true, ns);
    EXPECT_EQ(ns.reasoning_content, "2 + 2 = 4.");
    EXPECT_EQ(ns.content, "4");
    EXPECT_TRUE(ns.tool_calls.empty());
}

TEST(Inkling2ParserTest, ThinkingAndParallelJsonToolCalls) {
    const std::string raw =
        "<|message_model|><|content_thinking|>Check weather and time.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\",\"unit\":\"c\"}}<|end_message|>"
        "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"tz\":\"Asia/Tokyo\"}}<|end_message|>"
        "<|content_model_end_sampling|>";
    Inkling2ParsedMessage ns;
    ExpectInkling2StreamParity(raw, true, ns);
    EXPECT_EQ(ns.reasoning_content, "Check weather and time.");
    EXPECT_TRUE(ns.content.empty());
    ASSERT_EQ(ns.tool_calls.size(), 2u);
    EXPECT_EQ(ns.tool_calls[0].name, "get_weather");
    EXPECT_EQ(Json::parse(ns.tool_calls[0].arguments).at("city").as_string(), "Tokyo");
    EXPECT_EQ(ns.tool_calls[1].name, "get_time");
    EXPECT_EQ(Json::parse(ns.tool_calls[1].arguments).at("tz").as_string(), "Asia/Tokyo");
}

TEST(Inkling2ParserTest, LookalikeTokensAndMalformedToolJsonFallback) {
    const std::string raw =
        "<|message_model|><|content_text|>Use a < b or <|not_a_token|> safely.<|end_message|>"
        "<|message_model|><|content_invoke_tool_json|>{malformed json<|end_message|>";
    Inkling2ParsedMessage ns;
    ExpectInkling2StreamParity(raw, true, ns);
    EXPECT_TRUE(ns.tool_calls.empty());
    EXPECT_EQ(ns.content, "Use a < b or <|not_a_token|> safely.{malformed json");
}

TEST(Inkling2ParserTest, TruncatedMidThinking) {
    const std::string raw = "<|message_model|><|content_thinking|>Still reasoning about <";
    Inkling2ParsedMessage ns;
    ExpectInkling2StreamParity(raw, false, ns);
    EXPECT_EQ(ns.reasoning_content, "Still reasoning about <");
    EXPECT_TRUE(ns.content.empty());
}

TEST(Inkling2ParserTest, ToolsDisabledSurfacesToolPayloadAsContent) {
    const std::string raw =
        "<|message_model|><|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>";
    Inkling2ParsedMessage ns;
    ExpectInkling2StreamParity(raw, false, ns);
    EXPECT_TRUE(ns.tool_calls.empty());
    EXPECT_EQ(ns.content, "{\"name\":\"ping\",\"args\":{}}");
}

} // namespace
} // namespace amperegen
