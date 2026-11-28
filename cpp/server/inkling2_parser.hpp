#pragma once
// Inkling-2-Mini structured output parser (streaming & non-streaming).
// Parses Thinking Machines Inkling control framing:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|><fn_name><|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>
//   <|message_model|><|content_invoke_tool_text|>...<|end_message|>
//   <|content_model_end_sampling|>

#include "server/json_lite.hpp"
#include "server/tool_parser.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace amperegen {

struct Inkling2ParsedMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

struct Inkling2StreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCallDelta> tool_deltas;
};

namespace inkling2_tokens {

inline constexpr std::string_view kMessageModel       = "<|message_model|>";
inline constexpr std::string_view kContentThinking    = "<|content_thinking|>";
inline constexpr std::string_view kContentText        = "<|content_text|>";
inline constexpr std::string_view kContentToolError   = "<|content_tool_error|>";
inline constexpr std::string_view kContentToolJson    = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kContentToolText    = "<|content_invoke_tool_text|>";
inline constexpr std::string_view kEndMessage         = "<|end_message|>";
inline constexpr std::string_view kEndSampling        = "<|content_model_end_sampling|>";

inline constexpr std::array<std::string_view, 18> kControlTokens = {
    "<|endoftext|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_image|>",
    "<|content_model_end_sampling|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_audio_input|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|audio_end|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_invoke_tool|>",
    "<|model_trigger_generation|>",
};

inline std::string strip_control_tokens(std::string s) {
    for (std::string_view tok : kControlTokens) {
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
            s.erase(pos, tok.size());
        }
    }
    return s;
}

// Length of longest suffix of `text` that is a proper prefix of any Inkling control token.
inline size_t trailing_partial_control_len(std::string_view text) {
    size_t best = 0;
    for (std::string_view tok : kControlTokens) {
        size_t max_k = std::min(text.size(), tok.size() - 1);
        for (size_t k = max_k; k > best; --k) {
            if (text.substr(text.size() - k) == tok.substr(0, k)) {
                best = k;
                break;
            }
        }
    }
    return best;
}

inline bool try_parse_tool_json_body(
    std::string_view body,
    int call_index,
    const std::string& id_prefix,
    ParsedToolCall& out
) {
    std::string trimmed = detail::trim_sv(body);
    if (trimmed.empty()) return false;
    try {
        Json payload = Json::parse(trimmed);
        if (!payload.is_object()) return false;
        if (!payload.contains("name") || !payload.at("name").is_string()) return false;
        if (!payload.contains("args") || !payload.at("args").is_object()) return false;
        std::string name = payload.at("name").as_string();
        if (name.empty()) return false;
        out.index = call_index;
        out.id = detail::make_call_id(id_prefix, call_index);
        out.name = std::move(name);
        out.arguments = payload.at("args").dump();
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace inkling2_tokens

// ============================================================================
// Streaming Inkling-2-Mini parser (handles thinking, text, and tool_calls)
// ============================================================================
class Inkling2StreamParser {
public:
    Inkling2StreamParser(bool enable_tool_parsing, std::string id_prefix)
        : enable_tools_(enable_tool_parsing), id_prefix_(std::move(id_prefix)) {}

    bool has_tool_calls() const { return tool_count_ > 0; }

    Inkling2StreamDelta feed(std::string_view delta) {
        if (!delta.empty()) buf_.append(delta);
        return parse_available(false);
    }

    Inkling2StreamDelta finish() {
        return parse_available(true);
    }

private:
    enum class Mode {
        SeekHeader, // Between messages or reading <|message_model|>[optional author name]
        Thinking,   // Inside <|content_thinking|> ... <|end_message|>
        Content,    // Inside <|content_text|> / <|content_tool_error|> ... <|end_message|>
        ToolJson,   // Inside <|content_invoke_tool_json|> ... <|end_message|>
        ToolText,   // Inside <|content_invoke_tool_text|> ... <|end_message|>
    };

    bool enable_tools_ = false;
    std::string id_prefix_;
    std::string buf_;
    Mode mode_ = Mode::SeekHeader;
    int tool_count_ = 0;

    Inkling2StreamDelta parse_available(bool is_final) {
        using namespace inkling2_tokens;
        Inkling2StreamDelta out;

        while (!buf_.empty()) {
            if (mode_ == Mode::SeekHeader) {
                // Find the earliest content-type marker
                struct Marker { size_t pos; size_t len; Mode next; };
                Marker best{std::string::npos, 0, Mode::Content};
                auto check = [&](std::string_view tok, Mode m) {
                    size_t p = buf_.find(tok);
                    if (p != std::string::npos && p < best.pos) {
                        best = Marker{p, tok.size(), m};
                    }
                };
                check(kContentThinking, Mode::Thinking);
                check(kContentText, Mode::Content);
                check(kContentToolError, Mode::Content);
                check(kContentToolJson, enable_tools_ ? Mode::ToolJson : Mode::Content);
                check(kContentToolText, enable_tools_ ? Mode::ToolText : Mode::Content);

                if (best.pos != std::string::npos) {
                    // Discard header prefix (e.g. <|message_model|>tool_name)
                    buf_.erase(0, best.pos + best.len);
                    mode_ = best.next;
                    continue;
                }

                // Strip standalone <|end_message|> / <|content_model_end_sampling|> if present
                size_t es = buf_.find(kEndSampling);
                if (es != std::string::npos) {
                    buf_.erase(es, kEndSampling.size());
                    continue;
                }
                size_t em = buf_.find(kEndMessage);
                if (em != std::string::npos) {
                    buf_.erase(0, em + kEndMessage.size());
                    continue;
                }

                // If finishing and unframed plain text remains, surface stripped text as content
                if (is_final) {
                    std::string cleaned = strip_control_tokens(buf_);
                    buf_.clear();
                    if (!cleaned.empty()) out.content_delta += cleaned;
                } else {
                    // Wait for content marker unless buffer clearly has no framing at all (> 128 chars without "<|")
                    if (buf_.find("<|") == std::string::npos && buf_.size() > 128) {
                        out.content_delta += buf_;
                        buf_.clear();
                    }
                }
                break;
            }

            // Inside Thinking, Content, ToolJson, or ToolText: look for <|end_message|> or <|content_model_end_sampling|>
            size_t end_pos = buf_.find(kEndMessage);
            size_t end_len = kEndMessage.size();
            size_t eos_pos = buf_.find(kEndSampling);
            if (eos_pos != std::string::npos && (end_pos == std::string::npos || eos_pos < end_pos)) {
                end_pos = eos_pos;
                end_len = kEndSampling.size();
            }

            if (mode_ == Mode::ToolJson || mode_ == Mode::ToolText) {
                if (end_pos == std::string::npos && !is_final) {
                    break; // Hold until tool payload closes so name & args stay atomic
                }
                std::string body = (end_pos != std::string::npos) ? buf_.substr(0, end_pos) : buf_;
                if (end_pos != std::string::npos) buf_.erase(0, end_pos + end_len);
                else buf_.clear();

                if (mode_ == Mode::ToolJson) {
                    ParsedToolCall tc;
                    if (try_parse_tool_json_body(strip_control_tokens(body), tool_count_, id_prefix_, tc)) {
                        ToolCallDelta hdr;
                        hdr.index = tc.index;
                        hdr.is_header = true;
                        hdr.id = tc.id;
                        hdr.name = tc.name;
                        hdr.arguments_delta = tc.arguments;
                        out.tool_deltas.push_back(std::move(hdr));
                        ++tool_count_;
                    } else {
                        std::string fallback = strip_control_tokens(body);
                        if (!fallback.empty()) out.content_delta += fallback;
                    }
                } else {
                    std::string cleaned = strip_control_tokens(body);
                    if (!cleaned.empty()) out.content_delta += cleaned;
                }
                mode_ = Mode::SeekHeader;
                continue;
            }

            // Streaming Thinking or Content
            if (end_pos != std::string::npos) {
                std::string chunk = strip_control_tokens(buf_.substr(0, end_pos));
                buf_.erase(0, end_pos + end_len);
                if (!chunk.empty()) {
                    if (mode_ == Mode::Thinking) out.reasoning_delta += chunk;
                    else out.content_delta += chunk;
                }
                mode_ = Mode::SeekHeader;
                continue;
            }

            if (is_final) {
                std::string chunk = strip_control_tokens(buf_);
                buf_.clear();
                if (!chunk.empty()) {
                    if (mode_ == Mode::Thinking) out.reasoning_delta += chunk;
                    else out.content_delta += chunk;
                }
                break;
            }

            // Stream safe prefix, holding back any trailing partial control token prefix
            size_t hold = trailing_partial_control_len(buf_);
            size_t safe_len = buf_.size() - hold;
            if (safe_len > 0) {
                std::string chunk = strip_control_tokens(buf_.substr(0, safe_len));
                buf_.erase(0, safe_len);
                if (!chunk.empty()) {
                    if (mode_ == Mode::Thinking) out.reasoning_delta += chunk;
                    else out.content_delta += chunk;
                }
            }
            break;
        }
        return out;
    }
};

// Non-streaming parser built directly on Inkling2StreamParser for 100% streaming/non-streaming parity!
inline Inkling2ParsedMessage parse_inkling2_non_stream(
    std::string_view raw_text,
    bool enable_tool_parsing,
    const std::string& id_prefix
) {
    Inkling2StreamParser parser(enable_tool_parsing, id_prefix);
    Inkling2StreamDelta d1 = parser.feed(raw_text);
    Inkling2StreamDelta d2 = parser.finish();

    Inkling2ParsedMessage res;
    res.reasoning_content = d1.reasoning_delta + d2.reasoning_delta;
    res.content = d1.content_delta + d2.content_delta;

    auto collect = [&](const std::vector<ToolCallDelta>& deltas) {
        for (const auto& td : deltas) {
            if (td.is_header) {
                res.tool_calls.push_back(ParsedToolCall{td.index, td.id, td.name, td.arguments_delta});
            } else if (!res.tool_calls.empty()) {
                res.tool_calls.back().arguments += td.arguments_delta;
            }
        }
    };
    collect(d1.tool_deltas);
    collect(d2.tool_deltas);
    return res;
}

} // namespace amperegen
