#pragma once
// Mistral Tekken v15 structured output parser (streaming & non-streaming).
// Parses Mistral v15 reasoning and tool-call framing:
//   [THINK]...[/THINK]
//   [TOOL_CALLS]func_name[ARGS]{"arg": "val"}[TOOL_CALLS]func2[ARGS]{...}

#include "server/json_lite.hpp"
#include "server/tool_parser.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace amperegen {

struct MistralParsedMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

struct MistralStreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCallDelta> tool_deltas;
};

namespace mistral_tokens {

inline constexpr std::string_view kThinkOpen  = "[THINK]";
inline constexpr std::string_view kThinkClose = "[/THINK]";
inline constexpr std::string_view kToolCalls  = "[TOOL_CALLS]";
inline constexpr std::string_view kArgs       = "[ARGS]";

inline constexpr std::array<std::string_view, 4> kMarkers = {
    kThinkOpen,
    kThinkClose,
    kToolCalls,
    kArgs,
};

// Longest suffix of `text` that is a proper prefix of any Mistral structural marker.
inline size_t trailing_partial_marker_len(std::string_view text) {
    size_t best = 0;
    for (std::string_view tok : kMarkers) {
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

inline bool try_parse_mistral_tool_call(
    std::string_view raw_call,
    int call_index,
    const std::string& id_prefix,
    ParsedToolCall& out
) {
    size_t args_pos = raw_call.find(kArgs);
    if (args_pos == std::string_view::npos) return false;
    std::string name = detail::trim_sv(raw_call.substr(0, args_pos));
    std::string args = detail::trim_sv(raw_call.substr(args_pos + kArgs.size()));
    if (name.empty()) return false;
    if (args.empty()) args = "{}";
    try {
        Json parsed = Json::parse(args);
        args = parsed.dump();
    } catch (...) {
        // Keep raw JSON string if model emitted slightly non-strict args
    }
    out.index = call_index;
    out.id = detail::make_call_id(id_prefix, call_index);
    out.name = std::move(name);
    out.arguments = std::move(args);
    return true;
}

} // namespace mistral_tokens

class MistralStreamParser {
public:
    MistralStreamParser(bool start_in_think, bool enable_tool_parsing, std::string id_prefix)
        : mode_(start_in_think ? Mode::Thinking : Mode::Content),
          enable_tools_(enable_tool_parsing),
          id_prefix_(std::move(id_prefix)) {}

    bool has_tool_calls() const { return tool_count_ > 0; }

    MistralStreamDelta feed(std::string_view delta) {
        if (!delta.empty()) buf_.append(delta);
        return parse_available(false);
    }

    MistralStreamDelta finish() {
        return parse_available(true);
    }

private:
    enum class Mode {
        Content,
        Thinking,
        ToolCall,
    };

    Mode mode_ = Mode::Content;
    bool enable_tools_ = false;
    bool trim_leading_content_nl_ = false;
    std::string id_prefix_;
    std::string buf_;
    int tool_count_ = 0;

    void emit_tool_payload(std::string_view payload, MistralStreamDelta& out) {
        ParsedToolCall tc;
        if (mistral_tokens::try_parse_mistral_tool_call(payload, tool_count_, id_prefix_, tc)) {
            ToolCallDelta hdr;
            hdr.index = tc.index;
            hdr.is_header = true;
            hdr.id = tc.id;
            hdr.name = tc.name;
            hdr.arguments_delta = tc.arguments;
            out.tool_deltas.push_back(std::move(hdr));
            ++tool_count_;
        } else {
            std::string trimmed = detail::trim_sv(payload);
            if (!trimmed.empty()) out.content_delta += trimmed;
        }
    }

    MistralStreamDelta parse_available(bool is_final) {
        using namespace mistral_tokens;
        MistralStreamDelta out;

        while (!buf_.empty()) {
            if (mode_ == Mode::Thinking) {
                size_t close_pos = buf_.find(kThinkClose);
                if (close_pos != std::string::npos) {
                    if (close_pos > 0) out.reasoning_delta.append(buf_, 0, close_pos);
                    buf_.erase(0, close_pos + kThinkClose.size());
                    mode_ = Mode::Content;
                    trim_leading_content_nl_ = true;
                    continue;
                }
                if (is_final) {
                    out.reasoning_delta.append(buf_);
                    buf_.clear();
                } else {
                    size_t hold = trailing_partial_marker_len(buf_);
                    if (buf_.size() > hold) {
                        out.reasoning_delta.append(buf_, 0, buf_.size() - hold);
                        buf_.erase(0, buf_.size() - hold);
                    }
                }
                break;
            }

            if (mode_ == Mode::ToolCall) {
                // Next [TOOL_CALLS] starts another tool call; otherwise wait until finish
                size_t next_tc = buf_.find(kToolCalls);
                if (next_tc != std::string::npos) {
                    emit_tool_payload(std::string_view(buf_).substr(0, next_tc), out);
                    buf_.erase(0, next_tc + kToolCalls.size());
                    continue;
                }
                if (is_final) {
                    emit_tool_payload(buf_, out);
                    buf_.clear();
                    mode_ = Mode::Content;
                }
                break;
            }

            // Mode::Content
            if (trim_leading_content_nl_) {
                size_t i = 0;
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
                if (i > 0) buf_.erase(0, i);
                if (!buf_.empty()) trim_leading_content_nl_ = false;
                else break;
            }

            size_t th_pos = buf_.find(kThinkOpen);
            size_t tc_pos = enable_tools_ ? buf_.find(kToolCalls) : std::string::npos;

            if (th_pos != std::string::npos && (tc_pos == std::string::npos || th_pos < tc_pos)) {
                if (th_pos > 0) out.content_delta.append(buf_, 0, th_pos);
                buf_.erase(0, th_pos + kThinkOpen.size());
                mode_ = Mode::Thinking;
                continue;
            }
            if (tc_pos != std::string::npos) {
                if (tc_pos > 0) out.content_delta.append(buf_, 0, tc_pos);
                buf_.erase(0, tc_pos + kToolCalls.size());
                mode_ = Mode::ToolCall;
                continue;
            }

            if (is_final) {
                out.content_delta.append(buf_);
                buf_.clear();
            } else {
                size_t hold = trailing_partial_marker_len(buf_);
                if (buf_.size() > hold) {
                    out.content_delta.append(buf_, 0, buf_.size() - hold);
                    buf_.erase(0, buf_.size() - hold);
                }
            }
            break;
        }
        return out;
    }
};

inline MistralParsedMessage parse_mistral_non_stream(
    std::string_view full_text,
    bool start_in_think,
    bool enable_tool_parsing,
    const std::string& id_prefix
) {
    MistralStreamParser parser(start_in_think, enable_tool_parsing, id_prefix);
    auto d1 = parser.feed(full_text);
    auto d2 = parser.finish();
    MistralParsedMessage msg;
    msg.reasoning_content = d1.reasoning_delta + d2.reasoning_delta;
    msg.content = d1.content_delta + d2.content_delta;
    auto push_deltas = [&](const std::vector<ToolCallDelta>& ds) {
        for (const auto& td : ds) {
            if (td.is_header) {
                ParsedToolCall tc;
                tc.index = td.index;
                tc.id = td.id;
                tc.name = td.name;
                tc.arguments = td.arguments_delta;
                msg.tool_calls.push_back(std::move(tc));
            } else if (!msg.tool_calls.empty()) {
                msg.tool_calls.back().arguments += td.arguments_delta;
            }
        }
    };
    push_deltas(d1.tool_deltas);
    push_deltas(d2.tool_deltas);
    return msg;
}

} // namespace amperegen
