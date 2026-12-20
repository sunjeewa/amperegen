#pragma once
// Muse Glimmer 1.5 structured output parser (streaming & non-streaming).
// Parses Meta Muse Glimmer recipient framing + ATEM XML tool calls:
//   [assistant] to=self<|message|>...reasoning...<|eom|>
//   <|start|>assistant to=commentary<|message|>...content...<|eom|>
//   <|start|>assistant to=user<|message|>...content...<|eot|>
//   <|start|>assistant to=<tool><|message|><atem:function_calls>
//     <atem:invoke name="fn"><atem:parameter name="k">v</atem:parameter></atem:invoke>
//   </atem:function_calls><|eom|>

#include "server/json_lite.hpp"
#include "server/tool_parser.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace amperegen {

struct MuseGlimmerParsedMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

struct MuseGlimmerStreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCallDelta> tool_deltas;
};

namespace muse_glimmer_tokens {

inline constexpr std::string_view kStart      = "<|start|>";
inline constexpr std::string_view kMessage    = "<|message|>";
inline constexpr std::string_view kEom        = "<|eom|>";
inline constexpr std::string_view kEot        = "<|eot|>";
inline constexpr std::string_view kEndOfText  = "<|end_of_text|>";
inline constexpr std::string_view kBeginText  = "<|begin_of_text|>";

inline constexpr std::array<std::string_view, 6> kControlTokens = {
    kBeginText,
    kEndOfText,
    kEom,
    kEot,
    kStart,
    kMessage,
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

inline std::string unescape_xml_attr(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '&') {
            if (sv.substr(i, 5) == "&amp;") { out.push_back('&'); i += 4; continue; }
            if (sv.substr(i, 6) == "&quot;") { out.push_back('"'); i += 5; continue; }
            if (sv.substr(i, 5) == "&#39;") { out.push_back('\''); i += 4; continue; }
            if (sv.substr(i, 4) == "&lt;") { out.push_back('<'); i += 3; continue; }
            if (sv.substr(i, 4) == "&gt;") { out.push_back('>'); i += 3; continue; }
        }
        out.push_back(sv[i]);
    }
    return out;
}

// Parse <atem:function_calls>...</atem:function_calls> containing one or more <atem:invoke> blocks.
inline bool parse_atem_tool_calls(
    std::string_view body,
    const Json* tools_schema,
    int& tool_count,
    const std::string& id_prefix,
    std::vector<ToolCallDelta>& out_deltas
) {
    constexpr std::string_view kInvokeOpen = "<atem:invoke ";
    constexpr std::string_view kInvokeClose = "</atem:invoke>";
    constexpr std::string_view kParamOpen = "<atem:parameter ";
    constexpr std::string_view kParamClose = "</atem:parameter>";

    size_t pos = 0;
    bool parsed_any = false;
    while (true) {
        size_t inv = body.find(kInvokeOpen, pos);
        if (inv == std::string_view::npos) break;
        size_t tag_end = body.find('>', inv + kInvokeOpen.size());
        if (tag_end == std::string_view::npos) break;

        // Extract name="..." from <atem:invoke ...>
        std::string_view tag_attrs = body.substr(inv + kInvokeOpen.size(), tag_end - (inv + kInvokeOpen.size()));
        std::string fn_name;
        size_t np = tag_attrs.find("name=\"");
        if (np != std::string_view::npos) {
            size_t q_end = tag_attrs.find('"', np + 6);
            if (q_end != std::string_view::npos) {
                fn_name = unescape_xml_attr(tag_attrs.substr(np + 6, q_end - (np + 6)));
            }
        }
        size_t inv_end = body.find(kInvokeClose, tag_end + 1);
        std::string_view inv_body = (inv_end != std::string_view::npos)
            ? body.substr(tag_end + 1, inv_end - (tag_end + 1))
            : body.substr(tag_end + 1);
        pos = (inv_end != std::string_view::npos) ? (inv_end + kInvokeClose.size()) : body.size();

        if (fn_name.empty()) continue;

        const Json* param_props = detail::find_param_properties(tools_schema, fn_name);
        Json args_obj = Json::Object{};
        size_t ppos = 0;
        while (true) {
            size_t p_open = inv_body.find(kParamOpen, ppos);
            if (p_open == std::string_view::npos) break;
            size_t p_tag_end = inv_body.find('>', p_open + kParamOpen.size());
            if (p_tag_end == std::string_view::npos) break;
            std::string_view pattrs = inv_body.substr(p_open + kParamOpen.size(), p_tag_end - (p_open + kParamOpen.size()));
            std::string pname;
            size_t pnp = pattrs.find("name=\"");
            if (pnp != std::string_view::npos) {
                size_t pq_end = pattrs.find('"', pnp + 6);
                if (pq_end != std::string_view::npos) {
                    pname = unescape_xml_attr(pattrs.substr(pnp + 6, pq_end - (pnp + 6)));
                }
            }
            size_t p_close = inv_body.find(kParamClose, p_tag_end + 1);
            std::string_view pval = (p_close != std::string_view::npos)
                ? inv_body.substr(p_tag_end + 1, p_close - (p_tag_end + 1))
                : inv_body.substr(p_tag_end + 1);
            ppos = (p_close != std::string_view::npos) ? (p_close + kParamClose.size()) : inv_body.size();

            if (!pname.empty()) {
                // Note: chat_template.jinja specifies spaces for string values are NOT stripped!
                args_obj[pname] = detail::convert_param_value(std::string(pval), pname, param_props);
            }
        }

        ToolCallDelta hdr;
        hdr.index = tool_count;
        hdr.is_header = true;
        hdr.id = detail::make_call_id(id_prefix, tool_count);
        hdr.name = std::move(fn_name);
        hdr.arguments_delta = args_obj.dump();
        out_deltas.push_back(std::move(hdr));
        ++tool_count;
        parsed_any = true;
    }
    return parsed_any;
}

} // namespace muse_glimmer_tokens

// ============================================================================
// Streaming Muse Glimmer parser (handles to=self, to=user/commentary, ATEM tools)
// ============================================================================
class MuseGlimmerStreamParser {
public:
    MuseGlimmerStreamParser(bool enable_tool_parsing, const Json* tools_schema, std::string id_prefix)
        : enable_tools_(enable_tool_parsing), tools_schema_(tools_schema), id_prefix_(std::move(id_prefix)) {}

    bool has_tool_calls() const { return tool_count_ > 0; }

    MuseGlimmerStreamDelta feed(std::string_view delta) {
        if (!delta.empty()) buf_.append(delta);
        return parse_available(false);
    }

    MuseGlimmerStreamDelta finish() {
        return parse_available(true);
    }

private:
    enum class Mode {
        SeekHeader, // Reading "[<|start|>assistant] to=<recipient><|message|>"
        Thinking,   // to=self
        Content,    // to=user or to=commentary
        ToolBody,   // to=<tool_name> (buffers until <|eom|> / <|eot|>)
    };

    bool enable_tools_ = false;
    const Json* tools_schema_ = nullptr;
    std::string id_prefix_;
    std::string buf_;
    Mode mode_ = Mode::SeekHeader;
    int tool_count_ = 0;

    static std::string extract_recipient(std::string_view header) {
        size_t tp = header.rfind("to=");
        if (tp == std::string_view::npos) return "user";
        std::string_view rest = header.substr(tp + 3);
        while (!rest.empty() && std::isspace((unsigned char)rest.front())) rest.remove_prefix(1);
        size_t end = 0;
        while (end < rest.size() && !std::isspace((unsigned char)rest[end]) && rest[end] != '<') ++end;
        return std::string(rest.substr(0, end));
    }

    MuseGlimmerStreamDelta parse_available(bool is_final) {
        using namespace muse_glimmer_tokens;
        MuseGlimmerStreamDelta out;

        while (!buf_.empty()) {
            if (mode_ == Mode::SeekHeader) {
                size_t msg_pos = buf_.find(kMessage);
                if (msg_pos != std::string::npos) {
                    std::string recipient = extract_recipient(std::string_view(buf_).substr(0, msg_pos));
                    buf_.erase(0, msg_pos + kMessage.size());
                    if (recipient == "self") {
                        mode_ = Mode::Thinking;
                    } else if (recipient == "user" || recipient == "commentary" || !enable_tools_) {
                        mode_ = Mode::Content;
                    } else {
                        mode_ = Mode::ToolBody;
                    }
                    continue;
                }

                // Strip stray standalone terminators between headers
                auto strip_leading = [&](std::string_view tok) -> bool {
                    if (buf_.size() >= tok.size() && buf_.compare(0, tok.size(), tok) == 0) {
                        buf_.erase(0, tok.size());
                        return true;
                    }
                    return false;
                };
                if (strip_leading(kEom) || strip_leading(kEot) || strip_leading(kEndOfText)) continue;

                if (is_final) {
                    std::string cleaned = strip_control_tokens(buf_);
                    buf_.clear();
                    if (!cleaned.empty()) out.content_delta += cleaned;
                } else {
                    // Fallback: if > 128 bytes arrive without any header marker, emit as plain content
                    if (buf_.find("<|") == std::string::npos && buf_.find("to=") == std::string::npos && buf_.size() > 128) {
                        out.content_delta += buf_;
                        buf_.clear();
                    }
                }
                break;
            }

            // Inside Thinking, Content, or ToolBody: find earliest <|eom|>, <|eot|>, or <|end_of_text|>
            size_t end_pos = std::string::npos;
            size_t end_len = 0;
            auto check_end = [&](std::string_view tok) {
                size_t p = buf_.find(tok);
                if (p != std::string::npos && p < end_pos) {
                    end_pos = p;
                    end_len = tok.size();
                }
            };
            check_end(kEom);
            check_end(kEot);
            check_end(kEndOfText);

            if (mode_ == Mode::ToolBody) {
                if (end_pos == std::string::npos && !is_final) {
                    break; // Wait until tool call block completes
                }
                std::string body = (end_pos != std::string::npos) ? buf_.substr(0, end_pos) : buf_;
                if (end_pos != std::string::npos) buf_.erase(0, end_pos + end_len);
                else buf_.clear();

                std::string cleaned = strip_control_tokens(body);
                if (!parse_atem_tool_calls(cleaned, tools_schema_, tool_count_, id_prefix_, out.tool_deltas)) {
                    if (!cleaned.empty()) out.content_delta += cleaned;
                }
                mode_ = Mode::SeekHeader;
                continue;
            }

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

inline MuseGlimmerParsedMessage parse_muse_glimmer_non_stream(
    std::string_view raw_text,
    bool enable_tool_parsing,
    const Json* tools_schema,
    const std::string& id_prefix
) {
    MuseGlimmerStreamParser parser(enable_tool_parsing, tools_schema, id_prefix);
    MuseGlimmerStreamDelta d1 = parser.feed(raw_text);
    MuseGlimmerStreamDelta d2 = parser.finish();

    MuseGlimmerParsedMessage res;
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
