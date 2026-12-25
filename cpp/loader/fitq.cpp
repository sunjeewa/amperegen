// Zero-dependency FITQ 2.0 (Fewest-Instruction Trellis Quantization) container reader,
// integrity verifier, and normative CPU reference decoder (FORMAT.md container version 2).
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
// Apache-2.0 / CC-BY-4.0.

#include "loader/fitq.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace amperegen {

namespace {

// ============================================================================
// SHA-256 constants & helpers (FIPS 180-4)
// ============================================================================
constexpr uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

constexpr uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

inline bool is_lower_hex_64(const std::string& s) {
    if (s.size() != 64) return false;
    for (unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool is_pow2_pos(int64_t x) {
    return x > 0 && (x & (x - 1)) == 0;
}

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool is_valid_source_filename_v2(const std::string& name) {
    if (name.empty() || name == "." || name == "..") return false;
    if (name == "fitq_manifest.json") return false;
    if (ends_with(name, ".safetensors") || ends_with(name, ".safetensors.index.json") ||
        ends_with(name, ".fitq") || ends_with(name, ".fitq.shard")) {
        return false;
    }
    for (unsigned char c : name) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool is_safe_shard_filename(const std::string& name) {
    if (name.empty() || name == "." || name == "..") return false;
    if (!ends_with(name, ".safetensors")) return false;
    for (unsigned char c : name) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ============================================================================
// Normative 15-code FITQ 2.0 specification table (FORMAT.md §2)
// ============================================================================
constexpr FitqCodeSpec kFitq2Specs[15] = {
    // name,      code,              family,               V,  L, kSc, f, kS, sc, d,  W, centre,  def_unit_u32, xor_s8, centre_s8
    {"fq0p5",   FitqCode::FQ0P5,   FitqFamily::V16_LIN,  16, 32,  8, 0,  8, 1, 0,  4,   1.5f, 0x3F40BFF2u, false,    1.5f},
    {"fq0p75",  FitqCode::FQ0P75,  FitqFamily::V16_TERN, 16, 32, 12, 0, 12, 1, 0,  6,   1.0f, 0x3FA43882u, false,    1.0f},
    {"fq1",     FitqCode::FQ1,     FitqFamily::U4_V8,     8, 32,  8, 0,  8, 1, 0,  8,   7.5f, 0x3E56958Au, false,    7.5f},
    {"fq1p25",  FitqCode::FQ1P25,  FitqFamily::Q2,        8, 32, 10, 0, 10, 1, 0, 10,  15.0f, 0x3E18AD25u, false,   15.0f},
    {"fq1p5",   FitqCode::FQ1P5,   FitqFamily::Q2,        8, 32, 12, 0, 12, 1, 0, 12,  15.0f, 0x3E19EED5u, false,   15.0f},
    {"fq1p75",  FitqCode::FQ1P75,  FitqFamily::Q2,        4, 32,  7, 0,  7, 1, 0, 14,  15.0f, 0x3E24ED9Bu, false,   15.0f},
    {"fq2",     FitqCode::FQ2,     FitqFamily::Q3,        4, 32,  8, 0,  8, 1, 0, 16,  22.5f, 0x3E004030u, false,   22.5f},
    {"fq2p5",   FitqCode::FQ2P5,   FitqFamily::Q3,        4, 32, 10, 0, 10, 1, 0, 20,  22.5f, 0x3E05617Au, false,   22.5f},
    {"fq3",     FitqCode::FQ3,     FitqFamily::Q2,        4, 32,  8, 1, 12, 1, 8, 24,  19.0f, 0x3E18A01Cu, false,   19.0f},
    {"fq3p5",   FitqCode::FQ3P5,   FitqFamily::Q2,        4, 24,  6, 2, 14, 1, 4, 28,  21.0f, 0x3E14F4B8u, false,   21.0f},
    {"fq4",     FitqCode::FQ4,     FitqFamily::Q3,        4, 32,  8, 2, 16, 1, 4, 32,  28.5f, 0x3DF62ACFu, false,   28.5f},
    {"fq4p5",   FitqCode::FQ4P5,   FitqFamily::Q3,        4, 32, 10, 2, 18, 1, 4, 36,  28.5f, 0x3DFCE181u, false,   28.5f},
    {"fq5",     FitqCode::FQ5,     FitqFamily::Q3,        4, 32,  8, 3, 20, 4, 7, 40, 114.5f, 0x3D073D59u, true,   -13.5f},
    {"fq5p5",   FitqCode::FQ5P5,   FitqFamily::Q3,        4, 24,  6, 4, 22, 3, 4, 44,  97.5f, 0x3D1DDC2Bu, true,   -30.5f},
    {"fq6",     FitqCode::FQ6,     FitqFamily::Q4,        4, 32,  8, 4, 24, 3, 4, 48, 120.0f, 0x3D116618u, true,    -8.0f},
};

// Locate byte span [val_start, val_end) of a direct string member inside a JSON object.
struct JsonSpanScanner {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    }

    std::string skip_string() {
        skip_ws();
        if (pos >= len || s[pos] != '"') throw std::runtime_error("FITQ manifest JSON expected '\"'");
        ++pos;
        std::string out;
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= len) throw std::runtime_error("FITQ manifest JSON truncated escape");
                char e = s[pos++];
                if (e == 'u') {
                    if (pos + 4 > len) throw std::runtime_error("FITQ manifest JSON truncated \\u");
                    pos += 4;
                    out.push_back('?');
                } else {
                    out.push_back(e);
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("FITQ manifest JSON unterminated string");
    }

    void skip_value() {
        skip_ws();
        if (pos >= len) throw std::runtime_error("FITQ manifest JSON unexpected EOF");
        char c = s[pos];
        if (c == '"') {
            (void)skip_string();
        } else if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == '}') { ++pos; return; }
            while (true) {
                (void)skip_string();
                skip_ws();
                if (pos >= len || s[pos] != ':') throw std::runtime_error("FITQ manifest JSON expected ':'");
                ++pos;
                skip_value();
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return; }
                throw std::runtime_error("FITQ manifest JSON expected ',' or '}'");
            }
        } else if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == ']') { ++pos; return; }
            while (true) {
                skip_value();
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return; }
                throw std::runtime_error("FITQ manifest JSON expected ',' or ']'");
            }
        } else {
            while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\n' && s[pos] != '\r') {
                ++pos;
            }
        }
    }

    // Parse top-level object member spans: key -> [val_begin, val_end)
    std::unordered_map<std::string, std::pair<size_t, size_t>> object_member_spans(size_t obj_start) {
        pos = obj_start;
        skip_ws();
        if (pos >= len || s[pos] != '{') throw std::runtime_error("FITQ manifest JSON expected '{'");
        ++pos;
        std::unordered_map<std::string, std::pair<size_t, size_t>> out;
        skip_ws();
        if (pos < len && s[pos] == '}') { ++pos; return out; }
        while (true) {
            std::string k = skip_string();
            skip_ws();
            if (pos >= len || s[pos] != ':') throw std::runtime_error("FITQ manifest JSON expected ':'");
            ++pos;
            skip_ws();
            size_t vb = pos;
            skip_value();
            size_t ve = pos;
            out.emplace(std::move(k), std::make_pair(vb, ve));
            skip_ws();
            if (pos < len && s[pos] == ',') { ++pos; continue; }
            if (pos < len && s[pos] == '}') { ++pos; return out; }
            throw std::runtime_error("FITQ manifest JSON expected ',' or '}'");
        }
    }
};

// Canonical ASCII string escaping (FORMAT.md §1.2, matches Python json.dumps ensure_ascii=True).
void append_canonical_string(std::string& out, const std::string& s) {
    out.push_back('"');
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\b') { out += "\\b"; ++i; }
        else if (c == '\t') { out += "\\t"; ++i; }
        else if (c == '\n') { out += "\\n"; ++i; }
        else if (c == '\f') { out += "\\f"; ++i; }
        else if (c == '\r') { out += "\\r"; ++i; }
        else if (c >= 0x20 && c <= 0x7E) { out.push_back(static_cast<char>(c)); ++i; }
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
            ++i;
        } else {
            // Decode UTF-8 codepoint -> \uXXXX (or surrogate pair for > 0xFFFF)
            uint32_t cp = 0;
            size_t adv = 1;
            if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(static_cast<unsigned char>(s[i + 1]) & 0x3F);
                adv = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((uint32_t)(c & 0x0F) << 12) |
                     ((uint32_t)(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     (uint32_t)(static_cast<unsigned char>(s[i + 2]) & 0x3F);
                adv = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((uint32_t)(c & 0x07) << 18) |
                     ((uint32_t)(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                     ((uint32_t)(static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                     (uint32_t)(static_cast<unsigned char>(s[i + 3]) & 0x3F);
                adv = 4;
            } else {
                cp = c;
            }
            if (cp > 0xFFFF) {
                cp -= 0x10000;
                uint32_t hi = 0xD800 | (cp >> 10);
                uint32_t lo = 0xDC00 | (cp & 0x3FF);
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
                out += buf;
            } else {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                out += buf;
            }
            i += adv;
        }
    }
    out.push_back('"');
}

void append_canonical_json(std::string& out, const Json& v) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_int());
    } else if (v.is_number()) {
        double d = v.as_double();
        if (!std::isfinite(d)) {
            throw std::runtime_error("FITQ canonical JSON refuses NaN/Inf");
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", d);
        out += buf;
    } else if (v.is_string()) {
        append_canonical_string(out, v.as_string());
    } else if (v.is_array()) {
        out.push_back('[');
        const auto& a = v.as_array();
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) out.push_back(',');
            append_canonical_json(out, a[i]);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        const auto& o = v.as_object(); // std::map is sorted lexicographically (UTF-8 == Unicode code point order)
        bool first = true;
        for (const auto& kv : o) {
            if (!first) out.push_back(',');
            first = false;
            append_canonical_string(out, kv.first);
            out.push_back(':');
            append_canonical_json(out, kv.second);
        }
        out.push_back('}');
    }
}

inline int get_bit_msb(const uint32_t* w, int bit_pos) {
    return static_cast<int>((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

// IEEE-754 FP8 E4M3 & E5M2 -> FP32 conversion tables
float f8_e4m3_to_f32(uint8_t v) {
    float s = (v & 0x80) ? -1.0f : 1.0f;
    int e = (v >> 3) & 0xF;
    int m = v & 0x7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * static_cast<float>(m) * std::ldexp(1.0f, 1 - 7 - 3);
    return s * (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, e - 7);
}

float f8_e5m2_to_f32(uint8_t v) {
    float s = (v & 0x80) ? -1.0f : 1.0f;
    int e = (v >> 2) & 0x1F;
    int m = v & 0x3;
    if (e == 31) {
        return (m == 0) ? (s * std::numeric_limits<float>::infinity())
                        : std::numeric_limits<float>::quiet_NaN();
    }
    if (e == 0) return s * static_cast<float>(m) * std::ldexp(1.0f, 1 - 15 - 2);
    return s * (1.0f + static_cast<float>(m) / 4.0f) * std::ldexp(1.0f, e - 15);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return u32_to_f32(u);
}

std::string read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("FITQ failed to open file: " + path);
    auto sz = ifs.tellg();
    if (sz < 0) throw std::runtime_error("FITQ failed to stat file: " + path);
    std::string data(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(data.data(), sz)) {
        throw std::runtime_error("FITQ failed to read file: " + path);
    }
    return data;
}

} // namespace

// ============================================================================
// Self-contained SHA-256
// ============================================================================
void Sha256::reset() {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    bit_len_ = 0;
    buf_len_ = 0;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[4 * i + 0] << 24) |
               ((uint32_t)block[4 * i + 1] << 16) |
               ((uint32_t)block[4 * i + 2] << 8)  |
               ((uint32_t)block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    bit_len_ += (uint64_t)len * 8ULL;
    if (buf_len_ > 0) {
        size_t take = std::min(len, 64 - buf_len_);
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ == 64) {
            transform(buf_);
            buf_len_ = 0;
        }
    }
    while (len >= 64) {
        transform(p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

std::array<uint8_t, 32> Sha256::final_bytes() {
    uint64_t total_bits = bit_len_;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t zero = 0x00;
    while (buf_len_ != 56) {
        update(&zero, 1);
    }
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
    }
    update(len_be, 8);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    return out;
}

std::string Sha256::final_hex() {
    auto b = final_bytes();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i + 0] = kHex[(b[i] >> 4) & 0xF];
        s[2 * i + 1] = kHex[b[i] & 0xF];
    }
    return s;
}

std::string Sha256::hash_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

std::string Sha256::hash_file_hex(const std::string& path, uint64_t* out_bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Sha256::hash_file_hex failed to open: " + path);
    Sha256 h;
    std::vector<uint8_t> buf(1024 * 1024);
    uint64_t total = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            h.update(buf.data(), static_cast<size_t>(got));
            total += static_cast<uint64_t>(got);
        }
    }
    if (out_bytes) *out_bytes = total;
    return h.final_hex();
}

// ============================================================================
// Code / Kind / Dtype lookups
// ============================================================================
const FitqCodeSpec* fitq_code_spec(FitqCode code) {
    uint8_t idx = static_cast<uint8_t>(code);
    if (idx < 15) return &kFitq2Specs[idx];
    return nullptr;
}

const FitqCodeSpec* fitq_code_spec_by_name(const std::string& name) {
    for (const auto& s : kFitq2Specs) {
        if (name == s.name) return &s;
    }
    return nullptr;
}

bool fitq_is_legacy_v1_code(const std::string& name) {
    return name == "t2" || name == "t2p5" || name == "t3" ||
           name == "t3p5" || name == "t4" || name == "t5" || name == "t6";
}

bool fitq_is_retired_kind(const std::string& name) {
    return name == "plain6" || name == "int6row" || name == "packed4row" ||
           name == "nvfp4" || name == "mxfp8";
}

FitqKind fitq_kind_from_name(const std::string& name) {
    if (name == "packed")    return FitqKind::PACKED;
    if (name == "plain8")    return FitqKind::PLAIN8;
    if (name == "int8row")   return FitqKind::INT8ROW;
    if (name == "packedrow") return FitqKind::PACKEDROW;
    if (name == "exact")     return FitqKind::EXACT;
    if (name == "signs")     return FitqKind::SIGNS;
    return FitqKind::UNKNOWN;
}

FitqExactDType fitq_exact_dtype_from_name(const std::string& name) {
    if (name == "BOOL")    return FitqExactDType::BOOL;
    if (name == "U8")      return FitqExactDType::U8;
    if (name == "I8")      return FitqExactDType::I8;
    if (name == "U16")     return FitqExactDType::U16;
    if (name == "I16")     return FitqExactDType::I16;
    if (name == "U32")     return FitqExactDType::U32;
    if (name == "I32")     return FitqExactDType::I32;
    if (name == "U64")     return FitqExactDType::U64;
    if (name == "I64")     return FitqExactDType::I64;
    if (name == "F16")     return FitqExactDType::F16;
    if (name == "BF16")    return FitqExactDType::BF16;
    if (name == "F32")     return FitqExactDType::F32;
    if (name == "F64")     return FitqExactDType::F64;
    if (name == "F8_E4M3") return FitqExactDType::F8_E4M3;
    if (name == "F8_E5M2") return FitqExactDType::F8_E5M2;
    return FitqExactDType::UNKNOWN;
}

const char* fitq_exact_dtype_to_name(FitqExactDType dt) {
    switch (dt) {
        case FitqExactDType::BOOL:    return "BOOL";
        case FitqExactDType::U8:      return "U8";
        case FitqExactDType::I8:      return "I8";
        case FitqExactDType::U16:     return "U16";
        case FitqExactDType::I16:     return "I16";
        case FitqExactDType::U32:     return "U32";
        case FitqExactDType::I32:     return "I32";
        case FitqExactDType::U64:     return "U64";
        case FitqExactDType::I64:     return "I64";
        case FitqExactDType::F16:     return "F16";
        case FitqExactDType::BF16:    return "BF16";
        case FitqExactDType::F32:     return "F32";
        case FitqExactDType::F64:     return "F64";
        case FitqExactDType::F8_E4M3: return "F8_E4M3";
        case FitqExactDType::F8_E5M2: return "F8_E5M2";
        default:                      return "UNKNOWN";
    }
}

size_t fitq_exact_dtype_size(FitqExactDType dt) {
    switch (dt) {
        case FitqExactDType::BOOL:
        case FitqExactDType::U8:
        case FitqExactDType::I8:
        case FitqExactDType::F8_E4M3:
        case FitqExactDType::F8_E5M2: return 1;
        case FitqExactDType::U16:
        case FitqExactDType::I16:
        case FitqExactDType::F16:
        case FitqExactDType::BF16:    return 2;
        case FitqExactDType::U32:
        case FitqExactDType::I32:
        case FitqExactDType::F32:     return 4;
        case FitqExactDType::U64:
        case FitqExactDType::I64:
        case FitqExactDType::F64:     return 8;
        default:                      return 0;
    }
}

// ============================================================================
// Normative FP16/FP32 checks & ring decoders (FORMAT.md §2 & §3)
// ============================================================================
float fitq_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return u32_to_f32(out);
}

bool fitq_f16_is_finite_nonzero(uint16_t h) {
    uint16_t mag = h & 0x7FFFu;
    return mag != 0 && (mag & 0x7C00u) != 0x7C00u;
}

bool fitq_f32_is_finite_normal(float f) {
    uint32_t u = f32_to_u32(f);
    uint32_t exp = (u >> 23) & 0xFFu;
    return exp >= 1u && exp <= 254u; // |s| >= 2^-126 and finite
}

void fitq_ring_word_counts(const FitqCodeSpec& spec, int n_steps, int& w_c, int& w_f) {
    w_c = (n_steps * spec.kS_c + 31) / 32;
    if (spec.f_bits == 0) w_f = 0;
    else if (spec.f_bits == 1) w_f = (n_steps + 7) / 8;
    else if (spec.f_bits == 2) w_f = n_steps / 4;
    else if (spec.f_bits == 3) w_f = (3 * n_steps + 7) / 8;
    else if (spec.f_bits == 4) w_f = n_steps / 2;
    else throw std::runtime_error("FITQ unsupported f_bits");
}

int fitq_row_words(const FitqCodeSpec& spec, int d) {
    if (d <= 0 || (d % 32) != 0) throw std::runtime_error("FITQ packedrow width must be multiple of 32");
    if (spec.V == 16 && (d % 64) != 0) throw std::runtime_error("FITQ packedrow V=16 width must be multiple of 64");
    int nfull = d / 256;
    int r = d % 256;
    if (r == 0) return nfull * spec.W;
    int ns = r / spec.V;
    if (ns * spec.kS_c < spec.L || (ns % 4) != 0) {
        throw std::runtime_error("FITQ packedrow invalid tail ring width");
    }
    int wc = 0, wf = 0;
    fitq_ring_word_counts(spec, ns, wc, wf);
    return nfull * spec.W + wc + wf;
}

int fitq_check_pad_bits(const FitqCodeSpec& spec, const uint32_t* w, int nvals) {
    if (nvals <= 0 || nvals > 256 || (nvals % 32) != 0) return -1;
    if (spec.V == 16 && (nvals % 64) != 0) return -1;
    int n_steps = nvals / spec.V;
    if (n_steps * spec.kS_c < spec.L) return -1;
    if ((n_steps % 4) != 0) return -1;
    int wc = 0, wf = 0;
    fitq_ring_word_counts(spec, n_steps, wc, wf);
    int cpad = 32 * wc - n_steps * spec.kS_c;
    if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
    if (spec.f_bits == 1 && (n_steps % 8) == 4) {
        if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
    } else if (spec.f_bits == 3 && (n_steps % 8) == 4) {
        if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
    }
    return 0;
}

void fitq_decode_ring(const FitqCodeSpec& spec, const uint32_t* w, int nvals, uint8_t* q_out) {
    int n_steps = nvals / spec.V;
    int wc = 0, wf = 0;
    fitq_ring_word_counts(spec, n_steps, wc, wf);
    int B = n_steps * spec.kS_c;

    uint32_t fw[64];
    std::memset(fw, 0, sizeof(fw));
    if (spec.f_bits > 0) {
        const uint32_t* pw = w + wc;
        if (spec.f_bits == 1) {
            int ng = n_steps / 8, rem = n_steps % 8;
            for (int g = 0; g < ng; ++g) {
                uint32_t u = pw[g];
                for (int s = 0; s < 8; ++s) fw[8 * g + s] = (u >> s) & 0x01010101u;
            }
            if (rem == 4) {
                uint32_t u = pw[ng];
                for (int s = 0; s < 4; ++s) fw[8 * ng + s] = (u >> s) & 0x01010101u;
            }
        } else if (spec.f_bits == 2) {
            for (int g = 0; g < n_steps / 4; ++g) {
                uint32_t u = pw[g];
                for (int s = 0; s < 4; ++s) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
            }
        } else if (spec.f_bits == 3) {
            int ng = n_steps / 8, rem = n_steps % 8;
            for (int g = 0; g < ng; ++g) {
                uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
                fw[8 * g + 0] = u0 & 0x07070707u;
                fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * g + 2] = u1 & 0x07070707u;
                fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
                fw[8 * g + 4] = u2 & 0x07070707u;
                fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
                fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if (rem == 4) {
                uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
                fw[8 * ng + 0] = u0 & 0x07070707u;
                fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * ng + 2] = u1 & 0x07070707u;
                fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
            }
        } else if (spec.f_bits == 4) {
            for (int g = 0; g < n_steps / 2; ++g) {
                uint32_t u = pw[g];
                fw[2 * g + 0] = u & 0x0F0F0F0Fu;
                fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    const int nq = spec.V / 4;
    for (int t = 0; t < n_steps; ++t) {
        int end_bit = (t + 1) * spec.kS_c;
        uint32_t st = 0;
        for (int i = 0; i < spec.L; ++i) {
            int pos = (end_bit - spec.L + i) % B;
            if (pos < 0) pos += B;
            st = (st << 1) | static_cast<uint32_t>(get_bit_msb(w, pos));
        }
        int ph = t & 3;
        uint32_t A = st * FITQ_K0[ph];
        uint32_t Bw = st * FITQ_K1[ph];
        for (int q = 0; q < nq; ++q) {
            uint32_t cw = 0;
            switch (spec.family) {
                case FitqFamily::Q2: {
                    uint32_t X = (q == 0) ? A : Bw;
                    cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
                    break;
                }
                case FitqFamily::Q3:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                    break;
                case FitqFamily::Q4:
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                    break;
                case FitqFamily::U4_V8:
                    cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
                    break;
                case FitqFamily::V16_TERN: {
                    uint32_t S = A - ((A >> 1) & 0x55555555u);
                    cw = (S >> (2 * q)) & 0x03030303u;
                    break;
                }
                case FitqFamily::V16_LIN:
                    cw = (A >> (2 * q)) & 0x03030303u;
                    break;
            }
            for (int e = 0; e < 4; ++e) {
                int v = 4 * q + e;
                uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                uint32_t fv = (spec.f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
                q_out[t * spec.V + v] = static_cast<uint8_t>(spec.sc * cv + spec.delta * fv);
            }
        }
    }
}

void fitq_decode_tile(const FitqCodeSpec& spec, const uint32_t* w, uint8_t q_out[256]) {
    fitq_decode_ring(spec, w, 256, q_out);
}

float fitq_packed_weight_f32(const FitqCodeSpec& spec, uint8_t q, float unit, float s_row) {
    return ((static_cast<float>(q) - spec.centre) * unit) * s_row;
}

// ============================================================================
// Normative block-A8 quantization & Hadamard (FORMAT.md §4 & §1.3)
// ============================================================================
int fitq_effective_a8_block_size(int K, int a8_block_size) {
    if (K <= 0) return 0;
    if (a8_block_size <= 0) return K;
    int p2 = K & -K; // largest power-of-2 divisor of K
    return std::min(a8_block_size, p2);
}

void fitq_quantize_a8_block(
    const float* x_rot, int K, int b_a8,
    int8_t* a_out, float* scale_out, int32_t* block_sum_out
) {
    int prev_round = std::fegetround();
    std::fesetround(FE_TONEAREST);
    const int n_blocks = K / b_a8;
    for (int b = 0; b < n_blocks; ++b) {
        const int base = b * b_a8;
        float amax = 0.0f;
        for (int i = 0; i < b_a8; ++i) {
            float v = std::fabs(x_rot[base + i]);
            if (v > amax) amax = v;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        float s_inv = 127.0f / amax;
        scale_out[b] = amax / 127.0f;
        int32_t bsum = 0;
        for (int i = 0; i < b_a8; ++i) {
            float r = std::nearbyintf(x_rot[base + i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            int8_t qi = static_cast<int8_t>(static_cast<int>(r));
            a_out[base + i] = qi;
            bsum += static_cast<int32_t>(qi);
        }
        if (block_sum_out) block_sum_out[b] = bsum;
    }
    std::fesetround(prev_round);
}

void fitq_hadamard_blocks_f64(double* vec, size_t len, size_t block_size) {
    if (block_size <= 1) return;
    if (!is_pow2_pos(static_cast<int64_t>(block_size)) || (len % block_size) != 0) {
        throw std::runtime_error("fitq_hadamard_blocks_f64 invalid block_size");
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block_size));
    for (size_t base = 0; base < len; base += block_size) {
        double* x = vec + base;
        for (size_t h = 1; h < block_size; h <<= 1) {
            for (size_t i = 0; i < block_size; i += (h << 1)) {
                for (size_t j = 0; j < h; ++j) {
                    double a = x[i + j];
                    double b = x[i + j + h];
                    x[i + j]     = a + b;
                    x[i + j + h] = a - b;
                }
            }
        }
        for (size_t i = 0; i < block_size; ++i) {
            x[i] *= inv_sqrt;
        }
    }
}

void fitq_apply_signs_f64(double* vec, size_t len, const uint32_t* sign_bits) {
    for (size_t i = 0; i < len; ++i) {
        if ((sign_bits[i >> 5] >> (i & 31)) & 1u) {
            vec[i] = -vec[i];
        }
    }
}

// ============================================================================
// Canonical JSON & Float-Free Normative v2 weights_sha256 (FORMAT.md §1.2)
// ============================================================================
std::string fitq_canonical_json(const Json& v) {
    std::string out;
    out.reserve(1024);
    append_canonical_json(out, v);
    return out;
}

std::string fitq_logical_weights_sha256_v2(const Json& tensor_sha256_obj, const Json& tensors_obj) {
    if (!tensor_sha256_obj.is_object() || !tensors_obj.is_object()) {
        throw std::runtime_error("fitq_logical_weights_sha256_v2 requires JSON objects");
    }
    Json logical_tensors(Json::Object{});
    for (const auto& kv : tensors_obj.as_object()) {
        if (!kv.second.is_object()) {
            throw std::runtime_error("FITQ tensor record must be JSON object: " + kv.first);
        }
        Json ent(Json::Object{});
        for (const auto& fkv : kv.second.as_object()) {
            if (fkv.first == "parts" || fkv.first == "shard") continue;
            if (fkv.first == "unit" && fkv.second.is_number()) {
                double dv = fkv.second.as_double();
                if (!std::isfinite(dv)) {
                    throw std::runtime_error("FITQ non-finite unit in " + kv.first);
                }
                float fv = static_cast<float>(dv);
                uint32_t bits = f32_to_u32(fv);
                char hex[16];
                std::snprintf(hex, sizeof(hex), "%08x", bits);
                ent[fkv.first] = Json(std::string(hex));
            } else {
                ent[fkv.first] = fkv.second;
            }
        }
        logical_tensors[kv.first] = std::move(ent);
    }

    Json root(Json::Object{});
    root["tensor_sha256"] = tensor_sha256_obj;
    root["tensors"] = std::move(logical_tensors);
    std::string preimage = fitq_canonical_json(root);
    return Sha256::hash_hex(preimage.data(), preimage.size());
}

// ============================================================================
// FitqRecord & FitqFile (FITQ 2.0 Sharded Safetensors Container)
// ============================================================================
const FitqPart& FitqRecord::part(const std::string& part_name) const {
    auto it = parts.find(part_name);
    if (it == parts.end()) {
        throw std::runtime_error("FITQ tensor '" + name + "' missing part '" + part_name + "'");
    }
    return it->second;
}

std::string find_fitq_checkpoint(const std::string& path_or_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path_or_dir);
    if (fs::is_regular_file(p, ec)) {
        if (p.filename() == "fitq_manifest.json") return p.string();
        return {};
    }
    if (fs::is_directory(p, ec)) {
        fs::path m = p / "fitq_manifest.json";
        if (fs::is_regular_file(m, ec)) return m.string();
    }
    return {};
}

void FitqFile::close() {
    dir_.clear();
    manifest_path_.clear();
    version_ = 0;
    snapshot_.clear();
    tile_order_.clear();
    a8_block_size_ = 128;
    activation_route_.clear();
    weights_sha256_.clear();
    signature_sha256_.clear();
    model_type_.clear();
    model_config_sha256_.clear();
    is_partial_ = false;
    is_trimmed_ = false;
    names_ = {};
    drafter_ = {};
    shards_meta_.clear();
    shards_.clear();
    source_files_.clear();
    records_.clear();
    tensor_sha256_.clear();
}

void FitqFile::open(const std::string& path_or_dir, bool verify_sha256, bool allow_partial) {
    close();
    namespace fs = std::filesystem;

    std::string mpath = find_fitq_checkpoint(path_or_dir);
    if (mpath.empty()) {
        throw std::runtime_error("FITQ 2.0 manifest fitq_manifest.json not found in: " + path_or_dir);
    }
    manifest_path_ = mpath;
    dir_ = fs::path(mpath).parent_path().string();

    // 1. Read raw manifest bytes and parse JSON
    const std::string raw = read_file_bytes(manifest_path_);
    const Json root = Json::parse(raw);
    if (!root.is_object()) {
        throw std::runtime_error("FITQ manifest root must be a JSON object");
    }

    // Exact top-level keys: format, meta, tensors, tile_order, version
    if (!root.contains("format") || !root.at("format").is_string() || root.at("format").as_string() != "FITQ") {
        throw std::runtime_error("FITQ manifest format must be \"FITQ\"");
    }
    if (!root.contains("version") || !root.at("version").is_int()) {
        throw std::runtime_error("FITQ manifest missing integer version");
    }
    version_ = static_cast<int>(root.at("version").as_int());
    if (version_ != 2) {
        throw std::runtime_error("FITQ unsupported container version " + std::to_string(version_) +
                                 " (only FITQ 2.0 container version 2 is supported)");
    }
    if (!root.contains("tile_order") || !root.at("tile_order").is_string() ||
        root.at("tile_order").as_string() != "input_major") {
        throw std::runtime_error("FITQ 2.0 requires tile_order == \"input_major\"");
    }
    tile_order_ = "input_major";

    if (!root.contains("meta") || !root.at("meta").is_object()) {
        throw std::runtime_error("FITQ manifest missing meta object");
    }
    if (!root.contains("tensors") || !root.at("tensors").is_object()) {
        throw std::runtime_error("FITQ manifest missing tensors object");
    }
    const Json& meta = root.at("meta");
    const Json& tensors = root.at("tensors");

    // 2. Validate required & forbidden meta keys (FORMAT.md §1.2)
    if (meta.contains("sizes") || meta.contains("stats")) {
        throw std::runtime_error("FITQ 2.0 manifest forbids meta.sizes and meta.stats");
    }
    if (meta.contains("snapshot") && meta.at("snapshot").is_string()) {
        snapshot_ = meta.at("snapshot").as_string();
    }
    if (meta.contains("activation_route") && meta.at("activation_route").is_string()) {
        activation_route_ = meta.at("activation_route").as_string();
    }

    // meta.required_features: hard-fail if any unknown feature is required
    if (meta.contains("required_features") && !meta.at("required_features").is_null()) {
        if (!meta.at("required_features").is_array()) {
            throw std::runtime_error("FITQ 2.0 meta.required_features must be an array");
        }
        const auto& rf = meta.at("required_features").as_array();
        if (!rf.empty()) {
            std::string unk = rf[0].is_string() ? rf[0].as_string() : "<non-string>";
            throw std::runtime_error("FITQ 2.0 requires unsupported feature: " + unk);
        }
    }

    // meta.names (REQUIRED: embedding, experts, head, layers)
    if (!meta.contains("names") || !meta.at("names").is_object()) {
        throw std::runtime_error("FITQ 2.0 requires explicit meta.names object");
    }
    {
        const auto& nm = meta.at("names");
        auto req_str = [&](const char* k) -> std::string {
            if (!nm.contains(k) || !nm.at(k).is_string() || nm.at(k).as_string().empty()) {
                throw std::runtime_error(std::string("FITQ 2.0 meta.names missing non-empty key: ") + k);
            }
            return nm.at(k).as_string();
        };
        names_.embedding = req_str("embedding");
        names_.experts   = req_str("experts");
        names_.head      = req_str("head");
        names_.layers    = req_str("layers");
    }

    // meta.partial (REQUIRED) & meta.trim (optional)
    if (!meta.contains("partial")) {
        throw std::runtime_error("FITQ 2.0 requires explicit meta.partial key");
    }
    is_partial_ = !meta.at("partial").is_null();
    is_trimmed_ = meta.contains("trim") && !meta.at("trim").is_null();
    if (!allow_partial && (is_partial_ || is_trimmed_)) {
        throw std::runtime_error("FITQ 2.0 refuses incomplete (partial/trimmed) checkpoint by default");
    }

    // meta.a8_block_size (optional, default 128; null -> 0 meaning whole-token; else pow2 >= 16)
    a8_block_size_ = 128;
    if (meta.contains("a8_block_size")) {
        const auto& ab = meta.at("a8_block_size");
        if (ab.is_null()) {
            a8_block_size_ = 0;
        } else if (ab.is_int()) {
            int64_t v = ab.as_int();
            if (!is_pow2_pos(v) || v < 16) {
                throw std::runtime_error("FITQ 2.0 invalid meta.a8_block_size (must be null or power-of-2 >= 16)");
            }
            a8_block_size_ = static_cast<int>(v);
        } else {
            throw std::runtime_error("FITQ 2.0 malformed meta.a8_block_size");
        }
    }

    // meta.signature verification (FORMAT.md §1.2.11)
    if (!meta.contains("signature") || !meta.at("signature").is_string() ||
        !is_lower_hex_64(meta.at("signature").as_string())) {
        throw std::runtime_error("FITQ 2.0 missing or malformed meta.signature");
    }
    signature_sha256_ = meta.at("signature").as_string();
    {
        JsonSpanScanner sc{raw.data(), raw.size(), 0};
        auto top_spans = sc.object_member_spans(0);
        auto it_meta = top_spans.find("meta");
        if (it_meta == top_spans.end()) {
            throw std::runtime_error("FITQ 2.0 signature scan failed to locate meta");
        }
        auto meta_spans = sc.object_member_spans(it_meta->second.first);
        auto it_sig = meta_spans.find("signature");
        if (it_sig == meta_spans.end()) {
            throw std::runtime_error("FITQ 2.0 signature scan failed to locate meta.signature");
        }
        size_t sb = it_sig->second.first;
        size_t se = it_sig->second.second;
        if (se - sb != 66 || raw[sb] != '"' || raw[se - 1] != '"') {
            throw std::runtime_error("FITQ 2.0 meta.signature span must be 64-char hex string");
        }
        Sha256 h;
        h.update(raw.data(), sb + 1);
        static const char kZeros[64] = {
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0'
        };
        h.update(kZeros, 64);
        h.update(raw.data() + se - 1, raw.size() - (se - 1));
        std::string got_sig = h.final_hex();
        if (got_sig != signature_sha256_) {
            throw std::runtime_error("FITQ 2.0 meta.signature mismatch: got " + got_sig +
                                     ", expected " + signature_sha256_);
        }
    }

    // meta.tensor_sha256 & meta.weights_sha256 (normative float-free verification)
    if (!meta.contains("tensor_sha256") || !meta.at("tensor_sha256").is_object()) {
        throw std::runtime_error("FITQ 2.0 missing meta.tensor_sha256");
    }
    if (!meta.contains("weights_sha256") || !meta.at("weights_sha256").is_string() ||
        !is_lower_hex_64(meta.at("weights_sha256").as_string())) {
        throw std::runtime_error("FITQ 2.0 missing or malformed meta.weights_sha256");
    }
    weights_sha256_ = meta.at("weights_sha256").as_string();
    const Json& tsha_obj = meta.at("tensor_sha256");
    for (const auto& kv : tsha_obj.as_object()) {
        if (!kv.second.is_string() || !is_lower_hex_64(kv.second.as_string())) {
            throw std::runtime_error("FITQ 2.0 malformed meta.tensor_sha256 for " + kv.first);
        }
        tensor_sha256_[kv.first] = kv.second.as_string();
    }
    {
        std::string got_wsha = fitq_logical_weights_sha256_v2(tsha_obj, tensors);
        if (got_wsha != weights_sha256_) {
            throw std::runtime_error("FITQ 2.0 meta.weights_sha256 mismatch: got " + got_wsha +
                                     ", expected " + weights_sha256_);
        }
    }

    // meta.model (optional metadata for drafter pairing)
    if (meta.contains("model") && meta.at("model").is_object()) {
        const auto& mm = meta.at("model");
        if (mm.contains("model_type") && mm.at("model_type").is_string()) {
            model_type_ = mm.at("model_type").as_string();
        } else if (mm.contains("config") && mm.at("config").is_object() &&
                   mm.at("config").contains("model_type") && mm.at("config").at("model_type").is_string()) {
            model_type_ = mm.at("config").at("model_type").as_string();
        }
        if (mm.contains("config_sha256") && mm.at("config_sha256").is_string()) {
            model_config_sha256_ = mm.at("config_sha256").as_string();
        }
    }

    // meta.drafter (optional standalone drafter metadata)
    if (meta.contains("drafter") && meta.at("drafter").is_object()) {
        const auto& dr = meta.at("drafter");
        drafter_.present = true;
        if (dr.contains("target") && dr.at("target").is_object()) {
            const auto& tg = dr.at("target");
            drafter_.target_model_type     = tg.contains("model_type") ? tg.at("model_type").as_string_or("") : "";
            drafter_.target_config_sha256  = tg.contains("config_sha256") ? tg.at("config_sha256").as_string_or("") : "";
            drafter_.target_weights_sha256 = tg.contains("weights_sha256") ? tg.at("weights_sha256").as_string_or("") : "";
        }
        if (dr.contains("hot_vocab") && dr.at("hot_vocab").is_object()) {
            drafter_.has_hot_vocab = true;
            const auto& hv = dr.at("hot_vocab");
            if (hv.contains("size")) drafter_.hot_vocab_size = hv.at("size").as_int(0);
            else if (hv.contains("K")) drafter_.hot_vocab_size = hv.at("K").as_int(0);
        }
    }

    // meta.source_files
    if (meta.contains("source_files") && meta.at("source_files").is_object()) {
        for (const auto& kv : meta.at("source_files").as_object()) {
            if (!is_valid_source_filename_v2(kv.first)) {
                throw std::runtime_error("FITQ 2.0 forbidden meta.source_files name: " + kv.first);
            }
            if (!kv.second.is_object() || !kv.second.contains("bytes") || !kv.second.contains("sha256")) {
                throw std::runtime_error("FITQ 2.0 malformed meta.source_files entry: " + kv.first);
            }
            FitqSourceFileMeta sm;
            sm.bytes = static_cast<uint64_t>(kv.second.at("bytes").as_int(-1));
            sm.sha256 = kv.second.at("sha256").as_string_or("");
            if (!is_lower_hex_64(sm.sha256)) {
                throw std::runtime_error("FITQ 2.0 malformed sha256 in meta.source_files: " + kv.first);
            }
            source_files_[kv.first] = std::move(sm);
        }
    }

    // 3. Open & validate all safetensors shards in meta.shards (256B data_offset & 16 KiB size alignment)
    if (!meta.contains("shards") || !meta.at("shards").is_array() || meta.at("shards").as_array().empty()) {
        throw std::runtime_error("FITQ 2.0 missing non-empty meta.shards array");
    }
    const auto& shards_arr = meta.at("shards").as_array();
    shards_meta_.reserve(shards_arr.size());
    shards_.resize(shards_arr.size());
    for (size_t i = 0; i < shards_arr.size(); ++i) {
        const auto& so = shards_arr[i];
        if (!so.is_object()) throw std::runtime_error("FITQ 2.0 shard entry must be object");
        FitqShardMeta sm;
        sm.file = so.contains("file") ? so.at("file").as_string_or("") : "";
        if (!is_safe_shard_filename(sm.file)) {
            throw std::runtime_error("FITQ 2.0 invalid shard filename: " + sm.file);
        }
        sm.bytes = static_cast<uint64_t>(so.contains("bytes") ? so.at("bytes").as_int(0) : 0);
        sm.data_offset = static_cast<uint64_t>(so.contains("data_offset") ? so.at("data_offset").as_int(0) : 0);
        sm.sha256 = so.contains("sha256") ? so.at("sha256").as_string_or("") : "";
        sm.group = so.contains("group") ? so.at("group").as_string_or("") : "";
        if (!is_lower_hex_64(sm.sha256)) {
            throw std::runtime_error("FITQ 2.0 malformed shard sha256 for " + sm.file);
        }
        if ((sm.data_offset % 256ULL) != 0) {
            throw std::runtime_error("FITQ 2.0 shard data_offset not 256-byte aligned: " + sm.file);
        }
        if ((sm.bytes % 16384ULL) != 0) {
            throw std::runtime_error("FITQ 2.0 shard file size not 16 KiB aligned: " + sm.file);
        }

        std::string spath = (fs::path(dir_) / sm.file).string();
        shards_[i].open(spath);
        if (shards_[i].file_size() != sm.bytes) {
            throw std::runtime_error("FITQ 2.0 shard byte size mismatch for " + sm.file +
                                     ": disk=" + std::to_string(shards_[i].file_size()) +
                                     " manifest=" + std::to_string(sm.bytes));
        }
        if (shards_[i].data_base_offset() != sm.data_offset) {
            throw std::runtime_error("FITQ 2.0 shard data_offset mismatch for " + sm.file);
        }
        shards_meta_.push_back(std::move(sm));
    }

    // 4. Parse and strictly validate every tensor record (FORMAT.md §1.3)
    records_.reserve(tensors.as_object().size());
    for (const auto& kv : tensors.as_object()) {
        const std::string& tname = kv.first;
        const Json& obj = kv.second;
        if (!obj.is_object()) {
            throw std::runtime_error("FITQ 2.0 tensor entry must be object: " + tname);
        }
        if (tensor_sha256_.count(tname) == 0) {
            throw std::runtime_error("FITQ 2.0 tensor missing from meta.tensor_sha256: " + tname);
        }

        FitqRecord rec;
        rec.name = tname;
        rec.kind_str = obj.contains("kind") ? obj.at("kind").as_string_or("") : "";
        if (fitq_is_retired_kind(rec.kind_str)) {
            throw std::runtime_error("FITQ 2.0 refuses retired storage kind '" + rec.kind_str + "' in " + tname);
        }
        rec.kind = fitq_kind_from_name(rec.kind_str);
        if (rec.kind == FitqKind::UNKNOWN) {
            throw std::runtime_error("FITQ 2.0 unknown storage kind '" + rec.kind_str + "' in " + tname);
        }

        // Refuse forbidden v1 redundant keys in v2 records
        for (const char* bad_k : {"L", "kS", "V", "centre", "s_row_dtype"}) {
            if (obj.contains(bad_k)) {
                throw std::runtime_error(std::string("FITQ 2.0 tensor record forbids v1 key '") + bad_k + "' in " + tname);
            }
        }

        if (!obj.contains("layer") || !obj.at("layer").is_int()) {
            throw std::runtime_error("FITQ 2.0 tensor missing integer layer: " + tname);
        }
        rec.layer = obj.at("layer").as_int();
        rec.role = obj.contains("role") ? obj.at("role").as_string_or("") : "";
        if (!obj.contains("shard") || !obj.at("shard").is_int()) {
            throw std::runtime_error("FITQ 2.0 tensor missing integer shard: " + tname);
        }
        rec.shard = static_cast<int>(obj.at("shard").as_int());
        if (rec.shard < 0 || static_cast<size_t>(rec.shard) >= shards_.size()) {
            throw std::runtime_error("FITQ 2.0 tensor shard index out of range: " + tname);
        }

        if (!obj.contains("shape") || !obj.at("shape").is_array()) {
            throw std::runtime_error("FITQ 2.0 tensor missing shape: " + tname);
        }
        for (const auto& d : obj.at("shape").as_array()) {
            if (!d.is_int() || d.as_int() < 0) {
                throw std::runtime_error("FITQ 2.0 invalid shape dim in " + tname);
            }
            rec.shape.push_back(d.as_int());
        }

        if (!obj.contains("parts") || !obj.at("parts").is_object()) {
            throw std::runtime_error("FITQ 2.0 tensor missing parts object: " + tname);
        }
        const auto& sf = shards_[static_cast<size_t>(rec.shard)];
        for (const auto& pkv : obj.at("parts").as_object()) {
            if (!pkv.second.is_string()) {
                throw std::runtime_error("FITQ 2.0 part value must be safetensors tensor name string in " + tname);
            }
            const std::string& st_name = pkv.second.as_string();
            if (!sf.has(st_name)) {
                throw std::runtime_error("FITQ 2.0 safetensors part '" + st_name + "' missing in shard " +
                                         shards_meta_[rec.shard].file + " for " + tname);
            }
            const auto& ti = sf.info(st_name);
            FitqPart fp;
            fp.st_name = st_name;
            fp.offset = ti.data_offset_begin;
            fp.nbytes = ti.nbytes();
            // Verify 256-byte alignment on quantized/scale parts & >= 256B tensors
            if (pkv.first == "streams" || pkv.first == "u8" || pkv.first == "s_row" || pkv.first == "scale" ||
                fp.nbytes >= 256ULL) {
                if ((fp.offset % 256ULL) != 0) {
                    throw std::runtime_error("FITQ 2.0 part '" + st_name + "' not 256-byte aligned");
                }
            }
            rec.parts.emplace(pkv.first, std::move(fp));
        }

        // Kind-specific schema & byte-size validation
        if (rec.kind == FitqKind::PACKED) {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 ||
                (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
                throw std::runtime_error("FITQ 2.0 packed shape must be [N, K] multiples of 16: " + tname);
            }
            rec.code_str = obj.contains("code") ? obj.at("code").as_string_or("") : "";
            if (fitq_is_legacy_v1_code(rec.code_str)) {
                throw std::runtime_error("FITQ 2.0 refuses legacy v1 code '" + rec.code_str + "' in " + tname);
            }
            const FitqCodeSpec* spec = fitq_code_spec_by_name(rec.code_str);
            if (!spec) {
                throw std::runtime_error("FITQ 2.0 unknown code '" + rec.code_str + "' in " + tname);
            }
            rec.code = spec->code;
            rec.effort = obj.contains("effort") ? obj.at("effort").as_string_or("") : "";
            rec.tile_order = obj.contains("tile_order") ? obj.at("tile_order").as_string_or("") : "";
            if (rec.tile_order != "input_major") {
                throw std::runtime_error("FITQ 2.0 packed tensor requires tile_order == \"input_major\": " + tname);
            }
            if (!obj.contains("unit") || !obj.at("unit").is_number()) {
                throw std::runtime_error("FITQ 2.0 packed tensor missing numeric unit: " + tname);
            }
            rec.unit = static_cast<float>(obj.at("unit").as_double());
            if (!fitq_f32_is_finite_normal(rec.unit) || rec.unit <= 0.0f) {
                throw std::runtime_error("FITQ 2.0 packed tensor invalid unit: " + tname);
            }
            rec.rot_in  = obj.contains("rot_in") ? obj.at("rot_in").as_int(0) : 0;
            rec.rot_out = obj.contains("rot_out") ? obj.at("rot_out").as_int(0) : 0;
            if (!is_pow2_pos(rec.rot_in) || (rec.shape[1] % rec.rot_in) != 0 ||
                !is_pow2_pos(rec.rot_out) || (rec.shape[0] % rec.rot_out) != 0) {
                throw std::runtime_error("FITQ 2.0 packed invalid rot_in/rot_out: " + tname);
            }
            if (rec.rot_in > 1) {
                if (!obj.contains("sign_in") || !obj.at("sign_in").is_string() || obj.at("sign_in").as_string().empty()) {
                    throw std::runtime_error("FITQ 2.0 packed rot_in > 1 requires sign_in: " + tname);
                }
                rec.sign_in = obj.at("sign_in").as_string();
            } else if (obj.contains("sign_in") && !obj.at("sign_in").is_null()) {
                throw std::runtime_error("FITQ 2.0 packed rot_in == 1 requires sign_in == null: " + tname);
            }

            const int64_t N = rec.shape[0], K = rec.shape[1];
            const uint64_t expect_streams = static_cast<uint64_t>((N / 16) * (K / 16)) * 4ULL * static_cast<uint64_t>(spec->W);
            const uint64_t expect_srow = static_cast<uint64_t>(N) * 4ULL;
            if (rec.part("streams").nbytes != expect_streams) {
                throw std::runtime_error("FITQ 2.0 packed streams byte size mismatch: " + tname);
            }
            const auto& st_streams = sf.info(rec.part("streams").st_name);
            if (st_streams.dtype != DType::U32 || st_streams.shape.size() != 3 ||
                st_streams.shape[0] != K / 16 || st_streams.shape[1] != N / 16 || st_streams.shape[2] != spec->W) {
                throw std::runtime_error("FITQ 2.0 packed streams safetensors dtype/shape mismatch (expected U32 [K/16,N/16,W]): " + tname);
            }
            if (rec.part("s_row").nbytes != expect_srow || sf.info(rec.part("s_row").st_name).dtype != DType::FP32) {
                throw std::runtime_error("FITQ 2.0 packed s_row must be FP32 [N]: " + tname);
            }
            if (rec.rot_out > 1) {
                uint64_t expect_os = static_cast<uint64_t>((N + 31) / 32) * 4ULL;
                if (!rec.has_part("out_signs") || rec.part("out_signs").nbytes != expect_os) {
                    throw std::runtime_error("FITQ 2.0 packed rot_out > 1 requires valid out_signs: " + tname);
                }
            } else if (rec.has_part("out_signs")) {
                throw std::runtime_error("FITQ 2.0 packed rot_out == 1 forbids out_signs: " + tname);
            }
        } else if (rec.kind == FitqKind::PLAIN8) {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 ||
                (rec.shape[0] % 16) != 0 || (rec.shape[1] % 16) != 0) {
                throw std::runtime_error("FITQ 2.0 plain8 shape must be [N, K] multiples of 16: " + tname);
            }
            rec.code = FitqCode::PLAIN8;
            rec.rot_in  = obj.contains("rot_in") ? obj.at("rot_in").as_int(0) : 0;
            rec.rot_out = obj.contains("rot_out") ? obj.at("rot_out").as_int(0) : 0;
            if (!is_pow2_pos(rec.rot_in) || (rec.shape[1] % rec.rot_in) != 0 ||
                !is_pow2_pos(rec.rot_out) || (rec.shape[0] % rec.rot_out) != 0) {
                throw std::runtime_error("FITQ 2.0 plain8 invalid rot_in/rot_out: " + tname);
            }
            if (rec.rot_in > 1) {
                if (!obj.contains("sign_in") || !obj.at("sign_in").is_string() || obj.at("sign_in").as_string().empty()) {
                    throw std::runtime_error("FITQ 2.0 plain8 rot_in > 1 requires sign_in: " + tname);
                }
                rec.sign_in = obj.at("sign_in").as_string();
            } else if (obj.contains("sign_in") && !obj.at("sign_in").is_null()) {
                throw std::runtime_error("FITQ 2.0 plain8 rot_in == 1 requires sign_in == null: " + tname);
            }
            const int64_t N = rec.shape[0], K = rec.shape[1];
            if (rec.part("u8").nbytes != static_cast<uint64_t>(N * K) ||
                sf.info(rec.part("u8").st_name).dtype != DType::U8) {
                throw std::runtime_error("FITQ 2.0 plain8 u8 dtype/size mismatch: " + tname);
            }
            if (rec.part("s_row").nbytes != static_cast<uint64_t>(N) * 4ULL ||
                sf.info(rec.part("s_row").st_name).dtype != DType::FP32) {
                throw std::runtime_error("FITQ 2.0 plain8 s_row must be FP32 [N]: " + tname);
            }
            if (rec.rot_out > 1) {
                uint64_t expect_os = static_cast<uint64_t>((N + 31) / 32) * 4ULL;
                if (!rec.has_part("out_signs") || rec.part("out_signs").nbytes != expect_os) {
                    throw std::runtime_error("FITQ 2.0 plain8 rot_out > 1 requires valid out_signs: " + tname);
                }
            } else if (rec.has_part("out_signs")) {
                throw std::runtime_error("FITQ 2.0 plain8 rot_out == 1 forbids out_signs: " + tname);
            }
        } else if (rec.kind == FitqKind::INT8ROW) {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
                throw std::runtime_error("FITQ 2.0 int8row shape must be [R, d]: " + tname);
            }
            const int64_t R = rec.shape[0], d = rec.shape[1];
            if (rec.part("u8").nbytes != static_cast<uint64_t>(R * d) ||
                rec.part("scale").nbytes != static_cast<uint64_t>(R) * 2ULL) {
                throw std::runtime_error("FITQ 2.0 int8row part byte size mismatch: " + tname);
            }
        } else if (rec.kind == FitqKind::PACKEDROW) {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
                throw std::runtime_error("FITQ 2.0 packedrow shape must be [R, d]: " + tname);
            }
            rec.code_str = obj.contains("code") ? obj.at("code").as_string_or("") : "";
            if (fitq_is_legacy_v1_code(rec.code_str)) {
                throw std::runtime_error("FITQ 2.0 refuses legacy v1 code '" + rec.code_str + "' in " + tname);
            }
            const FitqCodeSpec* spec = fitq_code_spec_by_name(rec.code_str);
            if (!spec) {
                throw std::runtime_error("FITQ 2.0 unknown packedrow code '" + rec.code_str + "' in " + tname);
            }
            rec.code = spec->code;
            rec.effort = obj.contains("effort") ? obj.at("effort").as_string_or("") : "";
            if (!obj.contains("unit") || !obj.at("unit").is_number()) {
                throw std::runtime_error("FITQ 2.0 packedrow missing unit: " + tname);
            }
            rec.unit = static_cast<float>(obj.at("unit").as_double());
            if (!fitq_f32_is_finite_normal(rec.unit) || rec.unit <= 0.0f) {
                throw std::runtime_error("FITQ 2.0 packedrow invalid unit: " + tname);
            }
            const int64_t R = rec.shape[0], d = rec.shape[1];
            int rw = fitq_row_words(*spec, static_cast<int>(d));
            if (rec.part("streams").nbytes != static_cast<uint64_t>(R) * static_cast<uint64_t>(rw) * 4ULL ||
                rec.part("scale").nbytes != static_cast<uint64_t>(R) * 2ULL) {
                throw std::runtime_error("FITQ 2.0 packedrow part byte size mismatch: " + tname);
            }
        } else if (rec.kind == FitqKind::EXACT) {
            std::string dts = obj.contains("dtype") ? obj.at("dtype").as_string_or("") : "";
            rec.dtype = fitq_exact_dtype_from_name(dts);
            if (rec.dtype == FitqExactDType::UNKNOWN) {
                throw std::runtime_error("FITQ 2.0 unknown exact dtype '" + dts + "' in " + tname);
            }
            uint64_t numel = 1;
            for (int64_t d : rec.shape) numel *= static_cast<uint64_t>(d);
            if (numel == 0) throw std::runtime_error("FITQ 2.0 exact tensor numel must be >= 1: " + tname);
            uint64_t expect_nb = numel * fitq_exact_dtype_size(rec.dtype);
            if (rec.part("data").nbytes != expect_nb) {
                throw std::runtime_error("FITQ 2.0 exact data byte size mismatch: " + tname);
            }
        } else if (rec.kind == FitqKind::SIGNS) {
            rec.n = obj.contains("n") ? obj.at("n").as_int(0) : 0;
            rec.block = obj.contains("block") ? obj.at("block").as_int(0) : 0;
            if (rec.n <= 0 || !is_pow2_pos(rec.block) || (rec.n % rec.block) != 0) {
                throw std::runtime_error("FITQ 2.0 signs invalid n/block: " + tname);
            }
            uint64_t expect_nb = static_cast<uint64_t>((rec.n + 31) / 32) * 4ULL;
            if (rec.part("bits").nbytes != expect_nb) {
                throw std::runtime_error("FITQ 2.0 signs bits byte size mismatch: " + tname);
            }
        }

        records_.emplace(tname, std::move(rec));
    }

    // Verify all sign_in references exist and have matching size
    for (const auto& kv : records_) {
        const auto& rec = kv.second;
        if ((rec.kind == FitqKind::PACKED || rec.kind == FitqKind::PLAIN8) && rec.rot_in > 1) {
            auto it = records_.find(rec.sign_in);
            if (it == records_.end() || it->second.kind != FitqKind::SIGNS || it->second.n != rec.shape[1]) {
                throw std::runtime_error("FITQ 2.0 broken sign_in reference '" + rec.sign_in + "' in " + rec.name);
            }
        }
    }

    // 5. Optional full SHA-256 verification across all shards & tensors
    if (verify_sha256) {
        for (size_t i = 0; i < shards_.size(); ++i) {
            std::string got = Sha256::hash_hex(shards_[i].raw_bytes(), shards_[i].file_size());
            if (got != shards_meta_[i].sha256) {
                throw std::runtime_error("FITQ 2.0 shard SHA-256 mismatch for " + shards_meta_[i].file);
            }
        }
        std::vector<const FitqRecord*> all_recs;
        all_recs.reserve(records_.size());
        for (const auto& kv : records_) all_recs.push_back(&kv.second);

        std::atomic<size_t> next_idx{0};
        std::mutex err_mu;
        std::string first_err;
        int n_threads = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t idx = next_idx.fetch_add(1);
                    if (idx >= all_recs.size()) break;
                    try {
                        verify_tensor_sha256(all_recs[idx]->name);
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (first_err.empty()) first_err = e.what();
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        if (!first_err.empty()) throw std::runtime_error(first_err);
    }
}

const FitqRecord& FitqFile::require_known(const std::string& name) const {
    auto it = records_.find(name);
    if (it == records_.end()) {
        throw std::runtime_error("FITQ 2.0 tensor not found: " + name);
    }
    return it->second;
}

const uint8_t* FitqFile::part_ptr(const FitqRecord& rec, const std::string& part_name) const {
    const auto& p = rec.part(part_name);
    return shards_[static_cast<size_t>(rec.shard)].data_ptr(p.st_name);
}

const uint8_t* FitqFile::part_ptr(const std::string& tensor_name, const std::string& part_name) const {
    return part_ptr(require_known(tensor_name), part_name);
}

FitqPartFileSlice FitqFile::part_file_slice(const FitqRecord& rec, const std::string& part_name) const {
    const auto& p = rec.part(part_name);
    const auto& sm = shards_meta_.at(static_cast<size_t>(rec.shard));
    std::string sep = (!dir_.empty() && (dir_.back() == '/' || dir_.back() == '\\')) ? "" : "/";
    return {dir_ + sep + sm.file, sm.data_offset + p.offset, p.nbytes};
}

void FitqFile::unmap_shards() {
    for (auto& sf : shards_) {
        sf.close();
    }
}

void FitqFile::verify_tensor_sha256(const std::string& name) const {
    const auto& rec = require_known(name);
    auto it = tensor_sha256_.find(name);
    if (it == tensor_sha256_.end()) {
        throw std::runtime_error("FITQ 2.0 missing expected tensor_sha256 for " + name);
    }
    std::vector<std::string> pnames;
    pnames.reserve(rec.parts.size());
    for (const auto& kv : rec.parts) pnames.push_back(kv.first);
    std::sort(pnames.begin(), pnames.end());

    Sha256 h;
    for (const auto& pn : pnames) {
        const auto& fp = rec.part(pn);
        h.update(part_ptr(rec, pn), static_cast<size_t>(fp.nbytes));
    }
    std::string got = h.final_hex();
    if (got != it->second) {
        throw std::runtime_error("FITQ 2.0 tensor_sha256 mismatch for " + name +
                                 ": got " + got + ", expected " + it->second);
    }
}

void FitqFile::verify_source_file(const std::string& filename) const {
    auto it = source_files_.find(filename);
    if (it == source_files_.end()) {
        throw std::runtime_error("FITQ 2.0 source_file not listed in manifest: " + filename);
    }
    std::string full = (std::filesystem::path(dir_) / filename).string();
    uint64_t bytes = 0;
    std::string got = Sha256::hash_file_hex(full, &bytes);
    if (bytes != it->second.bytes || got != it->second.sha256) {
        throw std::runtime_error("FITQ 2.0 source_file verification failed for " + filename);
    }
}

void FitqFile::verify_all_source_files() const {
    for (const auto& kv : source_files_) {
        verify_source_file(kv.first);
    }
}

void FitqFile::verify_drafter_compatibility(
    const std::string& target_model_type,
    const std::string& target_config_sha256,
    const std::string& target_weights_sha256
) const {
    if (!drafter_.present) {
        throw std::runtime_error("FITQ 2.0 drafter manifest missing meta.drafter");
    }
    if (!drafter_.target_model_type.empty() && !target_model_type.empty() &&
        drafter_.target_model_type != target_model_type) {
        throw std::runtime_error("FITQ 2.0 drafter target model_type mismatch: drafter=" +
                                 drafter_.target_model_type + " target=" + target_model_type);
    }
    if (!drafter_.target_config_sha256.empty() && !target_config_sha256.empty() &&
        drafter_.target_config_sha256 != target_config_sha256) {
        throw std::runtime_error("FITQ 2.0 drafter target config_sha256 mismatch");
    }
    if (!drafter_.target_weights_sha256.empty() && !target_weights_sha256.empty() &&
        drafter_.target_weights_sha256 != target_weights_sha256) {
        throw std::runtime_error("FITQ 2.0 pinned drafter target weights_sha256 mismatch");
    }
}

std::vector<float> FitqFile::decode_tensor_f32(const std::string& name) const {
    const auto& rec = require_known(name);

    if (rec.kind == FitqKind::PACKED || rec.kind == FitqKind::PLAIN8) {
        const size_t N = static_cast<size_t>(rec.shape[0]);
        const size_t K = static_cast<size_t>(rec.shape[1]);
        const float* s_row = reinterpret_cast<const float*>(part_ptr(rec, "s_row"));
        for (size_t r = 0; r < N; ++r) {
            if (!fitq_f32_is_finite_normal(s_row[r])) {
                throw std::runtime_error("FITQ 2.0 non-normal s_row in " + name);
            }
        }

        std::vector<float> wt(N * K, 0.0f);
        if (rec.kind == FitqKind::PACKED) {
            const FitqCodeSpec* spec = fitq_code_spec(rec.code);
            if (!spec) throw std::runtime_error("FITQ 2.0 invalid code in " + name);
            const uint32_t* streams = reinterpret_cast<const uint32_t*>(part_ptr(rec, "streams"));
            const size_t n_tiles = N / 16;
            const size_t k_tiles = K / 16;
            uint8_t q[256];
            // FITQ 2.0 canonical input-major tile order: [K/16, N/16, W]
            for (size_t kt = 0; kt < k_tiles; ++kt) {
                for (size_t nt = 0; nt < n_tiles; ++nt) {
                    const uint32_t* tw = streams + (kt * n_tiles + nt) * static_cast<size_t>(spec->W);
                    if (fitq_check_pad_bits(*spec, tw, 256) != 0) {
                        throw std::runtime_error("FITQ 2.0 non-zero pad bits in tile of " + name);
                    }
                    fitq_decode_tile(*spec, tw, q);
                    for (size_t dr = 0; dr < 16; ++dr) {
                        const size_t r = nt * 16 + dr;
                        const float sr = s_row[r];
                        float* dst = wt.data() + r * K + kt * 16;
                        for (size_t dc = 0; dc < 16; ++dc) {
                            dst[dc] = fitq_packed_weight_f32(*spec, q[dr * 16 + dc], rec.unit, sr);
                        }
                    }
                }
            }
        } else {
            const uint8_t* u8 = part_ptr(rec, "u8");
            for (size_t r = 0; r < N; ++r) {
                const float sr = s_row[r];
                const uint8_t* src = u8 + r * K;
                float* dst = wt.data() + r * K;
                for (size_t c = 0; c < K; ++c) {
                    dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
                }
            }
        }

        if (rec.rot_in == 1 && rec.rot_out == 1) {
            return wt;
        }

        // Normative FP64 unrotation: W = diag(s_out) H_out W_tilde H_in diag(s_in) -> round once to FP32
        std::vector<double> x(N * K);
        for (size_t i = 0; i < N * K; ++i) x[i] = static_cast<double>(wt[i]);

        if (rec.rot_in > 1) {
            const auto& srec = require_known(rec.sign_in);
            const uint32_t* sig_in = reinterpret_cast<const uint32_t*>(part_ptr(srec, "bits"));
            for (size_t r = 0; r < N; ++r) {
                fitq_hadamard_blocks_f64(x.data() + r * K, K, static_cast<size_t>(rec.rot_in));
                fitq_apply_signs_f64(x.data() + r * K, K, sig_in);
            }
        }
        if (rec.rot_out > 1) {
            const uint32_t* sig_out = reinterpret_cast<const uint32_t*>(part_ptr(rec, "out_signs"));
            std::vector<double> col(N);
            for (size_t c = 0; c < K; ++c) {
                for (size_t r = 0; r < N; ++r) col[r] = x[r * K + c];
                fitq_hadamard_blocks_f64(col.data(), N, static_cast<size_t>(rec.rot_out));
                fitq_apply_signs_f64(col.data(), N, sig_out);
                for (size_t r = 0; r < N; ++r) x[r * K + c] = col[r];
            }
        }
        for (size_t i = 0; i < N * K; ++i) wt[i] = static_cast<float>(x[i]);
        return wt;
    }

    if (rec.kind == FitqKind::INT8ROW) {
        const size_t R = static_cast<size_t>(rec.shape[0]);
        const size_t d = static_cast<size_t>(rec.shape[1]);
        const uint8_t* u8 = part_ptr(rec, "u8");
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(part_ptr(rec, "scale"));
        std::vector<float> out(R * d);
        for (size_t r = 0; r < R; ++r) {
            if (!fitq_f16_is_finite_nonzero(sc[r])) {
                throw std::runtime_error("FITQ 2.0 invalid int8row scale in " + name);
            }
            float sf = fitq_f16_to_f32(sc[r]);
            for (size_t c = 0; c < d; ++c) {
                out[r * d + c] = sf * static_cast<float>(static_cast<int>(u8[r * d + c]) - 128);
            }
        }
        return out;
    }

    if (rec.kind == FitqKind::PACKEDROW) {
        const FitqCodeSpec* spec = fitq_code_spec(rec.code);
        const size_t R = static_cast<size_t>(rec.shape[0]);
        const size_t d = static_cast<size_t>(rec.shape[1]);
        const size_t rw = static_cast<size_t>(fitq_row_words(*spec, static_cast<int>(d)));
        const uint32_t* streams = reinterpret_cast<const uint32_t*>(part_ptr(rec, "streams"));
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(part_ptr(rec, "scale"));
        const size_t nfull = d / 256;
        const size_t tail = d % 256;
        std::vector<float> out(R * d);
        uint8_t q[256];
        for (size_t r = 0; r < R; ++r) {
            if (!fitq_f16_is_finite_nonzero(sc[r])) {
                throw std::runtime_error("FITQ 2.0 invalid packedrow scale in " + name);
            }
            float sf = fitq_f16_to_f32(sc[r]);
            const uint32_t* row_w = streams + r * rw;
            float* dst = out.data() + r * d;
            for (size_t p = 0; p < nfull; ++p) {
                const uint32_t* pw = row_w + p * static_cast<size_t>(spec->W);
                if (fitq_check_pad_bits(*spec, pw, 256) != 0) {
                    throw std::runtime_error("FITQ 2.0 packedrow non-zero pad bits in " + name);
                }
                fitq_decode_ring(*spec, pw, 256, q);
                for (size_t i = 0; i < 256; ++i) {
                    dst[p * 256 + i] = fitq_packed_weight_f32(*spec, q[i], rec.unit, sf);
                }
            }
            if (tail > 0) {
                const uint32_t* pw = row_w + nfull * static_cast<size_t>(spec->W);
                if (fitq_check_pad_bits(*spec, pw, static_cast<int>(tail)) != 0) {
                    throw std::runtime_error("FITQ 2.0 packedrow tail non-zero pad bits in " + name);
                }
                fitq_decode_ring(*spec, pw, static_cast<int>(tail), q);
                for (size_t i = 0; i < tail; ++i) {
                    dst[nfull * 256 + i] = fitq_packed_weight_f32(*spec, q[i], rec.unit, sf);
                }
            }
        }
        return out;
    }

    if (rec.kind == FitqKind::EXACT) {
        size_t numel = 1;
        for (int64_t d : rec.shape) numel *= static_cast<size_t>(d);
        const uint8_t* raw = part_ptr(rec, "data");
        std::vector<float> out(numel);
        switch (rec.dtype) {
            case FitqExactDType::BOOL:
                for (size_t i = 0; i < numel; ++i) {
                    if (raw[i] > 1) throw std::runtime_error("FITQ 2.0 BOOL byte > 1 in " + name);
                    out[i] = static_cast<float>(raw[i]);
                }
                break;
            case FitqExactDType::U8:
                for (size_t i = 0; i < numel; ++i) out[i] = static_cast<float>(raw[i]);
                break;
            case FitqExactDType::I8:
                for (size_t i = 0; i < numel; ++i) out[i] = static_cast<float>(reinterpret_cast<const int8_t*>(raw)[i]);
                break;
            case FitqExactDType::U16:
                for (size_t i = 0; i < numel; ++i) {
                    uint16_t v; std::memcpy(&v, raw + 2 * i, 2); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::I16:
                for (size_t i = 0; i < numel; ++i) {
                    int16_t v; std::memcpy(&v, raw + 2 * i, 2); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::U32:
                for (size_t i = 0; i < numel; ++i) {
                    uint32_t v; std::memcpy(&v, raw + 4 * i, 4); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::I32:
                for (size_t i = 0; i < numel; ++i) {
                    int32_t v; std::memcpy(&v, raw + 4 * i, 4); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::U64:
                for (size_t i = 0; i < numel; ++i) {
                    uint64_t v; std::memcpy(&v, raw + 8 * i, 8); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::I64:
                for (size_t i = 0; i < numel; ++i) {
                    int64_t v; std::memcpy(&v, raw + 8 * i, 8); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::F16:
                for (size_t i = 0; i < numel; ++i) {
                    uint16_t v; std::memcpy(&v, raw + 2 * i, 2); out[i] = fitq_f16_to_f32(v);
                }
                break;
            case FitqExactDType::BF16:
                for (size_t i = 0; i < numel; ++i) {
                    uint16_t v; std::memcpy(&v, raw + 2 * i, 2); out[i] = bf16_bits_to_f32(v);
                }
                break;
            case FitqExactDType::F32:
                std::memcpy(out.data(), raw, numel * 4);
                break;
            case FitqExactDType::F64:
                for (size_t i = 0; i < numel; ++i) {
                    double v; std::memcpy(&v, raw + 8 * i, 8); out[i] = static_cast<float>(v);
                }
                break;
            case FitqExactDType::F8_E4M3:
                for (size_t i = 0; i < numel; ++i) out[i] = f8_e4m3_to_f32(raw[i]);
                break;
            case FitqExactDType::F8_E5M2:
                for (size_t i = 0; i < numel; ++i) out[i] = f8_e5m2_to_f32(raw[i]);
                break;
            default:
                throw std::runtime_error("FITQ 2.0 unsupported exact dtype in " + name);
        }
        return out;
    }

    if (rec.kind == FitqKind::SIGNS) {
        const size_t n = static_cast<size_t>(rec.n);
        const uint32_t* bits = reinterpret_cast<const uint32_t*>(part_ptr(rec, "bits"));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
        }
        return out;
    }

    throw std::runtime_error("FITQ 2.0 decode_tensor_f32 unsupported kind in " + name);
}

} // namespace amperegen
