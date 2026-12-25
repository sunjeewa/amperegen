// FITQ 2.0 specification conformance & container unit tests (CPU-only, zero GPU needed).
// Validates all 15 unified fq0p5..fq6 codes, short packedrow rings, pad-bit refusals,
// signed-i8 factored-centre dot equivalence, normative block-128 A8 ties-to-even + 1e-8 floor,
// float-free v2 weights_sha256, and sharded safetensors v2 container loading.

#include "loader/fitq.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace amperegen {
namespace {

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::vector<uint32_t> deterministic_words(const FitqCodeSpec& spec, int ring_vals) {
    int n_steps = ring_vals / spec.V;
    int wc = 0, wf = 0;
    fitq_ring_word_counts(spec, n_steps, wc, wf);
    int total = wc + wf;
    std::vector<uint32_t> words(static_cast<size_t>(total), 0);
    for (int i = 0; i < total; ++i) {
        std::string key = std::string("fitq20-golden:") + spec.name + ":" +
                          std::to_string(ring_vals) + ":" + std::to_string(i);
        Sha256 h;
        h.update(key.data(), key.size());
        auto d = h.final_bytes();
        words[static_cast<size_t>(i)] =
            static_cast<uint32_t>(d[0]) |
            (static_cast<uint32_t>(d[1]) << 8) |
            (static_cast<uint32_t>(d[2]) << 16) |
            (static_cast<uint32_t>(d[3]) << 24);
    }
    int cpad = 32 * wc - n_steps * spec.kS_c;
    if (cpad > 0) {
        words[static_cast<size_t>(wc - 1)] &= ~((1u << cpad) - 1u);
    }
    if (spec.f_bits == 1 && (n_steps % 8) == 4) {
        words[static_cast<size_t>(wc + wf - 1)] &= 0x0F0F0F0Fu;
    } else if (spec.f_bits == 3 && (n_steps % 8) == 4) {
        words[static_cast<size_t>(wc + wf - 2)] &= 0x3F3F3F3Fu;
        words[static_cast<size_t>(wc + wf - 1)] &= 0x3F3F3F3Fu;
    }
    return words;
}

// Helper to write a minimal valid FITQ 2.0 single-shard safetensors checkpoint for unit tests.
struct MiniStTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_aligned_safetensors(
    const std::string& path,
    const std::vector<MiniStTensor>& tensors,
    uint64_t& out_data_offset,
    uint64_t& out_file_bytes,
    std::string& out_sha256
) {
    // Build data buffer with 256-byte alignment per tensor
    std::vector<uint8_t> data;
    std::vector<std::pair<uint64_t, uint64_t>> offsets;
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, uint64_t, uint64_t>> entries;
    int pad_idx = 0;

    for (const auto& t : tensors) {
        size_t rem = data.size() % 256;
        if (rem != 0) {
            size_t pad = 256 - rem;
            uint64_t b = data.size();
            data.insert(data.end(), pad, 0);
            uint64_t e = data.size();
            entries.emplace_back("__fitq_pad_" + std::to_string(pad_idx++), "U8", std::vector<int64_t>{(int64_t)pad}, b, e);
        }
        uint64_t b = data.size();
        data.insert(data.end(), t.bytes.begin(), t.bytes.end());
        uint64_t e = data.size();
        entries.emplace_back(t.name, t.dtype, t.shape, b, e);
    }

    // Build header with space padding to 256-byte data_offset and 16 KiB shard padding
    auto build_hdr = [&](size_t shard_pad_bytes) -> std::string {
        Json hdr(Json::Object{});
        Json meta(Json::Object{});
        meta["format"] = "fitq";
        meta["manifest"] = "fitq_manifest.json";
        meta["tile_order"] = "input_major";
        meta["version"] = "2.0";
        hdr["__metadata__"] = std::move(meta);
        for (const auto& [nm, dt, sh, b, e] : entries) {
            Json ent(Json::Object{});
            ent["dtype"] = dt;
            Json sha(Json::Array{});
            for (int64_t d : sh) sha.as_array().push_back(Json(d));
            ent["shape"] = std::move(sha);
            ent["data_offsets"] = Json(Json::Array{Json((int64_t)b), Json((int64_t)e)});
            hdr[nm] = std::move(ent);
        }
        if (shard_pad_bytes > 0) {
            uint64_t b = data.size();
            uint64_t e = b + shard_pad_bytes;
            Json ent(Json::Object{});
            ent["dtype"] = "U8";
            ent["shape"] = Json(Json::Array{Json((int64_t)shard_pad_bytes)});
            ent["data_offsets"] = Json(Json::Array{Json((int64_t)b), Json((int64_t)e)});
            hdr["__fitq_shard_pad"] = std::move(ent);
        }
        std::string s = fitq_canonical_json(hdr);
        size_t rem = (8 + s.size()) % 256;
        if (rem != 0) s.append(256 - rem, ' ');
        return s;
    };

    std::string hdr = build_hdr(0);
    size_t total_no_pad = 8 + hdr.size() + data.size();
    size_t shard_rem = total_no_pad % 16384;
    size_t shard_pad = 0;
    if (shard_rem != 0) {
        // Account for adding __fitq_shard_pad to header (which may bump hdr by 256 bytes)
        std::string hdr2 = build_hdr(1);
        size_t base2 = 8 + hdr2.size() + data.size();
        shard_pad = (16384 - (base2 % 16384)) % 16384;
        if (shard_pad == 0) shard_pad = 16384;
        hdr = build_hdr(shard_pad);
        // Re-adjust if digit count changed header size
        while ((8 + hdr.size() + data.size() + shard_pad) % 16384 != 0) {
            size_t tot = 8 + hdr.size() + data.size();
            shard_pad = (16384 - (tot % 16384)) % 16384;
            if (shard_pad == 0) shard_pad = 16384;
            hdr = build_hdr(shard_pad);
        }
    }

    uint64_t hdr_len = hdr.size();
    std::vector<uint8_t> file_bytes;
    file_bytes.reserve(8 + hdr.size() + data.size() + shard_pad);
    file_bytes.resize(8);
    std::memcpy(file_bytes.data(), &hdr_len, 8);
    file_bytes.insert(file_bytes.end(), hdr.begin(), hdr.end());
    file_bytes.insert(file_bytes.end(), data.begin(), data.end());
    file_bytes.insert(file_bytes.end(), shard_pad, 0);

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
    ofs.close();

    out_data_offset = 8 + hdr_len;
    out_file_bytes = file_bytes.size();
    out_sha256 = Sha256::hash_hex(file_bytes.data(), file_bytes.size());
}

TEST(Fitq2Spec, CodeTableAndRefusals) {
    static const char* kAll15[15] = {
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
        "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"
    };
    for (int i = 0; i < 15; ++i) {
        const FitqCodeSpec* s = fitq_code_spec_by_name(kAll15[i]);
        ASSERT_NE(s, nullptr) << kAll15[i];
        EXPECT_EQ(static_cast<int>(s->code), i);
        EXPECT_EQ(fitq_code_spec(s->code), s);
        // All-zero tile invariant: all 256 decoded q values must be 0
        uint32_t zeros[48] = {};
        uint8_t q[256] = {};
        EXPECT_EQ(fitq_check_pad_bits(*s, zeros, 256), 0);
        fitq_decode_tile(*s, zeros, q);
        for (int j = 0; j < 256; ++j) EXPECT_EQ(q[j], 0u);
    }

    // Legacy v1 codes and unknown codes must be refused
    EXPECT_EQ(fitq_code_spec_by_name("t2"), nullptr);
    EXPECT_EQ(fitq_code_spec_by_name("t4"), nullptr);
    EXPECT_EQ(fitq_code_spec_by_name("t6"), nullptr);
    EXPECT_EQ(fitq_code_spec_by_name("fq7"), nullptr);
    EXPECT_EQ(fitq_code_spec_by_name(""), nullptr);
    EXPECT_TRUE(fitq_is_legacy_v1_code("t4"));
    EXPECT_FALSE(fitq_is_legacy_v1_code("fq4"));
    EXPECT_TRUE(fitq_is_retired_kind("nvfp4"));
    EXPECT_TRUE(fitq_is_retired_kind("plain6"));
}

TEST(Fitq2Spec, PadBitsAndShortRings) {
    // Planted pad-bit & V16 width faults (matching check_spec_20.py)
    {
        uint32_t b[4] = {};
        EXPECT_NE(fitq_check_pad_bits(*fitq_code_spec_by_name("fq0p5"), b, 32), 0);
        EXPECT_NE(fitq_check_pad_bits(*fitq_code_spec_by_name("fq0p5"), b, 96), 0);
        EXPECT_EQ(fitq_check_pad_bits(*fitq_code_spec_by_name("fq0p5"), b, 64), 0);
    }
    {
        uint32_t b[8] = {};
        b[7] = 1u; // non-zero coarse pad bit for fq2p5 96-val ring
        EXPECT_NE(fitq_check_pad_bits(*fitq_code_spec_by_name("fq2p5"), b, 96), 0);
    }
    {
        uint32_t b[8] = {};
        b[5] = 1u; // non-zero coarse pad bit for fq1p75 96-val ring
        EXPECT_NE(fitq_check_pad_bits(*fitq_code_spec_by_name("fq1p75"), b, 96), 0);
    }
    {
        uint32_t b[24] = {};
        EXPECT_NE(fitq_check_pad_bits(*fitq_code_spec_by_name("fq5"), b, 112), 0);
    }
    // Fine pad bits for f_bits==1 (n_steps%8==4 -> ring_vals=112? No, 16+32=48? ring_vals=144? Multiple of 32: 16 steps = 64 -> 16%8==0; 12 steps = 48 not %32; 20 steps = 80? 80%32!=0; 28 steps=112. Wait: n_steps%8==4 with V=4 -> n_steps=4,12,20,28,36,44,52,60 -> ring_vals = 16,48,80,112,144,176,208,240; none is %32 unless ring_vals%32==0! Still verify short rings from check_spec_20.py)
    struct SR { const char* name; int rvals; };
    const SR shorts[] = {{"fq0p5", 64}, {"fq0p75", 192}, {"fq1", 160}, {"fq5p5", 128}};
    for (const auto& sr : shorts) {
        const FitqCodeSpec* spec = fitq_code_spec_by_name(sr.name);
        ASSERT_NE(spec, nullptr);
        auto w = deterministic_words(*spec, sr.rvals);
        EXPECT_EQ(fitq_check_pad_bits(*spec, w.data(), sr.rvals), 0) << sr.name;
        std::vector<uint8_t> q(static_cast<size_t>(sr.rvals));
        fitq_decode_ring(*spec, w.data(), sr.rvals, q.data());
        // Verify signed-i8 factored-centre dot equivalence
        int64_t dot_u = 0, dot_s = 0, sum_a = 0;
        for (int i = 0; i < sr.rvals; ++i) {
            int8_t av = static_cast<int8_t>((i * 7 - 31) % 61);
            if (av == 0) av = 1;
            sum_a += av;
            dot_u += static_cast<int64_t>(q[static_cast<size_t>(i)]) * av;
            int8_t qs8 = spec->xor_s8 ? static_cast<int8_t>(q[static_cast<size_t>(i)] ^ 0x80u)
                                      : static_cast<int8_t>(q[static_cast<size_t>(i)]);
            dot_s += static_cast<int64_t>(qs8) * av;
        }
        double exact_u = static_cast<double>(dot_u) - static_cast<double>(spec->centre) * static_cast<double>(sum_a);
        double exact_s = static_cast<double>(dot_s) - static_cast<double>(spec->centre_s8) * static_cast<double>(sum_a);
        EXPECT_NEAR(exact_u, exact_s, 1e-9) << sr.name;
    }
}

TEST(Fitq2Spec, SignedI8EquivalenceAll15Codes) {
    for (int ci = 0; ci < 15; ++ci) {
        const FitqCodeSpec* spec = fitq_code_spec(static_cast<FitqCode>(ci));
        ASSERT_NE(spec, nullptr);
        auto w = deterministic_words(*spec, 256);
        EXPECT_EQ(fitq_check_pad_bits(*spec, w.data(), 256), 0);
        uint8_t q[256];
        fitq_decode_tile(*spec, w.data(), q);

        int64_t dot_u = 0, dot_s = 0, sum_a = 0;
        for (int i = 0; i < 256; ++i) {
            int8_t av = static_cast<int8_t>((i * 7 - 31) % 61);
            if (av == 0) av = 1;
            sum_a += av;
            dot_u += static_cast<int64_t>(q[i]) * av;
            int8_t qs8 = spec->xor_s8 ? static_cast<int8_t>(q[i] ^ 0x80u)
                                      : static_cast<int8_t>(q[i]);
            dot_s += static_cast<int64_t>(qs8) * av;
        }
        double exact_u = static_cast<double>(dot_u) - static_cast<double>(spec->centre) * static_cast<double>(sum_a);
        double exact_s = static_cast<double>(dot_s) - static_cast<double>(spec->centre_s8) * static_cast<double>(sum_a);
        EXPECT_NEAR(exact_u, exact_s, 1e-9) << spec->name;
    }
}

TEST(Fitq2Spec, Block128A8TiesToEvenAndZeroFloor) {
    float x[256] = {};
    x[0] = 127.0f;
    x[1] = 0.5f;   // ties to even -> 0
    x[2] = 1.5f;   // ties to even -> 2
    x[3] = 2.5f;   // ties to even -> 2
    x[4] = -0.5f;  // ties to even -> 0
    x[5] = -1.5f;  // ties to even -> -2
    x[6] = -2.5f;  // ties to even -> -2
    x[7] = -127.0f;
    // Block 1 [128..255] all zeros -> 1e-8f floor
    int8_t a[256] = {};
    float sc[2] = {};
    int32_t bsum[2] = {};
    fitq_quantize_a8_block(x, 256, 128, a, sc, bsum);

    EXPECT_EQ(a[0], 127);
    EXPECT_EQ(a[1], 0);
    EXPECT_EQ(a[2], 2);
    EXPECT_EQ(a[3], 2);
    EXPECT_EQ(a[4], 0);
    EXPECT_EQ(a[5], -2);
    EXPECT_EQ(a[6], -2);
    EXPECT_EQ(a[7], -127);
    EXPECT_EQ(f32_bits(sc[0]), f32_bits(1.0f));
    EXPECT_EQ(f32_bits(sc[1]), f32_bits(1e-8f / 127.0f));
    EXPECT_EQ(bsum[0], 0);
    EXPECT_EQ(bsum[1], 0);
}

TEST(Fitq2Spec, NormativeWeightsSha256V2Vector) {
    // Exact vector from FORMAT.md §1.2
    Json tsha(Json::Object{});
    tsha["L0.in.q"] = std::string(64, '1');
    tsha["model.layers.0.self_attn.q_proj.weight"] = std::string(64, '2');

    Json tens(Json::Object{});
    {
        Json s(Json::Object{});
        s["block"] = 16;
        s["kind"] = "signs";
        s["layer"] = 0;
        s["n"] = 16;
        s["parts"] = Json(Json::Object{{"bits", "L0.in.q.signs"}});
        s["role"] = "signs";
        s["shape"] = Json(Json::Array{Json(16)});
        s["shard"] = 0;
        tens["L0.in.q"] = std::move(s);
    }
    {
        Json p(Json::Object{});
        p["code"] = "fq0p5";
        p["effort"] = "1x";
        p["kind"] = "packed";
        p["layer"] = 0;
        p["parts"] = Json(Json::Object{
            {"s_row", "model.layers.0.self_attn.q_proj.weight.s_row"},
            {"streams", "model.layers.0.self_attn.q_proj.weight.streams"},
        });
        p["role"] = "attn";
        p["rot_in"] = 16;
        p["rot_out"] = 1;
        p["shape"] = Json(Json::Array{Json(16), Json(16)});
        p["sign_in"] = "L0.in.q";
        p["tile_order"] = "input_major";
        p["unit"] = static_cast<double>(bits_f32(0x3F40BFF2u));
        p["shard"] = 1;
        tens["model.layers.0.self_attn.q_proj.weight"] = std::move(p);
    }

    std::string got = fitq_logical_weights_sha256_v2(tsha, tens);
    EXPECT_EQ(got, "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57");
}

TEST(Fitq2Container, SyntheticSingleShardRoundTripAndRefusals) {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / ("amperegen_fitq2_test_" + std::to_string(std::rand()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Non-square 32x16 packed fq0p5 matrix (K/16=1, N/16=2, W=4 -> input_major [1, 2, 4])
    const FitqCodeSpec* spec = fitq_code_spec_by_name("fq0p5");
    ASSERT_NE(spec, nullptr);
    auto w0 = deterministic_words(*spec, 256);
    auto w1 = w0;
    for (auto& x : w1) x ^= 0xA5A55A5Au;
    std::vector<uint8_t> streams_bytes(8 * 4);
    std::memcpy(streams_bytes.data(), w0.data(), 16);
    std::memcpy(streams_bytes.data() + 16, w1.data(), 16);

    std::vector<float> srow_vals(32);
    for (int i = 0; i < 32; ++i) srow_vals[static_cast<size_t>(i)] = 0.05f + 0.005f * i;
    std::vector<uint8_t> srow_bytes(32 * 4);
    std::memcpy(srow_bytes.data(), srow_vals.data(), srow_bytes.size());

    uint32_t sig_word = 0x00005A5Au; // 16-bit sign pattern
    std::vector<uint8_t> sig_bytes(4);
    std::memcpy(sig_bytes.data(), &sig_word, 4);

    std::vector<MiniStTensor> st_tensors = {
        {"L0.in.k.signs", "U32", {1}, sig_bytes},
        {"model.layers.0.k.weight.streams", "U32", {1, 2, 4}, streams_bytes},
        {"model.layers.0.k.weight.s_row", "F32", {32}, srow_bytes},
    };
    uint64_t data_off = 0, file_sz = 0;
    std::string shard_sha;
    write_aligned_safetensors((tmp / "model.safetensors").string(), st_tensors, data_off, file_sz, shard_sha);

    // Build manifest
    Json tsha(Json::Object{});
    tsha["L0.in.k"] = Sha256::hash_hex(sig_bytes.data(), sig_bytes.size());
    {
        // sorted part names: s_row, streams
        Sha256 h;
        h.update(srow_bytes.data(), srow_bytes.size());
        h.update(streams_bytes.data(), streams_bytes.size());
        tsha["model.layers.0.k.weight"] = h.final_hex();
    }

    Json tens(Json::Object{});
    {
        Json s(Json::Object{});
        s["block"] = 16;
        s["kind"] = "signs";
        s["layer"] = 0;
        s["n"] = 16;
        s["parts"] = Json(Json::Object{{"bits", "L0.in.k.signs"}});
        s["role"] = "signs";
        s["shape"] = Json(Json::Array{Json(16)});
        s["shard"] = 0;
        tens["L0.in.k"] = std::move(s);
    }
    {
        Json p(Json::Object{});
        p["code"] = "fq0p5";
        p["effort"] = "1x";
        p["kind"] = "packed";
        p["layer"] = 0;
        p["parts"] = Json(Json::Object{
            {"s_row", "model.layers.0.k.weight.s_row"},
            {"streams", "model.layers.0.k.weight.streams"},
        });
        p["role"] = "attn";
        p["rot_in"] = 16;
        p["rot_out"] = 1;
        p["shape"] = Json(Json::Array{Json(32), Json(16)});
        p["sign_in"] = "L0.in.k";
        p["tile_order"] = "input_major";
        p["unit"] = static_cast<double>(bits_f32(spec->default_unit_u32));
        p["shard"] = 0;
        tens["model.layers.0.k.weight"] = std::move(p);
    }

    std::string wsha = fitq_logical_weights_sha256_v2(tsha, tens);

    Json meta(Json::Object{});
    meta["a8_block_size"] = 128;
    meta["names"] = Json(Json::Object{
        {"embedding", "embed"}, {"experts", "experts"}, {"head", "lm_head"}, {"layers", "model.layers."}
    });
    meta["partial"] = nullptr;
    meta["shards"] = Json(Json::Array{Json(Json::Object{
        {"bytes", (int64_t)file_sz},
        {"data_offset", (int64_t)data_off},
        {"file", "model.safetensors"},
        {"sha256", shard_sha},
    })});
    meta["signature"] = std::string(64, '0');
    meta["snapshot"] = "2.0";
    meta["tensor_sha256"] = tsha;
    meta["weights_sha256"] = wsha;

    Json root(Json::Object{});
    root["format"] = "FITQ";
    root["meta"] = meta;
    root["tensors"] = tens;
    root["tile_order"] = "input_major";
    root["version"] = 2;

    std::string zero_sig_json = fitq_canonical_json(root);
    std::string sig = Sha256::hash_hex(zero_sig_json.data(), zero_sig_json.size());
    root["meta"]["signature"] = sig;
    std::string final_json = fitq_canonical_json(root);
    {
        std::ofstream ofs(tmp / "fitq_manifest.json", std::ios::binary);
        ofs.write(final_json.data(), static_cast<std::streamsize>(final_json.size()));
    }

    // Open with full SHA-256 verification and decode!
    {
        FitqFile ff;
        ASSERT_NO_THROW(ff.open(tmp.string(), /*verify_sha256=*/true));
        EXPECT_EQ(ff.version(), 2);
        EXPECT_EQ(ff.a8_block_size(), 128);
        EXPECT_EQ(ff.weights_sha256(), wsha);
        auto decoded = ff.decode_tensor_f32("model.layers.0.k.weight");
        EXPECT_EQ(decoded.size(), 32u * 16u);
        for (float v : decoded) EXPECT_TRUE(std::isfinite(v));
    }

    // Planted 1-bit manifest corruption must be refused loudly
    {
        std::string bad = final_json;
        auto pos = bad.find("\"fq0p5\"");
        ASSERT_NE(pos, std::string::npos);
        // Flip a char in snapshot (breaks signature)
        auto spos = bad.find("\"2.0\"");
        ASSERT_NE(spos, std::string::npos);
        bad[spos + 1] = '3';
        std::ofstream ofs(tmp / "fitq_manifest.json", std::ios::binary);
        ofs.write(bad.data(), static_cast<std::streamsize>(bad.size()));
    }
    {
        FitqFile ff_bad;
        EXPECT_THROW(ff_bad.open(tmp.string(), false), std::runtime_error);
    }

    fs::remove_all(tmp);
}

// Optional conformance check against Morrowmake's official vectors_v2 directory (when FITQ2_VECTORS_DIR is set).
TEST(Fitq2Container, OfficialVectorsV2IfPresent) {
    const char* env = std::getenv("FITQ2_VECTORS_DIR");
    if (!env || env[0] == '\0') {
        GTEST_SKIP() << "Set FITQ2_VECTORS_DIR=/path/to/fitq/vectors_v2 to run official vectors_v2 check";
    }
    namespace fs = std::filesystem;
    fs::path vdir(env);
    ASSERT_TRUE(fs::is_directory(vdir / "single"));
    ASSERT_TRUE(fs::is_directory(vdir / "sharded"));

    FitqFile f_single, f_sharded;
    ASSERT_NO_THROW(f_single.open((vdir / "single").string(), /*verify_sha256=*/true));
    ASSERT_NO_THROW(f_sharded.open((vdir / "sharded").string(), /*verify_sha256=*/true));
    EXPECT_EQ(f_single.weights_sha256(), f_sharded.weights_sha256());
    ASSERT_NO_THROW(f_sharded.verify_all_source_files());

    // Every single tensor in single/ and sharded/ must decode bit-for-bit identically!
    EXPECT_EQ(f_single.records().size(), f_sharded.records().size());
    for (const auto& kv : f_single.records()) {
        auto a = f_single.decode_tensor_f32(kv.first);
        auto b = f_sharded.decode_tensor_f32(kv.first);
        ASSERT_EQ(a.size(), b.size()) << kv.first;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::isnan(a[i]) && std::isnan(b[i])) continue;
            EXPECT_EQ(f32_bits(a[i]), f32_bits(b[i])) << kv.first << "[" << i << "]";
        }
    }

    // Also verify against EXPECTED.json sha256 digests and bit-exact orig_f32_sha256!
    std::ifstream efs(vdir / "EXPECTED.json");
    ASSERT_TRUE(efs.good());
    std::string estr((std::istreambuf_iterator<char>(efs)), std::istreambuf_iterator<char>());
    Json exp = Json::parse(estr);
    if (exp.contains("files") && exp.at("files").contains("single")) {
        const auto& es = exp.at("files").at("single");
        EXPECT_EQ(f_single.weights_sha256(), es.at("weights_sha256").as_string());
        int checked = 0;
        for (const auto& kv : es.at("tensors").as_object()) {
            const auto& tobj = kv.second;
            std::string want;
            if (tobj.contains("orig_f32_sha256")) want = tobj.at("orig_f32_sha256").as_string();
            else if (tobj.contains("f32_sha256")) want = tobj.at("f32_sha256").as_string();
            else continue;
            auto w = f_single.decode_tensor_f32(kv.first);
            EXPECT_EQ(Sha256::hash_hex(w.data(), w.size() * sizeof(float)), want) << kv.first;
            ++checked;
        }
        EXPECT_GE(checked, 18);
    }

    // Also verify e2e_256x512 checkpoint opens with full sha256 verification and decodes all 15 codes!
    if (fs::is_directory(vdir / "e2e_256x512")) {
        FitqFile f_e2e;
        ASSERT_NO_THROW(f_e2e.open((vdir / "e2e_256x512").string(), /*verify_sha256=*/true));
        EXPECT_EQ(f_e2e.a8_block_size(), 128);
        for (const auto& kv : f_e2e.records()) {
            auto w = f_e2e.decode_tensor_f32(kv.first);
            EXPECT_GT(w.size(), 0u) << kv.first;
        }
    }
}

} // namespace
} // namespace amperegen
