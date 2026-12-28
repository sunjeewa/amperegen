#include "loader/nemochonk_loader.hpp"
#include "kernels/nemochonk_kernels.cuh"
#include "loader/safetensors.hpp"
#include "server/json_lite.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace amperegen {

namespace {

inline size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

bool read_file_str(const std::string& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return sz == 0 || static_cast<bool>(ifs.read(out.data(), sz));
}

float bf16_u16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_u16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

void read_tensor_as_f32(const SafetensorsShards& shards, const std::string& name, std::vector<float>& dst) {
    const auto& ti = shards.info(name);
    const uint8_t* ptr = shards.data_ptr(name);
    size_t n = static_cast<size_t>(ti.numel());
    dst.resize(n);
    if (ti.dtype == DType::FP32) {
        std::memcpy(dst.data(), ptr, n * sizeof(float));
    } else if (ti.dtype == DType::BF16) {
        const uint16_t* u = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_u16_to_f32(u[i]);
    } else {
        throw std::runtime_error("nemochonk_loader: expected FP32/BF16 for " + name + ", got " + ti.dtype_str);
    }
}

void read_tensor_as_bf16(const SafetensorsShards& shards, const std::string& name, std::vector<uint16_t>& dst) {
    const auto& ti = shards.info(name);
    const uint8_t* ptr = shards.data_ptr(name);
    size_t n = static_cast<size_t>(ti.numel());
    dst.resize(n);
    if (ti.dtype == DType::BF16) {
        std::memcpy(dst.data(), ptr, n * sizeof(uint16_t));
    } else if (ti.dtype == DType::FP32) {
        const float* f = reinterpret_cast<const float*>(ptr);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_u16(f[i]);
    } else {
        throw std::runtime_error("nemochonk_loader: expected BF16/FP32 for " + name + ", got " + ti.dtype_str);
    }
}

void upload_bf16(const SafetensorsShards& shards, const std::string& name,
                 __nv_bfloat16* dst, size_t expected_elems, cudaStream_t stream) {
    const auto& ti = shards.info(name);
    if (static_cast<size_t>(ti.numel()) != expected_elems) {
        throw std::runtime_error("nemochonk_loader: shape mismatch for " + name +
                                 " (got " + std::to_string(ti.numel()) + ", expected " + std::to_string(expected_elems) + ")");
    }
    if (ti.dtype == DType::BF16) {
        CUDA_CHECK(cudaMemcpyAsync(dst, shards.data_ptr(name), expected_elems * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream));
    } else {
        std::vector<uint16_t> tmp;
        read_tensor_as_bf16(shards, name, tmp);
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), expected_elems * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void upload_f32(const SafetensorsShards& shards, const std::string& name,
                float* dst, size_t expected_elems, cudaStream_t stream) {
    const auto& ti = shards.info(name);
    if (static_cast<size_t>(ti.numel()) != expected_elems) {
        throw std::runtime_error("nemochonk_loader: shape mismatch for " + name +
                                 " (got " + std::to_string(ti.numel()) + ", expected " + std::to_string(expected_elems) + ")");
    }
    if (ti.dtype == DType::FP32) {
        CUDA_CHECK(cudaMemcpyAsync(dst, shards.data_ptr(name), expected_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    } else {
        std::vector<float> tmp;
        read_tensor_as_f32(shards, name, tmp);
        CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), expected_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void upload_u8(const SafetensorsShards& shards, const std::string& name,
               uint8_t* dst, size_t expected_bytes, cudaStream_t stream) {
    const auto& ti = shards.info(name);
    if (ti.nbytes() != expected_bytes) {
        throw std::runtime_error("nemochonk_loader: byte mismatch for " + name +
                                 " (got " + std::to_string(ti.nbytes()) + ", expected " + std::to_string(expected_bytes) + ")");
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, shards.data_ptr(name), expected_bytes, cudaMemcpyHostToDevice, stream));
}

struct Mxfp8Stage {
    __nv_bfloat16* d_bf16 = nullptr;
    float* d_scale = nullptr;
    size_t cap_elems = 0;

    void init(size_t max_elems) {
        cap_elems = max_elems;
        CUDA_CHECK(cudaMalloc(&d_bf16, cap_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_scale, (cap_elems / 32) * sizeof(float)));
    }
    void destroy() {
        if (d_bf16) cudaFree(d_bf16);
        if (d_scale) cudaFree(d_scale);
        d_bf16 = nullptr;
        d_scale = nullptr;
        cap_elems = 0;
    }
};

// Upload a linear weight (optionally concatenating multiple [Ni, K] tensors along rows) into MXFP8 or BF16.
void upload_linear_group(
    const SafetensorsShards& shards,
    const std::vector<std::string>& weight_names,
    const std::vector<int>& row_counts,
    int K,
    NemoChonkLinearWeight& w,
    Mxfp8Stage& stage,
    cudaStream_t stream
) {
    int total_rows = 0;
    for (int r : row_counts) total_rows += r;
    if (w.rows != total_rows || w.cols != K) {
        throw std::runtime_error("nemochonk_loader: linear weight allocation mismatch");
    }

    int row_off = 0;
    for (size_t i = 0; i < weight_names.size(); ++i) {
        const std::string& wname = weight_names[i];
        int rn = row_counts[i];
        size_t elems = static_cast<size_t>(rn) * K;
        std::string sname = wname.substr(0, wname.size() - 6) + "qscale_weight"; // replace ".weight" -> ".qscale_weight"
        if (w.is_mxfp8) {
            if (!shards.has(sname)) {
                throw std::runtime_error("nemochonk_loader: missing qscale_weight for " + wname);
            }
            const auto& wi = shards.info(wname);
            const auto& si = shards.info(sname);
            const size_t n_blocks = elems / 32;
            if (static_cast<size_t>(wi.numel()) != elems) {
                throw std::runtime_error("nemochonk_loader: weight numel mismatch for " + wname);
            }
            if (static_cast<size_t>(si.numel()) != n_blocks) {
                throw std::runtime_error("nemochonk_loader: qscale_weight numel mismatch for " + sname +
                                         " (got " + std::to_string(si.numel()) + ", expected " + std::to_string(n_blocks) + ")");
            }
            __nv_fp8_e4m3* dst_fp8 = w.fp8 + static_cast<size_t>(row_off) * K;
            uint8_t* dst_sc = w.scale + static_cast<size_t>(row_off) * (K / 32);

            if (wi.dtype == DType::F8_E4M3) {
                // Pre-quantized FP8 E4M3 weights + UE8M0/FP32/BF16 block scales
                CUDA_CHECK(cudaMemcpyAsync(dst_fp8, shards.data_ptr(wname), elems, cudaMemcpyHostToDevice, stream));
                if (si.dtype == DType::U8) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_sc, shards.data_ptr(sname), n_blocks, cudaMemcpyHostToDevice, stream));
                } else {
                    std::vector<float> fsc;
                    read_tensor_as_f32(shards, sname, fsc);
                    std::vector<uint8_t> u8sc(n_blocks);
                    for (size_t b = 0; b < n_blocks; ++b) {
                        float v = fsc[b];
                        uint32_t bits = 0;
                        std::memcpy(&bits, &v, sizeof(bits));
                        u8sc[b] = (v > 0.0f) ? static_cast<uint8_t>((bits >> 23) & 0xFFu) : 0u;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(dst_sc, u8sc.data(), n_blocks, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            } else {
                // BF16 weights + FP32/BF16/U8 block scales -> on-load GPU MXFP8 quantization
                if (elems > stage.cap_elems) {
                    throw std::runtime_error("nemochonk_loader: Mxfp8Stage too small for " + wname);
                }
                upload_bf16(shards, wname, stage.d_bf16, elems, stream);
                if (si.dtype == DType::U8) {
                    const uint8_t* su = shards.data_ptr(sname);
                    std::vector<float> fsc(n_blocks);
                    for (size_t b = 0; b < n_blocks; ++b) {
                        uint32_t bits = static_cast<uint32_t>(su[b]) << 23;
                        float fv = 0.0f;
                        std::memcpy(&fv, &bits, sizeof(fv));
                        fsc[b] = fv;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(stage.d_scale, fsc.data(), n_blocks * sizeof(float),
                                               cudaMemcpyHostToDevice, stream));
                } else {
                    upload_f32(shards, sname, stage.d_scale, n_blocks, stream);
                }
                nemochonk_quantize_bf16_to_mxfp8_launch(
                    stage.d_bf16, stage.d_scale, dst_fp8, dst_sc, rn, K, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else {
            upload_bf16(shards, wname, w.bf16 + static_cast<size_t>(row_off) * K, elems, stream);
        }
        row_off += rn;
    }
}

void alloc_linear(GpuArena& arena, NemoChonkLinearWeight& w, int rows, int cols, bool use_mxfp8) {
    w.rows = rows;
    w.cols = cols;
    w.is_mxfp8 = use_mxfp8;
    if (use_mxfp8) {
        w.fp8 = arena.alloc_typed<__nv_fp8_e4m3>(static_cast<size_t>(rows) * cols);
        w.scale = arena.alloc_typed<uint8_t>(static_cast<size_t>(rows) * (cols / 32));
        w.bf16 = nullptr;
    } else {
        w.bf16 = arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(rows) * cols);
        w.fp8 = nullptr;
        w.scale = nullptr;
    }
}

size_t linear_bytes(int rows, int cols, bool use_mxfp8) {
    if (use_mxfp8) {
        return align_up(static_cast<size_t>(rows) * cols, 256) +
               align_up(static_cast<size_t>(rows) * (cols / 32), 256);
    }
    return align_up(static_cast<size_t>(rows) * cols * sizeof(__nv_bfloat16), 256);
}

void alloc_wide_conn(GpuArena& arena, NemoChonkWideConn& c) {
    c.read_logit = arena.alloc_typed<float>(NemoChonkConfig::WIDE_STREAMS);
    c.write_logit = arena.alloc_typed<float>(NemoChonkConfig::WIDE_STREAMS);
    c.retention_logit = arena.alloc_typed<float>(NemoChonkConfig::WIDE_STREAMS);
}

void upload_wide_conn(const SafetensorsShards& shards, const std::string& prefix,
                      NemoChonkWideConn& c, cudaStream_t stream) {
    upload_f32(shards, prefix + ".reader.read_logit", c.read_logit, NemoChonkConfig::WIDE_STREAMS, stream);
    upload_f32(shards, prefix + ".writer.write_logit", c.write_logit, NemoChonkConfig::WIDE_STREAMS, stream);
    upload_f32(shards, prefix + ".writer.discount.retention_logit", c.retention_logit, NemoChonkConfig::WIDE_STREAMS, stream);
}

} // namespace

NemoChonkProbeResult probe_nemochonk_checkpoint(const std::string& model_dir) {
    NemoChonkProbeResult res;
    namespace fs = std::filesystem;
    std::string sep = (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
    std::string params_path = model_dir + sep + "params.json";
    std::string params_str;
    if (!read_file_str(params_path, params_str)) {
        return res;
    }

    try {
        Json p = Json::parse(params_str);
        if (!p.is_object()) return res;
        if (!p.contains("hybrid_layer_pattern") || !p.contains("gdp") || !p.contains("dsa") || !p.contains("moe")) {
            return res;
        }
        res.is_nemochonk = true;
        int dim = static_cast<int>(p.at("dim").as_int(0));
        int n_layers = static_cast<int>(p.at("n_layers").as_int(0));
        int vocab = static_cast<int>(p.at("vocab_size").as_int(0));
        if (dim != NemoChonkConfig::HIDDEN_SIZE || n_layers != NemoChonkConfig::NUM_SUBLAYERS ||
            vocab != NemoChonkConfig::VOCAB_SIZE) {
            res.reason = "unsupported NemoChonk dimensions (dim=" + std::to_string(dim) +
                         ", n_layers=" + std::to_string(n_layers) + ", vocab=" + std::to_string(vocab) +
                         "; currently Nano-95B dim=3072, n_layers=72, vocab=262144 is supported)";
            return res;
        }
        res.has_mtp = p.contains("mtp") && p.at("mtp").is_object();
        res.has_vision = p.contains("vision_encoder") && p.at("vision_encoder").is_object();

        std::string idx_path = model_dir + sep + "consolidated.safetensors.index.json";
        if (!fs::exists(idx_path)) {
            res.reason = "missing consolidated.safetensors.index.json in " + model_dir;
            return res;
        }
        res.ok = true;
    } catch (const std::exception& e) {
        res.reason = std::string("params.json parse error: ") + e.what();
    }
    return res;
}

void load_nemochonk_weights(
    const std::string& model_dir,
    NemoChonkWeights& out,
    NemoChonkMtpWeights* mtp_out,
    cudaStream_t stream
) {
    std::string sep = (!model_dir.empty() && (model_dir.back() == '/' || model_dir.back() == '\\')) ? "" : "/";
    std::string params_str;
    if (!read_file_str(model_dir + sep + "params.json", params_str)) {
        throw std::runtime_error("nemochonk_loader: cannot read params.json");
    }
    Json params = Json::parse(params_str);
    std::string pattern = params.at("hybrid_layer_pattern").as_string();
    out.block_specs = parse_nemochonk_pattern(pattern);
    if (static_cast<int>(out.block_specs.size()) != NemoChonkConfig::NUM_BLOCKS) {
        throw std::runtime_error("nemochonk_loader: expected 40 blocks, got " + std::to_string(out.block_specs.size()));
    }

    SafetensorsShards shards;
    shards.open_dir(model_dir, "consolidated.safetensors.index.json");
    printf("[nemochonk] Opened %zu shards (%zu tensors)\n", shards.num_shards(), shards.num_tensors());
    fflush(stdout);

    auto has_qscale = [&](const std::string& wname) -> bool {
        return shards.has(wname.substr(0, wname.size() - 6) + "qscale_weight");
    };

    // Compute exact arena size for main trunk weights
    size_t main_bytes = 0;
    auto add_b = [&](size_t b) { main_bytes += align_up(b, 256); };
    add_b(static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // embed
    add_b(static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // lm_head
    add_b(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // final_norm
    add_b(NemoChonkConfig::WIDE_STREAMS * sizeof(float));        // readout_logit

    std::vector<bool> dsa_is_mxfp8(out.block_specs.size(), false);
    std::vector<bool> ffn_is_mxfp8(out.block_specs.size(), false);

    for (size_t bi = 0; bi < out.block_specs.size(); ++bi) {
        const auto& sp = out.block_specs[bi];
        std::string mp = "layers." + std::to_string(sp.mixer_sublayer_idx);
        add_b(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // attn_norm
        add_b(3 * 256); // attn_conn (3 small float[3])

        if (sp.mixer == NemoChonkMixerType::GDP) {
            add_b(static_cast<size_t>(NemoChonkConfig::GDP_QKV_GATE_DIM) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_b(static_cast<size_t>(NemoChonkConfig::GDP_DECAY_BETA_DIM) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_b(static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * NemoChonkConfig::GDP_CONV_K * sizeof(__nv_bfloat16));
            add_b(NemoChonkConfig::GDP_HEADS * sizeof(float));
            add_b(NemoChonkConfig::GDP_HEADS * sizeof(float));
            add_b(NemoChonkConfig::GDP_OUT_DIM * sizeof(__nv_bfloat16));
            add_b(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::GDP_OUT_DIM * sizeof(__nv_bfloat16));
        } else {
            bool mxfp8 = has_qscale(mp + ".attention.wq.weight");
            dsa_is_mxfp8[bi] = mxfp8;
            main_bytes += linear_bytes(NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::HIDDEN_SIZE, mxfp8);
            main_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DSA_Q_DIM, mxfp8);
            add_b(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 2); // idx_q_norm w/b
            main_bytes += linear_bytes(NemoChonkConfig::DSA_INDEX_Q_DIM, NemoChonkConfig::HIDDEN_SIZE,
                                       has_qscale(mp + ".attention.indexer.wq_b.weight"));
            add_b(static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS) *
                  NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_b(NemoChonkConfig::DSA_INDEX_HEAD_DIM * sizeof(__nv_bfloat16) * 2); // idx_k_norm w/b
        }

        if (sp.ffn != NemoChonkFfnType::None) {
            std::string fp = "layers." + std::to_string(sp.ffn_sublayer_idx);
            add_b(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // ffn_norm
            add_b(3 * 256); // ffn_conn
            if (sp.ffn == NemoChonkFfnType::Dense) {
                bool mxfp8 = has_qscale(fp + ".ffn.ffn.w1.weight");
                ffn_is_mxfp8[bi] = mxfp8;
                main_bytes += linear_bytes(NemoChonkConfig::DENSE_INTER, NemoChonkConfig::HIDDEN_SIZE, mxfp8);
                main_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DENSE_INTER, mxfp8);
            } else {
                bool mxfp8 = has_qscale(fp + ".shared_experts.w1.weight");
                ffn_is_mxfp8[bi] = mxfp8;
                add_b(256); // shortcut_read_logit
                add_b(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16)); // shortcut_pre_norm
                add_b(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
                add_b(NemoChonkConfig::NUM_EXPERTS * sizeof(float));
                add_b(static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
                add_b(NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16));
                add_b(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16));
                main_bytes += linear_bytes(NemoChonkConfig::SHARED_INTER, NemoChonkConfig::HIDDEN_SIZE, mxfp8);
                main_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::SHARED_INTER, mxfp8);
                add_b(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_PACKED_COLS);
                add_b(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_SCALE_COLS);
                add_b(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_PACKED_COLS);
                add_b(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_SCALE_COLS);
            }
        }
    }
    main_bytes += 64 * 1024 * 1024; // alignment padding margin

    printf("[nemochonk] Allocating %.2f GiB GPU weight arena (40 blocks: 32 GDP + 8 DSA, 28 MXFP4 MoE + 4 Dense)...\n",
           static_cast<double>(main_bytes) / (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);
    out.arena.init(main_bytes);
    out.main_weight_bytes = main_bytes;

    // Temporary staging buffer for on-load BF16 + qscale_weight -> MXFP8 conversion (largest tensor: 12288 * 3072 = 37.7M elems)
    Mxfp8Stage stage;
    stage.init(static_cast<size_t>(NemoChonkConfig::DENSE_INTER) * NemoChonkConfig::HIDDEN_SIZE);

    try {
        // Embeddings & readout
        out.embed_weight = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE);
        out.lm_head      = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE);
        out.final_norm   = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
        out.readout_logit = out.arena.alloc_typed<float>(NemoChonkConfig::WIDE_STREAMS);

        upload_bf16(shards, "tok_embeddings.weight", out.embed_weight,
                    static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE, stream);
        upload_bf16(shards, "output.weight", out.lm_head,
                    static_cast<size_t>(NemoChonkConfig::VOCAB_SIZE) * NemoChonkConfig::HIDDEN_SIZE, stream);
        upload_bf16(shards, "norm.weight", out.final_norm, NemoChonkConfig::HIDDEN_SIZE, stream);
        upload_f32(shards, "wide_residual_readout.read_logit", out.readout_logit, NemoChonkConfig::WIDE_STREAMS, stream);

        out.blocks.resize(out.block_specs.size());
        for (size_t bi = 0; bi < out.block_specs.size(); ++bi) {
            const auto& sp = out.block_specs[bi];
            auto& blk = out.blocks[bi];
            blk.spec = sp;

            std::string mp = "layers." + std::to_string(sp.mixer_sublayer_idx);
            blk.attn_norm = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            upload_bf16(shards, mp + ".attention_norm.weight", blk.attn_norm, NemoChonkConfig::HIDDEN_SIZE, stream);
            alloc_wide_conn(out.arena, blk.attn_conn);
            upload_wide_conn(shards, mp + ".attention_connection", blk.attn_conn, stream);

            if (sp.mixer == NemoChonkMixerType::GDP) {
                blk.gdp_wqkv_gate = out.arena.alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(NemoChonkConfig::GDP_QKV_GATE_DIM) * NemoChonkConfig::HIDDEN_SIZE);
                size_t off = 0;
                upload_bf16(shards, mp + ".attention.wq.weight", blk.gdp_wqkv_gate + off,
                            static_cast<size_t>(NemoChonkConfig::GDP_Q_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                off += static_cast<size_t>(NemoChonkConfig::GDP_Q_DIM) * NemoChonkConfig::HIDDEN_SIZE;
                upload_bf16(shards, mp + ".attention.wk.weight", blk.gdp_wqkv_gate + off,
                            static_cast<size_t>(NemoChonkConfig::GDP_K_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                off += static_cast<size_t>(NemoChonkConfig::GDP_K_DIM) * NemoChonkConfig::HIDDEN_SIZE;
                upload_bf16(shards, mp + ".attention.wv.weight", blk.gdp_wqkv_gate + off,
                            static_cast<size_t>(NemoChonkConfig::GDP_V_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                off += static_cast<size_t>(NemoChonkConfig::GDP_V_DIM) * NemoChonkConfig::HIDDEN_SIZE;
                upload_bf16(shards, mp + ".attention.wo_gate.weight", blk.gdp_wqkv_gate + off,
                            static_cast<size_t>(NemoChonkConfig::GDP_OUT_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);

                blk.gdp_w_decay_beta = out.arena.alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(NemoChonkConfig::GDP_DECAY_BETA_DIM) * NemoChonkConfig::HIDDEN_SIZE);
                upload_bf16(shards, mp + ".attention.w_decay.weight", blk.gdp_w_decay_beta,
                            static_cast<size_t>(NemoChonkConfig::GDP_DECAY_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                upload_bf16(shards, mp + ".attention.w_beta.weight",
                            blk.gdp_w_decay_beta + static_cast<size_t>(NemoChonkConfig::GDP_DECAY_DIM) * NemoChonkConfig::HIDDEN_SIZE,
                            static_cast<size_t>(NemoChonkConfig::GDP_BETA_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);

                blk.gdp_conv_w = out.arena.alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(NemoChonkConfig::GDP_CONV_DIM) * NemoChonkConfig::GDP_CONV_K);
                size_t coff = 0;
                upload_bf16(shards, mp + ".attention.q_conv1d.weight", blk.gdp_conv_w + coff,
                            static_cast<size_t>(NemoChonkConfig::GDP_Q_DIM) * NemoChonkConfig::GDP_CONV_K, stream);
                coff += static_cast<size_t>(NemoChonkConfig::GDP_Q_DIM) * NemoChonkConfig::GDP_CONV_K;
                upload_bf16(shards, mp + ".attention.k_conv1d.weight", blk.gdp_conv_w + coff,
                            static_cast<size_t>(NemoChonkConfig::GDP_K_DIM) * NemoChonkConfig::GDP_CONV_K, stream);
                coff += static_cast<size_t>(NemoChonkConfig::GDP_K_DIM) * NemoChonkConfig::GDP_CONV_K;
                upload_bf16(shards, mp + ".attention.v_conv1d.weight", blk.gdp_conv_w + coff,
                            static_cast<size_t>(NemoChonkConfig::GDP_V_DIM) * NemoChonkConfig::GDP_CONV_K, stream);

                blk.gdp_A_log = out.arena.alloc_typed<float>(NemoChonkConfig::GDP_HEADS);
                blk.gdp_dt_bias = out.arena.alloc_typed<float>(NemoChonkConfig::GDP_HEADS);
                blk.gdp_o_norm = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::GDP_OUT_DIM);
                blk.gdp_wo = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::GDP_OUT_DIM);
                upload_f32(shards, mp + ".attention.decay.A_log", blk.gdp_A_log, NemoChonkConfig::GDP_HEADS, stream);
                upload_f32(shards, mp + ".attention.decay.dt_bias", blk.gdp_dt_bias, NemoChonkConfig::GDP_HEADS, stream);
                upload_bf16(shards, mp + ".attention.o_norm.weight", blk.gdp_o_norm, NemoChonkConfig::GDP_OUT_DIM, stream);
                upload_bf16(shards, mp + ".attention.wo.weight", blk.gdp_wo,
                            static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::GDP_OUT_DIM, stream);
            } else {
                alloc_linear(out.arena, blk.dsa_wqkv, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::HIDDEN_SIZE, dsa_is_mxfp8[bi]);
                upload_linear_group(shards,
                                    {mp + ".attention.wq.weight", mp + ".attention.wk.weight", mp + ".attention.wv.weight"},
                                    {NemoChonkConfig::DSA_Q_DIM, NemoChonkConfig::DSA_KV_DIM, NemoChonkConfig::DSA_KV_DIM},
                                    NemoChonkConfig::HIDDEN_SIZE, blk.dsa_wqkv, stage, stream);
                alloc_linear(out.arena, blk.dsa_wo, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DSA_Q_DIM, dsa_is_mxfp8[bi]);
                upload_linear_group(shards, {mp + ".attention.wo.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                    NemoChonkConfig::DSA_Q_DIM, blk.dsa_wo, stage, stream);

                blk.idx_q_norm_w = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
                blk.idx_q_norm_b = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
                upload_bf16(shards, mp + ".attention.indexer.q_input_norm.weight", blk.idx_q_norm_w, NemoChonkConfig::HIDDEN_SIZE, stream);
                upload_bf16(shards, mp + ".attention.indexer.q_input_norm.bias", blk.idx_q_norm_b, NemoChonkConfig::HIDDEN_SIZE, stream);

                bool idx_mxfp8 = has_qscale(mp + ".attention.indexer.wq_b.weight");
                alloc_linear(out.arena, blk.idx_wq_b, NemoChonkConfig::DSA_INDEX_Q_DIM, NemoChonkConfig::HIDDEN_SIZE, idx_mxfp8);
                upload_linear_group(shards, {mp + ".attention.indexer.wq_b.weight"}, {NemoChonkConfig::DSA_INDEX_Q_DIM},
                                    NemoChonkConfig::HIDDEN_SIZE, blk.idx_wq_b, stage, stream);

                blk.idx_wk_wproj = out.arena.alloc_typed<__nv_bfloat16>(
                    static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS) * NemoChonkConfig::HIDDEN_SIZE);
                upload_bf16(shards, mp + ".attention.indexer.wk.weight", blk.idx_wk_wproj,
                            static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                upload_bf16(shards, mp + ".attention.indexer.weights_proj.weight",
                            blk.idx_wk_wproj + static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM) * NemoChonkConfig::HIDDEN_SIZE,
                            static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEADS) * NemoChonkConfig::HIDDEN_SIZE, stream);

                blk.idx_k_norm_w = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::DSA_INDEX_HEAD_DIM);
                blk.idx_k_norm_b = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::DSA_INDEX_HEAD_DIM);
                upload_bf16(shards, mp + ".attention.indexer.k_norm.weight", blk.idx_k_norm_w, NemoChonkConfig::DSA_INDEX_HEAD_DIM, stream);
                upload_bf16(shards, mp + ".attention.indexer.k_norm.bias", blk.idx_k_norm_b, NemoChonkConfig::DSA_INDEX_HEAD_DIM, stream);
            }

            if (sp.ffn != NemoChonkFfnType::None) {
                std::string fp = "layers." + std::to_string(sp.ffn_sublayer_idx);
                blk.ffn_norm = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
                upload_bf16(shards, fp + ".ffn_norm.weight", blk.ffn_norm, NemoChonkConfig::HIDDEN_SIZE, stream);
                alloc_wide_conn(out.arena, blk.ffn_conn);
                upload_wide_conn(shards, fp + ".ffn_connection", blk.ffn_conn, stream);

                if (sp.ffn == NemoChonkFfnType::Dense) {
                    alloc_linear(out.arena, blk.dense_w1, NemoChonkConfig::DENSE_INTER, NemoChonkConfig::HIDDEN_SIZE, ffn_is_mxfp8[bi]);
                    upload_linear_group(shards, {fp + ".ffn.ffn.w1.weight"}, {NemoChonkConfig::DENSE_INTER},
                                        NemoChonkConfig::HIDDEN_SIZE, blk.dense_w1, stage, stream);
                    alloc_linear(out.arena, blk.dense_w2, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DENSE_INTER, ffn_is_mxfp8[bi]);
                    upload_linear_group(shards, {fp + ".ffn.ffn.w2.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                        NemoChonkConfig::DENSE_INTER, blk.dense_w2, stage, stream);
                } else {
                    blk.shortcut_read_logit = out.arena.alloc_typed<float>(NemoChonkConfig::WIDE_STREAMS);
                    blk.shortcut_pre_norm = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
                    upload_f32(shards, fp + ".shortcut_moe_reader.read_logit", blk.shortcut_read_logit, NemoChonkConfig::WIDE_STREAMS, stream);
                    upload_bf16(shards, fp + ".shortcut_moe_pre_norm.weight", blk.shortcut_pre_norm, NemoChonkConfig::HIDDEN_SIZE, stream);

                    blk.gate_weight = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE);
                    blk.router_biases = out.arena.alloc_typed<float>(NemoChonkConfig::NUM_EXPERTS);
                    blk.latent_down_proj = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE);
                    blk.latent_norm = out.arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::LATENT_DIM);
                    blk.latent_up_proj = out.arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM);

                    upload_bf16(shards, fp + ".gate.weight", blk.gate_weight,
                                static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE, stream);
                    upload_f32(shards, fp + ".router_biases", blk.router_biases, NemoChonkConfig::NUM_EXPERTS, stream);
                    upload_bf16(shards, fp + ".routed_expert_down_proj.weight", blk.latent_down_proj,
                                static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
                    upload_bf16(shards, fp + ".routed_expert_norm.weight", blk.latent_norm, NemoChonkConfig::LATENT_DIM, stream);
                    upload_bf16(shards, fp + ".routed_expert_up_proj.weight", blk.latent_up_proj,
                                static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM, stream);

                    alloc_linear(out.arena, blk.shared_w1, NemoChonkConfig::SHARED_INTER, NemoChonkConfig::HIDDEN_SIZE, ffn_is_mxfp8[bi]);
                    upload_linear_group(shards, {fp + ".shared_experts.w1.weight"}, {NemoChonkConfig::SHARED_INTER},
                                        NemoChonkConfig::HIDDEN_SIZE, blk.shared_w1, stage, stream);
                    alloc_linear(out.arena, blk.shared_w2, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::SHARED_INTER, ffn_is_mxfp8[bi]);
                    upload_linear_group(shards, {fp + ".shared_experts.w2.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                        NemoChonkConfig::SHARED_INTER, blk.shared_w2, stage, stream);

                    constexpr size_t W1_E_BYTES = static_cast<size_t>(NemoChonkConfig::MOE_INTER) * NemoChonkConfig::MOE_W1_PACKED_COLS;
                    constexpr size_t W1_S_BYTES = static_cast<size_t>(NemoChonkConfig::MOE_INTER) * NemoChonkConfig::MOE_W1_SCALE_COLS;
                    constexpr size_t W2_E_BYTES = static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::MOE_W2_PACKED_COLS;
                    constexpr size_t W2_S_BYTES = static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::MOE_W2_SCALE_COLS;

                    blk.moe_w1_mxfp4 = out.arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W1_E_BYTES);
                    blk.moe_w1_scale = out.arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W1_S_BYTES);
                    blk.moe_w2_mxfp4 = out.arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W2_E_BYTES);
                    blk.moe_w2_scale = out.arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W2_S_BYTES);

                    for (int e = 0; e < NemoChonkConfig::NUM_EXPERTS; ++e) {
                        std::string ep = fp + ".experts." + std::to_string(e);
                        upload_u8(shards, ep + ".w1.weight",       blk.moe_w1_mxfp4 + static_cast<size_t>(e) * W1_E_BYTES, W1_E_BYTES, stream);
                        upload_u8(shards, ep + ".w1.weight_scale", blk.moe_w1_scale + static_cast<size_t>(e) * W1_S_BYTES, W1_S_BYTES, stream);
                        upload_u8(shards, ep + ".w2.weight",       blk.moe_w2_mxfp4 + static_cast<size_t>(e) * W2_E_BYTES, W2_E_BYTES, stream);
                        upload_u8(shards, ep + ".w2.weight_scale", blk.moe_w2_scale + static_cast<size_t>(e) * W2_S_BYTES, W2_S_BYTES, stream);
                    }
                }
            }
            if ((bi + 1) % 8 == 0 || bi + 1 == out.block_specs.size()) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                printf("[nemochonk] Loaded block %zu/%zu\n", bi + 1, out.block_specs.size());
                fflush(stdout);
            }
        }

        // Load optional built-in MTP drafter (`mtp_layers.0.*`, `mtp_linear`, `mtp_norm*`)
        if (mtp_out != nullptr && shards.has("mtp_linear.weight")) {
            bool mtp_lin_mxfp8 = has_qscale("mtp_linear.weight");
            bool mtp_attn_mxfp8 = has_qscale("mtp_layers.0.attention.wq.weight");
            bool mtp_sh_mxfp8 = has_qscale("mtp_layers.0.shared_experts.w1.weight");

            size_t mtp_bytes = 0;
            auto add_m = [&](size_t b) { mtp_bytes += align_up(b, 256); };
            add_m(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 3); // norm_e, norm_h, final_norm
            mtp_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::HIDDEN_SIZE * 2, mtp_lin_mxfp8);
            add_m(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 3); // attn_norm, ffn_norm, shortcut_pre_norm
            mtp_bytes += linear_bytes(NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::HIDDEN_SIZE, mtp_attn_mxfp8);
            mtp_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DSA_Q_DIM, mtp_attn_mxfp8);
            add_m(NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16) * 2);
            mtp_bytes += linear_bytes(NemoChonkConfig::DSA_INDEX_Q_DIM, NemoChonkConfig::HIDDEN_SIZE,
                                      has_qscale("mtp_layers.0.attention.indexer.wq_b.weight"));
            add_m(static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS) *
                  NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_m(NemoChonkConfig::DSA_INDEX_HEAD_DIM * sizeof(__nv_bfloat16) * 2);
            add_m(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_m(NemoChonkConfig::NUM_EXPERTS * sizeof(float));
            add_m(static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
            add_m(NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16));
            add_m(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM * sizeof(__nv_bfloat16));
            mtp_bytes += linear_bytes(NemoChonkConfig::SHARED_INTER, NemoChonkConfig::HIDDEN_SIZE, mtp_sh_mxfp8);
            mtp_bytes += linear_bytes(NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::SHARED_INTER, mtp_sh_mxfp8);
            add_m(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_PACKED_COLS);
            add_m(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::MOE_INTER * NemoChonkConfig::MOE_W1_SCALE_COLS);
            add_m(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_PACKED_COLS);
            add_m(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::LATENT_DIM * NemoChonkConfig::MOE_W2_SCALE_COLS);
            mtp_bytes += 16 * 1024 * 1024;

            printf("[nemochonk] Allocating %.2f GiB GPU MTP arena (1 DSA + 512E MXFP4 MoE layer)...\n",
                   static_cast<double>(mtp_bytes) / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
            mtp_out->arena.init(mtp_bytes);
            out.mtp_weight_bytes = mtp_bytes;

            mtp_out->norm_e = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            mtp_out->norm_h = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            mtp_out->final_norm = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            upload_bf16(shards, "mtp_norm_e.weight", mtp_out->norm_e, NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, "mtp_norm_h.weight", mtp_out->norm_h, NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, "mtp_norm.weight", mtp_out->final_norm, NemoChonkConfig::HIDDEN_SIZE, stream);

            alloc_linear(mtp_out->arena, mtp_out->mtp_linear, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::HIDDEN_SIZE * 2, mtp_lin_mxfp8);
            upload_linear_group(shards, {"mtp_linear.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                NemoChonkConfig::HIDDEN_SIZE * 2, mtp_out->mtp_linear, stage, stream);

            auto& b = mtp_out->block;
            b.spec.mixer = NemoChonkMixerType::DSA;
            b.spec.ffn = NemoChonkFfnType::MoE;
            const std::string p = "mtp_layers.0";

            b.attn_norm = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            b.ffn_norm = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            b.shortcut_pre_norm = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            upload_bf16(shards, p + ".attention_norm.weight", b.attn_norm, NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, p + ".ffn_norm.weight", b.ffn_norm, NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, p + ".shortcut_moe_pre_norm.weight", b.shortcut_pre_norm, NemoChonkConfig::HIDDEN_SIZE, stream);

            alloc_linear(mtp_out->arena, b.dsa_wqkv, NemoChonkConfig::DSA_QKV_DIM, NemoChonkConfig::HIDDEN_SIZE, mtp_attn_mxfp8);
            upload_linear_group(shards,
                                {p + ".attention.wq.weight", p + ".attention.wk.weight", p + ".attention.wv.weight"},
                                {NemoChonkConfig::DSA_Q_DIM, NemoChonkConfig::DSA_KV_DIM, NemoChonkConfig::DSA_KV_DIM},
                                NemoChonkConfig::HIDDEN_SIZE, b.dsa_wqkv, stage, stream);
            alloc_linear(mtp_out->arena, b.dsa_wo, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::DSA_Q_DIM, mtp_attn_mxfp8);
            upload_linear_group(shards, {p + ".attention.wo.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                NemoChonkConfig::DSA_Q_DIM, b.dsa_wo, stage, stream);

            b.idx_q_norm_w = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            b.idx_q_norm_b = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::HIDDEN_SIZE);
            upload_bf16(shards, p + ".attention.indexer.q_input_norm.weight", b.idx_q_norm_w, NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, p + ".attention.indexer.q_input_norm.bias", b.idx_q_norm_b, NemoChonkConfig::HIDDEN_SIZE, stream);
            bool idx_mxfp8 = has_qscale(p + ".attention.indexer.wq_b.weight");
            alloc_linear(mtp_out->arena, b.idx_wq_b, NemoChonkConfig::DSA_INDEX_Q_DIM, NemoChonkConfig::HIDDEN_SIZE, idx_mxfp8);
            upload_linear_group(shards, {p + ".attention.indexer.wq_b.weight"}, {NemoChonkConfig::DSA_INDEX_Q_DIM},
                                NemoChonkConfig::HIDDEN_SIZE, b.idx_wq_b, stage, stream);
            b.idx_wk_wproj = mtp_out->arena.alloc_typed<__nv_bfloat16>(
                static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS) * NemoChonkConfig::HIDDEN_SIZE);
            upload_bf16(shards, p + ".attention.indexer.wk.weight", b.idx_wk_wproj,
                        static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, p + ".attention.indexer.weights_proj.weight",
                        b.idx_wk_wproj + static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEAD_DIM) * NemoChonkConfig::HIDDEN_SIZE,
                        static_cast<size_t>(NemoChonkConfig::DSA_INDEX_HEADS) * NemoChonkConfig::HIDDEN_SIZE, stream);
            b.idx_k_norm_w = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::DSA_INDEX_HEAD_DIM);
            b.idx_k_norm_b = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::DSA_INDEX_HEAD_DIM);
            upload_bf16(shards, p + ".attention.indexer.k_norm.weight", b.idx_k_norm_w, NemoChonkConfig::DSA_INDEX_HEAD_DIM, stream);
            upload_bf16(shards, p + ".attention.indexer.k_norm.bias", b.idx_k_norm_b, NemoChonkConfig::DSA_INDEX_HEAD_DIM, stream);

            b.gate_weight = mtp_out->arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE);
            b.router_biases = mtp_out->arena.alloc_typed<float>(NemoChonkConfig::NUM_EXPERTS);
            b.latent_down_proj = mtp_out->arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE);
            b.latent_norm = mtp_out->arena.alloc_typed<__nv_bfloat16>(NemoChonkConfig::LATENT_DIM);
            b.latent_up_proj = mtp_out->arena.alloc_typed<__nv_bfloat16>(static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM);
            upload_bf16(shards, p + ".gate.weight", b.gate_weight,
                        static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_f32(shards, p + ".router_biases", b.router_biases, NemoChonkConfig::NUM_EXPERTS, stream);
            upload_bf16(shards, p + ".routed_expert_down_proj.weight", b.latent_down_proj,
                        static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::HIDDEN_SIZE, stream);
            upload_bf16(shards, p + ".routed_expert_norm.weight", b.latent_norm, NemoChonkConfig::LATENT_DIM, stream);
            upload_bf16(shards, p + ".routed_expert_up_proj.weight", b.latent_up_proj,
                        static_cast<size_t>(NemoChonkConfig::HIDDEN_SIZE) * NemoChonkConfig::LATENT_DIM, stream);

            alloc_linear(mtp_out->arena, b.shared_w1, NemoChonkConfig::SHARED_INTER, NemoChonkConfig::HIDDEN_SIZE, mtp_sh_mxfp8);
            upload_linear_group(shards, {p + ".shared_experts.w1.weight"}, {NemoChonkConfig::SHARED_INTER},
                                NemoChonkConfig::HIDDEN_SIZE, b.shared_w1, stage, stream);
            alloc_linear(mtp_out->arena, b.shared_w2, NemoChonkConfig::HIDDEN_SIZE, NemoChonkConfig::SHARED_INTER, mtp_sh_mxfp8);
            upload_linear_group(shards, {p + ".shared_experts.w2.weight"}, {NemoChonkConfig::HIDDEN_SIZE},
                                NemoChonkConfig::SHARED_INTER, b.shared_w2, stage, stream);

            constexpr size_t W1_E_BYTES = static_cast<size_t>(NemoChonkConfig::MOE_INTER) * NemoChonkConfig::MOE_W1_PACKED_COLS;
            constexpr size_t W1_S_BYTES = static_cast<size_t>(NemoChonkConfig::MOE_INTER) * NemoChonkConfig::MOE_W1_SCALE_COLS;
            constexpr size_t W2_E_BYTES = static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::MOE_W2_PACKED_COLS;
            constexpr size_t W2_S_BYTES = static_cast<size_t>(NemoChonkConfig::LATENT_DIM) * NemoChonkConfig::MOE_W2_SCALE_COLS;

            b.moe_w1_mxfp4 = mtp_out->arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W1_E_BYTES);
            b.moe_w1_scale = mtp_out->arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W1_S_BYTES);
            b.moe_w2_mxfp4 = mtp_out->arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W2_E_BYTES);
            b.moe_w2_scale = mtp_out->arena.alloc_typed<uint8_t>(static_cast<size_t>(NemoChonkConfig::NUM_EXPERTS) * W2_S_BYTES);

            for (int e = 0; e < NemoChonkConfig::NUM_EXPERTS; ++e) {
                std::string ep = p + ".experts." + std::to_string(e);
                upload_u8(shards, ep + ".w1.weight",       b.moe_w1_mxfp4 + static_cast<size_t>(e) * W1_E_BYTES, W1_E_BYTES, stream);
                upload_u8(shards, ep + ".w1.weight_scale", b.moe_w1_scale + static_cast<size_t>(e) * W1_S_BYTES, W1_S_BYTES, stream);
                upload_u8(shards, ep + ".w2.weight",       b.moe_w2_mxfp4 + static_cast<size_t>(e) * W2_E_BYTES, W2_E_BYTES, stream);
                upload_u8(shards, ep + ".w2.weight_scale", b.moe_w2_scale + static_cast<size_t>(e) * W2_S_BYTES, W2_S_BYTES, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            mtp_out->loaded = true;
            printf("[nemochonk] Loaded built-in MTP drafter successfully\n");
            fflush(stdout);
        }
    } catch (...) {
        stage.destroy();
        throw;
    }

    stage.destroy();
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace amperegen
