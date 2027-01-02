// Fast synthetic GPU kernel & weight-plugin GoogleTest suite (no model checkpoint files required).
// Labeled "gpu" in CTest; gracefully skips if no supported sm_80+ CUDA GPU is available.

#include "kernels/bf16_gemm.cuh"
#include "kernels/fitq_kernels.cuh"
#include "kernels/kernels.cuh"
#include "kernels/muse_glimmer_kernels.cuh"
#include "kernels/muse_glimmer_vision.cuh"
#include "kernels/nemochonk_kernels.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "kernels/qwen4_vision.cuh"
#include "loader/fitq.hpp"
#include "loader/nvfp4_dequant.hpp"
#include "runtime/cuda_utils.cuh"
#include "weights/weight_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ostream>
#include <string>
#include <vector>

namespace amperegen {
namespace {

bool has_supported_gpu(std::string* reason = nullptr) {
    std::string err;
    auto gpus = enumerate_gpus(/*query_free_vram=*/false, &err);
    if (!err.empty()) {
        if (reason) *reason = "CUDA query error: " + err;
        return false;
    }
    if (gpus.empty()) {
        if (reason) *reason = "No CUDA GPU detected";
        return false;
    }
    if (!gpus[0].supported) {
        if (reason) {
            *reason = "GPU 0 (" + gpus[0].name + ", sm_" +
                      std::to_string(gpus[0].cc_major) + std::to_string(gpus[0].cc_minor) +
                      ") is below required sm_80";
        }
        return false;
    }
    return true;
}

TEST(GpuDiscoveryTest, EnumerateGpusReportsSupportedDevice) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    std::string err;
    auto gpus = enumerate_gpus(/*query_free_vram=*/true, &err);
    ASSERT_TRUE(err.empty()) << err;
    ASSERT_FALSE(gpus.empty());

    const auto& g = gpus[0];
    EXPECT_EQ(g.index, 0);
    EXPECT_FALSE(g.name.empty());
    EXPECT_GE(g.cc_major, 8);
    EXPECT_TRUE(g.supported);
    EXPECT_GT(g.sm_count, 0);
    EXPECT_GT(g.total_vram_bytes, 0u);
    EXPECT_EQ(g.uuid.rfind("GPU-", 0), 0u) << "Unexpected UUID: " << g.uuid;
}

TEST(GpuDiscoveryTest, GpuArenaAlignmentResetAndOom) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    GpuArena arena;
    constexpr size_t kCap = 1024 * 1024;
    arena.init(kCap);
    ASSERT_NE(arena.base(), nullptr);
    EXPECT_EQ(arena.capacity(), kCap);
    EXPECT_EQ(arena.used(), 0u);

    void* p0 = arena.alloc(16, 256);
    void* p1 = arena.alloc(300, 256);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p0) % 256u, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p1) % 256u, 0u);
    EXPECT_GT(arena.used(), 300u);

    EXPECT_THROW(arena.alloc(kCap), std::runtime_error);

    arena.reset();
    EXPECT_EQ(arena.used(), 0u);
    EXPECT_EQ(arena.alloc(64, 256), p0);
    arena.release();
    EXPECT_EQ(arena.base(), nullptr);
}

TEST(WeightBackendPluginTest, RegistryExposesCompiledPlugins) {
    const auto& plugins = WeightRegistry::all();
    ASSERT_FALSE(plugins.empty());
    EXPECT_FALSE(WeightRegistry::compiled_ids_string().empty());

    for (const auto* b : plugins) {
        ASSERT_NE(b, nullptr);
        EXPECT_NE(b->id(), nullptr);
        EXPECT_NE(b->description(), nullptr);
        EXPECT_EQ(WeightRegistry::find(b->id()), b);
    }
    EXPECT_EQ(WeightRegistry::find("nonexistent_weight_plugin"), nullptr);
}

TEST(WeightBackendPluginTest, AllCompiledPluginsPassSelfTest) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    for (const auto* b : WeightRegistry::all()) {
        SCOPED_TRACE(std::string("weight_plugin=") + b->id());
        EXPECT_TRUE(b->self_test(ctx.cublas, ctx.stream));
    }
    ctx.destroy();
}

struct Bf16GemmCase {
    const char* name;
    int M;
    int N;
    int K;
    int batch;
    bool accum;
    float softcap;
};

void PrintTo(const Bf16GemmCase& tc, std::ostream* os) {
    *os << tc.name << "(M=" << tc.M << ",N=" << tc.N << ",K=" << tc.K << ",B=" << tc.batch << ")";
}

class Bf16TcGemmTest : public ::testing::TestWithParam<Bf16GemmCase> {
protected:
    static void SetUpTestSuite() {
        if (!has_supported_gpu(&skip_reason_)) {
            gpu_ready_ = false;
            return;
        }
        ctx_.init();
        bf16_gemm_ensure_scratch();
        gpu_ready_ = true;
    }

    static void TearDownTestSuite() {
        if (gpu_ready_) {
            ctx_.destroy();
            gpu_ready_ = false;
        }
    }

    static CudaContext ctx_;
    static bool gpu_ready_;
    static std::string skip_reason_;
};

CudaContext Bf16TcGemmTest::ctx_;
bool Bf16TcGemmTest::gpu_ready_ = false;
std::string Bf16TcGemmTest::skip_reason_;

TEST_P(Bf16TcGemmTest, TnLaunchMatchesCpuReference) {
    if (!gpu_ready_) {
        GTEST_SKIP() << skip_reason_;
    }

    const auto& tc = GetParam();
    const size_t a_n = static_cast<size_t>(tc.batch) * tc.M * tc.K;
    const size_t b_n = static_cast<size_t>(tc.batch) * tc.N * tc.K;
    const size_t c_n = static_cast<size_t>(tc.batch) * tc.M * tc.N;

    std::vector<__nv_bfloat16> hA(a_n), hB(b_n), hC(c_n);
    for (size_t i = 0; i < a_n; ++i) {
        hA[i] = __float2bfloat16(0.25f * sinf(static_cast<float>(i * 13 + 7) * 0.017f));
    }
    for (size_t i = 0; i < b_n; ++i) {
        hB[i] = __float2bfloat16(0.25f * cosf(static_cast<float>(i * 17 + 3) * 0.013f));
    }
    for (size_t i = 0; i < c_n; ++i) {
        hC[i] = __float2bfloat16(tc.accum ? (0.1f * sinf(static_cast<float>(i) * 0.11f)) : 0.0f);
    }

    __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, a_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dB, b_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dC, c_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), a_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), b_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, hC.data(), c_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bf16_tc_gemm_tn_launch(dA, dB, dC, nullptr, tc.M, tc.N, tc.K, ctx_.stream, tc.accum, tc.softcap, tc.batch);
    CUDA_CHECK(cudaStreamSynchronize(ctx_.stream));

    std::vector<__nv_bfloat16> got(c_n);
    CUDA_CHECK(cudaMemcpy(got.data(), dC, c_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    double err_sq = 0.0;
    double ref_sq = 0.0;
    int nans = 0;
    const int step_n = std::max(1, tc.N / 64);

    auto check_elem = [&](int bb, int m, int n) {
        float acc = tc.accum ? __bfloat162float(hC[(static_cast<size_t>(bb) * tc.M + m) * tc.N + n]) : 0.0f;
        const __nv_bfloat16* ar = &hA[(static_cast<size_t>(bb) * tc.M + m) * tc.K];
        const __nv_bfloat16* br = &hB[(static_cast<size_t>(bb) * tc.N + n) * tc.K];
        for (int k = 0; k < tc.K; ++k) {
            acc += __bfloat162float(ar[k]) * __bfloat162float(br[k]);
        }
        if (tc.softcap > 0.0f) {
            acc = tc.softcap * tanhf(acc / tc.softcap);
        }
        float gv = __bfloat162float(got[(static_cast<size_t>(bb) * tc.M + m) * tc.N + n]);
        if (std::isnan(gv) || std::isinf(gv)) ++nans;
        double diff = static_cast<double>(gv) - static_cast<double>(acc);
        err_sq += diff * diff;
        ref_sq += static_cast<double>(acc) * static_cast<double>(acc);
    };

    for (int bb = 0; bb < tc.batch; ++bb) {
        for (int m = 0; m < tc.M; ++m) {
            for (int n = 0; n < tc.N; n += step_n) {
                check_elem(bb, m, n);
            }
            check_elem(bb, m, tc.N - 1);
        }
    }

    const double rel_l2 = std::sqrt(err_sq / (ref_sq + 1e-12));
    EXPECT_EQ(nans, 0);
    EXPECT_LT(rel_l2, 0.006) << "rel_L2=" << rel_l2;
}

INSTANTIATE_TEST_SUITE_P(
    DispatchTiers,
    Bf16TcGemmTest,
    ::testing::Values(
        Bf16GemmCase{"small_batch3", 8, 64, 512, 3, false, 0.0f},
        Bf16GemmCase{"router_m1", 1, 128, 512, 1, false, 0.0f},
        Bf16GemmCase{"wo_accum_m8", 8, 2304, 512, 1, true, 0.0f},
        Bf16GemmCase{"qkv_m16", 16, 4128, 512, 1, false, 0.0f},
        Bf16GemmCase{"lmhead_odd_sc", 7, 16410, 512, 1, false, 30.0f}
    ),
    [](const ::testing::TestParamInfo<Bf16GemmCase>& info) {
        return std::string(info.param.name);
    });

TEST(Bf16TcSplitGemmTest, Split2AndSplit3MatchCpuReference) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    bf16_gemm_ensure_scratch();

    // Test split2 (N1 % 64 == 0) across both M<=8 and M>8 dispatch paths
    for (int M : {4, 12}) {
        SCOPED_TRACE("split2_M=" + std::to_string(M));
        constexpr int N1 = 256, N2 = 64, K = 512;
        std::vector<__nv_bfloat16> hA(static_cast<size_t>(M) * K);
        std::vector<__nv_bfloat16> hB(static_cast<size_t>(N1 + N2) * K);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = __float2bfloat16(0.25f * sinf(static_cast<float>(i + 1) * 0.03f));
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = __float2bfloat16(0.25f * cosf(static_cast<float>(i + 3) * 0.02f));

        __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC1 = nullptr, *dC2 = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC1, static_cast<size_t>(M) * N1 * 2));
        CUDA_CHECK(cudaMalloc(&dC2, static_cast<size_t>(M) * N2 * 2));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

        bf16_tc_gemm_split2_launch(dA, dB, dC1, dC2, M, N1, N2, K, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> g1(static_cast<size_t>(M) * N1);
        std::vector<__nv_bfloat16> g2(static_cast<size_t>(M) * N2);
        CUDA_CHECK(cudaMemcpy(g1.data(), dC1, g1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), dC2, g2.size() * 2, cudaMemcpyDeviceToHost));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC1);
        cudaFree(dC2);

        double err_sq = 0.0, ref_sq = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N1 + N2; n += 7) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += __bfloat162float(hA[static_cast<size_t>(m) * K + k]) *
                           __bfloat162float(hB[static_cast<size_t>(n) * K + k]);
                }
                float gv = (n < N1)
                    ? __bfloat162float(g1[static_cast<size_t>(m) * N1 + n])
                    : __bfloat162float(g2[static_cast<size_t>(m) * N2 + (n - N1)]);
                double d = static_cast<double>(gv) - static_cast<double>(acc);
                err_sq += d * d;
                ref_sq += static_cast<double>(acc) * static_cast<double>(acc);
            }
        }
        EXPECT_LT(std::sqrt(err_sq / (ref_sq + 1e-12)), 0.006);
    }

    // Test split3 (Qwen4 MoE fused router[256] | sh_gate_up[128] | sh_gate[1]) for M=8 and M=12
    for (int M : {8, 12}) {
        SCOPED_TRACE("split3_M=" + std::to_string(M));
        constexpr int N1 = 256, N2 = 128, N3 = 1, K = 512;
        std::vector<__nv_bfloat16> hA(static_cast<size_t>(M) * K);
        std::vector<__nv_bfloat16> hB(static_cast<size_t>(N1 + N2 + N3) * K);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = __float2bfloat16(0.25f * sinf(static_cast<float>(i + 5) * 0.019f));
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = __float2bfloat16(0.25f * cosf(static_cast<float>(i + 9) * 0.011f));

        __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC1 = nullptr, *dC2 = nullptr, *dC3 = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC1, static_cast<size_t>(M) * N1 * 2));
        CUDA_CHECK(cudaMalloc(&dC2, static_cast<size_t>(M) * N2 * 2));
        CUDA_CHECK(cudaMalloc(&dC3, static_cast<size_t>(M) * N3 * 2));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

        bf16_tc_gemm_split3_launch(dA, dB, dC1, dC2, dC3, M, N1, N2, N3, K, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> g1(static_cast<size_t>(M) * N1);
        std::vector<__nv_bfloat16> g2(static_cast<size_t>(M) * N2);
        std::vector<__nv_bfloat16> g3(static_cast<size_t>(M) * N3);
        CUDA_CHECK(cudaMemcpy(g1.data(), dC1, g1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), dC2, g2.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g3.data(), dC3, g3.size() * 2, cudaMemcpyDeviceToHost));
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dC1);
        cudaFree(dC2);
        cudaFree(dC3);

        double err_sq = 0.0, ref_sq = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n : {0, 15, 128, 255, 256, 300, 383, 384}) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += __bfloat162float(hA[static_cast<size_t>(m) * K + k]) *
                           __bfloat162float(hB[static_cast<size_t>(n) * K + k]);
                }
                float gv = 0.0f;
                if (n < N1) gv = __bfloat162float(g1[static_cast<size_t>(m) * N1 + n]);
                else if (n < N1 + N2) gv = __bfloat162float(g2[static_cast<size_t>(m) * N2 + (n - N1)]);
                else gv = __bfloat162float(g3[static_cast<size_t>(m) * N3 + (n - N1 - N2)]);
                double d = static_cast<double>(gv) - static_cast<double>(acc);
                err_sq += d * d;
                ref_sq += static_cast<double>(acc) * static_cast<double>(acc);
            }
        }
        EXPECT_LT(std::sqrt(err_sq / (ref_sq + 1e-12)), 0.006);
    }

    ctx.destroy();
}

// ============================================================================
// Qwen4 Fused Kernel Synthetic Parity Tests (HC up+mix, GDN chunked+norm,
// Grouped NVFP4 Verify BM=8 + Fused Shared Gate + Graph-Capturable L2 Prefetch)
// ============================================================================

TEST(Qwen4KernelTest, FusedHcUpMixPrefillMatchesUnfused) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();

    constexpr int R   = Qwen4Config::HC_LOWRANK;     // 256
    constexpr int H   = Qwen4Config::HIDDEN_SIZE;    // 2048
    constexpr int HCH = Qwen4Config::HC_HIDDEN_SIZE; // 8192

    // Test both T=37 (<128 -> 64x64 verify path) and T=137 (>=128 -> 64x128 prefill path),
    // both non-multiples of 64 to exercise tail masking, PLUS fused RMSNorm+w_inject & in-place inject_add_rmsnorm+w_inject!
    for (int T : {37, 137}) {
        SCOPED_TRACE("T=" + std::to_string(T));
        std::vector<__nv_bfloat16> h_down(T * R), h_wup(HCH * R), h_in(T * HCH), h_nw(HCH), h_winj(4 * HCH), h_sub(T * H), h_inj0(T * 4);
        for (size_t i = 0; i < h_down.size(); ++i) h_down[i] = __float2bfloat16(0.3f * sinf(static_cast<float>(i * 7 + 1) * 0.013f));
        for (size_t i = 0; i < h_wup.size(); ++i)  h_wup[i]  = __float2bfloat16(0.2f * cosf(static_cast<float>(i * 11 + 3) * 0.009f));
        for (size_t i = 0; i < h_in.size(); ++i)   h_in[i]   = __float2bfloat16(0.4f * sinf(static_cast<float>(i * 5 + 2) * 0.017f));
        for (size_t i = 0; i < h_nw.size(); ++i)   h_nw[i]   = __float2bfloat16(0.1f * cosf(static_cast<float>(i * 3 + 1) * 0.021f));
        for (size_t i = 0; i < h_winj.size(); ++i) h_winj[i] = __float2bfloat16(0.15f * cosf(static_cast<float>(i * 13 + 7) * 0.011f));
        for (size_t i = 0; i < h_sub.size(); ++i)  h_sub[i]  = __float2bfloat16(0.25f * sinf(static_cast<float>(i * 9 + 4) * 0.019f));
        for (size_t i = 0; i < h_inj0.size(); ++i) h_inj0[i] = __float2bfloat16(0.5f * cosf(static_cast<float>(i + 1) * 0.37f));

        __nv_bfloat16 *d_down = nullptr, *d_wup = nullptr, *d_in = nullptr, *d_nw = nullptr, *d_winj = nullptr, *d_sub = nullptr;
        __nv_bfloat16 *d_norm_ref = nullptr, *d_norm_fused = nullptr, *d_up_ref = nullptr;
        __nv_bfloat16 *d_mix_ref = nullptr, *d_mix_fused = nullptr, *d_inj_ref = nullptr, *d_inj_fused = nullptr;
        __nv_bfloat16 *d_h_ref = nullptr, *d_h_fused = nullptr;
        CUDA_CHECK(cudaMalloc(&d_down, h_down.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_wup, h_wup.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_winj, h_winj.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_norm_ref, static_cast<size_t>(T) * HCH * 2));
        CUDA_CHECK(cudaMalloc(&d_norm_fused, static_cast<size_t>(T) * HCH * 2));
        CUDA_CHECK(cudaMalloc(&d_up_ref, static_cast<size_t>(T) * HCH * 2));
        CUDA_CHECK(cudaMalloc(&d_mix_ref, static_cast<size_t>(T) * H * 2));
        CUDA_CHECK(cudaMalloc(&d_mix_fused, static_cast<size_t>(T) * H * 2));
        CUDA_CHECK(cudaMalloc(&d_inj_ref, static_cast<size_t>(T) * 4 * 2));
        CUDA_CHECK(cudaMalloc(&d_inj_fused, static_cast<size_t>(T) * 4 * 2));
        CUDA_CHECK(cudaMalloc(&d_h_ref, h_in.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_h_fused, h_in.size() * 2));

        CUDA_CHECK(cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wup, h_wup.data(), h_wup.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_winj, h_winj.data(), h_winj.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));

        // 1) Fused GroupRMSNorm(+1) + w_inject vs unfused GroupRMSNorm + qwen4_hc_mix_launch(w_inject)
        qwen4_group_rmsnorm_plus1_launch(d_in, d_nw, d_norm_ref, T, HCH, H, 1e-6f, ctx.stream);
        launch_bf16_linear(ctx.cublas, d_down, d_wup, d_up_ref, T, HCH, R, ctx.stream);
        qwen4_hc_mix_launch(d_norm_ref, d_up_ref, d_mix_ref, T, ctx.stream, d_winj, d_inj_ref);

        qwen4_group_rmsnorm_plus1_launch(d_in, d_nw, d_norm_fused, T, HCH, H, 1e-6f, ctx.stream, d_winj, d_inj_fused);
        qwen4_hc_up_mix_prefill_launch(d_down, d_wup, d_norm_fused, d_mix_fused, T, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> mix_ref(T * H), mix_fused(T * H), inj_ref(T * 4), inj_fused(T * 4);
        CUDA_CHECK(cudaMemcpy(mix_ref.data(), d_mix_ref, mix_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mix_fused.data(), d_mix_fused, mix_fused.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inj_ref.data(), d_inj_ref, inj_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inj_fused.data(), d_inj_fused, inj_fused.size() * 2, cudaMemcpyDeviceToHost));

        double m_err = 0.0, m_ref = 0.0;
        for (size_t i = 0; i < mix_ref.size(); ++i) {
            double a = __bfloat162float(mix_ref[i]);
            double b = __bfloat162float(mix_fused[i]);
            ASSERT_FALSE(std::isnan(b));
            m_err += (a - b) * (a - b);
            m_ref += a * a;
        }
        EXPECT_LT(std::sqrt(m_err / (m_ref + 1e-12)), 0.005);

        double i_err = 0.0, i_ref = 0.0;
        for (size_t i = 0; i < inj_ref.size(); ++i) {
            double a = __bfloat162float(inj_ref[i]);
            double b = __bfloat162float(inj_fused[i]);
            ASSERT_FALSE(std::isnan(b));
            i_err += (a - b) * (a - b);
            i_ref += a * a;
        }
        EXPECT_LT(std::sqrt(i_err / (i_ref + 1e-12)), 0.005);

        // 2) Fused inject_add + next GroupRMSNorm(+1) + next w_inject (in-place on d_inj_fused!)
        CUDA_CHECK(cudaMemcpy(d_h_ref, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h_fused, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj_ref, h_inj0.data(), h_inj0.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj_fused, h_inj0.data(), h_inj0.size() * 2, cudaMemcpyHostToDevice));

        qwen4_hc_inject_add_rmsnorm_launch(d_h_ref, d_sub, d_inj_ref, d_nw, d_norm_ref, T, 1e-6f, ctx.stream);
        launch_bf16_linear(ctx.cublas, d_norm_ref, d_winj, d_inj_ref, T, 4, HCH, ctx.stream);

        qwen4_hc_inject_add_rmsnorm_launch(d_h_fused, d_sub, d_inj_fused, d_nw, d_norm_fused, T, 1e-6f, ctx.stream, d_winj, d_inj_fused);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> n_ref(T * HCH), n_fus(T * HCH);
        CUDA_CHECK(cudaMemcpy(n_ref.data(), d_norm_ref, n_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(n_fus.data(), d_norm_fused, n_fus.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inj_ref.data(), d_inj_ref, inj_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(inj_fused.data(), d_inj_fused, inj_fused.size() * 2, cudaMemcpyDeviceToHost));

        double n_err = 0.0, n_r = 0.0;
        for (size_t i = 0; i < n_ref.size(); ++i) {
            double a = __bfloat162float(n_ref[i]), b = __bfloat162float(n_fus[i]);
            n_err += (a - b) * (a - b);
            n_r += a * a;
        }
        EXPECT_LT(std::sqrt(n_err / (n_r + 1e-12)), 0.002);

        // Check fused inj against exact FP64 CPU dot product of n_ref x h_winj (and against cuBLAS!)
        i_err = 0.0; i_ref = 0.0;
        double max_abs_i = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < 4; ++j) {
                double acc = 0.0;
                for (int k = 0; k < HCH; ++k) {
                    acc += static_cast<double>(__bfloat162float(n_ref[static_cast<size_t>(t) * HCH + k])) *
                           static_cast<double>(__bfloat162float(h_winj[static_cast<size_t>(j) * HCH + k]));
                }
                double b = static_cast<double>(__bfloat162float(inj_fused[static_cast<size_t>(t) * 4 + j]));
                double d = acc - b;
                max_abs_i = std::max(max_abs_i, std::abs(d));
                i_err += d * d;
                i_ref += acc * acc;
            }
        }
        EXPECT_LT(max_abs_i, 0.05) << "rel=" << std::sqrt(i_err / (i_ref + 1e-12));
        EXPECT_LT(std::sqrt(i_err / (i_ref + 1e-12)), 0.005);

        cudaFree(d_down); cudaFree(d_wup); cudaFree(d_in); cudaFree(d_nw); cudaFree(d_winj); cudaFree(d_sub);
        cudaFree(d_norm_ref); cudaFree(d_norm_fused); cudaFree(d_up_ref);
        cudaFree(d_mix_ref); cudaFree(d_mix_fused); cudaFree(d_inj_ref); cudaFree(d_inj_fused);
        cudaFree(d_h_ref); cudaFree(d_h_fused);
    }
    ctx.destroy();
}

TEST(Qwen4KernelTest, GdnChunkedPrefillFusedNormAndWarpSpecializedMatchesRecurrent) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();

    // T = 140 spans 3 chunks (64 + 64 + 12 partial tail) -> exercises Block-16 tril inverse,
    // 8-warp warp-specialized cp.async inter-state pipeline, and fused RMSNorm*sigmoid(z)!
    constexpr int T = 140;
    constexpr int B = 1;
    constexpr int CONV_D = Qwen4Config::GDN_CONV_DIM;   // 8192
    constexpr int QKVZ_D = Qwen4Config::GDN_QKVZ_DIM;   // 12288
    constexpr int V_D    = Qwen4Config::GDN_V_DIM;      // 4096
    constexpr int V_H    = Qwen4Config::GDN_V_HEADS;    // 32
    constexpr int K_H    = Qwen4Config::GDN_K_HEADS;    // 16
    constexpr int MAX_CH = (T + 63) / 64 + 2;

    std::vector<__nv_bfloat16> h_conv(T * CONV_D), h_ba(T * 64), h_qkvz(T * QKVZ_D), h_normw(128);
    std::vector<float> h_alog(V_H), h_dt(V_H);
    for (size_t i = 0; i < h_conv.size(); ++i) h_conv[i] = __float2bfloat16(0.35f * sinf(static_cast<float>(i * 7 + 3) * 0.019f));
    for (size_t i = 0; i < h_ba.size(); ++i)   h_ba[i]   = __float2bfloat16(-0.5f + 0.4f * cosf(static_cast<float>(i * 13 + 5) * 0.023f));
    for (size_t i = 0; i < h_qkvz.size(); ++i) h_qkvz[i] = __float2bfloat16(0.5f * sinf(static_cast<float>(i * 11 + 1) * 0.017f));
    for (int i = 0; i < 128; ++i)              h_normw[i] = __float2bfloat16(0.8f + 0.3f * sinf(static_cast<float>(i) * 0.1f));
    for (int h = 0; h < V_H; ++h) { h_alog[h] = -1.5f + 0.05f * h; h_dt[h] = -0.2f + 0.02f * h; }

    __nv_bfloat16 *d_conv = nullptr, *d_ba = nullptr, *d_qkvz = nullptr, *d_normw = nullptr;
    __nv_bfloat16 *d_o_rec = nullptr, *d_norm_rec = nullptr, *d_norm_fused = nullptr;
    float *d_alog = nullptr, *d_dt = nullptr, *d_ssm_rec = nullptr, *d_ssm_pf = nullptr;
    int32_t *d_slots = nullptr, *d_cu = nullptr;
    constexpr size_t SSM_ELEMS = static_cast<size_t>(V_H) * 128 * 128;

    CUDA_CHECK(cudaMalloc(&d_conv, h_conv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ba, h_ba.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qkvz, h_qkvz.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_normw, h_normw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_alog, V_H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, V_H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_rec, SSM_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_pf, SSM_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_rec, static_cast<size_t>(T) * V_D * 2));
    CUDA_CHECK(cudaMalloc(&d_norm_rec, static_cast<size_t>(T) * V_D * 2));
    CUDA_CHECK(cudaMalloc(&d_norm_fused, static_cast<size_t>(T) * V_D * 2));
    CUDA_CHECK(cudaMalloc(&d_slots, 4));
    CUDA_CHECK(cudaMalloc(&d_cu, 8));

    CUDA_CHECK(cudaMemcpy(d_conv, h_conv.data(), h_conv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ba, h_ba.data(), h_ba.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_normw, h_normw.data(), h_normw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), V_H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), V_H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ssm_rec, 0, SSM_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ssm_pf, 0, SSM_ELEMS * sizeof(float)));
    int32_t slot0 = 0, cu[2] = {0, T};
    CUDA_CHECK(cudaMemcpy(d_slots, &slot0, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu, cu, 8, cudaMemcpyHostToDevice));

    // Workspace for chunked prefill
    Qwen4GdnPrefillWorkspace pf_ws;
    pf_ws.max_T = T;
    CUDA_CHECK(cudaMalloc(&pf_ws.g_cum, static_cast<size_t>(T) * V_H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pf_ws.q_norm, static_cast<size_t>(T) * K_H * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.k_norm, static_cast<size_t>(T) * K_H * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.w, static_cast<size_t>(T) * V_H * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.u, static_cast<size_t>(T) * V_H * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.v_new, static_cast<size_t>(T) * V_H * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.h_chunks, static_cast<size_t>(MAX_CH) * V_H * 128 * 128 * 2));
    CUDA_CHECK(cudaMalloc(&pf_ws.cu_chunks, 16 * sizeof(int32_t)));

    // Reference: exact recurrent GDN + separate gdn_rmsnorm_sigmoid_gated
    qwen4_gdn_recurrent_decode_verify_launch(
        d_conv, d_ba, d_alog, d_dt, d_ssm_rec, d_slots, d_o_rec, B, T, true, ctx.stream);
    qwen4_gdn_rmsnorm_sigmoid_gated_launch(
        d_o_rec, d_qkvz, d_normw, d_norm_rec, T, Qwen4Config::RMS_EPS, ctx.stream);

    // Optimized: Block-16 tril + Warp-Specialized inter-state + Fused chunk_output+norm
    qwen4_gdn_chunked_prefill_launch(
        d_conv, d_ba, d_alog, d_dt, d_ssm_pf, d_slots, d_cu, d_norm_fused,
        pf_ws, B, T, ctx.stream, d_qkvz, d_normw, Qwen4Config::RMS_EPS);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<__nv_bfloat16> o_ref(T * V_D), o_got(T * V_D);
    std::vector<float> s_ref(SSM_ELEMS), s_got(SSM_ELEMS);
    CUDA_CHECK(cudaMemcpy(o_ref.data(), d_norm_rec, o_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_got.data(), d_norm_fused, o_got.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_ref.data(), d_ssm_rec, SSM_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_got.data(), d_ssm_pf, SSM_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));

    double o_err = 0.0, o_rsq = 0.0;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        double a = __bfloat162float(o_ref[i]);
        double b = __bfloat162float(o_got[i]);
        ASSERT_FALSE(std::isnan(b));
        o_err += (a - b) * (a - b);
        o_rsq += a * a;
    }
    EXPECT_LT(std::sqrt(o_err / (o_rsq + 1e-12)), 0.015);

    double s_err = 0.0, s_rsq = 0.0;
    for (size_t i = 0; i < SSM_ELEMS; ++i) {
        ASSERT_FALSE(std::isnan(s_got[i]));
        double d = static_cast<double>(s_ref[i]) - static_cast<double>(s_got[i]);
        s_err += d * d;
        s_rsq += static_cast<double>(s_ref[i]) * static_cast<double>(s_ref[i]);
    }
    EXPECT_LT(std::sqrt(s_err / (s_rsq + 1e-12)), 0.015);

    cudaFree(pf_ws.g_cum); cudaFree(pf_ws.q_norm); cudaFree(pf_ws.k_norm);
    cudaFree(pf_ws.w); cudaFree(pf_ws.u); cudaFree(pf_ws.v_new);
    cudaFree(pf_ws.h_chunks); cudaFree(pf_ws.cu_chunks);
    cudaFree(d_conv); cudaFree(d_ba); cudaFree(d_qkvz); cudaFree(d_normw);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_ssm_rec); cudaFree(d_ssm_pf);
    cudaFree(d_o_rec); cudaFree(d_norm_rec); cudaFree(d_norm_fused);
    cudaFree(d_slots); cudaFree(d_cu);
    ctx.destroy();
}

TEST(Qwen4KernelTest, MoeGroupedNvfp4VerifyBm8FusedSharedAndL2PrefetchGraphSafe) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();

    // T = 48 (C=6, b=8) -> hits BM=8 grouped NVFP4 verify path + graph-capturable L2 prefetch + fused shared gate add!
    constexpr int T = 48;
    constexpr int E = Qwen4Config::NUM_EXPERTS; // 256
    constexpr int H = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512
    constexpr int TOPK = Qwen4Config::TOP_K; // 8

    // Allocate synthetic packed NVFP4 weights (only first 16 experts actually routed -> small, fast, full 256-expert layout)
    constexpr size_t W13_BYTES = static_cast<size_t>(E) * (2 * INTER) * (H / 2);
    constexpr size_t W13_SC_BYTES = static_cast<size_t>(E) * (2 * INTER) * (H / 16);
    constexpr size_t W2_BYTES = static_cast<size_t>(E) * H * (INTER / 2);
    constexpr size_t W2_SC_BYTES = static_cast<size_t>(E) * H * (INTER / 16);

    uint8_t *d_w13 = nullptr, *d_w13_sc = nullptr, *d_w2 = nullptr, *d_w2_sc = nullptr;
    float *d_w13_sc2 = nullptr, *d_w2_sc2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w13, W13_BYTES));
    CUDA_CHECK(cudaMalloc(&d_w13_sc, W13_SC_BYTES));
    CUDA_CHECK(cudaMalloc(&d_w2, W2_BYTES));
    CUDA_CHECK(cudaMalloc(&d_w2_sc, W2_SC_BYTES));
    CUDA_CHECK(cudaMalloc(&d_w13_sc2, E * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w2_sc2, E * sizeof(float)));

    // Fill with deterministic normal-range FP8 scales (0x38 = 1.0) and valid E2M1 nibbles
    CUDA_CHECK(cudaMemset(d_w13, 0x29, W13_BYTES));
    CUDA_CHECK(cudaMemset(d_w13_sc, 0x38, W13_SC_BYTES));
    CUDA_CHECK(cudaMemset(d_w2, 0xA3, W2_BYTES));
    CUDA_CHECK(cudaMemset(d_w2_sc, 0x38, W2_SC_BYTES));
    std::vector<float> h_sc2_13(E * 2, 0.05f), h_sc2_2(E, 0.05f);
    CUDA_CHECK(cudaMemcpy(d_w13_sc2, h_sc2_13.data(), h_sc2_13.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_sc2, h_sc2_2.data(), h_sc2_2.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_x(T * H), h_sh_down(T * H), h_w_sh_gate(H);
    std::vector<int32_t> h_ids(T * TOPK);
    std::vector<float> h_wts(T * TOPK);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(0.2f * sinf(static_cast<float>(i * 3 + 1) * 0.017f));
    for (size_t i = 0; i < h_sh_down.size(); ++i) h_sh_down[i] = __float2bfloat16(0.15f * cosf(static_cast<float>(i * 5 + 2) * 0.013f));
    for (int i = 0; i < H; ++i) h_w_sh_gate[i] = __float2bfloat16(0.1f * sinf(static_cast<float>(i + 1) * 0.031f));
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_ids[t * TOPK + k] = (t * 3 + k * 7) % 32; // Dense collisions -> up to 12 tokens/expert!
            h_wts[t * TOPK + k] = 1.0f / static_cast<float>(TOPK);
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_sh_down = nullptr, *d_w_sh_gate = nullptr, *d_sh_gate_logit = nullptr;
    __nv_bfloat16 *d_mid = nullptr, *d_out_sorted = nullptr, *d_out_ref = nullptr, *d_out_pf = nullptr;
    float *d_wts = nullptr, *d_partial = nullptr, *d_w_sorted = nullptr;
    int32_t *d_ids = nullptr, *d_grp = nullptr, *d_cur = nullptr, *d_num_tiles = nullptr;
    int32_t *d_tok_idx = nullptr, *d_src2dst = nullptr;
    int4* d_tile_meta = nullptr;
    uint2* d_x_mma = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_down, h_sh_down.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_w_sh_gate, h_w_sh_gate.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_gate_logit, T * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_mid, static_cast<size_t>(T * TOPK) * INTER * 2));
    CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(T * TOPK) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp, static_cast<size_t>(T * TOPK) * 6 * 4));
    CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(T) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_out_pf, static_cast<size_t>(T) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_cur, E * 4));
    CUDA_CHECK(cudaMalloc(&d_tile_meta, (T * TOPK / 8 + E + 16) * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles, 4));
    CUDA_CHECK(cudaMalloc(&d_tok_idx, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_src2dst, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_w_sorted, T * TOPK * 4));
    CUDA_CHECK(cudaMalloc(&d_x_mma, static_cast<size_t>(T) * (H / 4) * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_out_sorted, static_cast<size_t>(T * TOPK) * H * 2));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_down, h_sh_down.data(), h_sh_down.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_sh_gate, h_w_sh_gate.data(), h_w_sh_gate.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    // Reference: decode kernel + cuBLAS sh_gate + separate add_shared_gated
    qwen4_moe_nvfp4_decode_launch(
        d_x, d_ids, d_wts, d_w13, d_w13_sc, d_w13_sc2, d_w2, d_w2_sc, d_w2_sc2,
        d_mid, d_partial, d_grp, d_out_ref, T, ctx.stream, false, true);
    launch_bf16_linear(ctx.cublas, d_x, d_w_sh_gate, d_sh_gate_logit, T, 1, H, ctx.stream);
    qwen4_moe_add_shared_gated_launch(d_out_ref, d_sh_down, d_sh_gate_logit, T, ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    // Capture fork-join L2 prefetch + BM=8 grouped NVFP4 verify + fused shared gate add inside a CUDA Graph!
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaEventRecord(ev_fork, ctx.stream));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.aux_stream, ev_fork, 0));
    qwen4_moe_l2_prefetch_experts_launch(d_ids, d_w13, (size_t)(2 * INTER) * (H / 2), T, ctx.aux_stream);
    CUDA_CHECK(cudaEventRecord(ev_join, ctx.aux_stream));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream, ev_join, 0));
    qwen4_moe_nvfp4_prefill_launch(
        d_x, d_ids, d_wts, d_w13, d_w13_sc, d_w13_sc2, d_w2, d_w2_sc, d_w2_sc2,
        d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
        d_x_mma, reinterpret_cast<uint2*>(d_mid), d_out_sorted, d_out_pf,
        T, ctx.stream, true, d_sh_down, d_w_sh_gate);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<__nv_bfloat16> ref_out(T * H), pf_out(T * H);
    CUDA_CHECK(cudaMemcpy(ref_out.data(), d_out_ref, ref_out.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pf_out.data(), d_out_pf, pf_out.size() * 2, cudaMemcpyDeviceToHost));

    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        double a = __bfloat162float(ref_out[i]);
        double b = __bfloat162float(pf_out[i]);
        ASSERT_FALSE(std::isnan(b));
        err_sq += (a - b) * (a - b);
        ref_sq += a * a;
    }
    EXPECT_LT(std::sqrt(err_sq / (ref_sq + 1e-12)), 0.01);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev_fork);
    cudaEventDestroy(ev_join);
    cudaFree(d_w13); cudaFree(d_w13_sc); cudaFree(d_w2); cudaFree(d_w2_sc);
    cudaFree(d_w13_sc2); cudaFree(d_w2_sc2);
    cudaFree(d_x); cudaFree(d_sh_down); cudaFree(d_w_sh_gate); cudaFree(d_sh_gate_logit);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_mid); cudaFree(d_partial); cudaFree(d_grp);
    cudaFree(d_out_ref); cudaFree(d_out_pf); cudaFree(d_cur); cudaFree(d_tile_meta);
    cudaFree(d_num_tiles); cudaFree(d_tok_idx); cudaFree(d_src2dst); cudaFree(d_w_sorted);
    cudaFree(d_x_mma); cudaFree(d_out_sorted);
    ctx.destroy();
}

TEST(Qwen4KernelTest, ChunkedFp8QuantizeDequantAndMappedEmbed) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    const WeightBackend* fp8_qb = WeightRegistry::find("qwen_fp8");
    if (!fp8_qb) {
        GTEST_SKIP() << "qwen_fp8 weight backend not compiled";
    }

    CudaContext ctx;
    ctx.init();

    auto prng_f = [](uint32_t s) -> float {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return (static_cast<float>(s & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    constexpr int N = 1024;
    constexpr int K = 2048;
    std::vector<__nv_bfloat16> h_w((size_t)N * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = __float2bfloat16(0.4f * prng_f(static_cast<uint32_t>(i + 1)));
    }

    // 1) Quantize full weight on device vs 256-row chunked streaming quantization from host
    __nv_bfloat16* d_w_full = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_full, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpyAsync(d_w_full, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, ctx.stream));

    GpuArena arena_full, arena_chunked;
    arena_full.init(4ULL * 1024 * 1024);
    arena_chunked.init(4ULL * 1024 * 1024);
    QuantLinearWeight w_full, w_chunked;
    ASSERT_TRUE(fp8_qb->quantize_from_bf16_device(d_w_full, N, K, arena_full, w_full, ctx.stream));

    constexpr size_t CHUNK_STAGE_BYTES = 256ULL * K * sizeof(__nv_bfloat16); // forces 4 chunks!
    uint8_t* h_stage = nullptr;
    __nv_bfloat16* d_stage = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_stage, CHUNK_STAGE_BYTES));
    CUDA_CHECK(cudaMalloc(&d_stage, CHUNK_STAGE_BYTES));
    ASSERT_TRUE(fp8_qb->quantize_from_bf16_host_chunked(
        h_w.data(), N, K, arena_chunked, h_stage, CHUNK_STAGE_BYTES, d_stage, CHUNK_STAGE_BYTES,
        w_chunked, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<uint8_t> pk_full((size_t)N * K), pk_chunk((size_t)N * K);
    const size_t n_scales = (size_t)(N / 128) * (K / 128);
    std::vector<float> sc_full(n_scales), sc_chunk(n_scales);
    CUDA_CHECK(cudaMemcpy(pk_full.data(), w_full.w_packed, pk_full.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pk_chunk.data(), w_chunked.w_packed, pk_chunk.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sc_full.data(), w_full.scales, n_scales * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sc_chunk.data(), w_chunked.scales, n_scales * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(pk_full.data(), pk_chunk.data(), pk_full.size()), 0);
    EXPECT_EQ(std::memcmp(sc_full.data(), sc_chunk.data(), n_scales * sizeof(float)), 0);

    // 2) Verify dequant_to_bf16 & launch_quant_linear accuracy across M = 1, 8, 96
    //    AND verify wide-K skinny-N (Qwen4 HC w_down [256, 8192], sk=32) path!
    __nv_bfloat16* d_deq = nullptr;
    float* d_splitk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_deq, (size_t)2048 * 8192 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_splitk, (size_t)32 * 32 * N * sizeof(float)));
    ASSERT_TRUE(fp8_qb->dequant_to_bf16(w_chunked, d_deq, ctx.stream));

    for (int M : {1, 8, 16, 32, 48, 64, 96}) {
        std::vector<__nv_bfloat16> h_x((size_t)M * K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2bfloat16(0.5f * prng_f(static_cast<uint32_t>(i + 1000003u + M * 97u)));
        }
        __nv_bfloat16 *d_x = nullptr, *d_y_ref = nullptr, *d_y_fp8 = nullptr, *d_y_deq = nullptr, *d_y_graph = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)M * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_fp8, (size_t)M * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_deq, (size_t)M * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_graph, (size_t)M * N * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, ctx.stream));

        launch_bf16_linear(ctx.cublas, d_x, d_w_full, d_y_ref, M, N, K, ctx.stream, false);
        launch_quant_linear(ctx.cublas, d_x, w_chunked, d_y_fp8, d_splitk, d_deq, M, ctx.stream);
        ASSERT_TRUE(fp8_qb->dequant_to_bf16(w_chunked, d_deq, ctx.stream));
        launch_bf16_linear(ctx.cublas, d_x, d_deq, d_y_deq, M, N, K, ctx.stream, false);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> y_ref((size_t)M * N), y_fp8((size_t)M * N), y_deq((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_deq.data(), d_y_deq, y_deq.size() * 2, cudaMemcpyDeviceToHost));
        double e_fp8 = 0.0, e_deq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            double r = __bfloat162float(y_ref[i]);
            double f = __bfloat162float(y_fp8[i]);
            double d = __bfloat162float(y_deq[i]);
            ASSERT_FALSE(std::isnan(f));
            ASSERT_FALSE(std::isnan(d));
            e_fp8 += (r - f) * (r - f);
            e_deq += (f - d) * (f - d);
            ref_sq += r * r;
        }
        EXPECT_LT(std::sqrt(e_fp8 / (ref_sq + 1e-12)), 0.035);
        EXPECT_LT(std::sqrt(e_deq / (ref_sq + 1e-12)), 0.005);

        // Verify deterministic CUDA-graph replay of fused Split-K across M <= 64
        if (M <= 64) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeGlobal));
            launch_quant_linear(ctx.cublas, d_x, w_chunked, d_y_graph, d_splitk, d_deq, M, ctx.stream);
            CUDA_CHECK(cudaStreamEndCapture(ctx.stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int rep = 0; rep < 4; ++rep) {
                CUDA_CHECK(cudaGraphLaunch(ge, ctx.stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            std::vector<__nv_bfloat16> y_graph((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(y_graph.data(), d_y_graph, y_graph.size() * 2, cudaMemcpyDeviceToHost));
            EXPECT_EQ(std::memcmp(y_fp8.data(), y_graph.data(), y_fp8.size() * 2), 0);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        }

        cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_fp8); cudaFree(d_y_deq); cudaFree(d_y_graph);
    }

    // 2b) Exercise Qwen4 HC w_down [256, 8192] high split-K (sk=32) path
    {
        constexpr int HN = 256, HK = 8192, HM = 8;
        std::vector<__nv_bfloat16> h_hw((size_t)HN * HK), h_hx((size_t)HM * HK);
        for (size_t i = 0; i < h_hw.size(); ++i) h_hw[i] = __float2bfloat16(0.3f * prng_f(static_cast<uint32_t>(i + 7000001u)));
        for (size_t i = 0; i < h_hx.size(); ++i) h_hx[i] = __float2bfloat16(0.4f * prng_f(static_cast<uint32_t>(i + 9000001u)));
        __nv_bfloat16 *d_hw = nullptr, *d_hx = nullptr, *d_hy_ref = nullptr, *d_hy_fp8 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hw, h_hw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_hx, h_hx.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_hy_ref, (size_t)HM * HN * 2));
        CUDA_CHECK(cudaMalloc(&d_hy_fp8, (size_t)HM * HN * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_hw, h_hw.data(), h_hw.size() * 2, cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_hx, h_hx.data(), h_hx.size() * 2, cudaMemcpyHostToDevice, ctx.stream));
        GpuArena hc_arena;
        hc_arena.init(4ULL * 1024 * 1024);
        QuantLinearWeight hw_fp8;
        ASSERT_TRUE(fp8_qb->quantize_from_bf16_device(d_hw, HN, HK, hc_arena, hw_fp8, ctx.stream));
        launch_bf16_linear(ctx.cublas, d_hx, d_hw, d_hy_ref, HM, HN, HK, ctx.stream, false);
        launch_quant_linear(ctx.cublas, d_hx, hw_fp8, d_hy_fp8, d_splitk, d_deq, HM, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        std::vector<__nv_bfloat16> y_ref(HM * HN), y_fp8(HM * HN);
        CUDA_CHECK(cudaMemcpy(y_ref.data(), d_hy_ref, y_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_fp8.data(), d_hy_fp8, y_fp8.size() * 2, cudaMemcpyDeviceToHost));
        double err = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            double r = __bfloat162float(y_ref[i]), f = __bfloat162float(y_fp8[i]);
            ASSERT_FALSE(std::isnan(f));
            err += (r - f) * (r - f);
            ref_sq += r * r;
        }
        EXPECT_LT(std::sqrt(err / (ref_sq + 1e-12)), 0.035);
        hc_arena.release();
        cudaFree(d_hw); cudaFree(d_hx); cudaFree(d_hy_ref); cudaFree(d_hy_fp8);
    }

    // 3) Verify zero-copy cudaHostAllocMapped embed_tokens matches GPU VRAM bit-for-bit inside CUDA Graph!
    constexpr int V_SMALL = 64;
    constexpr int H = Qwen4Config::HIDDEN_SIZE;
    constexpr int T_EMB = 8;
    __nv_bfloat16* h_emb_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_emb_pinned, (size_t)V_SMALL * H * sizeof(__nv_bfloat16), cudaHostAllocMapped));
    for (size_t i = 0; i < (size_t)V_SMALL * H; ++i) {
        h_emb_pinned[i] = __float2bfloat16(0.25f * sinf(static_cast<float>(i + 1) * 0.031f));
    }
    void* mapped_dev_ptr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped_dev_ptr, h_emb_pinned, 0));

    __nv_bfloat16 *d_emb_gpu = nullptr, *d_hc_gpu = nullptr, *d_hc_host = nullptr;
    int32_t* d_toks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_emb_gpu, (size_t)V_SMALL * H * 2));
    CUDA_CHECK(cudaMalloc(&d_hc_gpu, (size_t)T_EMB * Qwen4Config::HC_HIDDEN_SIZE * 2));
    CUDA_CHECK(cudaMalloc(&d_hc_host, (size_t)T_EMB * Qwen4Config::HC_HIDDEN_SIZE * 2));
    CUDA_CHECK(cudaMalloc(&d_toks, T_EMB * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_emb_gpu, h_emb_pinned, (size_t)V_SMALL * H * 2, cudaMemcpyHostToDevice, ctx.stream));
    int32_t h_toks[T_EMB] = {0, 7, 15, 23, 31, 42, 55, 63};
    CUDA_CHECK(cudaMemcpyAsync(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice, ctx.stream));

    qwen4_embed_repeat_hc_launch(d_toks, d_emb_gpu, d_hc_gpu, T_EMB, ctx.stream);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeGlobal));
    qwen4_embed_repeat_hc_launch(d_toks, static_cast<const __nv_bfloat16*>(mapped_dev_ptr), d_hc_host, T_EMB, ctx.stream);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<uint16_t> out_gpu((size_t)T_EMB * Qwen4Config::HC_HIDDEN_SIZE), out_host(out_gpu.size());
    CUDA_CHECK(cudaMemcpy(out_gpu.data(), d_hc_gpu, out_gpu.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_host.data(), d_hc_host, out_host.size() * 2, cudaMemcpyDeviceToHost));
    EXPECT_EQ(out_gpu, out_host);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaFree(d_toks); cudaFree(d_hc_host); cudaFree(d_hc_gpu); cudaFree(d_emb_gpu);
    cudaFreeHost(h_emb_pinned);
    cudaFree(d_splitk); cudaFree(d_deq); cudaFree(d_stage); cudaFreeHost(h_stage);
    cudaFree(d_w_full);
    arena_chunked.release();
    arena_full.release();
    ctx.destroy();
}

TEST(Qwen4KernelTest, QsaSelectTopkChunked512K) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();

    // Virtual 512K context (524,288 tokens = 32,768 KV blocks = 131,072 compression groups)
    // backed by just 2 physical KV blocks (blk 0 = zeros, blk 1 = planted high-score key).
    constexpr int B = 2;
    constexpr int Q_LEN = 4;
    constexpr int SEQ_LEN = 524288;
    constexpr int MAX_BLKS = SEQ_LEN / Qwen4Config::KV_BLOCK_SIZE; // 32,768
    constexpr int STRIDE = SEQ_LEN / Qwen4Config::INDEX_COMPRESS_RATIO; // 131,072
    constexpr int PLANTED_BLK_0 = 20000; // groups 80,000..80,003 (> 262K!)
    constexpr int PLANTED_BLK_1 = 32700; // groups 130,800..130,803 (> 512K-1K!)

    // Physical index_k_cache: [2 blocks, 4 groups, 128] BF16
    std::vector<__nv_bfloat16> h_idx_k(2 * 4 * 128, __float2bfloat16(0.0f));
    for (int g = 0; g < 4; ++g) {
        for (int d = 0; d < 128; ++d) {
            h_idx_k[(1 * 4 + g) * 128 + d] = __float2bfloat16(2.0f);
        }
    }
    // Query iq: [B * Q_LEN, 4 heads, 128] BF16 = all 1.0f
    std::vector<__nv_bfloat16> h_iq((size_t)B * Q_LEN * 4 * 128, __float2bfloat16(1.0f));
    std::vector<int32_t> h_bt((size_t)B * MAX_BLKS, 0);
    h_bt[0 * MAX_BLKS + PLANTED_BLK_0] = 1;
    h_bt[1 * MAX_BLKS + PLANTED_BLK_1] = 1;
    std::vector<int32_t> h_pos(B * Q_LEN);
    for (int b = 0; b < B; ++b) {
        for (int q = 0; q < Q_LEN; ++q) {
            h_pos[b * Q_LEN + q] = SEQ_LEN - Q_LEN + q;
        }
    }

    __nv_bfloat16 *d_idx_k = nullptr, *d_iq = nullptr;
    int32_t *d_bt = nullptr, *d_pos = nullptr, *d_topg = nullptr;
    float* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_idx_k, h_idx_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_topg, (size_t)B * Q_LEN * Qwen4Config::INDEX_GROUP_BUDGET * 4));
    // Allocate score scratch for exactly 1 sequence (Q_LEN * STRIDE floats) to force multi-chunk b_chunk=1!
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)Q_LEN * STRIDE * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_idx_k, h_idx_k.data(), h_idx_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));

    // Mirror Qwen4Model::forward_decode sequence-chunked launch with b_chunk = 1
    for (int b_off = 0; b_off < B; ++b_off) {
        int q_off = b_off * Q_LEN;
        qwen4_qsa_select_topk_groups_launch(
            d_iq + (size_t)q_off * Qwen4Config::INDEX_Q_HEADS * 128,
            d_idx_k,
            d_bt + (size_t)b_off * MAX_BLKS,
            nullptr,
            d_pos + q_off,
            d_scores,
            d_topg + (size_t)q_off * Qwen4Config::INDEX_GROUP_BUDGET,
            Q_LEN, Q_LEN, MAX_BLKS, STRIDE, ctx.stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<int32_t> topg((size_t)B * Q_LEN * Qwen4Config::INDEX_GROUP_BUDGET);
    CUDA_CHECK(cudaMemcpy(topg.data(), d_topg, topg.size() * 4, cudaMemcpyDeviceToHost));

    auto has_group = [&](int row, int target_g) {
        const int32_t* p = topg.data() + (size_t)row * Qwen4Config::INDEX_GROUP_BUDGET;
        return std::binary_search(p, p + Qwen4Config::INDEX_GROUP_BUDGET, target_g);
    };
    for (int q = 0; q < Q_LEN; ++q) {
        for (int g = 0; g < 4; ++g) {
            EXPECT_TRUE(has_group(0 * Q_LEN + q, PLANTED_BLK_0 * 4 + g));
            EXPECT_FALSE(has_group(0 * Q_LEN + q, PLANTED_BLK_1 * 4 + g));
            EXPECT_TRUE(has_group(1 * Q_LEN + q, PLANTED_BLK_1 * 4 + g));
            EXPECT_FALSE(has_group(1 * Q_LEN + q, PLANTED_BLK_0 * 4 + g));
        }
    }

    cudaFree(d_scores); cudaFree(d_topg); cudaFree(d_pos);
    cudaFree(d_bt); cudaFree(d_iq); cudaFree(d_idx_k);
    ctx.destroy();
}

// ============================================================================
// Muse Glimmer 1.5 Kernel Verification:
//   - Weightless RMSNormed embedding lookup
//   - 3-in-1 fused post-norm (1+w, eps=1e-8) + residual add + next pre-norm (1+w & plain w)
//   - QKV prep + weightless QK norm (* qk_scale) + RoPE & NoPE
//   - Global paged BF16 FA-2 prefill + GQA-16x packed split-K FlashDecoding with fused sigmoid gate
//   - Local SWA-32 multi-chunk prefill (chunk0=48 > W=32, chunk1=32) + SWA decode with fused gate
//   - Final logit softcap: T * tanh(x * mult / T)
// ============================================================================
TEST(MuseGlimmerKernelTest, NormsRopeGlobalAndSwaAttentionAndSoftcap) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto to_bf16 = [](float x) { return __float2bfloat16(x); };
    auto from_bf16 = [](__nv_bfloat16 x) { return __bfloat162float(x); };
    auto det = [](int i, float scale = 0.25f) {
        return scale * sinf((float)i * 0.137f + 0.31f);
    };

    // 1) Normed embedding lookup + fused post_norm_add_next_norm + logit softcap
    {
        constexpr int H = 512;
        constexpr int V = 64;
        constexpr int T = 4;
        constexpr float EPS = 1e-5f;
        constexpr float POST_EPS = 1e-8f;
        std::vector<__nv_bfloat16> h_emb(V * H), h_sub(T * H), h_pw(H), h_nw(H);
        for (int i = 0; i < V * H; ++i) h_emb[i] = to_bf16(det(i, 0.5f));
        for (int i = 0; i < T * H; ++i) h_sub[i] = to_bf16(det(i + 17, 0.3f));
        for (int i = 0; i < H; ++i) { h_pw[i] = to_bf16(det(i + 3, 0.1f)); h_nw[i] = to_bf16(det(i + 9, 0.2f)); }
        std::vector<int32_t> h_ids = {3, 17, 0, 63};

        int32_t* d_ids = nullptr;
        __nv_bfloat16 *d_emb = nullptr, *d_res = nullptr, *d_sub = nullptr, *d_pw = nullptr, *d_nw = nullptr, *d_next = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids, T * 4));
        CUDA_CHECK(cudaMalloc(&d_emb, V * H * 2));
        CUDA_CHECK(cudaMalloc(&d_res, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_sub, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_pw, H * 2));
        CUDA_CHECK(cudaMalloc(&d_nw, H * 2));
        CUDA_CHECK(cudaMalloc(&d_next, T * H * 2));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), V * H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), T * H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice));

        launch_muse_normed_embed_lookup(d_ids, d_emb, d_res, T, H, V, EPS, st);
        launch_muse_post_norm_add_next_norm(d_sub, d_res, d_pw, d_nw, d_next, T, H, POST_EPS, EPS, false, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_res(T * H), got_next(T * H);
        CUDA_CHECK(cudaMemcpy(got_res.data(), d_res, T * H * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_next.data(), d_next, T * H * 2, cudaMemcpyDeviceToHost));

        float max_err_res = 0.0f, max_err_next = 0.0f;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int c = 0; c < H; ++c) { double v = from_bf16(h_emb[h_ids[t] * H + c]); ss += v * v; }
            double inv_e = 1.0 / sqrt(ss / H + EPS);
            std::vector<float> r(H);
            for (int c = 0; c < H; ++c) r[c] = from_bf16(to_bf16((float)(from_bf16(h_emb[h_ids[t] * H + c]) * inv_e)));

            double ssp = 0.0;
            for (int c = 0; c < H; ++c) { double v = from_bf16(h_sub[t * H + c]); ssp += v * v; }
            double inv_p = 1.0 / sqrt(ssp / H + POST_EPS);
            double ssn = 0.0;
            for (int c = 0; c < H; ++c) {
                float p = from_bf16(to_bf16((float)(from_bf16(h_sub[t * H + c]) * inv_p * (1.0 + from_bf16(h_pw[c])))));
                r[c] = from_bf16(to_bf16(r[c] + p));
                max_err_res = std::max(max_err_res, fabsf(r[c] - from_bf16(got_res[t * H + c])));
                ssn += (double)r[c] * r[c];
            }
            double inv_n = 1.0 / sqrt(ssn / H + EPS);
            for (int c = 0; c < H; ++c) {
                float nxt = from_bf16(to_bf16((float)(r[c] * inv_n * from_bf16(h_nw[c]))));
                max_err_next = std::max(max_err_next, fabsf(nxt - from_bf16(got_next[t * H + c])));
            }
        }
        EXPECT_LT(max_err_res, 2e-2f);
        EXPECT_LT(max_err_next, 2e-2f);

        // Softcap check
        launch_muse_logit_softcap(d_next, T, H, 0.19611613513818404f, 20.0f, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> got_sc(T * H);
        CUDA_CHECK(cudaMemcpy(got_sc.data(), d_next, T * H * 2, cudaMemcpyDeviceToHost));
        float max_sc_err = 0.0f;
        for (int i = 0; i < T * H; ++i) {
            float ref = 20.0f * tanhf(from_bf16(got_next[i]) * (0.19611613513818404f / 20.0f));
            max_sc_err = std::max(max_sc_err, fabsf(ref - from_bf16(got_sc[i])));
        }
        EXPECT_LT(max_sc_err, 2e-2f);

        cudaFree(d_ids); cudaFree(d_emb); cudaFree(d_res);
        cudaFree(d_sub); cudaFree(d_pw); cudaFree(d_nw); cudaFree(d_next);
    }

    // 2) Global Paged BF16 & Local SWA-32 Multi-Chunk Prefill + Decode FlashAttention-2 / FlashDecoding (GQA 32:2 = 16x)
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_swa = (mode == 1);
        const bool apply_rope = is_swa;
        constexpr int NQ = 32, NKV = 2, D = 128, W = 32;
        constexpr int Q_DIM = NQ * D, KV_DIM = NKV * D, QKVG_DIM = 2 * Q_DIM + 2 * KV_DIM;
        constexpr int CHUNK0 = 48; // > W=32 to exercise SWA ring-buffer safety!
        constexpr int CHUNK1 = 32;
        constexpr int DEC_STEPS = 4;
        constexpr int TOTAL_LEN = CHUNK0 + CHUNK1 + DEC_STEPS; // 84 tokens
        constexpr float EPS = 1e-5f;
        constexpr float QK_SCALE = 3.87f;

        std::vector<__nv_bfloat16> h_qkvg(TOTAL_LEN * QKVG_DIM);
        for (size_t i = 0; i < h_qkvg.size(); ++i) h_qkvg[i] = to_bf16(det((int)i + mode * 1009, 0.25f));

        // CPU reference Q, K, V, Gate, and exact causal/SWA attention
        std::vector<float> ref_cos(TOTAL_LEN * 64), ref_sin(TOTAL_LEN * 64);
        for (int pos = 0; pos < TOTAL_LEN; ++pos) {
            for (int i = 0; i < 64; ++i) {
                double ang = (double)pos * pow(500000.0, -2.0 * i / 128.0);
                ref_cos[pos * 64 + i] = (float)cos(ang);
                ref_sin[pos * 64 + i] = (float)sin(ang);
            }
        }
        std::vector<float> ref_q(TOTAL_LEN * Q_DIM), ref_k(TOTAL_LEN * KV_DIM), ref_v(TOTAL_LEN * KV_DIM);
        for (int t = 0; t < TOTAL_LEN; ++t) {
            const __nv_bfloat16* row = &h_qkvg[(size_t)t * QKVG_DIM];
            for (int h = 0; h < NQ; ++h) {
                double ss = 0.0;
                for (int d = 0; d < D; ++d) { double v = from_bf16(row[h * D + d]); ss += v * v; }
                double inv = 1.0 / sqrt(ss / D + EPS);
                float tmp[D];
                for (int d = 0; d < D; ++d) tmp[d] = from_bf16(to_bf16((float)(from_bf16(row[h * D + d]) * inv))) * QK_SCALE;
                for (int d = 0; d < 64; ++d) {
                    float a = tmp[d], b = tmp[d + 64];
                    if (apply_rope) {
                        float c = ref_cos[t * 64 + d], s = ref_sin[t * 64 + d];
                        ref_q[(t * NQ + h) * D + d] = a * c - b * s;
                        ref_q[(t * NQ + h) * D + d + 64] = b * c + a * s;
                    } else {
                        ref_q[(t * NQ + h) * D + d] = a;
                        ref_q[(t * NQ + h) * D + d + 64] = b;
                    }
                }
            }
            for (int h = 0; h < NKV; ++h) {
                double ss = 0.0;
                for (int d = 0; d < D; ++d) { double v = from_bf16(row[Q_DIM + h * D + d]); ss += v * v; }
                double inv = 1.0 / sqrt(ss / D + EPS);
                float tmp[D];
                for (int d = 0; d < D; ++d) {
                    tmp[d] = from_bf16(to_bf16((float)(from_bf16(row[Q_DIM + h * D + d]) * inv)));
                    ref_v[(t * NKV + h) * D + d] = from_bf16(row[Q_DIM + KV_DIM + h * D + d]);
                }
                for (int d = 0; d < 64; ++d) {
                    float a = tmp[d], b = tmp[d + 64];
                    if (apply_rope) {
                        float c = ref_cos[t * 64 + d], s = ref_sin[t * 64 + d];
                        ref_k[(t * NKV + h) * D + d] = a * c - b * s;
                        ref_k[(t * NKV + h) * D + d + 64] = b * c + a * s;
                    } else {
                        ref_k[(t * NKV + h) * D + d] = a;
                        ref_k[(t * NKV + h) * D + d + 64] = b;
                    }
                }
            }
        }

        auto cpu_attn_at = [&](int q_pos, int qh) {
            int kvh = qh / (NQ / NKV);
            int k_lo = is_swa ? std::max(0, q_pos - (W - 1)) : 0;
            std::vector<double> scores(q_pos - k_lo + 1);
            double mx = -1e30;
            const double sc = 1.0 / sqrt((double)D);
            for (int k = k_lo; k <= q_pos; ++k) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += (double)ref_q[(q_pos * NQ + qh) * D + d] * (double)ref_k[(k * NKV + kvh) * D + d];
                }
                scores[k - k_lo] = dot * sc;
                mx = std::max(mx, scores[k - k_lo]);
            }
            double denom = 0.0;
            for (auto& v : scores) { v = exp(v - mx); denom += v; }
            std::vector<float> out(D, 0.0f);
            for (int k = k_lo; k <= q_pos; ++k) {
                double w = scores[k - k_lo] / denom;
                for (int d = 0; d < D; ++d) out[d] += (float)(w * ref_v[(k * NKV + kvh) * D + d]);
            }
            const __nv_bfloat16* gptr = &h_qkvg[(size_t)q_pos * QKVG_DIM + Q_DIM + 2 * KV_DIM + qh * D];
            for (int d = 0; d < D; ++d) {
                float gv = from_bf16(gptr[d]);
                out[d] *= 1.0f / (1.0f + expf(-gv));
            }
            return out;
        };

        // GPU allocations
        float *d_cos = nullptr, *d_sin = nullptr, *d_sk_out = nullptr, *d_sk_lse = nullptr;
        __nv_bfloat16 *d_qkvg = nullptr, *d_q = nullptr, *d_ktmp = nullptr, *d_vtmp = nullptr, *d_out = nullptr;
        __nv_bfloat16 *d_gk = nullptr, *d_gv = nullptr, *d_sk = nullptr, *d_sv = nullptr;
        int32_t *d_pos = nullptr, *d_slots = nullptr, *d_bt = nullptr, *d_cu = nullptr, *d_kvlen = nullptr, *d_ss = nullptr;

        constexpr int NUM_BLKS = 16;
        CUDA_CHECK(cudaMalloc(&d_cos, TOTAL_LEN * 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_sin, TOTAL_LEN * 64 * 4));
        launch_init_rope_table(d_cos, d_sin, TOTAL_LEN, 128, 500000.0f, st);
        CUDA_CHECK(cudaMalloc(&d_qkvg, (size_t)TOTAL_LEN * QKVG_DIM * 2));
        CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg.data(), (size_t)TOTAL_LEN * QKVG_DIM * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)TOTAL_LEN * Q_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_ktmp, (size_t)TOTAL_LEN * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_vtmp, (size_t)TOTAL_LEN * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)TOTAL_LEN * Q_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_gk, (size_t)NUM_BLKS * 16 * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_gv, (size_t)NUM_BLKS * 16 * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_sk, (size_t)2 * W * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_sv, (size_t)2 * W * KV_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_sk_out, (size_t)NQ * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_sk_lse, (size_t)NQ * 64 * 2 * 4));
        CUDA_CHECK(cudaMalloc(&d_pos, TOTAL_LEN * 4));
        CUDA_CHECK(cudaMalloc(&d_slots, TOTAL_LEN * 4));
        CUDA_CHECK(cudaMalloc(&d_bt, NUM_BLKS * 4));
        CUDA_CHECK(cudaMalloc(&d_cu, 8));
        CUDA_CHECK(cudaMalloc(&d_kvlen, 4));
        CUDA_CHECK(cudaMalloc(&d_ss, 4));

        // Permuted block table to verify paged addressing
        int32_t h_bt[NUM_BLKS];
        for (int i = 0; i < NUM_BLKS; ++i) h_bt[i] = (NUM_BLKS - 1 - i);
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt, sizeof(h_bt), cudaMemcpyHostToDevice));
        int32_t h_ss = 1; // test non-zero state slot
        CUDA_CHECK(cudaMemcpy(d_ss, &h_ss, 4, cudaMemcpyHostToDevice));

        auto run_prefill_chunk = [&](int off, int len) {
            std::vector<int32_t> hp(len), hs(len);
            for (int i = 0; i < len; ++i) {
                int p = off + i;
                hp[i] = p;
                hs[i] = h_bt[p / 16] * 16 + (p % 16);
            }
            int32_t h_cu[2] = {0, len};
            int32_t h_kv = off + len;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, hp.data(), len * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, hs.data(), len * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_cu, h_cu, 8, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &h_kv, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            const __nv_bfloat16* qkvg_c = d_qkvg + (size_t)off * QKVG_DIM;
            __nv_bfloat16* out_c = d_out + (size_t)off * Q_DIM;
            launch_muse_qkv_prep_and_kv_write(
                qkvg_c, d_cos, d_sin, d_pos, d_slots, d_ss, d_q,
                is_swa ? nullptr : d_gk, is_swa ? nullptr : d_gv,
                is_swa ? d_sk : nullptr, is_swa ? d_sv : nullptr,
                is_swa ? d_ktmp : nullptr, is_swa ? d_vtmp : nullptr,
                len, 1, NQ, NKV, W, EPS, QK_SCALE, apply_rope, is_swa, st);
            launch_muse_attn_prefill_bf16(
                d_q, qkvg_c + Q_DIM + 2 * KV_DIM, QKVG_DIM,
                is_swa ? nullptr : d_gk, is_swa ? nullptr : d_gv,
                is_swa ? d_sk : nullptr, is_swa ? d_sv : nullptr,
                is_swa ? d_ktmp : nullptr, is_swa ? d_vtmp : nullptr,
                d_bt, d_cu, d_kvlen, d_ss, out_c,
                1, len, NUM_BLKS, NQ, NKV, W, is_swa, st);
            if (is_swa) {
                launch_muse_swa_commit_prefill(
                    d_ktmp, d_vtmp, d_pos, d_cu, d_ss, d_sk, d_sv, 1, len, NKV, W, st);
            }
        };

        run_prefill_chunk(0, CHUNK0);
        run_prefill_chunk(CHUNK0, CHUNK1);

        // Decode steps
        for (int step = 0; step < DEC_STEPS; ++step) {
            int p = CHUNK0 + CHUNK1 + step;
            int32_t sl = h_bt[p / 16] * 16 + (p % 16);
            int32_t kvl = p + 1;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_slots, &sl, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_kvlen, &kvl, 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            const __nv_bfloat16* qkvg_t = d_qkvg + (size_t)p * QKVG_DIM;
            __nv_bfloat16* out_t = d_out + (size_t)p * Q_DIM;
            launch_muse_qkv_prep_and_kv_write(
                qkvg_t, d_cos, d_sin, d_pos, d_slots, d_ss, d_q,
                is_swa ? nullptr : d_gk, is_swa ? nullptr : d_gv,
                is_swa ? d_sk : nullptr, is_swa ? d_sv : nullptr,
                nullptr, nullptr, 1, 1, NQ, NKV, W, EPS, QK_SCALE, apply_rope, is_swa, st);
            launch_muse_attn_decode_bf16(
                d_q, qkvg_t + Q_DIM + 2 * KV_DIM, QKVG_DIM,
                is_swa ? nullptr : d_gk, is_swa ? nullptr : d_gv,
                is_swa ? d_sk : nullptr, is_swa ? d_sv : nullptr,
                nullptr, nullptr, d_bt, d_kvlen, d_ss, out_t,
                d_sk_out, d_sk_lse, 1, 1, NUM_BLKS, 128, NQ, NKV, W, is_swa, true, st);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_out(TOTAL_LEN * Q_DIM);
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        int worst_pos = -1, worst_qh = -1, worst_d = -1;
        float worst_ref = 0.0f, worst_got = 0.0f;
        for (int pos : {0, 15, 31, 32, 47, 48, 63, 79, 80, 83}) {
            for (int qh : {0, 15, 16, 31}) {
                auto ref = cpu_attn_at(pos, qh);
                for (int d = 0; d < D; ++d) {
                    float g = from_bf16(got_out[(pos * NQ + qh) * D + d]);
                    float e = fabsf(ref[d] - g);
                    if (e > max_err) {
                        max_err = e; worst_pos = pos; worst_qh = qh; worst_d = d;
                        worst_ref = ref[d]; worst_got = g;
                    }
                }
            }
        }
        EXPECT_LT(max_err, 2.5e-2f) << "Failed for mode=" << (is_swa ? "SWA" : "Global")
            << " worst=(pos=" << worst_pos << ", qh=" << worst_qh << ", d=" << worst_d
            << ", ref=" << worst_ref << ", got=" << worst_got << ")";

        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_qkvg); cudaFree(d_q);
        cudaFree(d_ktmp); cudaFree(d_vtmp); cudaFree(d_out);
        cudaFree(d_gk); cudaFree(d_gv); cudaFree(d_sk); cudaFree(d_sv);
        cudaFree(d_sk_out); cudaFree(d_sk_lse);
        cudaFree(d_pos); cudaFree(d_slots); cudaFree(d_bt);
        cudaFree(d_cu); cudaFree(d_kvlen); cudaFree(d_ss);
    }

    ctx.destroy();
}

TEST(MuseGlimmerKernelTest, Nvfp4GemmSplitKMultiMTAndFusedEmbedAndDFlashB16) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    muse_nvfp4_ensure_scratch();
    cudaStream_t st = ctx.stream;

    auto prng_u = [](uint32_t s) -> uint32_t {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return s;
    };

    // 1) Packed NVFP4 GEMM across Split-K + M_TILES=1,2,4 (T=1, 8, 16, 32) and normal vs subnormal scales!
    constexpr int N = 256;
    constexpr int K = 2048; // KT=32 -> exercises Split-K!
    std::vector<uint8_t> h_raw_u8((size_t)N * (K / 2));
    std::vector<uint8_t> h_raw_sc((size_t)N * (K / 16));
    std::vector<float> h_tile_s2(N / 16);
    for (size_t i = 0; i < h_raw_u8.size(); ++i) h_raw_u8[i] = (uint8_t)(prng_u((uint32_t)i + 17u) & 0xFFu);
    for (int t = 0; t < N / 16; ++t) h_tile_s2[t] = (t < N / 32) ? 0.015f : 0.025f;

    uint8_t *d_raw_u8 = nullptr, *d_raw_sc = nullptr, *d_pk_u8 = nullptr, *d_pk_sc = nullptr;
    float* d_ts2 = nullptr;
    __nv_bfloat16* d_deq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw_u8, h_raw_u8.size()));
    CUDA_CHECK(cudaMalloc(&d_raw_sc, h_raw_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_pk_u8, h_raw_u8.size()));
    CUDA_CHECK(cudaMalloc(&d_pk_sc, h_raw_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_ts2, h_tile_s2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_deq, (size_t)N * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpyAsync(d_raw_u8, h_raw_u8.data(), h_raw_u8.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_ts2, h_tile_s2.data(), h_tile_s2.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    for (bool all_normal : {true, false}) {
        for (size_t i = 0; i < h_raw_sc.size(); ++i) {
            uint32_t r = prng_u((uint32_t)i + (all_normal ? 101u : 707u));
            h_raw_sc[i] = all_normal ? (uint8_t)(0x20u + (r % 0x30u)) : (uint8_t)((r % 3 == 0) ? (r % 8u) : (0x20u + (r % 0x30u)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_raw_sc, h_raw_sc.data(), h_raw_sc.size(), cudaMemcpyHostToDevice, st));
        qwen4_pack_nvfp4_u8_mma_launch(d_raw_u8, d_pk_u8, N, K, st);
        qwen4_pack_nvfp4_scale_mma_launch(d_raw_sc, d_pk_sc, N, K, st, nullptr);

        // Reference dequant per half (matching 2 distinct tile_s2 values)
        const size_t KT = K / 64;
        qwen4_dequant_nvfp4_matrix_launch(d_pk_u8, d_pk_sc, h_tile_s2[0], d_deq, N / 2, K, st);
        qwen4_dequant_nvfp4_matrix_launch(
            d_pk_u8 + (size_t)(N / 32) * KT * 512,
            d_pk_sc + (size_t)(N / 32) * KT * 64,
            h_tile_s2[N / 32], d_deq + (size_t)(N / 2) * K, N / 2, K, st);

        for (int T : {1, 8, 16, 32}) {
            std::vector<__nv_bfloat16> h_x((size_t)T * K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                float v = ((float)(prng_u((uint32_t)(i + T * 997u)) & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f;
                // Also inject large activation (>8188) to verify X_SCALE=1.0f does NOT overflow FP16!
                if (i == 0) v = 12000.0f;
                h_x[i] = __float2bfloat16(v);
            }
            __nv_bfloat16 *d_x = nullptr, *d_y = nullptr, *d_ref = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_y, (size_t)T * N * 2));
            CUDA_CHECK(cudaMalloc(&d_ref, (size_t)T * N * 2));
            CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));

            launch_muse_nvfp4_gemm(d_x, d_pk_u8, d_pk_sc, d_ts2, d_y, T, N, K, all_normal, st);
            launch_bf16_linear(ctx.cublas, d_x, d_deq, d_ref, T, N, K, st, false);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> got((size_t)T * N), ref((size_t)T * N);
            CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref.data(), d_ref, ref.size() * 2, cudaMemcpyDeviceToHost));
            double sq_e = 0.0, sq_r = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
                ASSERT_FALSE(std::isnan(a));
                ASSERT_FALSE(std::isinf(a));
                sq_e += (a - b) * (a - b);
                sq_r += b * b;
            }
            EXPECT_LT(std::sqrt(sq_e / (sq_r + 1e-12)), 0.006)
                << "NVFP4 GEMM mismatch for T=" << T << " all_normal=" << all_normal;
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_ref);
        }
    }

    // 2) Fused normed NVFP4 embed lookup (including out-of-bounds token clamping!)
    {
        constexpr int V = 64, H = 512, T = 4;
        std::vector<int32_t> h_ids = {0, 7, 63, 99999}; // 99999 clamps to 0!
        int32_t* d_ids = nullptr;
        __nv_bfloat16 *d_raw_out = nullptr, *d_norm_out = nullptr, *d_ref_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids, T * 4));
        CUDA_CHECK(cudaMalloc(&d_raw_out, (size_t)T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_norm_out, (size_t)T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_ref_out, (size_t)T * H * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), T * 4, cudaMemcpyHostToDevice, st));

        launch_muse_nvfp4_embed_lookup(d_ids, d_raw_u8, d_raw_sc, 0.02f, d_raw_out, T, H, V, false, 1e-5f, st);
        launch_muse_nvfp4_embed_lookup(d_ids, d_raw_u8, d_raw_sc, 0.02f, d_norm_out, T, H, V, true, 1e-5f, st);
        std::vector<int32_t> h_iota = {0, 1, 2, 3};
        int32_t* d_iota = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iota, T * 4));
        CUDA_CHECK(cudaMemcpyAsync(d_iota, h_iota.data(), T * 4, cudaMemcpyHostToDevice, st));
        launch_muse_normed_embed_lookup(d_iota, d_raw_out, d_ref_out, T, H, T, 1e-5f, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint16_t> got((size_t)T * H), ref((size_t)T * H);
        CUDA_CHECK(cudaMemcpy(got.data(), d_norm_out, got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref.data(), d_ref_out, ref.size() * 2, cudaMemcpyDeviceToHost));
        EXPECT_EQ(got, ref);
        // Row 3 (clamped from 99999 -> 0) must equal Row 0!
        for (int c = 0; c < H; ++c) EXPECT_EQ(got[3 * H + c], got[c]);

        cudaFree(d_ids); cudaFree(d_iota);
        cudaFree(d_raw_out); cudaFree(d_norm_out); cudaFree(d_ref_out);
    }

    // 3) DFlash-2 bidirectional sliding-window attention with block_size = 16 (32Q / 8KV)
    {
        constexpr int B = 1, BLK = 16, NQ = 32, NKV = 8, D = 128;
        constexpr int QKV_DIM = NQ * D + 2 * NKV * D;
        constexpr int PREFIX = 48;
        std::vector<__nv_bfloat16> h_qkv((size_t)B * BLK * QKV_DIM);
        std::vector<__nv_bfloat16> h_kc((size_t)2048 * NKV * D, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_vc((size_t)2048 * NKV * D, __float2bfloat16(0.0f));
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 5u) & 0xFFu) / 128.0f - 1.0f) * 0.5f);
        for (int p = 0; p < PREFIX; ++p) {
            for (int c = 0; c < NKV * D; ++c) {
                h_kc[(size_t)p * NKV * D + c] = __float2bfloat16(((float)(prng_u((uint32_t)(p * 4096 + c + 11)) & 0xFFu) / 128.0f - 1.0f) * 0.5f);
                h_vc[(size_t)p * NKV * D + c] = __float2bfloat16(((float)(prng_u((uint32_t)(p * 4096 + c + 29)) & 0xFFu) / 128.0f - 1.0f) * 0.5f);
            }
        }
        __nv_bfloat16 *d_qkv = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
        float *d_so = nullptr, *d_sl = nullptr;
        int32_t *d_ds = nullptr, *d_pl = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * BLK * NQ * D * 2));
        CUDA_CHECK(cudaMalloc(&d_so, (size_t)B * BLK * NQ * 16 * D * 4));
        CUDA_CHECK(cudaMalloc(&d_sl, (size_t)B * BLK * NQ * 16 * 2 * 4));
        CUDA_CHECK(cudaMalloc(&d_ds, 4));
        CUDA_CHECK(cudaMalloc(&d_pl, 4));
        int32_t z = 0, pl = PREFIX;
        CUDA_CHECK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ds, &z, 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pl, &pl, 4, cudaMemcpyHostToDevice, st));

        launch_dflash_bidirectional_attn(d_qkv, d_kc, d_vc, d_ds, d_pl, d_out, d_so, d_sl, B, BLK, st, NQ, NKV, false);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got((size_t)B * BLK * NQ * D);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost));
        // Spot-check last token qi=15, head 31 vs exact CPU bidirectional softmax over PREFIX+BLK keys
        constexpr int qi = 15, qh = 31, kvh = qh / 4;
        const float scale = 1.0f / std::sqrt((float)D);
        const int tot = PREFIX + BLK;
        std::vector<float> scores(tot);
        float mx = -1e30f;
        for (int k = 0; k < tot; ++k) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                float qv = __bfloat162float(h_qkv[(size_t)qi * QKV_DIM + qh * D + d]);
                float kv = (k < PREFIX)
                    ? __bfloat162float(h_kc[((size_t)k * NKV + kvh) * D + d])
                    : __bfloat162float(h_qkv[(size_t)(k - PREFIX) * QKV_DIM + NQ * D + kvh * D + d]);
                dot += qv * kv;
            }
            scores[k] = dot * scale;
            mx = std::max(mx, scores[k]);
        }
        float lsum = 0.0f;
        for (float& s : scores) { s = std::exp(s - mx); lsum += s; }
        float max_err = 0.0f;
        for (int d = 0; d < D; ++d) {
            float ref = 0.0f;
            for (int k = 0; k < tot; ++k) {
                float vv = (k < PREFIX)
                    ? __bfloat162float(h_vc[((size_t)k * NKV + kvh) * D + d])
                    : __bfloat162float(h_qkv[(size_t)(k - PREFIX) * QKV_DIM + NQ * D + NKV * D + kvh * D + d]);
                ref += (scores[k] / lsum) * vv;
            }
            float g = __bfloat162float(got[((size_t)qi * NQ + qh) * D + d]);
            ASSERT_FALSE(std::isnan(g));
            max_err = std::max(max_err, std::fabs(ref - g));
        }
        EXPECT_LT(max_err, 1.5e-2f);

        cudaFree(d_qkv); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out);
        cudaFree(d_so); cudaFree(d_sl); cudaFree(d_ds); cudaFree(d_pl);
    }

    cudaFree(d_raw_u8); cudaFree(d_raw_sc); cudaFree(d_pk_u8); cudaFree(d_pk_sc);
    cudaFree(d_ts2); cudaFree(d_deq);
    ctx.destroy();
}

TEST(MuseGlimmerKernelTest, BlackwellFp4QuantizeAndMmaMatchesReference) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;
    muse_nvfp4_ensure_scratch();

    auto prng_u = [](uint32_t s) -> uint32_t {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return s;
    };

    // 1) Dynamic activation quantizer: BF16 -> NVFP4 E2M1 + UE4M3 + per-row FP32 scale2.
    //    Runs on ALL sm_80+ GPUs and verifies normal rows, all-zero row, tiny post-RMSNorm row,
    //    extreme outlier row (12000.0), and exact tie-to-even values against CPU reference.
    {
        constexpr int T = 5, K = 512;
        std::vector<__nv_bfloat16> h_x((size_t)T * K, __float2bfloat16(0.0f));
        for (int k = 0; k < K; ++k) {
            float u0 = ((float)(prng_u((uint32_t)(k * 17 + 3)) & 0xFFFFu) / 32768.0f - 1.0f);
            h_x[0 * K + k] = __float2bfloat16(u0 * 2.5f);              // normal activations
            h_x[1 * K + k] = __float2bfloat16(0.0f);                  // all-zero row
            h_x[2 * K + k] = __float2bfloat16(u0 * 1.5e-3f);          // tiny post-RMSNorm row
            h_x[3 * K + k] = __float2bfloat16(u0 * 1.25f);            // outlier row (modified below)
            static constexpr float kTies[8] = {0.25f, -0.75f, 1.25f, -1.75f, 2.5f, -3.5f, 5.0f, -6.0f};
            h_x[4 * K + k] = __float2bfloat16(kTies[k & 7]);          // exact E2M1 tie-to-even values
        }
        h_x[3 * K + 73] = __float2bfloat16(12000.0f);

        __nv_bfloat16* d_x = nullptr;
        uint8_t *d_u8 = nullptr, *d_sc = nullptr;
        float* d_s2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_u8, (size_t)T * (K / 2)));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)T * (K / 16)));
        CUDA_CHECK(cudaMalloc(&d_s2, (size_t)T * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));

        launch_muse_nvfp4_quantize_act(d_x, d_u8, d_sc, d_s2, T, K, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint8_t> h_u8((size_t)T * (K / 2));
        std::vector<uint8_t> h_sc((size_t)T * (K / 16));
        std::vector<float> h_s2(T);
        CUDA_CHECK(cudaMemcpy(h_u8.data(), d_u8, h_u8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sc.data(), d_sc, h_sc.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_s2.data(), d_s2, h_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int t = 0; t < T; ++t) {
            float row_amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                row_amax = std::max(row_amax, std::fabs(__bfloat162float(h_x[(size_t)t * K + k])));
            }
            const float ref_s2 = (row_amax > 0.0f) ? (row_amax / (6.0f * 448.0f)) : 0.0f;
            ASSERT_FALSE(std::isnan(h_s2[t]) || std::isinf(h_s2[t]));
            if (row_amax == 0.0f) {
                EXPECT_FLOAT_EQ(h_s2[t], 0.0f);
                for (int g = 0; g < K / 16; ++g) EXPECT_EQ(h_sc[(size_t)t * (K / 16) + g], 0u);
                for (int b = 0; b < K / 2; ++b) EXPECT_EQ(h_u8[(size_t)t * (K / 2) + b], 0u);
                continue;
            }
            EXPECT_NEAR(h_s2[t], ref_s2, std::max(1e-7f, ref_s2 * 1e-5f)) << "row=" << t;

            double dot = 0.0, nx = 0.0, nq = 0.0;
            for (int g = 0; g < K / 16; ++g) {
                const uint8_t sc_byte = h_sc[(size_t)t * (K / 16) + g];
                ASSERT_LE(sc_byte, 0x7Eu) << "UE4M3 scale must never be NaN/negative";
                const float blk_scale = e4m3_byte_to_float(sc_byte) * h_s2[t];
                for (int i = 0; i < 16; ++i) {
                    const uint8_t packed = h_u8[(size_t)t * (K / 2) + g * 8 + (i >> 1)];
                    const uint8_t nib = (i & 1) ? static_cast<uint8_t>(packed >> 4) : static_cast<uint8_t>(packed & 0xFu);
                    const float qv = e2m1_nibble_to_float(nib) * blk_scale;
                    const float xv = __bfloat162float(h_x[(size_t)t * K + g * 16 + i]);
                    ASSERT_FALSE(std::isnan(qv) || std::isinf(qv));
                    dot += (double)xv * qv;
                    nx += (double)xv * xv;
                    nq += (double)qv * qv;
                }
            }
            const double cos_sim = dot / (std::sqrt(nx * nq) + 1e-18);
            EXPECT_GT(cos_sim, 0.990) << "quantized activation reconstruction cosine too low for row=" << t;
        }

        cudaFree(d_x); cudaFree(d_u8); cudaFree(d_sc); cudaFree(d_s2);
    }

    // 2) m16n8k64 weight packing parity + W4A16 fallback GEMM on m16n8k64 layout + native sm_120a/sm_121a FP4 MMA.
    auto test_shape = [&](int N, int K, const std::vector<int>& ts, bool check_graph) {
        std::vector<uint8_t> h_raw_u8((size_t)N * (K / 2));
        std::vector<uint8_t> h_raw_sc((size_t)N * (K / 16));
        for (size_t i = 0; i < h_raw_u8.size(); ++i) {
            h_raw_u8[i] = static_cast<uint8_t>(prng_u((uint32_t)i + 301u) & 0xFFu);
        }
        for (size_t i = 0; i < h_raw_sc.size(); ++i) {
            // Normal positive FP8 E4M3 codes in [0x20..0x48] (never NaN 0x7F).
            h_raw_sc[i] = static_cast<uint8_t>(0x20u + (prng_u((uint32_t)i + 701u) % 41u));
        }
        std::vector<float> h_ts2((size_t)(N / 16));
        for (int nt = 0; nt < N / 16; ++nt) {
            h_ts2[nt] = (nt < (N / 32)) ? 0.015f : 0.025f;
        }

        uint8_t *d_raw_u8 = nullptr, *d_raw_sc = nullptr;
        uint8_t *d_pk_sm80 = nullptr, *d_pk_m16 = nullptr, *d_pk_sc = nullptr;
        float* d_ts2 = nullptr;
        __nv_bfloat16 *d_deq_sm80 = nullptr, *d_deq_m16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw_u8, h_raw_u8.size()));
        CUDA_CHECK(cudaMalloc(&d_raw_sc, h_raw_sc.size()));
        CUDA_CHECK(cudaMalloc(&d_pk_sm80, h_raw_u8.size()));
        CUDA_CHECK(cudaMalloc(&d_pk_m16, h_raw_u8.size()));
        CUDA_CHECK(cudaMalloc(&d_pk_sc, h_raw_sc.size()));
        CUDA_CHECK(cudaMalloc(&d_ts2, h_ts2.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_deq_sm80, (size_t)N * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_deq_m16, (size_t)N * K * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemcpyAsync(d_raw_u8, h_raw_u8.data(), h_raw_u8.size(), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_raw_sc, h_raw_sc.data(), h_raw_sc.size(), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ts2, h_ts2.data(), h_ts2.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        qwen4_pack_nvfp4_u8_mma_launch(d_raw_u8, d_pk_sm80, N, K, st);
        muse_pack_nvfp4_u8_m16n8k64_launch(d_raw_u8, d_pk_m16, N, K, st);
        qwen4_pack_nvfp4_scale_mma_launch(d_raw_sc, d_pk_sc, N, K, st);

        // Verify m16n8k64 packer + dequant matches sm_80 packer + dequant bit-for-bit on a uniform scale2.
        qwen4_dequant_nvfp4_matrix_launch(d_pk_sm80, d_pk_sc, 0.02f, d_deq_sm80, N, K, st);
        muse_dequant_nvfp4_m16n8k64_launch(d_pk_m16, d_pk_sc, 0.02f, d_deq_m16, N, K, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        {
            std::vector<uint16_t> a((size_t)N * K), b((size_t)N * K);
            CUDA_CHECK(cudaMemcpy(a.data(), d_deq_sm80, a.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_deq_m16, b.size() * 2, cudaMemcpyDeviceToHost));
            ASSERT_EQ(a, b) << "m16n8k64 weight packing/dequant mismatch vs sm_80 layout";
        }

        // Build per-tile-scaled BF16 reference weight matrix [N, K] on host -> device for cuBLAS reference.
        std::vector<__nv_bfloat16> h_w_ref((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            const float s2 = h_ts2[n >> 4];
            for (int k = 0; k < K; ++k) {
                const uint8_t b = h_raw_u8[(size_t)n * (K / 2) + (k >> 1)];
                const uint8_t nib = (k & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
                const float sc = e4m3_byte_to_float(h_raw_sc[(size_t)n * (K / 16) + (k >> 4)]) * s2;
                h_w_ref[(size_t)n * K + k] = __float2bfloat16(e2m1_nibble_to_float(nib) * sc);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_deq_m16, h_w_ref.data(), h_w_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));

        const int max_T = *std::max_element(ts.begin(), ts.end());
        std::vector<__nv_bfloat16> h_x_all((size_t)max_T * K);
        for (size_t i = 0; i < h_x_all.size(); ++i) {
            h_x_all[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 19u) & 0xFFFFu) / 32768.0f - 1.0f) * 1.25f);
        }
        __nv_bfloat16 *d_x = nullptr, *d_out_w4a16 = nullptr, *d_out_ref = nullptr, *d_out_bw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x_all.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_w4a16, (size_t)max_T * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)max_T * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_bw, (size_t)max_T * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_all.data(), h_x_all.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));

        auto compare_bf16 = [](const std::vector<__nv_bfloat16>& got,
                               const std::vector<__nv_bfloat16>& ref,
                               double* out_cos, double* out_rel_l2) {
            double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const float g = __bfloat162float(got[i]);
                const float r = __bfloat162float(ref[i]);
                ASSERT_FALSE(std::isnan(g) || std::isinf(g)) << "NaN/Inf at idx=" << i;
                dot += (double)g * r;
                ng += (double)g * g;
                nr += (double)r * r;
                const double d = (double)g - r;
                err2 += d * d;
            }
            *out_cos = dot / (std::sqrt(ng * nr) + 1e-18);
            *out_rel_l2 = std::sqrt(err2 / (nr + 1e-18));
        };

        std::vector<__nv_bfloat16> h_bw_t1_out;
        const bool can_run_sm120 = blackwell_fp4_compiled_for_device();

        for (int T : ts) {
            // BF16 cuBLAS reference: out[T, N] = x[T, K] @ W[N, K]^T
            launch_bf16_linear(ctx.cublas, d_x, d_deq_m16, d_out_ref, T, N, K, st, false);
            // Layout-2 W4A16 GEMM (runs on all sm_80..sm_121a)
            launch_muse_nvfp4_gemm_m16n8k64_w4a16(d_x, d_pk_m16, d_pk_sc, d_ts2, d_out_w4a16, T, N, K, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> got_w4a16((size_t)T * N), ref((size_t)T * N);
            CUDA_CHECK(cudaMemcpy(got_w4a16.data(), d_out_w4a16, got_w4a16.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, ref.size() * 2, cudaMemcpyDeviceToHost));

            double cos_w4 = 0.0, rel_w4 = 0.0;
            compare_bf16(got_w4a16, ref, &cos_w4, &rel_w4);
            EXPECT_LT(rel_w4, 0.008) << "m16n8k64 W4A16 mismatch at T=" << T << " N=" << N << " K=" << K;

            if (can_run_sm120) {
                // Exact W4A4 quantized oracle check: quantize x once, compute exact FP32 dot of
                // dequant(act_u8, act_scale, act_scale2) @ dequant(W)^T, and verify the native sm_120a
                // FP4 Tensor Core MMA matches to BF16 rounding precision (catches any lane/scale bug!).
                uint8_t *d_au8 = nullptr, *d_asc = nullptr;
                float* d_as2 = nullptr;
                CUDA_CHECK(cudaMalloc(&d_au8, (size_t)T * (K / 2)));
                CUDA_CHECK(cudaMalloc(&d_asc, (size_t)T * (K / 16)));
                CUDA_CHECK(cudaMalloc(&d_as2, (size_t)T * sizeof(float)));
                launch_muse_nvfp4_quantize_act(d_x, d_au8, d_asc, d_as2, T, K, st);
                launch_muse_nvfp4_gemm_sm120_quantized(d_au8, d_asc, d_as2, d_pk_m16, d_pk_sc, d_ts2, d_out_bw, T, N, K, st);
                CUDA_CHECK(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> got_bw((size_t)T * N);
                CUDA_CHECK(cudaMemcpy(got_bw.data(), d_out_bw, got_bw.size() * 2, cudaMemcpyDeviceToHost));

                // 1) vs BF16 reference (includes E2M1 activation quantization noise)
                double cos_bf16 = 0.0, rel_bf16 = 0.0;
                compare_bf16(got_bw, ref, &cos_bf16, &rel_bf16);
                EXPECT_GT(cos_bf16, 0.990) << "sm_120a FP4 MMA vs BF16 cos at T=" << T << " N=" << N << " K=" << K;
                EXPECT_LT(rel_bf16, 0.14) << "sm_120a FP4 MMA vs BF16 rel_L2 at T=" << T << " N=" << N << " K=" << K;

                // 2) vs exact quantized W4A4 FP32 reference (on first min(T, 16) rows to keep test fast)
                std::vector<uint8_t> h_au8((size_t)T * (K / 2)), h_asc((size_t)T * (K / 16));
                std::vector<float> h_as2(T);
                CUDA_CHECK(cudaMemcpy(h_au8.data(), d_au8, h_au8.size(), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_asc.data(), d_asc, h_asc.size(), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_as2.data(), d_as2, h_as2.size() * sizeof(float), cudaMemcpyDeviceToHost));

                const int check_rows = std::min(T, 16);
                std::vector<__nv_bfloat16> h_qact((size_t)check_rows * K);
                for (int t = 0; t < check_rows; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const uint8_t b = h_au8[(size_t)t * (K / 2) + (k >> 1)];
                        const uint8_t nib = (k & 1) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0xFu);
                        const float sc = e4m3_byte_to_float(h_asc[(size_t)t * (K / 16) + (k >> 4)]) * h_as2[t];
                        h_qact[(size_t)t * K + k] = __float2bfloat16(e2m1_nibble_to_float(nib) * sc);
                    }
                }
                __nv_bfloat16 *d_qact = nullptr, *d_qref = nullptr;
                CUDA_CHECK(cudaMalloc(&d_qact, h_qact.size() * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_qref, (size_t)check_rows * N * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemcpyAsync(d_qact, h_qact.data(), h_qact.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
                launch_bf16_linear(ctx.cublas, d_qact, d_deq_m16, d_qref, check_rows, N, K, st, false);
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> qref((size_t)check_rows * N);
                CUDA_CHECK(cudaMemcpy(qref.data(), d_qref, qref.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<__nv_bfloat16> got_slice(got_bw.begin(), got_bw.begin() + (size_t)check_rows * N);
                double cos_q = 0.0, rel_q = 0.0;
                compare_bf16(got_slice, qref, &cos_q, &rel_q);
                EXPECT_LT(rel_q, 0.012) << "sm_120a FP4 MMA vs exact W4A4 oracle mismatch at T=" << T
                                        << " N=" << N << " K=" << K << " (rel_L2=" << rel_q << ")";
                cudaFree(d_qact); cudaFree(d_qref);

                // 3) End-to-end launch_muse_nvfp4_gemm_sm120 must match pre-quantized path bit-for-bit!
                CUDA_CHECK(cudaMemsetAsync(d_out_bw, 0, (size_t)T * N * sizeof(__nv_bfloat16), st));
                launch_muse_nvfp4_gemm_sm120(d_x, d_pk_m16, d_pk_sc, d_ts2, d_out_bw, T, N, K, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<uint16_t> e2e_bits((size_t)T * N), preq_bits((size_t)T * N);
                std::memcpy(preq_bits.data(), got_bw.data(), preq_bits.size() * 2);
                CUDA_CHECK(cudaMemcpy(e2e_bits.data(), d_out_bw, e2e_bits.size() * 2, cudaMemcpyDeviceToHost));
                if (T >= get_blackwell_fp4_min_t()) {
                    EXPECT_EQ(e2e_bits, preq_bits) << "end-to-end sm120 GEMM diverged from pre-quantized path at T=" << T;
                }

                if (T == 1) {
                    h_bw_t1_out = got_bw;
                } else if (T == 16 && !h_bw_t1_out.empty()) {
                    // Row 0 of T=16 verify batch must agree closely with T=1 decode (per-row quant is invariant).
                    std::vector<__nv_bfloat16> row0_t16(got_bw.begin(), got_bw.begin() + N);
                    double cos_0 = 0.0, rel_0 = 0.0;
                    compare_bf16(row0_t16, h_bw_t1_out, &cos_0, &rel_0);
                    EXPECT_GT(cos_0, 0.99999) << "T=1 vs T=16 row 0 speculative parity drift";
                    EXPECT_LT(rel_0, 0.005) << "T=1 vs T=16 row 0 speculative parity drift";
                }

                cudaFree(d_au8); cudaFree(d_asc); cudaFree(d_as2);
            }
        }

        // 3) CUDA-graph capture & replay safety check (zero cudaMalloc / zero host syncs inside capture).
        if (check_graph && can_run_sm120) {
            constexpr int T_G = 16;
            CUDA_CHECK(cudaMemsetAsync(d_out_bw, 0, (size_t)T_G * N * sizeof(__nv_bfloat16), st));
            launch_muse_nvfp4_gemm_sm120(d_x, d_pk_m16, d_pk_sc, d_ts2, d_out_bw, T_G, N, K, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<uint16_t> eager_bits((size_t)T_G * N);
            CUDA_CHECK(cudaMemcpy(eager_bits.data(), d_out_bw, eager_bits.size() * 2, cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaMemsetAsync(d_out_bw, 0, (size_t)T_G * N * sizeof(__nv_bfloat16), st));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            launch_muse_nvfp4_gemm_sm120(d_x, d_pk_m16, d_pk_sc, d_ts2, d_out_bw, T_G, N, K, st);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<uint16_t> graph_bits((size_t)T_G * N);
            CUDA_CHECK(cudaMemcpy(graph_bits.data(), d_out_bw, graph_bits.size() * 2, cudaMemcpyDeviceToHost));
            EXPECT_EQ(graph_bits, eager_bits) << "CUDA-graphed sm_120a FP4 GEMM diverged from eager launch";

            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        cudaFree(d_raw_u8); cudaFree(d_raw_sc); cudaFree(d_pk_sm80); cudaFree(d_pk_m16);
        cudaFree(d_pk_sc); cudaFree(d_ts2); cudaFree(d_deq_sm80); cudaFree(d_deq_m16);
        cudaFree(d_x); cudaFree(d_out_w4a16); cudaFree(d_out_ref); cudaFree(d_out_bw);
    };

    test_shape(256, 2048, {1, 8, 16, 32, 64, 256}, /*check_graph=*/true);
    test_shape(384, 640, {1, 16, 32}, /*check_graph=*/false);

    ctx.destroy();
}

TEST(Qwen4VisionKernelTest, LayerNormRoPEFlashAttnGeluAndScatter) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();

    auto prng = [](uint32_t s) -> float {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return ((float)(s & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    // 1) LayerNorm (N=12, D=1152, eps=1e-6)
    {
        constexpr int N = 12, D = 1152;
        std::vector<__nv_bfloat16> h_x(N * D), h_w(D), h_b(D), h_out(N * D);
        for (int i = 0; i < N * D; ++i) h_x[i] = __float2bfloat16(prng((uint32_t)(i + 1)) * 2.0f + 0.3f);
        for (int d = 0; d < D; ++d) {
            h_w[d] = __float2bfloat16(1.0f + 0.2f * prng((uint32_t)(d + 777)));
            h_b[d] = __float2bfloat16(0.1f * prng((uint32_t)(d + 999)));
        }
        __nv_bfloat16 *dx, *dw, *db, *dout;
        CUDA_CHECK(cudaMalloc(&dx, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&dw, h_w.size() * 2));
        CUDA_CHECK(cudaMalloc(&db, h_b.size() * 2));
        CUDA_CHECK(cudaMalloc(&dout, h_out.size() * 2));
        CUDA_CHECK(cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

        qwen4_vision_layernorm_launch(dx, dw, db, dout, N, D, 1e-6f, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        CUDA_CHECK(cudaMemcpy(h_out.data(), dout, h_out.size() * 2, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int n = 0; n < N; ++n) {
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += __bfloat162float(h_x[n * D + d]);
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) {
                double df = __bfloat162float(h_x[n * D + d]) - mean;
                var += df * df;
            }
            double inv_s = 1.0 / std::sqrt(var / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                float ref = (float)((__bfloat162float(h_x[n * D + d]) - mean) * inv_s *
                                    __bfloat162float(h_w[d]) + __bfloat162float(h_b[d]));
                float got = __bfloat162float(h_out[n * D + d]);
                max_err = std::max(max_err, std::fabs(ref - got));
            }
        }
        EXPECT_LT(max_err, 0.02f);
        cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    }

    // 2) Variable-length Bidirectional FlashAttention (2 segments: 36 + 64 = 100 tokens, H=16, D=72)
    {
        constexpr int N = 100, H = 16, D = 72;
        std::vector<int32_t> h_cu = {0, 36, 100};
        std::vector<__nv_bfloat16> h_q(N * H * D), h_k(N * H * D), h_v(N * H * D), h_o(N * H * D);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2bfloat16(0.5f * prng((uint32_t)(i + 11)));
            h_k[i] = __float2bfloat16(0.5f * prng((uint32_t)(i + 200003)));
            h_v[i] = __float2bfloat16(0.5f * prng((uint32_t)(i + 500009)));
        }
        __nv_bfloat16 *dq, *dk, *dv, *dout;
        int32_t* dcu;
        CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&dk, h_k.size() * 2));
        CUDA_CHECK(cudaMalloc(&dv, h_v.size() * 2));
        CUDA_CHECK(cudaMalloc(&dout, h_o.size() * 2));
        CUDA_CHECK(cudaMalloc(&dcu, h_cu.size() * 4));
        CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dcu, h_cu.data(), h_cu.size() * 4, cudaMemcpyHostToDevice));

        qwen4_vision_flash_attn_launch(dq, dk, dv, dcu, 2, dout, N, H, D, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        CUDA_CHECK(cudaMemcpy(h_o.data(), dout, h_o.size() * 2, cudaMemcpyDeviceToHost));

        const float scale = 1.0f / std::sqrt((float)D);
        float max_err = 0.0f;
        for (int seg = 0; seg < 2; ++seg) {
            int bos = h_cu[seg], eos = h_cu[seg + 1];
            for (int h = 0; h < H; ++h) {
                for (int qi = bos; qi < eos; ++qi) {
                    std::vector<float> scores(eos - bos);
                    float smax = -1e30f;
                    for (int ki = bos; ki < eos; ++ki) {
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += __bfloat162float(h_q[(qi * H + h) * D + d]) *
                                   __bfloat162float(h_k[(ki * H + h) * D + d]);
                        }
                        scores[ki - bos] = dot * scale;
                        smax = std::max(smax, scores[ki - bos]);
                    }
                    float ssum = 0.0f;
                    for (float& s : scores) { s = std::exp(s - smax); ssum += s; }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int ki = bos; ki < eos; ++ki) {
                            acc += (scores[ki - bos] / ssum) * __bfloat162float(h_v[(ki * H + h) * D + d]);
                        }
                        float got = __bfloat162float(h_o[(qi * H + h) * D + d]);
                        max_err = std::max(max_err, std::fabs(acc - got));
                    }
                }
            }
        }
        EXPECT_LT(max_err, 0.01f);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dcu);
    }

    // 3) 2D Axial RoPE + Scatter into 4-stream HC hidden
    {
        constexpr int N = 4, H = 16, D = 72;
        std::vector<__nv_bfloat16> h_qkv(N * 3 * H * D), h_bias(3 * H * D);
        std::vector<int32_t> h_pos = {0, 0, 0, 1, 1, 0, 1, 1};
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2bfloat16(prng((uint32_t)(i + 3)));
        for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = __float2bfloat16(0.1f * prng((uint32_t)(i + 500)));
        __nv_bfloat16 *dqkv, *dbias, *dq, *dk, *dv;
        int32_t* dpos;
        CUDA_CHECK(cudaMalloc(&dqkv, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&dbias, h_bias.size() * 2));
        CUDA_CHECK(cudaMalloc(&dq, N * H * D * 2));
        CUDA_CHECK(cudaMalloc(&dk, N * H * D * 2));
        CUDA_CHECK(cudaMalloc(&dv, N * H * D * 2));
        CUDA_CHECK(cudaMalloc(&dpos, h_pos.size() * 4));
        CUDA_CHECK(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbias, h_bias.data(), h_bias.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));

        qwen4_vision_qkv_bias_rope_launch(dqkv, dbias, dpos, dq, dk, dv, N, H, D, 10000.0f, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> out_q(N * H * D);
        CUDA_CHECK(cudaMemcpy(out_q.data(), dq, out_q.size() * 2, cudaMemcpyDeviceToHost));
        // At (h=0, w=0), cos=1, sin=0 -> out_q[0] == bf16(qkv[0] + bias[0])
        for (int i = 0; i < H * D; ++i) {
            float exp = __bfloat162float(__float2bfloat16(__bfloat162float(h_qkv[i]) + __bfloat162float(h_bias[i])));
            EXPECT_NEAR(__bfloat162float(out_q[i]), exp, 1e-4f);
        }
        // At (h=1, w=1), check exact rotate_half at d=0 (h-axis) and d=18 (w-axis)
        const float c0 = std::cos(1.0f);
        const float s0 = std::sin(1.0f);
        int base3 = 3 * 3 * H * D;
        float q0 = __bfloat162float(__float2bfloat16(__bfloat162float(h_qkv[base3 + 0]) + __bfloat162float(h_bias[0])));
        float q36 = __bfloat162float(__float2bfloat16(__bfloat162float(h_qkv[base3 + 36]) + __bfloat162float(h_bias[36])));
        EXPECT_NEAR(__bfloat162float(out_q[3 * H * D + 0]), q0 * c0 - q36 * s0, 0.02f);
        EXPECT_NEAR(__bfloat162float(out_q[3 * H * D + 36]), q36 * c0 + q0 * s0, 0.02f);

        cudaFree(dqkv); cudaFree(dbias); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dpos);
    }

    // 4) Interleaved 3D M-RoPE [11, 11, 10] in qwen4_qsa_qkv_prep_and_kv_write_launch
    {
        constexpr int T = 2, MAX_POS = 64;
        std::vector<float> h_cos(MAX_POS * 32), h_sin(MAX_POS * 32);
        for (int p = 0; p < MAX_POS; ++p) {
            for (int d = 0; d < 32; ++d) {
                double inv_f = 1.0 / std::pow(10000000.0, (2.0 * d) / 64.0);
                h_cos[p * 32 + d] = (float)std::cos(p * inv_f);
                h_sin[p * 32 + d] = (float)std::sin(p * inv_f);
            }
        }
        std::vector<__nv_bfloat16> h_qkv(T * Qwen4Config::ATTN_QKV_DIM, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_norm(256, __float2bfloat16(0.0f)); // GemmaRMSNorm(+1) -> weight=1.0
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 256; ++d) {
                h_qkv[t * Qwen4Config::ATTN_QKV_DIM + d] = __float2bfloat16(0.5f + 0.01f * (d % 17));
            }
        }
        // Token 0: (t=5, h=11, w=19); Token 1: (t=20, h=20, w=20)
        std::vector<int32_t> h_pos = {0, 1};
        std::vector<int32_t> h_mrope = {5, 11, 19, 20, 20, 20};
        std::vector<int32_t> h_slots = {-1, -1};

        __nv_bfloat16 *dqkv, *dnorm, *dqout;
        float *dcos, *dsin;
        int32_t *dpos, *dmrope, *dslots;
        CUDA_CHECK(cudaMalloc(&dqkv, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&dnorm, 256 * 2));
        CUDA_CHECK(cudaMalloc(&dqout, T * Qwen4Config::ATTN_Q_HEADS * 256 * 2));
        CUDA_CHECK(cudaMalloc(&dcos, h_cos.size() * 4));
        CUDA_CHECK(cudaMalloc(&dsin, h_sin.size() * 4));
        CUDA_CHECK(cudaMalloc(&dpos, T * 4));
        CUDA_CHECK(cudaMalloc(&dmrope, T * 3 * 4));
        CUDA_CHECK(cudaMalloc(&dslots, T * 4));
        CUDA_CHECK(cudaMemcpy(dqkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dnorm, h_norm.data(), 256 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dcos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmrope, h_mrope.data(), T * 3 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dslots, h_slots.data(), T * 4, cudaMemcpyHostToDevice));

        qwen4_qsa_qkv_prep_and_kv_write_launch(
            dqkv, dnorm, dnorm, dcos, dsin, dpos, dqout, nullptr, nullptr, nullptr, dslots,
            T, Qwen4Config::RMS_EPS, ctx.stream, nullptr, 0, dmrope);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        std::vector<__nv_bfloat16> out_q(T * Qwen4Config::ATTN_Q_HEADS * 256);
        CUDA_CHECK(cudaMemcpy(out_q.data(), dqout, out_q.size() * 2, cudaMemcpyDeviceToHost));

        // Verify token 0 head 0 rotary pairs 0..31 use T=5 (d%3==0), H=11 (d%3==1), W=19 (d%3==2)
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
            float v = __bfloat162float(h_qkv[d]);
            ss += v * v;
        }
        float inv_r = 1.0f / std::sqrt((float)(ss / 256.0) + Qwen4Config::RMS_EPS);
        float xn[64];
        for (int d = 0; d < 64; ++d) {
            xn[d] = __bfloat162float(__float2bfloat16(__bfloat162float(h_qkv[d]) * inv_r));
        }
        for (int p = 0; p < 32; ++p) {
            int pos_sel = h_mrope[p % 3];
            float c = h_cos[pos_sel * 32 + p];
            float s = h_sin[pos_sel * 32 + p];
            float exp0 = xn[p] * c - xn[p + 32] * s;
            float exp1 = xn[p + 32] * c + xn[p] * s;
            EXPECT_NEAR(__bfloat162float(out_q[p]), exp0, 0.02f) << "pair " << p;
            EXPECT_NEAR(__bfloat162float(out_q[p + 32]), exp1, 0.02f) << "pair " << p;
        }

        cudaFree(dqkv); cudaFree(dnorm); cudaFree(dqout);
        cudaFree(dcos); cudaFree(dsin); cudaFree(dpos); cudaFree(dmrope); cudaFree(dslots);
    }

    ctx.destroy();
}

TEST(MuseGlimmerVisionKernelTest, DequantMxfp8Nvfp4FlashAttn96PixelShuffleAndScatter) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto fp8_cpu = [](uint8_t b) -> float {
        uint32_t sign = (uint32_t)(b >> 7) << 31;
        uint32_t exp = (b >> 3) & 0xFu;
        uint32_t man = b & 0x7u;
        if (exp == 0) {
            if (man == 0) { float z = 0.0f; std::memcpy(&z, &sign, 4); return z; }
            float s = 1.0f; uint32_t u = sign | 0x3F800000u; std::memcpy(&s, &u, 4);
            return s * ((float)man / 512.0f);
        }
        if (exp == 15 && man == 7) return 0.0f;
        uint32_t u = sign | ((exp + 120u) << 23) | (man << 20);
        float f = 0.0f; std::memcpy(&f, &u, 4); return f;
    };

    // 1) MXFP8 (group=32, E8M0 scale_inv) -> BF16
    {
        constexpr int N = 16, K = 64;
        std::vector<uint8_t> h_fp8(N * K), h_sc(N * (K / 32));
        for (int i = 0; i < N * K; ++i) {
            uint8_t v = (uint8_t)((i * 37 + 13) & 0xFF);
            if ((v & 0x7Fu) == 0x7Fu) v = 0x7Eu;
            h_fp8[i] = v;
        }
        for (int i = 0; i < N * (K / 32); ++i) h_sc[i] = (uint8_t)(114 + (i % 6));

        uint8_t *d_fp8 = nullptr, *d_sc = nullptr;
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fp8, h_fp8.size()));
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));
        CUDA_CHECK(cudaMalloc(&d_out, N * K * 2));
        CUDA_CHECK(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

        launch_muse_vis_dequant_mxfp8_bf16(d_fp8, d_sc, d_out, N, K, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got(N * K);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * K * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                uint8_t e = h_sc[r * (K / 32) + c / 32];
                float s = std::ldexp(1.0f, (int)e - 127);
                float ref = __bfloat162float(__float2bfloat16(fp8_cpu(h_fp8[r * K + c]) * s));
                EXPECT_NEAR(__bfloat162float(got[r * K + c]), ref, 1e-4f);
            }
        }
        cudaFree(d_fp8); cudaFree(d_sc); cudaFree(d_out);
    }

    // 2) Row-major NVFP4 (group=16) -> BF16
    {
        constexpr int N = 8, K = 64;
        constexpr float S2 = 0.0025f;
        static constexpr float LUT[16] = {
             0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
        };
        std::vector<uint8_t> h_u8(N * (K / 2)), h_sc(N * (K / 16));
        for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = (uint8_t)((i * 53 + 7) & 0xFF);
        for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = (uint8_t)(80 + (i % 32));

        uint8_t *d_u8 = nullptr, *d_sc = nullptr;
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u8, h_u8.size()));
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));
        CUDA_CHECK(cudaMalloc(&d_out, N * K * 2));
        CUDA_CHECK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

        launch_muse_vis_dequant_nvfp4_bf16(d_u8, d_sc, S2, d_out, N, K, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got(N * K);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, N * K * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < K; ++c) {
                uint8_t by = h_u8[r * (K / 2) + (c / 2)];
                uint8_t nib = (c & 1) ? (by >> 4) : (by & 0xFu);
                float sc = fp8_cpu(h_sc[r * (K / 16) + (c / 16)]) * S2;
                float ref = __bfloat162float(__float2bfloat16(LUT[nib] * sc));
                EXPECT_NEAR(__bfloat162float(got[r * K + c]), ref, 1e-4f);
            }
        }
        cudaFree(d_u8); cudaFree(d_sc); cudaFree(d_out);
    }

    // 3) Tensor Core Bidirectional FlashAttention for D=96 across 2 variable-length segments
    {
        constexpr int N = 76, H = 4, D = 96;
        std::vector<int32_t> h_cu = {0, 44, 76};
        std::vector<__nv_bfloat16> h_q(N * H * D), h_k(N * H * D), h_v(N * H * D);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2bfloat16(0.25f * sinf((float)i * 0.07f + 0.1f));
            h_k[i] = __float2bfloat16(0.25f * cosf((float)i * 0.09f + 0.2f));
            h_v[i] = __float2bfloat16(0.25f * sinf((float)i * 0.11f + 0.3f));
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        int32_t* dcu = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&dk, h_k.size() * 2));
        CUDA_CHECK(cudaMalloc(&dv, h_v.size() * 2));
        CUDA_CHECK(cudaMalloc(&dout, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&dcu, h_cu.size() * 4));
        CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dcu, h_cu.data(), h_cu.size() * 4, cudaMemcpyHostToDevice));

        qwen4_vision_flash_attn_launch(dq, dk, dv, dcu, 2, dout, N, H, D, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got(N * H * D);
        CUDA_CHECK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));

        const double scale = 1.0 / std::sqrt((double)D);
        float max_err = 0.0f;
        for (int seg = 0; seg < 2; ++seg) {
            int s0 = h_cu[seg], s1 = h_cu[seg + 1];
            for (int qi : {s0, (s0 + s1) / 2, s1 - 1}) {
                for (int h = 0; h < H; ++h) {
                    std::vector<double> scores(s1 - s0);
                    double mx = -1e30;
                    for (int ki = s0; ki < s1; ++ki) {
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) {
                            dot += (double)__bfloat162float(h_q[(qi * H + h) * D + d]) *
                                   (double)__bfloat162float(h_k[(ki * H + h) * D + d]);
                        }
                        scores[ki - s0] = dot * scale;
                        mx = std::max(mx, scores[ki - s0]);
                    }
                    double sum = 0.0;
                    for (auto& v : scores) { v = std::exp(v - mx); sum += v; }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int ki = s0; ki < s1; ++ki) {
                            acc += (scores[ki - s0] / sum) * (double)__bfloat162float(h_v[(ki * H + h) * D + d]);
                        }
                        max_err = std::max(max_err, std::fabs((float)acc - __bfloat162float(got[(qi * H + h) * D + d])));
                    }
                }
            }
        }
        EXPECT_LT(max_err, 1.5e-2f);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dcu);
    }

    // 4) Pixel shuffle [4, D] -> [D, 4], weightless RMSNorm, and residual scatter
    {
        constexpr int N_IN = 8, N_OUT = 2, D = 16;
        std::vector<__nv_bfloat16> h_src(N_IN * D);
        for (int r = 0; r < N_IN; ++r) {
            for (int c = 0; c < D; ++c) h_src[r * D + c] = __float2bfloat16((float)(r * 100 + c));
        }
        std::vector<int32_t> h_idx = {0, 1, 4, 5, 2, 3, 6, 7};

        __nv_bfloat16 *d_src = nullptr, *d_dst = nullptr, *d_res = nullptr;
        int32_t *d_idx = nullptr, *d_tidx = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, h_src.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_dst, N_OUT * 4 * D * 2));
        CUDA_CHECK(cudaMalloc(&d_res, 4 * (4 * D) * 2));
        CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_tidx, N_OUT * 4));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_res, 0, 4 * (4 * D) * 2));
        int32_t h_tidx[2] = {1, 3};
        CUDA_CHECK(cudaMemcpy(d_tidx, h_tidx, sizeof(h_tidx), cudaMemcpyHostToDevice));

        launch_muse_vis_pixel_shuffle(d_src, d_idx, d_dst, N_OUT, D, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> got_shuf(N_OUT * 4 * D);
        CUDA_CHECK(cudaMemcpy(got_shuf.data(), d_dst, got_shuf.size() * 2, cudaMemcpyDeviceToHost));
        for (int o = 0; o < N_OUT; ++o) {
            for (int c = 0; c < D; ++c) {
                for (int s = 0; s < 4; ++s) {
                    int sr = h_idx[o * 4 + s];
                    EXPECT_FLOAT_EQ(__bfloat162float(got_shuf[o * 4 * D + c * 4 + s]),
                                    __bfloat162float(h_src[sr * D + c]));
                }
            }
        }

        // Weightless RMSNorm + scatter into rows 1 and 3
        launch_muse_vis_weightless_rmsnorm(d_dst, N_OUT, 4 * D, 1e-5f, st);
        launch_muse_vis_scatter_embeds(d_dst, d_tidx, d_res, N_OUT, 4 * D, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> got_res(4 * 4 * D);
        CUDA_CHECK(cudaMemcpy(got_res.data(), d_res, got_res.size() * 2, cudaMemcpyDeviceToHost));
        for (int c = 0; c < 4 * D; ++c) {
            EXPECT_FLOAT_EQ(__bfloat162float(got_res[0 * 4 * D + c]), 0.0f);
            EXPECT_FLOAT_EQ(__bfloat162float(got_res[2 * 4 * D + c]), 0.0f);
        }
        double ss1 = 0.0;
        for (int c = 0; c < 4 * D; ++c) {
            float v = __bfloat162float(got_res[1 * 4 * D + c]);
            ss1 += (double)v * v;
        }
        EXPECT_NEAR(std::sqrt(ss1 / (4 * D)), 1.0, 2e-2);

        cudaFree(d_src); cudaFree(d_dst); cudaFree(d_res); cudaFree(d_idx); cudaFree(d_tidx);
    }

    ctx.destroy();
}

TEST(Qwen4KernelTest, MoeOutlierFp16AndNanRouterSafety) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    // 1) Verify all Qwen4 MoE routers never emit expert_id >= 256 or OOB even on NaN / +Inf / -Inf logits
    {
        constexpr int T = 4;
        constexpr int E = Qwen4Config::NUM_EXPERTS;
        std::vector<uint16_t> h_logits_u16((size_t)T * E);
        // Row 0: all NaN (0x7FC0 in BF16)
        for (int e = 0; e < E; ++e) h_logits_u16[0 * E + e] = 0x7FC0u;
        // Row 1: all +Inf (0x7F80 in BF16)
        for (int e = 0; e < E; ++e) h_logits_u16[1 * E + e] = 0x7F80u;
        // Row 2: all -Inf (0xFF80 in BF16)
        for (int e = 0; e < E; ++e) h_logits_u16[2 * E + e] = 0xFF80u;
        // Row 3: mix of finite + NaN + +Inf
        for (int e = 0; e < E; ++e) {
            if (e % 3 == 0) h_logits_u16[3 * E + e] = 0x7FC0u;
            else if (e % 3 == 1) h_logits_u16[3 * E + e] = 0x7F80u;
            else {
                __nv_bfloat16 b = __float2bfloat16((float)e * 0.01f);
                std::memcpy(&h_logits_u16[3 * E + e], &b, 2);
            }
        }

        __nv_bfloat16* d_logits = nullptr;
        int32_t *d_ids = nullptr, *d_grp = nullptr;
        float* d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits_u16.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_ids, (size_t)T * 8 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w, (size_t)T * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grp, (size_t)T * 8 * 6 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits_u16.data(), h_logits_u16.size() * 2, cudaMemcpyHostToDevice));

        qwen4_moe_route_topk8_launch(d_logits, d_ids, d_w, T, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<int32_t> h_ids((size_t)T * 8);
        std::vector<float> h_w((size_t)T * 8);
        CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ids.size(); ++i) {
            EXPECT_GE(h_ids[i], 0) << "prefill router negative id at " << i;
            EXPECT_LT(h_ids[i], E) << "prefill router OOB id at " << i;
            EXPECT_TRUE(std::isfinite(h_w[i])) << "prefill router non-finite weight at " << i;
        }

        qwen4_moe_route_topk8_and_group_launch(d_logits, d_ids, d_w, d_grp, T, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_ids.size(); ++i) {
            EXPECT_GE(h_ids[i], 0) << "decode router negative id at " << i;
            EXPECT_LT(h_ids[i], E) << "decode router OOB id at " << i;
            EXPECT_TRUE(std::isfinite(h_w[i])) << "decode router non-finite weight at " << i;
        }

        cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_grp);
    }

    // 2) Verify Qwen4 NVFP4 MoE prefill + decode handle outlier activations (>8190 and >65504)
    //    without FP16 +/-Inf -> Inf*0 = NaN corruption!
    {
        constexpr int T = 20;
        constexpr int H = Qwen4Config::HIDDEN_SIZE;
        constexpr int I = Qwen4Config::MOE_INTER;
        constexpr int E = Qwen4Config::NUM_EXPERTS;
        constexpr size_t W13_U8_SZ = (size_t)E * (2 * I) * (H / 2);
        constexpr size_t W13_SC_SZ = (size_t)E * (2 * I) * (H / 16);
        constexpr size_t W2_U8_SZ  = (size_t)E * H * (I / 2);
        constexpr size_t W2_SC_SZ  = (size_t)E * H * (I / 16);

        uint8_t *d_w13_u8 = nullptr, *d_w13_sc = nullptr, *d_w2_u8 = nullptr, *d_w2_sc = nullptr;
        float *d_w13_s2 = nullptr, *d_w2_s2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w13_u8, W13_U8_SZ));
        CUDA_CHECK(cudaMalloc(&d_w13_sc, W13_SC_SZ));
        CUDA_CHECK(cudaMalloc(&d_w13_s2, (size_t)E * 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w2_u8, W2_U8_SZ));
        CUDA_CHECK(cudaMalloc(&d_w2_sc, W2_SC_SZ));
        CUDA_CHECK(cudaMalloc(&d_w2_s2, (size_t)E * sizeof(float)));
        // Mix of E2M1 zero nibbles (0x0) and non-zero nibbles (0x2 -> 1.0) so +/-Inf * 0.0 would trigger NaN!
        CUDA_CHECK(cudaMemsetAsync(d_w13_u8, 0x20, W13_U8_SZ, st));
        CUDA_CHECK(cudaMemsetAsync(d_w13_sc, 0x38, W13_SC_SZ, st)); // FP8 1.0
        CUDA_CHECK(cudaMemsetAsync(d_w2_u8, 0x20, W2_U8_SZ, st));
        CUDA_CHECK(cudaMemsetAsync(d_w2_sc, 0x38, W2_SC_SZ, st));
        std::vector<float> h_s2_13(E * 2, 0.01f), h_s2_2(E, 0.01f);
        CUDA_CHECK(cudaMemcpyAsync(d_w13_s2, h_s2_13.data(), h_s2_13.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_w2_s2, h_s2_2.data(), h_s2_2.size() * 4, cudaMemcpyHostToDevice, st));

        std::vector<__nv_bfloat16> h_x((size_t)T * H, __float2bfloat16(0.5f));
        // Inject extreme outliers (>8190 and >65504) into token 0 and token 19
        for (int c = 0; c < 16; ++c) {
            h_x[0 * H + c] = __float2bfloat16(12000.0f);
            h_x[(T - 1) * H + c] = __float2bfloat16(100000.0f);
        }
        std::vector<int32_t> h_ids((size_t)T * 8);
        std::vector<float> h_w((size_t)T * 8, 0.125f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 8; ++k) h_ids[t * 8 + k] = (t * 3 + k) % E;
        }

        __nv_bfloat16 *d_x = nullptr, *d_out_pf = nullptr, *d_out_dec = nullptr, *d_out_sorted = nullptr, *d_mid = nullptr;
        uint2 *d_x_mma = nullptr, *d_mid_mma = nullptr;
        float *d_w = nullptr, *d_w_sorted = nullptr, *d_partial = nullptr;
        int32_t *d_ids = nullptr, *d_cur = nullptr, *d_num_tiles = nullptr, *d_tok_idx = nullptr, *d_src2dst = nullptr, *d_grp = nullptr;
        int4* d_tile_meta = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out_pf, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out_dec, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_out_sorted, (size_t)T * 8 * H * 2));
        CUDA_CHECK(cudaMalloc(&d_mid, (size_t)T * 8 * I * 2));
        CUDA_CHECK(cudaMalloc(&d_x_mma, (size_t)T * (H / 4) * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_mid_mma, (size_t)T * 8 * (I / 4) * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_w_sorted, h_w.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_partial, (size_t)T * 8 * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_cur, E * 4));
        CUDA_CHECK(cudaMalloc(&d_num_tiles, 4));
        CUDA_CHECK(cudaMalloc(&d_tok_idx, (size_t)T * 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_src2dst, (size_t)T * 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_grp, (size_t)T * 8 * 6 * 4));
        CUDA_CHECK(cudaMalloc(&d_tile_meta, ((size_t)T * 8 + E) * sizeof(int4)));

        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice, st));

        qwen4_moe_nvfp4_prefill_launch(
            d_x, d_ids, d_w, d_w13_u8, d_w13_sc, d_w13_s2, d_w2_u8, d_w2_sc, d_w2_s2,
            d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
            d_x_mma, d_mid_mma, d_out_sorted, d_out_pf, T, st, true);
        qwen4_moe_nvfp4_decode_launch(
            d_x, d_ids, d_w, d_w13_u8, d_w13_sc, d_w13_s2, d_w2_u8, d_w2_sc, d_w2_s2,
            d_mid, d_partial, d_grp, d_out_dec, 4, st, false, true);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> h_pf(h_x.size()), h_dec((size_t)4 * H);
        CUDA_CHECK(cudaMemcpy(h_pf.data(), d_out_pf, h_pf.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dec.data(), d_out_dec, h_dec.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_pf.size(); ++i) {
            float v = __bfloat162float(h_pf[i]);
            ASSERT_TRUE(std::isfinite(v)) << "Prefill MoE produced non-finite value at " << i;
        }
        for (size_t i = 0; i < h_dec.size(); ++i) {
            float v = __bfloat162float(h_dec[i]);
            ASSERT_TRUE(std::isfinite(v)) << "Decode MoE produced non-finite value at " << i;
        }

        cudaFree(d_w13_u8); cudaFree(d_w13_sc); cudaFree(d_w13_s2);
        cudaFree(d_w2_u8); cudaFree(d_w2_sc); cudaFree(d_w2_s2);
        cudaFree(d_x); cudaFree(d_out_pf); cudaFree(d_out_dec);
        cudaFree(d_out_sorted); cudaFree(d_mid); cudaFree(d_x_mma); cudaFree(d_mid_mma);
        cudaFree(d_w); cudaFree(d_w_sorted); cudaFree(d_partial);
        cudaFree(d_ids); cudaFree(d_cur); cudaFree(d_num_tiles);
        cudaFree(d_tok_idx); cudaFree(d_src2dst); cudaFree(d_grp); cudaFree(d_tile_meta);
    }

    ctx.destroy();
}

// ============================================================================
// FITQ 2.0 GPU Kernel Verification:
//   - All 15 unified fq0p5..fq6 codes + plain8 in canonical input_major [K/16, N/16, W] order
//   - Normative block-128 dynamic INT8 activation quantization + rot_in=128 + rot_out=128
//   - BM=8 decode, BM=32 prefill, SPLIT_K, and load-time GPU unpack+unrotate to BF16
//   - Mixed-code 256-expert Qwen4 MoE decode (inside CUDA Graph!) + grouped prefill
// ============================================================================
TEST(Fitq2KernelTest, All15CodesAndPlain8GemmBlock128A8AndUnpack) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto det_u32 = [](uint64_t seed) -> uint32_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((seed >> 16) ^ (seed >> 40));
    };

    constexpr int N = 256;
    constexpr int K = 512;
    constexpr int ROT_IN = 128;
    constexpr int ROT_OUT = 128;
    constexpr int B_A8 = 128;
    constexpr int N_BLKS = K / B_A8; // 4

    // Deterministic input signs [K/32] and output signs [N/32]
    std::vector<uint32_t> h_in_signs(K / 32), h_out_signs(N / 32);
    for (size_t i = 0; i < h_in_signs.size(); ++i)  h_in_signs[i]  = det_u32(101 + i);
    for (size_t i = 0; i < h_out_signs.size(); ++i) h_out_signs[i] = det_u32(202 + i);

    uint32_t *d_in_signs = nullptr, *d_out_signs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in_signs, h_in_signs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_signs, h_out_signs.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_in_signs, h_in_signs.data(), h_in_signs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_signs, h_out_signs.data(), h_out_signs.size() * 4, cudaMemcpyHostToDevice));

    // Deterministic X [M_MAX, K] BF16 (M_MAX = 64 exercises BM=8, BM=32, partial-BM=64, and full BM=64!)
    constexpr int M_MAX = 64;
    std::vector<__nv_bfloat16> h_x_bf16((size_t)M_MAX * K);
    std::vector<float> h_x_f32((size_t)M_MAX * K);
    for (int m = 0; m < M_MAX; ++m) {
        for (int k = 0; k < K; ++k) {
            float v = 0.75f * sinf((float)(m * 131 + k) * 0.073f) + 0.25f * cosf((float)(k * 19 + m) * 0.11f);
            h_x_bf16[(size_t)m * K + k] = __float2bfloat16(v);
            h_x_f32[(size_t)m * K + k]  = __bfloat162float(h_x_bf16[(size_t)m * K + k]);
        }
    }

    // Normative CPU block-128 A8 quantization of X
    std::vector<int8_t> ref_a((size_t)M_MAX * K);
    std::vector<float> ref_sc((size_t)M_MAX * N_BLKS);
    std::vector<int32_t> ref_bsum((size_t)M_MAX * N_BLKS);
    for (int m = 0; m < M_MAX; ++m) {
        std::vector<double> xr(K);
        for (int k = 0; k < K; ++k) xr[k] = static_cast<double>(h_x_f32[(size_t)m * K + k]);
        fitq_apply_signs_f64(xr.data(), K, h_in_signs.data());
        fitq_hadamard_blocks_f64(xr.data(), K, ROT_IN);
        std::vector<float> xrf(K);
        for (int k = 0; k < K; ++k) xrf[k] = static_cast<float>(xr[k]);
        fitq_quantize_a8_block(
            xrf.data(), K, B_A8,
            ref_a.data() + (size_t)m * K,
            ref_sc.data() + (size_t)m * N_BLKS,
            ref_bsum.data() + (size_t)m * N_BLKS);
    }

    // Verify GPU fitq_rot_in_quant_a8_launch matches CPU block-128 A8!
    __nv_bfloat16* d_x = nullptr;
    int8_t* d_a = nullptr;
    float *d_sc = nullptr, *d_wsum = nullptr, *d_y_f32 = nullptr, *d_tmp_f32 = nullptr, *d_splitk = nullptr;
    __nv_bfloat16 *d_y_bf16 = nullptr, *d_w_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x_bf16.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_a, (size_t)M_MAX * K));
    CUDA_CHECK(cudaMalloc(&d_sc, (size_t)M_MAX * N_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_wsum, (size_t)M_MAX * 4));
    CUDA_CHECK(cudaMalloc(&d_y_f32, (size_t)M_MAX * N * 4));
    CUDA_CHECK(cudaMalloc(&d_y_bf16, (size_t)M_MAX * N * 2));
    CUDA_CHECK(cudaMalloc(&d_w_bf16, (size_t)N * K * 2));
    CUDA_CHECK(cudaMalloc(&d_tmp_f32, (size_t)N * K * 4));
    CUDA_CHECK(cudaMalloc(&d_splitk, 524288ULL * 4));
    CUDA_CHECK(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice));

    fitq_rot_in_quant_a8_launch(d_x, d_in_signs, d_a, d_sc, d_wsum, M_MAX, K, ROT_IN, B_A8, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<int8_t> got_a((size_t)M_MAX * K);
    std::vector<float> got_sc((size_t)M_MAX * N_BLKS), got_wsum(M_MAX);
    CUDA_CHECK(cudaMemcpy(got_a.data(), d_a, got_a.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_wsum.data(), d_wsum, got_wsum.size() * 4, cudaMemcpyDeviceToHost));
    int max_a_diff = 0;
    for (size_t i = 0; i < got_a.size(); ++i) {
        max_a_diff = std::max(max_a_diff, std::abs((int)got_a[i] - (int)ref_a[i]));
    }
    EXPECT_LE(max_a_diff, 1); // FP32 vs FP64 Hadamard rounding at half-way ties <= 1 LSB

    // Now verify ALL 15 fq0p5..fq6 codes + plain8 (16 codes total!) on GPU!
    std::vector<float> h_srow(N);
    for (int r = 0; r < N; ++r) h_srow[r] = 0.04f + 0.0005f * r;
    float* d_sr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sr, N * 4));

    for (int cid = 0; cid < FITQ_NUM_CODES; ++cid) {
        const bool is_p8 = (cid == static_cast<int>(FitqCode::PLAIN8));
        const FitqCodeSpec* spec = is_p8 ? nullptr : fitq_code_spec(static_cast<FitqCode>(cid));
        float unit = is_p8 ? 1.0f : [&]() {
            float u; std::memcpy(&u, &spec->default_unit_u32, 4); return u;
        }();
        std::vector<float> h_sr_eff(N);
        for (int r = 0; r < N; ++r) h_sr_eff[r] = unit * h_srow[r];
        CUDA_CHECK(cudaMemcpy(d_sr, h_sr_eff.data(), N * 4, cudaMemcpyHostToDevice));

        void* d_wdata = nullptr;
        std::vector<float> ref_wt((size_t)N * K, 0.0f);
        if (is_p8) {
            std::vector<uint8_t> h_u8((size_t)N * K);
            for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = static_cast<uint8_t>(det_u32(100000 + i) & 0xFFu);
            CUDA_CHECK(cudaMalloc(&d_wdata, h_u8.size()));
            CUDA_CHECK(cudaMemcpy(d_wdata, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
            for (int r = 0; r < N; ++r) {
                for (int k = 0; k < K; ++k) {
                    ref_wt[(size_t)r * K + k] = h_sr_eff[r] * static_cast<float>((int)h_u8[(size_t)r * K + k] - 128);
                }
            }
        } else {
            const int n_tiles = N / 16, k_tiles = K / 16, W = spec->W;
            std::vector<uint32_t> h_streams((size_t)k_tiles * n_tiles * W);
            for (size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_u32((uint64_t)(cid + 1) * 1000000ULL + i);
            }
            CUDA_CHECK(cudaMalloc(&d_wdata, h_streams.size() * 4));
            CUDA_CHECK(cudaMemcpy(d_wdata, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
            uint8_t q[256];
            for (int kt = 0; kt < k_tiles; ++kt) {
                for (int nt = 0; nt < n_tiles; ++nt) {
                    const uint32_t* tw = h_streams.data() + ((size_t)kt * n_tiles + nt) * W;
                    fitq_decode_tile(*spec, tw, q);
                    for (int dr = 0; dr < 16; ++dr) {
                        int r = nt * 16 + dr;
                        for (int dc = 0; dc < 16; ++dc) {
                            ref_wt[(size_t)r * K + kt * 16 + dc] =
                                ((static_cast<float>(q[dr * 16 + dc]) - spec->centre) * unit) * h_srow[r];
                        }
                    }
                }
            }
        }

        // CPU exact block-128 A8 reference output using GPU's exact quantized (got_a, got_sc)
        std::vector<float> ref_y((size_t)M_MAX * N, 0.0f);
        for (int m = 0; m < M_MAX; ++m) {
            std::vector<double> yr(N, 0.0);
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int b = 0; b < N_BLKS; ++b) {
                    double bdot = 0.0;
                    for (int i = 0; i < B_A8; ++i) {
                        int k = b * B_A8 + i;
                        bdot += static_cast<double>(ref_wt[(size_t)r * K + k]) *
                                static_cast<double>(got_a[(size_t)m * K + k]);
                    }
                    acc += bdot * static_cast<double>(got_sc[(size_t)m * N_BLKS + b]);
                }
                yr[r] = acc;
            }
            fitq_hadamard_blocks_f64(yr.data(), N, ROT_OUT);
            fitq_apply_signs_f64(yr.data(), N, h_out_signs.data());
            for (int r = 0; r < N; ++r) ref_y[(size_t)m * N + r] = static_cast<float>(yr[r]);
        }

        FitqLinearWeight W;
        W.data = d_wdata; W.s_row_eff = d_sr; W.in_signs = d_in_signs; W.out_signs = d_out_signs;
        W.N = N; W.K = K; W.rot_in = ROT_IN; W.rot_out = ROT_OUT; W.a8_block_size = B_A8;
        W.code_id = static_cast<uint8_t>(cid);

        // Test FP32 output (M=4, exact kernel check)
        fitq_gemm_prequant_f32_launch(d_a, d_sc, d_wsum, W, d_y_f32, 4, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<float> got_y4((size_t)4 * N);
        CUDA_CHECK(cudaMemcpy(got_y4.data(), d_y_f32, got_y4.size() * 4, cudaMemcpyDeviceToHost));
        double max_abs_f32 = 0.0;
        for (size_t i = 0; i < got_y4.size(); ++i) {
            max_abs_f32 = std::max(max_abs_f32, std::fabs((double)got_y4[i] - (double)ref_y[i]));
        }
        EXPECT_LT(max_abs_f32, 1e-3) << "FP32 mismatch on code_id=" << cid;

        // Test BF16 output across M=1/4/8 (BM=8), M=32 (BM=32), M=48/64 (BM=64 partial & full), and rotated cuBLAS!
        for (int M : {1, 4, 8, 32, 48, 64}) {
            fitq_gemm_prequant_launch(d_a, d_sc, d_wsum, W, d_y_bf16, d_splitk, M, st, N, 524288ULL);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_y((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(got_y.data(), d_y_bf16, got_y.size() * 2, cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < got_y.size(); ++i) {
                double g = __bfloat162float(got_y[i]);
                double r = ref_y[i];
                ASSERT_TRUE(std::isfinite(g)) << "Non-finite on code_id=" << cid << " M=" << M;
                err2 += (g - r) * (g - r);
                ref2 += r * r;
            }
            EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 1e-2) << "BF16 rel L2 mismatch on code_id=" << cid << " M=" << M;
        }
        {
            // Verify rotated-basis cuBLAS BF16 prefill path matches CPU reference!
            __nv_bfloat16* d_xrot = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xrot, (size_t)M_MAX * K * 2));
            fitq_rot_in_bf16_launch(d_x, d_in_signs, d_xrot, M_MAX, K, ROT_IN, st);
            fitq_gemm_prefill_bf16_prerot_launch(ctx.cublas, d_xrot, W, d_y_bf16, d_w_bf16, M_MAX, st, N);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_y((size_t)M_MAX * N);
            CUDA_CHECK(cudaMemcpy(got_y.data(), d_y_bf16, got_y.size() * 2, cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < got_y.size(); ++i) {
                double g = __bfloat162float(got_y[i]);
                double r = ref_y[i];
                ASSERT_TRUE(std::isfinite(g));
                err2 += (g - r) * (g - r);
                ref2 += r * r;
            }
            EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 2e-2) << "Rotated BF16 cuBLAS prefill mismatch on code_id=" << cid;
            cudaFree(d_xrot);
        }

        // Test load-time GPU unpack + unrotate to BF16 matches CPU unrotated weight!
        fitq_dequant_unrotate_to_bf16_launch(W, d_w_bf16, d_tmp_f32, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> got_w((size_t)N * K);
        CUDA_CHECK(cudaMemcpy(got_w.data(), d_w_bf16, got_w.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<double> ref_w_orig((size_t)N * K);
        for (size_t i = 0; i < ref_w_orig.size(); ++i) ref_w_orig[i] = ref_wt[i];
        for (int r = 0; r < N; ++r) {
            fitq_hadamard_blocks_f64(ref_w_orig.data() + (size_t)r * K, K, ROT_IN);
            fitq_apply_signs_f64(ref_w_orig.data() + (size_t)r * K, K, h_in_signs.data());
        }
        std::vector<double> col(N);
        for (int k = 0; k < K; ++k) {
            for (int r = 0; r < N; ++r) col[r] = ref_w_orig[(size_t)r * K + k];
            fitq_hadamard_blocks_f64(col.data(), N, ROT_OUT);
            fitq_apply_signs_f64(col.data(), N, h_out_signs.data());
            for (int r = 0; r < N; ++r) ref_w_orig[(size_t)r * K + k] = col[r];
        }
        double werr2 = 0.0, wref2 = 0.0;
        for (size_t i = 0; i < got_w.size(); ++i) {
            double g = __bfloat162float(got_w[i]);
            double r = ref_w_orig[i];
            werr2 += (g - r) * (g - r);
            wref2 += r * r;
        }
        EXPECT_LT(std::sqrt(werr2 / (wref2 + 1e-12)), 1e-2) << "Unpack+unrotate mismatch on code_id=" << cid;

        cudaFree(d_wdata);
    }

    cudaFree(d_sr); cudaFree(d_in_signs); cudaFree(d_out_signs);
    cudaFree(d_x); cudaFree(d_a); cudaFree(d_sc); cudaFree(d_wsum);
    cudaFree(d_y_f32); cudaFree(d_y_bf16); cudaFree(d_w_bf16); cudaFree(d_tmp_f32); cudaFree(d_splitk);
    ctx.destroy();
}

TEST(Fitq2KernelTest, Qwen4MixedCodeMoeDecodePrefillAndCudaGraph) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto det_u32 = [](uint64_t seed) -> uint32_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((seed >> 16) ^ (seed >> 40));
    };

    constexpr int E = Qwen4Config::NUM_EXPERTS; // 256
    constexpr int H = Qwen4Config::HIDDEN_SIZE; // 2048
    constexpr int I = Qwen4Config::MOE_INTER;   // 512
    constexpr int W13_N = Qwen4Config::MOE_W13_ROWS; // 1024
    constexpr int T_PF = 144; // exercises BOTH BM=8 (24) and BM=32 (144 >= 128)!
    constexpr int T_DEC = 4;

    // Create 16 distinct synthetic experts (1 per code_id 0..15!) and tile across all 256 slots
    std::vector<uint32_t> h_sig_in(H / 32, 0x5A3C96A5u);
    std::vector<uint32_t> h_sig_out(H / 32, 0xA5C3695Au);
    uint32_t *d_sig_in = nullptr, *d_sig_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sig_in, h_sig_in.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sig_out, h_sig_out.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_sig_in, h_sig_in.data(), h_sig_in.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sig_out, h_sig_out.data(), h_sig_out.size() * 4, cudaMemcpyHostToDevice));

    std::vector<void*> allocs;
    std::vector<FitqExpertDesc> h_w13(E), h_w2(E);
    for (int cid = 0; cid < FITQ_NUM_CODES; ++cid) {
        const bool is_p8 = (cid == static_cast<int>(FitqCode::PLAIN8));
        const FitqCodeSpec* spec = is_p8 ? nullptr : fitq_code_spec(static_cast<FitqCode>(cid));
        float unit = is_p8 ? 1.0f : [&]() { float u; std::memcpy(&u, &spec->default_unit_u32, 4); return u; }();

        auto mk_mat = [&](int N, int K, uint64_t salt, void*& out_data, float*& out_sr) {
            size_t nb = is_p8 ? (size_t)N * K : (size_t)(N / 16) * (K / 16) * spec->W * 4ULL;
            std::vector<uint32_t> buf((nb + 3) / 4);
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = det_u32(salt + i);
            CUDA_CHECK(cudaMalloc(&out_data, nb));
            CUDA_CHECK(cudaMemcpy(out_data, buf.data(), nb, cudaMemcpyHostToDevice));
            allocs.push_back(out_data);

            std::vector<float> sr(N, 0.01f * unit);
            CUDA_CHECK(cudaMalloc(&out_sr, N * 4));
            CUDA_CHECK(cudaMemcpy(out_sr, sr.data(), N * 4, cudaMemcpyHostToDevice));
            allocs.push_back(out_sr);
        };

        void *d13 = nullptr, *d2 = nullptr;
        float *sr13 = nullptr, *sr2 = nullptr;
        mk_mat(W13_N, H, (uint64_t)(cid + 1) * 10000000ULL, d13, sr13);
        mk_mat(H, I,     (uint64_t)(cid + 1) * 20000000ULL, d2,  sr2);
        for (int e = cid; e < E; e += FITQ_NUM_CODES) {
            h_w13[e] = {d13, sr13, d_sig_in, d_sig_out, 128, 128, static_cast<uint8_t>(cid), {0, 0, 0}};
            h_w2[e]  = {d2,  sr2,  d_sig_in, d_sig_out, 128, 128, static_cast<uint8_t>(cid), {0, 0, 0}};
        }
    }

    FitqExpertDesc *d_w13 = nullptr, *d_w2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w13, E * sizeof(FitqExpertDesc)));
    CUDA_CHECK(cudaMalloc(&d_w2,  E * sizeof(FitqExpertDesc)));
    CUDA_CHECK(cudaMemcpy(d_w13, h_w13.data(), E * sizeof(FitqExpertDesc), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2,  h_w2.data(),  E * sizeof(FitqExpertDesc), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_x((size_t)T_PF * H);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(0.5f * sinf((float)i * 0.031f));
    std::vector<int32_t> h_ids((size_t)T_PF * 8);
    std::vector<float> h_wts((size_t)T_PF * 8, 0.125f);
    for (int t = 0; t < T_PF; ++t) {
        for (int k = 0; k < 8; ++k) h_ids[t * 8 + k] = (t * 5 + k * 2) % E; // hits all 16 codes!
    }

    __nv_bfloat16 *d_x = nullptr, *d_w13_out = nullptr, *d_out_sorted = nullptr, *d_out_pf = nullptr, *d_out_dec = nullptr;
    int8_t *d_x_i8 = nullptr, *d_mid_i8 = nullptr;
    float *d_x_sc = nullptr, *d_x_ws = nullptr, *d_mid_sc = nullptr, *d_mid_ws = nullptr, *d_partial = nullptr, *d_wts = nullptr, *d_w_sorted = nullptr;
    int32_t *d_ids = nullptr, *d_grp = nullptr, *d_cur = nullptr, *d_nt = nullptr, *d_tok = nullptr, *d_s2d = nullptr, *d_esort = nullptr;
    int4* d_tmeta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_w13_out, (size_t)T_PF * 8 * W13_N * 2));
    CUDA_CHECK(cudaMalloc(&d_out_sorted, (size_t)T_PF * 8 * H * 2));
    CUDA_CHECK(cudaMalloc(&d_out_pf, (size_t)T_PF * H * 2));
    CUDA_CHECK(cudaMalloc(&d_out_dec, (size_t)T_DEC * H * 2));
    CUDA_CHECK(cudaMalloc(&d_x_i8, (size_t)T_PF * H));
    CUDA_CHECK(cudaMalloc(&d_mid_i8, (size_t)T_PF * 8 * I));
    CUDA_CHECK(cudaMalloc(&d_x_sc, (size_t)T_PF * 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_x_ws, (size_t)T_PF * 4));
    CUDA_CHECK(cudaMalloc(&d_mid_sc, (size_t)T_PF * 8 * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_mid_ws, (size_t)T_PF * 8 * 4));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)T_DEC * 8 * H * 4));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w_sorted, h_wts.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_grp, (size_t)T_DEC * 8 * 6 * 4));
    CUDA_CHECK(cudaMalloc(&d_cur, E * 4));
    CUDA_CHECK(cudaMalloc(&d_nt, 4));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)T_PF * 8 * 4));
    CUDA_CHECK(cudaMalloc(&d_s2d, (size_t)T_PF * 8 * 4));
    CUDA_CHECK(cudaMalloc(&d_esort, (size_t)T_PF * 8 * 4));
    CUDA_CHECK(cudaMalloc(&d_tmeta, ((size_t)T_PF * 8 + E) * sizeof(int4)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    // Run prefill at BOTH T=24 (BM=8) and T=144 (BM=32), and compare against graphed decode (T=4)!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    qwen4_moe_fitq_decode_launch(
        d_x, d_ids, d_wts, d_sig_in, 128, 128, d_w13, d_w2,
        d_x_i8, d_x_sc, d_x_ws, d_w13_out, d_mid_i8, d_mid_sc, d_mid_ws,
        d_partial, d_grp, d_out_dec, T_DEC, st, false);
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> got_dec((size_t)T_DEC * H);
    CUDA_CHECK(cudaMemcpy(got_dec.data(), d_out_dec, got_dec.size() * 2, cudaMemcpyDeviceToHost));

    // Test BM=8, BM=16 (NG=2), BM=32 (NG=4), and BM=64 (NG=8) on mixed-code routing (all 16 codes)!
    for (int ftm : {8, 16, 32, 64}) {
        const int t_test = (ftm == 8) ? 24 : T_PF;
        qwen4_moe_fitq_prefill_launch(
            d_x, d_ids, d_wts, d_sig_in, 128, 128, d_w13, d_w2,
            d_cur, d_tmeta, d_nt, d_tok, d_s2d, d_w_sorted,
            d_x_i8, d_x_sc, d_x_ws, d_w13_out, d_mid_i8, d_mid_sc, d_mid_ws,
            d_out_sorted, d_out_pf, t_test, st, nullptr, nullptr, d_esort, ftm);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_pf((size_t)T_DEC * H);
        CUDA_CHECK(cudaMemcpy(got_pf.data(), d_out_pf, got_pf.size() * 2, cudaMemcpyDeviceToHost));
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < got_dec.size(); ++i) {
            double a = __bfloat162float(got_pf[i]);
            double b = __bfloat162float(got_dec[i]);
            ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
            err2 += (a - b) * (a - b);
            ref2 += a * a;
        }
        EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 1e-2)
            << "MoE prefill T=" << t_test << " tile_m=" << ftm << " vs graphed decode mismatch";
    }

    // 16/32/64-token tiles (NG=2/4/8) + T=1/T=4 fused decode against each other on skewed experts,
    // explicitly covering cid=5 (4-stage) AND high-rate cid=11..14 (fq4p5, fq5, fq5p5, fq6 3-stage)!
    for (int test_cid : {5, 11, 12, 13, 14}) {
        std::vector<int32_t> skewed((size_t)T_PF * 8, test_cid);
        CUDA_CHECK(cudaMemcpy(d_ids, skewed.data(), skewed.size() * 4, cudaMemcpyHostToDevice));
        qwen4_moe_fitq_prefill_launch(
            d_x, d_ids, d_wts, d_sig_in, 128, 128, d_w13, d_w2,
            d_cur, d_tmeta, d_nt, d_tok, d_s2d, d_w_sorted,
            d_x_i8, d_x_sc, d_x_ws, d_w13_out, d_mid_i8, d_mid_sc, d_mid_ws,
            d_out_sorted, d_out_pf, T_PF, st, nullptr, nullptr, d_esort, 32);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> got32((size_t)T_PF * H);
        CUDA_CHECK(cudaMemcpy(got32.data(), d_out_pf, got32.size() * 2, cudaMemcpyDeviceToHost));

        for (int ftm : {8, 16, 64}) {
            qwen4_moe_fitq_prefill_launch(
                d_x, d_ids, d_wts, d_sig_in, 128, 128, d_w13, d_w2,
                d_cur, d_tmeta, d_nt, d_tok, d_s2d, d_w_sorted,
                d_x_i8, d_x_sc, d_x_ws, d_w13_out, d_mid_i8, d_mid_sc, d_mid_ws,
                d_out_sorted, d_out_pf, T_PF, st, nullptr, nullptr, d_esort, ftm);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_ftm((size_t)T_PF * H);
            CUDA_CHECK(cudaMemcpy(got_ftm.data(), d_out_pf, got_ftm.size() * 2, cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < got32.size(); ++i) {
                double a = __bfloat162float(got_ftm[i]);
                double b = __bfloat162float(got32[i]);
                ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
                err2 += (a - b) * (a - b);
                ref2 += b * b;
            }
            EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 1e-2)
                << "MoE cid=" << test_cid << " tile " << ftm << " vs tile 32 mismatch";
        }

        // Also check T=1 (ungrouped) and T=4 (grouped) fused decode against tile 32 reference
        for (int t_d : {1, T_DEC}) {
            qwen4_moe_fitq_decode_launch(
                d_x, d_ids, d_wts, d_sig_in, 128, 128, d_w13, d_w2,
                d_x_i8, d_x_sc, d_x_ws, d_w13_out, d_mid_i8, d_mid_sc, d_mid_ws,
                d_partial, d_grp, d_out_dec, t_d, st, false);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_d((size_t)t_d * H);
            CUDA_CHECK(cudaMemcpy(got_d.data(), d_out_dec, got_d.size() * 2, cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < got_d.size(); ++i) {
                double a = __bfloat162float(got_d[i]);
                double b = __bfloat162float(got32[i]);
                ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
                err2 += (a - b) * (a - b);
                ref2 += b * b;
            }
            EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 1e-2)
                << "MoE cid=" << test_cid << " decode T=" << t_d << " vs tile 32 mismatch";
        }
    }

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaFree(d_x); cudaFree(d_w13_out); cudaFree(d_out_sorted); cudaFree(d_out_pf); cudaFree(d_out_dec);
    cudaFree(d_x_i8); cudaFree(d_mid_i8); cudaFree(d_x_sc); cudaFree(d_x_ws);
    cudaFree(d_mid_sc); cudaFree(d_mid_ws); cudaFree(d_partial); cudaFree(d_wts); cudaFree(d_w_sorted);
    cudaFree(d_ids); cudaFree(d_grp); cudaFree(d_cur); cudaFree(d_nt);
    cudaFree(d_tok); cudaFree(d_s2d); cudaFree(d_esort); cudaFree(d_tmeta);
    cudaFree(d_w13); cudaFree(d_w2); cudaFree(d_sig_in); cudaFree(d_sig_out);
    for (void* p : allocs) cudaFree(p);
    ctx.destroy();
}

TEST(Fitq2KernelTest, FusedSplitKLargeKAndCudaGraphDeterminism) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto det_u32 = [](uint64_t seed) -> uint32_t {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((seed >> 16) ^ (seed >> 40));
    };

    // N=256 (grid_x=2), K=2048 (16 A8 blocks) forces fused Split-K (split_k=8..16) across M=1..64!
    constexpr int N = 256;
    constexpr int K = 2048;
    constexpr int B_A8 = 128;
    constexpr int N_BLKS = K / B_A8;
    constexpr int M_MAX = 64;
    constexpr size_t SPLITK_FLOATS = 2097152ULL;

    std::vector<uint32_t> h_in_signs(K / 32), h_out_signs(N / 32);
    for (size_t i = 0; i < h_in_signs.size(); ++i)  h_in_signs[i]  = det_u32(701 + i);
    for (size_t i = 0; i < h_out_signs.size(); ++i) h_out_signs[i] = det_u32(802 + i);

    std::vector<__nv_bfloat16> h_x((size_t)M_MAX * K);
    for (int m = 0; m < M_MAX; ++m) {
        for (int k = 0; k < K; ++k) {
            h_x[(size_t)m * K + k] = __float2bfloat16(0.5f * sinf((float)(m * 71 + k) * 0.037f));
        }
    }

    uint32_t *d_in_signs = nullptr, *d_out_signs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    int8_t* d_a = nullptr;
    float *d_sc = nullptr, *d_wsum = nullptr, *d_sr = nullptr, *d_splitk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in_signs, h_in_signs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_signs, h_out_signs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_a, (size_t)M_MAX * K));
    CUDA_CHECK(cudaMalloc(&d_sc, (size_t)M_MAX * N_BLKS * 4));
    CUDA_CHECK(cudaMalloc(&d_wsum, (size_t)M_MAX * 4));
    CUDA_CHECK(cudaMalloc(&d_sr, N * 4));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)M_MAX * N * 2));
    CUDA_CHECK(cudaMalloc(&d_splitk, SPLITK_FLOATS * 4));
    CUDA_CHECK(cudaMemcpy(d_in_signs, h_in_signs.data(), h_in_signs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_signs, h_out_signs.data(), h_out_signs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

    fitq_rot_in_quant_a8_launch(d_x, d_in_signs, d_a, d_sc, d_wsum, M_MAX, K, 128, B_A8, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<int8_t> got_a((size_t)M_MAX * K);
    std::vector<float> got_sc((size_t)M_MAX * N_BLKS);
    CUDA_CHECK(cudaMemcpy(got_a.data(), d_a, got_a.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sc.data(), d_sc, got_sc.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> h_srow(N);
    for (int r = 0; r < N; ++r) h_srow[r] = 0.02f + 0.0002f * r;

    for (int cid : {7, 8, 11, 12, 14, 15}) {
        const bool is_p8 = (cid == static_cast<int>(FitqCode::PLAIN8));
        const FitqCodeSpec* spec = is_p8 ? nullptr : fitq_code_spec(static_cast<FitqCode>(cid));
        float unit = is_p8 ? 1.0f : [&]() { float u; std::memcpy(&u, &spec->default_unit_u32, 4); return u; }();
        std::vector<float> h_sr_eff(N);
        for (int r = 0; r < N; ++r) h_sr_eff[r] = unit * h_srow[r];
        CUDA_CHECK(cudaMemcpy(d_sr, h_sr_eff.data(), N * 4, cudaMemcpyHostToDevice));

        void* d_wdata = nullptr;
        std::vector<float> ref_wt((size_t)N * K, 0.0f);
        if (is_p8) {
            std::vector<uint8_t> h_u8((size_t)N * K);
            for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = static_cast<uint8_t>(det_u32(500000 + i) & 0xFFu);
            CUDA_CHECK(cudaMalloc(&d_wdata, h_u8.size()));
            CUDA_CHECK(cudaMemcpy(d_wdata, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
            for (int r = 0; r < N; ++r) {
                for (int k = 0; k < K; ++k) {
                    ref_wt[(size_t)r * K + k] = h_sr_eff[r] * static_cast<float>((int)h_u8[(size_t)r * K + k] - 128);
                }
            }
        } else {
            const int n_tiles = N / 16, k_tiles = K / 16, Ww = spec->W;
            std::vector<uint32_t> h_streams((size_t)k_tiles * n_tiles * Ww);
            for (size_t i = 0; i < h_streams.size(); ++i) {
                h_streams[i] = det_u32((uint64_t)(cid + 31) * 1000000ULL + i);
            }
            CUDA_CHECK(cudaMalloc(&d_wdata, h_streams.size() * 4));
            CUDA_CHECK(cudaMemcpy(d_wdata, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
            uint8_t q[256];
            for (int kt = 0; kt < k_tiles; ++kt) {
                for (int nt = 0; nt < n_tiles; ++nt) {
                    const uint32_t* tw = h_streams.data() + ((size_t)kt * n_tiles + nt) * Ww;
                    fitq_decode_tile(*spec, tw, q);
                    for (int dr = 0; dr < 16; ++dr) {
                        int r = nt * 16 + dr;
                        for (int dc = 0; dc < 16; ++dc) {
                            ref_wt[(size_t)r * K + kt * 16 + dc] =
                                ((static_cast<float>(q[dr * 16 + dc]) - spec->centre) * unit) * h_srow[r];
                        }
                    }
                }
            }
        }

        for (int rot_out : {1, 128}) {
            std::vector<float> ref_y((size_t)M_MAX * N, 0.0f);
            for (int m = 0; m < M_MAX; ++m) {
                std::vector<double> yr(N, 0.0);
                for (int r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (int b = 0; b < N_BLKS; ++b) {
                        double bdot = 0.0;
                        for (int i = 0; i < B_A8; ++i) {
                            int k = b * B_A8 + i;
                            bdot += static_cast<double>(ref_wt[(size_t)r * K + k]) *
                                    static_cast<double>(got_a[(size_t)m * K + k]);
                        }
                        acc += bdot * static_cast<double>(got_sc[(size_t)m * N_BLKS + b]);
                    }
                    yr[r] = acc;
                }
                if (rot_out > 1) {
                    fitq_hadamard_blocks_f64(yr.data(), N, rot_out);
                    fitq_apply_signs_f64(yr.data(), N, h_out_signs.data());
                }
                for (int r = 0; r < N; ++r) ref_y[(size_t)m * N + r] = static_cast<float>(yr[r]);
            }

            FitqLinearWeight W;
            W.data = d_wdata; W.s_row_eff = d_sr; W.in_signs = d_in_signs;
            W.out_signs = (rot_out > 1) ? d_out_signs : nullptr;
            W.N = N; W.K = K; W.rot_in = 128; W.rot_out = rot_out; W.a8_block_size = B_A8;
            W.code_id = static_cast<uint8_t>(cid);

            for (int M : {1, 8, 32, 64}) {
                fitq_gemm_prequant_launch(d_a, d_sc, d_wsum, W, d_y, d_splitk, M, st, N, SPLITK_FLOATS);
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> got((size_t)M * N);
                CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * 2, cudaMemcpyDeviceToHost));
                double err2 = 0.0, ref2 = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    double g = __bfloat162float(got[i]);
                    double r = ref_y[i];
                    ASSERT_TRUE(std::isfinite(g));
                    err2 += (g - r) * (g - r);
                    ref2 += r * r;
                }
                EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 1e-2)
                    << "Split-K mismatch cid=" << cid << " rot_out=" << rot_out << " M=" << M;
            }

            // Capture fused Split-K inside a CUDA Graph and replay 3x -> must be bit-for-bit identical!
            if (cid == 12) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                fitq_gemm_prequant_launch(d_a, d_sc, d_wsum, W, d_y, d_splitk, 8, st, N, SPLITK_FLOATS);
                CUDA_CHECK(cudaStreamEndCapture(st, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                std::vector<uint16_t> first((size_t)8 * N), cur((size_t)8 * N);
                for (int rep = 0; rep < 3; ++rep) {
                    CUDA_CHECK(cudaMemsetAsync(d_y, 0, first.size() * 2, st));
                    CUDA_CHECK(cudaGraphLaunch(exec, st));
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaMemcpy(cur.data(), d_y, cur.size() * 2, cudaMemcpyDeviceToHost));
                    if (rep == 0) {
                        first = cur;
                    } else {
                        EXPECT_EQ(first, cur)
                            << "CUDA Graph fused Split-K replay non-deterministic (rot_out=" << rot_out << ")";
                    }
                }
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
        }
        cudaFree(d_wdata);
    }

    cudaFree(d_in_signs); cudaFree(d_out_signs);
    cudaFree(d_x); cudaFree(d_a); cudaFree(d_sc); cudaFree(d_wsum);
    cudaFree(d_sr); cudaFree(d_y); cudaFree(d_splitk);
    ctx.destroy();
}

TEST(Qwen4KernelTest, DFlash2AdaptiveDraftConfAndSetKvLen) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    constexpr int B = 1;
    constexpr int BLK = 8;
    constexpr int NPRED = BLK - 1;
    constexpr int VOCAB = 64;
    constexpr int RANK = 256;

    std::vector<int32_t> h_cids(NPRED * 16);
    std::vector<float> h_logits(NPRED * 16, 0.0f);
    for (int e = 0; e < NPRED; ++e) {
        for (int c = 0; c < 16; ++c) {
            h_cids[e * 16 + c] = (e * 7 + c + 1) % VOCAB;
        }
        // Slots 0 & 1 are highly confident (p > 0.99); slot 2 is flat (p = 1/16 = 0.0625);
        // slots 3..6 are sharp again — cumulative cutoff at 0.12 must stop at v_len = 3!
        if (e != 2) {
            h_logits[e * 16 + 3] = 10.0f;
        } else {
            h_logits[e * 16 + 5] = 0.01f;
        }
    }
    std::vector<__nv_bfloat16> h_zero_proj(NPRED * RANK, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_zero_cb(VOCAB * RANK, __float2bfloat16(0.0f));
    int32_t h_anc = 42;

    int32_t *d_cids = nullptr, *d_anc = nullptr, *d_out_base = nullptr, *d_out_conf = nullptr;
    int32_t *d_vlen = nullptr, *d_pref = nullptr, *d_kvlen = nullptr;
    float* d_logits = nullptr;
    __nv_bfloat16 *d_proj = nullptr, *d_pcb = nullptr, *d_scb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cids, h_cids.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_proj, h_zero_proj.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_pcb, h_zero_cb.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_scb, h_zero_cb.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_anc, 4));
    CUDA_CHECK(cudaMalloc(&d_out_base, BLK * 4));
    CUDA_CHECK(cudaMalloc(&d_out_conf, BLK * 4));
    CUDA_CHECK(cudaMalloc(&d_vlen, 4));
    CUDA_CHECK(cudaMalloc(&d_pref, 4));
    CUDA_CHECK(cudaMalloc(&d_kvlen, 4));

    CUDA_CHECK(cudaMemcpy(d_cids, h_cids.data(), h_cids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_proj, h_zero_proj.data(), h_zero_proj.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pcb, h_zero_cb.data(), h_zero_cb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scb, h_zero_cb.data(), h_zero_cb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_anc, &h_anc, 4, cudaMemcpyHostToDevice));

    // 1) thresh = 0.0f -> full block_size (8)
    launch_dflash_selector_walk(
        d_cids, d_logits, d_proj, d_pcb, d_scb, d_anc,
        nullptr, nullptr, nullptr, d_out_base, nullptr, B, BLK, st, 0.0f, d_vlen);
    int32_t got_vlen0 = 0;
    CUDA_CHECK(cudaMemcpyAsync(&got_vlen0, d_vlen, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    EXPECT_EQ(got_vlen0, BLK);

    // 2) thresh = 0.12f -> stops before flat slot 2 (v_len == 3) while producing bit-identical candidates!
    launch_dflash_selector_walk(
        d_cids, d_logits, d_proj, d_pcb, d_scb, d_anc,
        nullptr, nullptr, nullptr, d_out_conf, nullptr, B, BLK, st, 0.12f, d_vlen);
    int32_t got_vlen1 = 0;
    std::vector<int32_t> h_out_base(BLK), h_out_conf(BLK);
    CUDA_CHECK(cudaMemcpyAsync(&got_vlen1, d_vlen, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_out_base.data(), d_out_base, BLK * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_out_conf.data(), d_out_conf, BLK * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    EXPECT_EQ(got_vlen1, 3);
    EXPECT_EQ(h_out_base, h_out_conf);

    // 3) launch_dflash_set_kvlen inside a CUDA graph
    int32_t h_pref = 1024;
    CUDA_CHECK(cudaMemcpy(d_pref, &h_pref, 4, cudaMemcpyHostToDevice));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_dflash_set_kvlen(d_pref, d_kvlen, 1, got_vlen1, st);
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    int32_t got_kv = 0;
    CUDA_CHECK(cudaMemcpyAsync(&got_kv, d_kvlen, 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    EXPECT_EQ(got_kv, 1024 + 3);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_cids); cudaFree(d_logits); cudaFree(d_proj); cudaFree(d_pcb); cudaFree(d_scb);
    cudaFree(d_anc); cudaFree(d_out_base); cudaFree(d_out_conf);
    cudaFree(d_vlen); cudaFree(d_pref); cudaFree(d_kvlen);
    ctx.destroy();
}

TEST(Fitq2KernelTest, PleGatherModesEmbedInt8RowAndOfficialE2eVectors) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto f32_to_f16_bits = [](float f) -> uint16_t {
        __half h = __float2half(f);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, 2);
        return bits;
    };

    // 1) int8row embedding lookup + 4x HC repeat
    {
        constexpr int V = 32, H = 2048, T = 4;
        std::vector<uint8_t> h_u8((size_t)V * H);
        std::vector<uint16_t> h_s(V);
        for (int v = 0; v < V; ++v) {
            h_s[v] = f32_to_f16_bits(0.02f * (1 + v));
            for (int c = 0; c < H; ++c) h_u8[(size_t)v * H + c] = static_cast<uint8_t>((v * 17 + c * 3) & 0xFF);
        }
        std::vector<int32_t> h_toks = {0, 7, 19, 31};
        uint8_t* d_u8 = nullptr;
        uint16_t* d_s = nullptr;
        int32_t* d_toks = nullptr;
        __nv_bfloat16 *d_single = nullptr, *d_hc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u8, h_u8.size()));
        CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_toks, h_toks.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_single, (size_t)T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_hc, (size_t)T * 4 * H * 2));
        CUDA_CHECK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice));

        FitqInt8RowTable emb{d_u8, d_s, V, H};
        fitq_embed_int8row_lookup_launch(d_toks, emb, d_single, T, st);
        qwen4_fitq_embed_int8row_repeat_hc_launch(d_toks, emb, d_hc, T, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_s((size_t)T * H), got_hc((size_t)T * 4 * H);
        CUDA_CHECK(cudaMemcpy(got_s.data(), d_single, got_s.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hc.data(), d_hc, got_hc.size() * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            int tid = h_toks[t];
            float sc = fitq_f16_to_f32(h_s[tid]);
            for (int c = 0; c < H; ++c) {
                float ref = __bfloat162float(__float2bfloat16(static_cast<float>((int)h_u8[(size_t)tid * H + c] - 128) * sc));
                EXPECT_FLOAT_EQ(__bfloat162float(got_s[(size_t)t * H + c]), ref);
                for (int r = 0; r < 4; ++r) {
                    EXPECT_FLOAT_EQ(__bfloat162float(got_hc[(size_t)(t * 4 + r) * H + c]), ref);
                }
            }
        }
        cudaFree(d_u8); cudaFree(d_s); cudaFree(d_toks); cudaFree(d_single); cudaFree(d_hc);
    }

    // 2) All 3 FITQ 2.0 PLE n-gram gather kernels: exact BF16, int8row, and packedrow (fq4 & fq6)
    {
        constexpr int NUM_HEADS = 16;
        constexpr int HEAD_DIM = 128;
        constexpr int ROWS_PER_HEAD = 256;
        constexpr int TOTAL_ROWS = NUM_HEADS * ROWS_PER_HEAD;
        constexpr int B = 1, T_PF = 4, Q_DEC = 2;
        constexpr int32_t EOS = Qwen4Config::EOS_TOKEN_0;

        std::vector<int64_t> h_mult = {1000003LL, 2000003LL, 3000017LL};
        std::vector<int64_t> h_offs(NUM_HEADS), h_vs(NUM_HEADS);
        for (int h = 0; h < NUM_HEADS; ++h) {
            h_offs[h] = h * ROWS_PER_HEAD;
            h_vs[h] = ROWS_PER_HEAD;
        }
        std::vector<int32_t> h_pf_toks = {11, 22, 33, 44};
        std::vector<int32_t> h_cu = {0, T_PF};
        std::vector<int32_t> h_slots = {0};
        std::vector<int32_t> h_dec_toks = {55, 66};
        std::vector<int32_t> h_init_hist = {EOS, EOS};

        int64_t *d_mult = nullptr, *d_offs = nullptr, *d_vs = nullptr;
        int32_t *d_pf_toks = nullptr, *d_cu = nullptr, *d_slots = nullptr, *d_dec_toks = nullptr;
        int32_t *d_hist = nullptr, *d_hist_inter = nullptr;
        __nv_bfloat16 *d_emb_pf = nullptr, *d_emb_dec = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mult, h_mult.size() * 8));
        CUDA_CHECK(cudaMalloc(&d_offs, h_offs.size() * 8));
        CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * 8));
        CUDA_CHECK(cudaMalloc(&d_pf_toks, h_pf_toks.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_cu, h_cu.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_dec_toks, h_dec_toks.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_hist, 2 * 4));
        CUDA_CHECK(cudaMalloc(&d_hist_inter, Q_DEC * 2 * 4));
        CUDA_CHECK(cudaMalloc(&d_emb_pf, (size_t)T_PF * NUM_HEADS * HEAD_DIM * 2));
        CUDA_CHECK(cudaMalloc(&d_emb_dec, (size_t)Q_DEC * NUM_HEADS * HEAD_DIM * 2));
        CUDA_CHECK(cudaMemcpy(d_mult, h_mult.data(), h_mult.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pf_toks, h_pf_toks.data(), h_pf_toks.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cu, h_cu.data(), h_cu.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dec_toks, h_dec_toks.data(), h_dec_toks.size() * 4, cudaMemcpyHostToDevice));

        auto cpu_row_idx = [&](int tok_pos, int h) -> int64_t {
            const int32_t seq[6] = {11, 22, 33, 44, 55, 66};
            int32_t s0 = seq[tok_pos];
            int32_t p1 = (tok_pos >= 1) ? seq[tok_pos - 1] : EOS;
            int32_t p2 = (tok_pos >= 2) ? seq[tok_pos - 2] : EOS;
            int32_t s1 = p1;
            int32_t s2 = (p1 == EOS) ? EOS : p2;
            int64_t m2 = ((int64_t)s0 * h_mult[0]) ^ ((int64_t)s1 * h_mult[1]);
            int64_t m = (h < 8) ? m2 : (m2 ^ ((int64_t)s2 * h_mult[2]));
            int64_t r = m % h_vs[h];
            if (r < 0) r += h_vs[h];
            return h_offs[h] + r;
        };

        // 2a) exact BF16 PLE table
        {
            std::vector<__nv_bfloat16> h_tbl((size_t)TOTAL_ROWS * HEAD_DIM);
            for (size_t i = 0; i < h_tbl.size(); ++i) h_tbl[i] = __float2bfloat16(0.25f * sinf((float)i * 0.013f));
            __nv_bfloat16* d_tbl = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tbl, h_tbl.size() * 2));
            CUDA_CHECK(cudaMemcpy(d_tbl, h_tbl.data(), h_tbl.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hist, h_init_hist.data(), 8, cudaMemcpyHostToDevice));

            qwen4_fitq_ple_ngram_gather_bf16_prefill_launch(
                d_pf_toks, d_cu, d_slots, d_hist, d_mult, d_offs, d_vs, d_tbl, d_emb_pf, B, T_PF, st);
            qwen4_fitq_ple_ngram_gather_bf16_decode_verify_launch(
                d_dec_toks, d_slots, d_hist, d_hist_inter, d_mult, d_offs, d_vs, d_tbl, d_emb_dec, B, Q_DEC, true, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> got_pf((size_t)T_PF * NUM_HEADS * HEAD_DIM);
            std::vector<__nv_bfloat16> got_dec((size_t)Q_DEC * NUM_HEADS * HEAD_DIM);
            CUDA_CHECK(cudaMemcpy(got_pf.data(), d_emb_pf, got_pf.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_dec.data(), d_emb_dec, got_dec.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T_PF; ++t) {
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int64_t row = cpu_row_idx(t, h);
                    for (int c = 0; c < HEAD_DIM; ++c) {
                        EXPECT_FLOAT_EQ(__bfloat162float(got_pf[((size_t)t * NUM_HEADS + h) * HEAD_DIM + c]),
                                        __bfloat162float(h_tbl[(size_t)row * HEAD_DIM + c]));
                    }
                }
            }
            for (int q = 0; q < Q_DEC; ++q) {
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int64_t row = cpu_row_idx(T_PF + q, h);
                    for (int c = 0; c < HEAD_DIM; ++c) {
                        EXPECT_FLOAT_EQ(__bfloat162float(got_dec[((size_t)q * NUM_HEADS + h) * HEAD_DIM + c]),
                                        __bfloat162float(h_tbl[(size_t)row * HEAD_DIM + c]));
                    }
                }
            }
            cudaFree(d_tbl);
        }

        // 2b) int8row PLE table
        {
            std::vector<uint8_t> h_u8((size_t)TOTAL_ROWS * HEAD_DIM);
            std::vector<uint16_t> h_s(TOTAL_ROWS);
            for (int r = 0; r < TOTAL_ROWS; ++r) {
                h_s[r] = f32_to_f16_bits(0.005f * (1 + (r % 17)));
                for (int c = 0; c < HEAD_DIM; ++c) h_u8[(size_t)r * HEAD_DIM + c] = static_cast<uint8_t>((r * 13 + c * 7) & 0xFF);
            }
            uint8_t* d_u8 = nullptr;
            uint16_t* d_s = nullptr;
            CUDA_CHECK(cudaMalloc(&d_u8, h_u8.size()));
            CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * 2));
            CUDA_CHECK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hist, h_init_hist.data(), 8, cudaMemcpyHostToDevice));

            FitqInt8RowTable tbl{d_u8, d_s, TOTAL_ROWS, HEAD_DIM};
            qwen4_fitq_ple_ngram_gather_prefill_launch(
                d_pf_toks, d_cu, d_slots, d_hist, d_mult, d_offs, d_vs, tbl, d_emb_pf, B, T_PF, st);
            qwen4_fitq_ple_ngram_gather_decode_verify_launch(
                d_dec_toks, d_slots, d_hist, d_hist_inter, d_mult, d_offs, d_vs, tbl, d_emb_dec, B, Q_DEC, true, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> got_dec((size_t)Q_DEC * NUM_HEADS * HEAD_DIM);
            CUDA_CHECK(cudaMemcpy(got_dec.data(), d_emb_dec, got_dec.size() * 2, cudaMemcpyDeviceToHost));
            for (int q = 0; q < Q_DEC; ++q) {
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int64_t row = cpu_row_idx(T_PF + q, h);
                    float sc = fitq_f16_to_f32(h_s[row]);
                    for (int c = 0; c < HEAD_DIM; ++c) {
                        float ref = __bfloat162float(__float2bfloat16(static_cast<float>((int)h_u8[(size_t)row * HEAD_DIM + c] - 128) * sc));
                        EXPECT_FLOAT_EQ(__bfloat162float(got_dec[((size_t)q * NUM_HEADS + h) * HEAD_DIM + c]), ref);
                    }
                }
            }
            cudaFree(d_u8); cudaFree(d_s);
        }

        // 2c) packedrow PLE table (fq4 and fq6)
        for (FitqCode code : {FitqCode::FQ4, FitqCode::FQ6}) {
            const FitqCodeSpec* sp = fitq_code_spec(code);
            ASSERT_NE(sp, nullptr);
            float unit = 0.0f;
            std::memcpy(&unit, &sp->default_unit_u32, 4);
            const int w_row = fitq_row_words(*sp, HEAD_DIM);
            std::vector<uint32_t> h_data((size_t)TOTAL_ROWS * w_row);
            std::vector<uint16_t> h_s(TOTAL_ROWS);
            for (int r = 0; r < TOTAL_ROWS; ++r) {
                h_s[r] = f32_to_f16_bits(0.02f * (1 + (r % 9)));
                for (int w = 0; w < w_row; ++w) h_data[(size_t)r * w_row + w] = (uint32_t)((r * 2654435761u) ^ (w * 2246822519u));
            }
            uint32_t* d_data = nullptr;
            uint16_t* d_s = nullptr;
            CUDA_CHECK(cudaMalloc(&d_data, h_data.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * 2));
            CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), h_data.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_hist, h_init_hist.data(), 8, cudaMemcpyHostToDevice));

            FitqPackedRowTable tbl{d_data, d_s, TOTAL_ROWS, HEAD_DIM, w_row, unit, static_cast<uint8_t>(code)};
            qwen4_fitq_ple_ngram_gather_packedrow_prefill_launch(
                d_pf_toks, d_cu, d_slots, d_hist, d_mult, d_offs, d_vs, tbl, d_emb_pf, B, T_PF, st);
            qwen4_fitq_ple_ngram_gather_packedrow_decode_verify_launch(
                d_dec_toks, d_slots, d_hist, d_hist_inter, d_mult, d_offs, d_vs, tbl, d_emb_dec, B, Q_DEC, true, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> got_dec((size_t)Q_DEC * NUM_HEADS * HEAD_DIM);
            CUDA_CHECK(cudaMemcpy(got_dec.data(), d_emb_dec, got_dec.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> qrow(HEAD_DIM);
            for (int q = 0; q < Q_DEC; ++q) {
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int64_t row = cpu_row_idx(T_PF + q, h);
                    fitq_decode_ring(*sp, h_data.data() + (size_t)row * w_row, HEAD_DIM, qrow.data());
                    float u_eff = unit * fitq_f16_to_f32(h_s[row]);
                    for (int c = 0; c < HEAD_DIM; ++c) {
                        float ref = __bfloat162float(__float2bfloat16((static_cast<float>(qrow[c]) - sp->centre) * u_eff));
                        EXPECT_FLOAT_EQ(__bfloat162float(got_dec[((size_t)q * NUM_HEADS + h) * HEAD_DIM + c]), ref);
                    }
                }
            }
            cudaFree(d_data); cudaFree(d_s);
        }

        cudaFree(d_mult); cudaFree(d_offs); cudaFree(d_vs);
        cudaFree(d_pf_toks); cudaFree(d_cu); cudaFree(d_slots); cudaFree(d_dec_toks);
        cudaFree(d_hist); cudaFree(d_hist_inter); cudaFree(d_emb_pf); cudaFree(d_emb_dec);
    }

    // 3) Official Morrowmake vectors_v2/e2e_256x512/ GPU conformance across ALL 15 fq0p5..fq6 codes!
    if (const char* vdir = std::getenv("FITQ2_VECTORS_DIR"); vdir && *vdir) {
        const std::string e2e_dir = std::string(vdir) + "/e2e_256x512";
        FitqFile ff;
        ff.open(e2e_dir, /*verify_sha256=*/true);

        constexpr int M = 4, N = 256, K = 512, ROT = 128, B_A8 = 128;
        std::vector<float> h_x((size_t)M * K);
        const char* rdir = std::getenv("FITQ2_E2E_REF_DIR");
        bool has_golden = false;
        if (rdir && *rdir) {
            std::ifstream f(std::string(rdir) + "/X.f32", std::ios::binary);
            if (f.good()) {
                f.read(reinterpret_cast<char*>(h_x.data()), (std::streamsize)(h_x.size() * 4));
                has_golden = (f.gcount() == (std::streamsize)(h_x.size() * 4));
            }
        }
        if (!has_golden) {
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.6f * sinf((float)i * 0.037f) + 0.2f * cosf((float)i * 0.019f);
        }

        const FitqRecord& sin_rec = ff.require_known("L0.in.x");
        std::vector<uint32_t> h_sin(K / 32);
        ASSERT_EQ(sin_rec.part("bits").nbytes, h_sin.size() * 4);
        std::memcpy(h_sin.data(), ff.part_ptr(sin_rec, "bits"), h_sin.size() * 4);

        uint32_t* d_sin = nullptr;
        float *d_x = nullptr, *d_sc = nullptr, *d_ws = nullptr, *d_y = nullptr;
        int8_t* d_a = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sin, h_sin.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_a, (size_t)M * K));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)M * (K / B_A8) * 4));
        CUDA_CHECK(cudaMalloc(&d_ws, (size_t)M * 4));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)M * N * 4));
        CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        fitq_rot_in_quant_a8_f32_launch(d_x, d_sin, d_a, d_sc, d_ws, M, K, ROT, B_A8, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        if (has_golden) {
            std::vector<int8_t> got_a((size_t)M * K), ref_a((size_t)M * K);
            CUDA_CHECK(cudaMemcpy(got_a.data(), d_a, got_a.size(), cudaMemcpyDeviceToHost));
            std::ifstream fa(std::string(rdir) + "/X_q.i8", std::ios::binary);
            if (fa.good()) {
                fa.read(reinterpret_cast<char*>(ref_a.data()), (std::streamsize)ref_a.size());
                int mismatches = 0;
                for (size_t i = 0; i < ref_a.size(); ++i) {
                    if (got_a[i] != ref_a[i]) ++mismatches;
                    EXPECT_LE(std::abs((int)got_a[i] - (int)ref_a[i]), 1);
                }
                EXPECT_LE(mismatches, 2) << "Too many X_q mismatches vs official e2e_reference.npz";
            }
        }

        for (int cid = 0; cid < 15; ++cid) {
            const FitqCodeSpec* sp = fitq_code_spec(static_cast<FitqCode>(cid));
            ASSERT_NE(sp, nullptr);
            const std::string tname = std::string("model.language_model.layers.0.proj_") + sp->name + ".weight";
            const FitqRecord& rec = ff.require_known(tname);

            const uint64_t q_bytes = rec.part("streams").nbytes;
            const uint8_t* q_ptr = ff.part_ptr(rec, "streams");
            const uint8_t* s_ptr = ff.part_ptr(rec, "s_row");
            std::vector<float> h_sr(N);
            std::memcpy(h_sr.data(), s_ptr, N * 4);
            for (int r = 0; r < N; ++r) h_sr[r] *= rec.unit;

            void* d_q = nullptr;
            float* d_sr = nullptr;
            uint32_t* d_sout = nullptr;
            CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
            CUDA_CHECK(cudaMalloc(&d_sr, N * 4));
            CUDA_CHECK(cudaMemcpy(d_q, q_ptr, q_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sr, h_sr.data(), N * 4, cudaMemcpyHostToDevice));
            if (rec.has_part("out_signs")) {
                const uint64_t os_bytes = rec.part("out_signs").nbytes;
                CUDA_CHECK(cudaMalloc(&d_sout, os_bytes));
                CUDA_CHECK(cudaMemcpy(d_sout, ff.part_ptr(rec, "out_signs"), os_bytes, cudaMemcpyHostToDevice));
            }

            FitqLinearWeight W;
            W.data = d_q; W.s_row_eff = d_sr; W.in_signs = d_sin; W.out_signs = d_sout;
            W.N = N; W.K = K; W.rot_in = static_cast<uint16_t>(rec.rot_in); W.rot_out = static_cast<uint16_t>(rec.rot_out);
            W.a8_block_size = static_cast<uint16_t>(ff.a8_block_size()); W.code_id = static_cast<uint8_t>(cid);

            fitq_gemm_prequant_f32_launch(d_a, d_sc, d_ws, W, d_y, M, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<float> got_y((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * 4, cudaMemcpyDeviceToHost));

            if (has_golden) {
                std::vector<float> ref_y((size_t)M * N);
                std::ifstream fy(std::string(rdir) + "/y_a8__" + sp->name + ".f32", std::ios::binary);
                ASSERT_TRUE(fy.good()) << "Missing golden y_a8__" << sp->name;
                fy.read(reinterpret_cast<char*>(ref_y.data()), (std::streamsize)(ref_y.size() * 4));
                double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
                for (size_t i = 0; i < got_y.size(); ++i) {
                    double d = std::fabs((double)got_y[i] - (double)ref_y[i]);
                    max_abs = std::max(max_abs, d);
                    err2 += d * d;
                    ref2 += (double)ref_y[i] * ref_y[i];
                }
                double rel = std::sqrt(err2 / (ref2 + 1e-12));
                EXPECT_LT(rel, 1e-4) << "Golden e2e_reference.npz y_a8 mismatch on " << sp->name
                                     << " (max_abs=" << max_abs << ", rel=" << rel << ")";
            } else {
                std::vector<float> dec_w = ff.decode_tensor_f32(tname);
                double err2 = 0.0, ref2 = 0.0;
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < N; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) acc += (double)dec_w[(size_t)r * K + k] * (double)h_x[(size_t)m * K + k];
                        double d = (double)got_y[(size_t)m * N + r] - acc;
                        err2 += d * d;
                        ref2 += acc * acc;
                    }
                }
                EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 2e-2) << "e2e mismatch on " << sp->name;
            }
            cudaFree(d_q); cudaFree(d_sr); if (d_sout) cudaFree(d_sout);
        }

        cudaFree(d_sin); cudaFree(d_x); cudaFree(d_a); cudaFree(d_sc); cudaFree(d_ws); cudaFree(d_y);
    }

    ctx.destroy();
}

// ============================================================================
// NemoChonk (Mistral 5 Nano) Kernel Verification against FP32 CPU reference:
//   1) Wide Residual 3-stream init + fused 2-read RMSNorm + write
//   2) Clamped Squared-ReLU (scale=16.0) + LayerNorm
//   3) MXFP8 block-32 quantize + dequant + GEMV (M=1,4) + cuBLAS GEMM (M=32)
//   4) GDP Conv1d + H=3 Householder recurrence (prefill == decode == non-destructive verify+commit)
//      + Mamba2 Gated RMSNorm (norm_before_gate=False)
//   5) DSA KV+FP8 Indexer write + Top-2048 selector (>2048 ctx) + NoPE MQA attention (16Q/1KV, D=256)
//   6) Latent MXFP4 MoE Top-10 router + MXFP4 W1 (clamped_relu2) + W2 + RMSNorm
// ============================================================================
TEST(NemoChonkKernelTest, WideResidualMxfp8GdpDsaAndMxfp4Moe) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto to_bf16 = [](float x) { return __float2bfloat16(x); };
    auto from_bf16 = [](__nv_bfloat16 x) { return __bfloat162float(x); };
    auto det = [](int i, float s = 0.25f) { return s * sinf(static_cast<float>(i) * 0.173f + 0.29f); };

    // 1) Wide Residual 3-stream + Clamped ReLU2 + LayerNorm
    {
        constexpr int T = 4;
        constexpr int H = NemoChonkConfig::HIDDEN_SIZE;
        constexpr int S = NemoChonkConfig::WIDE_STREAMS;
        std::vector<__nv_bfloat16> h_streams(T * S * H), h_upd1(T * H), h_upd2(T * H);
        std::vector<__nv_bfloat16> h_nw1(H), h_nw2(H), h_lnw(H), h_lnb(H);
        for (size_t i = 0; i < h_streams.size(); ++i) h_streams[i] = to_bf16(det((int)i, 0.4f));
        for (size_t i = 0; i < h_upd1.size(); ++i) {
            h_upd1[i] = to_bf16(det((int)i + 5, 0.3f));
            h_upd2[i] = to_bf16(det((int)i + 19, 0.2f));
        }
        for (int c = 0; c < H; ++c) {
            h_nw1[c] = to_bf16(1.0f + det(c, 0.1f));
            h_nw2[c] = to_bf16(1.0f + det(c + 7, 0.1f));
            h_lnw[c] = to_bf16(1.0f + det(c + 13, 0.1f));
            h_lnb[c] = to_bf16(det(c + 23, 0.05f));
        }
        float h_rl1[S] = {-0.3f, 0.4f, 0.8f};
        float h_rl2[S] = {0.2f, -0.5f, 0.6f};
        float h_wl[S]  = {0.1f, -0.2f, 0.5f};
        float h_ret[S] = {0.7f, -0.4f, 0.2f};

        __nv_bfloat16 *d_st = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_u1 = nullptr, *d_u2 = nullptr;
        __nv_bfloat16 *d_nw1 = nullptr, *d_nw2 = nullptr, *d_lnw = nullptr, *d_lnb = nullptr, *d_ln_out = nullptr;
        float *d_rl1 = nullptr, *d_rl2 = nullptr, *d_wl = nullptr, *d_ret = nullptr;
        CUDA_CHECK(cudaMalloc(&d_st, h_streams.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_o1, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_o2, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_u1, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_u2, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_nw1, H * 2));
        CUDA_CHECK(cudaMalloc(&d_nw2, H * 2));
        CUDA_CHECK(cudaMalloc(&d_lnw, H * 2));
        CUDA_CHECK(cudaMalloc(&d_lnb, H * 2));
        CUDA_CHECK(cudaMalloc(&d_ln_out, T * H * 2));
        CUDA_CHECK(cudaMalloc(&d_rl1, S * 4));
        CUDA_CHECK(cudaMalloc(&d_rl2, S * 4));
        CUDA_CHECK(cudaMalloc(&d_wl, S * 4));
        CUDA_CHECK(cudaMalloc(&d_ret, S * 4));

        CUDA_CHECK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u1, h_upd1.data(), h_upd1.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u2, h_upd2.data(), h_upd2.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw1, h_nw1.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw2, h_nw2.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lnw, h_lnw.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lnb, h_lnb.data(), H * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rl1, h_rl1, S * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rl2, h_rl2, S * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wl, h_wl, S * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ret, h_ret, S * 4, cudaMemcpyHostToDevice));

        nemochonk_wide_read_norm_launch(d_st, d_rl1, d_nw1, d_o1, d_rl2, d_nw2, d_o2, T, H, st);
        nemochonk_wide_write_launch(d_st, d_u1, d_u2, d_wl, d_ret, T, H, st);
        nemochonk_layernorm_launch(d_o1, d_lnw, d_lnb, d_ln_out, T, H, NemoChonkConfig::INDEXER_NORM_EPS, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_o1(T * H), got_o2(T * H), got_st(T * S * H), got_ln(T * H);
        CUDA_CHECK(cudaMemcpy(got_o1.data(), d_o1, got_o1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_o2.data(), d_o2, got_o2.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_st.data(), d_st, got_st.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ln.data(), d_ln_out, got_ln.size() * 2, cudaMemcpyDeviceToHost));

        auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
        float max_e_read = 0.0f, max_e_write = 0.0f, max_e_ln = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> m1(H, 0.0f), m2(H, 0.0f);
            double ss1 = 0.0, ss2 = 0.0;
            for (int c = 0; c < H; ++c) {
                for (int s = 0; s < S; ++s) {
                    float v = from_bf16(h_streams[(t * S + s) * H + c]);
                    m1[c] += sig(h_rl1[s]) * v;
                    m2[c] += sig(h_rl2[s]) * v;
                }
                ss1 += (double)m1[c] * m1[c];
                ss2 += (double)m2[c] * m2[c];
            }
            float inv1 = 1.0f / sqrtf((float)(ss1 / H) + NemoChonkConfig::RMS_EPS);
            float inv2 = 1.0f / sqrtf((float)(ss2 / H) + NemoChonkConfig::RMS_EPS);
            std::vector<float> o1_ref(H);
            double mean = 0.0;
            for (int c = 0; c < H; ++c) {
                o1_ref[c] = from_bf16(to_bf16(m1[c] * inv1 * from_bf16(h_nw1[c])));
                float o2_ref = from_bf16(to_bf16(m2[c] * inv2 * from_bf16(h_nw2[c])));
                max_e_read = std::max(max_e_read, fabsf(o1_ref[c] - from_bf16(got_o1[t * H + c])));
                max_e_read = std::max(max_e_read, fabsf(o2_ref - from_bf16(got_o2[t * H + c])));
                mean += from_bf16(got_o1[t * H + c]);
                float u = from_bf16(h_upd1[t * H + c]) + from_bf16(h_upd2[t * H + c]);
                for (int s = 0; s < S; ++s) {
                    float prev = from_bf16(h_streams[(t * S + s) * H + c]);
                    float r = 1.0f - NemoChonkConfig::WIDE_MAX_FORGET * sig(-h_ret[s]);
                    float w = 2.0f * sig(h_wl[s]);
                    float nxt = prev * r + u * w;
                    max_e_write = std::max(max_e_write, fabsf(nxt - from_bf16(got_st[(t * S + s) * H + c])));
                }
            }
            mean /= H;
            double var = 0.0;
            for (int c = 0; c < H; ++c) {
                double d = from_bf16(got_o1[t * H + c]) - mean;
                var += d * d;
            }
            float inv_ln = 1.0f / sqrtf((float)(var / H) + NemoChonkConfig::INDEXER_NORM_EPS);
            for (int c = 0; c < H; ++c) {
                float ref_ln = (from_bf16(got_o1[t * H + c]) - (float)mean) * inv_ln * from_bf16(h_lnw[c]) + from_bf16(h_lnb[c]);
                max_e_ln = std::max(max_e_ln, fabsf(ref_ln - from_bf16(got_ln[t * H + c])));
            }
        }
        EXPECT_LT(max_e_read, 2e-2f);
        EXPECT_LT(max_e_write, 2e-2f);
        EXPECT_LT(max_e_ln, 2e-2f);

        // Clamped ReLU2 check
        nemochonk_clamped_relu2_launch(d_o1, d_o2, T * H, NemoChonkConfig::CLAMP_RELU2_SCALE, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(got_o2.data(), d_o2, got_o2.size() * 2, cudaMemcpyDeviceToHost));
        float max_e_act = 0.0f;
        for (int i = 0; i < T * H; ++i) {
            float x = from_bf16(got_o1[i]);
            float c = 16.0f * tanhf(x / 16.0f);
            float ref = (c > 0.0f) ? (c * c) : 0.0f;
            max_e_act = std::max(max_e_act, fabsf(ref - from_bf16(got_o2[i])));
        }
        EXPECT_LT(max_e_act, 3e-2f);

        cudaFree(d_st); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_u1); cudaFree(d_u2);
        cudaFree(d_nw1); cudaFree(d_nw2); cudaFree(d_lnw); cudaFree(d_lnb); cudaFree(d_ln_out);
        cudaFree(d_rl1); cudaFree(d_rl2); cudaFree(d_wl); cudaFree(d_ret);
    }

    // 2) MXFP8 block-32 quantize + dequant + GEMV (M=1,4) + cuBLAS GEMM (M=32)
    {
        constexpr int N = 256, K = 512;
        std::vector<__nv_bfloat16> h_w(N * K);
        for (int i = 0; i < N * K; ++i) h_w[i] = to_bf16(det(i, 0.35f));
        __nv_bfloat16* d_w = nullptr;
        float* d_qs = nullptr;
        __nv_fp8_e4m3* d_q = nullptr;
        uint8_t* d_sc = nullptr;
        __nv_bfloat16* d_deq = nullptr;
        std::vector<float> h_qs(N * (K / 32), 1.0f);
        CUDA_CHECK(cudaMalloc(&d_w, N * K * 2));
        CUDA_CHECK(cudaMalloc(&d_qs, h_qs.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_q, N * K));
        CUDA_CHECK(cudaMalloc(&d_sc, N * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_deq, N * K * 2));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), N * K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 4, cudaMemcpyHostToDevice));

        nemochonk_quantize_bf16_to_mxfp8_launch(d_w, d_qs, d_q, d_sc, N, K, st);
        NemoChonkLinearWeight lw;
        lw.fp8 = d_q; lw.scale = d_sc; lw.rows = N; lw.cols = K; lw.is_mxfp8 = true;

        for (int M : {1, 4, 32}) {
            std::vector<__nv_bfloat16> h_x(M * K);
            for (int i = 0; i < M * K; ++i) h_x[i] = to_bf16(det(i + 111 * M, 0.3f));
            __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
            CUDA_CHECK(cudaMalloc(&d_y, M * N * 2));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice));
            nemochonk_linear_launch(ctx.cublas, d_x, lw, d_y, d_deq, N * K, M, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_y(M * N);
            CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost));
            double err2 = 0.0, ref2 = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += from_bf16(h_x[m * K + k]) * from_bf16(h_w[n * K + k]);
                    double d = from_bf16(got_y[m * N + n]) - acc;
                    err2 += d * d;
                    ref2 += acc * acc;
                }
            }
            EXPECT_LT(std::sqrt(err2 / (ref2 + 1e-12)), 0.04) << "MXFP8 linear mismatch at M=" << M;
            cudaFree(d_x); cudaFree(d_y);
        }
        cudaFree(d_w); cudaFree(d_qs); cudaFree(d_q); cudaFree(d_sc); cudaFree(d_deq);
    }

    // 3) GDP Conv1d + H=3 Householder recurrence (prefill == decode == verify+commit) + Mamba2 Gated RMSNorm
    {
        constexpr int T_PRE = 6;
        constexpr int Q_LEN = 4;
        constexpr int T_TOT = T_PRE + Q_LEN;
        constexpr int QKVG = NemoChonkConfig::GDP_QKV_GATE_DIM; // 18432
        constexpr int CDIM = NemoChonkConfig::GDP_CONV_DIM;     // 16896
        constexpr int DBDIM = NemoChonkConfig::GDP_DECAY_BETA_DIM; // 96
        constexpr int NH = NemoChonkConfig::GDP_HEADS;          // 24
        constexpr int HK = NemoChonkConfig::GDP_K_DIM_PER_HEAD; // 128
        constexpr int HV = NemoChonkConfig::GDP_V_DIM_PER_HEAD; // 64
        constexpr int OUTD = NemoChonkConfig::GDP_OUT_DIM;      // 1536

        std::vector<__nv_bfloat16> h_qkvg((size_t)T_TOT * QKVG), h_db((size_t)T_TOT * DBDIM);
        std::vector<__nv_bfloat16> h_convw((size_t)CDIM * 4), h_onorm(OUTD);
        std::vector<float> h_Alog(NH), h_dtbias(NH);
        for (size_t i = 0; i < h_qkvg.size(); ++i) h_qkvg[i] = to_bf16(det((int)i, 0.15f));
        for (size_t i = 0; i < h_db.size(); ++i) h_db[i] = to_bf16(det((int)i + 7, 0.4f));
        for (size_t i = 0; i < h_convw.size(); ++i) h_convw[i] = to_bf16(det((int)i + 13, 0.25f));
        for (int i = 0; i < OUTD; ++i) h_onorm[i] = to_bf16(1.0f + det(i, 0.1f));
        for (int h = 0; h < NH; ++h) { h_Alog[h] = -0.5f + 0.02f * h; h_dtbias[h] = -0.2f + 0.03f * h; }

        __nv_bfloat16 *d_qkvg = nullptr, *d_db = nullptr, *d_convw = nullptr, *d_onorm = nullptr;
        __nv_bfloat16 *d_conv_out_a = nullptr, *d_conv_out_b = nullptr;
        __nv_bfloat16 *d_out_a = nullptr, *d_out_b = nullptr, *d_norm_a = nullptr;
        __nv_bfloat16 *d_cstate_a = nullptr, *d_cstate_b = nullptr, *d_cinter = nullptr;
        float *d_Alog = nullptr, *d_dtbias = nullptr, *d_ssm_a = nullptr, *d_ssm_b = nullptr, *d_sinter = nullptr;
        int32_t *d_cu = nullptr, *d_ss = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qkvg, h_qkvg.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_db, h_db.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_convw, h_convw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_onorm, OUTD * 2));
        CUDA_CHECK(cudaMalloc(&d_conv_out_a, (size_t)T_TOT * CDIM * 2));
        CUDA_CHECK(cudaMalloc(&d_conv_out_b, (size_t)T_TOT * CDIM * 2));
        CUDA_CHECK(cudaMalloc(&d_out_a, (size_t)T_TOT * OUTD * 2));
        CUDA_CHECK(cudaMalloc(&d_out_b, (size_t)T_TOT * OUTD * 2));
        CUDA_CHECK(cudaMalloc(&d_norm_a, (size_t)T_TOT * OUTD * 2));
        CUDA_CHECK(cudaMalloc(&d_cstate_a, (size_t)CDIM * 3 * 2));
        CUDA_CHECK(cudaMalloc(&d_cstate_b, (size_t)CDIM * 3 * 2));
        CUDA_CHECK(cudaMalloc(&d_cinter, (size_t)Q_LEN * CDIM * 3 * 2));
        CUDA_CHECK(cudaMalloc(&d_Alog, NH * 4));
        CUDA_CHECK(cudaMalloc(&d_dtbias, NH * 4));
        CUDA_CHECK(cudaMalloc(&d_ssm_a, (size_t)NH * HV * HK * 4));
        CUDA_CHECK(cudaMalloc(&d_ssm_b, (size_t)NH * HV * HK * 4));
        CUDA_CHECK(cudaMalloc(&d_sinter, (size_t)Q_LEN * NH * HV * HK * 4));
        CUDA_CHECK(cudaMalloc(&d_cu, 8));
        CUDA_CHECK(cudaMalloc(&d_ss, 4));

        CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_db, h_db.data(), h_db.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_onorm, h_onorm.data(), OUTD * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Alog, h_Alog.data(), NH * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dtbias, h_dtbias.data(), NH * 4, cudaMemcpyHostToDevice));

        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpy(d_ss, &zero, 4, cudaMemcpyHostToDevice));

        // Path A: single full prefill of all T_TOT tokens
        CUDA_CHECK(cudaMemset(d_cstate_a, 0, (size_t)CDIM * 3 * 2));
        CUDA_CHECK(cudaMemset(d_ssm_a, 0, (size_t)NH * HV * HK * 4));
        int32_t cu_full[2] = {0, T_TOT};
        CUDA_CHECK(cudaMemcpy(d_cu, cu_full, 8, cudaMemcpyHostToDevice));
        nemochonk_gdp_conv1d_prefill_launch(d_qkvg, d_convw, d_cstate_a, d_ss, d_cu, d_conv_out_a, 1, st);
        nemochonk_gdp_recurrence_prefill_launch(d_conv_out_a, d_db, d_Alog, d_dtbias, d_ssm_a, d_ss, d_cu, d_out_a, 1, st);
        nemochonk_gdp_mamba2_norm_launch(d_out_a, d_qkvg, d_onorm, d_norm_a, T_TOT, st);

        // Path B: prefill T_PRE tokens, then non-destructive verify Q_LEN tokens (does NOT mutate state!), then inplace decode Q_LEN tokens
        CUDA_CHECK(cudaMemset(d_cstate_b, 0, (size_t)CDIM * 3 * 2));
        CUDA_CHECK(cudaMemset(d_ssm_b, 0, (size_t)NH * HV * HK * 4));
        int32_t cu_pre[2] = {0, T_PRE};
        CUDA_CHECK(cudaMemcpy(d_cu, cu_pre, 8, cudaMemcpyHostToDevice));
        nemochonk_gdp_conv1d_prefill_launch(d_qkvg, d_convw, d_cstate_b, d_ss, d_cu, d_conv_out_b, 1, st);
        nemochonk_gdp_recurrence_prefill_launch(d_conv_out_b, d_db, d_Alog, d_dtbias, d_ssm_b, d_ss, d_cu, d_out_b, 1, st);
        // Non-destructive verify for tokens [T_PRE .. T_TOT-1]
        nemochonk_gdp_conv1d_decode_verify_launch(
            d_qkvg + (size_t)T_PRE * QKVG, d_convw, d_cstate_b, d_cinter, d_ss,
            d_conv_out_b + (size_t)T_PRE * CDIM, 1, Q_LEN, /*commit_inplace=*/false, st);
        nemochonk_gdp_recurrence_decode_verify_launch(
            d_conv_out_b + (size_t)T_PRE * CDIM, d_db + (size_t)T_PRE * DBDIM, d_Alog, d_dtbias,
            d_ssm_b, d_sinter, d_ss, d_out_b + (size_t)T_PRE * OUTD, 1, Q_LEN, /*commit_inplace=*/false, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> out_a(T_TOT * OUTD), out_b(T_TOT * OUTD), norm_a(T_TOT * OUTD);
        CUDA_CHECK(cudaMemcpy(out_a.data(), d_out_a, out_a.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_b.data(), d_out_b, out_b.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(norm_a.data(), d_norm_a, norm_a.size() * 2, cudaMemcpyDeviceToHost));

        // Verify prefill == prefill+verify bit-exact / tight match!
        float max_pv_diff = 0.0f;
        for (size_t i = 0; i < out_a.size(); ++i) {
            max_pv_diff = std::max(max_pv_diff, fabsf(from_bf16(out_a[i]) - from_bf16(out_b[i])));
        }
        EXPECT_LT(max_pv_diff, 1e-4f) << "GDP prefill vs non-destructive verify mismatch!";

        // Independent CPU FP32 reference for GDP Conv1d + H=3 Householder recurrence (head 0 across all T_TOT steps)!
        {
            std::vector<float> conv_ref((size_t)T_TOT * CDIM, 0.0f);
            for (int t = 0; t < T_TOT; ++t) {
                for (int c = 0; c < CDIM; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        int src_t = t - (3 - k);
                        float xv = (src_t >= 0) ? from_bf16(h_qkvg[(size_t)src_t * QKVG + c]) : 0.0f;
                        acc += xv * from_bf16(h_convw[(size_t)c * 4 + k]);
                    }
                    float silu_acc = acc / (1.0f + expf(-acc));
                    conv_ref[(size_t)t * CDIM + c] = from_bf16(to_bf16(silu_acc));
                }
            }
            constexpr int H0 = 0;
            std::vector<float> S_ref(HV * HK, 0.0f);
            float max_cpu_gdp_err = 0.0f;
            for (int t = 0; t < T_TOT; ++t) {
                const float* cr = conv_ref.data() + (size_t)t * CDIM;
                float qv[HK];
                double qn = 0.0;
                for (int d = 0; d < HK; ++d) { qv[d] = cr[H0 * HK + d]; qn += (double)qv[d] * qv[d]; }
                float q_inv = (1.0f / sqrtf((float)qn + 1e-6f)) * (1.0f / sqrtf((float)HK));
                for (int d = 0; d < HK; ++d) qv[d] *= q_inv;

                float raw_decay = from_bf16(h_db[(size_t)t * DBDIM + H0]);
                float sp = log1pf(expf(raw_decay + h_dtbias[H0]));
                float g = expf(-expf(h_Alog[H0]) * sp);

                for (int hh = 0; hh < 3; ++hh) {
                    float kv[HK], vv[HV];
                    double kn = 0.0;
                    for (int d = 0; d < HK; ++d) {
                        kv[d] = cr[NemoChonkConfig::GDP_Q_DIM + (H0 * 3 + hh) * HK + d];
                        kn += (double)kv[d] * kv[d];
                    }
                    float k_inv = 1.0f / sqrtf((float)kn + 1e-6f);
                    for (int d = 0; d < HK; ++d) kv[d] *= k_inv;
                    for (int v = 0; v < HV; ++v) {
                        vv[v] = cr[NemoChonkConfig::GDP_Q_DIM + NemoChonkConfig::GDP_K_DIM + (H0 * 3 + hh) * HV + v];
                    }
                    float beta = 1.0f / (1.0f + expf(-from_bf16(h_db[(size_t)t * DBDIM + NH + H0 * 3 + hh])));
                    for (int v = 0; v < HV; ++v) {
                        if (hh == 0) {
                            for (int d = 0; d < HK; ++d) S_ref[v * HK + d] *= g;
                        }
                        float proj = 0.0f;
                        for (int d = 0; d < HK; ++d) proj += S_ref[v * HK + d] * kv[d];
                        float delta = beta * (vv[v] - proj);
                        for (int d = 0; d < HK; ++d) S_ref[v * HK + d] += delta * kv[d];
                    }
                }
                for (int v = 0; v < HV; ++v) {
                    float y = 0.0f;
                    for (int d = 0; d < HK; ++d) y += S_ref[v * HK + d] * qv[d];
                    max_cpu_gdp_err = std::max(max_cpu_gdp_err, fabsf(y - from_bf16(out_a[(size_t)t * OUTD + H0 * HV + v])));
                }
            }
            EXPECT_LT(max_cpu_gdp_err, 5e-3f) << "GDP H=3 Householder recurrence vs CPU FP32 reference mismatch!";
        }

        // Verify Mamba2 Gated RMSNorm (norm_before_gate=False) against exact CPU FP32 reference!
        float max_gn_err = 0.0f;
        for (int t = 0; t < T_TOT; ++t) {
            for (int h = 0; h < NH; ++h) {
                float vals[HV];
                double ss = 0.0;
                for (int d = 0; d < HV; ++d) {
                    int idx = h * HV + d;
                    float y = from_bf16(out_a[t * OUTD + idx]);
                    float z = from_bf16(h_qkvg[(size_t)t * QKVG + CDIM + idx]);
                    float g = y * (z / (1.0f + expf(-z)));
                    vals[d] = g;
                    ss += (double)g * g;
                }
                float inv = 1.0f / sqrtf((float)(ss / HV) + NemoChonkConfig::RMS_EPS);
                for (int d = 0; d < HV; ++d) {
                    int idx = h * HV + d;
                    float ref = vals[d] * inv * from_bf16(h_onorm[idx]);
                    max_gn_err = std::max(max_gn_err, fabsf(ref - from_bf16(norm_a[t * OUTD + idx])));
                }
            }
        }
        EXPECT_LT(max_gn_err, 2e-2f) << "GDP Mamba2 gated RMSNorm mismatch!";

        // Verify 2D-parallel GDP Conv1D prefill + Chunked WY GDP (T=53 = 3 full 16-tok chunks + 5-tok tail!)
        {
            constexpr int T_PAR = 53;
            std::vector<__nv_bfloat16> h_pq((size_t)T_PAR * QKVG);
            for (size_t i = 0; i < h_pq.size(); ++i) h_pq[i] = to_bf16(det((int)i + 5, 0.2f));
            __nv_bfloat16 *d_pq = nullptr, *d_po_seq = nullptr, *d_po_par = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pq, h_pq.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_po_seq, (size_t)T_PAR * CDIM * 2));
            CUDA_CHECK(cudaMalloc(&d_po_par, (size_t)T_PAR * CDIM * 2));
            CUDA_CHECK(cudaMemcpy(d_pq, h_pq.data(), h_pq.size() * 2, cudaMemcpyHostToDevice));
            int32_t cu_p[2] = {0, T_PAR};
            CUDA_CHECK(cudaMemcpy(d_cu, cu_p, 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_cstate_a, 0, (size_t)CDIM * 3 * 2));
            CUDA_CHECK(cudaMemset(d_cstate_b, 0, (size_t)CDIM * 3 * 2));
            nemochonk_gdp_conv1d_prefill_launch(d_pq, d_convw, d_cstate_a, d_ss, d_cu, d_po_seq, 1, st, 0);
            nemochonk_gdp_conv1d_prefill_launch(d_pq, d_convw, d_cstate_b, d_ss, d_cu, d_po_par, 1, st, T_PAR);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> o_seq((size_t)T_PAR * CDIM), o_par((size_t)T_PAR * CDIM);
            std::vector<__nv_bfloat16> st_seq((size_t)CDIM * 3), st_par((size_t)CDIM * 3);
            CUDA_CHECK(cudaMemcpy(o_seq.data(), d_po_seq, o_seq.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_par.data(), d_po_par, o_par.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st_seq.data(), d_cstate_a, st_seq.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st_par.data(), d_cstate_b, st_par.size() * 2, cudaMemcpyDeviceToHost));
            float max_cdiff = 0.0f, max_sdiff = 0.0f;
            for (size_t i = 0; i < o_seq.size(); ++i) max_cdiff = std::max(max_cdiff, fabsf(from_bf16(o_seq[i]) - from_bf16(o_par[i])));
            for (size_t i = 0; i < st_seq.size(); ++i) max_sdiff = std::max(max_sdiff, fabsf(from_bf16(st_seq[i]) - from_bf16(st_par[i])));
            EXPECT_EQ(max_cdiff, 0.0f) << "2D-parallel GDP conv1d output mismatch vs sequential!";
            EXPECT_EQ(max_sdiff, 0.0f) << "2D-parallel GDP conv1d saved state mismatch vs sequential!";

            // Verify Chunked Tensor-Core WY GDP prefill (T=48 = 3 chunks * 16 tok = 144 Householder steps)
            // matches exact sequential recurrent GPU kernel on BOTH output AND final FP32 SSM state!
            std::vector<__nv_bfloat16> h_pdb((size_t)T_PAR * DBDIM);
            for (size_t i = 0; i < h_pdb.size(); ++i) h_pdb[i] = to_bf16(det((int)i + 29, 0.35f));
            __nv_bfloat16 *d_pdb = nullptr, *d_rec_out = nullptr, *d_chk_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pdb, h_pdb.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_rec_out, (size_t)T_PAR * OUTD * 2));
            CUDA_CHECK(cudaMalloc(&d_chk_out, (size_t)T_PAR * OUTD * 2));
            CUDA_CHECK(cudaMemcpy(d_pdb, h_pdb.data(), h_pdb.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_ssm_a, 0, (size_t)NH * HV * HK * 4));
            CUDA_CHECK(cudaMemset(d_ssm_b, 0, (size_t)NH * HV * HK * 4));

            NemoChonkGdpChunkScratch csc{};
            csc.max_chunks = (T_PAR + 15) / 16 + 2;
            CUDA_CHECK(cudaMalloc(&csc.q_norm, (size_t)T_PAR * NH * HK * 2));
            CUDA_CHECK(cudaMalloc(&csc.k_norm, (size_t)T_PAR * 3 * NH * HK * 2));
            CUDA_CHECK(cudaMalloc(&csc.w_buf, (size_t)T_PAR * 3 * NH * HK * 2));
            CUDA_CHECK(cudaMalloc(&csc.u_buf, (size_t)T_PAR * 3 * NH * HV * 2));
            CUDA_CHECK(cudaMalloc(&csc.v_new, (size_t)T_PAR * 3 * NH * HV * 2));
            CUDA_CHECK(cudaMalloc(&csc.h_chunks, (size_t)csc.max_chunks * NH * HV * HK * 2));
            CUDA_CHECK(cudaMalloc(&csc.g_cum, (size_t)T_PAR * NH * 4));
            CUDA_CHECK(cudaMalloc(&csc.cu_chunks, 8));

            nemochonk_gdp_recurrence_prefill_launch(d_po_par, d_pdb, d_Alog, d_dtbias, d_ssm_a, d_ss, d_cu, d_rec_out, 1, st, nullptr, 0);
            nemochonk_gdp_recurrence_prefill_launch(d_po_par, d_pdb, d_Alog, d_dtbias, d_ssm_b, d_ss, d_cu, d_chk_out, 1, st, &csc, T_PAR);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> o_rec((size_t)T_PAR * OUTD), o_chk((size_t)T_PAR * OUTD);
            std::vector<float> ssm_rec((size_t)NH * HV * HK), ssm_chk((size_t)NH * HV * HK);
            CUDA_CHECK(cudaMemcpy(o_rec.data(), d_rec_out, o_rec.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_chk.data(), d_chk_out, o_chk.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ssm_rec.data(), d_ssm_a, ssm_rec.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ssm_chk.data(), d_ssm_b, ssm_chk.size() * 4, cudaMemcpyDeviceToHost));

            float max_out_diff = 0.0f, max_ssm_diff = 0.0f;
            for (size_t i = 0; i < o_rec.size(); ++i) max_out_diff = std::max(max_out_diff, fabsf(from_bf16(o_rec[i]) - from_bf16(o_chk[i])));
            for (size_t i = 0; i < ssm_rec.size(); ++i) max_ssm_diff = std::max(max_ssm_diff, fabsf(ssm_rec[i] - ssm_chk[i]));
            EXPECT_LT(max_out_diff, 2e-2f) << "Chunked WY GDP output mismatch vs recurrent!";
            EXPECT_LT(max_ssm_diff, 3e-2f) << "Chunked WY GDP final SSM state mismatch vs recurrent!";

            cudaFree(csc.q_norm); cudaFree(csc.k_norm); cudaFree(csc.w_buf); cudaFree(csc.u_buf);
            cudaFree(csc.v_new); cudaFree(csc.h_chunks); cudaFree(csc.g_cum); cudaFree(csc.cu_chunks);
            cudaFree(d_pdb); cudaFree(d_rec_out); cudaFree(d_chk_out);
            cudaFree(d_pq); cudaFree(d_po_seq); cudaFree(d_po_par);
        }

        cudaFree(d_qkvg); cudaFree(d_db); cudaFree(d_convw); cudaFree(d_onorm);
        cudaFree(d_conv_out_a); cudaFree(d_conv_out_b); cudaFree(d_out_a); cudaFree(d_out_b); cudaFree(d_norm_a);
        cudaFree(d_cstate_a); cudaFree(d_cstate_b); cudaFree(d_cinter);
        cudaFree(d_Alog); cudaFree(d_dtbias); cudaFree(d_ssm_a); cudaFree(d_ssm_b); cudaFree(d_sinter);
        cudaFree(d_cu); cudaFree(d_ss);
    }

    // 4) DSA KV+FP8 Indexer write + Top-2048 selector + NoPE MQA attention (16Q/1KV, D=256)
    {
        constexpr int T = 40;
        constexpr int KV_BLKS = 4;
        std::vector<__nv_bfloat16> h_qkv((size_t)T * NemoChonkConfig::DSA_QKV_DIM);
        std::vector<__nv_bfloat16> h_kw((size_t)T * (NemoChonkConfig::DSA_INDEX_HEAD_DIM + NemoChonkConfig::DSA_INDEX_HEADS));
        std::vector<__nv_bfloat16> h_knw(NemoChonkConfig::DSA_INDEX_HEAD_DIM, to_bf16(1.0f));
        std::vector<__nv_bfloat16> h_knb(NemoChonkConfig::DSA_INDEX_HEAD_DIM, to_bf16(0.0f));
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = to_bf16(det((int)i, 0.25f));
        for (size_t i = 0; i < h_kw.size(); ++i) h_kw[i] = to_bf16(det((int)i + 3, 0.2f));
        std::vector<int32_t> h_slots(T), h_pos(T), h_qseq(T, 0), h_bt = {0, 1, 2, 3};
        for (int i = 0; i < T; ++i) { h_slots[i] = i; h_pos[i] = i; }

        __nv_bfloat16 *d_qkv = nullptr, *d_kw = nullptr, *d_knw = nullptr, *d_knb = nullptr;
        __nv_bfloat16 *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
        __nv_fp8_e4m3* d_ikc = nullptr;
        float* d_iks = nullptr;
        int32_t *d_sl = nullptr, *d_pos = nullptr, *d_qs = nullptr, *d_bt = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_knw, h_knw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_knb, h_knb.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kc, (size_t)KV_BLKS * 16 * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_vc, (size_t)KV_BLKS * 16 * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_ikc, (size_t)KV_BLKS * 16 * 128));
        CUDA_CHECK(cudaMalloc(&d_iks, (size_t)KV_BLKS * 16 * 4));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * 16 * 256 * 2));
        CUDA_CHECK(cudaMalloc(&d_sl, T * 4));
        CUDA_CHECK(cudaMalloc(&d_pos, T * 4));
        CUDA_CHECK(cudaMalloc(&d_qs, T * 4));
        CUDA_CHECK(cudaMalloc(&d_bt, KV_BLKS * 4));

        CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knw, h_knw.data(), h_knw.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_knb, h_knb.data(), h_knb.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl, h_slots.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qs, h_qseq.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), KV_BLKS * 4, cudaMemcpyHostToDevice));

        nemochonk_dsa_kv_and_indexer_write_launch(d_qkv, d_kw, d_knw, d_knb, d_kc, d_vc, d_ikc, d_iks, d_sl, T, st);
        nemochonk_dsa_mqa_attn_launch(d_qkv, d_kc, d_vc, d_bt, d_qs, d_pos, nullptr, d_out, T, KV_BLKS, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_out(T * 16 * 256);
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2, cudaMemcpyDeviceToHost));

        float max_attn_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 16; ++h) {
                std::vector<float> scores(t + 1);
                float mx = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    float s = 0.0f;
                    for (int d = 0; d < 256; ++d) {
                        s += from_bf16(h_qkv[(size_t)t * 4608 + h * 256 + d]) *
                             from_bf16(h_qkv[(size_t)j * 4608 + 4096 + d]);
                    }
                    s *= 0.0625f;
                    scores[j] = s;
                    mx = std::max(mx, s);
                }
                float denom = 0.0f;
                for (int j = 0; j <= t; ++j) { scores[j] = expf(scores[j] - mx); denom += scores[j]; }
                for (int d = 0; d < 256; ++d) {
                    float ref = 0.0f;
                    for (int j = 0; j <= t; ++j) {
                        ref += (scores[j] / denom) * from_bf16(h_qkv[(size_t)j * 4608 + 4352 + d]);
                    }
                    max_attn_err = std::max(max_attn_err, fabsf(ref - from_bf16(got_out[(size_t)t * 4096 + h * 256 + d])));
                }
            }
        }
        EXPECT_LT(max_attn_err, 2e-2f) << "DSA NoPE MQA attention mismatch!";

        // Verify Split-K FlashDecoding matches single-block MQA attention!
        {
            float *d_skm = nullptr, *d_skl = nullptr, *d_ska = nullptr;
            __nv_bfloat16* d_out_sk = nullptr;
            CUDA_CHECK(cudaMalloc(&d_skm, (size_t)T * 16 * 8 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_skl, (size_t)T * 16 * 8 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ska, (size_t)T * 16 * 8 * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out_sk, (size_t)T * 16 * 256 * 2));
            nemochonk_dsa_mqa_attn_splitk_launch(
                d_qkv, d_kc, d_vc, d_bt, d_qs, d_pos, nullptr,
                d_skm, d_skl, d_ska, T, d_out_sk, T, KV_BLKS, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> got_sk(T * 16 * 256);
            CUDA_CHECK(cudaMemcpy(got_sk.data(), d_out_sk, got_sk.size() * 2, cudaMemcpyDeviceToHost));
            float max_sk_diff = 0.0f;
            for (size_t i = 0; i < got_sk.size(); ++i) {
                max_sk_diff = std::max(max_sk_diff, fabsf(from_bf16(got_sk[i]) - from_bf16(got_out[i])));
            }
            EXPECT_LT(max_sk_diff, 5e-3f) << "DSA Split-K FlashDecoding mismatch vs baseline!";
            cudaFree(d_skm); cudaFree(d_skl); cudaFree(d_ska); cudaFree(d_out_sk);
        }

        // Also test DSA Top-2048 Lightning Indexer selector at >2048 context (virtual 4096 tokens using 2 physical blocks!)
        {
            constexpr int V_SEQ = 4096;
            constexpr int V_BLKS = V_SEQ / 16; // 256 logical blocks mapped to 2 physical blocks (0 = neutral, 1 = hot)
            constexpr int HOT_BLK = 199;       // positions 3184..3199
            std::vector<__nv_fp8_e4m3> h_ik(2 * 16 * 128, __nv_fp8_e4m3(0.0f));
            for (int p = 0; p < 16; ++p)
                for (int d = 0; d < 128; ++d) h_ik[(1 * 16 + p) * 128 + d] = __nv_fp8_e4m3(2.0f);
            std::vector<float> h_is(2 * 16, 1.0f);
            std::vector<__nv_bfloat16> h_iq(4 * 128, to_bf16(1.0f));
            std::vector<__nv_bfloat16> h_ikw(132, to_bf16(1.0f));
            std::vector<int32_t> h_vbt(V_BLKS, 0);
            h_vbt[HOT_BLK] = 1;
            int32_t h_vpos = V_SEQ - 1, h_vseq = 0, h_vlen = V_SEQ;

            __nv_fp8_e4m3* d_vik = nullptr;
            float *d_vis = nullptr, *d_vsc = nullptr;
            __nv_bfloat16 *d_viq = nullptr, *d_vikw = nullptr;
            int32_t *d_vbt = nullptr, *d_vpos = nullptr, *d_vseq = nullptr, *d_vlen = nullptr, *d_vtop = nullptr;
            CUDA_CHECK(cudaMalloc(&d_vik, h_ik.size()));
            CUDA_CHECK(cudaMalloc(&d_vis, h_is.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_vsc, V_SEQ * 4));
            CUDA_CHECK(cudaMalloc(&d_viq, h_iq.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_vikw, h_ikw.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_vbt, V_BLKS * 4));
            CUDA_CHECK(cudaMalloc(&d_vpos, 4));
            CUDA_CHECK(cudaMalloc(&d_vseq, 4));
            CUDA_CHECK(cudaMalloc(&d_vlen, 4));
            CUDA_CHECK(cudaMalloc(&d_vtop, NemoChonkConfig::DSA_INDEX_TOPK * 4));
            CUDA_CHECK(cudaMemcpy(d_vik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vis, h_is.data(), h_is.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_viq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vikw, h_ikw.data(), h_ikw.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vbt, h_vbt.data(), V_BLKS * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vpos, &h_vpos, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vseq, &h_vseq, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vlen, &h_vlen, 4, cudaMemcpyHostToDevice));

            nemochonk_dsa_select_topk_launch(
                d_viq, d_vikw, d_vik, d_vis, d_vbt, d_vlen, d_vseq, d_vpos,
                d_vsc, V_SEQ, d_vtop, 1, V_BLKS, V_SEQ, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<int32_t> got_top(NemoChonkConfig::DSA_INDEX_TOPK);
            CUDA_CHECK(cudaMemcpy(got_top.data(), d_vtop, got_top.size() * 4, cudaMemcpyDeviceToHost));
            int found_hot = 0;
            for (int32_t pos : got_top) {
                if (pos >= HOT_BLK * 16 && pos < (HOT_BLK + 1) * 16) ++found_hot;
            }
            EXPECT_EQ(found_hot, 16) << "DSA Top-2048 indexer missed planted hot positions!";

            cudaFree(d_vik); cudaFree(d_vis); cudaFree(d_vsc); cudaFree(d_viq); cudaFree(d_vikw);
            cudaFree(d_vbt); cudaFree(d_vpos); cudaFree(d_vseq); cudaFree(d_vlen); cudaFree(d_vtop);
        }

        cudaFree(d_qkv); cudaFree(d_kw); cudaFree(d_knw); cudaFree(d_knb);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ikc); cudaFree(d_iks);
        cudaFree(d_out); cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_qs); cudaFree(d_bt);
    }

    // 5) Latent MXFP4 MoE Top-10 router + MXFP4 W1 (clamped_relu2) + W2 + RMSNorm
    {
        constexpr int T = 2;
        constexpr int E = NemoChonkConfig::NUM_EXPERTS; // 512
        constexpr int KTOP = NemoChonkConfig::TOP_K;    // 10
        constexpr int L = NemoChonkConfig::LATENT_DIM;  // 768
        constexpr int I = NemoChonkConfig::MOE_INTER;   // 4096

        std::vector<float> h_rlogits(T * E), h_rbias(E);
        for (int i = 0; i < T * E; ++i) h_rlogits[i] = det(i, 1.5f);
        for (int e = 0; e < E; ++e) h_rbias[e] = det(e + 99, 0.3f);

        float *d_rl = nullptr, *d_rb = nullptr, *d_tw = nullptr;
        int32_t* d_tid = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rl, T * E * 4));
        CUDA_CHECK(cudaMalloc(&d_rb, E * 4));
        CUDA_CHECK(cudaMalloc(&d_tid, T * KTOP * 4));
        CUDA_CHECK(cudaMalloc(&d_tw, T * KTOP * 4));
        CUDA_CHECK(cudaMemcpy(d_rl, h_rlogits.data(), T * E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rb, h_rbias.data(), E * 4, cudaMemcpyHostToDevice));

        nemochonk_moe_route_topk10_launch(d_rl, d_rb, d_tid, d_tw, T, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<int32_t> got_ids(T * KTOP);
        std::vector<float> got_w(T * KTOP);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_tid, got_ids.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_w.data(), d_tw, got_w.size() * 4, cudaMemcpyDeviceToHost));

        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> raw_sig(E);
            for (int e = 0; e < E; ++e) {
                float s = 1.0f / (1.0f + expf(-h_rlogits[t * E + e]));
                raw_sig[e] = s;
                sc[e] = {s + h_rbias[e], -e};
            }
            std::sort(sc.begin(), sc.end(), std::greater<>());
            float sum_s = 0.0f;
            for (int k = 0; k < KTOP; ++k) sum_s += raw_sig[-sc[k].second];
            for (int k = 0; k < KTOP; ++k) {
                int exp_e = -sc[k].second;
                EXPECT_EQ(got_ids[t * KTOP + k], exp_e);
                float exp_w = (raw_sig[exp_e] / sum_s) * NemoChonkConfig::ROUTED_SCALE;
                EXPECT_NEAR(got_w[t * KTOP + k], exp_w, 1e-4f);
            }
        }

        // Verify MXFP4 W1 + W2 + Norm using uniform known E2M1 nibble 0x2 (= +1.0) and E8M0 scale 127 (= 1.0) on active experts
        std::vector<__nv_bfloat16> h_lin(T * L, to_bf16(0.01f));
        std::vector<__nv_bfloat16> h_lnw(L, to_bf16(1.0f));
        uint8_t *d_w1 = nullptr, *d_s1 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
        __nv_bfloat16 *d_lin = nullptr, *d_mid = nullptr, *d_lout = nullptr, *d_lnw = nullptr;
        float* d_acc = nullptr;
        // Allocate minimal expert tensors for all 512 experts? No: only experts <= max(got_ids) are read,
        // allocate full 512E (or remap got_ids to 0..9!) -> remapping topk_ids to 0..9 uses just 31 MiB!
        constexpr int SMALL_E = 10;
        std::vector<int32_t> small_ids(T * KTOP);
        for (int t = 0; t < T; ++t) for (int k = 0; k < KTOP; ++k) small_ids[t * KTOP + k] = k;
        CUDA_CHECK(cudaMemcpy(d_tid, small_ids.data(), small_ids.size() * 4, cudaMemcpyHostToDevice));

        size_t w1_bytes = (size_t)SMALL_E * I * (L / 2);
        size_t s1_bytes = (size_t)SMALL_E * I * (L / 32);
        size_t w2_bytes = (size_t)SMALL_E * L * (I / 2);
        size_t s2_bytes = (size_t)SMALL_E * L * (I / 32);
        CUDA_CHECK(cudaMalloc(&d_w1, w1_bytes));
        CUDA_CHECK(cudaMalloc(&d_s1, s1_bytes));
        CUDA_CHECK(cudaMalloc(&d_w2, w2_bytes));
        CUDA_CHECK(cudaMalloc(&d_s2, s2_bytes));
        CUDA_CHECK(cudaMalloc(&d_lin, T * L * 2));
        CUDA_CHECK(cudaMalloc(&d_mid, T * KTOP * I * 2));
        CUDA_CHECK(cudaMalloc(&d_lout, T * L * 2));
        CUDA_CHECK(cudaMalloc(&d_lnw, L * 2));
        CUDA_CHECK(cudaMalloc(&d_acc, T * L * 4));

        // 0x22 = two nibbles of 0x2 (+1.0 in FP4 E2M1); E8M0 127 = 2^(127-127) = 1.0
        CUDA_CHECK(cudaMemset(d_w1, 0x22, w1_bytes));
        CUDA_CHECK(cudaMemset(d_s1, 127, s1_bytes));
        CUDA_CHECK(cudaMemset(d_w2, 0x22, w2_bytes));
        CUDA_CHECK(cudaMemset(d_s2, 127, s2_bytes));
        CUDA_CHECK(cudaMemcpy(d_lin, h_lin.data(), T * L * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lnw, h_lnw.data(), L * 2, cudaMemcpyHostToDevice));

        nemochonk_moe_mxfp4_w1_launch(d_lin, d_w1, d_s1, d_tid, d_mid, T, st);
        nemochonk_moe_mxfp4_w2_norm_launch(d_mid, d_w2, d_s2, d_tid, d_tw, d_lnw, d_acc, d_lout, T, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> got_mid(T * KTOP * I), got_lout(T * L);
        CUDA_CHECK(cudaMemcpy(got_mid.data(), d_mid, got_mid.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_lout.data(), d_lout, got_lout.size() * 2, cudaMemcpyDeviceToHost));

        // Each W1 dot = 768 * 0.01 * 1.0 = 7.68 -> clamped_relu2(7.68) = (16 * tanh(7.68/16))^2
        float x1 = from_bf16(to_bf16(0.01f)) * L;
        float c1 = 16.0f * tanhf(x1 / 16.0f);
        float exp_mid = c1 * c1;
        EXPECT_NEAR(from_bf16(got_mid[0]), exp_mid, 1.0f);
        // After RMSNorm of constant positive vector with weight=1.0 -> every element is 1.0!
        for (int c = 0; c < L; ++c) {
            EXPECT_NEAR(from_bf16(got_lout[c]), 1.0f, 2e-2f);
        }

        // Verify Grouped MXFP4 MoE matches direct W1+W2 on BOTH decode (allow_host_sync=false, T=4)
        // AND prefill batch-dequant+cuBLAS (allow_host_sync=true, T=20) with non-trivial random-ish inputs & weights!
        {
            constexpr int TG = 20;
            std::vector<__nv_bfloat16> h_gx(TG * L);
            for (int i = 0; i < TG * L; ++i) h_gx[i] = to_bf16(0.08f + det(i + 17, 0.15f));
            std::vector<int32_t> h_gids(TG * KTOP);
            std::vector<float> h_gw(TG * KTOP);
            for (int t = 0; t < TG; ++t) {
                for (int k = 0; k < KTOP; ++k) {
                    h_gids[t * KTOP + k] = (t + k) % SMALL_E; // heavy sharing across experts 0..9!
                    h_gw[t * KTOP + k] = 0.2f + 0.03f * k;
                }
            }
            // Fill w1/w2 with varied non-periodic packed nibbles so neurons fire strongly and dequant nibble order is exercised!
            std::vector<uint8_t> h_w1(w1_bytes), h_w2(w2_bytes);
            auto mix_nib = [](size_t v) -> uint8_t {
                v ^= v >> 13; v *= 0x5bd1e995ULL; v ^= v >> 15;
                return static_cast<uint8_t>(v & 0x0Fu);
            };
            for (size_t i = 0; i < w1_bytes; ++i) h_w1[i] = mix_nib(i * 2 + 1) | (mix_nib(i * 2 + 2) << 4);
            for (size_t i = 0; i < w2_bytes; ++i) h_w2[i] = mix_nib(i * 2 + 100001) | (mix_nib(i * 2 + 100002) << 4);
            CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));

            __nv_bfloat16 *d_gx = nullptr, *d_gmid = nullptr, *d_gref = nullptr, *d_gdec = nullptr, *d_gpre = nullptr, *d_gdeq = nullptr;
            int32_t* d_gid = nullptr;
            float *d_gwf = nullptr, *d_gacc = nullptr;
            NemoChonkMoeScratch sc{};
            CUDA_CHECK(cudaMalloc(&d_gx, TG * L * 2));
            CUDA_CHECK(cudaMalloc(&d_gmid, TG * KTOP * I * 2));
            CUDA_CHECK(cudaMalloc(&d_gref, TG * L * 2));
            CUDA_CHECK(cudaMalloc(&d_gdec, TG * L * 2));
            CUDA_CHECK(cudaMalloc(&d_gpre, TG * L * 2));
            constexpr size_t DEQ_ELEMS = 4ULL * I * L; // 4 experts per batch
            CUDA_CHECK(cudaMalloc(&d_gdeq, DEQ_ELEMS * 2));
            CUDA_CHECK(cudaMalloc(&d_gid, TG * KTOP * 4));
            CUDA_CHECK(cudaMalloc(&d_gwf, TG * KTOP * 4));
            CUDA_CHECK(cudaMalloc(&d_gacc, TG * L * 4));
            CUDA_CHECK(cudaMalloc(&sc.expert_counts, E * 4));
            CUDA_CHECK(cudaMalloc(&sc.expert_offsets, (E + 1) * 4));
            CUDA_CHECK(cudaMalloc(&sc.expert_write_pos, E * 4));
            CUDA_CHECK(cudaMalloc(&sc.active_experts, E * 4));
            CUDA_CHECK(cudaMalloc(&sc.num_active, 4));
            CUDA_CHECK(cudaMalloc(&sc.sorted_tk, TG * KTOP * 4));
            CUDA_CHECK(cudaMalloc(&sc.sorted_t, TG * KTOP * 4));
            CUDA_CHECK(cudaMalloc(&sc.inv_perm, TG * KTOP * 4));
            CUDA_CHECK(cudaMalloc(&sc.grouped_in, TG * KTOP * L * 2));
            CUDA_CHECK(cudaMalloc(&sc.grouped_out, TG * KTOP * L * 2));
            CUDA_CHECK(cudaMalloc(&sc.d_A_ptrs, E * 2 * sizeof(void*)));
            CUDA_CHECK(cudaMalloc(&sc.d_B_ptrs, E * 2 * sizeof(void*)));
            CUDA_CHECK(cudaMalloc(&sc.d_C_ptrs, E * 2 * sizeof(void*)));
            CUDA_CHECK(cudaMallocHost(&sc.h_expert_offsets, (E + 1) * 4));
            CUDA_CHECK(cudaMallocHost(&sc.h_active_experts, E * 4));
            CUDA_CHECK(cudaMallocHost(&sc.h_A_ptrs, E * 2 * sizeof(void*)));
            CUDA_CHECK(cudaMallocHost(&sc.h_B_ptrs, E * 2 * sizeof(void*)));
            CUDA_CHECK(cudaMallocHost(&sc.h_C_ptrs, E * 2 * sizeof(void*)));

            CUDA_CHECK(cudaMemcpy(d_gx, h_gx.data(), TG * L * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gid, h_gids.data(), TG * KTOP * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gwf, h_gw.data(), TG * KTOP * 4, cudaMemcpyHostToDevice));

            // 1) Direct unfused reference
            nemochonk_moe_mxfp4_w1_launch(d_gx, d_w1, d_s1, d_gid, d_gmid, TG, st);
            nemochonk_moe_mxfp4_w2_norm_launch(d_gmid, d_w2, d_s2, d_gid, d_gwf, d_lnw, d_gacc, d_gref, TG, st);
            // 2) Zero-sync grouped decode (allow_host_sync = false)
            nemochonk_moe_mxfp4_grouped_launch(ctx.cublas, d_gx, d_w1, d_s1, d_w2, d_s2, d_gid, d_gwf, d_lnw,
                                               d_gmid, d_gacc, d_gdeq, DEQ_ELEMS, sc, d_gdec, TG, false, st);
            // 3) Batch-dequant + cuBLAS TC grouped prefill (allow_host_sync = true)
            nemochonk_moe_mxfp4_grouped_launch(ctx.cublas, d_gx, d_w1, d_s1, d_w2, d_s2, d_gid, d_gwf, d_lnw,
                                               d_gmid, d_gacc, d_gdeq, DEQ_ELEMS, sc, d_gpre, TG, true, st);
            // 4) Zero-sync T=1 grouped decode -> must be BIT-EXACT vs token 0 of T=TG grouped decode!
            __nv_bfloat16* d_gdec1 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_gdec1, L * 2));
            nemochonk_moe_mxfp4_grouped_launch(ctx.cublas, d_gx, d_w1, d_s1, d_w2, d_s2, d_gid, d_gwf, d_lnw,
                                               d_gmid, d_gacc, d_gdeq, DEQ_ELEMS, sc, d_gdec1, 1, false, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> o_ref(TG * L), o_dec(TG * L), o_pre(TG * L), o_dec1(L);
            CUDA_CHECK(cudaMemcpy(o_ref.data(), d_gref, TG * L * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_dec.data(), d_gdec, TG * L * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_pre.data(), d_gpre, TG * L * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_dec1.data(), d_gdec1, L * 2, cudaMemcpyDeviceToHost));
            cudaFree(d_gdec1);

            float max_dec_err = 0.0f, max_pre_err = 0.0f, max_t1_err = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i) {
                max_dec_err = std::max(max_dec_err, fabsf(from_bf16(o_dec[i]) - from_bf16(o_ref[i])));
                max_pre_err = std::max(max_pre_err, fabsf(from_bf16(o_pre[i]) - from_bf16(o_ref[i])));
            }
            for (int c = 0; c < L; ++c) {
                max_t1_err = std::max(max_t1_err, fabsf(from_bf16(o_dec1[c]) - from_bf16(o_dec[c])));
            }
            EXPECT_LT(max_dec_err, 2e-2f) << "Grouped MXFP4 MoE decode mismatch vs unfused!";
            EXPECT_EQ(max_t1_err, 0.0f) << "Grouped MXFP4 MoE T=1 vs T=TG batch-invariance mismatch!";
            EXPECT_LT(max_pre_err, 4e-2f) << "Grouped MXFP4 MoE prefill TC mismatch vs unfused!";

            cudaFreeHost(sc.h_expert_offsets); cudaFreeHost(sc.h_active_experts);
            cudaFreeHost(sc.h_A_ptrs); cudaFreeHost(sc.h_B_ptrs); cudaFreeHost(sc.h_C_ptrs);
            cudaFree(sc.d_A_ptrs); cudaFree(sc.d_B_ptrs); cudaFree(sc.d_C_ptrs);
            cudaFree(sc.expert_counts); cudaFree(sc.expert_offsets); cudaFree(sc.expert_write_pos);
            cudaFree(sc.active_experts); cudaFree(sc.num_active); cudaFree(sc.sorted_tk); cudaFree(sc.sorted_t); cudaFree(sc.inv_perm);
            cudaFree(sc.grouped_in); cudaFree(sc.grouped_out);
            cudaFree(d_gx); cudaFree(d_gmid); cudaFree(d_gref); cudaFree(d_gdec); cudaFree(d_gpre);
            cudaFree(d_gdeq); cudaFree(d_gid); cudaFree(d_gwf); cudaFree(d_gacc);
        }

        cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_w2); cudaFree(d_s2);
        cudaFree(d_lin); cudaFree(d_mid); cudaFree(d_lout); cudaFree(d_lnw); cudaFree(d_acc);
        cudaFree(d_rl); cudaFree(d_rb); cudaFree(d_tid); cudaFree(d_tw);
    }

    ctx.destroy();
}

TEST(Qwen4KernelTest, BlackwellFp4MoeDecodeAndGroupedPrefillMatchesReference) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    cudaStream_t st = ctx.stream;

    auto prng_u = [](uint32_t s) -> uint32_t {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return s;
    };

    constexpr int SMALL_E = 16;
    constexpr int H = Qwen4Config::HIDDEN_SIZE;  // 2048
    constexpr int INTER = Qwen4Config::MOE_INTER; // 512
    constexpr int TOPK = Qwen4Config::TOP_K;      // 8
    constexpr int W13_N = SMALL_E * 2 * INTER;    // 16 * 1024
    constexpr int W2_N  = SMALL_E * H;            // 16 * 2048

    const size_t w13_u8_bytes = (size_t)W13_N * (H / 2);
    const size_t w13_sc_bytes = (size_t)W13_N * (H / 16);
    const size_t w2_u8_bytes  = (size_t)W2_N * (INTER / 2);
    const size_t w2_sc_bytes  = (size_t)W2_N * (INTER / 16);

    std::vector<uint8_t> h_w13_raw_u8(w13_u8_bytes), h_w13_raw_sc(w13_sc_bytes), h_w13_raw_sc_sub(w13_sc_bytes);
    std::vector<uint8_t> h_w2_raw_u8(w2_u8_bytes),   h_w2_raw_sc(w2_sc_bytes),   h_w2_raw_sc_sub(w2_sc_bytes);
    for (size_t i = 0; i < w13_u8_bytes; ++i) h_w13_raw_u8[i] = (uint8_t)(prng_u((uint32_t)i + 13u) & 0xFFu);
    for (size_t i = 0; i < w13_sc_bytes; ++i) {
        h_w13_raw_sc[i] = (uint8_t)(0x24u + (prng_u((uint32_t)i + 107u) % 0x28u));
        h_w13_raw_sc_sub[i] = ((i % 7u) == 0u) ? (uint8_t)(prng_u((uint32_t)i + 19u) & 7u) : h_w13_raw_sc[i];
    }
    for (size_t i = 0; i < w2_u8_bytes; ++i)  h_w2_raw_u8[i]  = (uint8_t)(prng_u((uint32_t)i + 313u) & 0xFFu);
    for (size_t i = 0; i < w2_sc_bytes; ++i) {
        h_w2_raw_sc[i] = (uint8_t)(0x24u + (prng_u((uint32_t)i + 509u) % 0x28u));
        h_w2_raw_sc_sub[i] = ((i % 5u) == 0u) ? (uint8_t)(prng_u((uint32_t)i + 29u) & 7u) : h_w2_raw_sc[i];
    }

    // w13_scale2 is [NUM_EXPERTS, 2] (gate, up per expert); w2_scale2 is [NUM_EXPERTS].
    std::vector<float> h_w13_s2((size_t)Qwen4Config::NUM_EXPERTS * 2, 0.015f);
    std::vector<float> h_w2_s2(Qwen4Config::NUM_EXPERTS, 0.018f);
    for (int e = 0; e < SMALL_E; ++e) {
        h_w13_s2[(size_t)e * 2 + 0] = 0.012f + 0.001f * (float)(e & 7);
        h_w13_s2[(size_t)e * 2 + 1] = 0.013f + 0.001f * (float)((e + 1) & 7);
        h_w2_s2[e]  = 0.014f + 0.001f * (float)((e + 3) & 7);
    }

    uint8_t *d_w13_raw = nullptr, *d_w13_l1 = nullptr, *d_w13_l2 = nullptr;
    uint8_t *d_w13_sc_raw = nullptr, *d_w13_sc = nullptr, *d_w13_sc_sub = nullptr;
    uint8_t *d_w2_raw  = nullptr, *d_w2_l1  = nullptr, *d_w2_l2  = nullptr;
    uint8_t *d_w2_sc_raw  = nullptr, *d_w2_sc  = nullptr, *d_w2_sc_sub  = nullptr;
    float *d_w13_s2 = nullptr, *d_w2_s2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w13_raw, w13_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_l1, w13_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_l2, w13_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_sc_raw, w13_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_sc, w13_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_sc_sub, w13_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_raw, w2_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_l1, w2_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_l2, w2_u8_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_sc_raw, w2_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_sc, w2_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2_sc_sub, w2_sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_w13_s2, (size_t)Qwen4Config::NUM_EXPERTS * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w2_s2, Qwen4Config::NUM_EXPERTS * sizeof(float)));

    CUDA_CHECK(cudaMemcpyAsync(d_w13_raw, h_w13_raw_u8.data(), w13_u8_bytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w13_sc_raw, h_w13_raw_sc.data(), w13_sc_bytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w2_raw, h_w2_raw_u8.data(), w2_u8_bytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w2_sc_raw, h_w2_raw_sc.data(), w2_sc_bytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w13_s2, h_w13_s2.data(), (size_t)Qwen4Config::NUM_EXPERTS * 2 * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w2_s2, h_w2_s2.data(), Qwen4Config::NUM_EXPERTS * sizeof(float), cudaMemcpyHostToDevice, st));

    // Pack into BOTH Layout-1 (sm_80 W4A16) and Layout-2 (m16n8k64), sharing w_scale!
    qwen4_pack_nvfp4_u8_mma_launch(d_w13_raw, d_w13_l1, W13_N, H, st);
    muse_pack_nvfp4_u8_m16n8k64_launch(d_w13_raw, d_w13_l2, W13_N, H, st);
    qwen4_pack_nvfp4_scale_mma_launch(d_w13_sc_raw, d_w13_sc, W13_N, H, st, nullptr);

    qwen4_pack_nvfp4_u8_mma_launch(d_w2_raw, d_w2_l1, W2_N, INTER, st);
    muse_pack_nvfp4_u8_m16n8k64_launch(d_w2_raw, d_w2_l2, W2_N, INTER, st);
    qwen4_pack_nvfp4_scale_mma_launch(d_w2_sc_raw, d_w2_sc, W2_N, INTER, st, nullptr);

    // Also pack subnormal-containing scales (covers Qwen4's 2/40 layers with all_normal_scales=false).
    CUDA_CHECK(cudaMemcpyAsync(d_w13_sc_raw, h_w13_raw_sc_sub.data(), w13_sc_bytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w2_sc_raw, h_w2_raw_sc_sub.data(), w2_sc_bytes, cudaMemcpyHostToDevice, st));
    qwen4_pack_nvfp4_scale_mma_launch(d_w13_sc_raw, d_w13_sc_sub, W13_N, H, st, nullptr);
    qwen4_pack_nvfp4_scale_mma_launch(d_w2_sc_raw, d_w2_sc_sub, W2_N, INTER, st, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st));

    constexpr int MAX_T = 160;
    constexpr int MAX_PAIRS = MAX_T * TOPK;
    std::vector<__nv_bfloat16> h_x((size_t)MAX_T * H);
    for (size_t i = 0; i < h_x.size(); ++i) {
        float v = ((float)(prng_u((uint32_t)i + 777u) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        h_x[i] = __float2bfloat16(v);
    }
    std::vector<int32_t> h_topk_ids(MAX_PAIRS);
    std::vector<float> h_topk_w(MAX_PAIRS);
    for (int t = 0; t < MAX_T; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            h_topk_ids[t * TOPK + k] = (t * 3 + k) % SMALL_E;
            float w = 0.1f + 0.05f * (float)k;
            h_topk_w[t * TOPK + k] = w;
            wsum += w;
        }
        for (int k = 0; k < TOPK; ++k) h_topk_w[t * TOPK + k] /= wsum;
    }

    __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_out_ref = nullptr, *d_out_bw = nullptr, *d_out_sorted = nullptr;
    __nv_bfloat16 *d_sh_down = nullptr, *d_w_sh_gate = nullptr;
    float *d_partial = nullptr, *d_topk_w = nullptr, *d_w_sorted = nullptr;
    int32_t *d_topk_ids = nullptr, *d_grp = nullptr, *d_cur = nullptr, *d_num_tiles = nullptr;
    int32_t *d_tok_idx = nullptr, *d_src2dst = nullptr;
    int4* d_tile_meta = nullptr;
    uint2 *d_x_mma = nullptr, *d_mid_mma = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_mid, (size_t)MAX_PAIRS * INTER * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_bw, (size_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_sorted, (size_t)MAX_PAIRS * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_down, (size_t)MAX_T * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_sh_gate, (size_t)H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)MAX_PAIRS * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_w, (size_t)MAX_PAIRS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_sorted, (size_t)MAX_PAIRS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, (size_t)MAX_PAIRS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp, (size_t)1024 * 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cur, (size_t)Qwen4Config::NUM_EXPERTS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_idx, (size_t)MAX_PAIRS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_src2dst, (size_t)MAX_PAIRS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_meta, (size_t)(MAX_PAIRS + Qwen4Config::NUM_EXPERTS) * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_x_mma, (size_t)MAX_T * 512 * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_mid_mma, (size_t)MAX_PAIRS * 128 * sizeof(uint2)));

    std::vector<__nv_bfloat16> h_sh_down((size_t)MAX_T * H), h_w_sh_gate(H);
    for (size_t i = 0; i < h_sh_down.size(); ++i) h_sh_down[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 911u) & 0xFFu) / 128.0f - 1.0f) * 0.4f);
    for (size_t i = 0; i < h_w_sh_gate.size(); ++i) h_w_sh_gate[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 1231u) & 0xFFu) / 128.0f - 1.0f) * 0.2f);

    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_topk_w.data(), h_topk_w.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sh_down, h_sh_down.data(), h_sh_down.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w_sh_gate, h_w_sh_gate.data(), h_w_sh_gate.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    auto cosine_check = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double fa = __bfloat162float(a[i]);
            double fb = __bfloat162float(b[i]);
            EXPECT_FALSE(std::isnan(fa));
            EXPECT_FALSE(std::isinf(fa));
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        return dot / (std::sqrt(na * nb) + 1e-12);
    };

    auto rel_l2_check = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        double diff = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double fa = __bfloat162float(a[i]);
            double fb = __bfloat162float(b[i]);
            double d = fa - fb;
            diff += d * d;
            nb += fb * fb;
        }
        return std::sqrt(diff / (nb + 1e-12));
    };

    // 1) Layout-2 (m16n8k64) W4A16 Tensor Core HMMA decode works on ALL sm_80+ GPUs!
    //    Verify both ALL_NORMAL_SCALES=true and ALL_NORMAL_SCALES=false (subnormals) match Layout-1
    //    W4A16 to near-exact precision AND preserve bit-exact T=1 vs T=8 row-0 parity.
    for (bool normal_only : {true, false}) {
        const uint8_t* w13_sc = normal_only ? d_w13_sc : d_w13_sc_sub;
        const uint8_t* w2_sc  = normal_only ? d_w2_sc  : d_w2_sc_sub;
        std::vector<uint16_t> l2_t1_bits(H), l2_t8_row0_bits(H);
        for (int T : {1, 8}) {
            qwen4_moe_nvfp4_decode_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l1, w13_sc, d_w13_s2, d_w2_l1, w2_sc, d_w2_s2,
                d_mid, d_partial, d_grp, d_out_ref, T, st,
                /*already_grouped=*/false, /*all_normal_scales=*/normal_only, /*m16n8k64_layout=*/false);
            qwen4_moe_nvfp4_decode_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l2, w13_sc, d_w13_s2, d_w2_l2, w2_sc, d_w2_s2,
                d_mid, d_partial, d_grp, d_out_bw, T, st,
                /*already_grouped=*/false, /*all_normal_scales=*/normal_only, /*m16n8k64_layout=*/true);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> ref((size_t)T * H), got((size_t)T * H);
            CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got.data(), d_out_bw, got.size() * 2, cudaMemcpyDeviceToHost));
            EXPECT_GT(cosine_check(got, ref), 0.99999)
                << "Layout-2 W4A16 Qwen4 MoE decode cosine mismatch for T=" << T << " normal=" << normal_only;
            EXPECT_LT(rel_l2_check(got, ref), 1e-3)
                << "Layout-2 W4A16 Qwen4 MoE decode rel_l2 mismatch for T=" << T << " normal=" << normal_only;

            if (T == 1) std::memcpy(l2_t1_bits.data(), got.data(), H * 2);
            if (T == 8) std::memcpy(l2_t8_row0_bits.data(), got.data(), H * 2);
        }
        EXPECT_EQ(l2_t1_bits, l2_t8_row0_bits)
            << "Layout-2 W4A16 Qwen4 MoE T=1 vs T=8 row-0 must be bit-exact (normal=" << normal_only << ")!";
    }

    // 1b) CUDA-graph capture & replay bit-exactness for Layout-2 W4A16 T=8 decode (all sm_80+ GPUs)
    {
        constexpr int TD = 8;
        std::vector<uint16_t> eager_bits((size_t)TD * H), graph_bits((size_t)TD * H);
        qwen4_moe_nvfp4_decode_launch(
            d_x, d_topk_ids, d_topk_w,
            d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
            d_mid, d_partial, d_grp, d_out_bw, TD, st, false, true, true);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(eager_bits.data(), d_out_bw, eager_bits.size() * 2, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemsetAsync(d_out_bw, 0, eager_bits.size() * 2, st));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        qwen4_moe_nvfp4_decode_launch(
            d_x, d_topk_ids, d_topk_w,
            d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
            d_mid, d_partial, d_grp, d_out_bw, TD, st, false, true, true);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(graph_bits.data(), d_out_bw, graph_bits.size() * 2, cudaMemcpyDeviceToHost));
        EXPECT_EQ(graph_bits, eager_bits) << "Layout-2 W4A16 Qwen4 MoE T=8 decode CUDA graph replay mismatch!";
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    if (blackwell_fp4_compiled_for_device()) {
        // 2) Grouped prefill / batched verify T ∈ {16, 32 (fused shared), 160 (BM=16)} vs sm_80 W4A16 reference!
        for (int T : {16, 32, 160}) {
            const bool fuse_sh = (T == 32);
            qwen4_moe_nvfp4_prefill_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l1, d_w13_sc, d_w13_s2, d_w2_l1, d_w2_sc, d_w2_s2,
                d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
                d_x_mma, d_mid_mma, d_out_sorted, d_out_ref, T, st,
                /*all_normal_scales=*/true,
                fuse_sh ? d_sh_down : nullptr, fuse_sh ? d_w_sh_gate : nullptr,
                /*m16n8k64_layout=*/false);
            qwen4_moe_nvfp4_prefill_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
                d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
                d_x_mma, d_mid_mma, d_out_sorted, d_out_bw, T, st,
                /*all_normal_scales=*/true,
                fuse_sh ? d_sh_down : nullptr, fuse_sh ? d_w_sh_gate : nullptr,
                /*m16n8k64_layout=*/true);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> ref((size_t)T * H), got((size_t)T * H);
            CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got.data(), d_out_bw, got.size() * 2, cudaMemcpyDeviceToHost));
            EXPECT_GT(cosine_check(got, ref), 0.975)
                << "Blackwell Qwen4 MoE prefill mismatch for T=" << T << " fuse_sh=" << fuse_sh;
        }

        // 3) CUDA-graph capture & replay bit-exactness for T=32 batched verify!
        {
            constexpr int TG = 32;
            std::vector<uint16_t> eager_bits((size_t)TG * H), graph_bits((size_t)TG * H);
            qwen4_moe_nvfp4_prefill_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
                d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
                d_x_mma, d_mid_mma, d_out_sorted, d_out_bw, TG, st,
                true, d_sh_down, d_w_sh_gate, true);
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(eager_bits.data(), d_out_bw, eager_bits.size() * 2, cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaMemsetAsync(d_out_bw, 0, eager_bits.size() * 2, st));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            qwen4_moe_nvfp4_prefill_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
                d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
                d_x_mma, d_mid_mma, d_out_sorted, d_out_bw, TG, st,
                true, d_sh_down, d_w_sh_gate, true);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(graph_bits.data(), d_out_bw, graph_bits.size() * 2, cudaMemcpyDeviceToHost));
            EXPECT_EQ(graph_bits, eager_bits) << "Blackwell Qwen4 MoE batched verify CUDA graph replay mismatch!";
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
    } else {
        // Non-Blackwell GPUs: Layout-2 prefill (sm_120a W4A4) must fail cleanly (no UB) while W4A16 runs cleanly.
        EXPECT_THROW(
            qwen4_moe_nvfp4_prefill_launch(
                d_x, d_topk_ids, d_topk_w,
                d_w13_l2, d_w13_sc, d_w13_s2, d_w2_l2, d_w2_sc, d_w2_s2,
                d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
                d_x_mma, d_mid_mma, d_out_sorted, d_out_bw, 32, st, true, d_sh_down, d_w_sh_gate, true),
            std::runtime_error);
        qwen4_moe_nvfp4_prefill_launch(
            d_x, d_topk_ids, d_topk_w,
            d_w13_l1, d_w13_sc, d_w13_s2, d_w2_l1, d_w2_sc, d_w2_s2,
            d_cur, d_tile_meta, d_num_tiles, d_tok_idx, d_src2dst, d_w_sorted,
            d_x_mma, d_mid_mma, d_out_sorted, d_out_ref, 32, st, true, d_sh_down, d_w_sh_gate, false);
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    cudaFree(d_w13_raw); cudaFree(d_w13_l1); cudaFree(d_w13_l2);
    cudaFree(d_w13_sc_raw); cudaFree(d_w13_sc); cudaFree(d_w13_sc_sub);
    cudaFree(d_w2_raw); cudaFree(d_w2_l1); cudaFree(d_w2_l2);
    cudaFree(d_w2_sc_raw); cudaFree(d_w2_sc); cudaFree(d_w2_sc_sub);
    cudaFree(d_w13_s2); cudaFree(d_w2_s2);
    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_out_ref); cudaFree(d_out_bw); cudaFree(d_out_sorted);
    cudaFree(d_sh_down); cudaFree(d_w_sh_gate);
    cudaFree(d_partial); cudaFree(d_topk_w); cudaFree(d_w_sorted);
    cudaFree(d_topk_ids); cudaFree(d_grp); cudaFree(d_cur); cudaFree(d_num_tiles);
    cudaFree(d_tok_idx); cudaFree(d_src2dst); cudaFree(d_tile_meta);
    cudaFree(d_x_mma); cudaFree(d_mid_mma);
    ctx.destroy();
}

TEST(BlackwellPhase3Test, PdlAndPersistentL2CachePinningLosslessAndGraphSafe) {
    std::string skip_reason;
    if (!has_supported_gpu(&skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }

    CudaContext ctx;
    ctx.init();
    muse_nvfp4_ensure_scratch();
    bf16_gemm_ensure_scratch();
    cudaStream_t st = ctx.stream;

    auto prng_u = [](uint32_t s) -> uint32_t {
        s ^= s >> 16; s *= 0x7feb352du;
        s ^= s >> 15; s *= 0x846ca68bu;
        s ^= s >> 16;
        return s;
    };

    // 1) Persistent L2 cache pinning is opt-in by default (AMPEREGEN_L2_PIN=on to enable).
    constexpr size_t PIN_BYTES = 4ULL * 1024 * 1024;
    void* d_pin_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pin_buf, PIN_BYTES));
    if (!l2_pin_env_enabled()) {
        L2PinState def_st = configure_l2_persisting_cache(0, false);
        EXPECT_FALSE(def_st.supported);
        EXPECT_FALSE(pin_l2_window(st, d_pin_buf, PIN_BYTES, 1.0f, nullptr));
    }
    // Explicit opt-in (force_enable=true) must succeed on >=48 MiB L2 and no-op cleanly on <48 MiB L2.
    L2PinState l2_st = configure_l2_persisting_cache(0, false, /*force_enable=*/true);
    bool pinned = pin_l2_window(st, d_pin_buf, PIN_BYTES, 1.0f, nullptr, /*force_enable=*/true);
    if (l2_st.supported) {
        EXPECT_TRUE(pinned);
        EXPECT_GT(l2_st.reserved_persist_bytes, 0ULL);
    } else {
        EXPECT_FALSE(pinned);
    }

    // 2) Sequential PDL decode chain: RMSNorm -> BF16 TC GEMM -> SwiGLU -> BF16 TC GEMM
    //    Verify bit-exact parity between eager and CUDA-graph capture+replay (with L2 window pinned!).
    constexpr int T = 8;
    constexpr int H = 512;
    constexpr int INTER = 256;
    std::vector<__nv_bfloat16> h_x((size_t)T * H), h_nw(H), h_wgu((size_t)2 * INTER * H), h_wd((size_t)H * INTER);
    for (size_t i = 0; i < h_x.size(); ++i)   h_x[i]   = __float2bfloat16(((float)(prng_u((uint32_t)i + 3u) & 0xFFFFu) / 32768.0f - 1.0f) * 1.2f);
    for (size_t i = 0; i < h_nw.size(); ++i)  h_nw[i]  = __float2bfloat16(((float)(prng_u((uint32_t)i + 97u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f);
    for (size_t i = 0; i < h_wgu.size(); ++i) h_wgu[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 211u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.3f);
    for (size_t i = 0; i < h_wd.size(); ++i)  h_wd[i]  = __float2bfloat16(((float)(prng_u((uint32_t)i + 409u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.3f);

    __nv_bfloat16 *d_x = nullptr, *d_nw = nullptr, *d_norm = nullptr;
    __nv_bfloat16 *d_wgu = nullptr, *d_gu = nullptr, *d_mid = nullptr, *d_wd = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wgu, h_wgu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gu, (size_t)T * 2 * INTER * 2));
    CUDA_CHECK(cudaMalloc(&d_mid, (size_t)T * INTER * 2));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)T * H * 2));

    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wgu, h_wgu.data(), h_wgu.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    auto run_chain = [&]() {
        launch_muse_rmsnorm(d_x, d_nw, d_norm, T, H, 1e-6f, true, st);
        bf16_tc_gemm_tn_launch(d_norm, d_wgu, d_gu, nullptr, T, 2 * INTER, H, st, false, 0.0f, 1, 0);
        launch_silu_mul(d_gu, d_mid, T, INTER, st);
        bf16_tc_gemm_tn_launch(d_mid, d_wd, d_out, nullptr, T, H, INTER, st, false, 0.0f, 1, 0);
    };

    run_chain();
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<uint16_t> eager_bits((size_t)T * H), graph_bits((size_t)T * H);
    CUDA_CHECK(cudaMemcpy(eager_bits.data(), d_out, eager_bits.size() * 2, cudaMemcpyDeviceToHost));

    // Verify finite non-trivial output
    double norm_sq = 0.0;
    for (uint16_t bits : eager_bits) {
        __nv_bfloat16 b;
        std::memcpy(&b, &bits, 2);
        float f = __bfloat162float(b);
        ASSERT_FALSE(std::isnan(f));
        ASSERT_FALSE(std::isinf(f));
        norm_sq += (double)f * (double)f;
    }
    EXPECT_GT(norm_sq, 1.0);

    // Capture & replay inside CUDA Graph (verifying PDL cudaLaunchKernelEx + pin_l2_window capture safety!)
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, eager_bits.size() * 2, st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    // Calling pin_l2_window inside capture must safely no-op (returning false without error).
    EXPECT_FALSE(pin_l2_window(st, d_pin_buf, PIN_BYTES, 1.0f, nullptr, /*force_enable=*/true));
    run_chain();
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(graph_bits.data(), d_out, graph_bits.size() * 2, cudaMemcpyDeviceToHost));
    EXPECT_EQ(graph_bits, eager_bits) << "PDL sequential chain CUDA graph replay must be bit-exact!";

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    // 3) Qwen4 HC PDL back-to-back chain (inject_add_rmsnorm -> down_inj_tc -> up_mix_tc)
    //    Replayed 40x inside CUDA graphs for T=1 and T=8: verifies zero PDL memory-ordering races
    //    and bit-exact T=1 vs T=8 row-0 parity!
    {
        constexpr int QH = Qwen4Config::HIDDEN_SIZE;      // 2048
        constexpr int QHCH = Qwen4Config::HC_HIDDEN_SIZE; // 8192
        constexpr int QR = Qwen4Config::HC_LOWRANK;       // 256
        constexpr int QC = Qwen4Config::HC_COUNT;         // 4
        constexpr int QMAX_T = 8;

        std::vector<__nv_bfloat16> h_h0((size_t)QMAX_T * QHCH), h_sub((size_t)QMAX_T * QH);
        std::vector<__nv_bfloat16> h_inj0((size_t)QMAX_T * QC), h_qnw(QHCH);
        std::vector<__nv_bfloat16> h_wdinj((size_t)(QR + QC) * QHCH), h_wup((size_t)QHCH * QR);
        for (size_t i = 0; i < h_h0.size(); ++i)    h_h0[i]    = __float2bfloat16(((float)(prng_u((uint32_t)i + 17u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        for (size_t i = 0; i < h_sub.size(); ++i)   h_sub[i]   = __float2bfloat16(((float)(prng_u((uint32_t)i + 53u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        for (size_t i = 0; i < h_inj0.size(); ++i)  h_inj0[i]  = __float2bfloat16(((float)(prng_u((uint32_t)i + 71u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        for (size_t i = 0; i < h_qnw.size(); ++i)   h_qnw[i]   = __float2bfloat16(((float)(prng_u((uint32_t)i + 113u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.2f);
        for (size_t i = 0; i < h_wdinj.size(); ++i) h_wdinj[i] = __float2bfloat16(((float)(prng_u((uint32_t)i + 157u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f);
        for (size_t i = 0; i < h_wup.size(); ++i)   h_wup[i]   = __float2bfloat16(((float)(prng_u((uint32_t)i + 199u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f);

        __nv_bfloat16 *d_h = nullptr, *d_sub = nullptr, *d_inj = nullptr, *d_qnw = nullptr;
        __nv_bfloat16 *d_hnorm = nullptr, *d_wdinj = nullptr, *d_down = nullptr, *d_wup = nullptr, *d_mix = nullptr;
        float* d_skbuf = nullptr;
        int32_t* d_skcnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_h, h_h0.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_inj, h_inj0.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_qnw, h_qnw.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_hnorm, h_h0.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_wdinj, h_wdinj.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_down, (size_t)QMAX_T * QR * 2));
        CUDA_CHECK(cudaMalloc(&d_wup, h_wup.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_mix, (size_t)QMAX_T * QH * 2));
        CUDA_CHECK(cudaMalloc(&d_skbuf, 8ULL * 17 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_skcnt, 17ULL * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpyAsync(d_qnw, h_qnw.data(), h_qnw.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_wdinj, h_wdinj.data(), h_wdinj.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_wup, h_wup.data(), h_wup.size() * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(d_skcnt, 0, 17ULL * sizeof(int32_t), st));

        auto run_hc_graph = [&](int cur_t) -> std::vector<uint16_t> {
            CUDA_CHECK(cudaMemcpyAsync(d_h, h_h0.data(), (size_t)cur_t * QHCH * 2, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_sub, h_sub.data(), (size_t)cur_t * QH * 2, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_inj, h_inj0.data(), (size_t)cur_t * QC * 2, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            for (int iter = 0; iter < 40; ++iter) {
                qwen4_hc_inject_add_rmsnorm_launch(d_h, (iter == 0) ? d_sub : d_mix, d_inj, d_qnw, d_hnorm, cur_t, 1e-6f, st);
                qwen4_hc_down_inj_fused_launch(d_hnorm, d_wdinj, d_down, d_inj, d_skbuf, d_skcnt, cur_t, st);
                qwen4_hc_up_mix_fused_launch(d_down, d_wup, d_hnorm, d_mix, cur_t, st);
            }
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::vector<uint16_t> row0(QH);
            CUDA_CHECK(cudaMemcpy(row0.data(), d_mix, QH * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            CUDA_CHECK(cudaGraphDestroy(g));
            return row0;
        };

        std::vector<uint16_t> hc_t1_a = run_hc_graph(1);
        std::vector<uint16_t> hc_t1_b = run_hc_graph(1);
        std::vector<uint16_t> hc_t8   = run_hc_graph(8);
        EXPECT_EQ(hc_t1_a, hc_t1_b) << "40-step Qwen4 HC PDL graph must be deterministic across replays!";
        EXPECT_EQ(hc_t1_a, hc_t8)   << "40-step Qwen4 HC PDL graph T=1 vs T=8 row-0 must be bit-exact!";

        cudaFree(d_h); cudaFree(d_sub); cudaFree(d_inj); cudaFree(d_qnw);
        cudaFree(d_hnorm); cudaFree(d_wdinj); cudaFree(d_down); cudaFree(d_wup); cudaFree(d_mix);
        cudaFree(d_skbuf); cudaFree(d_skcnt);
    }

    reset_l2_window(st);
    if (!l2_pin_env_enabled()) {
        release_l2_persisting_cache();
    }

    cudaFree(d_x); cudaFree(d_nw); cudaFree(d_norm);
    cudaFree(d_wgu); cudaFree(d_gu); cudaFree(d_mid); cudaFree(d_wd); cudaFree(d_out);
    cudaFree(d_pin_buf);
    ctx.destroy();
}

} // namespace
} // namespace amperegen
