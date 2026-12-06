// Fast synthetic GPU kernel & weight-plugin GoogleTest suite (no model checkpoint files required).
// Labeled "gpu" in CTest; gracefully skips if no supported sm_80+ CUDA GPU is available.

#include "kernels/bf16_gemm.cuh"
#include "runtime/cuda_utils.cuh"
#include "weights/weight_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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

} // namespace
} // namespace amperegen
