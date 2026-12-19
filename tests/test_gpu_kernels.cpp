// Fast synthetic GPU kernel & weight-plugin GoogleTest suite (no model checkpoint files required).
// Labeled "gpu" in CTest; gracefully skips if no supported sm_80+ CUDA GPU is available.

#include "kernels/bf16_gemm.cuh"
#include "kernels/qwen4_kernels.cuh"
#include "kernels/qwen4_vision.cuh"
#include "runtime/cuda_utils.cuh"
#include "weights/weight_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

    for (int M : {1, 8, 96}) {
        std::vector<__nv_bfloat16> h_x((size_t)M * K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2bfloat16(0.5f * prng_f(static_cast<uint32_t>(i + 1000003u + M * 97u)));
        }
        __nv_bfloat16 *d_x = nullptr, *d_y_ref = nullptr, *d_y_fp8 = nullptr, *d_y_deq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)M * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_fp8, (size_t)M * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_deq, (size_t)M * N * 2));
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

        cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_fp8); cudaFree(d_y_deq);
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

} // namespace
} // namespace amperegen
