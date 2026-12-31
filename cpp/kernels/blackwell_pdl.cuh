#pragma once
// Hopper/Blackwell (sm_90+) Programmatic Dependent Launch (PDL) helpers.
//
// PDL is 100% numerically lossless:
//   - Producer kernels emit `pdl_trigger_secondary()` (`griddepcontrol.launch_dependents`)
//     once their main compute is done / right before epilogue stores, allowing the hardware
//     scheduler to begin launching the next dependent kernel's CTAs onto idle SMs.
//   - Consumer kernels launched with `launch_kernel_pdl(...)`
//     (`cudaLaunchAttributeProgrammaticStreamSerialization`) execute independent prologue
//     work (index math, pointer setup, accumulator zeroing, L2 policy setup) in parallel with
//     the producer's tail waves, then emit `pdl_wait()` (`griddepcontrol.wait`) BEFORE any
//     read of memory written by the producer.
//   - On sm_80..sm_89 (Ampere/Ada) or when `AMPEREGEN_PDL=off`, device primitives compile to
//     zero instructions and `launch_kernel_pdl` falls through to a plain `<<<...>>>` launch.
#include "runtime/cuda_utils.cuh"
#include <cstdlib>
#include <cstring>

namespace amperegen {

// Returns true iff the active GPU supports sm_90+ PDL and AMPEREGEN_PDL is not disabled.
inline bool pdl_enabled() {
    static const bool enabled = []() -> bool {
        if (const char* env = std::getenv("AMPEREGEN_PDL")) {
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
                std::strcmp(env, "OFF") == 0 || std::strcmp(env, "false") == 0 ||
                std::strcmp(env, "FALSE") == 0) {
                return false;
            }
        }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return major >= 9;
#else
        return false;
#endif
    }();
    return enabled;
}

// Signal hardware scheduler on sm_90+ that the dependent kernel in this stream/graph may begin booting.
__device__ __forceinline__ void pdl_trigger_secondary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Block until the preceding producer grid has retired and its global memory stores are visible.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Launch a consumer kernel with cudaLaunchAttributeProgrammaticStreamSerialization on sm_90+
// (100% CUDA-graph capture compatible), or fall back to standard <<<grid, block>>> on sm_80..sm_89.
template <typename KernelFn, typename... Args>
inline void launch_kernel_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    Args... args
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
    if (pdl_enabled()) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = dynamic_smem_bytes;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
        return;
    }
#endif
    kernel<<<grid, block, dynamic_smem_bytes, stream>>>(args...);
}

} // namespace amperegen
