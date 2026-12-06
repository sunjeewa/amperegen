cmake_minimum_required(VERSION 3.22)

option(AMPEREGEN_CPU_ONLY "Build only CPU libraries and unit tests (no CUDA required)" OFF)
option(AMPEREGEN_BUILD_TESTS "Build GoogleTest unit test suites" ON)
option(AMPEREGEN_PORTABLE "Build portable x86-64-v3 binaries instead of -march=native" OFF)

if(AMPEREGEN_CPU_ONLY)
    project(amperegen LANGUAGES CXX)
else()
    # Set default CUDA architectures BEFORE project(... LANGUAGES CUDA), otherwise CMake initializes it to 52!
    # Auto-detects native GPU (sm_80, sm_86, sm_89, sm_90, sm_120, etc.) on CMake >= 3.24.
    # Override with e.g. -DCMAKE_CUDA_ARCHITECTURES=120 or -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120".
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures" FORCE)
        endif()
    endif()

    project(amperegen LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    message(STATUS "amperegen CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(AMPEREGEN_PORTABLE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(AMPEREGEN_ARCH_FLAG -march=x86-64-v3)
    else()
        set(AMPEREGEN_ARCH_FLAG "")
    endif()
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(AMPEREGEN_ARCH_FLAG -mcpu=native)
else()
    set(AMPEREGEN_ARCH_FLAG -march=native)
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED libpcre2-8)
pkg_check_modules(UTF8PROC REQUIRED libutf8proc)

set(AMPEREGEN_CXX_FLAGS
    -O3
    ${AMPEREGEN_ARCH_FLAG}
    -Wall
    -Wextra
    -Wno-unused-parameter
)

# CPU-only native C++20 tokenizer & minja chat-template engine
add_library(amperegen_tokenizer STATIC
    cpp/server/tokenizer.cpp
)
target_include_directories(amperegen_tokenizer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
set(AMPEREGEN_TOK_SYS_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${PCRE2_INCLUDE_DIRS}
    ${UTF8PROC_INCLUDE_DIRS}
)
# Never pass -isystem /usr/include to GCC (breaks #include_next <stdlib.h> in libstdc++)
list(REMOVE_ITEM AMPEREGEN_TOK_SYS_INCLUDES "/usr/include")
target_include_directories(amperegen_tokenizer SYSTEM PRIVATE
    ${AMPEREGEN_TOK_SYS_INCLUDES}
)
target_compile_options(amperegen_tokenizer PRIVATE ${AMPEREGEN_CXX_FLAGS})
target_link_libraries(amperegen_tokenizer PRIVATE
    ${PCRE2_LINK_LIBRARIES}
    ${UTF8PROC_LINK_LIBRARIES}
)

# CPU-only mmap safetensors loader (shared by amperegen_core and CPU unit tests)
add_library(amperegen_safetensors STATIC
    cpp/loader/safetensors.cpp
)
target_include_directories(amperegen_safetensors PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_compile_options(amperegen_safetensors PRIVATE ${AMPEREGEN_CXX_FLAGS})
target_link_libraries(amperegen_safetensors PUBLIC Threads::Threads)

if(NOT AMPEREGEN_CPU_ONLY)
    find_package(CUDAToolkit REQUIRED)

    # Curated compile-time static weight plugins for Ampere sm_80.
    # Select any non-empty subset of: qwen_fp8, redhat_int4.
    set(AMPEREGEN_WEIGHT_BACKENDS "qwen_fp8;redhat_int4" CACHE STRING
        "Curated weight plugins to compile into amperegen (subset of: qwen_fp8;redhat_int4)")

    set(AMPEREGEN_WEIGHT_SOURCES cpp/weights/weight_backend.cpp)
    set(AMPEREGEN_WEIGHT_DEFINES "")
    set(AMPEREGEN_ENABLED_BACKENDS "")

    foreach(_wb IN LISTS AMPEREGEN_WEIGHT_BACKENDS)
        string(STRIP "${_wb}" _wb)
        if(_wb STREQUAL "")
            continue()
        elseif(_wb STREQUAL "qwen_fp8")
            list(APPEND AMPEREGEN_WEIGHT_SOURCES
                cpp/weights/qwen_fp8/backend.cpp
                cpp/weights/qwen_fp8/gemm.cu
            )
            list(APPEND AMPEREGEN_WEIGHT_DEFINES AMPEREGEN_ENABLE_WEIGHT_QWEN_FP8=1)
            list(APPEND AMPEREGEN_ENABLED_BACKENDS "qwen_fp8")
        elseif(_wb STREQUAL "redhat_int4")
            list(APPEND AMPEREGEN_WEIGHT_SOURCES
                cpp/weights/redhat_int4/backend.cpp
                cpp/weights/redhat_int4/gemm.cu
            )
            list(APPEND AMPEREGEN_WEIGHT_DEFINES AMPEREGEN_ENABLE_WEIGHT_REDHAT_INT4=1)
            list(APPEND AMPEREGEN_ENABLED_BACKENDS "redhat_int4")
        else()
            message(FATAL_ERROR
                "Unknown amperegen weight plugin '${_wb}'. Supported curated plugins: qwen_fp8, redhat_int4.")
        endif()
    endforeach()

    if(NOT AMPEREGEN_ENABLED_BACKENDS)
        message(FATAL_ERROR "AMPEREGEN_WEIGHT_BACKENDS must include at least one curated weight plugin.")
    endif()
    message(STATUS "amperegen curated weight plugins: ${AMPEREGEN_ENABLED_BACKENDS}")

    # Common CUDA flags for Ampere sm_80 (CMP 170HX / A100)
    set(AMPEREGEN_CUDA_FLAGS
        -O3
        --expt-relaxed-constexpr
        --expt-extended-lambda
        -lineinfo
        -Xcompiler=-O3,${AMPEREGEN_ARCH_FLAG}
    )

    add_library(amperegen_core STATIC
        cpp/loader/model_loader.cpp
        cpp/loader/inkling2_loader.cpp
        cpp/loader/qwen4_loader.cpp
        ${AMPEREGEN_WEIGHT_SOURCES}
        cpp/kernels/norms_rope.cu
        cpp/kernels/bf16_gemm.cu
        cpp/kernels/flash_attn.cu
        cpp/kernels/gdn_kernels.cu
        cpp/kernels/dflash_kernels.cu
        cpp/kernels/inkling2_loop.cu
        cpp/kernels/inkling2_attn.cu
        cpp/kernels/inkling2_moe.cu
        cpp/kernels/inkling2_mtp.cu
        cpp/kernels/qwen4_hc_ple.cu
        cpp/kernels/qwen4_gdn.cu
        cpp/kernels/qwen4_qsa.cu
        cpp/kernels/qwen4_moe.cu
        cpp/kernels/sampling.cu
        cpp/model/qwen35_model.cpp
        cpp/model/dflash_model.cpp
        cpp/model/inkling2_model.cpp
        cpp/model/inkling2_mtp.cpp
        cpp/model/qwen4_model.cpp
        cpp/model/qwen4_mtp.cpp
    )

    target_compile_definitions(amperegen_core PUBLIC
        ${AMPEREGEN_WEIGHT_DEFINES}
    )

    target_include_directories(amperegen_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    )

    target_compile_options(amperegen_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${AMPEREGEN_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${AMPEREGEN_CUDA_FLAGS}>
    )

    target_link_libraries(amperegen_core PUBLIC
        amperegen_safetensors
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        Threads::Threads
    )

    # Standalone layer & model verification runner (Stage 0/1/2/3 tests + weight plugin self-tests + benchmark)
    add_executable(amperegen_test
        cpp/test_runner.cpp
    )
    target_link_libraries(amperegen_test PRIVATE amperegen_core)

    # Production OpenAI-compatible HTTP server
    add_executable(amperegen
        cpp/main.cpp
        cpp/server/http_server.cpp
        cpp/scheduler/scheduler.cpp
    )
    target_compile_options(amperegen PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen PRIVATE amperegen_core amperegen_tokenizer)
endif()

if(AMPEREGEN_BUILD_TESTS)
    enable_testing()

    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "System GTest not found; fetching googletest v1.17.0 via FetchContent")
        include(FetchContent)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(_amperegen_gtest_extra_args "")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            list(APPEND _amperegen_gtest_extra_args DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        endif()
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
            ${_amperegen_gtest_extra_args}
        )
        FetchContent_MakeAvailable(googletest)
    else()
        message(STATUS "Using system GTest")
    endif()

    include(GoogleTest)

    # CPU-only unit tests (Qwen3/4 XML+JSON tool parser + Inkling-2 structured parser)
    add_executable(amperegen_unit_tests
        tests/test_tool_parser.cpp
    )
    target_include_directories(amperegen_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
    target_compile_options(amperegen_unit_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_unit_tests PRIVATE GTest::gtest_main)
    gtest_discover_tests(amperegen_unit_tests
        PROPERTIES LABELS "cpu"
    )

    # CPU-only native BPE detokenizer unit tests (preserves optional positional checkpoint perf mode)
    add_executable(amperegen_bpe_detok_tests
        tests/test_bpe_detokenizer.cpp
    )
    target_include_directories(amperegen_bpe_detok_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
    target_compile_options(amperegen_bpe_detok_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_bpe_detok_tests PRIVATE GTest::gtest)
    gtest_discover_tests(amperegen_bpe_detok_tests
        PROPERTIES LABELS "cpu"
    )

    # CPU-only native tokenizer + minja chat-template unit tests (preserves --parity <model_dir> mode)
    add_executable(amperegen_tokenizer_tests
        tests/test_native_tokenizer.cpp
    )
    target_compile_options(amperegen_tokenizer_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_tokenizer_tests PRIVATE amperegen_tokenizer GTest::gtest)
    gtest_discover_tests(amperegen_tokenizer_tests
        NO_PRETTY_VALUES
        PROPERTIES LABELS "cpu"
    )

    # CPU-only core infrastructure tests (Json parser/serializer + Safetensors single/multi-shard mmap loader)
    add_executable(amperegen_core_cpu_tests
        tests/test_json_safetensors.cpp
    )
    target_include_directories(amperegen_core_cpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
    target_compile_options(amperegen_core_cpu_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_core_cpu_tests PRIVATE amperegen_safetensors GTest::gtest_main)
    gtest_discover_tests(amperegen_core_cpu_tests
        PROPERTIES LABELS "cpu"
    )

    if(NOT AMPEREGEN_CPU_ONLY)
        # Fast synthetic GPU kernel & weight-plugin self-tests (no model checkpoints needed)
        add_executable(amperegen_gpu_tests
            tests/test_gpu_kernels.cpp
        )
        target_compile_options(amperegen_gpu_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
        target_link_libraries(amperegen_gpu_tests PRIVATE amperegen_core GTest::gtest_main)
        gtest_discover_tests(amperegen_gpu_tests
            DISCOVERY_MODE PRE_TEST
            NO_PRETTY_VALUES
            PROPERTIES LABELS "gpu"
        )
    endif()
endif()
