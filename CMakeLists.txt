cmake_minimum_required(VERSION 3.22)

set(AMPEREGEN_VERSION "0.3.2" CACHE STRING "amperegen version (X.Y.Z, without leading v)")
option(AMPEREGEN_CPU_ONLY "Build only CPU libraries and unit tests (no CUDA required)" OFF)
option(AMPEREGEN_BUILD_TESTS "Build GoogleTest unit test suites" ON)
option(AMPEREGEN_PORTABLE "Build portable x86-64-v3 binaries instead of -march=native" OFF)
option(AMPEREGEN_STATIC_DEPS "Statically link cudart, pcre2, utf8proc, libstdc++, libgcc for portable Linux packages" OFF)
option(AMPEREGEN_BUNDLE_CUDA "Bundle libcublas.so.12 and libcublasLt.so.12 in install/CPack packages" OFF)
option(AMPEREGEN_STRIP_INSTALL "Strip installed amperegen executables (never touches bundled CUDA libs)" OFF)

if(AMPEREGEN_CPU_ONLY)
    project(amperegen VERSION ${AMPEREGEN_VERSION} LANGUAGES CXX)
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

    project(amperegen VERSION ${AMPEREGEN_VERSION} LANGUAGES CXX CUDA)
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
if(AMPEREGEN_STATIC_DEPS)
    find_library(AMPEREGEN_PCRE2_STATIC NAMES libpcre2-8.a HINTS ${PCRE2_LIBRARY_DIRS} /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib)
    find_library(AMPEREGEN_UTF8PROC_STATIC NAMES libutf8proc.a HINTS ${UTF8PROC_LIBRARY_DIRS} /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib)
    if(NOT AMPEREGEN_PCRE2_STATIC OR NOT AMPEREGEN_UTF8PROC_STATIC)
        message(FATAL_ERROR
            "AMPEREGEN_STATIC_DEPS=ON requires static libpcre2-8.a (${AMPEREGEN_PCRE2_STATIC}) and libutf8proc.a (${AMPEREGEN_UTF8PROC_STATIC})")
    endif()
    message(STATUS "amperegen static deps: pcre2=${AMPEREGEN_PCRE2_STATIC}, utf8proc=${AMPEREGEN_UTF8PROC_STATIC}")
    target_link_libraries(amperegen_tokenizer PRIVATE
        ${AMPEREGEN_PCRE2_STATIC}
        ${AMPEREGEN_UTF8PROC_STATIC}
    )
else()
    target_link_libraries(amperegen_tokenizer PRIVATE
        ${PCRE2_LINK_LIBRARIES}
        ${UTF8PROC_LINK_LIBRARIES}
    )
endif()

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

    if(AMPEREGEN_STATIC_DEPS)
        target_link_libraries(amperegen_core PUBLIC
            amperegen_safetensors
            CUDA::cudart_static
            CUDA::cublas
            CUDA::cublasLt
            Threads::Threads
            ${CMAKE_DL_LIBS}
            rt
        )
    else()
        target_link_libraries(amperegen_core PUBLIC
            amperegen_safetensors
            CUDA::cudart
            CUDA::cublas
            CUDA::cublasLt
            Threads::Threads
        )
    endif()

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

    if(AMPEREGEN_STATIC_DEPS)
        foreach(_exe IN ITEMS amperegen amperegen_test)
            target_link_options(${_exe} PRIVATE
                -static-libstdc++
                -static-libgcc
                -Wl,--disable-new-dtags
            )
            set_target_properties(${_exe} PROPERTIES
                INSTALL_RPATH "\$ORIGIN/../lib/amperegen:\$ORIGIN/../lib"
                BUILD_WITH_INSTALL_RPATH OFF
            )
        endforeach()
    endif()

    # ========================================================================
    # Install & CPack Packaging (TGZ / DEB / RPM — Slim & Full CUDA bundles)
    # ========================================================================
    install(TARGETS amperegen amperegen_test
        RUNTIME DESTINATION bin
    )
    install(FILES
        README.md
        LICENSE
        THIRD_PARTY.md
        docs/BENCHMARK.md
        docs/ARCHITECTURE.md
        docs/amperegen-qwen4.service
        docs/amperegen.service
        docs/amperegen-int4.service
        DESTINATION share/doc/amperegen
    )

    if(AMPEREGEN_STRIP_INSTALL)
        find_program(AMPEREGEN_STRIP_EXE strip REQUIRED)
        install(CODE "
            foreach(_b IN ITEMS amperegen amperegen_test)
                set(_p \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/\${_b}\")
                if(EXISTS \"\${_p}\")
                    execute_process(
                        COMMAND \"${AMPEREGEN_STRIP_EXE}\" --strip-unneeded \"\${_p}\"
                        RESULT_VARIABLE _strip_rc
                    )
                    if(NOT _strip_rc EQUAL 0)
                        message(FATAL_ERROR \"strip failed on \${_p} (exit \${_strip_rc})\")
                    endif()
                endif()
            endforeach()
        ")
    endif()

    if(AMPEREGEN_BUNDLE_CUDA)
        set(_cublas_cand "${CUDAToolkit_LIBRARY_DIR}/libcublas.so.12")
        set(_cublaslt_cand "${CUDAToolkit_LIBRARY_DIR}/libcublasLt.so.12")
        if(NOT EXISTS "${_cublas_cand}")
            get_target_property(_cublas_cand CUDA::cublas IMPORTED_LOCATION)
        endif()
        if(NOT EXISTS "${_cublaslt_cand}")
            get_target_property(_cublaslt_cand CUDA::cublasLt IMPORTED_LOCATION)
        endif()
        file(REAL_PATH "${_cublas_cand}" AMPEREGEN_CUBLAS_REAL)
        file(REAL_PATH "${_cublaslt_cand}" AMPEREGEN_CUBLASLT_REAL)
        if(NOT EXISTS "${AMPEREGEN_CUBLAS_REAL}" OR NOT EXISTS "${AMPEREGEN_CUBLASLT_REAL}")
            message(FATAL_ERROR
                "AMPEREGEN_BUNDLE_CUDA=ON could not locate libcublas.so.12 (${AMPEREGEN_CUBLAS_REAL}) or libcublasLt.so.12 (${AMPEREGEN_CUBLASLT_REAL})")
        endif()
        find_program(AMPEREGEN_PATCHELF_EXE patchelf REQUIRED)
        message(STATUS "amperegen bundling CUDA libs: ${AMPEREGEN_CUBLAS_REAL}, ${AMPEREGEN_CUBLASLT_REAL}")
        install(FILES "${AMPEREGEN_CUBLAS_REAL}"
            DESTINATION lib/amperegen
            RENAME libcublas.so.12
            PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
        )
        install(FILES "${AMPEREGEN_CUBLASLT_REAL}"
            DESTINATION lib/amperegen
            RENAME libcublasLt.so.12
            PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
        )
        install(CODE "
            foreach(_so IN ITEMS libcublas.so.12 libcublasLt.so.12)
                set(_p \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/amperegen/\${_so}\")
                if(EXISTS \"\${_p}\")
                    execute_process(
                        COMMAND \"${AMPEREGEN_PATCHELF_EXE}\" --force-rpath --set-rpath \"\$ORIGIN\" \"\${_p}\"
                        RESULT_VARIABLE _patch_rc
                    )
                    if(NOT _patch_rc EQUAL 0)
                        message(FATAL_ERROR \"patchelf failed on \${_p} (exit \${_patch_rc})\")
                    endif()
                endif()
            endforeach()
        ")
    endif()

    set(AMPEREGEN_CUDA_TAG "cu${CUDAToolkit_VERSION_MAJOR}${CUDAToolkit_VERSION_MINOR}")
    if(AMPEREGEN_BUNDLE_CUDA)
        set(CPACK_PACKAGE_NAME "amperegen")
        set(AMPEREGEN_PKG_FLAVOR "full")
        set(AMPEREGEN_PKG_CONFLICTS "amperegen-slim")
        set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Bare-metal C++20/CUDA LLM inference engine and OpenAI server (bundled CUDA 12 runtime)")
    else()
        set(CPACK_PACKAGE_NAME "amperegen-slim")
        set(AMPEREGEN_PKG_FLAVOR "slim")
        set(AMPEREGEN_PKG_CONFLICTS "amperegen")
        set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Bare-metal C++20/CUDA LLM inference engine and OpenAI server (slim; uses host CUDA 12 cuBLAS)")
    endif()

    set(CPACK_PACKAGE_VENDOR "amperegen")
    set(CPACK_PACKAGE_CONTACT "https://github.com/sunjeewa/amperegen")
    set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/sunjeewa/amperegen")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    set(CPACK_STRIP_FILES OFF)

    # DEB settings
    set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "amd64")
    set(CPACK_DEBIAN_PACKAGE_SECTION "science")
    set(CPACK_DEBIAN_PACKAGE_MAINTAINER "amperegen <https://github.com/sunjeewa/amperegen>")
    set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.34)")
    set(CPACK_DEBIAN_PACKAGE_CONFLICTS "${AMPEREGEN_PKG_CONFLICTS}")
    set(CPACK_DEBIAN_PACKAGE_REPLACES "${AMPEREGEN_PKG_CONFLICTS}")
    set(CPACK_DEBIAN_COMPRESSION_TYPE "gzip")

    # RPM settings
    set(CPACK_RPM_PACKAGE_ARCHITECTURE "x86_64")
    set(CPACK_RPM_PACKAGE_RELEASE "1")
    set(CPACK_RPM_PACKAGE_LICENSE "Apache-2.0")
    set(CPACK_RPM_PACKAGE_GROUP "Applications/Engineering")
    set(CPACK_RPM_PACKAGE_AUTOREQPROV " no")
    set(CPACK_RPM_PACKAGE_REQUIRES "glibc >= 2.34")
    set(CPACK_RPM_PACKAGE_CONFLICTS "${AMPEREGEN_PKG_CONFLICTS}")
    set(CPACK_RPM_COMPRESSION_TYPE "gzip")
    set(CPACK_RPM_SPEC_MORE_DEFINE "%define __os_install_post %{nil}\n%define _build_id_links none")
    set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION
        /usr
        /usr/bin
        /usr/lib
        /usr/lib64
        /usr/share
        /usr/share/doc
    )

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CPackOptions.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/CPackOptions.cmake"
        @ONLY
    )
    set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_BINARY_DIR}/CPackOptions.cmake")
    include(CPack)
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
