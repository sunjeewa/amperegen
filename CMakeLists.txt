cmake_minimum_required(VERSION 3.22)

set(AMPEREGEN_VERSION "0.6.0" CACHE STRING "amperegen version (X.Y.Z, without leading v)")
option(AMPEREGEN_CPU_ONLY "Build only CPU libraries and unit tests (no CUDA required)" OFF)
option(AMPEREGEN_BUILD_TESTS "Build GoogleTest unit test suites" ON)
option(AMPEREGEN_PORTABLE "Build portable x86-64-v3 binaries instead of -march=native" OFF)
option(AMPEREGEN_STATIC_DEPS "Statically link cudart, pcre2, utf8proc, libstdc++, libgcc for portable packages" OFF)
option(AMPEREGEN_BUNDLE_CUDA "Bundle cuBLAS and cuBLASLt shared libraries in install/CPack packages" OFF)
option(AMPEREGEN_STRIP_INSTALL "Strip installed amperegen executables (never touches bundled CUDA libs)" OFF)
option(AMPEREGEN_ENABLE_BLACKWELL_FP4 "Upgrade sm_120/sm_121 targets to sm_120a/sm_121a for native Blackwell FP4 MMA (CUDA 12.8+)" ON)
if(WIN32)
    option(AMPEREGEN_FETCH_TEXT_DEPS "Build static pcre2 and utf8proc via FetchContent instead of PkgConfig" ON)
else()
    option(AMPEREGEN_FETCH_TEXT_DEPS "Build static pcre2 and utf8proc via FetchContent instead of PkgConfig" OFF)
endif()

if(AMPEREGEN_CPU_ONLY)
    project(amperegen VERSION ${AMPEREGEN_VERSION} LANGUAGES C CXX)
else()
    # Set default CUDA architectures BEFORE project(... LANGUAGES CUDA), otherwise CMake initializes it to 52!
    # Auto-detects native GPU (sm_80, sm_86, sm_89, sm_90, sm_120, sm_121, etc.) on CMake >= 3.24.
    # Override with e.g. -DCMAKE_CUDA_ARCHITECTURES=120 or -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120;121".
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures" FORCE)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures" FORCE)
        endif()
    endif()

    project(amperegen VERSION ${AMPEREGEN_VERSION} LANGUAGES C CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    # Blackwell block-scaled FP4 Tensor Core MMA (mma.sync.aligned.kind::mxf4nvf4) requires
    # arch-accelerated targets (sm_120a / sm_121a). Upgrade plain 120/121 targets on CUDA 12.8+/12.9+
    # while leaving sm_80..sm_90 and portable virtual PTX targets untouched.
    if(AMPEREGEN_ENABLE_BLACKWELL_FP4 AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
       AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        foreach(_arch_var IN ITEMS CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_ARCHITECTURES_NATIVE)
            if(DEFINED ${_arch_var} AND NOT "${${_arch_var}}" STREQUAL "")
                set(_rewritten_archs "")
                foreach(_a IN LISTS ${_arch_var})
                    if(_a MATCHES "^120(-real|-virtual)?$")
                        list(APPEND _rewritten_archs "120a-real")
                    elseif(_a MATCHES "^121(-real|-virtual)?$"
                           AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
                        list(APPEND _rewritten_archs "121a-real")
                    else()
                        list(APPEND _rewritten_archs "${_a}")
                    endif()
                endforeach()
                set(${_arch_var} "${_rewritten_archs}")
            endif()
        endforeach()
        if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native"
           AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE
           AND CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "12[01]a-real")
            set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
        endif()
    endif()

    set(AMPEREGEN_COMPILED_SM120A_FLAG 0)
    set(AMPEREGEN_COMPILED_SM121A_FLAG 0)
    set(_effective_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
    if(_effective_cuda_archs STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
        set(_effective_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    endif()
    foreach(_a IN LISTS _effective_cuda_archs)
        if(_a MATCHES "^120[af](-real|-virtual)?$")
            set(AMPEREGEN_COMPILED_SM120A_FLAG 1)
        endif()
        if(_a MATCHES "^121[af](-real|-virtual)?$" OR _a MATCHES "^120f(-real|-virtual)?$")
            set(AMPEREGEN_COMPILED_SM121A_FLAG 1)
        endif()
    endforeach()
    message(STATUS "amperegen CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES} (Blackwell FP4: sm_120a=${AMPEREGEN_COMPILED_SM120A_FLAG}, sm_121a=${AMPEREGEN_COMPILED_SM121A_FLAG})")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    set(AMPEREGEN_ARCH_FLAG "")
    set(AMPEREGEN_CXX_FLAGS
        /O2
        /utf-8
        /EHsc
        /DNOMINMAX
        /DWIN32_LEAN_AND_MEAN
        /D_CRT_SECURE_NO_WARNINGS
        /W3
        /wd4244
        /wd4267
        /wd4996
    )
else()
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

    set(AMPEREGEN_CXX_FLAGS
        -O3
        ${AMPEREGEN_ARCH_FLAG}
        -Wall
        -Wextra
        -Wno-unused-parameter
    )
endif()

find_package(Threads REQUIRED)
if(NOT AMPEREGEN_FETCH_TEXT_DEPS)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PCRE2 QUIET libpcre2-8)
        pkg_check_modules(UTF8PROC QUIET libutf8proc)
    endif()
    if(NOT PCRE2_FOUND OR NOT UTF8PROC_FOUND)
        message(STATUS "System pcre2/utf8proc not found via PkgConfig; falling back to FetchContent")
        set(AMPEREGEN_FETCH_TEXT_DEPS ON)
    endif()
endif()

if(AMPEREGEN_FETCH_TEXT_DEPS)
    include(FetchContent)
    set(_amperegen_fc_extra "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        list(APPEND _amperegen_fc_extra DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
        list(APPEND _amperegen_fc_extra EXCLUDE_FROM_ALL)
    endif()

    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "" FORCE)
    set(PCRE2_BUILD_PCRE2_16 OFF CACHE BOOL "" FORCE)
    set(PCRE2_BUILD_PCRE2_32 OFF CACHE BOOL "" FORCE)
    set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
    set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
    set(PCRE2_STATIC_PIC ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        pcre2
        URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.44/pcre2-10.44.tar.gz
        ${_amperegen_fc_extra}
    )

    set(UTF8PROC_INSTALL OFF CACHE BOOL "" FORCE)
    set(UTF8PROC_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        utf8proc
        URL https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.10.0.tar.gz
        ${_amperegen_fc_extra}
    )
    FetchContent_MakeAvailable(pcre2 utf8proc)
endif()

# CPU-only native C++20 tokenizer & minja chat-template engine
add_library(amperegen_tokenizer STATIC
    cpp/server/tokenizer.cpp
)
target_include_directories(amperegen_tokenizer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
if(AMPEREGEN_FETCH_TEXT_DEPS)
    target_include_directories(amperegen_tokenizer SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_compile_options(amperegen_tokenizer PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_compile_definitions(amperegen_tokenizer PRIVATE PCRE2_STATIC UTF8PROC_STATIC)
    target_link_libraries(amperegen_tokenizer PRIVATE pcre2-8-static utf8proc)
else()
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
        find_library(AMPEREGEN_PCRE2_STATIC NAMES libpcre2-8.a HINTS ${PCRE2_LIBRARY_DIRS} /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib)
        find_library(AMPEREGEN_UTF8PROC_STATIC NAMES libutf8proc.a HINTS ${UTF8PROC_LIBRARY_DIRS} /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib)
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

# CPU-only FITQ 2.0 sharded safetensors container reader & normative decoder
add_library(amperegen_fitq STATIC
    cpp/loader/fitq.cpp
)
target_include_directories(amperegen_fitq PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_compile_options(amperegen_fitq PRIVATE ${AMPEREGEN_CXX_FLAGS})
target_link_libraries(amperegen_fitq PUBLIC amperegen_safetensors Threads::Threads)

# CPU-only vision image preprocessors (Qwen4 + Muse-Glimmer), base64/data-URI decoder, and grid/M-RoPE builders
add_library(amperegen_vision_cpu STATIC
    cpp/vision/qwen4_image_processor.cpp
    cpp/vision/muse_glimmer_image_processor.cpp
)
target_include_directories(amperegen_vision_cpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_include_directories(amperegen_vision_cpu SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(amperegen_vision_cpu PRIVATE ${AMPEREGEN_CXX_FLAGS})

# Embedded web UIs:
#   cpp/server/dashboard.html -> <build>/generated/server/dashboard_html.hpp (kDashboardHtml)
#   cpp/server/webchat.html   -> <build>/generated/server/webchat_html.hpp   (kWebChatHtml)
# Kept outside if(NOT AMPEREGEN_CPU_ONLY) so CPU-only builds and tests also verify the embed step.
set(AMPEREGEN_DASHBOARD_HTML "${CMAKE_CURRENT_SOURCE_DIR}/cpp/server/dashboard.html")
set(AMPEREGEN_DASHBOARD_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/server/dashboard_html.hpp")
add_custom_command(
    OUTPUT "${AMPEREGEN_DASHBOARD_HEADER}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT=${AMPEREGEN_DASHBOARD_HTML}"
        "-DOUTPUT=${AMPEREGEN_DASHBOARD_HEADER}"
        -DSYMBOL=kDashboardHtml
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${AMPEREGEN_DASHBOARD_HTML}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
    COMMENT "Embedding cpp/server/dashboard.html"
    VERBATIM
)
add_custom_target(amperegen_dashboard_html DEPENDS "${AMPEREGEN_DASHBOARD_HEADER}")

set(AMPEREGEN_WEBCHAT_HTML "${CMAKE_CURRENT_SOURCE_DIR}/cpp/server/webchat.html")
set(AMPEREGEN_WEBCHAT_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/server/webchat_html.hpp")
add_custom_command(
    OUTPUT "${AMPEREGEN_WEBCHAT_HEADER}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT=${AMPEREGEN_WEBCHAT_HTML}"
        "-DOUTPUT=${AMPEREGEN_WEBCHAT_HEADER}"
        -DSYMBOL=kWebChatHtml
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
    DEPENDS "${AMPEREGEN_WEBCHAT_HTML}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake"
    COMMENT "Embedding cpp/server/webchat.html"
    VERBATIM
)
add_custom_target(amperegen_webchat_html DEPENDS "${AMPEREGEN_WEBCHAT_HEADER}")

# Public-domain SQLite3 amalgamation + async non-blocking WAL numeric telemetry store (CPU-only, zero runtime deps)
add_library(amperegen_sqlite3 STATIC
    third_party/sqlite3/sqlite3.c
)
target_include_directories(amperegen_sqlite3 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/sqlite3
)
target_compile_definitions(amperegen_sqlite3 PRIVATE
    SQLITE_THREADSAFE=1
    SQLITE_OMIT_LOAD_EXTENSION=1
    SQLITE_DEFAULT_MEMSTATUS=0
    SQLITE_DEFAULT_WAL_SYNCHRONOUS=1
    SQLITE_TEMP_STORE=2
)
if(MSVC)
    target_compile_options(amperegen_sqlite3 PRIVATE /O2 /w)
else()
    target_compile_options(amperegen_sqlite3 PRIVATE -O3 ${AMPEREGEN_ARCH_FLAG} -w)
endif()
target_link_libraries(amperegen_sqlite3 PUBLIC Threads::Threads)

add_library(amperegen_telemetry STATIC
    cpp/server/telemetry_db.cpp
)
target_include_directories(amperegen_telemetry PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)
target_compile_options(amperegen_telemetry PRIVATE ${AMPEREGEN_CXX_FLAGS})
target_link_libraries(amperegen_telemetry PUBLIC amperegen_sqlite3 Threads::Threads)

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

    # Common CUDA flags for sm_80+ (Ampere / Ada / Hopper / Blackwell / Spark)
    if(MSVC)
        set(AMPEREGEN_CUDA_FLAGS
            -O3
            --expt-relaxed-constexpr
            --expt-extended-lambda
            -lineinfo
            -allow-unsupported-compiler
            -Xcompiler=/O2,/utf-8,/EHsc,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS
        )
    else()
        if(AMPEREGEN_ARCH_FLAG STREQUAL "")
            set(_amperegen_xcomp "-Xcompiler=-O3")
        else()
            set(_amperegen_xcomp "-Xcompiler=-O3,${AMPEREGEN_ARCH_FLAG}")
        endif()
        set(AMPEREGEN_CUDA_FLAGS
            -O3
            --expt-relaxed-constexpr
            --expt-extended-lambda
            -lineinfo
            ${_amperegen_xcomp}
        )
    endif()

    add_library(amperegen_core STATIC
        cpp/loader/model_loader.cpp
        cpp/loader/inkling2_loader.cpp
        cpp/loader/muse_glimmer_loader.cpp
        cpp/loader/nemochonk_loader.cpp
        cpp/loader/qwen4_loader.cpp
        ${AMPEREGEN_WEIGHT_SOURCES}
        cpp/kernels/norms_rope.cu
        cpp/kernels/bf16_gemm.cu
        cpp/kernels/fitq_kernels.cu
        cpp/kernels/flash_attn.cu
        cpp/kernels/gdn_kernels.cu
        cpp/kernels/dflash_kernels.cu
        cpp/kernels/inkling2_loop.cu
        cpp/kernels/inkling2_attn.cu
        cpp/kernels/inkling2_moe.cu
        cpp/kernels/inkling2_mtp.cu
        cpp/kernels/muse_glimmer.cu
        cpp/kernels/muse_glimmer_nvfp4.cu
        cpp/kernels/muse_glimmer_vision.cu
        cpp/kernels/nemochonk_kernels.cu
        cpp/kernels/qwen4_hc_ple.cu
        cpp/kernels/qwen4_gdn.cu
        cpp/kernels/qwen4_qsa.cu
        cpp/kernels/qwen4_moe.cu
        cpp/kernels/qwen4_vision.cu
        cpp/kernels/sampling.cu
        cpp/model/qwen35_model.cpp
        cpp/model/nemochonk_model.cpp
        cpp/model/dflash_model.cpp
        cpp/model/inkling2_model.cpp
        cpp/model/inkling2_mtp.cpp
        cpp/model/muse_glimmer_model.cpp
        cpp/model/muse_glimmer_vision.cpp
        cpp/model/qwen4_model.cpp
        cpp/model/qwen4_mtp.cpp
        cpp/model/qwen4_vision.cpp
    )

    target_compile_definitions(amperegen_core PUBLIC
        ${AMPEREGEN_WEIGHT_DEFINES}
        AMPEREGEN_COMPILED_SM120A=${AMPEREGEN_COMPILED_SM120A_FLAG}
        AMPEREGEN_COMPILED_SM121A=${AMPEREGEN_COMPILED_SM121A_FLAG}
    )

    target_include_directories(amperegen_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    )

    target_compile_options(amperegen_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${AMPEREGEN_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:${AMPEREGEN_CUDA_FLAGS}>
    )

    if(AMPEREGEN_STATIC_DEPS)
        if(WIN32)
            target_link_libraries(amperegen_core PUBLIC
                amperegen_fitq
                amperegen_safetensors
                amperegen_vision_cpu
                CUDA::cudart_static
                CUDA::cublas
                CUDA::cublasLt
                Threads::Threads
            )
        else()
            target_link_libraries(amperegen_core PUBLIC
                amperegen_fitq
                amperegen_safetensors
                amperegen_vision_cpu
                CUDA::cudart_static
                CUDA::cublas
                CUDA::cublasLt
                Threads::Threads
                ${CMAKE_DL_LIBS}
                rt
            )
        endif()
    else()
        target_link_libraries(amperegen_core PUBLIC
            amperegen_fitq
            amperegen_safetensors
            amperegen_vision_cpu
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
    target_compile_options(amperegen_test PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_test PRIVATE amperegen_core)

    # Production OpenAI-compatible HTTP server
    add_executable(amperegen
        cpp/main.cpp
        cpp/server/http_server.cpp
        cpp/scheduler/scheduler.cpp
    )
    target_compile_options(amperegen PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_compile_definitions(amperegen PRIVATE AMPEREGEN_VERSION_STR="${AMPEREGEN_VERSION}")
    add_dependencies(amperegen amperegen_dashboard_html amperegen_webchat_html)
    target_include_directories(amperegen PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(amperegen PRIVATE amperegen_core amperegen_tokenizer amperegen_telemetry)
    if(WIN32)
        target_link_libraries(amperegen PRIVATE ws2_32)
    else()
        target_link_libraries(amperegen PRIVATE ${CMAKE_DL_LIBS})
    endif()

    if(AMPEREGEN_STATIC_DEPS AND NOT WIN32)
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
    # Install & CPack Packaging (TGZ / DEB / RPM / ZIP — Slim & Full CUDA bundles)
    # ========================================================================
    install(TARGETS amperegen amperegen_test
        RUNTIME DESTINATION bin
    )
    if(WIN32 AND MSVC)
        # Bundle Release Microsoft Visual C++ Runtime DLLs (msvcp140.dll, vcruntime140.dll,
        # vcruntime140_1.dll, etc.) app-locally in bin/ so clean Windows installs work
        # without requiring a separate VC++ Redistributable installer (see THIRD_PARTY.md).
        set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION bin)
        set(CMAKE_INSTALL_UCRT_LIBRARIES FALSE)
        set(CMAKE_INSTALL_DEBUG_LIBRARIES FALSE)
        include(InstallRequiredSystemLibraries)
        if(NOT CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS AND DEFINED ENV{VCToolsRedistDir})
            set(_crt_arch "x64")
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
                set(_crt_arch "arm64")
            endif()
            file(GLOB _amperegen_crt_dlls
                "$ENV{VCToolsRedistDir}/${_crt_arch}/Microsoft.VC*.CRT/*.dll"
            )
            if(_amperegen_crt_dlls)
                message(STATUS "amperegen bundling MSVC CRT DLLs from VCToolsRedistDir: ${_amperegen_crt_dlls}")
                install(FILES ${_amperegen_crt_dlls} DESTINATION bin)
            endif()
        endif()
    endif()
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

    if(AMPEREGEN_STRIP_INSTALL AND NOT WIN32)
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

    set(_cuda_maj "${CUDAToolkit_VERSION_MAJOR}")
    if(AMPEREGEN_BUNDLE_CUDA)
        if(WIN32)
            set(_win_arch_dir "x64")
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
                set(_win_arch_dir "arm64")
            endif()
            find_file(AMPEREGEN_CUBLAS_DLL
                NAMES "cublas64_${_cuda_maj}.dll"
                PATHS
                    "${CUDAToolkit_BIN_DIR}"
                    "${CUDAToolkit_BIN_DIR}/${_win_arch_dir}"
                    "${CUDAToolkit_TARGET_DIR}/bin"
                    "${CUDAToolkit_TARGET_DIR}/bin/${_win_arch_dir}"
                NO_DEFAULT_PATH
            )
            find_file(AMPEREGEN_CUBLASLT_DLL
                NAMES "cublasLt64_${_cuda_maj}.dll"
                PATHS
                    "${CUDAToolkit_BIN_DIR}"
                    "${CUDAToolkit_BIN_DIR}/${_win_arch_dir}"
                    "${CUDAToolkit_TARGET_DIR}/bin"
                    "${CUDAToolkit_TARGET_DIR}/bin/${_win_arch_dir}"
                NO_DEFAULT_PATH
            )
            if(NOT AMPEREGEN_CUBLAS_DLL OR NOT AMPEREGEN_CUBLASLT_DLL)
                message(FATAL_ERROR
                    "AMPEREGEN_BUNDLE_CUDA=ON could not locate cublas64_${_cuda_maj}.dll (${AMPEREGEN_CUBLAS_DLL}) or cublasLt64_${_cuda_maj}.dll (${AMPEREGEN_CUBLASLT_DLL})")
            endif()
            message(STATUS "amperegen bundling Windows CUDA DLLs: ${AMPEREGEN_CUBLAS_DLL}, ${AMPEREGEN_CUBLASLT_DLL}")
            install(FILES
                "${AMPEREGEN_CUBLAS_DLL}"
                "${AMPEREGEN_CUBLASLT_DLL}"
                DESTINATION bin
            )
        else()
            set(_cublas_so "libcublas.so.${_cuda_maj}")
            set(_cublaslt_so "libcublasLt.so.${_cuda_maj}")
            set(_cublas_cand "${CUDAToolkit_LIBRARY_DIR}/${_cublas_so}")
            set(_cublaslt_cand "${CUDAToolkit_LIBRARY_DIR}/${_cublaslt_so}")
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
                    "AMPEREGEN_BUNDLE_CUDA=ON could not locate ${_cublas_so} (${AMPEREGEN_CUBLAS_REAL}) or ${_cublaslt_so} (${AMPEREGEN_CUBLASLT_REAL})")
            endif()
            find_program(AMPEREGEN_PATCHELF_EXE patchelf REQUIRED)
            message(STATUS "amperegen bundling CUDA libs: ${AMPEREGEN_CUBLAS_REAL}, ${AMPEREGEN_CUBLASLT_REAL}")
            install(FILES "${AMPEREGEN_CUBLAS_REAL}"
                DESTINATION lib/amperegen
                RENAME "${_cublas_so}"
                PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
            )
            install(FILES "${AMPEREGEN_CUBLASLT_REAL}"
                DESTINATION lib/amperegen
                RENAME "${_cublaslt_so}"
                PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
            )
            install(CODE "
                foreach(_so IN ITEMS ${_cublas_so} ${_cublaslt_so})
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
    endif()

    set(AMPEREGEN_CUDA_TAG "cu${CUDAToolkit_VERSION_MAJOR}${CUDAToolkit_VERSION_MINOR}")
    if(WIN32)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
            set(AMPEREGEN_PLATFORM_TAG "win-arm64")
        else()
            set(AMPEREGEN_PLATFORM_TAG "win-x64")
        endif()
        set(AMPEREGEN_DEB_ARCH "amd64")
        set(AMPEREGEN_RPM_ARCH "x86_64")
    else()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            set(AMPEREGEN_PLATFORM_TAG "linux-aarch64")
            set(AMPEREGEN_DEB_ARCH "arm64")
            set(AMPEREGEN_RPM_ARCH "aarch64")
        else()
            set(AMPEREGEN_PLATFORM_TAG "linux-x86_64")
            set(AMPEREGEN_DEB_ARCH "amd64")
            set(AMPEREGEN_RPM_ARCH "x86_64")
        endif()
    endif()
    if(AMPEREGEN_BUNDLE_CUDA)
        set(CPACK_PACKAGE_NAME "amperegen")
        set(AMPEREGEN_PKG_FLAVOR "full")
        set(AMPEREGEN_PKG_CONFLICTS "amperegen-slim")
        set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Bare-metal C++20/CUDA LLM inference engine and OpenAI server (bundled CUDA ${_cuda_maj} runtime)")
    else()
        set(CPACK_PACKAGE_NAME "amperegen-slim")
        set(AMPEREGEN_PKG_FLAVOR "slim")
        set(AMPEREGEN_PKG_CONFLICTS "amperegen")
        set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Bare-metal C++20/CUDA LLM inference engine and OpenAI server (slim; uses host CUDA ${_cuda_maj} cuBLAS)")
    endif()

    set(CPACK_PACKAGE_VENDOR "amperegen")
    set(CPACK_PACKAGE_CONTACT "https://github.com/sunjeewa/amperegen")
    set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/sunjeewa/amperegen")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    set(CPACK_STRIP_FILES OFF)

    # DEB settings
    set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "${AMPEREGEN_DEB_ARCH}")
    set(CPACK_DEBIAN_PACKAGE_SECTION "science")
    set(CPACK_DEBIAN_PACKAGE_MAINTAINER "amperegen <https://github.com/sunjeewa/amperegen>")
    set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS OFF)
    set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.34)")
    set(CPACK_DEBIAN_PACKAGE_CONFLICTS "${AMPEREGEN_PKG_CONFLICTS}")
    set(CPACK_DEBIAN_PACKAGE_REPLACES "${AMPEREGEN_PKG_CONFLICTS}")
    set(CPACK_DEBIAN_COMPRESSION_TYPE "gzip")

    # RPM settings
    set(CPACK_RPM_PACKAGE_ARCHITECTURE "${AMPEREGEN_RPM_ARCH}")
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
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(_amperegen_gtest_extra_args "")
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            list(APPEND _amperegen_gtest_extra_args DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        endif()
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
            list(APPEND _amperegen_gtest_extra_args EXCLUDE_FROM_ALL)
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

    # CPU-only FITQ 2.0 specification conformance & sharded safetensors reader tests
    add_executable(amperegen_fitq_tests
        tests/test_fitq.cpp
    )
    target_include_directories(amperegen_fitq_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
    target_compile_options(amperegen_fitq_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_fitq_tests PRIVATE amperegen_fitq GTest::gtest_main)
    gtest_discover_tests(amperegen_fitq_tests
        PROPERTIES LABELS "cpu"
    )

    # CPU-only Muse Glimmer 1.5 tests (config, streaming ATEM tool/reasoning parser, minja sameas/unique/sort)
    add_executable(amperegen_muse_glimmer_tests
        tests/test_muse_glimmer.cpp
    )
    target_include_directories(amperegen_muse_glimmer_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
    target_compile_options(amperegen_muse_glimmer_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_muse_glimmer_tests PRIVATE amperegen_tokenizer GTest::gtest_main)
    gtest_discover_tests(amperegen_muse_glimmer_tests
        PROPERTIES LABELS "cpu"
    )

    # CPU-only vision preprocessing (Qwen4 + Muse-Glimmer), base64/PNG decoding, grid interpolation & token expansion tests
    add_executable(amperegen_vision_cpu_tests
        tests/test_qwen4_vision.cpp
        tests/test_muse_glimmer_vision.cpp
    )
    target_compile_options(amperegen_vision_cpu_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_vision_cpu_tests PRIVATE amperegen_vision_cpu GTest::gtest_main)
    gtest_discover_tests(amperegen_vision_cpu_tests
        PROPERTIES LABELS "cpu"
    )

    # CPU-only checks for the embedded /dashboard & / web chat UIs + async SQLite telemetry DB
    add_executable(amperegen_dashboard_tests
        tests/test_dashboard.cpp
    )
    add_dependencies(amperegen_dashboard_tests amperegen_dashboard_html amperegen_webchat_html)
    target_include_directories(amperegen_dashboard_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(amperegen_dashboard_tests PRIVATE AMPEREGEN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(amperegen_dashboard_tests PRIVATE ${AMPEREGEN_CXX_FLAGS})
    target_link_libraries(amperegen_dashboard_tests PRIVATE amperegen_telemetry GTest::gtest_main)
    gtest_discover_tests(amperegen_dashboard_tests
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
            DISCOVERY_TIMEOUT 30
            NO_PRETTY_VALUES
            PROPERTIES LABELS "gpu"
        )
    endif()
endif()
