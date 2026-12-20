message(STATUS  "GGML_SYCL_TARGET=${GGML_SYCL_TARGET}")

if (NOT GGML_SYCL_TARGET MATCHES "^(INTEL)$")
    message(FATAL_ERROR "GGML_SYCL_TARGET: Invalid target, the supported options are [INTEL]")
endif()

check_cxx_compiler_flag("-fsycl" SUPPORTS_SYCL)

if (DEFINED ENV{ONEAPI_ROOT})
    message(STATUS "Using oneAPI Release SYCL compiler (icpx).")
elseif(SUPPORTS_SYCL)
    message(WARNING "Using open-source SYCL compiler (clang++). Didn't detect ENV {ONEAPI_ROOT}.
        If you expected the oneAPI Release compiler, please install oneAPI & source it, like:
        source /opt/intel/oneapi/setvars.sh")
else()
    message(FATAL_ERROR "C++ compiler lacks SYCL support.")
endif()
message(STATUS "SYCL found")
#todo: AOT

ggml_add_backend_library(ggml-sycl
                         ggml-sycl.cpp
                         ../../include/ggml-sycl.h
                        )

file(GLOB   GGML_HEADERS_SYCL "*.hpp")
file(GLOB   GGML_SOURCES_SYCL "*.cpp")
file(GLOB   SRCS "template-instances/fattn-tile*.cpp")
list(APPEND GGML_SOURCES_SYCL ${SRCS})

# FlashAttention vector kernel K-V type combinations, f16-f16 is always compiled.
# Other kernels convert K and V to f16, so a combination left out only loses the VEC kernel.
set(FA_TYPES q4_0 q4_1 q5_0 q5_1 q8_0 f16)
string(TOLOWER "${GGML_SYCL_FA_QUANTS}" FA_QUANTS)
string(STRIP   "${FA_QUANTS}" FA_QUANTS)
if (NOT FA_QUANTS)
    message(FATAL_ERROR "GGML_SYCL_FA_QUANTS must not be empty")
endif()
set(FA_COMBINATIONS f16-f16)
if (FA_QUANTS STREQUAL "all")
    foreach (TYPE_V IN LISTS FA_TYPES)
        foreach (TYPE_K IN LISTS FA_TYPES)
            list(APPEND FA_COMBINATIONS ${TYPE_K}-${TYPE_V})
        endforeach()
    endforeach()
else()
    string(REPLACE "," ";" FA_SELECTED "${FA_QUANTS}")
    foreach (COMBINATION IN LISTS FA_SELECTED)
        string(STRIP "${COMBINATION}" COMBINATION)
        if (NOT COMBINATION MATCHES "^([a-z0-9_]+)-([a-z0-9_]+)$")
            message(FATAL_ERROR "GGML_SYCL_FA_QUANTS: \"${COMBINATION}\" is not \"all\" or a <type_K>-<type_V> combination")
        endif()
        foreach (TYPE ${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
            if (NOT TYPE IN_LIST FA_TYPES)
                message(FATAL_ERROR "GGML_SYCL_FA_QUANTS: unknown type \"${TYPE}\" in \"${COMBINATION}\", must be one of: ${FA_TYPES}")
            endif()
        endforeach()
        list(APPEND FA_COMBINATIONS ${COMBINATION})
    endforeach()
endif()
list(REMOVE_DUPLICATES FA_COMBINATIONS)
message(STATUS "SYCL FlashAttention vector kernel K-V type combinations: ${FA_COMBINATIONS}")

foreach (TYPE_V IN LISTS FA_TYPES)
    foreach (TYPE_K IN LISTS FA_TYPES)
        string(TOUPPER "GGML_SYCL_FA_${TYPE_K}_${TYPE_V}" COMBINATION_DEF)
        if ("${TYPE_K}-${TYPE_V}" IN_LIST FA_COMBINATIONS)
            target_compile_definitions(ggml-sycl PRIVATE ${COMBINATION_DEF}=1)
            list(APPEND GGML_SOURCES_SYCL "template-instances/fattn-vec-instance-${TYPE_K}-${TYPE_V}.cpp")
        else()
            target_compile_definitions(ggml-sycl PRIVATE ${COMBINATION_DEF}=0)
        endif()
    endforeach()
endforeach()

target_sources(ggml-sycl PRIVATE ${GGML_HEADERS_SYCL} ${GGML_SOURCES_SYCL})

if (WIN32)
    # To generate a Visual Studio solution, using Intel C++ Compiler for ggml-sycl is mandatory
    if( ${CMAKE_GENERATOR} MATCHES "Visual Studio" AND NOT (${CMAKE_GENERATOR_TOOLSET} MATCHES "Intel C"))
        set_target_properties(ggml-sycl PROPERTIES VS_PLATFORM_TOOLSET "Intel C++ Compiler 2025")
    endif()
    # Level Zero SDK path for Windows (only when GGML_SYCL_SUPPORT_LEVEL_ZERO_API is enabled)
    if(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        if(DEFINED ENV{LEVEL_ZERO_V1_SDK_PATH})
            set(LEVEL_ZERO_V1_SDK_PATH $ENV{LEVEL_ZERO_V1_SDK_PATH})
            if(EXISTS "${LEVEL_ZERO_V1_SDK_PATH}")
                target_include_directories(ggml-sycl SYSTEM PRIVATE "${LEVEL_ZERO_V1_SDK_PATH}/include")
                set(LEVEL_ZERO_V1_SDK_LIB_PATH "${LEVEL_ZERO_V1_SDK_PATH}/lib")
            else()
                message(WARNING "LEVEL_ZERO_V1_SDK_PATH set but folder not found: ${LEVEL_ZERO_V1_SDK_PATH}")
            endif()
        endif()
    endif()
endif()

macro(detect_and_find_package package_name)
    set(test_source "
    cmake_minimum_required(VERSION ${CMAKE_VERSION})
    project(check_package LANGUAGES CXX)
    find_package(${package_name} QUIET)
    ")

    set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/check_package_${package_name}")
    file(WRITE "${test_dir}/CMakeLists.txt" "${test_source}")

    set(cmake_args "")
    if(CMAKE_GENERATOR)
        list(APPEND cmake_args "-G" "${CMAKE_GENERATOR}")
    endif()
    if(CMAKE_GENERATOR_PLATFORM)
        list(APPEND cmake_args "-A" "${CMAKE_GENERATOR_PLATFORM}")
    endif()
    if(CMAKE_GENERATOR_TOOLSET)
        list(APPEND cmake_args "-T" "${CMAKE_GENERATOR_TOOLSET}")
    endif()
    if(CMAKE_CXX_COMPILER)
        list(APPEND cmake_args "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND} ${cmake_args} .
        WORKING_DIRECTORY "${test_dir}"
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_QUIET
    )

    if(result EQUAL 0)
        find_package(${package_name} ${ARGN})
    else()
        message(WARNING "Detection of ${package_name} failed. The package might be broken or incompatible.")
        set(${package_name}_FOUND FALSE)
    endif()
endmacro()

detect_and_find_package(IntelSYCL)
if (IntelSYCL_FOUND)
    # Use oneAPI CMake when possible
    target_link_libraries(ggml-sycl PRIVATE IntelSYCL::SYCL_CXX)
else()
    # Fallback to the simplest way of enabling SYCL when using intel/llvm nightly for instance
    target_compile_options(ggml-sycl PRIVATE "-fsycl")
    target_link_options(ggml-sycl PRIVATE "-fsycl")
endif()

message(STATUS "GGML_SYCL_SUPPORT_LEVEL_ZERO_API ${GGML_SYCL_SUPPORT_LEVEL_ZERO_API}")
if (GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
    find_package(PkgConfig)
    if (PkgConfig_FOUND)
        pkg_check_modules(LEVEL_ZERO level-zero)
        if (LEVEL_ZERO_FOUND)
            target_include_directories(ggml-sycl PRIVATE ${LEVEL_ZERO_INCLUDE_DIRS})
            target_link_libraries(ggml-sycl PRIVATE ${LEVEL_ZERO_LINK_LIBRARIES})
            target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
            message(STATUS "Level Zero loader found: ${LEVEL_ZERO_LINK_LIBRARIES}")
            message(STATUS "Level Zero development headers found: ${LEVEL_ZERO_INCLUDE_DIRS}")
        endif()
    else()
        # Link against Level Zero loader for direct device memory allocation.
        # Avoids sycl::malloc_device triggering DMA-buf/TTM system RAM staging
        # in the xe kernel driver during multi-GPU inference.
        find_path(LEVEL_ZERO_DEV_INCLUDE_DIR level_zero/ze_api.h HINTS ${ONEAPI_ROOT}/include ${LEVEL_ZERO_V1_SDK_PATH}/include)
        find_library(ZE_LOADER_LIB ze_loader HINTS ${ONEAPI_ROOT}/lib ${LEVEL_ZERO_V1_SDK_LIB_PATH} ENV LD_LIBRARY_PATH)
        if(ZE_LOADER_LIB AND LEVEL_ZERO_DEV_INCLUDE_DIR)
            target_link_libraries(ggml-sycl PRIVATE ${ZE_LOADER_LIB})
            target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
            message(STATUS "Level Zero loader found: ${ZE_LOADER_LIB}")
            message(STATUS "Level Zero development headers found: ${LEVEL_ZERO_DEV_INCLUDE_DIR}")
        else()
            message(WARNING "Level Zero loader or development headers not found, "
                            "Level Zero API support disabled. "
                            "Please install the Level Zero SDK/development package "
                            "to support Level Zero API features. "
                            "Level Zero API is not mandatory for SYCL backend, "
                            "but it is required by the special features for better "
                            "function & performance on Intel GPUs.")
        endif()
    endif()
endif()

# Link against oneDNN
set(GGML_SYCL_DNNL 0)
if(GGML_SYCL_DNN)
    # oneAPI installs dnnl-config.cmake under a versioned path CMake does not
    # search by default. When the user did not point CMake at it explicitly
    # (DNNL_DIR), auto-detect the oneAPI-bundled GPU build via the DNNLROOT
    # environment variable or the standard oneAPI install prefixes. A shell
    # with setvars.sh sourced already exports CMAKE_PREFIX_PATH and finds it
    # without any of this.
    if(NOT DEFINED DNNL_DIR)
        if(DEFINED ENV{DNNLROOT} AND EXISTS "$ENV{DNNLROOT}/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "$ENV{DNNLROOT}/lib/cmake/dnnl")
        elseif(EXISTS "/opt/intel/oneapi/dnnl/latest/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "/opt/intel/oneapi/dnnl/latest/lib/cmake/dnnl")
        elseif(EXISTS "/usr/intel/oneapi/dnnl/latest/lib/cmake/dnnl/dnnl-config.cmake")
            set(DNNL_DIR "/usr/intel/oneapi/dnnl/latest/lib/cmake/dnnl")
        endif()
        if(DEFINED DNNL_DIR)
            message(STATUS "oneDNN: auto-detected config at ${DNNL_DIR}")
        endif()
    endif()
    find_package(DNNL)
    if(NOT DNNL_FOUND)
        # GGML_SYCL_DNN defaults to ON, so a plain build used to continue
        # silently without oneDNN: every flash-attention then runs the much
        # slower MKL-FA path (20-40% prefill loss on long prompts). Fail
        # loudly instead of producing a degraded binary.
        message(FATAL_ERROR
            "oneDNN (DNNL) was requested (GGML_SYCL_DNN=ON) but not found. "
            "The SYCL backend needs the oneAPI-bundled GPU build: install "
            "intel-oneapi-dnnl and intel-oneapi-dnnl-devel from the oneAPI "
            "repo, source setvars.sh, or pass "
            "-DDNNL_DIR=<dnnl-prefix>/lib/cmake/dnnl (or export DNNLROOT). "
            "To build without oneDNN on purpose, pass -DGGML_SYCL_DNN=OFF.")
    endif()
    if(NOT DEFINED DNNL_GPU_VENDOR)
        # A DNNL package that does not declare DNNL_GPU_VENDOR has no GPU/SYCL
        # support compiled in (e.g. Debian/Ubuntu's CPU-only libdnnl-dev).
        # The old code defaulted the vendor to INTEL here, which fake-passed
        # the target check below and silently linked a CPU-only library into
        # the SYCL backend.
        message(FATAL_ERROR
            "Found oneDNN at ${DNNL_DIR} but it does not declare "
            "DNNL_GPU_VENDOR - it is a CPU-only build (Debian/Ubuntu "
            "libdnnl-dev?). Install the oneAPI-bundled GPU build "
            "(intel-oneapi-dnnl-devel) instead.")
    endif()

    # Verify oneDNN was compiled for the same target as llama
    if("${GGML_SYCL_TARGET}" STREQUAL "${DNNL_GPU_VENDOR}")
        target_link_libraries(ggml-sycl PRIVATE DNNL::dnnl)
        set(GGML_SYCL_DNNL 1)
        get_target_property(CONFIGS DNNL::dnnl IMPORTED_CONFIGURATIONS)
        foreach(CONFIG ${CONFIGS})
            get_target_property(DNNL_LIB DNNL::dnnl IMPORTED_LOCATION_${CONFIG})
            message(STATUS "Found oneDNN: ${DNNL_LIB}")
        endforeach()
    else()
        message(FATAL_ERROR
            "oneDNN must be compiled for the same target as llama.cpp: "
            "llama.cpp: ${GGML_SYCL_TARGET}, oneDNN: ${DNNL_GPU_VENDOR}. "
            "Pass -DGGML_SYCL_DNN=OFF to build without oneDNN.")
    endif()
else()
    message(STATUS "oneDNN support disabled by the user")
endif()
target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_DNNL=${GGML_SYCL_DNNL})

# NaN/Inf predicates use IEEE-754 bit patterns across headers; scope non-finite
# arithmetic flags only to the TUs that compare or reduce +/-INFINITY directly.
set(GGML_SYCL_NONFINITE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/fattn-sparse.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/topk-moe.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/top-k-mask.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ggml-sycl.cpp"
)
check_cxx_compiler_flag("-fno-finite-math-only" GGML_SYCL_HAS_NO_FINITE_MATH_ONLY)
if (GGML_SYCL_HAS_NO_FINITE_MATH_ONLY)
    set_property(SOURCE ${GGML_SYCL_NONFINITE_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS "-fno-finite-math-only")
endif()
check_cxx_compiler_flag("-fhonor-nans" GGML_SYCL_HAS_HONOR_NANS)
if (GGML_SYCL_HAS_HONOR_NANS)
    set_property(SOURCE ${GGML_SYCL_NONFINITE_SOURCES}
        APPEND PROPERTY COMPILE_OPTIONS "-fhonor-nans")
endif()

if (GGML_SYCL_F16)
    add_compile_definitions(GGML_SYCL_F16)
endif()

if (GGML_SYCL_SUPPORT_XMX)
    add_compile_definitions(GGML_SYCL_SUPPORT_XMX)
endif()

if (GGML_SYCL_XMX_EMULATION)
    # xmx-compat.hpp: dpas and joint_matrix in software, so kernels run on devices without their XMX shape
    add_compile_definitions(GGML_SYCL_XMX_EMULATION)
endif()

add_compile_definitions(GGML_SYCL_WARP_SIZE=16)
# With AOT the option goes to ocloc inside -options (see GGML_SYCL_DEVICE_ARCH below): a bare
# -Xs hands it to ocloc as a command-line flag, which fails the device link.
if (NOT GGML_SYCL_DEVICE_ARCH)
    target_link_options(ggml-sycl PRIVATE -Xs -ze-intel-greater-than-4GB-buffer-required)
else()
    message(STATUS "spir64_gen AOT: -ze-intel-greater-than-4GB-buffer-required passed to ocloc")
endif()

# Link against Intel oneMKL
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(SYCL_COMPILER ON)
endif()
find_package(MKL REQUIRED)
target_link_libraries(ggml-sycl PRIVATE MKL::MKL_SYCL::BLAS)

if (GGML_SYCL_GRAPH)
    message(STATUS "find GGML_SYCL_GRAPH")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_GRAPH)
endif()

if (GGML_SYCL_HOST_MEM_FALLBACK)
    message(STATUS "find GGML_SYCL_HOST_MEM_FALLBACK")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_HOST_MEM_FALLBACK)
endif()

if (GGML_SYCL_DEVICE_ARCH)
    message(STATUS "GGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH} (AOT via spir64_gen)")
    # AOT (oneAPI 2026.2) ignores the grf_size<256> kernel property on ESIMD kernels and builds them
    # with 128 registers, which made the ESIMD MoE GEMM 1.7-3.9x slower than under JIT; SPMD kernels
    # keep honouring the property. A module-wide -doubleGRF also moves the ESIMD kernels that ask for
    # 128 to 256, and a server built with it hung on its first request, so IGC picks the size per
    # kernel from its register pressure instead (ESIMD kernels too; -ze-opt-large-grf-kernel does not
    # reach them).
    set(GGML_SYCL_AOT_BACKEND_OPTIONS
        "-device ${GGML_SYCL_DEVICE_ARCH} -options '-ze-intel-greater-than-4GB-buffer-required -ze-opt-enable-auto-large-GRF-mode'")
    target_compile_options(
        ggml-sycl PRIVATE
        -fsycl-targets=spir64_gen
        "SHELL:-Xsycl-target-backend=spir64_gen \"${GGML_SYCL_AOT_BACKEND_OPTIONS}\""
    )

    # Pass through parallel job (process) count for parallelising the
    # `llvm-foreach -- ocloc` invocation for compiling AOT device images.
    include(ProcessorCount)
    ProcessorCount(_ggml_sycl_nproc)
    if (_ggml_sycl_nproc LESS 1)
        set(_ggml_sycl_nproc 1)
    endif()
    set(GGML_SYCL_MAX_PARALLEL_LINK_JOBS ${_ggml_sycl_nproc} CACHE STRING
        "Parallel ocloc jobs for spir64_gen AOT device-image lowering")
    target_link_options(
        ggml-sycl PRIVATE
        -fsycl-targets=spir64_gen
        "SHELL:-Xsycl-target-backend=spir64_gen \"${GGML_SYCL_AOT_BACKEND_OPTIONS}\""
        -fsycl-max-parallel-link-jobs=${GGML_SYCL_MAX_PARALLEL_LINK_JOBS}
    )

    # The XMX dequant-GEMM tiles need the sub-group size of the target: 8 on Xe-HPG (DG2, ARL-H),
    # 16 on Xe-HPC and Xe2 or newer. ocloc fails on the other size, so build only the one that fits.
    # 0 (unknown name, mixed list, or no XMX) builds no XMX tile and the path stays off.
    set(_ggml_sycl_xmx_sg "")
    string(TOLOWER "${GGML_SYCL_DEVICE_ARCH}" _ggml_sycl_archs)
    string(REPLACE "," ";" _ggml_sycl_archs "${_ggml_sycl_archs}")
    foreach(_arch IN LISTS _ggml_sycl_archs)
        if (_arch MATCHES "^(dg2|acm|ats-m|arl-h|xe-hpg|12\\.5[567]\\.|12\\.74\\.)")
            set(_sg 8)
        elseif (_arch MATCHES "^(pvc|bmg|lnl|ptl|wcl|nvl|cri|xe2|xe3|xe-hpc|12\\.60\\.|20\\.|30\\.)")
            set(_sg 16)
        else()
            set(_sg 0)
        endif()
        if (_ggml_sycl_xmx_sg STREQUAL "" OR _ggml_sycl_xmx_sg EQUAL _sg)
            set(_ggml_sycl_xmx_sg ${_sg})
        else()
            set(_ggml_sycl_xmx_sg 0)
        endif()
    endforeach()
    message(STATUS "GGML_SYCL_DEVICE_ARCH: XMX dequant-GEMM sub-group size ${_ggml_sycl_xmx_sg} (0 = off)")
    target_compile_definitions(ggml-sycl PRIVATE GGML_SYCL_XMX_AOT_SG=${_ggml_sycl_xmx_sg})
endif()
