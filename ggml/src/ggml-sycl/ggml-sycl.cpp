//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <assert.h>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <float.h>
#include <limits>
#include <optional>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <stdlib.h>
#include <regex>

#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#endif
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif
#if SYCL_EXT_ONEAPI_VIRTUAL_MEM
#    include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#    include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#    define GGML_SYCL_SUPPORT_VMM
#endif
// beginning in oneDNN 3.12.3, "Enabled matmul and inner product primitives compatibility with SYCL Graph native recording mode on Intel GPUs."
#if GGML_SYCL_DNNL
#    include "dnnl.hpp"
#    include "dnnl_sycl.hpp"
#    include "dnnl_version.h"
#    if (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && (DNNL_VERSION_MINOR > 12 || (DNNL_VERSION_MINOR == 12 && DNNL_VERSION_PATCH >= 3))))
#        define GGML_SYCL_GRAPH_DNNL_SUPPORTED
#    endif
#endif
#include <sycl/half_type.hpp>

#include "ggml.h"
#include "ggml-sycl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-sycl/backend.hpp"
#include "ggml-sycl/bf16mm.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/cpy.hpp"
#include "ggml-sycl/dmmv.hpp"
#include "ggml-sycl/dpas-check.hpp"
#include "ggml-sycl/element_wise.hpp"
#include "ggml-sycl/fused-gemm.hpp"
#include "ggml-sycl/gated_delta_net.hpp"
#include "ggml-sycl/gemm.hpp"
#include "ggml-sycl/layout.hpp"
#include "ggml-sycl/mem.hpp"
#include "ggml-sycl/mmvq.hpp"
#include "ggml-sycl/ops.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml-sycl/quantize.hpp"
#include "ggml-sycl/reorder.hpp"
#include "ggml-sycl/ssm_conv.hpp"
#include "ggml-sycl/sycl_hw.hpp"
#include "ggml-sycl/xmx-compat.hpp"
#include "ggml-sycl/inkling2.hpp"

#define MEM_SIZE_2M	0x00200000
#define MEM_SIZE_1G	0x40000000

static bool g_sycl_loaded = false;
static int g_all_sycl_device_count = -1;
int g_ggml_sycl_debug = 0;
int g_ggml_sycl_dev_debug = 0;
int g_ggml_sycl_enable_optimize = 1;
std::atomic<uint64_t> g_ggml_sycl_reorder_epoch{1};
int g_ggml_sycl_enable_commu_fast = 0;
int g_ggml_sycl_enable_graph = 0;
int g_ggml_sycl_enable_dnn = 1;
int g_ggml_sycl_fa_onednn = 1;
int g_ggml_sycl_fa_onednn_max_kv = 0;
int g_ggml_sycl_enable_mkl_fa = 1;
int g_ggml_sycl_fa_dpas = 1;
int g_ggml_sycl_lightning_indexer = 0;
int g_ggml_sycl_lightning_indexer_xmx_types = GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES_DEFAULT;
int g_ggml_sycl_lightning_indexer_xmx_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_fa_dpas_f16_kv = 0;
int g_ggml_sycl_fa_dpas_q8_0_retile = 0;
int g_ggml_sycl_dpas_check = 1;
int g_ggml_sycl_fa_tile_debug = 0;
int g_ggml_sycl_memtrace = 0;
int g_ggml_sycl_memtrace_step = 64;
int g_ggml_sycl_enable_vmm = 1;
int g_ggml_sycl_enable_fusion = 1;
int g_ggml_sycl_fuse_conv_window = 1;
int g_ggml_sycl_enable_esimd = 1;
int g_ggml_sycl_mmid_esimd = 1;
int g_ggml_sycl_dense_esimd_max_cols = -1;  // -1: per weight type (ggml_sycl_dense_esimd_max_cols)
int64_t g_ggml_sycl_dense_esimd_min_weights = 16 * 1024 * 1024;
int g_ggml_sycl_dense_esimd_gm = 8;
int g_ggml_sycl_dense_esimd_kranges = -1;
int g_ggml_sycl_mmvq_wide = 1;
int g_ggml_sycl_mmvq_max_cols = GGML_SYCL_MMVQ_MAX_COLS_DEFAULT;
int g_ggml_sycl_enable_xmx_esimd = 1;
int g_ggml_sycl_xmx_max_cols = GGML_SYCL_XMX_MAX_COLS_DEFAULT;
int g_ggml_sycl_xmx_glu_max_cols = GGML_SYCL_XMX_GLU_MAX_COLS;
int g_ggml_sycl_prioritize_dmmv = 0;
int g_ggml_sycl_force_mmq = 0;
int g_ggml_sycl_xmx_gather_types = GGML_SYCL_XMX_GATHER_TYPES_DEFAULT;
int g_ggml_sycl_xmx_gather_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_xmx_emulated_hw = 0;
int g_ggml_sycl_mmid_sched = GGML_SYCL_MMID_SCHED_DEVICE;
int g_ggml_sycl_dynamic_precision = GGML_SYCL_DYNAMIC_PRECISION_DEFAULT;
int g_ggml_sycl_dynamic_required_precision = GGML_SYCL_DYNAMIC_PRECISION_F32;
int g_ggml_sycl_gdn_chunked = 1;
static const char * ggml_sycl_dynamic_precision_names[] = { "F16", "BF16", "TF32", "F32" };

// value of a GGML_SYCL_DYNAMIC_PRECISION-style variable; def if unset, abort if invalid
static int ggml_sycl_get_env_precision(const char * name, int def) {
    const char * env = getenv(name);
    if (!env) {
        return def;
    }
    std::string mode(env);
    for (char & c : mode) {
        c = (char) std::toupper((unsigned char) c);
    }
    for (int i = GGML_SYCL_DYNAMIC_PRECISION_F16; i <= GGML_SYCL_DYNAMIC_PRECISION_F32; i++) {
        if (mode == ggml_sycl_dynamic_precision_names[i]) {
            return i;
        }
    }
    GGML_LOG_ERROR("%s: invalid %s=%s, expected F16, BF16, TF32 or F32\n", __func__, name, env);
    GGML_ABORT("invalid %s", name);
}
int g_ggml_sycl_use_async_mem_op = 0;
int g_ggml_sycl_use_async_mem_op_requested = 1;
int g_ggml_sycl_use_level_zero_api = 0;
int g_ggml_sycl_enable_flash_attention = 1;
int g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
int g_ggml_sycl_usm_system = 0;
int g_ggml_sycl_vram_check = 1;
int g_ggml_sycl_enable_host_pinned_mem = 1;
int g_ggml_sycl_host_pinned_mem_2g = 0;
int g_ggml_sycl_upload_staging_slots = 4;
int g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_LEVEL_ZERO;
int g_ggml_sycl_enable_sparse_fa = 0;
int g_ggml_sycl_debug_sparse_fa = 0;
int g_ggml_sycl_sparse_fa_margin = 256;
int g_ggml_sycl_graph_eviction_timeout = 10;
int g_ggml_sycl_graph_record_threshold = 8;

#if GGML_SYCL_DNNL
// ask oneDNN which matmul it picks for a small f16 problem
static bool ggml_sycl_dnnl_detect_optimized_gemm(int device) {
    using dt = dnnl::memory::data_type;

    try {
        const dnnl::memory::dims dims    = { 1, 64, 64 };
        const dnnl::memory::dims strides = { 64 * 64, 64, 1 };

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const auto & q   = dpct::dev_mgr::instance().get_device(device).default_queue();
        const auto   eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        const auto   pd  = dnnl::matmul::primitive_desc(eng,
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f32, strides), attr);

        const std::string impl = pd.impl_info_str();
        if (impl.find("ref") == std::string::npos) {
            return true;
        }

        GGML_LOG_WARN("%s: oneDNN has no optimized matmul for device %d (picks %s), using SYCL kernels\n",
                      __func__, device, impl.c_str());
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: oneDNN matmul probe failed on device %d (%s), using SYCL kernels\n",
                      __func__, device, e.what());
    }

    return false;
}
#endif

// Tensors whose f32 store was elided in the graph being computed. Retiring the context's
// registry entry at the consumer proves the GEMM took the f16 mirror; it does not make the
// f32 bytes readable. The host can still ask for them afterwards -- ggml_backend_sched's
// eval callback (llama-imatrix collects every MUL_MAT's src1 that way), llama-eval-callback,
// a cross-backend split copy -- and those entry points carry a buffer, not a backend
// context, so the record is file-static. Reset when the next graph starts, which is after
// the sched has issued every read of the previous one. Identity match on the tensor (or its
// view base), not on the address: ggml-alloc recycles the range for later tensors.
struct ggml_sycl_elided_f32_entry {
    const ggml_backend_buffer * buffer;
    const ggml_tensor *         tensor;
    const ggml_tensor *         base;
};

static std::vector<ggml_sycl_elided_f32_entry> g_elided_f32_tensors;
static std::mutex                              g_elided_f32_mutex;

static void ggml_sycl_elided_f32_reset() {
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    g_elided_f32_tensors.clear();
}

static const ggml_tensor * ggml_sycl_elided_f32_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static void ggml_sycl_elided_f32_purge_buffer(const ggml_backend_buffer * buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    if (g_elided_f32_tensors.empty()) {
        return;
    }
    g_elided_f32_tensors.erase(
        std::remove_if(g_elided_f32_tensors.begin(), g_elided_f32_tensors.end(),
                       [buffer](const ggml_sycl_elided_f32_entry & e) { return e.buffer == buffer; }),
        g_elided_f32_tensors.end());
}

static void ggml_sycl_elided_f32_purge_struct(const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    if (g_elided_f32_tensors.empty()) {
        return;
    }
    g_elided_f32_tensors.erase(
        std::remove_if(g_elided_f32_tensors.begin(), g_elided_f32_tensors.end(),
                       [t](const ggml_sycl_elided_f32_entry & e) {
                           return e.tensor == t || e.base == t;
                       }),
        g_elided_f32_tensors.end());
}

static void ggml_sycl_elided_f32_purge_overwrite(const ggml_tensor * t, size_t offset, size_t write_span) {
    if (t == nullptr || write_span == 0) {
        return;
    }
    const ggml_tensor * base = ggml_sycl_elided_f32_root(t);
    if (base == nullptr || t->data == nullptr || base->data == nullptr) {
        return;
    }
    const size_t base_offset = (size_t) ((const char *) t->data - (const char *) base->data) + offset;
    if (base_offset != 0 || write_span < ggml_nbytes(base)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    if (g_elided_f32_tensors.empty()) {
        return;
    }
    g_elided_f32_tensors.erase(
        std::remove_if(g_elided_f32_tensors.begin(), g_elided_f32_tensors.end(),
                       [t, base](const ggml_sycl_elided_f32_entry & e) {
                           return e.tensor == t || e.tensor == base || e.base == base;
                       }),
        g_elided_f32_tensors.end());
}

static void ggml_sycl_elided_f32_record(const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    const ggml_tensor * base = ggml_sycl_elided_f32_root(t);
    g_elided_f32_tensors.push_back({ base->buffer, t, base });
}

static void ggml_sycl_elided_f32_host_read_check(const ggml_tensor * t, const char * who) {
    if (t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_elided_f32_mutex);
    if (g_elided_f32_tensors.empty()) {
        return;
    }
    const ggml_tensor *         base = ggml_sycl_elided_f32_root(t);
    const ggml_backend_buffer * buf  = base->buffer;
    for (const ggml_sycl_elided_f32_entry & e : g_elided_f32_tensors) {
        if (e.buffer != nullptr && e.buffer == buf && (e.tensor == t || e.tensor == base || e.base == base)) {
            GGML_ABORT("ggml-sycl: %s reads %s, whose f32 store was elided this graph (its only "
                       "reader took the f16 mirror); set GGML_SYCL_ELIDE_F32=0", who, t->name);
        }
    }
}

// Vector engines per Xe-core, by architecture (nsm counts Xe-cores = CUs / xve):
//   1st-gen Xe : 16 @ SIMD8
//   2nd-gen Xe2:  8 @ SIMD16 (2x throughput per clock)
// BMG-G31 verified on Arc Pro B70; BMG-G21 and Xe2-LPG are also SIMD16/8-engine parts -
// add them here once tested and verified.
static int xve_engines_per_core(gpu_arch arch) {
    return (     (arch == gpu_arch::intel_gpu_bmg_g31)  // Tested and validated
           // || (arch == gpu_arch::intel_gpu_bmg_g21)  // NEEDS testing and validation
           // || (arch == gpu_arch::intel_gpu_lnl_m)    // NEEDS testing and validation
           // || (arch == anything else appropriate)    // NEEDS testing and validation
           ) ? 8 : 16;
}

static ggml_sycl_device_info ggml_sycl_init() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_sycl_init\n");
    ggml_sycl_device_info info = {};

    // Do not hard crash when there exists no SYCL devices.
    // We want to allow the user to use non-SYCL tools when SYCL is compiled (such as llama-quantize)
    try {
        info.device_count = dpct::dev_mgr::instance().device_count();
    } catch (std::exception const &exc) {
        GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
        info.device_count = 0;
    }
    if (info.device_count == 0) {
        GGML_LOG_ERROR("%s: failed to initialize: %s\n", GGML_SYCL_NAME, __func__);
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_SYCL_MAX_DEVICES);

    int64_t total_vram = 0;
    for (int i = 0; i < info.device_count; ++i) {
        dpct::device_info prop;
        auto & device = dpct::dev_mgr::instance().get_device(i);

        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, device)));

#if !defined(GGML_SYCL_SUPPORT_VMM)
        info.devices[i].vmm = 0;
#else
        info.devices[i].vmm = device.has(sycl::aspect::ext_oneapi_virtual_mem);
        if (info.devices[i].vmm) {
            // NB: SYCL's get_mem_granularity always returns the _minimum_ granularity,
            // but the L0 API requires a larger page size for allocs above 2 MiB and
            // rejects non-multiples with UR_RESULT_ERROR_INVALID_VALUE [sic].
            // Here we clamp it to 2 MiB for simplicity, but other devices may require
            // calling zeVirtualMemQueryPageSize or yet unexposed public API.
            const size_t physical_page = 2ull << 20; // 2 MiB
            info.devices[i].vmm_granularity = std::max<size_t>(
                sycl::ext::oneapi::experimental::get_mem_granularity(
                    device, sycl::context(device)),
                physical_page);
        }
#endif

        info.default_tensor_split[i] = total_vram;
        total_vram += prop.get_global_mem_size();

        info.devices[i].cc =
            100 * prop.get_major_version() + 10 * prop.get_minor_version();
        info.devices[i].opt_feature.reorder = device.ext_oneapi_architecture_is(syclex::arch_category::intel_gpu);
#if GGML_SYCL_DNNL
        info.devices[i].opt_feature.onednn_optimized_gemm = ggml_sycl_dnnl_detect_optimized_gemm(i);
#endif
        info.devices[i].smpbo = prop.get_local_mem_size();
        info.devices[i].warp_size = WARP_SIZE;
        info.devices[i].usm_system_support = device.has(sycl::aspect::usm_system_allocations);

#ifdef GGML_SYCL_GRAPH
        info.devices[i].graph_support        = device.has(sycl::aspect::ext_oneapi_limited_graph);
        info.devices[i].graph_update_support = device.has(sycl::aspect::ext_oneapi_graph);
#endif

        info.max_work_group_sizes[i] = prop.get_max_work_group_size();
        const int max_cu = std::max(1, (int) prop.get_max_compute_units());
        info.devices[i].max_wg_per_cu = std::max(1, (int) (info.max_work_group_sizes[i] / max_cu));
        info.devices[i].hw_info = get_device_hw_info(&device);
        // nsm from the LOCAL struct (not ggml_sycl_info()/is_bmg_g31_arch): we are inside
        // ggml_sycl_init(), which initializes that global's static local - re-entering it is UB,
        // and devices[i].hw_info.arch would not be in the global yet anyway.
        info.devices[i].nsm = std::max(1, max_cu / xve_engines_per_core(info.devices[i].hw_info.arch));

        // Only check GPU devices; CPU devices use OpenCL and would otherwise
        // disable Level Zero for the GPUs on systems without ONEAPI_DEVICE_SELECTOR set.
        if (device.is_gpu() && device.default_queue().get_backend() != sycl::backend::ext_oneapi_level_zero) {
            GGML_LOG_WARN("SYCL GPU device %d does not use Level Zero backend, disabling Level Zero memory API\n", i);
            info.ext_oneapi_level_zero = false;
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        if (info.ext_oneapi_level_zero && device.is_gpu() && device.default_queue().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device.default_queue().get_device());
            ze_device_properties_t props = {};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_result_t r = zeDeviceGetProperties(ze_dev, &props);
            if (r == ZE_RESULT_SUCCESS) {
                info.devices[i].l0_device_type_valid = true;
                info.devices[i].l0_discrete_gpu = !(props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
            }
        }
#endif
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //update g_ggml_sycl_use_level_zero_api according to the device support
    g_ggml_sycl_use_level_zero_api =
        info.ext_oneapi_level_zero && g_ggml_sycl_use_level_zero_api;
#endif

    return info;
}

ggml_sycl_device_info & ggml_sycl_info() {
    static ggml_sycl_device_info info = ggml_sycl_init();
    return info;
}

static void print_device_detail(int id, sycl::device &device, std::string device_type) {

    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(
        dpct::get_device_info(prop, device)));

    std::string version;
    version += std::to_string(prop.get_major_version());
    version += ".";
    version += std::to_string(prop.get_minor_version());

    device_type = std::regex_replace(device_type, std::regex("ext_oneapi_"), "");
    std::string name = std::string(prop.get_name());
    name = std::regex_replace(name, std::regex("\\(R\\)"), "");
    name = std::regex_replace(name, std::regex("\\(TM\\)"), "");

    auto global_mem_size = prop.get_global_mem_size()/1000000;
    // The per-work-group local-memory budget, printed. It gates every
    // fused kernel in this backend -- it is read once at init (:222) and
    // compared against a kernel's SLM requirement before the launch
    // (:2620 and cross_entropy_loss.cpp:170), so print it beside GLOBAL
    // memory rather than leave the budget every fusion is sized against
    // inferable only from the source.
    auto local_mem_size = prop.get_local_mem_size()/1000;
    GGML_LOG_INFO("|%2d|%19s|%39s|%7s|%7d|%8d|%5d|%6luM|%6luK|%21s|\n", id, device_type.c_str(),
            name.c_str(), version.c_str(), prop.get_max_compute_units(),
            prop.get_max_work_group_size(), prop.get_max_sub_group_size(),
            global_mem_size, local_mem_size,
            device.get_info<sycl::info::device::driver_version>().c_str());
}

static void print_device_opt_feature(int device_count) {
    GGML_LOG_INFO("SYCL Optimization Feature:\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|Reorder|\n");
    GGML_LOG_INFO(
        "|--|-------------------|-------|\n");
    std::map<std::string, size_t> DeviceNums;
    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      std::string device_type_s = device_type.str();
      device_type_s = std::regex_replace(device_type_s, std::regex("ext_oneapi_"), "");
      GGML_LOG_INFO("|%2d|%19s|%7s|\n", id, device_type_s.c_str(),
        ggml_sycl_info().devices[id].opt_feature.reorder ? "Y": "N");
    }

}
void ggml_backend_sycl_print_sycl_devices() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_print_sycl_devices\n");
    int device_count = 0;
    try {
        device_count = dpct::dev_mgr::instance().device_count();
    } catch (std::exception const &exc) {
        GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
        return;
    }
    std::map<std::string, size_t> DeviceNums;
    GGML_LOG_INFO("Found %d SYCL devices:\n", device_count);

    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |Max    |        |Max  |Global |                     |\n");
    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |compute|Max work|sub  |mem    |local  |                     |\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|                                   "
        "Name|Version|units  |group   |group|size   |mem   |       Driver version|\n");
    GGML_LOG_INFO(
        "|--|-------------------|---------------------------------------|------"
        "-|-------|--------|-----|-------|--------|-------|---------------------|\n");

    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      print_device_detail(id, device, device_type.str());
    }

    print_device_opt_feature(device_count);
    // A build that announces ITSELF. The device table prints normally from a
    // binary that is not provably this one, so it cannot tell builds apart.
    //
    // This line is unique to this build and prints UNCONDITIONALLY, so it cannot
    // be folded away and cannot be absent unless a different binary ran. It is
    // the only instrument in this series that has ever been SEEN to fire.
    //
    //   absent  -> a different binary ran; every measurement taken against it is
    //              measuring the wrong artefact.
    //   present -> this binary ran.
    GGML_LOG_INFO("[BUILD-ID] llamacpp-0318-build-identity\n");
}

static const char* dev2dev_int2str(int dev2dev) {
    if (dev2dev == DEV2DEV_MEMCPY_SYCL) {
        return "SYCL API";
    } else if (dev2dev == DEV2DEV_MEMCPY_L0) {
        return "Level Zero API";
    } else if (dev2dev == DEV2DEV_MEMCPY_FORWARD) {
        return "Host Forward";
    } else {
        return "Unknown";
    }
}

/*
* There are several entry APIs to be called as first function in SYCL backend in different cases.
* It's the first internal function to be called by them in SYCL backend.
* This function is used to do initialize work for the SYCL backend and set the global variables.
*/
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static ze_result_t init_zes() {
    ze_result_t res = zesInit(0);
    if (res != ZE_RESULT_SUCCESS) {
        GGML_SYCL_DEBUG("Warning: [%s] zesInit failed with code %d. Sysman free-memory query be unavailable.\n",
                            __func__, (int) res);
    }
    return res;
}

static ze_result_t get_zes_init_res() {
    static ze_result_t zes_init_res = init_zes();
    GGML_SYCL_DEBUG("[SYCL] call %s: zesInit result: %d\n", __func__, (int) zes_init_res);
    return zes_init_res;
}
#endif

static void initialize_sycl_begining() {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //must be called in initialization stage, before any other Level Zero API calls
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    get_zes_init_res();
#endif
}

static void ggml_check_sycl() try {
    GGML_SYCL_DEBUG("[SYCL] ggml_check_sycl()\n");
    static bool initialized = false;

    if (!initialized) {
        initialize_sycl_begining();

        g_ggml_sycl_debug = ggml_sycl_get_env("GGML_SYCL_DEBUG", 0);
        g_ggml_sycl_dev_debug = ggml_sycl_get_env("GGML_SYCL_DEV_DEBUG", 0);
        g_ggml_sycl_fa_tile_debug = ggml_sycl_get_env("GGML_SYCL_FA_TILE_DEBUG", 0);
        g_ggml_sycl_enable_optimize = ggml_sycl_get_env("GGML_SYCL_ENABLE_OPT", 1);
        g_ggml_sycl_enable_commu_fast = ggml_sycl_get_env("GGML_SYCL_ENABLE_COMMU_FAST", 0);
        g_ggml_sycl_enable_graph = ggml_sycl_get_env("GGML_SYCL_ENABLE_GRAPH", 0);
        g_ggml_sycl_enable_dnn = ggml_sycl_get_env("GGML_SYCL_ENABLE_DNN", 1);
        g_ggml_sycl_fa_onednn = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN", 1);
        g_ggml_sycl_fa_onednn_max_kv = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MAX_KV", 0);
        g_ggml_sycl_enable_mkl_fa = ggml_sycl_get_env("GGML_SYCL_ENABLE_MKL_FA", 1);
        g_ggml_sycl_fa_dpas = ggml_sycl_get_env("GGML_SYCL_FA_DPAS", 1);
        g_ggml_sycl_lightning_indexer = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER", 0);
        g_ggml_sycl_lightning_indexer_xmx_types = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES", GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES_DEFAULT);
        g_ggml_sycl_lightning_indexer_xmx_shapes = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_fa_dpas_f16_kv = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16_KV", 0);
        if (g_ggml_sycl_fa_dpas_f16_kv != 0 && g_ggml_sycl_fa_dpas_f16_kv != 1) {
            GGML_LOG_WARN("GGML_SYCL_FA_DPAS_F16_KV=%d: unsupported, disabling (supported: 0, 1)\n",
                          g_ggml_sycl_fa_dpas_f16_kv);
            g_ggml_sycl_fa_dpas_f16_kv = 0;
        }
        g_ggml_sycl_fa_dpas_q8_0_retile = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_Q8_0_RETILE", 0);
        if (g_ggml_sycl_fa_dpas_q8_0_retile != 0 && g_ggml_sycl_fa_dpas_q8_0_retile != 1) {
            GGML_LOG_WARN("GGML_SYCL_FA_DPAS_Q8_0_RETILE=%d: unsupported, disabling (supported: 0, 1)\n",
                          g_ggml_sycl_fa_dpas_q8_0_retile);
            g_ggml_sycl_fa_dpas_q8_0_retile = 0;
        }
        if (!g_ggml_sycl_fa_dpas) {
            // the F16-KV / q8_0-retile arms apply only when the DPAS path is active
            g_ggml_sycl_fa_dpas_f16_kv = 0;
            g_ggml_sycl_fa_dpas_q8_0_retile = 0;
        }
        g_ggml_sycl_dpas_check = ggml_sycl_get_env("GGML_SYCL_DPAS_CHECK", 1);
        g_ggml_sycl_memtrace = ggml_sycl_get_env("GGML_SYCL_MEMTRACE", 0);
        g_ggml_sycl_memtrace_step = ggml_sycl_get_env("GGML_SYCL_MEMTRACE_STEP", 64);
        g_ggml_sycl_enable_vmm = ggml_sycl_get_env("GGML_SYCL_ENABLE_VMM", 1);
        g_ggml_sycl_enable_fusion = ggml_sycl_get_env("GGML_SYCL_ENABLE_FUSION", 1);
        g_ggml_sycl_fuse_conv_window = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_WINDOW", 1);
        g_ggml_sycl_enable_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_ESIMD", 1);
        g_ggml_sycl_mmid_esimd = ggml_sycl_get_env("GGML_SYCL_MMID_ESIMD", 1);
        g_ggml_sycl_dense_esimd_max_cols =
            getenv("GGML_SYCL_DENSE_ESIMD_MAX_COLS") ? ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_MAX_COLS", 0) : -1;
        g_ggml_sycl_dense_esimd_min_weights = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS", 16 * 1024 * 1024);
        g_ggml_sycl_dense_esimd_gm = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_GM", 8);
        g_ggml_sycl_dense_esimd_kranges = ggml_sycl_get_env("GGML_SYCL_DENSE_ESIMD_KRANGES", -1);
        g_ggml_sycl_mmvq_wide = ggml_sycl_get_env("GGML_SYCL_MMVQ_WIDE", 1);
        g_ggml_sycl_mmvq_max_cols =
            std::max(-1, ggml_sycl_get_env("GGML_SYCL_MMVQ_MAX_COLS", GGML_SYCL_MMVQ_MAX_COLS_DEFAULT));
        g_ggml_sycl_bf16mm = ggml_sycl_get_env("GGML_SYCL_BF16MM", 1);
        g_ggml_sycl_enable_xmx_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_XMX_ESIMD", 1);
        g_ggml_sycl_xmx_max_cols = std::max(0, ggml_sycl_get_env("GGML_SYCL_XMX_MAX_COLS", GGML_SYCL_XMX_MAX_COLS_DEFAULT));
        g_ggml_sycl_xmx_glu_max_cols =
            std::clamp(ggml_sycl_get_env("GGML_SYCL_XMX_GLU_MAX_COLS", GGML_SYCL_XMX_GLU_MAX_COLS), 0, GGML_SYCL_XMX_GLU_MAX_COLS);
        g_ggml_sycl_prioritize_dmmv = ggml_sycl_get_env("GGML_SYCL_PRIORITIZE_DMMV", 0);
        g_ggml_sycl_force_mmq = ggml_sycl_get_env("GGML_SYCL_FORCE_MMQ", 0);
        g_ggml_sycl_graph_eviction_timeout = ggml_sycl_get_env("GGML_SYCL_GRAPH_EVICTION_TIMEOUT", 10);
        g_ggml_sycl_graph_record_threshold = std::max(1, ggml_sycl_get_env("GGML_SYCL_GRAPH_RECORD_THRESHOLD", 8));
        g_ggml_sycl_xmx_gather_types = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_TYPES", GGML_SYCL_XMX_GATHER_TYPES_DEFAULT);
        g_ggml_sycl_mmid_sched = ggml_sycl_get_env("GGML_SYCL_MMID_SCHED", GGML_SYCL_MMID_SCHED_DEVICE) & 3;
        g_ggml_sycl_xmx_gather_shapes = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_xmx_emulated_hw = ggml_sycl_get_env("GGML_SYCL_XMX_EMULATED_HW", 0);
        if (g_ggml_sycl_xmx_emulated_hw != 0 && !ggml_sycl_xmx::emulated) {
            // the emulated architectures' instructions would run on this device's XMX and compute garbage
            GGML_LOG_WARN("GGML_SYCL_XMX_EMULATED_HW=%d is ignored: it needs a build with GGML_SYCL_XMX_EMULATION\n",
                          g_ggml_sycl_xmx_emulated_hw);
            g_ggml_sycl_xmx_emulated_hw = 0;
        }
        g_ggml_sycl_dynamic_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_DEFAULT);
        g_ggml_sycl_dynamic_required_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_REQUIRED_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_F32);
        g_ggml_sycl_gdn_chunked = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNKED", 1);
        {
            // per-device choices that depend on the variables above
            ggml_sycl_device_info & info = ggml_sycl_info();
            for (int i = 0; i < info.device_count; ++i) {
                sycl_device_info & dev = info.devices[i];
                dev.gdn_xmx_combo      = ggml_sycl_gdn_xmx_combo(dpct::dev_mgr::instance().get_device(i));
                // the fused GEMM core uses the Xe2 DPAS shape
                dev.gdn_fused_core     = g_ggml_sycl_enable_esimd && ggml_sycl_xmx_supports_arch(dev.hw_info.arch);
            }
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        g_ggml_sycl_use_level_zero_api = ggml_sycl_get_env("GGML_SYCL_USE_LEVEL_ZERO_API", 1);
#else
        g_ggml_sycl_use_level_zero_api = 0;
#endif
        g_ggml_sycl_dev2dev_memcpy = ggml_sycl_get_env("GGML_SYCL_DEV2DEV_MEMCPY", DEV2DEV_MEMCPY_SYCL);
        g_ggml_sycl_get_mem_api = ggml_sycl_get_env("GGML_SYCL_GET_MEM_API", MEMORY_API_TYPE_LEVEL_ZERO);
        if (g_ggml_sycl_use_level_zero_api == 0) {
            g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
            g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_SYCL;
        }

#ifdef SYCL_FLASH_ATTN
        g_ggml_sycl_enable_flash_attention = ggml_sycl_get_env("GGML_SYCL_ENABLE_FLASH_ATTN", 1);
#else
        g_ggml_sycl_enable_flash_attention = 0;
#endif

        g_ggml_sycl_usm_system = ggml_sycl_get_env("GGML_SYCL_USM_SYSTEM", 0);
        // GGML_SYCL_BMG_VRAM_CHECK is the former name
        g_ggml_sycl_vram_check =
            ggml_sycl_get_env("GGML_SYCL_VRAM_CHECK", ggml_sycl_get_env("GGML_SYCL_BMG_VRAM_CHECK", 1));
        g_ggml_sycl_enable_host_pinned_mem =
            ggml_sycl_get_env("GGML_SYCL_ENABLE_HOST_PINNED_MEM", 1);

        g_ggml_sycl_host_pinned_mem_2g =
            ggml_sycl_get_env("GGML_SYCL_HOST_PINNED_MEM_2G", 0) & g_ggml_sycl_enable_host_pinned_mem;
        g_ggml_sycl_upload_staging_slots = std::max(0, ggml_sycl_get_env("GGML_SYCL_UPLOAD_STAGING_SLOTS", 4));

        g_ggml_sycl_enable_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 0);
        g_ggml_sycl_debug_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);
        g_ggml_sycl_sparse_fa_margin = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);

        GGML_SYCL_DEBUG("[SYCL] call ggml_check_sycl\n");

        GGML_LOG_INFO("Build with Macros:\n");
#if GGML_SYCL_DNNL
        GGML_LOG_INFO("  GGML_SYCL_DNNL: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_DNNL: no\n");
#endif

#if defined(GGML_SYCL_F16)
        GGML_LOG_INFO("  GGML_SYCL_F16: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_F16: no\n");
#endif

#if defined(GGML_SYCL_XMX_EMULATION)
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: yes (dpas and joint_matrix in software, slow)\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_XMX)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: no\n");
#endif

#if defined(GGML_SYCL_GRAPH)
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no\n");
#endif
#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: no\n");
#endif

        //Print the running environment variables for SYCL backend
        GGML_LOG_INFO("Running with Environment Variables:\n");
        GGML_LOG_INFO("  GGML_SYCL_DEBUG: %d\n", g_ggml_sycl_debug);
        GGML_LOG_INFO("  GGML_SYCL_DEV_DEBUG: %d\n", g_ggml_sycl_dev_debug);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s)\n", g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s)\n", g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#else
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#endif

#if GGML_SYCL_DNNL
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: %d\n", g_ggml_sycl_enable_dnn);
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: DNN disabled by compile flag\n");
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#endif
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN_MAX_KV: %d\n", g_ggml_sycl_fa_onednn_max_kv);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_MKL_FA: %d\n", g_ggml_sycl_enable_mkl_fa);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS: %d\n", g_ggml_sycl_fa_dpas);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER: %d\n", g_ggml_sycl_lightning_indexer);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES: %d\n", g_ggml_sycl_lightning_indexer_xmx_types);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES: %d\n", g_ggml_sycl_lightning_indexer_xmx_shapes);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS_F16_KV: %d\n", g_ggml_sycl_fa_dpas_f16_kv);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS_Q8_0_RETILE: %d\n", g_ggml_sycl_fa_dpas_q8_0_retile);
        GGML_LOG_INFO("  GGML_SYCL_DPAS_CHECK: %d\n", g_ggml_sycl_dpas_check);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE: %d\n", g_ggml_sycl_memtrace);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE_STEP: %d\n", g_ggml_sycl_memtrace_step);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_COMMU_FAST: %d\n", g_ggml_sycl_enable_commu_fast);
#ifdef SYCL_FLASH_ATTN
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d\n", g_ggml_sycl_enable_flash_attention);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d disabled by compile flag\n",
            g_ggml_sycl_enable_flash_attention);
#endif

#ifdef GGML_SYCL_GRAPH
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: %d\n", g_ggml_sycl_enable_graph);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_EVICTION_TIMEOUT: %d\n", g_ggml_sycl_graph_eviction_timeout);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_RECORD_THRESHOLD: %d\n", g_ggml_sycl_graph_record_threshold);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: graph disabled by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_OPT: %d\n", g_ggml_sycl_enable_optimize);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_TYPES: %d\n", g_ggml_sycl_xmx_gather_types);
        GGML_LOG_INFO("  GGML_SYCL_MMID_SCHED: %d\n", g_ggml_sycl_mmid_sched);
        GGML_LOG_INFO("  GGML_SYCL_MMID_ESIMD: %d\n", g_ggml_sycl_mmid_esimd);
        if (g_ggml_sycl_dense_esimd_max_cols < 0) {
            GGML_LOG_INFO("  GGML_SYCL_DENSE_ESIMD_MAX_COLS: per weight type\n");
        } else {
            GGML_LOG_INFO("  GGML_SYCL_DENSE_ESIMD_MAX_COLS: %d\n", g_ggml_sycl_dense_esimd_max_cols);
        }
        GGML_LOG_INFO("  GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS: %lld\n", (long long) g_ggml_sycl_dense_esimd_min_weights);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_SHAPES: %d\n", g_ggml_sycl_xmx_gather_shapes);
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATED_HW: %d\n", g_ggml_sycl_xmx_emulated_hw);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_precision]);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_required_precision]);
        GGML_LOG_INFO("  GGML_SYCL_GDN_CHUNKED: %d\n", g_ggml_sycl_gdn_chunked);

#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: %d\n", g_ggml_sycl_enable_vmm);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: virtual memory extension is not available\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FUSION: %d\n", g_ggml_sycl_enable_fusion);
        GGML_LOG_INFO("  GGML_SYCL_UPLOAD_STAGING_SLOTS: %d\n", g_ggml_sycl_upload_staging_slots);

#if defined(__INTEL_LLVM_COMPILER)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d\n", g_ggml_sycl_enable_esimd);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d disabled by compile flag\n", g_ggml_sycl_enable_esimd);
#endif
        // The reordered-ESIMD DMMV work-group width, reported here rather than only at
        // the first ESIMD launch: with GGML_SYCL_ENABLE_ESIMD=0, a non-K-quant model, or
        // any run that never reaches decode, the launch-time line never prints, and a
        // sweep arm that silently did nothing would have no line to read.
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
        ggml_sycl_dmmv_esimd_wg_size_report();
#else
        GGML_LOG_INFO("  GGML_SYCL_DMMV_ESIMD_WG_SIZE: ESIMD DMMV disabled by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_MMVQ_WIDE: %d\n", g_ggml_sycl_mmvq_wide);
        GGML_LOG_INFO("  GGML_SYCL_MMVQ_MAX_COLS: %d\n", g_ggml_sycl_mmvq_max_cols);
        GGML_LOG_INFO("  GGML_SYCL_BF16MM: %d\n", g_ggml_sycl_bf16mm);

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_XMX_ESIMD: %d\n", g_ggml_sycl_enable_xmx_esimd);
        GGML_LOG_INFO("  GGML_SYCL_XMX_MAX_COLS: %d\n", g_ggml_sycl_xmx_max_cols);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GLU_MAX_COLS: %d\n", g_ggml_sycl_xmx_glu_max_cols);

        GGML_LOG_INFO("  GGML_SYCL_PRIORITIZE_DMMV: %d\n", g_ggml_sycl_prioritize_dmmv);
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ (env): %d\n", g_ggml_sycl_force_mmq);

        g_ggml_sycl_use_async_mem_op_requested = ggml_sycl_get_env("GGML_SYCL_USE_ASYNC_MEM_OP", 1);
        GGML_LOG_INFO("  GGML_SYCL_USE_ASYNC_MEM_OP: %d\n", g_ggml_sycl_use_async_mem_op_requested);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: %d\n", g_ggml_sycl_use_level_zero_api);
#else
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: Disable Level Zero API usage by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_USM_SYSTEM: %d\n", g_ggml_sycl_usm_system);
        GGML_LOG_INFO("  GGML_SYCL_VRAM_CHECK: %d\n", g_ggml_sycl_vram_check);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_HOST_PINNED_MEM: %d\n", g_ggml_sycl_enable_host_pinned_mem);
        GGML_LOG_INFO("  GGML_SYCL_HOST_PINNED_MEM_2G: %d\n", g_ggml_sycl_host_pinned_mem_2g);

        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA: %d\n", g_ggml_sycl_enable_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\n", g_ggml_sycl_debug_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_MARGIN: %d\n", g_ggml_sycl_sparse_fa_margin);

        try {
            g_all_sycl_device_count = dpct::dev_mgr::instance().device_count();
        } catch (std::exception const &exc) {
            GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
            g_all_sycl_device_count = 0;
            initialized = true;
            g_sycl_loaded = false;
            return;
        }
        GGML_ASSERT(g_all_sycl_device_count <= GGML_SYCL_MAX_DEVICES);
#ifdef GGML_SYCL_GRAPH
        if (g_ggml_sycl_enable_graph) {
            for (int i = 0; i < g_all_sycl_device_count; ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_limited_graph)) {
                    GGML_LOG_WARN("SYCL device %d does not support SYCL graphs\n", i);
                }
            }
        }

        // Async USM allocation/free is also useful outside the graph path: it avoids the host waits in the reorder
        // staging path while preserving queue ordering semantics. Graph support still depends on the extension being
        // available, but it no longer needs to control the non-graph fast path.
#if SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
        g_ggml_sycl_use_async_mem_op = g_ggml_sycl_use_async_mem_op_requested || g_ggml_sycl_enable_graph;
        if (g_ggml_sycl_use_async_mem_op) {
            for (int i = 0; i < g_all_sycl_device_count; ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_async_memory_alloc)) {
                    g_ggml_sycl_use_async_mem_op = 0;
                    break;
                }
            }
        }
#endif
#endif

        initialized = true;
        g_sycl_loaded = true;
        ggml_backend_sycl_print_sycl_devices();
    }
}
catch (std::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/*
device_index: device index from 0 to n (continue numbers).
    It is used for device select/set in SYCL backend internal data structure.
*/
inline void check_allow_gpu_index(const int device_index) {
  if (device_index < 0 || device_index >= ggml_sycl_info().device_count) {
    GGML_ABORT(
        "%s error: device_index:%d is out of range: [0-%d]",
        __func__,
        device_index,
        ggml_sycl_info().device_count - 1);
  }
}

GGML_API void ggml_backend_sycl_get_gpu_list(int *id_list, int max_len) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_gpu_list\n");
    for(int i=0;i<max_len;i++) id_list[i] = -1;

    for (int i=0;i< ggml_sycl_info().device_count;i++){
        if (i>=max_len) break;
        id_list[i] = i;
    }
    return;
}
catch (std::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void free_aligned_mem_host(void * memblock) {
#ifdef _WIN32
    _aligned_free(memblock);
#else
    free(memblock);
#endif
}

// sycl buffer

struct ggml_backend_sycl_buffer_context {
    // pinned staging for uploads; the host fills one slot while the previous one transfers
    static constexpr size_t staging_slot_size = 8*1024*1024;

    struct host_staging {
        void * data = nullptr;
        std::vector<sycl::event> events;
        std::vector<bool> submitted;
        int next = 0;
    };

    int device;
    void * dev_ptr = nullptr;
    queue_ptr stream;
    std::string name;
    optimize_feature opt_feature;
    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    host_staging staging;
    bool is_usm_system;

    ggml_backend_sycl_buffer_context(int device, void * dev_ptr, queue_ptr stream, bool is_usm_system) :
        device(device), dev_ptr(dev_ptr), stream(stream), is_usm_system(is_usm_system) {
            check_allow_gpu_index(device);
            name = (GGML_SYCL_NAME + std::to_string(device));
            opt_feature = ggml_sycl_info().devices[device].opt_feature;
        }

    // waits for every queued upload, then releases the pinned block
    void drop_host_staging() {
        for (size_t i = 0; i < staging.submitted.size(); ++i) {
            if (staging.submitted[i]) {
                staging.events[i].wait_and_throw();
                staging.submitted[i] = false;
            }
        }
        if (staging.data != nullptr) {
            sycl::free(staging.data, *stream);
            staging.data = nullptr;
        }
    }

    ~ggml_backend_sycl_buffer_context() {
        drop_host_staging();
        if (dev_ptr != nullptr) {
            ggml_sycl_set_device(device);
            if (is_usm_system)
                free_aligned_mem_host(dev_ptr);
            else
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(dev_ptr, *stream)));
        }

        //release extra used by tensors
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra);
        }

    }
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft);

static bool ggml_backend_buffer_is_sycl(ggml_backend_buffer_t buffer) {
    return buffer->buft->iface.get_name == ggml_backend_sycl_buffer_type_get_name;
}

static void
ggml_backend_sycl_buffer_free_buffer(ggml_backend_buffer_t buffer) try {
    ggml_sycl_elided_f32_purge_buffer(buffer);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);

    // a freed allocation's address can be recycled for a different cache with a
    // different segment size; stale registry entries would mislabel its layout
    ggml_sycl_kv_reorder_purge_range((const void *) ctx->dev_ptr, buffer->size);

    delete ctx;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void * ggml_backend_sycl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status
ggml_backend_sycl_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                     ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    ggml_sycl_elided_f32_purge_struct(tensor);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    // a compute buffer copy of a host weight (e.g. -ncmoe experts offloaded for prompt processing) is
    // refilled in the normal layout before every run, so reordering it is wasted work
    if (g_ggml_sycl_enable_optimize && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // set reorder extra buffer based on supported type
        switch (tensor->type) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_MXFP4:{
                ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
                tensor->extra                 = extra;
                ctx->tensor_extras.push_back(extra);
                break;
            }
            default:
                break;
        }
    }

    if (ggml_is_quantized(tensor->type)) {
        // initialize padding to 0 to avoid possible NaN values
        size_t original_size = ggml_nbytes(tensor);
        size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size && tensor->view_src == nullptr) {
            SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream->memset(
                (char *)tensor->data + original_size, 0,
                padded_size - original_size).wait()));
        }
    }
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Host to device tensor copies go through pinned staging memory. The driver copies
// from pageable host memory at 0.06-10 GB/s depending on the copy size
// (Arc Pro B70, Level Zero: ~9 GB/s up to 64 MiB, erratic above that), while a
// DMA from pinned memory runs at 27 GB/s. Chunking through two pinned halves
// overlaps the host memcpy with the DMA of the previous chunk.
//
// This also keeps the mmap() workaround below: the driver never sees the caller's
// pointer, only the staging buffer.
struct ggml_sycl_host_staging {
    static constexpr size_t chunk_size = 32 * 1024 * 1024;

    std::mutex mutex;
    char * buf = nullptr; // 2 * chunk_size, allocated on first use, lives for the process

    char * half(size_t i, sycl::queue & q) {
        if (buf == nullptr) {
            // honor the escape hatch: every other pinned-host path in this backend is
            // gated on the same flag (pinned allocations misbehave on some systems)
            if (g_ggml_sycl_enable_host_pinned_mem) {
                buf = (char *) sycl::malloc_host(2 * chunk_size, q);
            }
            if (buf == nullptr) {
                // chunked copies still stay inside the fast regime of the driver's
                // pageable path, so this fallback is only modestly slower
                buf = (char *) malloc(2 * chunk_size);
                GGML_ASSERT(buf != nullptr && "failed to allocate host staging memory");
            }
        }
        return buf + (i & 1) * chunk_size;
    }
};

static ggml_sycl_host_staging g_sycl_host_staging[GGML_SYCL_MAX_DEVICES];

static void ggml_sycl_copy_host_to_device(int device, sycl::queue & q, char * dst, const char * src, size_t size) {
    auto & st = g_sycl_host_staging[device];
    std::lock_guard<std::mutex> lock(st.mutex);

    sycl::event ev[2];
    for (size_t off = 0, i = 0; off < size; off += st.chunk_size, ++i) {
        const size_t n = std::min(st.chunk_size, size - off);
        char * s = st.half(i, q);
        if (i >= 2) {
            ev[i & 1].wait(); // the DMA that last read this half
        }
        memcpy(s, src + off, n);
        ev[i & 1] = q.memcpy(dst + off, s, n);
    }
    q.wait();
}

static void ggml_sycl_prepare_tensor_overwrite(ggml_tensor * tensor, size_t offset, size_t write_span,
                                               bool full_contiguous_write, dpct::queue_ptr stream,
                                               ggml_tensor_extra_gpu * extra) {
    if (!extra || !extra->optimized_feature.reorder.load(std::memory_order_acquire) || write_span == 0) {
        return;
    }
    ggml_tensor * root        = ggml_sycl_reorder_root(tensor);
    const size_t  base_offset = (size_t) ((const char *) tensor->data - (const char *) root->data) + offset;
    if (full_contiguous_write && base_offset == 0 && write_span >= ggml_nbytes(root)) {
        ggml_sycl_set_reorder_state(extra, false);
        return;
    }
    if (!ggml_sycl_unreorder_device_raw(root->type, (uint8_t *) root->data, root->ne[2], root->nb[2],
                                        ggml_nbytes(root), stream)) {
        GGML_ABORT("%s: failed to un-reorder tensor before partial overwrite\n", __func__);
    }
    ggml_sycl_set_reorder_state(extra, false);
}

static void ggml_backend_sycl_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_sycl_elided_f32_purge_overwrite(tensor, offset, size);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);

    ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();

    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(ctx->device)));
    ggml_sycl_prepare_tensor_overwrite(tensor, offset, size, /*full_contiguous_write=*/true, stream, extra);
    // Note: the data is copied to a host buffer first, then to the device. It's workaround for mmap() issue on PVC GPU.
    // This function will be called during load model from disk.
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_copy_host_to_device(ctx->device, *stream, (char *) tensor->data + offset, (const char *) data, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Copy n_copies rows in one call. -sm tensor uploads split weights this way; the generic fallback does one set_tensor per row.
static void ggml_backend_sycl_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                   const void * data, size_t offset, size_t size,
                                                   size_t n_copies, size_t stride_tensor,
                                                   size_t stride_data) try {
    if (n_copies > 0 && size > 0 && stride_tensor == size) {
        ggml_sycl_elided_f32_purge_overwrite(tensor, offset, n_copies * size);
    }
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    const char * src = (const char *) data;
    ggml_sycl_set_device(ctx->device);

    ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();

    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(ctx->device)));
    if (n_copies > 0 && size > 0) {
        const bool   full_span  = stride_tensor == size;
        const size_t write_span = n_copies * size;
        ggml_sycl_prepare_tensor_overwrite(tensor, offset, write_span, full_span, stream, extra);
    }

    // Rows are uploaded one at a time; the copy path stages and chunks internally.
    for (size_t i = 0; i < n_copies; ++i) {
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_copy_host_to_device(
            ctx->device, *stream, (char *) tensor->data + offset + i * stride_tensor, src + i * stride_data, size)));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_elided_f32_host_read_check(tensor, __func__);

    ggml_sycl_set_device(ctx->device);
    auto stream = dpct::dev_mgr::instance().get_device(ctx->device).default_queue();

    const ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(ctx->device)));

    if (extra && extra->optimized_feature.reorder.load(std::memory_order_acquire) && size > 0) {
        const size_t base_offset = (size_t) ((const char *) tensor->data - (const char *) root->data) + offset;
        const size_t root_bytes  = ggml_nbytes(root);
        const size_t canon_size  = base_offset < root_bytes ? std::min(size, root_bytes - base_offset) : 0;
        if (canon_size > 0) {
            ggml_sycl_unreorder_host_range(root, base_offset, data, canon_size, &stream);
        }
        if (canon_size < size) {
            SYCL_CHECK(CHECK_TRY_ERROR(
                stream.memcpy((char *) data + canon_size, (const char *) tensor->data + offset + canon_size,
                              size - canon_size)
                    .wait()));
        }
        return;
    }

    SYCL_CHECK(CHECK_TRY_ERROR(
        stream.memcpy(data, (const char *)tensor->data + offset, size)
            .wait()));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static bool ggml_sycl_is_l0_discrete_gpu(int device) {
    return ggml_sycl_info().devices[device].l0_discrete_gpu;
}
#endif

static void memcpy_host_forward(sycl::queue &q_dst, sycl::queue &q_src, void *ptr_dst,
                         const void *ptr_src, size_t size) {
    char *host_buf = (char *)malloc(size);
    if (host_buf == nullptr) {
        GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory for host staging\n", __func__, size);
        GGML_ABORT("fatal error");
    }
    q_src.memcpy(host_buf, (const char *)ptr_src, size).wait();
    q_dst.memcpy((char *)ptr_dst, host_buf, size).wait();
    free(host_buf);
}

static bool ensure_peer_access(int device_dst, sycl::device dst_dev,
                               int device_src, const sycl::device & src_dev) {
    if (device_dst == device_src) {
        return true;
    }
    GGML_ASSERT(device_dst >= 0 && device_dst < GGML_SYCL_MAX_DEVICES);
    GGML_ASSERT(device_src >= 0 && device_src < GGML_SYCL_MAX_DEVICES);

    enum peer_state : uint8_t {
        unknown = 0,
        enabled = 1,
        unsupported = 2,
    };
    static std::mutex mutex;
    static std::atomic<uint8_t> states[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_DEVICES] = {};

    const uint8_t cached = states[device_dst][device_src].load(std::memory_order_acquire);
    if (cached != peer_state::unknown) {
        return cached == peer_state::enabled;
    }

    std::lock_guard<std::mutex> lock(mutex);
    const uint8_t current = states[device_dst][device_src].load(std::memory_order_relaxed);
    if (current != peer_state::unknown) {
        return current == peer_state::enabled;
    }
    if (!dst_dev.ext_oneapi_can_access_peer(src_dev, sycl::ext::oneapi::peer_access::access_supported)) {
        states[device_dst][device_src].store(peer_state::unsupported, std::memory_order_release);
        return false;
    }
    try {
        dst_dev.ext_oneapi_enable_peer_access(src_dev);
        states[device_dst][device_src].store(peer_state::enabled, std::memory_order_release);
    } catch (const sycl::exception & exc) {
        if (exc.code() == sycl::errc::invalid) {
            states[device_dst][device_src].store(peer_state::enabled, std::memory_order_release);
        } else {
            GGML_LOG_WARN("%s: ext_oneapi_enable_peer_access(%d -> %d) failed (%s), falling back\n",
                          __func__, device_src, device_dst, exc.what());
            states[device_dst][device_src].store(peer_state::unsupported, std::memory_order_release);
            return false;
        }
    }
    return true;
}

static void dev2dev_memcpy(int device_dst, sycl::queue &q_dst, int device_src, sycl::queue &q_src, void *ptr_dst,
                    const void *ptr_src, size_t size) {

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_L0) {
        // Use Level Zero direct copy for dGPU-to-dGPU transfers.
        const bool l0_copy_supported =
            ggml_sycl_is_l0_discrete_gpu(device_dst) && ggml_sycl_is_l0_discrete_gpu(device_src);
        if (g_ggml_sycl_use_level_zero_api && l0_copy_supported) {
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_context());
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_device());
            ze_command_queue_desc_t cq_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0,
                                            0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
            ze_command_list_handle_t cl;
            ze_result_t r = zeCommandListCreateImmediate(ze_ctx, ze_dev, &cq_desc, &cl);
            if (r == ZE_RESULT_SUCCESS) {
                GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by L0\n");
                r = zeCommandListAppendMemoryCopy(cl, ptr_dst, ptr_src, size, nullptr, 0, nullptr);
                zeCommandListDestroy(cl);
                if (r == ZE_RESULT_SUCCESS) {
                    return;
                }
            }
        }
    }
#endif

    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL) {
        if (ensure_peer_access(device_dst, q_dst.get_device(), device_src, q_src.get_device())) {
            GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by SYCL\n");
            SYCL_CHECK(CHECK_TRY_ERROR(q_dst.memcpy(ptr_dst, ptr_src, size).wait()));
            return;
        }
    }

    // Host-staged copy
    if(g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_FORWARD) {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for setting GGML_SYCL_DEV2DEV_MEMCPY=2\n");
    } else {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for SYCL/L0 fallback\n");
    }
    memcpy_host_forward(q_dst, q_src, ptr_dst, ptr_src, size);
}

static bool
ggml_backend_sycl_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                    const ggml_tensor *src,
                                    ggml_tensor *dst) try {
    bool is_cpy_supported = ggml_backend_buffer_is_sycl(src->buffer);
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    ggml_sycl_elided_f32_host_read_check(src, __func__);
    if (is_cpy_supported) {
        ggml_backend_sycl_buffer_context * src_ctx = (ggml_backend_sycl_buffer_context *)src->buffer->context;
        ggml_backend_sycl_buffer_context * dst_ctx = (ggml_backend_sycl_buffer_context *)dst->buffer->context;

        ggml_sycl_set_device(src_ctx->device);
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(src_ctx->device)));
        ggml_sycl_set_device(dst_ctx->device);
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(dst_ctx->device)));
        /*
        DPCT1009:200: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */

        queue_ptr stream_dst = dst_ctx->stream;
        queue_ptr stream_src = src_ctx->stream;
        size_t size = ggml_nbytes(src);

        const auto copy = [&]() {
            // dev2dev_memcpy is for two devices, its Level Zero path can hang on a copy within one device
            if (src_ctx->device == dst_ctx->device) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->memcpy(dst->data, src->data, size).wait()));
                return;
            }
            //todo. it's dirty solutino to walkaroud known issue:device2device cross GPUs.
            dev2dev_memcpy(dst_ctx->device, *stream_dst, src_ctx->device, *stream_src, dst->data, src->data, size);
        };

        const ggml_tensor * src_root = ggml_sycl_reorder_root(src);
        ggml_tensor *       dst_root = ggml_sycl_reorder_root(dst);
        const auto * src_extra = static_cast<const ggml_tensor_extra_gpu *>(src_root ? src_root->extra : nullptr);
        auto *       dst_extra = static_cast<ggml_tensor_extra_gpu *>(dst_root ? dst_root->extra : nullptr);

        std::unique_lock<std::mutex> lock_src;
        std::unique_lock<std::mutex> lock_dst;
        if (src_extra && dst_extra && src_extra != dst_extra) {
            std::lock(src_extra->reorder_mutex, dst_extra->reorder_mutex);
            lock_src = std::unique_lock<std::mutex>(src_extra->reorder_mutex, std::adopt_lock);
            lock_dst = std::unique_lock<std::mutex>(dst_extra->reorder_mutex, std::adopt_lock);
        } else if (src_extra) {
            lock_src = std::unique_lock<std::mutex>(src_extra->reorder_mutex);
        } else if (dst_extra) {
            lock_dst = std::unique_lock<std::mutex>(dst_extra->reorder_mutex);
        }

        const bool src_reordered =
            src_extra && src_extra->optimized_feature.reorder.load(std::memory_order_acquire);
        if (src_reordered) {
            if (src_root != src || dst_root != dst || src->type != dst->type || size != ggml_nbytes(dst)) {
                return false;
            }
            const bool keep_reorder =
                dst_extra != nullptr && dst_ctx->opt_feature.reorder && g_ggml_sycl_enable_optimize &&
                ggml_are_same_shape(src, dst) && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
                src->ne[2] == dst->ne[2] && src->nb[2] == dst->nb[2] && ((uintptr_t) dst->data % 16 == 0);
            copy();
            if (keep_reorder) {
                ggml_sycl_set_reorder_state(dst_extra, true);
            } else {
                if (!ggml_sycl_unreorder_device_raw(dst->type, (uint8_t *) dst->data, src->ne[2], src->nb[2], size,
                                                    stream_dst)) {
                    GGML_ABORT("%s: failed to un-reorder destination tensor\n", __func__);
                }
                ggml_sycl_set_reorder_state(dst_extra, false);
            }
            ggml_sycl_elided_f32_purge_overwrite(dst, 0, size);
            return true;
        }

        ggml_sycl_prepare_tensor_overwrite(dst, 0, size, /*full_contiguous_write=*/true, stream_dst, dst_extra);

        copy();

//todo, it's known issue：error in device2device cross GPUs. reused when the issue is fixed. DON"T remove
#if 0
        SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy(
            (char *)dst->data, (const char *)src->data, size).wait()));

        /*
        DPCT1009:201: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
#endif
        ggml_sycl_elided_f32_purge_overwrite(dst, 0, size);
        return true;
    }
    return false;
    GGML_UNUSED(buffer);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_buffer_clear(ggml_backend_buffer_t buffer,
                                           uint8_t value) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, buffer->size);
    ggml_sycl_elided_f32_purge_buffer(buffer);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    ggml_sycl_set_device(ctx->device);
    queue_ptr stream = ctx->stream;
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(ctx->device)));

    for (ggml_tensor_extra_gpu * extra : ctx->tensor_extras) {
        if (extra) {
            std::lock_guard<std::mutex> lock(extra->reorder_mutex);
            ggml_sycl_set_reorder_state(extra, false);
        }
    }

    constexpr size_t MAX_CHUNK = 2ULL << 30;  // 2 GiB
    for (size_t off = 0; off < buffer->size; off += MAX_CHUNK) {
        size_t chunk = std::min(buffer->size - off, MAX_CHUNK);
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memset(static_cast<char*>(ctx->dev_ptr) + off, value, chunk)
                .wait()
        ));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                   size_t offset, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu value=%u\n", size, offset, value);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    SYCL_CHECK(ggml_sycl_set_device(ctx->device));
    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    if (size == 0) {
        return;  // Nothing to do
    }
    if (tensor->data == nullptr) {
        GGML_ABORT("Error: Tensor data pointer is null.\n");
    }
    ggml_sycl_elided_f32_purge_overwrite(tensor, offset, size);
    ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();
    SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_wait_device_queues(ctx->device)));
    if (extra && extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        ggml_sycl_prepare_tensor_overwrite(tensor, offset, size, /*full_contiguous_write=*/true, stream, extra);
    }
    void * target_ptr = static_cast<char *>(tensor->data) + offset;
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memset(target_ptr, value, size)));
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).wait()));
}

static const ggml_backend_buffer_i ggml_backend_sycl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_sycl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_sycl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_sycl_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_sycl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_sycl_buffer_clear,
    // no reset: only compute buffers are reset and they hold no tensor extras.
    // a reset hook also stops graph reuse in shared compute buffers
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl buffer type
struct ggml_backend_sycl_buffer_type_context {
    int device;
    std::string name;

    // each buffer type has its own stream
    queue_ptr stream = nullptr;
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool check_usm_system(int device, size_t size) {
    bool use_usm_system = g_ggml_sycl_usm_system && size >= ((size_t)4 * MEM_SIZE_1G);

    if (use_usm_system && !ggml_sycl_info().devices[device].usm_system_support) {
        GGML_LOG_INFO("Device does not support USM system allocations\n");
        use_usm_system = false;
    }

    return use_usm_system;
}

inline void * aligned_malloc_host(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

static size_t ggml_sycl_host_page_size() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (size_t) info.dwPageSize;
#else
        const long page = sysconf(_SC_PAGESIZE);
        GGML_ASSERT(page > 0);
        return (size_t) page;
#endif
    }();
    return page;
}

static ggml_backend_buffer_t
ggml_backend_sycl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                           size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, size);
    ggml_check_sycl();

    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_sycl_set_device(buft_ctx->device);
    const queue_ptr stream = buft_ctx->stream;
    size = std::max(size, (size_t)1); // syclMalloc returns null for size 0
    /*
    Alignment below ensures best performance. While in theory it could lead to
    wasting memory, this is acceptable because in practice only few buffers are
    allocated and even less exceed the minimum size accepted here for USM system
    allocations.
     */
    size_t alignment = MEM_SIZE_2M;
    size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    bool use_usm_system = check_usm_system(buft_ctx->device, aligned_size);

    void * dev_ptr;
    if (use_usm_system) {
        GGML_SYCL_DEBUG("[SYCL] allocating %zu Bytes with USM system\n", size);
        dev_ptr = (void *)aligned_malloc_host(alignment, aligned_size);
        if (!dev_ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
    } else {
        SYCL_CHECK(CHECK_TRY_ERROR(dev_ptr = (void *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!dev_ptr) {
          GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
          return nullptr;
        }
    }
    ggml_backend_sycl_buffer_context * ctx = new  ggml_backend_sycl_buffer_context(buft_ctx->device, dev_ptr, buft_ctx->stream, use_usm_system);
    return ggml_backend_buffer_init(buft, ggml_backend_sycl_buffer_interface, ctx, size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static size_t ggml_backend_sycl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static bool is_bmg_g31_arch(int device) {
    return ggml_sycl_info().devices[device].hw_info.arch == gpu_arch::intel_gpu_bmg_g31;
}

static size_t ggml_backend_sycl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    int device = ctx->device;
    // use the buft device, the current device may differ on multi-GPU systems
    size_t max_alloc_size = dpct::get_device(device).get_max_mem_alloc_size();
    if (g_ggml_sycl_host_pinned_mem_2g) {
        return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
    } else {
        if(is_bmg_g31_arch(device)) {
            //Todo, it's workaround for BMG-G31, which has a known issue with large allocations.
            //The max alloc size is reduced to 60% of the reported max alloc size.
            //remove it after https://github.com/intel/compute-runtime/issues/998 is fixed.
            max_alloc_size = max_alloc_size*0.6;
        }
        return max_alloc_size;

    }
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *) buft->context;
    // Reserve the additional scratch so it's visible to the graph allocator
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_sycl_flash_attn_ext_get_alloc_size(ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_sycl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_sycl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_sycl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);


    auto dev_count = ggml_backend_sycl_get_device_count();

    if (device>=dev_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, dev_count-1);
        GGML_ASSERT(device<dev_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < dev_count; i++) {
            auto & device_i = dpct::dev_mgr::instance().get_device(i);
            queue_ptr stream = &(device_i.default_queue());
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), stream},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

// sycl split buffer

static int64_t get_row_rounding(ggml_type type, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split) {
    int64_t min_compute_capability = INT_MAX;
    int64_t max_compute_capability = INT_MIN;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if (tensor_split[i] < (i + 1 < ggml_sycl_info().device_count ? tensor_split[i + 1] : 1.0f)) {
            if (min_compute_capability > ggml_sycl_info().devices[i].cc) {
                min_compute_capability = ggml_sycl_info().devices[i].cc;
            }
            if (max_compute_capability < ggml_sycl_info().devices[i].cc) {
                max_compute_capability = ggml_sycl_info().devices[i].cc;
            }
        }
    }

    switch(type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return 64;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
            return 1;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_IQ3_S:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return 64;
        default:
            GGML_ASSERT(type < GGML_TYPE_COUNT);
            return ggml_is_quantized(type) ? 64 : 1;
    }
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor->type, tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;
    if (id == ggml_sycl_info().device_count - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_sycl_split_buffer_type_context {
    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
};

struct ggml_backend_sycl_split_buffer_context {
    ~ggml_backend_sycl_split_buffer_context() try {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra, streams);
        }
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    std::vector<queue_ptr> streams;
};

static void ggml_backend_sycl_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_sycl_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status
ggml_backend_sycl_split_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                           ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};

    // consumers index the queues by device id, so size the vector once with one queue per device
    if (ctx->streams.empty()) {
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            ctx->streams.push_back(&(dpct::get_device(i).default_queue()));
        }
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        char * buf;
        SYCL_CHECK(CHECK_TRY_ERROR(buf = (char *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!buf) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device %d\n", __func__, size, i);
            for (int j = 0; j < i; ++j) {
                if (extra->data_device[j] != nullptr) {
                    SYCL_CHECK(CHECK_TRY_ERROR(ctx->streams[j]->wait()));
                }
            }
            release_extra_gpu(extra, ctx->streams);
            return GGML_STATUS_ALLOC_FAILED;
        }
        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            /*
            DPCT1009:209: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(CHECK_TRY_ERROR(
                (*stream)
                    .memset(buf + original_size, 0, size - original_size)
                    .wait()));
        }

        extra->data_device[i] = buf;

        SYCL_CHECK(CHECK_TRY_ERROR(extra->events[i] = new sycl::event()));
    }
    ctx->tensor_extras.push_back(extra);
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                          ggml_tensor *tensor, const void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;
    if (extra) {
        std::lock_guard<std::mutex> lock(extra->reorder_mutex);
        ggml_sycl_set_reorder_state(extra, false);
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        /*
        DPCT1009:211: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(extra->data_device[i], buf_host, original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                          const ggml_tensor *tensor, void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        /*
        DPCT1009:212: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(buf_host, extra->data_device[i], original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static struct ggml_backend_buffer_i ggml_backend_sycl_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_sycl_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_sycl_split_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl split buffer type

static const char * ggml_backend_sycl_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Split";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buffer_is_sycl_split(ggml_backend_buffer_t buffer) {
   return buffer->buft->iface.get_name == ggml_backend_sycl_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_sycl_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_sycl_split_buffer_context * ctx = new ggml_backend_sycl_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_sycl_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_sycl_split_buffer_type_context * ctx = (ggml_backend_sycl_split_buffer_type_context *)buft->context;

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_sycl_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_sycl_split_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_split_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_split_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_split_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_sycl_split_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_sycl_split_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_sycl_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_split_buffer_type\n");

    GGML_UNUSED(main_device);

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    ggml_check_sycl();
    // FIXME: this is not thread safe
    static std::map<std::array<float, GGML_SYCL_MAX_DEVICES>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_SYCL_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_sycl_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find(tensor_split_arr);
    if (it != buft_map.end()) {
        return &it->second;
    }

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_sycl_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), 0),
        /* .context = */ new ggml_backend_sycl_split_buffer_type_context{tensor_split_arr},
    };

    auto result = buft_map.emplace(tensor_split_arr, buft);
    return &result.first->second;
}

// host buffer type

struct ggml_backend_sycl_device_context {
    int device;
    std::string name;
    std::string description;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_sycl_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Host";

    GGML_UNUSED(buft);
}

static int ggml_backend_sycl_host_buffer_type_device(ggml_backend_buffer_type_t buft) {
    return static_cast<const ggml_backend_sycl_device_context *>(buft->device->context)->device;
}

// host memory
// pageable memory registered for device copies instead of USM host memory: the xe driver backs USM host
// memory with buffer objects whose pages a CPU fault repopulates (12-220 ms bursts in set_inputs);
// registration is a hint and leaves the range ordinary pageable memory
static void * ggml_backend_sycl_host_malloc(int device, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_malloc of size %.2f MiB on device %d\n", size / 1024.0 / 1024.0, device);
#if SYCL_EXT_ONEAPI_COPY_OPTIMIZE
    const size_t page = ggml_sycl_host_page_size();
    const size_t padded = GGML_PAD(size, page);
    void * ptr = aligned_malloc_host(page, padded);
    if (ptr != nullptr) {
        try {
            ggml_check_sycl();
            auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
            sycl::ext::oneapi::experimental::prepare_for_device_copy(ptr, padded, q);
            return ptr;
        } catch (...) {
            free_aligned_mem_host(ptr);
        }
    }
    GGML_LOG_WARN("%s: failed to allocate %.2f MiB of host buffer memory\n", __func__,
            size / 1024.0 / 1024.0);
    return nullptr;
#else
    void * ptr = nullptr;
    try {
        ggml_check_sycl();
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        ptr = sycl::malloc_host(size, q, sycl::property_list{});
    } catch (...) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        GGML_LOG_WARN("%s: failed to allocate %.2f MiB of host memory\n", __func__,
                size / 1024.0 / 1024.0);
    }
    return ptr;
#endif
}

static void ggml_backend_sycl_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context == nullptr) {
        return;
    }
    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buffer->buft);
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
#if SYCL_EXT_ONEAPI_COPY_OPTIMIZE
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::release_from_device_copy(buffer->context, q)));
#else
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(buffer->context, q)));
        return;
#endif
    }
    free_aligned_mem_host((void *) buffer->context);
}

static ggml_backend_buffer_t ggml_backend_sycl_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = g_ggml_sycl_enable_host_pinned_mem ?
                     ggml_backend_sycl_host_malloc(ggml_backend_sycl_host_buffer_type_device(buft), size) :
                     aligned_malloc_host(TENSOR_ALIGNMENT, size);
    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    // FIXME: this is a hack to avoid having to implement a new buffer type
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_sycl_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_sycl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {

    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buft);
        size_t max_alloc_size = dpct::dev_mgr::instance().get_device(device).get_max_mem_alloc_size();
        if (g_ggml_sycl_host_pinned_mem_2g) {
            return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
        } else {
            return max_alloc_size;
        }
    } else {
        return SIZE_MAX;
    }
}

static ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_for_device(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_buffer_type_for_device on device %d\n", device);

    // the vector is never resized after this, so the returned pointers stay valid
    static std::vector<ggml_backend_buffer_type> buffer_types_host = [] {
        std::vector<ggml_backend_buffer_type> bufts(ggml_backend_sycl_get_device_count());
        for (size_t i = 0; i < bufts.size(); i++) {
            bufts[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_sycl_host_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_sycl_host_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size        = */ ggml_backend_sycl_host_buffer_type_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ nullptr,
            };
        }
        return bufts;
    }();

    GGML_ASSERT(device >= 0 && device < (int) buffer_types_host.size());

    return &buffer_types_host[device];
}

// TODO: this function is unused and is a temporary hack to avoid breaking changes
ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type() {
    return ggml_backend_sycl_host_buffer_type_for_device(0);
}

// buffer pool for sycl (legacy)
struct ggml_sycl_pool_leg : public ggml_sycl_pool {
    static const int MAX_SYCL_BUFFERS = 256;

    int device;
    queue_ptr qptr;
    struct ggml_sycl_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_sycl_buffer buffer_pool[MAX_SYCL_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_sycl_pool_leg(queue_ptr qptr_, int device_) : device(device_), qptr(qptr_) {}

    int device_id() const override { return device; }

    ~ggml_sycl_pool_leg() {
#ifdef DEBUG_SYCL_POOL
        int    n_cached    = 0;
        size_t bytes_cached = 0;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr != nullptr) {
                ++n_cached;
                bytes_cached += buffer_pool[i].size;
            }
        }
        GGML_LOG_INFO("%s: %d buffers, cached = %.2f MiB\n", __func__,
                      n_cached, bytes_cached / 1024.0 / 1024.0);
        const auto slots = format_slots_in_alloc_order();
        if (!slots.empty()) {
            GGML_LOG_INFO("%s: slots MiB: %s\n", __func__, slots.c_str());
        }
#endif

        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

#ifdef DEBUG_SYCL_POOL
    std::string format_slots_in_alloc_order() const {
        std::string line;
        char buf[32];
        bool first = true;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr == nullptr) {
                continue;
            }
            if (!first) {
                line += '/';
            }
            first = false;
            snprintf(buf, sizeof(buf), "%.2f", buffer_pool[i].size / 1024.0 / 1024.0);
            line += buf;
        }
        return line;
    }
#endif

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_sycl_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_sycl_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_sycl_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);

        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *)ggml_sycl_malloc_device(look_ahead_size, *qptr, GGML_SYCL_MEM_POOL_LEG)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device %d\n", __func__, look_ahead_size, device);
            return nullptr;
        }

        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_DEBUG("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, id, nnz,
                (uint32_t)(max_size/1024/1024), (uint32_t)(g_sycl_pool_size[id]/1024/1024), (uint32_t)(size/1024/1024));
#endif

        // GGML_SYCL_DEBUG("ggml_sycl_pool_malloc_leg look_ahead_size=%zu, return %p\n", look_ahead_size, ptr);
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_WARN("WARNING: sycl buffer pool full, increase MAX_sycl_BUFFERS\n");
        SYCL_CHECK(CHECK_TRY_ERROR(qptr->wait()));
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(ptr, *qptr)));
        pool_size -= size;
    }
};

// pool with virtual memory management
#if defined(GGML_SYCL_SUPPORT_VMM)
struct ggml_sycl_pool_vmm : public ggml_sycl_pool {
    static const size_t SYCL_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int           device;
    sycl::context ctx;
    sycl::device  dev;

    uintptr_t pool_addr = 0;
    size_t    pool_used = 0;
    size_t    pool_size = 0;
    size_t    granularity;

    // physical_mem owns the commits (unlike cuMemMap)
    struct mapping {
        sycl::ext::oneapi::experimental::physical_mem phys;
        void * map_ptr;
    };
    std::vector<mapping> mappings;

    // Freed VA ranges (address-ordered, coalesced). Fused/elided ops hand
    // out buffers that outlive their dispatching scope, so frees may arrive
    // in any order; holes cost nothing physical because the pool never
    // unmaps pages during runtime.
    struct block {
        uintptr_t addr;
        size_t    size;
    };
    std::vector<block> free_blocks;

    int device_id() const override { return device; }

    explicit ggml_sycl_pool_vmm(queue_ptr qptr_, int device_) :
        device(device_),
        ctx(qptr_->get_context()),
        dev(qptr_->get_device()),
        granularity(ggml_sycl_info().devices[device_].vmm_granularity) {
    }

    ~ggml_sycl_pool_vmm() {
        if (pool_addr == 0) {
            return;
        }

        // Per spec, unmap must (a) match the exact (ptr, size) of an earlier
        // physical_mem::map() call and (b) precede destruction of the
        // physical_mem objects (their dtors won't unmap).
        for (auto & m : mappings) {
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::unmap(
                m.map_ptr, m.phys.size(), ctx)));
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::free_virtual_mem(
            pool_addr, SYCL_POOL_VMM_MAX_SIZE, ctx)));
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        size = GGML_PAD(size, SYCL_BUFFER_ALIGNMENT);

        // first-fit from the coalesced free list before bumping the tail
        for (auto it = free_blocks.begin(); it != free_blocks.end(); ++it) {
            if (it->size >= size) {
                void * hole_ptr = reinterpret_cast<void *>(it->addr);
                *actual_size = size;
                if (it->size == size) {
                    free_blocks.erase(it);
                } else {
                    it->addr += size;
                    it->size -= size;
                }
                return hole_ptr;
            }
        }

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = GGML_PAD(size - avail, granularity);

            GGML_ASSERT(pool_size + reserve_size <= SYCL_POOL_VMM_MAX_SIZE);

            if (ggml_sycl_memtrace_enabled()) {
                GGML_LOG_INFO(GGML_SYCL_MEMTRACE_TAG " pool_vmm[%d] committing %5zu MiB (pool %5zu -> %5zu MiB)\n",
                              device, reserve_size / (1024 * 1024), pool_size / (1024 * 1024),
                              (pool_size + reserve_size) / (1024 * 1024));
                ggml_sycl_memtrace_report("before pool_vmm commit");
            }

            // allocate more physical memory
            std::optional<sycl::ext::oneapi::experimental::physical_mem> phys;
            SYCL_CHECK(CHECK_TRY_ERROR(phys.emplace(dev, ctx, reserve_size)));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    pool_addr = sycl::ext::oneapi::experimental::reserve_virtual_mem(
                        SYCL_POOL_VMM_MAX_SIZE, ctx)));
            }

            // map at the end of the pool
            void * map_ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(
                map_ptr = phys->map(pool_addr + pool_size, reserve_size,
                                    sycl::ext::oneapi::experimental::address_access_mode::read_write)));

            // stash these so we could unmap this exact range in dtor
            mappings.push_back({
                std::move(*phys),
                map_ptr,
            });

            // add to the pool
            pool_size += reserve_size;
            ggml_sycl_memtrace_add(GGML_SYCL_MEM_POOL_VMM, map_ptr, reserve_size);

#ifdef DEBUG_SYCL_MALLOC
            GGML_LOG_INFO("sycl pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
                          device, (unsigned long long) (pool_size/1024/1024),
                          (unsigned long long) (reserve_size/1024/1024));
#endif
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = reinterpret_cast<void *>(pool_addr + pool_used);
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: allocated %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: freed %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);

        // freeing the top of the bump region: shrink and absorb trailing holes
        if (addr + size == pool_addr + pool_used) {
            pool_used -= size;
            for (auto it = free_blocks.begin(); it != free_blocks.end(); ) {
                if (it->addr + it->size == pool_addr + pool_used) {
                    pool_used -= it->size;
                    it = free_blocks.erase(it);
                } else {
                    ++it;
                }
            }
            return;
        }

        // out-of-order free: insert address-ordered, coalescing neighbours
        auto it = std::lower_bound(free_blocks.begin(), free_blocks.end(), addr,
            [](const block & b, uintptr_t a) { return b.addr < a; });
        if (it != free_blocks.end() && it->addr == addr + size) {
            it->addr = addr;
            it->size += size;
            if (it != free_blocks.begin()) {
                auto prev = std::prev(it);
                if (prev->addr + prev->size == it->addr) {
                    prev->size += it->size;
                    free_blocks.erase(it);
                }
            }
        } else if (it != free_blocks.begin() &&
                   std::prev(it)->addr + std::prev(it)->size == addr) {
            std::prev(it)->size += size;
        } else {
            free_blocks.insert(it, { addr, size });
        }
    }
};
#endif // defined(GGML_SYCL_SUPPORT_VMM)

struct ggml_sycl_pool_host : public ggml_sycl_pool {
    queue_ptr qptr;
    int       device;

    struct ggml_sycl_buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    // Set arbitrarly to 64
    static constexpr int          MAX_POOL_SIZE{ 64 };
    std::vector<ggml_sycl_buffer> buffer_pool = std::vector<ggml_sycl_buffer>(MAX_POOL_SIZE);
    size_t                        pool_size   = 0;
    int                           counter     = 0;

    int device_id() const override { return device; }

    explicit ggml_sycl_pool_host(queue_ptr qptr_, int device_) : qptr(qptr_), device(device_) {}

    ~ggml_sycl_pool_host() {
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
                b.ptr = nullptr;
                pool_size -= b.size;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        if (counter == MAX_POOL_SIZE) {
            // the pool wrapped around, no slot is reserved for this allocation
            void * ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
            if (!ptr) {
                GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
                return nullptr;
            }
            pool_size    += size;
            *actual_size = size;
            counter      = 0;
            return ptr;
        }
        ggml_sycl_buffer & b = buffer_pool[counter];
        ++counter;

        if (b.ptr != nullptr) {
            if (b.size >= size) {
                // hand out the cached buffer, free() puts it back into the pool
                void * ptr = b.ptr;
                *actual_size = b.size;
                b.ptr = nullptr;
                b.size = 0;
                return ptr;
            }
            // the cached buffer is too small, replace it
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
            pool_size -= b.size;
            b.ptr = nullptr;
            b.size = 0;
        }

        void * ptr;
        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
        pool_size    += size;
        *actual_size = size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        // if the pool is not completed add the pointer to it in place of the first nullptr found.
        // Otherwise free the buffer, all slots are cached.
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr  = ptr;
                b.size = size;
                return;
            }
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(ptr, *qptr)));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_host(queue_ptr qptr, int device) {
    // return pool for the host to speed up memory management
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_host(qptr, device));
}

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_device(queue_ptr qptr, int device) {
#if defined(GGML_SYCL_SUPPORT_VMM)
    if (g_ggml_sycl_enable_vmm && ggml_sycl_info().devices[device].vmm) {
        return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_vmm(qptr, device));
    }
#endif // defined(GGML_SYCL_SUPPORT_VMM)
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_leg(qptr, device));
}

/// kernels
typedef void (*ggml_sycl_op_mul_mat_t)(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream);



static void mul_mat_p021_f16_f32(
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nchannels_x, const int nchannels_y,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / (nchannels_y / nchannels_x);

    const int nrows_y = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst = row_x;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        // x is transposed and permuted
        const int ix = row_x*nchannels_x*ncols_x + channel_x*ncols_x + col_x;
        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        const int row_y = col_x;


        // y is not transposed but permuted
        const int iy = channel*nrows_y + row_y;

        tmp += xi * y[iy];
    }

    // dst is not transposed and not permuted
    const int idst = channel*nrows_dst + row_dst;

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void mul_mat_vec_nc_bf16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor, const sycl::nd_item<3> &item_ct1) {

    const sycl::ext::oneapi::bfloat16 *x = (const sycl::ext::oneapi::bfloat16 *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst = row_x;
    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x; col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);
        if (col_x >= ncols_x) {
            break;
        }

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel*channel_stride_y + col_x;
        tmp += (float) x[ix] * y[iy];
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}
#endif

static void mul_mat_vec_nc_f16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x, const int nrows_x,
    const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst   = row_x;

    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        const int row_y = col_x;

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel * channel_stride_y + row_y;

        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        tmp += xi * y[iy];
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

static void k_sum_rows_f32(const float * x, float * dst, const int ncols,
                           const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(1);
    const int col = item_ct1.get_local_id(2);

    float sum = 0.0f;
    for (int i = col; i < ncols; i += item_ct1.get_local_range(2)) {
        sum += x[row * ncols + i];
    }

    sum = warp_reduce_sum(sum, item_ct1);

    if (col == 0) {
        dst[row] = sum;
    }
}


template<typename T>
static inline void ggml_sycl_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template <ggml_sort_order order>
__dpct_inline__ static void
k_argsort_f32_i32(const float *x, int *dst, const int ncols, int ncols_pad,
                  const int tasks_per_thread, const sycl::nd_item<3> &item_ct1,
                  uint8_t *dpct_local) {
    // bitonic sort
    int col_index =  item_ct1.get_local_id(2);
    int row = item_ct1.get_group(1);

    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col >= ncols_pad) {
            return;
        }
    }

    const float * x_row = x + row * ncols;
    auto dst_row = (int *)dpct_local;

    // initialize indices
    for (int i=0;i<tasks_per_thread;i++){
        int col = col_index*tasks_per_thread+i;
        dst_row[col] = col;
    }

    sycl::group_barrier(item_ct1.get_group());

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int i = 0; i < tasks_per_thread; i++) {
                int col = col_index * tasks_per_thread + i;
                int ixj = col ^ j;
                if (ixj > col) {
                    if ((col & k) == 0) {
                        if (dst_row[col] >= ncols ||
                            (dst_row[ixj] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] > x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] <
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    } else {
                        if (dst_row[ixj] >= ncols ||
                            (dst_row[col] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] < x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] >
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    }
                }
                sycl::group_barrier(item_ct1.get_group());
            }
        }
    }

    // copy the result to dst without the padding
    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col < ncols) {
            dst[row * ncols + col] = dst_row[col];
        }
    }
}

static void scale_f32(const float * x, float * dst, const float scale, const float bias, const int k,
                      const sycl::nd_item<3> &item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                  item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    dst[i] = scale * x[i] + bias;
}


static void ggml_mul_mat_p021_f16_f32_sycl(const void *vx, const float *y,
                                           float *dst, const int ncols_x,
                                           const int nrows_x,
                                           const int nchannels_x,
                                           const int nchannels_y,
                                           queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_p021_f16_f32(vx, y, dst, ncols_x, nrows_x, nchannels_x,
                                     nchannels_y, item_ct1);
            });
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void ggml_mul_mat_vec_nc_bf16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_nc_bf16_f32(vx, y, dst, ncols_x, nrows_x,
                                    stride0_x, stride1_x, stride2_x, stride3_x,
                                    channel_stride_y, nchannels_y / nchannels_x, item_ct1);
        });
}
#endif

static void ggml_mul_mat_vec_nc_f16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_nc_f16_f32(vx, y, dst, ncols_x, nrows_x,
                                       stride0_x, stride1_x, stride2_x, stride3_x,
                                       channel_stride_y, nchannels_y / nchannels_x, item_ct1);
            });
    }
}



static void scale_f32_sycl(const float *x, float *dst, const float scale, const float bias,
                           const int k, queue_ptr stream) {
    const int num_blocks = (k + SYCL_SCALE_BLOCK_SIZE - 1) / SYCL_SCALE_BLOCK_SIZE;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) *
                              sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE),
                          sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE)),
        [=](sycl::nd_item<3> item_ct1) {
            scale_f32(x, dst, scale, bias, k, item_ct1);
        });
}


void sum_rows_f32_sycl(const float *x, float *dst, const int ncols,
                       const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1)
                             [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 k_sum_rows_f32(x, dst, ncols, item_ct1);
                             });
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static void init_argsort_indices_padded(
        int * idx,
        const int nrows,
        const int ncols_pad,
        const sycl::nd_item<1> & item_ct1) {
    const size_t gid = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    idx[gid] = (int) (gid % (size_t) ncols_pad);
}

template <ggml_sort_order order>
static void argsort_f32_i32_global_pass(const float *            x,
                                        int *                    idx,
                                        const int                ncols,
                                        const int                nrows,
                                        const int                ncols_pad,
                                        const int                j,
                                        const int                k,
                                        const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols_pad);
    const int col = (int) (gid % (size_t) ncols_pad);
    const int ixj = col ^ j;

    if (ixj <= col || ixj >= ncols_pad) {
        return;
    }

    const size_t base  = (size_t) row * (size_t) ncols_pad;
    const size_t pos_a = base + (size_t) col;
    const size_t pos_b = base + (size_t) ixj;

    const int a = idx[pos_a];
    const int b = idx[pos_b];

    bool do_swap = false;

    if ((col & k) == 0) {
        if (a >= ncols ||
            (b < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    } else {
        if (b >= ncols ||
            (a < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    }

    if (do_swap) {
        idx[pos_a] = b;
        idx[pos_b] = a;
    }
}

static void copy_argsort_indices_unpadded(const int *              idx_padded,
                                          int *                    dst,
                                          const int                nrows,
                                          const int                ncols,
                                          const int                ncols_pad,
                                          const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols);
    const int col = (int) (gid % (size_t) ncols);

    dst[(size_t) row * (size_t) ncols + (size_t) col] = idx_padded[(size_t) row * (size_t) ncols_pad + (size_t) col];
}

static void argsort_f32_i32_sycl(const float *x, int *dst, const int ncols,
                                 const int nrows, ggml_sort_order order,
                                 queue_ptr stream, int device, ggml_sycl_pool & pool) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);
    const size_t shared_mem = (size_t) ncols_pad * sizeof(int);
    const size_t smpbo = ggml_sycl_info().devices[device].smpbo;

    if (shared_mem > smpbo) {
        ggml_sycl_pool_alloc<int> idx_padded_alloc(pool, (size_t) nrows * (size_t) ncols_pad);
        int *                     idx_padded = idx_padded_alloc.get();

        constexpr size_t block_size     = 256;
        const size_t     total_padded   = (size_t) nrows * (size_t) ncols_pad;
        const size_t     nblocks_padded = (total_padded + block_size - 1) / block_size;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item_ct1) { init_argsort_indices_padded(idx_padded, nrows, ncols_pad, item_ct1); });

        for (int k = 2; k <= ncols_pad; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                if (order == GGML_SORT_ORDER_ASC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_ASC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                             k, item_ct1);
                        });
                } else if (order == GGML_SORT_ORDER_DESC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_DESC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                              k, item_ct1);
                        });
                } else {
                    GGML_ABORT("invalid sort order");
                }
            }
        }

        const size_t total   = (size_t) nrows * (size_t) ncols;
        const size_t nblocks = (total + block_size - 1) / block_size;
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nblocks * block_size), sycl::range<1>(block_size)),
                             [=](sycl::nd_item<1> item_ct1) {
                                 copy_argsort_indices_unpadded(idx_padded, dst, nrows, ncols, ncols_pad, item_ct1);
                             });

        return;
    }

    int nth = 1;
    int max_block_size = ggml_sycl_info().max_work_group_sizes[device];
    while (nth < ncols_pad && nth < max_block_size)
        nth *= 2;
    if (nth > max_block_size)
        nth = max_block_size;

    const int tasks_per_thread = ncols_pad / nth;

    const sycl::range<3> block_dims(1, 1, nth);
    const sycl::range<3> block_nums(1, nrows, 1);

    if (order == GGML_SORT_ORDER_ASC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_ASC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (order == GGML_SORT_ORDER_DESC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_DESC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else {
        GGML_ABORT("fatal error");
    }
}

// Scan and block merge, shared by every launch shape below so a partitioned row uses the
// same insertion order as an unpartitioned one.
//
// src_map  != nullptr: report src_map[col] instead of col, so a merge pass can carry the
//                      original column index through.
// out_vals != nullptr: also emit the k winning values, for a later merge pass.
// swap01:              emit in the output order the single-pass path uses.
static void top_k_scan_merge_f32(
    const float *   src_vals,
    const int32_t * src_map,
    const int       begin,
    const int       end,
    const int       k,
    const int       block_size,
    float *         shared_vals,
    int *           shared_idx,
    float *         out_vals,
    int32_t *       out_idx,
    const bool      swap01,
    const sycl::nd_item<1> & item_ct1
) {
    const int tid = item_ct1.get_local_id(0);

    // The running top-k lives in SLM (shared local memory) rather than a private array:
    // an array indexed by a runtime position cannot be register-allocated, so a private
    // one lands in scratch, i.e. device memory, and insertion is this kernel's dominant
    // cost.
    //
    // Lane-strided (lv[i * block_size]) rather than lane-blocked (lv[i]) so a given i is
    // contiguous across lanes; a k-strided layout would put every lane of a shift step in
    // the same SLM bank.
    float * lv = shared_vals + tid;
    int * li = shared_idx + tid;

    for (int i = 0; i < k; i++) {
        lv[i * block_size] = -INFINITY;
        li[i * block_size] = -1;
    }

    // The k-th best, cached in a register. The reject test is taken for the large
    // majority of elements scanned, and in that case touches no memory.
    // Track nfill so fewer than k finite elements (including -INFINITY/-FLT_MAX)
    // still populate valid indices rather than keeping -1 sentinels.
    float kth = -INFINITY;
    int nfill = 0;

    for (int col = begin + tid; col < end; col += block_size) {
        const float raw = src_vals[col];
        const uint32_t u = sycl::bit_cast<uint32_t>(raw);
        const float val = ((u & 0x7fffffffu) > 0x7f800000u) ? -INFINITY : raw;

        if (nfill < k || val > kth) {
            int pos = nfill < k ? nfill : k - 1;
            while (pos > 0 && val > lv[(pos - 1) * block_size]) {
                pos--;
            }

            const int top = nfill < k ? nfill : k - 1;
            for (int i = top; i > pos; i--) {
                lv[i * block_size] = lv[(i - 1) * block_size];
                li[i * block_size] = li[(i - 1) * block_size];
            }
            lv[pos * block_size] = val;
            li[pos * block_size] = src_map ? src_map[col] : col;
            if (nfill < k) {
                nfill++;
            }

            kth = lv[(k - 1) * block_size];
        }
    }

    sycl::group_barrier(item_ct1.get_group());

    if (tid != 0) {
        return;
    }

    // Same treatment for the merge accumulator, past the per-lane region.
    float * fv = shared_vals + (size_t) k * block_size;
    int * fi = shared_idx + (size_t) k * block_size;

    for (int i = 0; i < k; i++) {
        fv[i] = -INFINITY;
        fi[i] = -1;
    }

    float fkth = -INFINITY;
    int fnfill = 0;

    // Candidates are visited in the same (t, i) order as before, so tie-breaking is
    // unchanged.
    for (int t = 0; t < block_size; t++) {
        for (int i = 0; i < k; i++) {
            int idx = shared_idx[i * block_size + t];
            if (idx < 0) {
                break;
            }
            float val = shared_vals[i * block_size + t];

            if (fnfill == k && val <= fkth) {
                // Lane t's list is sorted descending, so once one of its entries loses
                // to the k-th best, every later entry loses too. fkth only rises, so
                // that stays true for the rest of the merge. This turns the merge from
                // block_size*k steps into roughly block_size plus the candidates
                // accepted.
                break;
            }

            int pos = fnfill < k ? fnfill : k - 1;
            while (pos > 0 && val > fv[pos - 1]) {
                pos--;
            }

            const int top = fnfill < k ? fnfill : k - 1;
            for (int j = top; j > pos; j--) {
                fv[j] = fv[j - 1];
                fi[j] = fi[j - 1];
            }
            fv[pos] = val;
            fi[pos] = idx;
            if (fnfill < k) {
                fnfill++;
            }

            fkth = fv[k - 1];
        }
    }

    if (out_vals) {
        for (int i = 0; i < k; i++) {
            out_vals[i] = fv[i];
        }
    }

    for (int i = 0; i < k; i++) {
        out_idx[i] = fi[i];
    }

    if (swap01 && k > 1) {
        int32_t temp = out_idx[0];
        out_idx[0] = out_idx[1];
        out_idx[1] = temp;
    }
}

static void top_k_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    // A row is scanned by exactly one work-group, so a vocabulary-sized row leaves the
    // rest of the device idle. What the scan is short of is memory requests in flight,
    // not bandwidth or per-request latency, so lanes in flight is the lever: split the
    // row across independent work-groups, have each emit its partition's top-k, and
    // merge those nsplit*k candidates in a second launch.
    //
    // split_block trades parallelism against SLM residency. Its cost is
    // (split_block + 1) * k * 8 bytes of SLM per group; at the
    // k <= SYCL_TOP_K_SCAN_MERGE_MAX_K (8) ceiling 128 lanes need ~8.3 KB,
    // fitting comfortably inside the 32 KB single-group budget per Xe-core.
    constexpr int split_block = 128;
    constexpr int max_splits  = 128;
    constexpr int min_cols    = 8192;
    static_assert((split_block + 1) * SYCL_TOP_K_SCAN_MERGE_MAX_K * 8 <= 32768,
                  "top-k scan-merge SLM exceeds 32 KB per-group budget");

    int nsplit = 1;
    if (ncols >= min_cols) {
        // A partition is then always >= split_block = 128 columns, hence always more than
        // the SYCL_TOP_K_SCAN_MERGE_MAX_K ceiling, so no pass is ever padded with -FLT_MAX sentinels.
        const int64_t want = ncols / split_block;
        nsplit = (int) (want > max_splits ? max_splits : want);
    }

    if (nsplit > 1) {
        const int nchunk = (int) ((ncols + nsplit - 1) / nsplit);
        const size_t ncand = (size_t) nrows * nsplit * k;

        ggml_sycl_pool_alloc<float>   part_vals(ctx.pool(), ncand);
        ggml_sycl_pool_alloc<int32_t> part_idx(ctx.pool(), ncand);

        float *   pv = part_vals.get();
        int32_t * pi = part_idx.get();

        const sycl::range<1> block_dims(split_block);

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows * nsplit) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int grp = item_ct1.get_group(0);
                    const int row = grp / nsplit;
                    const int part = grp % nsplit;

                    const int begin = part * nchunk;
                    int end = begin + nchunk;
                    if (end > (int) ncols) {
                        end = (int) ncols;
                    }

                    top_k_scan_merge_f32(
                        src + (int64_t) row * ncols, nullptr, begin, end, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        pv + (size_t) grp * k, pi + (size_t) grp * k, false, item_ct1);
                });
        });

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int row = item_ct1.get_group(0);
                    const size_t off = (size_t) row * nsplit * k;

                    top_k_scan_merge_f32(
                        pv + off, pi + off, 0, nsplit * k, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
                });
        });

        return;
    }

    // Short rows: one work-item per column and k work-group argmax rounds.
    // Ties take the lower column.
    const int wg = std::max(WARP_SIZE, next_power_of_2((int) ncols));
    if (wg <= ggml_sycl_info().max_work_group_sizes[ctx.device]) {
        main_stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nrows * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item_ct1) {
                const int64_t row = item_ct1.get_group(0);
                const int     tid = item_ct1.get_local_id(0);
                const auto    grp = item_ct1.get_group();

                // NaN is never preferred, and every round still has a winner since k <= ncols
                const float x     = tid < ncols ? src[row * ncols + tid] : -INFINITY;
                const float val   = ggml_sycl_f32_isnan(x) ? -INFINITY : x;
                bool        taken = tid >= ncols;
                for (int i = 0; i < k; i++) {
                    const float cand   = taken ? -INFINITY : val;
                    const float best   = sycl::reduce_over_group(grp, cand, sycl::maximum<float>());
                    const int   winner = sycl::reduce_over_group(grp, !taken && cand == best ? tid : INT_MAX,
                                                                 sycl::minimum<int>());
                    if (tid == winner) {
                        dst_indices[row * k + i] = tid;
                        taken = true;
                    }
                }
            });
        return;
    }

    const int block_size = 128;

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((block_size + 1) * k), cgh);
        sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((block_size + 1) * k), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int row = item_ct1.get_group(0);

                if (row >= nrows) return;

                top_k_scan_merge_f32(
                    src + (int64_t) row * ncols, nullptr, 0, (int) ncols, k, block_size,
                    shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                    shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                    nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
            });
    });
}

static void argmax_f32_i32_sycl(const float *x, int *dst, const int64_t ncols,
                               const int64_t nrows, const int64_t s00,
                               const int64_t s01, queue_ptr stream) {
    if (ncols <= 0 || nrows <= 0) {
        return;
    }
    constexpr int64_t max_rows = INT32_MAX / SYCL_ARGMAX_BLOCK_SIZE;
    const size_t grid_rows = (size_t) std::min<int64_t>(nrows, max_rows);
    const sycl::range<3> block_dims(1, 1, SYCL_ARGMAX_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, grid_rows, 1);

    stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_data(
            sycl::range<1>(SYCL_ARGMAX_BLOCK_SIZE), cgh);
        sycl::local_accessor<int, 1> shared_indices(
            sycl::range<1>(SYCL_ARGMAX_BLOCK_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                const int tid = item_ct1.get_local_id(2);
                const int64_t row_stride = (int64_t) item_ct1.get_group_range(1);
                for (int64_t row = (int64_t) item_ct1.get_global_id(1); row < nrows; row += row_stride) {
                    const float * rowx = x + row * s01;

                    float max_val = -INFINITY;
                    int max_idx = 0;

                    for (int64_t col = tid; col < ncols; col += SYCL_ARGMAX_BLOCK_SIZE) {
                        float val = rowx[col * s00];
                        if (val > max_val || (val == max_val && (int) col > max_idx)) {
                            max_val = val;
                            max_idx = (int) col;
                        }
                    }

                    shared_data[tid] = max_val;
                    shared_indices[tid] = max_idx;
                    sycl::group_barrier(item_ct1.get_group());

                    for (int stride = SYCL_ARGMAX_BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
                        if (tid < stride) {
                            float val1 = shared_data[tid];
                            float val2 = shared_data[tid + stride];
                            int idx1 = shared_indices[tid];
                            int idx2 = shared_indices[tid + stride];
                            if (val2 > val1 || (val2 == val1 && idx2 > idx1)) {
                                shared_data[tid] = val2;
                                shared_indices[tid] = idx2;
                            }
                        }
                        sycl::group_barrier(item_ct1.get_group());
                    }

                    if (tid == 0) {
                        dst[row] = shared_indices[0];
                    }
                    if (row + row_stride < nrows) {
                        sycl::group_barrier(item_ct1.get_group());
                    }
                }
            });
    });
}
static dpct::err0 ggml_sycl_cpy_tensor_2d(void *dst,
                                          const struct ggml_tensor *src,
                                          int64_t i3, int64_t i2,
                                          int64_t i1_low, int64_t i1_high,
                                          queue_ptr stream) try {

    dpct::memcpy_direction kind;
    char * src_ptr;
    if (ggml_backend_buffer_is_host(src->buffer)) {
        kind = dpct::host_to_device;
        //GGML_SYCL_DEBUG("%s: Host buffer type src tensor\n", __func__);
        src_ptr = (char *) src->data;
        // GGML_SYCL_DEBUG("ggml_sycl_cpy_tensor_2d  GGML_BACKEND_TYPE_CPU src_ptr %p\n", src_ptr);
    } else if (ggml_backend_buffer_is_sycl(src->buffer)) {
        // If buffer is a SYCL buffer
        //GGML_SYCL_DEBUG("%s: SYCL buffer type src tensor\n", __func__);
        kind    = dpct::device_to_device;
        src_ptr = (char *) src->data;
    } else if (ggml_backend_buffer_is_sycl_split(src->buffer)) {
        /*
        If buffer is a SYCL split buffer
        */
        //GGML_SYCL_DEBUG("%s: Split buffer type src tensor\n", __func__);
        GGML_ASSERT(i1_low == 0 && i1_high == src->ne[1]);
        kind = dpct::device_to_device;
        ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) src->extra;
        int id;
        SYCL_CHECK(CHECK_TRY_ERROR(
            id = get_current_device_id()));
        // GGML_SYCL_DEBUG("current device index %d\n", id);
        src_ptr = (char *) extra->data_device[id];
    } else {
        // GGML_SYCL_DEBUG("GGML_ABORT("fatal error")\n");
        GGML_ABORT("fatal error");
    }
    char * dst_ptr = (char *) dst;

    GGML_TENSOR_LOCALS_1(int64_t, ne, src, ne);
    GGML_TENSOR_LOCALS(int64_t, nb, src, nb);
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        // GGML_SYCL_DEBUG("stream->memcpy: dst_ptr=%p, x=%p, size=%lu\n", dst_ptr, x, i1_diff * nb1);
        // return CHECK_TRY_ERROR(stream->memcpy(dst_ptr, x, i1_diff * nb1));
        return CHECK_TRY_ERROR(dpct::async_dpct_memcpy(dst_ptr, x, i1_diff * nb1,
                                    kind, *stream));

    } else if (nb0 == ts) {
        return CHECK_TRY_ERROR(
            dpct::async_dpct_memcpy(dst_ptr, ts * ne0 / bs, x, nb1,
                                    ts * ne0 / bs, i1_diff, kind, *stream));
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            dpct::err0 r = CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                rd, ts / bs, rx, nb0, ts / bs, ne0, kind, *stream));
            /*
            DPCT1001:85: The statement could not be removed.
            */
            /*
            DPCT1000:86: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (r != 0) return r;
        }
        return 0;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if GGML_SYCL_DNNL
// F32 GEMMs below this size (row_diff * src1_ncols * ne10) call oneMKL directly instead of oneDNN
static constexpr int64_t SYCL_F32_DNNL_MIN_GEMM_FLOPS = 256 * 256 * 256;
#endif

// Charge the span since the previous mark to `name` in the GGML_SYCL_PROF table. Lets one
// ggml node be split into its sub-submissions -- for a quantized matmul the weight dequant
// pass and the GEMM are separate kernels, and only the split says which one to attack.
// A no-op unless GGML_SYCL_PROF=1; defined next to the profiler further down.
// non-static: fattn-common.hpp marks the FA K/V dequant, which is not a graph node.
void ggml_sycl_prof_mark_sub(const char * name, uint64_t bytes);
// The profiler class itself is declared far below this point; this is enough for a caller
// here to skip work that only a profiled run would consume.
bool ggml_sycl_prof_active();
// `weight` only names the row; passing nullptr keeps the single aggregate row.
void ggml_sycl_prof_mark_gap(const ggml_tensor * weight = nullptr);

// 0 disables the src1 f16 conversion cache, restoring a fresh conversion per matmul.
static inline bool ggml_sycl_src1_cache_enabled() {
    static const int e = ggml_sycl_get_env("GGML_SYCL_SRC1_CACHE", 1);
    return e != 0;
}

// 0 keeps every f32 store; the f16 mirror alone is unchanged. Same-binary A/B switch.
static inline bool ggml_sycl_elide_f32_enabled() {
    static const int e = ggml_sycl_get_env("GGML_SYCL_ELIDE_F32", 1);
    return e != 0;
}

// The consumer side of the elision registry. A hit on the mirror retires ONE consumer;
// a miss that would read the f32 range aborts, because those bytes were never written.
// The entry clears when the LAST of its consumers has hit: an N-consumer producer (the
// fused norm feeding both ffn gate and up) stays outstanding between its consumers, so
// a missed second hit still trips check_read instead of reading garbage.
static inline void ggml_sycl_elide_f32_consumed(ggml_backend_sycl_context & ctx, const void * key) {
    if (ctx.elide_f32.key == key && ctx.elide_f32.graph == ctx.cur_graph) {
        if (--ctx.elide_f32.remaining <= 0) {
            ctx.elide_f32 = {};
        }
    }
}

static inline void ggml_sycl_elide_f32_check_read(const ggml_backend_sycl_context & ctx, const void * p,
                                                  size_t bytes, const ggml_tensor * t) {
    const auto & e = ctx.elide_f32;
    if (e.key == nullptr || e.graph != ctx.cur_graph) {
        return;
    }
    const char * a0 = (const char *) p;
    const char * a1 = a0 + bytes;
    const char * b0 = (const char *) e.key;
    const char * b1 = b0 + e.bytes;
    if (a0 < b1 && b0 < a1) {
        GGML_ABORT("ggml-sycl: f32 read of %s at node %d overlaps a store elided at node %d "
                   "(its f16 mirror lookup missed); set GGML_SYCL_ELIDE_F32=0",
                   t != nullptr ? t->name : "?", ctx.cur_node, e.node);
    }
}

static inline bool src1_f16_overlaps(const ggml_backend_sycl_context & ctx, const void * p, size_t bytes) {
    const char * a0 = (const char *) p;
    const char * a1 = a0 + bytes;
    const char * b0 = (const char *) ctx.src1_f16.key;
    const char * b1 = b0 + ctx.src1_f16.ne * sizeof(float);
    return a0 < b1 && b0 < a1;
}

// The pure view ops of the ggml.h op list (ggml.h:521-524, RESHAPE/VIEW/PERMUTE/
// TRANSPOSE) -- the same four ggml_op_is_empty in ggml-impl.h classifies as
// kernel-free, minus GGML_OP_NONE which no view constructor produces. They launch
// no kernel and write no bytes: a node of one of these ops can sit between a cache
// store and its consumer without ever touching the cached range.
static inline bool ggml_sycl_op_is_view(enum ggml_op op) {
    return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

static const char * const ggml_sycl_fusion_site_names[GGML_SYCL_FUSE_COUNT] = {
    "topk_moe",      "rms_norm_mul",     "rms_norm_scale",   "rms_norm_mul_add", "add_rms_norm_mul",
    "add_add",       "unary_mul",        "add_unary_mul",    "rope_set_rows",    "ssm_conv_silu",
    "conv_writeback", "conv_window",     "conv_gather",      "conv_collapse",    "conv_prefill_fold",
    "conv_replay_fold", "gdn_cache",     "cpy_batch",        "glu",              "glu_epi",
    "mmid_glu",
    "mul_mat_pair",  "mul_mat_dsa",      "ne2_fold",         "f16_mirror",       "elide_f32",
    "q8_emit",       "src1_f16_hit",     "src1_q8_hit",      "dsv4_hc_post_vec4",
};

// per thread: a graph is dispatched start to end on one thread
static thread_local uint32_t g_ggml_sycl_fusion_fires[GGML_SYCL_FUSE_COUNT];
static thread_local uint64_t g_ggml_sycl_fusion_fires_total[GGML_SYCL_FUSE_COUNT];

static inline void ggml_sycl_fusion_fired(ggml_sycl_fusion_site site) {
    g_ggml_sycl_fusion_fires[site]++;
    g_ggml_sycl_fusion_fires_total[site]++;
}

static uint64_t ggml_backend_sycl_get_fusion_fires(const char * site) {
    if (site == nullptr) {
        return 0;
    }
    for (int i = 0; i < GGML_SYCL_FUSE_COUNT; ++i) {
        if (strcmp(site, ggml_sycl_fusion_site_names[i]) == 0) {
            return g_ggml_sycl_fusion_fires_total[i];
        }
    }
    return 0;
}

static bool ggml_sycl_fusion_census_enabled() {
    static const bool on = ggml_sycl_get_env("GGML_SYCL_FUSION_CENSUS", 0) != 0;
    return on;
}

// cols is the column count of the graph's first quantized mat-mul, the token count of a llama graph
static void ggml_sycl_fusion_census_print(const ggml_cgraph * g) {
    int64_t cols = 0;
    for (int i = 0; i < g->n_nodes && cols == 0; i++) {
        const ggml_tensor * n = g->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && ggml_is_quantized(n->src[0]->type)) {
            cols = n->src[1]->ne[1];
        }
    }
    std::string line = "fusion-census: nodes=" + std::to_string(g->n_nodes) + " cols=" + std::to_string(cols);
    for (int s = 0; s < GGML_SYCL_FUSE_COUNT; s++) {
        if (g_ggml_sycl_fusion_fires[s] != 0) {
            line += std::string(" ") + ggml_sycl_fusion_site_names[s] + "=" + std::to_string(g_ggml_sycl_fusion_fires[s]);
        }
    }
    fprintf(stderr, "%s\n", line.c_str());
}

void ggml_sycl_record_fusion_fire(ggml_sycl_fusion_site site) {
    ggml_sycl_fusion_fired(site);
}

// Hit only when the same slice was converted earlier in THIS graph and no node between
// then and now writes over it. The walk is over graph nodes, which is a superset of what
// executed, so a fused path that skipped nodes cannot hide a write. Bounded because a
// distant reuse is not worth the scan; the bound covers the delta-net replay graph, whose
// pending-input gathers put ssm_beta 68 nodes after the attn_norm that stores its src1.
static constexpr int src1_cache_max_dist = 128;

static sycl::half * src1_f16_lookup(ggml_backend_sycl_context & ctx, const void * key,
                                    const void * strm, size_t ne) {
    auto & c = ctx.src1_f16;
    if (!c.buf || c.key != key || c.stream != strm || c.ne != ne) { return nullptr; }
    if (ctx.cur_graph == nullptr || c.graph != ctx.cur_graph)     { return nullptr; }
    if (ctx.cur_node < c.node || ctx.cur_node - c.node > src1_cache_max_dist) { return nullptr; }
    for (int j = c.node + 1; j <= ctx.cur_node; ++j) {
        const ggml_tensor * n = ctx.cur_graph->nodes[j];
        // View-class nodes launch no kernel and write nothing, and the GDN chain's
        // RESHAPE between the gating MUL and ssm_out aliases the cached range by
        // construction (same data pointer) -- it must not read as an intervening
        // writer. What a view aliases was written before the store node, and a real
        // later writer over the range is still caught below.
        if (ggml_sycl_op_is_view(n->op)) { continue; }
        if (n->data != nullptr && src1_f16_overlaps(ctx, n->data, ggml_nbytes(n))) {
            return nullptr;
        }
    }
    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_SRC1_F16_HIT);
    return c.buf->get();
}

static sycl::half * src1_f16_store(ggml_backend_sycl_context & ctx, const void * key,
                                   const void * strm, size_t ne, int node = -1) {
    auto & c = ctx.src1_f16;
    c.buf = std::make_unique<ggml_sycl_pool_alloc<sycl::half>>(ctx.src1_pool());
    c.buf->alloc(ne);
    c.graph  = ctx.cur_graph;
    c.key    = key;
    c.stream = strm;
    c.ne     = ne;
    c.node   = node < 0 ? ctx.cur_node : node;
    return c.buf->get();
}

// 0 disables the src1 q8_1 quantize cache, restoring a fresh quantize per mat-vec.
static inline bool ggml_sycl_src1_q8_cache_enabled() {
    static const int e = ggml_sycl_get_env("GGML_SYCL_SRC1_Q8_CACHE", 1);
    return e != 0;
}

static inline bool src1_q8_overlaps(const ggml_backend_sycl_context & ctx, const void * p, size_t bytes) {
    if (ctx.src1_q8.key == nullptr || p == nullptr) { return false; }
    const char * b0 = (const char *) ctx.src1_q8.key;
    const char * b1 = b0 + ctx.src1_q8.src_ne * sizeof(float);
    const char * p0 = (const char *) p;
    return p0 < b1 && b0 < p0 + bytes;
}

// Same validity argument as src1_f16_lookup, and deliberately the same shape so the two cannot
// drift: a hit requires the identical source pointer, stream, size and quantize LAYOUT, the same
// graph, a bounded node distance, and -- the part that actually makes it safe -- that no node
// between the store and here writes over the source range. ggml's allocator reuses buffers, so
// the pointer alone proves nothing.
//
// The graph-pointer check is load-bearing ONLY in combination with the per-graph reset in
// ggml_backend_sycl_graph_compute_impl. ggml recycles the cgraph allocation, so a later graph can
// legitimately carry the same address; and in a single-node graph cur_node == c.node, which makes
// the overlap walk below run ZERO iterations. Both conditions hold in test-backend-ops, which is
// how the un-reset version of this cache served one op's activation to the next op entirely.
static char * src1_q8_lookup(ggml_backend_sycl_context & ctx, const void * key, const void * strm,
                             size_t bytes, size_t src_ne, size_t row_ne, int variant) {
    auto & c = ctx.src1_q8;
    if ((!c.buf && c.ext == nullptr) || c.key != key || c.stream != strm) { return nullptr; }
    if (c.bytes != bytes || c.src_ne != src_ne)               { return nullptr; }
    if (c.row_ne != row_ne || c.variant != variant)           { return nullptr; }
    if (ctx.cur_graph == nullptr || c.graph != ctx.cur_graph) { return nullptr; }
    if (ctx.cur_node < c.node || ctx.cur_node - c.node > src1_cache_max_dist) { return nullptr; }
    for (int j = c.node + 1; j <= ctx.cur_node; ++j) {
        const ggml_tensor * n = ctx.cur_graph->nodes[j];
        // Same view exemption as src1_f16_lookup: the q8 emitter's own hop puts the
        // RESHAPE/VIEW at store+1, and a view node writes nothing -- its aliased bytes
        // were written before the store, so only a real writer can reject here.
        if (ggml_sycl_op_is_view(n->op)) { continue; }
        if (n->data != nullptr && src1_q8_overlaps(ctx, n->data, ggml_nbytes(n))) {
            return nullptr;
        }
    }
    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_SRC1_Q8_HIT);
    return c.ext != nullptr ? c.ext : c.buf->get();
}

static char * src1_q8_store(ggml_backend_sycl_context & ctx, const void * key, const void * strm,
                            size_t bytes, size_t src_ne, size_t row_ne, int variant) {
    auto & c = ctx.src1_q8;
    c.buf = std::make_unique<ggml_sycl_pool_alloc<char>>(ctx.src1q_pool());
    c.buf->alloc(bytes);
    c.graph   = ctx.cur_graph;
    c.key     = key;
    c.stream  = strm;
    c.bytes   = bytes;
    c.src_ne  = src_ne;
    c.row_ne  = row_ne;
    c.variant = variant;
    c.node    = ctx.cur_node;
    c.ext     = nullptr;
    return c.buf->get();
}

// Producer-side entry to the q8_1 cache. An op that produces a mat-vec activation can emit the
// q8_1 copy itself and register it here; the consumer's src1_q8_lookup is keyed on the float
// data pointer, so no consumer detection is needed -- the cache IS the rendezvous. A wrong
// `variant` guess is safe: the lookup compares it and simply misses.
// ---- q8_0 KV reorder registry (see common.hpp) ----
static std::mutex                            g_kv_reorder_mutex;
static std::unordered_map<const void *, int> g_kv_reorder_segs;

bool ggml_sycl_kv_reorder_enabled() {
    static const int on = ggml_sycl_get_env("GGML_SYCL_KV_REORDER", 1);
    return on != 0;
}

static const void * kv_reorder_base(const ggml_tensor * t) {
    if (t == nullptr) { return nullptr; }
    const ggml_tensor * b = t->view_src != nullptr ? t->view_src : t;
    return b->data;
}

void ggml_sycl_kv_reorder_try_register(const ggml_tensor * t) {
    // q4_0 and q5_1 join q8_0 for the tile kernel. The register stays type-agnostic: it
    // only records that the view is a run of whole head segments, and the reader that
    // consumes the layout is chosen by the tile predicate. Gated, because a binary
    // without the matching reader must never be handed a reordered cache.
    static const int q51 = ggml_sycl_get_env("GGML_SYCL_KV_REORDER_Q5_1", 0);
    if (!ggml_sycl_kv_reorder_enabled() || t == nullptr ||
        (t->type != GGML_TYPE_Q8_0 &&
         (q51 == 0 || (t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q5_1)))) { return; }
    // Only rows made of whole, densely packed head segments qualify: nb[2] must be the
    // natural segment byte size and the row stride a multiple of it. That is exactly the
    // unified-cache shape ([D, n_kv, H] view of [D*H, n_ctx] storage); anything else --
    // permuted views, padded strides, test tensors without a view -- stays AoS.
    const void * base = kv_reorder_base(t);
    if (base == nullptr || t->view_src == nullptr) { return; }
    const int64_t seg = t->ne[0];
    if (seg <= 0 || seg % QK8_0 != 0 || (seg & (seg - 1)) != 0) { return; }
    const size_t segbytes = t->type == GGML_TYPE_Q8_0  ? segbytes_q8(seg, seg / QK8_0)
                          : t->type == GGML_TYPE_Q4_0 ? segbytes_q4(seg, seg / QK4_0)
                                                     : segbytes_q5(seg, seg / QK5_1);
    if ((size_t) t->nb[2] != segbytes) { return; }
    if (t->nb[1] % segbytes != 0) { return; }
    std::lock_guard<std::mutex> lock(g_kv_reorder_mutex);
    auto it = g_kv_reorder_segs.find(base);
    if (it != g_kv_reorder_segs.end()) {
        return;
    }
    g_kv_reorder_segs.emplace(base, (int) seg);
}

void ggml_sycl_kv_reorder_set(const void * base, int seg) {
    std::lock_guard<std::mutex> lock(g_kv_reorder_mutex);
    if (seg > 0) {
        g_kv_reorder_segs[base] = seg;
    } else {
        g_kv_reorder_segs.erase(base);
    }
}

void ggml_sycl_kv_reorder_purge_range(const void * base, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_kv_reorder_mutex);
    for (auto it = g_kv_reorder_segs.begin(); it != g_kv_reorder_segs.end();) {
        const char * p = (const char *) it->first;
        if (p >= (const char *) base && p < (const char *) base + bytes) {
            it = g_kv_reorder_segs.erase(it);
        } else {
            ++it;
        }
    }
}

// Registration requires BOTH halves of the cache signature in one graph: a
// FLASH_ATTN_EXT reading the base through a segment-shaped view AND a SET_ROWS/CPY
// writing rows into the same base. FA test graphs hold only the read half (their
// bytes arrive AoS via tensor_set, never through the quantizing writer), so the
// write requirement is what keeps them -- and any other read-only q8_0 view -- on
// the AoS path. llama graphs append the new token's K/V in the same graph that
// attends over it, so the first write is reordered from the very first step.
void ggml_sycl_kv_reorder_scan_graph(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_sycl_kv_reorder_enabled()) { return; }
    // Same node list as last time means the registry below is already correct.
    if (ctx.census_graph == cgraph) { return; }
    bool has_fa = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_FLASH_ATTN_EXT) { has_fa = true; break; }
    }
    if (!has_fa) { return; }
    std::unordered_set<const void *> written;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_SET_ROWS && n->op != GGML_OP_CPY) { continue; }
        // SET_ROWS writes the node's own tensor (a view of the cache; src[1] is the row
        // indices); CPY aliases its dst view through src[1] AND the node. Collect both.
        const void * b0 = kv_reorder_base(n);
        if (b0 != nullptr) { written.insert(b0); }
        if (n->src[1] != nullptr) {
            const void * b1 = kv_reorder_base(n->src[1]);
            if (b1 != nullptr) { written.insert(b1); }
        }
    }
    if (written.empty()) { return; }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_FLASH_ATTN_EXT) { continue; }
        for (int j = 1; j <= 2; j++) {
            const ggml_tensor * t = n->src[j];
            if (t != nullptr && written.count(kv_reorder_base(t)) != 0) {
                ggml_sycl_kv_reorder_try_register(t);
            }
        }
    }
}

int ggml_sycl_kv_reorder_seg(const ggml_tensor * t) {
    if (!ggml_sycl_kv_reorder_enabled() || t == nullptr) { return 0; }
    const void * base = kv_reorder_base(t);
    if (base == nullptr) { return 0; }
    std::lock_guard<std::mutex> lock(g_kv_reorder_mutex);
    auto it = g_kv_reorder_segs.find(base);
    return it == g_kv_reorder_segs.end() ? 0 : it->second;
}

int ggml_sycl_kv_reorder_expected_seg(const ggml_tensor * t) {
    static const int q51 = ggml_sycl_get_env("GGML_SYCL_KV_REORDER_Q5_1", 0);
    if (!ggml_sycl_kv_reorder_enabled() || t == nullptr || t->view_src == nullptr ||
        (t->type != GGML_TYPE_Q8_0 &&
         (q51 == 0 || (t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q5_1)))) {
        return 0;
    }
    const int64_t seg = t->ne[0];
    if (seg <= 0 || seg % QK8_0 != 0 || (seg & (seg - 1)) != 0) {
        return 0;
    }
    const size_t segbytes = t->type == GGML_TYPE_Q8_0 ? segbytes_q8(seg, seg / QK8_0)
                          : t->type == GGML_TYPE_Q4_0 ? segbytes_q4(seg, seg / QK4_0)
                                                      : segbytes_q5(seg, seg / QK5_1);
    if ((size_t) t->nb[2] != segbytes || t->nb[1] % segbytes != 0) {
        return 0;
    }
    return (int) seg;
}

char * ggml_sycl_src1_q8_store_ext(ggml_backend_sycl_context & ctx, const void * key, const void * strm,
                                   size_t bytes, size_t src_ne, size_t row_ne, int variant,
                                   const ggml_tensor * out, bool self_reading) {
    auto & c = ctx.src1_q8;
    // A producer whose OWN kernel reads the current entry (the glu-epi anchor consumes
    // the norm mirror and emits the GLU mirror from one launch) cannot use the pool:
    // it can neither free the current buffer here (its kernel has not run) nor free it
    // later. Not because the pool would reject the free -- ggml_sycl_pool_vmm's free
    // list takes one in any order and hands the range to the next allocation that fits
    // -- but because that list cannot tell a reader is done: it has no view of submitted
    // work, and the pool never unmaps pages during runtime, so the range would come
    // back under a kernel still in flight. Those entries live in a ctx-owned grow-only USM
    // buffer outside every pool; c.buf is left untouched and the next consumer store
    // frees it once that reader is done, exactly as before. Producers whose kernels read
    // only f32 srcs (norm, MUL, standalone GLU) keep the pool path -- free-then-alloc is
    // in-order-safe for them, and it keeps the norm mirror and a subsequent anchor
    // emission in disjoint storage by construction.
    if (!self_reading) {
        ggml_sycl_fusion_fired(GGML_SYCL_FUSE_Q8_EMIT);
        char * p = src1_q8_store(ctx, key, strm, bytes, src_ne, row_ne, variant);
        if (out != nullptr && ctx.cur_graph != nullptr) {
            for (int j = ctx.cur_node; j <= ctx.cur_node + 8 && j < ctx.cur_graph->n_nodes; ++j) {
                if (ctx.cur_graph->nodes[j] == out) { c.node = j; break; }
            }
        }
        return p;
    }
    if (bytes > ctx.src1_q8_ext_cap) {
#ifdef GGML_SYCL_GRAPH
        if (ctx.stream()->ext_oneapi_get_state() == sycl_ex::queue_state::recording) {
            return nullptr;
        }
#endif
        if (ctx.src1_q8_ext_buf != nullptr) {
            // queued-but-unexecuted kernels may still read the old block; growth is a
            // handful of one-time events per process, so a full drain is the cheap fix
            SYCL_CHECK(CHECK_TRY_ERROR(ctx.stream()->wait()));
#ifdef GGML_SYCL_GRAPH
            for (auto & kv : ctx.sycl_graphs) {
                kv.second->exec_graph.reset();
            }
#endif
            sycl::free(ctx.src1_q8_ext_buf, *ctx.stream());
            ctx.src1_q8_ext_buf = nullptr;
            ctx.src1_q8_ext_cap = 0;
        }
        ctx.src1_q8_ext_buf = (char *) sycl::malloc_device(bytes, *ctx.stream());
        if (ctx.src1_q8_ext_buf == nullptr) {
            GGML_ABORT("ggml-sycl: failed to allocate %zu bytes for src1_q8_ext_buf", bytes);
        }
        ctx.src1_q8_ext_cap = bytes;
    }
    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_Q8_EMIT);
    c.graph   = ctx.cur_graph;
    c.key     = key;
    c.stream  = strm;
    c.bytes   = bytes;
    c.src_ne  = src_ne;
    c.row_ne  = row_ne;
    c.variant = variant;
    c.node    = ctx.cur_node;
    c.ext     = ctx.src1_q8_ext_buf;
    // c.node = cur_node is right for a CONSUMER (the node that reads the activation). A
    // producer is the other way round: a fused op dispatches at the index of its FIRST
    // node, so its own output lands at cur_node+1 or +2 and the lookup's overwrite walk
    // (which starts at c.node+1) sees the output as a later write over the source range
    // and rejects every entry. Measured, not reasoned: with key, stream, bytes, src_ne
    // and variant all byte-identical at the very next mat-vec, the hit count did not
    // move off its baseline at all. Stamp the node that actually produces `out` instead.
    if (out != nullptr && ctx.cur_graph != nullptr) {
        for (int j = ctx.cur_node; j <= ctx.cur_node + 8 && j < ctx.cur_graph->n_nodes; ++j) {
            if (ctx.cur_graph->nodes[j] == out) { c.node = j; break; }
        }
    }
    return c.ext;
}

// True if src1 may be converted down to `prec`. ggml_prec_set_src(dst, prec, 1) stores the
// LOWEST precision src1 may take in op_params[3]: llama-graph.cpp pins MoE expert
// activations to GGML_PREC_F32 and llama-model.cpp reads the value out of tensor metadata.
// Nothing on this backend consulted it, so an activation above the f16 range became inf
// and the product NaN.
static bool ggml_sycl_src1_prec_allows(const ggml_tensor * dst, ggml_prec prec) {
    const int32_t hint = ggml_get_op_params_i32(dst, 3);
    return hint == GGML_PREC_UNDEFINED || (int32_t) prec <= hint;
}

inline void ggml_sycl_op_mul_mat_sycl(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream) try {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne00 == ne10);

    const int64_t row_diff = row_high - row_low;

    int id;
    SYCL_CHECK(
        CHECK_TRY_ERROR(id = get_current_device_id()));

    const int64_t ne0 = dst->ne[0]; // used by MKL only
    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int ldc = id == ctx.device ? ne0 : row_diff; // used by MKL only

#ifdef GGML_SYCL_F16
    bool use_fp16 = true;  // TODO(Yu) SYCL capability check
#else
    bool use_fp16 = false;
#endif
    // every path but the f16 route's mirror hit reads src1's f32
    const size_t src1_f32_bytes = src1->type == GGML_TYPE_F32 ? src1_ncols * ne10 * sizeof(float) : 0;

#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    // Fast path for bf16 src0
    if (src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
        ggml_sycl_src1_prec_allows(dst, GGML_PREC_BF16) &&
        ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device()) && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1]) {
        ggml_sycl_elide_f32_check_read(ctx, src1_ddf_i, src1_f32_bytes, src1);
        using bf16_t = sycl::ext::oneapi::bfloat16;
        ggml_sycl_pool_alloc<bf16_t> src1_as_bf16(ctx.pool(), src1_ncols*ne10);
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_ddf_i, src1_as_bf16.get(), src1_ncols*ne10, stream);
        } else {
            stream->memcpy(src1_as_bf16.get(), src1_ddf_i, src1_ncols*ne10*sizeof(bf16_t));
        }
        DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10,
                                  src0_dd_i, DnnlGemmWrapper::to_dt<bf16_t>(),
                                  src1_as_bf16.get(), DnnlGemmWrapper::to_dt<bf16_t>(),
                                  dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream, ldc);
        GGML_UNUSED(dst);
        GGML_UNUSED(src1_ddq_i);
        GGML_UNUSED(src1_padded_row_size);
        return;
    }
#endif

    // dequantize inside the GEMM instead of writing the f16 weights out and reading them back; src1
    // goes in its own type, so there is no separate conversion pass. The A stage
    // decodes the weight bytes in place, so an installed persistent reorder must be
    // visible to it: pass the flag through; types without an SoA A-stage decline
    // inside and this falls through to the reorder-aware conversion route below.
    const bool src0_reordered = ggml_sycl_tensor_is_reordered(src0);
    if (ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) && row_diff == src0->ne[1] &&
        ggml_sycl_fused_dequant_gemm_may_take(src0->type, row_diff, src1_ncols, ne10, ldc)) {
        ggml_sycl_elide_f32_check_read(ctx, src1_ddf_i, src1_f32_bytes, src1);
        if (ggml_sycl_fused_dequant_gemm(src0->type, src0_reordered, src0_dd_i, src1_ddf_i, src1->type,
                                         ggml_sycl_src1_prec(dst), dst_dd_i, row_diff, src1_ncols, ne10, ldc,
                                         ctx.pool(), stream)) {
            return;
        }
    }

    // the f16 route converts src1 to f16 [TAG_GGML_PREC]
    use_fp16 = use_fp16 && ggml_sycl_src1_f16_ok(dst);
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && use_fp16 && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        ggml_sycl_pool_alloc<sycl::half> src0_as_f16(ctx.pool());
        if (src0->type != GGML_TYPE_F16) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src0->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_sycl(src0_dd_i, src0_as_f16.get(), ne, stream);
            // Bytes are what this pass actually streams: the quantized weight in, f16 out.
            // The f16 output is then re-read by the GEMM, so the true cost of carrying a
            // quantized weight through a f16 GEMM is this row plus that extra read.
            if (ggml_sycl_prof_active()) {
                char key[56];
                snprintf(key, sizeof(key), "DEQUANT/%s/%ldx%ld", ggml_type_name(src0->type),
                         (long) ne00, (long) row_diff);
                ggml_sycl_prof_mark_sub(key, ggml_row_size(src0->type, ne00) * row_diff
                                                 + ne * sizeof(sycl::half));
            }
        }
        const sycl::half *src0_ptr = src0->type == GGML_TYPE_F16
                                         ? (const sycl::half *)src0_dd_i
                                         : src0_as_f16.get();

        ggml_sycl_pool_alloc<sycl::half> src1_as_f16(ctx.pool());
        const sycl::half * src1_ptr = nullptr;
        if (src1->type == GGML_TYPE_F16) {
            src1_ptr = (const sycl::half *) src1_ddf_i;
        } else {
            const size_t ne    = src1_ncols * ne10;
            // only the node's own src1 can be cached: a non-contiguous src1's pool copy and
            // MUL_MAT_ID's per-expert rows live in buffers the overlap walk cannot see
            const bool   cache = ggml_sycl_src1_cache_enabled() && ctx.cur_graph != nullptr &&
                                 ctx.cur_graph->nodes[ctx.cur_node] == dst &&
                                 (const char *) src1_ddf_i >= (const char *) src1->data &&
                                 (const char *) (src1_ddf_i + ne) <= (const char *) src1->data + ggml_nbytes(src1);
            sycl::half * hit   = cache ? src1_f16_lookup(ctx, src1_ddf_i, (const void *) stream, ne)
                                       : nullptr;
            if (hit != nullptr) {
                src1_ptr = hit;
                ggml_sycl_elide_f32_consumed(ctx, src1_ddf_i);
            } else {
                // never convert from a range whose f32 store was skipped
                ggml_sycl_elide_f32_check_read(ctx, src1_ddf_i, ne * sizeof(float), src1);
                scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                     " : converting src1 to fp16");
                const to_fp16_sycl_t to_fp16_sycl = ggml_get_src1_to_fp16_sycl(src1->type, dst);
                GGML_ASSERT(to_fp16_sycl != nullptr);
                sycl::half * out;
                if (cache) {
                    out = src1_f16_store(ctx, src1_ddf_i, (const void *) stream, ne);
                } else {
                    src1_as_f16.alloc(ne);
                    out = src1_as_f16.get();
                }
                to_fp16_sycl(src1_ddf_i, out, ne, stream);
                char ckey[96];
                int  cn = snprintf(ckey, sizeof(ckey), "CONVERT/src1/f32->f16/%ldx%ld",
                                   (long) ne10, (long) src1_ncols);
                // Name the tensor that produced this activation. Shape alone already split
                // the row usefully, but two different producers can share a shape, and which
                // producer to fold the conversion into is the only actionable question this
                // row can answer -- so the row should say. ggml names activations per layer
                // ("ffn_swiglu-62"); the layer suffix is dropped so the row groups by
                // producer instead of splitting 48 ways. Costs nothing unless profiling.
                if (cn > 0 && (size_t) cn < sizeof(ckey) && ggml_sycl_prof_active()) {
                    size_t L = strlen(src1->name);
                    while (L > 0 && src1->name[L - 1] >= '0' && src1->name[L - 1] <= '9') { L--; }
                    if (L > 0 && src1->name[L - 1] == '-') { L--; }
                    if (L > 0) {
                        cn += snprintf(ckey + cn, sizeof(ckey) - (size_t) cn, "<-%.*s", (int) L,
                                       src1->name);
                    }
                    // ...and the OP that wrote it, which is the actionable half: the tensor
                    // name says which activation, the op name says which backend function
                    // would have to emit the f16 copy for it. That mapping has been inferred
                    // wrong twice in this series, each time visible only as a patch that
                    // collected nothing.
                    //
                    // Resolve views through view_src and then match by tensor IDENTITY.
                    // Matching on the data pointer instead looks equivalent and is not:
                    // ggml's allocator reuses buffers, so a pointer match names whichever
                    // unrelated node last occupied that address. The first cut of this did
                    // exactly that and confidently reported `attn_norm` written by an ADD
                    // and `attn_gated` by a ROPE.
                    if (cn > 0 && (size_t) cn < sizeof(ckey) && ctx.cur_graph != nullptr) {
                        const ggml_tensor * base = src1;
                        while (base->view_src != nullptr) { base = base->view_src; }
                        const char * pop = "?";
                        for (int j = ctx.cur_node; j >= 0 && ctx.cur_node - j <= 32; --j) {
                            const ggml_tensor * n = ctx.cur_graph->nodes[j];
                            if (n == base || n == src1) {
                                pop = (n->op == GGML_OP_UNARY)
                                          ? ggml_unary_op_name(ggml_get_unary_op(n))
                                          : ggml_op_name(n->op);
                                break;
                            }
                        }
                        // ...and the CONSUMER's op, which needs no scan at all -- `dst` IS
                        // the consuming node here. Three patches aimed at this row have now
                        // collected nothing, and the untested half of the story is the
                        // consumer: the mirror's lookahead accepts only GGML_OP_MUL_MAT, and
                        // a MoE activation arrives at this very conversion through
                        // GGML_OP_MUL_MAT_ID, which that test rejects outright.
                        snprintf(ckey + cn, sizeof(ckey) - (size_t) cn, "[%s->%s]", pop,
                                 ggml_op_name(dst->op));
                    }
                }
                ggml_sycl_prof_mark_sub(ckey, ne * (sizeof(float) + sizeof(sycl::half)));
                src1_ptr = out;
            }
        }
#if GGML_SYCL_DNNL
        if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10, src0_ptr,
                                     DnnlGemmWrapper::to_dt<sycl::half>(), src1_ptr, DnnlGemmWrapper::to_dt<sycl::half>(),
                                      dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream, ldc);
                // f16 A and B in, f32 C out, with the dequant and convert charged to their own
                // rows. The key carries M x N x K because ggml_sycl_op_mul_mat splits one node
                // into several calls with different N: an aggregated row cannot say how many
                // FLOPs a call did, and therefore cannot say how close the GEMM is to the
                // card's fp16 peak -- which is the whole question for the largest row in the
                // profile. Bytes stay honest so the GB/s column remains arithmetic intensity.
                if (ggml_sycl_prof_active()) {
                    char gkey[80];
                    snprintf(gkey, sizeof(gkey), "GEMM/f16/%ldx%ldx%ld", (long) row_diff,
                             (long) src1_ncols, (long) ne10);
                    ggml_sycl_prof_mark_sub(gkey,
                                            (uint64_t) (row_diff * ne10 + src1_ncols * ne10) * sizeof(sycl::half)
                                                + (uint64_t) row_diff * src1_ncols * sizeof(float));
                }
        }
        else
#endif
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm(
                *stream, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, row_diff, src1_ncols, ne10,
                &alpha, src0_ptr, dpct::library_data_t::real_half, ne00,
                src1_ptr, dpct::library_data_t::real_half, ne10, &beta,
                dst_dd_i, dpct::library_data_t::real_float, ldc,
                dpct::library_data_t::real_float)));
        }
    } else {
        ggml_sycl_elide_f32_check_read(ctx, src1_ddf_i, src1_f32_bytes, src1);
        ggml_sycl_pool_alloc<float> src0_ddq_as_f32(ctx.pool());
        ggml_sycl_pool_alloc<float> src1_ddq_as_f32(ctx.pool());
        if (src0->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src0->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            // the reorder kernels locate the scales from the element count, so they need the whole tensor
            GGML_ASSERT(row_diff == src0->ne[1] || !ggml_sycl_tensor_is_reordered(src0));
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_sycl(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src1->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_sycl(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }
        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        {
#if GGML_SYCL_DNNL
            const int64_t gemm_flops = (int64_t)row_diff * src1_ncols * ne10;
            const bool use_mkl_direct = gemm_flops < SYCL_F32_DNNL_MIN_GEMM_FLOPS;
            if (g_ggml_sycl_enable_dnn && !use_mkl_direct && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10, src0_ddf_i,
                                          DnnlGemmWrapper::to_dt<float>(), src1_ddf1_i, DnnlGemmWrapper::to_dt<float>(),
                                          dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream, ldc);
            }
            else
#endif
            {
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                SYCL_CHECK(CHECK_TRY_ERROR(oneapi::mkl::blas::column_major::gemm(
                    *stream, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, row_diff,
                    src1_ncols, ne10, dpct::get_value(&alpha, *stream), src0_ddf_i, ne00, src1_ddf1_i, ne10,
                    dpct::get_value(&beta, *stream), dst_dd_i, ldc)));
            }
        }
    }
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void ggml_sycl_op_sum(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ne = ggml_nelements(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ne <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ne, 1, main_stream);
}

inline void ggml_sycl_op_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);

    main_stream->parallel_for(
        sycl::range<1>(nrows),
        [=](sycl::id<1> row) {
            dst_dd[row] /= ncols;
        }
    );
}


static bool ggml_sycl_argsort_supported(const ggml_tensor * dst) {
    if (dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src0  = dst->src[0];
    const enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];
    return src0->type == GGML_TYPE_F32 &&
           dst->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(src0) &&
           ggml_is_contiguous(dst) &&
           src0->ne[0] > 0 &&
           src0->ne[0] <= (1 << 30) &&
           ggml_nrows(src0) <= INT32_MAX &&
           (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC);
}

inline void ggml_sycl_op_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_argsort_supported(dst));
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);


    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

    argsort_f32_i32_sycl(src0_dd, (int *)dst_dd, ncols, nrows, order,
                         main_stream, ctx.device, ctx.pool());
}

static void ggml_sycl_op_top_k(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    int32_t * dst_dd = static_cast<int32_t *>(dst->data);

    const int k = dst->ne[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    GGML_ASSERT(k > 0);
    GGML_ASSERT(k <= ncols);

    if (k <= SYCL_TOP_K_SCAN_MERGE_MAX_K) {
        top_k_f32_sycl(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    } else {
        ggml_sycl_top_k_radix(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    }
}

inline void ggml_sycl_op_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_matrix(dst->src[0]));
    GGML_ASSERT(ggml_is_contiguous(dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    GGML_ASSERT(ncols <= INT32_MAX);

    const int64_t s00 = dst->src[0]->nb[0] / sizeof(float);
    const int64_t s01 = dst->src[0]->nb[1] / sizeof(float);

    argmax_f32_i32_sycl(src0_dd, dst_dd, ncols, nrows, s00, s01, main_stream);
}

static void tri_f32_sycl(
    const float * src,
    float * dst,
    const int64_t ne0,
    const int64_t ne1,
    const int64_t ne2,
    const int64_t ne3,
    const ggml_tri_type ttype,
    dpct::queue_ptr main_stream
) {
    const size_t total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;

    main_stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> tid) {
        const int64_t idx = (int64_t) tid[0];

        const int64_t i0 = idx % ne0;
        const int64_t t1 = idx / ne0;
        const int64_t i1 = t1 % ne1;

        bool keep = false;
        switch (ttype) {
            case GGML_TRI_TYPE_LOWER:      keep = (i0 <  i1); break;
            case GGML_TRI_TYPE_LOWER_DIAG: keep = (i0 <= i1); break;
            case GGML_TRI_TYPE_UPPER:      keep = (i0 >  i1); break;
            case GGML_TRI_TYPE_UPPER_DIAG: keep = (i0 >= i1); break;
            default: keep = false; break;
        }

        dst[idx] = keep ? src[idx] : 0.0f;
    });
}

static void ggml_sycl_op_tri(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    const int64_t ne0 = src0->ne[0];
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];
    const int64_t ne3 = src0->ne[3];

    tri_f32_sycl(src0_dd, dst_dd, ne0, ne1, ne2, ne3, ttype, main_stream);
}

static void scale_f32_strided_sycl(const float * x, float * dst, const float scale, const float bias,
                                   const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                   const int64_t nelements,
                                   const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   dpct::queue_ptr stream) {
    constexpr int64_t BLOCK = 256;
    const int64_t n_blocks = (nelements + BLOCK - 1) / BLOCK;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_blocks * BLOCK), sycl::range<1>(BLOCK)),
        [=](sycl::nd_item<1> it) {
            const int64_t i = it.get_global_id(0);
            if (i >= nelements) {
                return;
            }
            const int64_t i3 = i / (ne2 * ne1 * ne0);
            const int64_t r3 = i - i3 * ne2 * ne1 * ne0;
            const int64_t i2 = r3 / (ne1 * ne0);
            const int64_t r2 = r3 - i2 * ne1 * ne0;
            const int64_t i1 = r2 / ne0;
            const int64_t i0 = r2 - i1 * ne0;
            const float v = *(const float *) ((const char *) x + i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03);
            dst[i] = v * scale + bias;
        });
}

inline void ggml_sycl_op_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    // the kernel indexes in 32-bit
    GGML_ASSERT(ggml_nelements(dst->src[0]) <= INT32_MAX);

    //scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(dst->src[0]), main_stream);
    /*
    DPCT1010:87: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
const ggml_tensor * src0 = dst->src[0];
if (ggml_is_contiguous(src0)) {
    scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(src0), main_stream);
} else {
    GGML_ASSERT(ggml_is_contiguous(dst));
    scale_f32_strided_sycl(src0_dd, dst_dd, scale, bias,
                           src0->ne[0], src0->ne[1], src0->ne[2], ggml_nelements(src0),
                           src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3], main_stream);
}


    SYCL_CHECK(0);
}

// SCALE -> SILU of a row range of the scaled rows: the hyper-connection mix scales its merged down projection,
// whose first rows go through SiLU and whose last rows stay live as the combine weights.
// MIRROR and Q8 also write the f16 copy or the padded q8_1 rows (SoA) the next mat-mul would make. A work-item
// holds the values a quantize_q8_1 lane holds, so the q8_1 blocks have that kernel's bits.
template <bool MIRROR, bool Q8>
static void scale_silu_f32_sycl(const float * x, float * scaled, float * act, sycl::half * mir, char * q8,
                                const float scale, const float bias, const int64_t ne0, const int64_t nrows,
                                const int64_t act_off, const int64_t act_ne0, dpct::queue_ptr stream) {
    constexpr int epw        = QK8_1 / WARP_SIZE;
    constexpr int wg_size    = 64;
    const int64_t kx_pad     = GGML_PAD(act_ne0, MATRIX_ROW_PADDING);
    const int64_t row_bytes  = kx_pad / QK8_1 * (int64_t) sizeof(block_q8_1);
    const int64_t tail0      = act_ne0 + act_ne0 / QK8_1 * (int64_t) sizeof(sycl::half2);
    const int64_t ncols      = Q8 ? std::max(ne0, act_off + kx_pad) : ne0;
    const int64_t nlanes     = (ncols + epw - 1) / epw;
    const size_t  nlanes_pad = (size_t) ((nlanes + wg_size - 1) / wg_size) * wg_size;
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) nrows, nlanes_pad), sycl::range<2>(1, wg_size)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t row = it.get_global_id(0);
            const int64_t c0  = (int64_t) it.get_global_id(1) * epw;
            float         a[epw];
#pragma unroll
            for (int e = 0; e < epw; ++e) {
                const int64_t i0 = c0 + e;
                const int64_t j  = i0 - act_off;
                a[e]             = 0.0f;
                if (i0 < ne0) {
                    const float v = scale * x[row * ne0 + i0] + bias;
                    if (scaled != nullptr) {
                        scaled[row * ne0 + i0] = v;
                    }
                    if (j >= 0 && j < act_ne0) {
                        a[e]                   = op_silu(v);
                        act[row * act_ne0 + j] = a[e];
                        if constexpr (MIRROR) {
                            mir[row * act_ne0 + j] = ggml_sycl_f32_to_f16_sat(a[e]);
                        }
                    }
                }
            }
            if constexpr (Q8) {
                const int64_t j0   = c0 - act_off;
                char *        rowp = q8 + row * row_bytes;
                if (j0 >= 0 && j0 < act_ne0) {
                    // quantize_q8_1_impl's accumulation and reduction order
                    float sum  = 0.0f;
                    float amax = 0.0f;
#pragma unroll
                    for (int e = 0; e < epw; ++e) {
                        sum += a[e];
                        amax = sycl::fmax(amax, sycl::fabs(a[e]));
                    }
                    const auto sg = it.get_sub_group();
                    sum           = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                    amax          = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float d = amax == 0 ? 1 : amax / 127;
#pragma unroll
                    for (int e = 0; e < epw; ++e) {
                        rowp[j0 + e] = (int8_t) sycl::round(a[e] / d);
                    }
                    if (sg.get_local_linear_id() == 0) {
                        *(sycl::half2 *) (rowp + act_ne0 + j0 / QK8_1 * (int64_t) sizeof(sycl::half2)) =
                            sycl::half2(sycl::half(amax == 0 ? 0 : d), sycl::half(sum));
                    }
                } else if (j0 >= act_ne0) {
                    // the padded tail the consumer's memset clears
#pragma unroll
                    for (int e = 0; e < epw; ++e) {
                        const int64_t w = tail0 + (j0 - act_ne0 + e) * (int64_t) sizeof(int32_t);
                        if (w < row_bytes) {
                            *(int32_t *) (rowp + w) = 0;
                        }
                    }
                }
            }
        });
}

static char * q8_emit_for_next_matvec(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, int * kx,
                                      bool self_reading, bool pad_rows);

static void ggml_sycl_op_scale_silu_fused(ggml_backend_sycl_context & ctx, ggml_tensor * scale_node,
                                          ggml_tensor * silu) {
    scope_op_debug_print scope_dbg_print(__func__, silu, /*num_src=*/1, " : fused with SCALE");
    const ggml_tensor * act_src = silu->src[0];
    // the SiLU reading the whole SCALE output is its only reader, so the scaled rows need no store
    const bool          whole   = act_src == scale_node;
    const int64_t       act_off = whole ? 0 : (int64_t) (act_src->view_offs / sizeof(float));
    const int64_t       act_ne0 = silu->ne[0];

    sycl::half * mir = ggml_sycl_f16_mirror_for_next_matmul(ctx, silu, (size_t) ggml_nelements(silu));
    char *       q8  = nullptr;
    // one sub-group writes one q8_1 block, so the SiLU rows start and end on block boundaries; the emitted rows
    // must be the consumer's own src1 rows, not those of a view between them
    const ggml_cgraph * g   = ctx.cur_graph;
    const int           nxt = ctx.cur_node + (whole ? 2 : 3);
    if (mir == nullptr && act_off % QK8_1 == 0 && act_ne0 % QK8_1 == 0 && g != nullptr && nxt < g->n_nodes &&
        g->nodes[nxt]->op == GGML_OP_MUL_MAT && g->nodes[nxt]->src[1] == silu) {
        int kx = 0;
        q8     = q8_emit_for_next_matvec(ctx, silu, &kx, /*self_reading=*/false, /*pad_rows=*/true);
    }

    const auto launch = [&](auto mirror, auto emit) {
        scale_silu_f32_sycl<decltype(mirror)::value, decltype(emit)::value>(
            (const float *) scale_node->src[0]->data, whole ? nullptr : (float *) scale_node->data,
            (float *) silu->data, mir, q8, ggml_get_op_params_f32(scale_node, 0),
            ggml_get_op_params_f32(scale_node, 1), scale_node->ne[0], ggml_nrows(scale_node), act_off, act_ne0,
            ctx.stream());
    };
    if (mir != nullptr) {
        launch(std::true_type{}, std::false_type{});
    } else if (q8 != nullptr) {
        launch(std::false_type{}, std::true_type{});
        ggml_sycl_q8_emit_record(silu, (uint64_t) ggml_nrows(silu) * GGML_PAD(act_ne0, MATRIX_ROW_PADDING) / QK8_1 *
                                           sizeof(block_q8_1));
    } else {
        launch(std::false_type{}, std::false_type{});
    }
}

template <template <int> typename quantize_f>
static void ggml_sycl_op_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                 const ggml_tensor *src1, ggml_tensor *dst,
                                 ggml_sycl_op_mul_mat_t op) try {

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne);

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    const int64_t nrows1 = ggml_nrows(src1);

    GGML_ASSERT(ne03 == ne13);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    const int nb2 = dst->nb[2];
    const int nb3 = dst->nb[3];

    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(dst->buffer));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src1->buffer));

    GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0);

    const int64_t i02_divisor = ne12 / ne02;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    ggml_tensor_extra_gpu * src0_extra = (ggml_tensor_extra_gpu *) src0->extra;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    const int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
    if (split) {
        // TODO: check that src0->buffer->buft is a split buffer type, replace GGML_BACKEND_TYPE_GPU_SPLIT check
        // GGML_ASSERT(src0->buffer != nullptr && src0->buffer->buft == ...);
        ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    struct dev_data {
        ggml_sycl_pool_alloc<char> src0_dd_alloc;
        ggml_sycl_pool_alloc<float> src1_ddf_alloc;
        ggml_sycl_pool_alloc<char> src1_ddq_alloc;
        ggml_sycl_pool_alloc<float> dst_dd_alloc;

        char *src0_dd = nullptr;
        float *src1_ddf = nullptr; // float
        char *src1_ddq = nullptr;  // q8_1
        float *dst_dd = nullptr;

        int64_t row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_SYCL_MAX_DEVICES];

    int used_devices = 0;
    queue_ptr main_stream = ctx.stream();

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        // by default, use all rows
        dev[i].row_low  = 0;
        dev[i].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(src0->type, tensor_split);

            if (i != 0) {
                dev[i].row_low  = ne01*tensor_split[i];
                if (dev[i].row_low < ne01) {
                    dev[i].row_low -= dev[i].row_low % rounding;
                }
            }

            if (i != ggml_sycl_info().device_count - 1) {
                dev[i].row_high  = ne01*tensor_split[i + 1];
                if (dev[i].row_high < ne01) {
                    dev[i].row_high -= dev[i].row_high % rounding;
                }
            }
        }
    }

    constexpr bool quantize_enabled = !std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>,
                                                      no_quantize_q8_1<QK8_1 / WARP_SIZE>>;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = i == ctx.device;
        const bool  dst_on_device = i == ctx.device;

        ggml_sycl_set_device(i);
        queue_ptr stream = ctx.stream(i);

        if (src0_is_contiguous) {
            // a split tensor keeps its rows in the per-device slices of the tensor extra
            dev[i].src0_dd = split ? (char *) src0_extra->data_device[i] : (char *) src0->data;
        } else {
            dev[i].src0_dd = dev[i].src0_dd_alloc.alloc(ctx.pool(i), ggml_nbytes(src0));
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[i].src1_ddf = (float *) src1->data;
        } else {
            dev[i].src1_ddf = dev[i].src1_ddf_alloc.alloc(ctx.pool(i), ggml_nelements(src1));
        }

        if constexpr(quantize_enabled) {
            const size_t ddq_bytes = (size_t) nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs;
            // The two functors write different layouts into this buffer; tag which one did, so a
            // reordered-SoA buffer can never be handed to a consumer expecting the plain one.
            const int  qvariant  = std::is_same<quantize_f<QK8_1 / WARP_SIZE>,
                                                quantize_and_reorder_q8_1_soa<QK8_1 / WARP_SIZE>>::value ? 1 : 0;
            // MUL_MAT_ID's per-expert rows live in pool buffers the overlap walk cannot see
            const bool cacheable = src1_on_device && src1_is_contiguous && !split
                                   && ctx.cur_graph != nullptr && ctx.cur_graph->nodes[ctx.cur_node] == dst
                                   && ggml_sycl_src1_q8_cache_enabled();
            char * qhit = cacheable ? src1_q8_lookup(ctx, dev[i].src1_ddf, (const void *) stream,
                                                     ddq_bytes, (size_t) ggml_nelements(src1), (size_t) ne10,
                                                     qvariant)
                                    : nullptr;
            if (qhit != nullptr) {
                dev[i].src1_ddq = qhit;
                // A hit submits nothing, so without a barrier here the next mark is the
                // GEMV's and this MUL_MAT row bills every microsecond since the PREVIOUS
                // op's mark -- all of this call's host setup plus the GPU idle behind it.
                // That is precisely what mark_gap() exists to prevent, and the miss branch
                // below has always had it.
                //
                // Caching src1 therefore silently split the mat-vecs into two populations
                // measured on different bases: a first consumer of an activation misses and
                // is billed for its kernel, every later consumer hits and is billed for its
                // kernel plus the gap. They are then compared with each other, in this file
                // and in the patch series' notes, as though the numbers meant the same thing.
                // `qhit` implies `cacheable`, which already required src1 on-device and
                // contiguous, so this matches the miss branch's guard exactly.
                ggml_sycl_prof_mark_gap(src0);
            } else {
            dev[i].src1_ddq = cacheable
                ? src1_q8_store(ctx, dev[i].src1_ddf, (const void *) stream, ddq_bytes,
                                (size_t) ggml_nelements(src1), (size_t) ne10, qvariant)
                : dev[i].src1_ddq_alloc.alloc(ctx.pool(i), ddq_bytes);

            // quantize leaves the padded tail unwritten, clear it so pooled reuse is safe
            if (src1_padded_col_size != ne10) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(dev[i].src1_ddq, 0, src1_padded_col_size*nrows1*q8_1_ts/q8_1_bs)));
            }

            if (src1_on_device && src1_is_contiguous) {
                // Bracket the submit so the row below measures this kernel and not the
                // host setup that preceded it -- see ggml_sycl_prof_mark_gap().
                ggml_sycl_prof_mark_gap(src0);
                scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                     /*num_src=*/2, " : converting src1 to Q8_1");
                ggml_sycl_elide_f32_check_read(ctx, dev[i].src1_ddf, (size_t) nrows1 * ne10 * sizeof(float), src1);
                try {
                    quantize_row_q8_1_sycl<quantize_f>(dev[i].src1_ddf, dev[i].src1_ddq, ne10, nrows1, src1_padded_col_size, stream);
                } catch (sycl::exception const &exc) {
                    std::cerr << "Quantize_row_q8_1_sycl error" << exc.what() << "Exception caught at file:" << __FILE__
                              << ", line:" << __LINE__ << std::endl;
                    std::exit(1);
                }
                // The f16 twin of this conversion has had its own row since the profiler was
                // written; this one never did, so its cost was folded into whichever MUL_MAT
                // triggered it. That is a large thing to hide: it is the single most-called
                // operation in decode, ahead of every mat-vec.
                ggml_sycl_prof_mark_sub("QUANTIZE/src1/f32->q8_1",
                                        (uint64_t) nrows1 * ne10 * sizeof(float)
                                            + (uint64_t) nrows1 * src1_padded_col_size * q8_1_ts / q8_1_bs);
            }
            }
        }

        if (dst_on_device) {
            dev[i].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[i].row_high - dev[i].row_low)*ne1 : ggml_nelements(dst);
            dev[i].dst_dd = dev[i].dst_dd_alloc.alloc(ctx.pool(i), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_sycl_set_device(ctx.device);
        SYCL_CHECK(CHECK_TRY_ERROR(
            *src0_extra->events[ctx.device] =
                ctx.stream()->ext_oneapi_submit_barrier()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
                continue;
            }

            const bool src1_on_device = i == ctx.device;
            const bool  dst_on_device = i == ctx.device;
            const int64_t row_diff = dev[i].row_high - dev[i].row_low;

            ggml_sycl_set_device(i);
            queue_ptr stream = ctx.stream(i);

            // wait for main GPU data if necessary (once per device; stream is in-order)
            if (split && used_devices > 1 && i != ctx.device && src1_col_0 == 0) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier(
                    {*src0_extra->events[ctx.device]})));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                const size_t src1_ddq_i_offset = (i0*ne11 + src1_col_0) * src1_padded_col_size*q8_1_ts/q8_1_bs;

                // for split tensors the data begins at i0 == i0_offset_low
                char  *  src0_dd_i =  dev[i].src0_dd + (i0/i02_divisor) * (ne01*ne00*src0_ts)/src0_bs;
                float * src1_ddf_i = (float *) ((char *) dev[i].src1_ddf +
                    (i0*ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type));
                char  * src1_ddq_i = dev[i].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[i].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (i == ctx.device) {
                    dst_dd_i += dev[i].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (i != ctx.device) {
                        if constexpr (quantize_enabled) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            SYCL_CHECK(
                                CHECK_TRY_ERROR(stream
                                                    ->memcpy(src1_ddq_i, src1_ddq_i_source,
                                                             src1_ncols * src1_padded_col_size * q8_1_ts / q8_1_bs)
                                                    .wait()));
                        } else {
                            // src1 is not split, on the main device it lives at dev[ctx.device].src1_ddf
                            const char * src1_ddf_i_source = (const char *) dev[ctx.device].src1_ddf +
                                (i0 * ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type);

                            SYCL_CHECK(
                                CHECK_TRY_ERROR(dev2dev_memcpy(i, *stream, ctx.device, *main_stream, src1_ddf_i, src1_ddf_i_source,
                                                               src1_ncols * ne10 * ggml_type_size(src1->type))));
                        }
                    }
                } else {
                    if (src1_on_device) {
                        SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src1_ddf_i, src1, i03, i02, src1_col_0,
                                                           src1_col_0 + src1_ncols, stream));
                    } else {
                        GGML_ABORT("src1 is non-contiguous and not on device");
                    }

                    if constexpr (quantize_enabled) {
                        scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                             /*num_src=*/2, " : converting src1 to Q8_1");
                        try {

                            // quantize leaves the padded tail unwritten, clear it so pooled reuse is safe
                            if (src1_padded_col_size != ne10) {
                                SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(
                                    src1_ddq_i, 0, src1_ncols * src1_padded_col_size * q8_1_ts / q8_1_bs)));
                            }

                            quantize_row_q8_1_sycl<quantize_f>(src1_ddf_i, src1_ddq_i, ne10, src1_ncols,
                                                               src1_padded_col_size, stream);
                        } catch (const sycl::exception & exc) {
                            std::cerr << "Quantize_row_q8_1_sycl error" << exc.what()
                                      << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
                            std::exit(1);
                        }
                    }
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i02 % i02_divisor == 0) {
                    SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src0_dd_i, src0, i03, i02/i02_divisor, dev[i].row_low, dev[i].row_high, stream));
                }
                // the f32 mat-vecs read src1 as is; ggml_sycl_op_mul_mat_sycl checks its own paths
                if constexpr (!quantize_enabled) {
                    if (op != ggml_sycl_op_mul_mat_sycl && src1->type == GGML_TYPE_F32) {
                        ggml_sycl_elide_f32_check_read(ctx, src1_ddf_i, src1_ncols * ne10 * sizeof(float), src1);
                    }
                }
                // do the computation
                SYCL_CHECK(CHECK_TRY_ERROR(op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[i].row_low, dev[i].row_high, src1_ncols, src1_padded_col_size, stream)));

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[i].row_low;

                        SYCL_CHECK(CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                            dhf_dst_i, ne0 * sizeof(float), dst_dd_i,
                            row_diff * sizeof(float), row_diff * sizeof(float),
                            src1_ncols, dpct::device_to_device, *stream)));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        SYCL_CHECK(CHECK_TRY_ERROR(
                            stream->memcpy(dhf_dst_i, dst_dd_i,
                                           src1_ncols * ne0 * sizeof(float)).wait()));
                    }
                }

            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_sycl_info().device_count > 1) {
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if (i == ctx.device || dev[i].row_low == dev[i].row_high) {
                continue;
            }
            ggml_sycl_set_device(i);
            SYCL_CHECK(CHECK_TRY_ERROR(
                *src0_extra->events[i] =
                    ctx.stream(i)->ext_oneapi_submit_barrier()));
        }
        ggml_sycl_set_device(ctx.device);
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if (i == ctx.device || dev[i].row_low == dev[i].row_high) {
                continue;
            }
            SYCL_CHECK(CHECK_TRY_ERROR(
                ctx.stream()->ext_oneapi_submit_barrier(
                    {*src0_extra->events[i]})));
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


static void ggml_sycl_mul_mat_vec_p021(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                       const ggml_tensor *src1,
                                       ggml_tensor *dst) try {
    GGML_ASSERT(ggml_is_permuted(src0) && ggml_is_permuted(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]); // 0213 permutation
    GGML_ASSERT(src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]); // 0213 permutation
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    ggml_mul_mat_p021_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, ne02, ne12, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_mul_mat_vec_nc(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                     const ggml_tensor *src1,
                                     ggml_tensor *dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                || src0->type == GGML_TYPE_BF16
#endif
    );
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[1] == 1);
    GGML_ASSERT(src1->ne[3] == 1);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];
    const int64_t nb12 = src1->nb[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    const void * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

#ifdef GGML_SYCL_HAS_BF16
    if (src0->type == GGML_TYPE_BF16) {
        const int64_t stride0_x = src0->nb[0] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride1_x = src0->nb[1] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride2_x = src0->nb[2] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride3_x = src0->nb[3] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t channel_stride_y = nb12 / sizeof(float);
        ggml_mul_mat_vec_nc_bf16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                           stride0_x, stride1_x, stride2_x, stride3_x,
                                           ne02, ne12, channel_stride_y, main_stream);
        return;
    }
#endif

    const int64_t stride0_x = src0->nb[0] / sizeof(sycl::half);
    const int64_t stride1_x = src0->nb[1] / sizeof(sycl::half);
    const int64_t stride2_x = src0->nb[2] / sizeof(sycl::half);
    const int64_t stride3_x = src0->nb[3] / sizeof(sycl::half);

    const int64_t channel_stride_y = nb12 / sizeof(float);

    ggml_mul_mat_vec_nc_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                     stride0_x, stride1_x, stride2_x, stride3_x,
                                     ne02, ne12, channel_stride_y, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void k_compute_batched_ptrs(const sycl::half * src0_as_f16, const sycl::half * src1_as_f16, void * dst,
                                   const void ** ptrs_src, void ** ptrs_dst, int64_t ne12, int64_t ne13, int64_t ne23,
                                   size_t nb02, size_t nb03, size_t nb12, size_t nb13, size_t nbd2, size_t nbd3,
                                   int64_t r2, int64_t r3, const sycl::nd_item<3> & item_ct1) {
    const int64_t i13 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i12 = item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    const uint8_t * src0_bytes = reinterpret_cast<const uint8_t *>(src0_as_f16);
    const uint8_t * src1_bytes = reinterpret_cast<const uint8_t *>(src1_as_f16);
    uint8_t *       dst_bytes  = static_cast<uint8_t *>(dst);

    ptrs_src[0 * ne23 + i12 + i13 * ne12] = src0_bytes + i02 * nb02 + i03 * nb03;
    ptrs_src[1 * ne23 + i12 + i13 * ne12] = src1_bytes + i12 * nb12 + i13 * nb13;
    ptrs_dst[0 * ne23 + i12 + i13 * ne12] = dst_bytes + i12 * nbd2 + i13 * nbd3;
}

static void ggml_sycl_mul_mat_batched_sycl(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    // TODO: see https://github.com/ggml-org/llama.cpp/pull/13155
    // Batched mul_mat requires a rewrite to support both oneDNN and non-contiguous dst
    GGML_ASSERT(ggml_is_contiguous(dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr queue = ctx.stream();

    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    const sycl::half * src0_f16 = static_cast<const sycl::half *>(src0->data);
    float *            dst_ddf  = static_cast<float *>(dst->data);

    const sycl::half * src1_f16       = static_cast<const sycl::half *>(src1->data);
#if GGML_SYCL_DNNL
    const size_t       type_size_src0 = ggml_type_size(src0->type);
#endif
    const size_t       type_size_src1 = ggml_type_size(src1->type);

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // SRC1 strides
    int64_t                          s11 = nb11 / type_size_src1;
    int64_t                          s12 = nb12 / type_size_src1;
    int64_t                          s13 = nb13 / type_size_src1;
    ggml_sycl_pool_alloc<sycl::half> src1_f16_alloc(ctx.pool());

    // convert src1 to fp16
    if (src1->type != GGML_TYPE_F16) {
        scope_op_debug_print    scope_dbg_print(__func__, "/to_fp16_nc_sycl", dst, /*num_src=*/2,
                                                " : converting src1 to fp16");

#if GGML_SYCL_DNNL
        // iterate tensor dims and find the slowest moving dim and stride
        int last_dim=0;
        int last_str=0;
        size_t largest_str=0;
        for(int i = 0; i< 4; i++){
            // last stride is always the largest
            if(src1->nb[i] == largest_str){
                if(src1->ne[last_dim] == 1){
                    last_str = i;
                    last_dim = i;
                }
            }
            if(src1->nb[i] > largest_str){
                largest_str = src1->nb[i];
                last_str = i;
                last_dim = i;
            }

        }
        // oneDNN handles strided data and does not need overhead of ggml_get_to_fp16_nc_sycl
        const int64_t ne_src1 = src1->nb[last_str] * src1->ne[last_dim] / type_size_src1;
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_sycl_t to_fp16_sycl = ggml_get_src1_to_fp16_sycl(src1->type, dst);
        GGML_ASSERT(to_fp16_sycl != nullptr);
        to_fp16_sycl(src1_f16, src1_f16_alloc.get(), ne_src1, queue);
# else
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_nc_sycl_t to_fp16_nc_sycl = ggml_get_src1_to_fp16_nc_sycl(src1->type);
        GGML_ASSERT(to_fp16_nc_sycl != nullptr);
        to_fp16_nc_sycl(src1_f16, src1_f16_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, queue);
#endif

        src1_f16 = src1_f16_alloc.get();
        s11      = ne10;
        s12      = ne11 * s11;
        s13      = ne12 * s12;

        is_src1_cont_2 = true;
    }

    ggml_sycl_pool_alloc<sycl::half> dst_f16(ctx.pool());

    dpct::library_data_t mkl_compute_type = dpct::library_data_t::real_float;
    dpct::library_data_t mkl_data_type    = dpct::library_data_t::real_float;

    // dst strides
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    const float alpha_f32 = 1.0f;
    const float beta_f32  = 0.0f;

    const void * alpha = &alpha_f32;
    const void * beta  = &beta_f32;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne01 == static_cast<int64_t>(nb1/nb0));
    GGML_ASSERT(ne10 == ne00);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;
    // supports_op rejects a->ne[3] != b->ne[3]; oneDNN's dim-2/3 flattening relies on r3 == 1
    GGML_ASSERT(r3 == 1);

#if GGML_SYCL_DNNL
    if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
            int64_t str_a0 = nb00 / type_size_src0;
            int64_t str_a1 = nb01 / type_size_src0;
            int64_t str_a2 = nb02 / type_size_src0;

            int64_t str_b0 = nb10 / type_size_src1;
            int64_t str_b1 = nb11 / type_size_src1;
            int64_t str_b2 = nb12 / type_size_src1;

            auto launch_gemm_for_batches =
                [&ctx, queue](const sycl::half * src0, const sycl::half * src1, float * dst, int64_t a0, int64_t a1,
                              int64_t batcha, int64_t /*b0*/, int64_t b1, int64_t batchb, int64_t sa0, int64_t sa1,
                              int64_t sa2, int64_t sb0, int64_t sb1, int64_t sb2, int64_t /*sd2*/) {
                    DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0, DnnlGemmWrapper::to_dt<sycl::half>(), sa0, sa1, sa2,
                                          src1, DnnlGemmWrapper::to_dt<sycl::half>(), sb0, sb1, sb2, dst,
                                          DnnlGemmWrapper::to_dt<float>(), queue, batcha, batchb);
                };

            const bool cont_batches_dim2_a = nb02 * ne02 == nb03;
            const bool cont_batches_dim2_b = nb12 * ne12 == nb13;
            const bool cont_batches_dim3_a = ne02 == 1 && nb02 * ne01 == nb03;
            const bool cont_batches_dim3_b = ne12 == 1 && nb12 * ne11 == nb13;
            if (cont_batches_dim2_a && cont_batches_dim2_b) {
                // A batch is considered contiguous if the dimension 2 is not strided
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a2, str_b0, str_b1,
                        str_b2, nb2 / sizeof(float));
            } else if (cont_batches_dim3_a && cont_batches_dim3_b) {
                // This case is similar to the one above with the difference that only the batch in dimension 3 is used and the dimension 2 is of size 1.
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                int64_t str_a3 = nb03 / type_size_src0;
                int64_t str_b3 = nb13 / type_size_src1;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a3, str_b0, str_b1,
                        str_b3, nb2 / sizeof(float));
            } else {
                for (int64_t b_a = 0; b_a < ne03; b_a++) {
                    const sycl::half *src0_f16_shifted
                            = src0_f16 + (nb03 * b_a / type_size_src0);
                    const sycl::half *src1_f16_shifted
                            = src1_f16 + (nb13 * b_a / type_size_src1);
                    float *dst_shifted = dst_ddf + (nb3 * b_a / sizeof(float));
                    int64_t batches0 = ne02;
                    int64_t batches1 = ne12;
                    launch_gemm_for_batches(src0_f16_shifted, src1_f16_shifted, dst_shifted,
                            ne00, ne01, batches0, ne10, ne11, batches1, str_a0, str_a1,
                            str_a2, str_b0, str_b1, str_b2, nb2 / sizeof(float));
                }
            }

    }
    else
#endif
    {
        if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
            // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
            const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
            const int64_t smb = ne12 == 1 ? s13       : s12;

            // there is no broadcast and src0, src1 are contiguous across dims 2, 3
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(*queue, oneapi::mkl::transpose::trans,
                                                        oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                                                        src0_f16, dpct::library_data_t::real_half, nb01 / nb00, sma,
                                                        src1_f16, dpct::library_data_t::real_half, s11, smb, beta, dst_ddf,
                                                        mkl_data_type, ne0, ne1 * ne0, ne12 * ne13, mkl_compute_type)));
        } else {
            const int64_t ne23 = ne12 * ne13;

            ggml_sycl_pool_alloc<const void *> ptrs_src(ctx.pool(), 2 * ne23);
            ggml_sycl_pool_alloc<void *>       ptrs_dst(ctx.pool(), 1 * ne23);
#ifdef GGML_SYCL_GRAPH
            const auto acquired = ctx.matrix_info.acquire(*queue, ctx.recording_graph);
#else
            const auto acquired = ctx.matrix_info.acquire(*queue);
#endif
            matrix_info_t<float> * const matrix_info      = acquired.first;
            const size_t                 matrix_info_slot = acquired.second;

            const sycl::range<3> local_dims(1, 16, 16);
            const sycl::range<3> global_dims(1, ((size_t) ne12 + 15) / 16 * 16, ((size_t) ne13 + 15) / 16 * 16);
            queue->submit([&](sycl::handler & cgh) {
                const void ** ptrs_src_get = ptrs_src.get();
                void **       ptrs_dst_get = ptrs_dst.get();
                size_t        nb12_scaled  = src1->type == GGML_TYPE_F16 ? nb12 : s12 * sizeof(sycl::half);
                size_t        nb13_scaled  = src1->type == GGML_TYPE_F16 ? nb13 : s13 * sizeof(sycl::half);
                cgh.parallel_for(sycl::nd_range<3>(global_dims, local_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_compute_batched_ptrs(src0_f16, src1_f16, dst_ddf, ptrs_src_get, ptrs_dst_get, ne12, ne13, ne23, nb02,
                                           nb03, nb12_scaled, nb13_scaled, nbd2, nbd3, r2, r3, item_ct1);
                });
            });

            SYCL_CHECK(CHECK_TRY_ERROR([&]() {
                const sycl::event gemm_ev = dpct::gemm_batch(
                    *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                    (const void **) (ptrs_src.get() + 0 * ne23), dpct::library_data_t::real_half, nb01 / nb00,
                    (const void **) (ptrs_src.get() + 1 * ne23), dpct::library_data_t::real_half, s11, beta,
                    (void **) (ptrs_dst.get() + 0 * ne23), mkl_data_type, ne0, ne23, mkl_compute_type, matrix_info);
                ctx.matrix_info.arm(matrix_info_slot, gemm_ev);
            }()));
        }
    }
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

// A BF16 src0 batched in dims 2/3 (Qwen4's PLE runs a depthwise conv as a mat-vec per channel) otherwise
// reaches the generic path, which issues one GEMM per dim-2 slice. Here dim 2 is one oneDNN matmul and
// dim 3 a loop of them.
static bool ggml_sycl_mul_mat_batched_bf16_native_ok(const ggml_tensor * src0, const ggml_tensor * src1,
                                                     const ggml_tensor * dst) {
#ifdef GGML_SYCL_HAS_BF16
    if (g_ggml_sycl_bf16mm == 0 || src0->type != GGML_TYPE_BF16 || src0->ne[2] * src0->ne[3] <= 1 ||
        dst->type != GGML_TYPE_F32 || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        src1->ne[1] < 1 || src1->ne[1] > 8 || ggml_backend_buffer_is_sycl_split(src0->buffer) ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    return ggml_sycl_src1_prec_allows(dst, GGML_PREC_F32);
#else
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#endif
}

static bool ggml_sycl_mul_mat_batched_bf16_ok(const ggml_tensor * src0, const ggml_tensor * src1,
                                              const ggml_tensor * dst) {
#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    if (src0->type != GGML_TYPE_BF16 || src0->ne[2] * src0->ne[3] <= 1 || dst->type != GGML_TYPE_F32 ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        ggml_backend_buffer_is_sycl_split(src0->buffer) || !ggml_is_contiguous(src0) ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || !ggml_sycl_src1_prec_allows(dst, GGML_PREC_BF16) ||
        !g_ggml_sycl_enable_dnn || !ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    // oneDNN matmul is wrong on base pointers that are only 2-byte aligned, and the dim-3 loop shifts them
    const size_t align = 64;
    const size_t src1_slice = src1->ne[0] * src1->ne[1] * src1->ne[2] * ggml_type_size(GGML_TYPE_BF16);
    return src1->ne[3] == 1 ||
           ((src0->ne[3] == 1 || src0->nb[3] % align == 0) && src1_slice % align == 0 && dst->nb[3] % align == 0);
#else
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#endif
}

static void ggml_sycl_mul_mat_batched_bf16(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) try {
    if (ggml_sycl_mul_mat_batched_bf16_native_ok(src0, src1, dst)) {
        if (src1->type == GGML_TYPE_F32) {
            ggml_sycl_elide_f32_check_read(ctx, src1->data, (size_t) ggml_nelements(src1) * sizeof(float), src1);
        }
        ggml_sycl_mul_mat_batched_bf16_vec(ctx, src0, src1, dst);
        return;
    }
#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    using bf16_t = sycl::ext::oneapi::bfloat16;
    GGML_TENSOR_BINARY_OP_LOCALS
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const queue_ptr queue = ctx.stream();

    const bf16_t *               src1_bf16 = static_cast<const bf16_t *>(src1->data);
    ggml_sycl_pool_alloc<bf16_t> src1_bf16_alloc(ctx.pool());
    if (src1->type != GGML_TYPE_BF16) {
        const int64_t ne = ggml_nelements(src1);
        ggml_sycl_elide_f32_check_read(ctx, src1->data, ne * sizeof(float), src1);
        const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
        GGML_ASSERT(to_bf16_sycl != nullptr);
        to_bf16_sycl(src1->data, src1_bf16_alloc.alloc(ne), ne, queue);
        src1_bf16 = src1_bf16_alloc.get();
    }

    // dim 2 broadcasts inside the matmul (src0 slice i12 / r2); dim 3 is one matmul per src1 slice
    const int64_t r3 = ne13 / ne03;
    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        DnnlGemmWrapper::gemm(ctx, ne01, ne11, ne00, (const char *) src0->data + (i13 / r3) * nb03,
                              DnnlGemmWrapper::to_dt<bf16_t>(), 1, nb01 / sizeof(bf16_t), nb02 / sizeof(bf16_t),
                              src1_bf16 + i13 * ne12 * ne11 * ne10, DnnlGemmWrapper::to_dt<bf16_t>(), 1, ne10,
                              ne11 * ne10, (char *) dst->data + i13 * nb3, DnnlGemmWrapper::to_dt<float>(), queue,
                              ne02, ne12);
    }
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_ABORT("BF16 batched mul_mat needs oneDNN");
#endif
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

enum class mul_mat_algo {
    DMMV         = 0,
    MMVQ         = 1,
    MUL_MAT_SYCL = 2,
};

inline bool ggml_sycl_supports_mmq(enum ggml_type type) {
    // Q4_0-Q8_0 first for B580 check, rest stay off
    // K-quants need tile rework: QI > WARP_SIZE breaks x_dm layout, hangs or miscomputes
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_mul_mat_sycl(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return !g_ggml_sycl_prioritize_dmmv;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_mmvq(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

static bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

static bool ggml_sycl_supports_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// src0 types ggml_sycl_mul_mat() can actually run, i.e. those reachable through
// mmvq, dmmv or the dequantise-then-GEMM fallback. The dispatches GGML_ABORT() on
// a type they do not implement instead of declining it, so a quant type missing
// from every path (Q2_0, at the time of writing) brings the process down rather
// than falling back to CPU. Keep in sync with ggml_get_to_fp16_sycl().
static bool ggml_sycl_supports_mul_mat(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
#endif
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// Helper functions to unify device memory allocation for both async and sync paths
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        // async_malloc throws on out-of-memory; return nullptr like the sync path so callers can fall back.
        void * ptr = nullptr;
        try {
            ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: async_malloc of %zu bytes failed: %s\n", __func__, size, e.what());
            ggml_sycl_memtrace_fail(GGML_SYCL_MEM_ASYNC, size);
            return nullptr;
        }
        ggml_sycl_memtrace_add(GGML_SYCL_MEM_ASYNC, ptr, size);
        return ptr;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    return ggml_sycl_malloc_device(size, *stream);
}

static inline void sycl_ext_free(dpct::queue_ptr stream, void * ptr) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        ggml_sycl_memtrace_del(ptr);
        syclex::async_free(*stream, ptr);
        return;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    ggml_sycl_free_device(ptr, *stream);
}

// RAII wrapper for temporary reorder buffers with optional host memory fallback.
// When device allocation fails and GGML_SYCL_HOST_MEM_FALLBACK is enabled,
// falls back to host memory so the reorder kernel can still run (over PCIe).
// Device access to host memory requires Linux kernel 6.8+ (Ubuntu 26.04+).
struct sycl_reorder_temp_buffer {
    void *          ptr  = nullptr;
    dpct::queue_ptr stream;

    sycl_reorder_temp_buffer(dpct::queue_ptr stream, size_t size) : stream(stream) {
        ptr = sycl_ext_malloc_device(stream, size);
#ifdef GGML_SYCL_HOST_MEM_FALLBACK
        if (!ptr) {
            ptr = sycl::malloc_host(size, *stream);
            if (ptr) {
                host_fallback = true;
                GGML_LOG_WARN("%s: device alloc of %zu bytes failed, using host memory fallback\n", __func__, size);
            }
        }
#endif
    }

    ~sycl_reorder_temp_buffer() {
        if (!ptr) {
            return;
        }
        if (host_fallback) {
            try {
                stream->wait_and_throw();
            } catch (const std::exception & exc) {
                GGML_LOG_ERROR("%s: exception waiting on reorder stream: %s\n", __func__, exc.what());
            }
            sycl::free(ptr, *stream);
        } else {
            sycl_ext_free(stream, ptr);
        }
    }

    explicit operator bool() const { return ptr != nullptr; }

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

// Reorder a 2D tensor of quantized blocks in place into [head of every block][tail of every block] without a
// full-size temporary copy. The head is the contiguous `head_bytes` at `head_offset` inside each block. Heads only
// move towards the front, so they are packed in chunks that never overwrite unread blocks. The tail overlaps
// blocks that are not packed yet, so `write_tail(x, ib, tail, nblocks)` first writes every block's remaining fields
// (in their final layout, relative to the start of the tail) into a side buffer that is copied to the end afterwards.
template <typename block_t, typename tail_fn_t>
static bool reorder_qw_planar(const char * name, uint8_t * data_device, size_t size, size_t head_offset,
                              size_t head_bytes, tail_fn_t write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));

    const int64_t nblocks    = size / sizeof(block_t);
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / sizeof(block_t)));
    sycl_reorder_temp_buffer tmp(stream, chunk_blocks * sizeof(block_t));
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_blocks * sizeof(block_t));
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event event = stream->parallel_for(nblocks, [=](auto i) {
        const int64_t ib = i;
        write_tail(((const block_t *) data_device)[ib], ib, tail_buf, nblocks);
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);

        SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(tmp_buf, data_device + b0 * sizeof(block_t),
                                                          n_chunk * sizeof(block_t))));
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait();
        }

        uint8_t * head_ptr = data_device + b0 * head_bytes;
        event = stream->parallel_for(n_chunk, [=](auto i) {
            const int64_t   ib  = i;
            const uint8_t * src = tmp_buf + ib * sizeof(block_t) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                head_ptr[ib * head_bytes + j] = src[j];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }

    SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(data_device + head_bytes * nblocks, tail_buf, tail_bytes)));
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const size_t ncols, const size_t nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ncols * nrows / 2 == size / sizeof(block_q4_0) * (QK4_0 / 2));
    return reorder_qw_planar<block_q4_0>(__func__, data_device, size, offsetof(block_q4_0, qs), QK4_0 / 2,
        [](const block_q4_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q8_0(uint8_t * data_device, const size_t ncols, const size_t nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ncols * nrows == size / sizeof(block_q8_0) * QK8_0);
    return reorder_qw_planar<block_q8_0>(__func__, data_device, size, offsetof(block_q8_0, qs), QK8_0,
        [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q4_K>(__func__, data_device, size, offsetof(block_q4_K, qs), QK_K / 2,
        [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

// Reorder each Q8_0 expert slice into a self-contained [qs][d] SoA layout, a few experts at a time.
static bool reorder_qw_q8_0_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q8_0) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_q8_0));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const size_t total_blocks = (size_t) blocks_per_expert * (size_t) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const size_t       gb   = gb_;
            const int64_t      e    = (int64_t) (gb / (size_t) blocks_per_expert);
            const int64_t      ib   = (int64_t) (gb % (size_t) blocks_per_expert);
            const block_q8_0 * x    = (const block_q8_0 *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr = base;
            auto * d_ptr  = (sycl::half *) (qs_ptr + (size_t) blocks_per_expert * QK8_0);

            for (int j = 0; j < QK8_0; ++j) {
                *((int8_t *) qs_ptr + ib * QK8_0 + j) = x[ib].qs[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each expert slice into a self-contained SoA layout.
// Like the MXFP4 version below, this goes a few experts at a time through a small temporary:
// a whole-tensor temporary (GBs for large MoE models) can exceed the VRAM left on a nearly full card.
static bool reorder_qw_q4_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q4_K) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_q4_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const size_t total_blocks = (size_t) blocks_per_expert * (size_t) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const size_t       gb   = gb_;
            const int64_t      e    = (int64_t) (gb / (size_t) blocks_per_expert);
            const int64_t      ib   = (int64_t) (gb % (size_t) blocks_per_expert);
            const block_q4_K * x    = (const block_q4_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * scales_ptr = qs_ptr + (size_t) (QK_K / 2) * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + (size_t) K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q5_K expert slice into [qs][qh][scales][dm], a few experts at a time (see Q4_K above).
static bool reorder_qw_q5_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q5_K) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_q5_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const size_t total_blocks = (size_t) blocks_per_expert * (size_t) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const size_t       gb   = gb_;
            const int64_t      e    = (int64_t) (gb / (size_t) blocks_per_expert);
            const int64_t      ib   = (int64_t) (gb % (size_t) blocks_per_expert);
            const block_q5_K * x    = (const block_q5_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * qh_ptr     = qs_ptr + (size_t) (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (size_t) (QK_K / 8) * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + (size_t) K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                qh_ptr[ib * (QK_K / 8) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q6_K expert slice into [ql][qh][scales][d], a few experts at a time (see Q4_K above).
static bool reorder_qw_q6_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q6_K) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_q6_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const size_t total_blocks = (size_t) blocks_per_expert * (size_t) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const size_t       gb   = gb_;
            const int64_t      e    = (int64_t) (gb / (size_t) blocks_per_expert);
            const int64_t      ib   = (int64_t) (gb % (size_t) blocks_per_expert);
            const block_q6_K * x    = (const block_q6_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * ql_ptr     = base;
            auto * qh_ptr     = ql_ptr + (size_t) (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (size_t) (QK_K / 4) * blocks_per_expert;
            auto * d_ptr      = (sycl::half *) (scales_ptr + (size_t) (QK_K / 16) * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                ql_ptr[ib * (QK_K / 2) + j] = x[ib].ql[j];
            }
            for (int j = 0; j < QK_K / 4; ++j) {
                qh_ptr[ib * (QK_K / 4) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x[ib].scales[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}


static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q2_K>(__func__, data_device, size, offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q3_K>(__func__, data_device, size, offsetof(block_q3_K, qs), QK_K / 4,
        [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * hmask  = tail;
            uint8_t * scales = hmask + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                hmask[ib * (QK_K / 8) + j] = x.hmask[j];
            }
            for (int j = 0; j < 12; ++j) {
                scales[ib * 12 + j] = x.scales[j];
            }
            ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
        }, stream);
}


static bool reorder_qw_q5_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q5_K>(__func__, data_device, size, offsetof(block_q5_K, qs), QK_K / 2,
        [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                qh[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q6_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q6_K>(__func__, data_device, size, offsetof(block_q6_K, ql), QK_K / 2,
        [](const block_q6_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 4) * nblocks;
            for (int j = 0; j < QK_K / 4; ++j) {
                qh[ib * (QK_K / 4) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half *) (scales + (QK_K / 16) * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_iq3_s(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_s>(__func__, data_device, size, offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

static bool reorder_qw_iq3_xxs(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_xxs>(__func__, data_device, size, offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

// IQ4_NL / IQ4_XS: the qs go to the front, everything before them (d, plus the IQ4_XS scales) is the block's
// record in the tail
template <typename block_t>
static bool reorder_qw_iq4(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    constexpr size_t record_size = offsetof(block_t, qs);
    return reorder_qw_planar<block_t>(__func__, data_device, size, record_size, sizeof(block_t) - record_size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t) {
            const uint8_t * record = reinterpret_cast<const uint8_t *>(&x);
            for (size_t j = 0; j < record_size; ++j) {
                tail[ib * record_size + j] = record[j];
            }
        }, stream);
}

// Reorder a slice into the streams of its layout table (ggml_sycl_layout): the first field, which has a stream of
// its own, is the planar head, the other fields the tail.
template <typename block_t> static bool reorder_qw_layout(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    return reorder_qw_planar<block_t>(
        __func__, data_device, size, L::seg[0].aos, L::seg[0].size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(&x);
            for (int f = 1; f < L::N; ++f) {
                uint8_t * dst = tail + ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * L::seg[0].size;
                for (int j = 0; j < L::seg[f].size; ++j) {
                    dst[j] = b[L::seg[f].aos + j];
                }
            }
        },
        stream);
}

template <typename F> static bool ggml_sycl_visit_reorder_type(ggml_type type, F && fn) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            return fn(static_cast<block_q4_0 *>(nullptr));
        case GGML_TYPE_Q8_0:
            return fn(static_cast<block_q8_0 *>(nullptr));
        case GGML_TYPE_Q2_K:
            return fn(static_cast<block_q2_K *>(nullptr));
        case GGML_TYPE_Q3_K:
            return fn(static_cast<block_q3_K *>(nullptr));
        case GGML_TYPE_Q4_K:
            return fn(static_cast<block_q4_K *>(nullptr));
        case GGML_TYPE_Q5_K:
            return fn(static_cast<block_q5_K *>(nullptr));
        case GGML_TYPE_Q6_K:
            return fn(static_cast<block_q6_K *>(nullptr));
        case GGML_TYPE_IQ4_NL:
            return fn(static_cast<block_iq4_nl *>(nullptr));
        case GGML_TYPE_IQ4_XS:
            return fn(static_cast<block_iq4_xs *>(nullptr));
        case GGML_TYPE_IQ3_S:
            return fn(static_cast<block_iq3_s *>(nullptr));
        case GGML_TYPE_IQ3_XXS:
            return fn(static_cast<block_iq3_xxs *>(nullptr));
        case GGML_TYPE_IQ2_XXS:
            return fn(static_cast<block_iq2_xxs *>(nullptr));
        case GGML_TYPE_IQ2_XS:
            return fn(static_cast<block_iq2_xs *>(nullptr));
        case GGML_TYPE_IQ2_S:
            return fn(static_cast<block_iq2_s *>(nullptr));
        default:
            return false;
    }
}

template <typename block_t>
static bool unreorder_qw_slices(const char * name, uint8_t * data_device, int64_t ne2, size_t nb2, size_t nbytes,
                                dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    constexpr size_t head_offset = (size_t) L::seg[0].aos;
    constexpr size_t head_bytes  = (size_t) L::seg[0].size;
    static_assert(sizeof(block_t) > head_bytes, "canonical block must be larger than its first planar field");

    const int64_t n_slices    = ne2 > 1 ? ne2 : 1;
    const size_t  slice_bytes = ne2 > 1 ? nb2 : nbytes;
    GGML_ASSERT(nbytes == (size_t) n_slices * slice_bytes);
    GGML_ASSERT(slice_bytes % sizeof(block_t) == 0);
    if (slice_bytes == 0) {
        return true;
    }

    const int64_t nblocks    = (int64_t) (slice_bytes / sizeof(block_t));
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * (size_t) nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for unreorder tail buffer\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    constexpr size_t max_chunk_bytes = 32u << 20;
    const int64_t    chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / head_bytes));
    sycl_reorder_temp_buffer head_tmp(stream, (size_t) chunk_blocks * head_bytes);
    if (!head_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for unreorder head buffer\n", name,
                      (size_t) chunk_blocks * head_bytes);
        return false;
    }
    uint8_t * head_buf = static_cast<uint8_t *>(head_tmp.ptr);

    for (int64_t s = 0; s < n_slices; ++s) {
        uint8_t * slice_dev = data_device + (size_t) s * slice_bytes;

        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tail_buf, slice_dev + head_bytes * (size_t) nblocks, tail_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            stream->wait();
        }

        // Write canonical blocks from back to front so [b0 * sizeof(block_t) .. b1 * sizeof(block_t))
        // stays strictly ahead of remaining packed heads [0 .. b0 * head_bytes).
        for (int64_t b1 = nblocks; b1 > 0; b1 -= chunk_blocks) {
            const int64_t b0      = std::max<int64_t>(0, b1 - chunk_blocks);
            const int64_t n_chunk = b1 - b0;

            SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(head_buf, slice_dev + (size_t) b0 * head_bytes, (size_t) n_chunk * head_bytes)));
            if (!g_ggml_sycl_use_async_mem_op) {
                stream->wait();
            }

            uint8_t * out_ptr = slice_dev + (size_t) b0 * sizeof(block_t);
            auto      ev      = stream->parallel_for(n_chunk, [=](auto i) {
                const int64_t   idx = i;
                const int64_t   ib  = b0 + idx;
                const uint8_t * h   = head_buf + (size_t) idx * head_bytes;
                uint8_t *       blk = out_ptr + (size_t) idx * sizeof(block_t);

                for (size_t j = 0; j < head_bytes; ++j) {
                    blk[head_offset + j] = h[j];
                }
                for (int f = 1; f < L::N; ++f) {
                    const uint8_t * src =
                        tail_buf + (ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * (int64_t) head_bytes);
                    for (int j = 0; j < L::seg[f].size; ++j) {
                        blk[L::seg[f].aos + j] = src[j];
                    }
                }
            });
            if (!g_ggml_sycl_use_async_mem_op) {
                ev.wait_and_throw();
            }
        }
    }

    stream->wait();
    return true;
}

template <typename block_t>
static bool unreorder_qw_host_range_typed(const ggml_tensor * base, size_t base_offset, void * dst_host, size_t size,
                                          dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    const size_t  total_bytes = ggml_nbytes(base);
    const int64_t n_slices    = base->ne[2] > 1 ? base->ne[2] : 1;
    const size_t  slice_bytes = base->ne[2] > 1 ? (size_t) base->nb[2] : total_bytes;
    GGML_ASSERT(total_bytes == (size_t) n_slices * slice_bytes);
    GGML_ASSERT(slice_bytes % sizeof(block_t) == 0);
    if (size == 0 || slice_bytes == 0) {
        return true;
    }

    const int64_t nblocks    = (int64_t) (slice_bytes / sizeof(block_t));
    const size_t  req_end    = base_offset + size;
    const int64_t slice_lo_s = (int64_t) (base_offset / slice_bytes);
    const int64_t slice_hi_s = (int64_t) ((req_end + slice_bytes - 1) / slice_bytes);
    GGML_ASSERT(slice_hi_s <= n_slices);

    const size_t max_chunk_bytes = 8u << 20;
    const int64_t max_chunk_blocks = std::max<int64_t>(1, max_chunk_bytes / sizeof(block_t));
    std::vector<uint8_t> chunk_streams;

    for (int64_t s = slice_lo_s; s < slice_hi_s; ++s) {
        const size_t slice_start = (size_t) s * slice_bytes;
        const size_t local_lo    = base_offset > slice_start ? base_offset - slice_start : 0;
        const size_t local_hi    = std::min(slice_bytes, req_end - slice_start);
        const int64_t b_lo       = (int64_t) (local_lo / sizeof(block_t));
        const int64_t b_hi       = (int64_t) ((local_hi + sizeof(block_t) - 1) / sizeof(block_t));
        const uint8_t * slice_dev = static_cast<const uint8_t *>(base->data) + slice_start;

        const int64_t chunk_cap = std::min(b_hi - b_lo, max_chunk_blocks);
        if ((size_t) chunk_cap * sizeof(block_t) > chunk_streams.size()) {
            chunk_streams.resize((size_t) chunk_cap * sizeof(block_t));
        }

        for (int64_t b0 = b_lo; b0 < b_hi; b0 += chunk_cap) {
            const int64_t b1 = std::min(b0 + chunk_cap, b_hi);
            const int64_t cn = b1 - b0;

            for (int f = 0; f < L::N; ++f) {
                if (L::seg[f].join) {
                    continue;
                }
                const int pre    = ggml_sycl_layout_pre<L>(f);
                const int stride = ggml_sycl_layout_stride<L>(f);
                SYCL_CHECK(CHECK_TRY_ERROR(
                    stream->memcpy(chunk_streams.data() + (size_t) cn * pre,
                                   slice_dev + (size_t) nblocks * pre + (size_t) b0 * stride, (size_t) cn * stride)));
            }
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

            for (int64_t idx = 0; idx < cn; ++idx) {
                uint8_t       canon[sizeof(block_t)];
                const int64_t ib = b0 + idx;
                for (int f = 0; f < L::N; ++f) {
                    const uint8_t * src = chunk_streams.data() + (size_t) cn * ggml_sycl_layout_pre<L>(f) +
                                          (size_t) idx * ggml_sycl_layout_stride<L>(f) + ggml_sycl_layout_off<L>(f);
                    std::memcpy(canon + L::seg[f].aos, src, (size_t) L::seg[f].size);
                }
                const size_t blk_lo   = (size_t) ib * sizeof(block_t);
                const size_t blk_hi   = blk_lo + sizeof(block_t);
                const size_t copy_lo  = std::max(blk_lo, local_lo);
                const size_t copy_hi  = std::min(blk_hi, local_hi);
                const size_t dst_off  = (slice_start + copy_lo) - base_offset;
                std::memcpy(static_cast<uint8_t *>(dst_host) + dst_off, canon + (copy_lo - blk_lo), copy_hi - copy_lo);
            }
        }
    }
    return true;
}

bool ggml_sycl_unreorder_device_raw(ggml_type type, uint8_t * data_device, int64_t ne2, size_t nb2, size_t nbytes,
                                    dpct::queue_ptr stream) {
    const bool ok = ggml_sycl_visit_reorder_type(type, [&](auto * tag) {
        using block_t = std::remove_pointer_t<decltype(tag)>;
        return unreorder_qw_slices<block_t>(__func__, data_device, ne2, nb2, nbytes, stream);
    });
    if (!ok) {
        GGML_LOG_WARN("%s: unsupported or failed un-reorder for type %s\n", __func__, ggml_type_name(type));
    }
    return ok;
}

void ggml_sycl_unreorder_host_range(const ggml_tensor * base, size_t base_offset, void * dst_host, size_t size,
                                    dpct::queue_ptr stream) {
    const bool ok = ggml_sycl_visit_reorder_type(base->type, [&](auto * tag) {
        using block_t = std::remove_pointer_t<decltype(tag)>;
        return unreorder_qw_host_range_typed<block_t>(base, base_offset, dst_host, size, stream);
    });
    GGML_ASSERT(ok && "reordered tensor type must have an un-reorder layout handler");
}

// Reorder each expert slice on its own with the type's dense reorder: its layout is the one the dense
// kernels, the MoE mat-vec and the grouped GEMM (ggml_sycl_layout) read.
template <typename F>
static bool reorder_qw_each_expert(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, F && reorder) {
    for (int64_t e = 0; e < n_expert; ++e) {
        if (!reorder(data_device + e * expert_bytes, expert_bytes)) {
            // experts before e are reordered and cannot be read as plain blocks
            if (e > 0) {
                GGML_ABORT("%s: reorder failed after %lld of %lld experts", __func__, (long long) e, (long long) n_expert);
            }
            return false;
        }
    }
    return true;
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t * data_device = (uint8_t *) src0->data;
    size_t ncols = src0->ne[0];
    size_t nrows = src0->ne[1];
    size_t size = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                return reorder_qw_q8_0_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q2_K:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_q2_k(x, n, 0, stream); });
            case GGML_TYPE_Q3_K:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_q3_k(x, n, 0, stream); });
            case GGML_TYPE_IQ3_XXS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_iq3_xxs(x, n, stream); });
            case GGML_TYPE_IQ3_S:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_iq3_s(x, n, stream); });
            case GGML_TYPE_IQ2_XXS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xxs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_XS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_S:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_s>(x, n, stream);
                });
            case GGML_TYPE_IQ4_XS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_iq4<block_iq4_xs>(x, n, stream);
                });
            case GGML_TYPE_Q4_K:
                return reorder_qw_q4_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q5_K:
                return reorder_qw_q5_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q6_K:
                return reorder_qw_q6_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_MXFP4:
                return false; // MXFP4 MoE reorder kernels were dropped; keep the plain layout.
            default:
                return false;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            return reorder_qw_q4_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q8_0:
            return reorder_qw_q8_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q2_K:
            return reorder_qw_q2_k(data_device, size, 0, stream);
        case GGML_TYPE_Q3_K:
            return reorder_qw_q3_k(data_device, size, 0, stream);
        case GGML_TYPE_Q4_K:
            return reorder_qw_q4_k(data_device, size, 0, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k(data_device, size, 0, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k(data_device, size, 0, stream);
        case GGML_TYPE_IQ3_XXS:
            return reorder_qw_iq3_xxs(data_device, size, stream);
        case GGML_TYPE_IQ4_NL:
            return reorder_qw_iq4<block_iq4_nl>(data_device, size, stream);
        case GGML_TYPE_IQ4_XS:
            return reorder_qw_iq4<block_iq4_xs>(data_device, size, stream);
        case GGML_TYPE_IQ3_S:
            return reorder_qw_iq3_s(data_device, size, stream);
        default:
            return false;
    }
}

// widest batch mul_mat_vec_q takes for a type as several launches, the widest measured faster than dequantize + GEMM;
// the 16-column kernels move the k-quant and iq4_xs limits
static int64_t ggml_sycl_mmvq_type_max_cols(ggml_type type) {
    const bool wide16 = ggml_sycl_mmvq_wide_batch_size() > MMVQ_MAX_BATCH_SIZE;
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return GGML_SYCL_MMVQ_TYPE_MAX_COLS;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return wide16 ? GGML_SYCL_MMVQ_TYPE_MAX_COLS : 16;
        case GGML_TYPE_Q6_K:
            return wide16 ? GGML_SYCL_MMVQ_TYPE_MAX_COLS : 14;
        case GGML_TYPE_IQ3_S:
            return 24;
        case GGML_TYPE_IQ4_XS:
            return wide16 ? 16 : MMVQ_MAX_BATCH_SIZE;
        case GGML_TYPE_IQ4_NL:
            return 15;
        default:
            return MMVQ_MAX_BATCH_SIZE;
    }
}

// wider batches take mul_mat_vec_q as several launches only on the reordered layout and where src1 may become q8_1
static bool ggml_sycl_mmvq_chunks(int device, const ggml_tensor * src0, const ggml_tensor * src1,
                                  const ggml_tensor * dst) {
    const int32_t src1_prec = ggml_sycl_src1_prec(dst);
    const int64_t type_max  = ggml_sycl_mmvq_type_max_cols(src0->type);
    const bool    knob_set  = g_ggml_sycl_mmvq_max_cols >= 0 && type_max > MMVQ_MAX_BATCH_SIZE;
    const int64_t max_cols  = knob_set ? g_ggml_sycl_mmvq_max_cols : type_max;
    return dst->op == GGML_OP_MUL_MAT && g_ggml_sycl_enable_optimize &&
           ggml_sycl_info().devices[device].opt_feature.reorder && ggml_sycl_supports_reorder_mmvq(src0->type) &&
           !ggml_backend_buffer_is_sycl_split(src0->buffer) && ggml_is_contiguous(src1) && src1->ne[2] == 1 &&
           src1->ne[3] == 1 && (src1_prec == GGML_PREC_UNDEFINED || src1_prec >= GGML_PREC_Q8) &&
           src1->ne[1] <= max_cols;
}

static bool should_reorder_tensor(const ggml_backend_sycl_context& ctx, const ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (!(g_ggml_sycl_enable_optimize && //allow optimize, controlled by $GGML_SYCL_ENABLE_OPT
          ctx.opt_feature.reorder &&     //allow this device due to good perf, skip the devices with bad perf.
          dst->op == GGML_OP_MUL_MAT &&  //limit to some supported cases of Q4_0, to do for more cases.
          dst->src[0]->buffer != nullptr &&
          !ggml_backend_buffer_is_sycl_split(dst->src[0]->buffer) &&
          ggml_is_contiguous(dst->src[0]) &&
          dst->src[0]->ne[2] == 1 && dst->src[0]->ne[3] == 1 &&
          dst->src[1]->ne[2] == 1 && dst->src[1]->ne[3] == 1)) {
        return false;
    }
    // The GEMM path reads reordered layouts through the wide dequant kernels, so its
    // bootstrap may fire at any batch width. Without this a fresh server's FIRST
    // prompt (no decode has run yet, and model swappers restart servers on every model
    // swap) prefills through the AoS scalar dequant: iq4_xs at 123 GB/s vs 866
    // reordered -- 12.9% of pp2048 wasted on a layout no later op wants.
    if (mm_algorithm == mul_mat_algo::MUL_MAT_SYCL) {
        return true;
    }
    // the widths mul_mat_vec_q takes in one launch or as several also bootstrap the reorder
    return dst->src[1]->ne[1] <= MMVQ_MAX_BATCH_SIZE ||
           ggml_sycl_mmvq_chunks(ctx.device, dst->src[0], dst->src[1], dst);
}

static bool ggml_sycl_commit_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0,
                                     ggml_tensor_extra_gpu * extra) {
    std::lock_guard<std::mutex> lock(extra->reorder_mutex);
    if (extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        return true;
    }
    if (reorder_qw(src0, ctx->stream())) {
        // Wait for async reorder kernels to complete on this context's queue before publishing
        // the flag so another context's queue cannot read partially rewritten weights.
#ifdef GGML_SYCL_GRAPH
        if (ctx->stream()->ext_oneapi_get_state() != sycl_ex::queue_state::recording) {
            SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream()->wait()));
        }
#else
        SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream()->wait()));
#endif
        ggml_sycl_set_reorder_state(extra, true);
        return true;
    }
    return false;
}

static bool ggml_sycl_should_reorder_for_algo(const ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                              const ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (src0->buffer && ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return false;
    }
    if (!should_reorder_tensor(ctx, dst, mm_algorithm)) {
        return false;
    }

    switch (mm_algorithm) {
        case mul_mat_algo::DMMV:
            return ggml_sycl_supports_reorder_dmmv(src0->type);
        case mul_mat_algo::MMVQ:
            return ggml_sycl_supports_reorder_mmvq(src0->type);
        case mul_mat_algo::MUL_MAT_SYCL:
            return ggml_sycl_supports_reorder_mul_mat_sycl(src0->type);
    }
    return false;
}

static bool opt_for_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0, const ggml_tensor * /* src1 */,
                            const ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (!ggml_sycl_should_reorder_for_algo(*ctx, src0, dst, mm_algorithm)) {
        return true;
    }

    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        return true;  // Skip views/permutations and already reordered tensors
    }

    return ggml_sycl_commit_reorder(ctx, src0, extra);
}

// Lazily reorder supported MoE expert weights once their fused path is used.
static bool opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder ||
        src0->buffer == nullptr || ggml_backend_buffer_is_sycl_split(src0->buffer) ||
        !ggml_is_contiguous(src0) || src0->ne[2] <= 1 || src0->ne[3] != 1) {
        return true;
    }
    // Only the formats whose grouped GEMM gains from the reorder are reordered for MoE. Q4_0, Q4_1, Q5_0,
    // Q5_1, NVFP4 and IQ1_M lose 3-37% in the ESIMD grouped GEMM with it, and Q1_0, Q2_0, IQ1_S and IQ4_NL
    // gain nothing there; a weight has one layout for all its kernels.
    switch (src0->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
            break;
        default:
            return true;
    }
    // The MoE mat-vec has no fallback for a reordered type it cannot read.
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type)) {
        return true;
    }
    // The grouped GEMM loads reordered Q3_K qs and hmask as 16-byte vectors.
    if (src0->type == GGML_TYPE_Q3_K && ((src0->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return true;
    }
    // Reordered IQ2/IQ3 mat-vecs load 8-byte qs words (4-byte for IQ2_S); odd block counts put
    // every other expert at 2 mod 4 or 4 mod 8.
    if ((src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
         src0->type == GGML_TYPE_IQ3_XXS || src0->type == GGML_TYPE_IQ3_S) &&
        (src0->nb[2] % 8 != 0 || (uintptr_t) src0->data % 8 != 0)) {
        return true;
    }
    if (src0->type == GGML_TYPE_IQ2_S && (src0->nb[2] % 4 != 0 || (uintptr_t) src0->data % 4 != 0)) {
        return true;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        return true;
    }
    return ggml_sycl_commit_reorder(ctx, src0, extra);
}


static bool can_use_dequantize_mul_mat_vec(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return ggml_sycl_supports_dmmv(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[0] % GGML_SYCL_DMMV_X == 0 && src1->ne[1] == 1;
}

// reordered weights of the types in ggml_sycl_xmx_supports_type() take the XMX kernel for wider batches
static bool can_use_xmx_batch(int device, const ggml_tensor * src0, const ggml_tensor * src1) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    return ggml_sycl_xmx_enabled(device) && ggml_sycl_xmx_supports_type(src0->type) &&
           ggml_sycl_tensor_is_reordered(src0) && src1->ne[1] <= g_ggml_sycl_xmx_max_cols && src1->ne[2] == 1 &&
           src1->ne[3] == 1;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

static bool can_use_mul_mat_vec_q(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src1->ne[1] <= MMVQ_MAX_BATCH_SIZE || ggml_sycl_mmvq_chunks(device, src0, src1, dst) ||
            can_use_xmx_batch(device, src0, src1));
}

inline bool ggml_sycl_supports_reorder_mmq(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

static bool can_use_mul_mat_q(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // mmvq and mmq need the __dp4a instruction which is available for gen12+
    // Workaround in https://github.com/ggml-org/llama.cpp/commit/95f84d5ce8b449a9b16009434aca800df504a02e
    if (!ggml_sycl_supports_mmq(src0->type) || src0->type == GGML_TYPE_IQ2_XXS) {
        return false;
    }
    if (ggml_sycl_tensor_is_reordered(src0)) {
        if (ggml_backend_buffer_is_sycl_split(src0->buffer) || !ggml_sycl_supports_reorder_mmq(src0->type)) {
            return false;
        }
    }
#if defined(GGML_SYCL_SUPPORT_XMX)
    if (!g_ggml_sycl_force_mmq && src1->ne[1] > MMQ_MAX_BATCH_SIZE) {
        return false;
    }
#endif // GGML_SYCL_SUPPORT_XMX
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
}

// Widest product (activation columns) the dense ESIMD GEMM takes for a weight type. Above the size threshold the
// crossover with dequantize + oneDNN depends on the type and the layout, not the size (B60, 16M-89M weights). The
// caps follow the reordered layout a weight has after its first decode: the IQ formats dequantize slowly and still
// win at 1024 columns; Q3_K, Q4_K, Q5_K and Q8_0 stop winning between 256 and 512, the other types above 128.
// GGML_SYCL_DENSE_ESIMD_MAX_COLS replaces the table with one value for every type.
static int ggml_sycl_dense_esimd_max_cols(ggml_type type) {
    if (g_ggml_sycl_dense_esimd_max_cols >= 0) {
        return g_ggml_sycl_dense_esimd_max_cols;
    }
    switch (type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return 1024;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q8_0:
            return 256;
        default:
            return 128;
    }
}

// True when the MUL_MAT mm may run on the dense ESIMD GEMM, which reads src1's f32: every condition the host can
// check except the mat-vec kernels' precedence, so a producer that asks before the weight is reordered gets the same answer.
static bool ggml_sycl_dense_esimd_may_take(const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    return g_ggml_sycl_dense_esimd_max_cols != 0 && g_ggml_sycl_enable_esimd && mm->op == GGML_OP_MUL_MAT &&
           ggml_is_quantized(src0->type) && !ggml_backend_buffer_is_sycl_split(src0->buffer) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src1->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
           src1->ne[1] <= ggml_sycl_dense_esimd_max_cols(src0->type) &&
           src0->ne[0] * src0->ne[1] >= g_ggml_sycl_dense_esimd_min_weights &&
           ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(mm);
}

// True when every dispatch of the MUL_MAT mm converts src1 to f16 in ggml_sycl_op_mul_mat_sycl, the only
// reader of the f16 mirror, and nothing reads src1's f32. Independent of the weight's reorder state: it
// declines every width a mat-vec, XMX or fused dequant path may take.
static bool ggml_sycl_mul_mat_reads_f16_mirror(const ggml_tensor * mm) {
#ifdef GGML_SYCL_F16
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        (src0->type != GGML_TYPE_F16 && !ggml_is_quantized(src0->type)) || src1->type != GGML_TYPE_F32 ||
        !ggml_sycl_src1_f16_ok(mm) || ggml_prec_get_acc(mm) != GGML_PREC_UNDEFINED || !ggml_is_contiguous(src0) ||
        ggml_backend_buffer_is_sycl_split(src0->buffer) || src1->ne[1] <= 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_quantized(src0->type)) {
        return true;
    }
    int64_t widest = std::max<int64_t>(GGML_SYCL_MMVQ_TYPE_MAX_COLS, g_ggml_sycl_mmvq_max_cols);
    if (ggml_sycl_xmx_supports_type(src0->type)) {
        widest = std::max<int64_t>(widest, g_ggml_sycl_xmx_max_cols);
    }
    return src1->ne[1] > widest && !ggml_sycl_dense_esimd_may_take(mm) &&
           !ggml_sycl_fused_dequant_gemm_may_take(src0->type, src0->ne[1], src1->ne[1], src0->ne[0], src0->ne[1]);
#else
    GGML_UNUSED(mm);
    return false;
#endif
}

// 0 disables the producer-side f16 mirror, restoring the standalone conversion pass.
static inline bool ggml_sycl_f16_mirror_enabled() {
    static const int e = ggml_sycl_get_env("GGML_SYCL_F16_MIRROR", 1);
    return e != 0;
}

sycl::half * ggml_sycl_f16_mirror_for_next_matmul(ggml_backend_sycl_context & ctx,
                                                  const ggml_tensor * dst, size_t ne) {
    if (!ggml_sycl_f16_mirror_enabled() || !ggml_sycl_src1_cache_enabled()) {
        return nullptr;
    }
    if (dst == nullptr || dst->type != GGML_TYPE_F32 || dst->data == nullptr) {
        return nullptr;
    }

    const ggml_cgraph * g = ctx.cur_graph;
    if (g == nullptr) {
        return nullptr;
    }

    // A fused span executes at the index of its HEAD, but the tensor it produces belongs to
    // its LAST node. That matters because the cache's write scan starts just after the
    // stored index: registering at the head would put the span's own tail -- the node whose
    // declared output is precisely this tensor -- inside the scan, so it would read as an
    // intervening write and every lookup would miss. Find the producer instead. Bounded,
    // because a span is a handful of nodes and an unbounded walk is not worth it.
    int prod = -1;
    for (int j = ctx.cur_node; j < g->n_nodes && j - ctx.cur_node <= 8; ++j) {
        if (g->nodes[j] == dst) { prod = j; break; }
    }
    if (prod < 0 || prod + 1 >= g->n_nodes) {
        return nullptr;
    }
    ggml_tensor * nxt = g->nodes[prod + 1];
    if (nxt->op != GGML_OP_MUL_MAT || nxt->src[1] != dst) {
        // The consumer may sit one contiguous same-data view away: the GDN chain is
        // MUL -> RESHAPE([head_dim, heads*t] -> [6144, t]) -> MUL_MAT, the exact shape
        // the q8 emitter has hopped (ggml_sycl_q8_emit_for_next_matvec).
        // A contiguous view with an identical data pointer addresses the very bytes
        // dst is about to write, so the mirror write is byte-identical to the CONVERT
        // the GEMM would have run, and the stored key (dst->data == the view's data)
        // is the pointer the consumer's lookup hashes. The view itself reads nothing
        // and writes nothing. Off switch: GGML_SYCL_MIRROR_HOP=0.
        static const int hop = ggml_sycl_get_env("GGML_SYCL_MIRROR_HOP", 1);
        ggml_tensor * mm = nullptr;
        if (hop != 0 && prod + 2 < g->n_nodes &&
            (nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW) && nxt->src[0] == dst &&
            nxt->data == dst->data && ggml_is_contiguous(nxt)) {
            // more views may follow (the hyper-connection norm's reshape for DSV4_HC_PRE); they write nothing
            int k = prod + 2;
            while (k + 1 < g->n_nodes && k < prod + 4 && ggml_sycl_op_is_view(g->nodes[k]->op)) {
                k++;
            }
            mm = g->nodes[k];
            if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != nxt) { mm = nullptr; }
        }
        if (mm == nullptr) {
            return nullptr;
        }
        nxt = mm;
        // A flat-2D offset-0 PARTIAL view (contiguous, same base pointer, fewer elements)
        // passes every test above and is still unservable: the consumer's lookup hashes the
        // view's own ne = ne[0]*ne[1], smaller than the whole-tensor mirror stored here --
        // every slice misses, the GEMM converts from f32 anyway, and the armed elision
        // aborts. The hop is sound only when the view covers the producer.
        if (ggml_nelements(nxt->src[1]) != ggml_nelements(dst)) {
            return nullptr;
        }
    }

    // Only the f16 GEMM path converts src1. The mat-vec paths quantize to q8_1 or read f32
    // directly, so a mirror written for them is pure extra traffic -- which is exactly the
    // decode case, where ne[1] is 1..a few and this must stay silent.
    if (!ggml_sycl_mul_mat_reads_f16_mirror(nxt)) {
        return nullptr;
    }

    // The lookup re-validates: same graph, bounded node distance, and no node between here
    // and the consumer writing over the f32 source. Storing cannot make a stale hit possible.
    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_F16_MIRROR);
    return src1_f16_store(ctx, dst->data, (const void *) ctx.stream(), ne, prod);
}

// Once per graph: which producers may skip their f32 store. Candidate producers: the
// fused-span outputs the mirror path can already serve. The GLU (ffn_down), the fused
// UNARY+MUL (element_wise.cpp's ggml_sycl_op_fused_unary_mul: a MUL one of whose srcs is a
// UNARY node -- the full-attention attn_gated), and the tail of the fused ADD+RMS_NORM+MUL
// span (norm.cpp's ggml_sycl_op_rms_norm_fused_add: the MUL whose src is the RMS_NORM whose
// src is the residual ADD -- attn_post_norm). Plain RMS_NORM+MUL spans (attn_norm) are NOT
// candidates here; MirrorAttnNorm widens this helper when its plain dispatcher learns to
// mirror. The mirror helper proves the ADJACENT node is an f16 GEMM taking the producer as
// src1 when it takes the mirror; this census proves the rest of what makes the f32 bytes
// unobservable: EVERY reference of the tensor is one of those GEMM-src1 reads, all of them
// inside the f16 cache's lookup window, nothing between the first and the last consumer can
// evict the single-slot cache, and the tensor is not a graph output. Marking is only a
// NECESSARY condition -- the producer's dispatcher still arms the elision through
// ggml_sycl_elide_f32_arm, and that call happens only on the mirror path -- so a candidate
// the dispatcher never arms (a fused span that declined to fuse, say) simply keeps its
// store.
// One exception to "every reference is a GEMM src1": a contiguous same-data
// view node between the producer and the GEMM (the GDN chain's RESHAPE before ssm_out)
// is an alias, not a reader -- see the alias-hop branch below.
static bool elide_f32_producer(const ggml_tensor * t) {
    if (t->op == GGML_OP_GLU) {
        return true;
    }
    if (t->op != GGML_OP_MUL) {
        return false;
    }
    for (int s = 0; s < 2; ++s) {
        const ggml_tensor * u = t->src[s];
        if (u == nullptr) {
            continue;
        }
        if (u->op == GGML_OP_UNARY) {
            switch (ggml_get_unary_op(u)) {
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SOFTPLUS:
                    return true;
                default: break;
            }
        }
        if (u->op == GGML_OP_RMS_NORM && u->src[0] != nullptr && u->src[0]->op == GGML_OP_ADD) {
            return true;
        }
    }
    return false;
}

// The census's verdict for one producer: n_consumers GEMMs will read the mirror, the last
// of them at graph node `last`. The registry retires only after that many mirror hits.
static void ggml_sycl_elide_f32_register(ggml_backend_sycl_context & ctx, const ggml_tensor * p,
                                         int n_consumers, int last) {
    ctx.elide_f32_ok[p] = { n_consumers, last };
}

static void ggml_sycl_elide_f32_census(ggml_backend_sycl_context & ctx, const ggml_cgraph * g) {
    // Same node list as last time, so elide_f32_ok already holds
    // the answer for this exact graph. Clearing and rebuilding it costs 56.74 us per
    // graph and produces identical contents.
    if (ctx.census_graph == g) { return; }
    ctx.elide_f32_ok.clear();
    if (!ggml_sycl_elide_f32_enabled() || !ggml_sycl_f16_mirror_enabled() ||
        !ggml_sycl_src1_cache_enabled()) {
        return;
    }
    // candidates and everything the graph does to them: the producer's own node index (the
    // mirror stamps its cache entry there and every window below is relative to it), every
    // reference, and the indices of the MUL_MAT nodes reading it as src1
    struct scan {
        int                   prod = -1;
        int                   refs = 0;
        const ggml_tensor *   ref  = nullptr;  // the (single) referencing node, for the alias hop
        std::vector<int>      cons;
    };
    std::unordered_map<const ggml_tensor *, scan> cand;
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (elide_f32_producer(n) && n->type == GGML_TYPE_F32 && !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            cand[n].prod = i;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            const auto it = cand.find(src);
            if (it == cand.end()) {
                continue;
            }
            it->second.refs += 1;
            it->second.ref = n;
            if (n->op == GGML_OP_MUL_MAT && s == 1) {
                it->second.cons.push_back(i);
            }
        }
    }
    for (const auto & e : cand) {
        const ggml_tensor * p = e.first;
        const scan        & s = e.second;
        const int           n = (int) s.cons.size();
        // Alias hop: the GDN chain is MUL -> RESHAPE("final_output") -> MUL_MAT.
        // The view is a reference to p like any other, but it reads nothing and writes
        // nothing: an alias, not a reader. p is eligible when that view is its ONLY
        // reference, it sits at prod+1, is contiguous with the same data pointer (so the
        // mirror key and the GEMM's lookup key coincide), and its only reference anywhere
        // is the MUL_MAT at prod+2 taking it as src1. The lookup walk exempts view ops,
        // so the view between the store and the consumer cannot reject the hit at run
        // time; and no other GEMM sits in (prod, prod+2] to evict the single-slot cache.
        if (n == 0 && s.refs == 1 && s.ref != nullptr) {
            const ggml_tensor * v = s.ref;
            bool hop = v == g->nodes[s.prod + 1] && ggml_sycl_op_is_view(v->op) &&
                       v->src[0] == p && v->data == p->data && ggml_is_contiguous(v) &&
                       !(v->flags & GGML_TENSOR_FLAG_OUTPUT) && s.prod + 2 < g->n_nodes;
            ggml_tensor * mm = hop ? g->nodes[s.prod + 2] : nullptr;
            // the hopped consumer must be an f16 GEMM that will hit the mirror, the same
            // tests the adjacent branch applies to its consumers (the mirror helper runs
            // them again on the TAKEN-hop path; the census stays necessary-only)
            hop = hop && mm->op == GGML_OP_MUL_MAT && mm->src[1] == v && ggml_sycl_mul_mat_reads_f16_mirror(mm);
            // The mirror is stored once for the whole tensor, but the consumer's f16
            // lookup runs per mul_mat src1 SLICE (i0 over src1->ne[2]*ne[3], ne =
            // ne[0]*ne[1] each). Only a flat-2D src1 makes that lookup serve the whole
            // tensor: a 3D one -- final_output at n_seqs > 1, which is exactly what
            // perplexity's n_ctx < n_batch runs build -- misses every slice and would
            // read the f32 this census is about to elide. Decline; the class cannot be
            // proven safe, so it keeps its store.
            hop = hop && v->ne[2] == 1 && v->ne[3] == 1;
            // the lookup's own walk, mirrored exactly: nothing between the store and the
            // consumer may write over the range -- view ops exempt, the consumer's own
            // dst included. The adjacent branch's walk below covers its consumers the
            // same way; the hop branch owed the run time this half of the criterion.
            for (int k = s.prod + 1; hop && k <= s.prod + 2; ++k) {
                const ggml_tensor * w = g->nodes[k];
                if (ggml_sycl_op_is_view(w->op)) {
                    continue;
                }
                const char * w0 = (const char *) w->data;
                const char * p0 = (const char *) p->data;
                if (w0 != nullptr && p0 != nullptr &&
                    w0 < p0 + ggml_nbytes(p) && p0 < w0 + ggml_nbytes(w)) {
                    hop = false;
                }
            }
            // the view must be referenced exactly once, by that GEMM's src1 slot
            for (int j = 0; hop && j < g->n_nodes; ++j) {
                const ggml_tensor * m = g->nodes[j];
                for (int t = 0; t < GGML_MAX_SRC; ++t) {
                    if (m->src[t] == v && !(m == mm && t == 1)) {
                        hop = false;
                    }
                }
            }
            if (hop) {
                ggml_sycl_elide_f32_register(ctx, p, 1, s.prod + 2);
            }
            continue;
        }
        // every reference is a GEMM src1 -- this is what makes the f32 unobservable
        if (n < 1 || s.refs != n) {
            continue;
        }
        // the mirror is one whole-tensor store and the consumer's f16 lookup runs per
        // mul_mat src1 slice (i0 over src1->ne[2]*ne[3]): only a flat-2D src1 can serve
        // the whole tensor from one slot. Every consumer here takes src1 == p, so p's own
        // dims decide; deeper shapes keep their f32 (same criterion as the helper).
        if (p->ne[2] != 1 || p->ne[3] != 1) {
            continue;
        }
        const int last = s.cons[n - 1];
        bool ok = true;
        for (int j : s.cons) {
            ggml_tensor * c = g->nodes[j];
            // every consumer must be an f16 GEMM that will hit the mirror. All consumers
            // share src1 == p, so ne[1] is uniform; only the weight type can split them.
            if (j <= s.prod || j - s.prod > 64 || !ggml_sycl_mul_mat_reads_f16_mirror(c)) {
                ok = false;
                break;
            }
            // the lookup's own walk: nothing between the store and this consumer may
            // write over the range (the walk re-checks at run time)
            for (int k = s.prod + 1; ok && k <= j; ++k) {
                const ggml_tensor * w = g->nodes[k];
                const char * w0 = (const char *) w->data;
                const char * p0 = (const char *) p->data;
                if (w0 != nullptr && p0 != nullptr &&
                    w0 < p0 + ggml_nbytes(p) && p0 < w0 + ggml_nbytes(w)) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            continue;
        }
        // the single-slot evictor: a GEMM between the producer and the last consumer whose
        // f32 src1 is a DIFFERENT tensor (f16 src1 is read directly, and the mirror-helper
        // stores of any producer inside the window surface as exactly such a GEMM node)
        // stores its own conversion into the cache and every later consumer misses.
        // MirrorAttnNorm's (b) reuses this clause verbatim.
        for (int k = s.prod + 1; ok && k <= last; ++k) {
            const ggml_tensor * m = g->nodes[k];
            if (m->op == GGML_OP_MUL_MAT && m->src[1] != nullptr && m->src[1] != p &&
                m->src[1]->type != GGML_TYPE_F16 && m->src[1]->ne[1] > 1) {
                ok = false;
            }
        }
        if (!ok) {
            continue;
        }
        ggml_sycl_elide_f32_register(ctx, p, n, last);
    }
}

bool ggml_sycl_elide_f32_arm(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, size_t bytes) {
    const auto it = ctx.elide_f32_ok.find(dst);
    if (it == ctx.elide_f32_ok.end()) {
        return false;
    }
    if (ctx.elide_f32.key != nullptr) {
        // an earlier elision is still outstanding; never carry two, decline this one
        return false;
    }
    const ggml_cgraph * g = ctx.cur_graph;
    int prod = -1;
    for (int j = ctx.cur_node; j < g->n_nodes && j - ctx.cur_node <= 8; ++j) {
        if (g->nodes[j] == dst) { prod = j; break; }
    }
    if (prod < 0) {
        return false;
    }
    ctx.elide_f32.graph     = g;
    ctx.elide_f32.key       = dst->data;
    ctx.elide_f32.bytes     = bytes;
    ctx.elide_f32.node      = prod;
    ctx.elide_f32.last      = it->second.last;
    ctx.elide_f32.remaining = it->second.n_consumers;
    ggml_sycl_elided_f32_record(dst);
    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_ELIDE_F32);
    return true;
}

// Decode-side dual of the mirror above. The f16 mirror stays silent for mat-vec consumers
// because they quantize src1 to q8_1 instead -- one standalone QUANTIZE/src1 launch each,
// ~5.3 us of pure launch latency (a dropped work-group sweep moved that kernel 1.7% and
// end-to-end exactly zero). The fused RMS-norm already emits for its consumers;
// of the remainder the largest producer is the GLU, whose output is ffn down's src1. Same
// rendezvous: emit the SoA q8_1 copy from the producer and register it under the src1 float
// pointer; the consumer's src1_q8_lookup compares variant and simply misses on any mismatch.
// Off switch: GGML_SYCL_GLU_EMIT_Q8=0.
// pad_rows: the producer writes rows padded to MATRIX_ROW_PADDING, zero tail included, as the consumer's quantize
// and memset would. The other producers write unpadded rows, so they keep declining a row that needs padding.
static char * q8_emit_for_next_matvec(ggml_backend_sycl_context & ctx, const ggml_tensor * dst, int * kx,
                                      bool self_reading, bool pad_rows) {
    static const int emit  = ggml_sycl_get_env("GGML_SYCL_GLU_EMIT_Q8", 1);
    *kx = 0;
    if (emit == 0 || !ggml_sycl_src1_cache_enabled() || !ggml_sycl_src1_q8_cache_enabled()) { return nullptr; }
    if (dst == nullptr || dst->type != GGML_TYPE_F32 || dst->data == nullptr || !ggml_is_contiguous(dst)) { return nullptr; }

    const ggml_cgraph * g = ctx.cur_graph;
    if (g == nullptr) { return nullptr; }

    // Same producer scan as the mirror: a fused span executes at its HEAD's index while the
    // tensor belongs to its LAST node, and the cache's overwrite walk starts after the stored
    // index -- registering at the head would make the span's own tail read as an intervening
    // write. GLU dispatches as a single node today, but the scan costs nothing and keeps this
    // correct if it ever joins a span.
    int prod = -1;
    for (int j = ctx.cur_node; j < g->n_nodes && j - ctx.cur_node <= 8; ++j) {
        if (g->nodes[j] == dst) { prod = j; break; }
    }
    if (prod < 0 || prod + 1 >= g->n_nodes) { return nullptr; }
    ggml_tensor * nxt = g->nodes[prod + 1];
    // The consumer may sit one contiguous same-data view away: the GDN gating chain is
    // MUL -> RESHAPE([head_dim, heads*t] -> [6144, t]) -> MUL_MAT, and a falsified upstream emission
    // established the MUL as the only node whose bytes the mat-vec actually reads. The
    // emission then must speak the VIEW's dims: its ne[0] is the q8_1 row length the
    // consumer's lookup hashes, and the store is stamped on the view node so the cache's
    // overwrite walk starts at the consumer. Off switch: GGML_SYCL_MUL_EMIT_Q8=0 (also
    // disables the binary-MUL fast path that feeds through this hop).
    static const int hop_emit = ggml_sycl_get_env("GGML_SYCL_MUL_EMIT_Q8", 1);
    const ggml_tensor * tgt = dst;
    if (nxt->op != GGML_OP_MUL_MAT || nxt->src[1] != dst) {
        if (hop_emit == 0 || prod + 2 >= g->n_nodes) { return nullptr; }
        if ((nxt->op != GGML_OP_RESHAPE && nxt->op != GGML_OP_VIEW) || nxt->src[0] != dst ||
            nxt->data != dst->data || !ggml_is_contiguous(nxt) ||
            ggml_nelements(nxt) != ggml_nelements(dst)) { return nullptr; }
        ggml_tensor * mm = g->nodes[prod + 2];
        if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != nxt) { return nullptr; }
        tgt = nxt;
        nxt = mm;
    }

    const char * why = nullptr;
    // The consumer must take the quantizing mat-vec path: not DMMV (reads f32 directly), and a
    // width can_use_mul_mat_vec_q admits -- wider rows take the GEMM path and never look up the
    // q8_1 cache. Producers that write unpadded rows need a MATRIX_ROW_PADDING-aligned ne00, where the padded
    // q8_1 row stride equals the natural one; a pad_rows producer writes the padded rows and their zero tail.
    // can_use_dequantize_mul_mat_vec being true does NOT mean DMMV runs: the dispatcher masks
    // it off whenever the reorder-MMVQ path is available and GGML_SYCL_PRIORITIZE_DMMV is
    // unset (the production state). The first cut of this gate declined on can_use_* and
    // collected exactly zero: 704/704 emissions refused as "dmmv" while the consumer's
    // src1_q8_lookup ran and missed 704 times at precisely the bytes this would have stored.
    // Decline only when DMMV is genuinely prioritized; a stored entry that some corner-case
    // consumer never looks up is a harmless 19.5 KB write into a buffer the next op reuses.
    if (!can_use_mul_mat_vec_q(ctx.device, nxt->src[0], tgt, nxt))  { why = "not-mmvq"; }
    else if (g_ggml_sycl_prioritize_dmmv)                           { why = "dmmv-prioritized"; }
    else if (tgt->ne[1] < 1)                                        { why = "rows"; }
    else if (tgt->ne[2] != 1 || tgt->ne[3] != 1)                    { why = "dims23"; }
    else if (!ggml_is_contiguous(tgt))                              { why = "noncontig"; }
    else if ((pad_rows || self_reading) && tgt->ne[0] != dst->ne[0]) { why = "row-mismatch"; }
    else if (!pad_rows && tgt->ne[0] % MATRIX_ROW_PADDING != 0)     { why = "ne00%pad"; }
    if (why != nullptr) {
        return nullptr;
    }

    const size_t bytes  = (size_t) tgt->ne[1] * GGML_PAD(tgt->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1) / QK8_1;
    const size_t src_ne = (size_t) ggml_nelements(tgt);
    char * p = ggml_sycl_src1_q8_store_ext(ctx, (const void *) tgt->data, (const void *) ctx.stream(),
                                           bytes, src_ne, (size_t) tgt->ne[0], /*SoA=*/1, tgt, self_reading);
    if (p == nullptr) {
        return nullptr;
    }
    *kx = (int) tgt->ne[0];
    return p;
}

char * ggml_sycl_q8_emit_for_next_matvec(ggml_backend_sycl_context & ctx,
                                         const ggml_tensor * dst, int * kx,
                                         bool self_reading) {
    return q8_emit_for_next_matvec(ctx, dst, kx, self_reading, /*pad_rows=*/false);
}

static bool ggml_sycl_bf16mm_routes(const ggml_tensor * src0, const ggml_tensor * src1,
                                    const ggml_tensor * dst) {
#ifdef GGML_SYCL_HAS_BF16
    if (g_ggml_sycl_bf16mm == 0 || src0->type != GGML_TYPE_BF16 || dst->type != GGML_TYPE_F32 ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        src1->ne[1] < 1 || src1->ne[1] > 8 || !ggml_is_contiguous(src0)) {
        return false;
    }
    return ggml_sycl_src1_prec_allows(dst, GGML_PREC_F32);
#else
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
#endif
}
// The GDN output projection hands its MTP columns to mul_mat in ne[2], not ne[1]:
// src1='final_output' is ne=[6144, 1, 5, 1] where the attention block's identically
// shaped attn_output gets ne=[6144, 5, 1, 1]. Every multi-column path keys off ne[1],
// so ssm_out is dispatched as ncols_dst == 1 once per i02 and re-streams its whole
// 17.69 MiB weight five times per token. Measured cost: 34.7 us per column against
// 5-7 for every sibling, and 17.69 MiB at the 598 GB/s wall is 31.0 us.
//
// nb[2] == nb[1] on both src1 and dst there (24576 == 6144*4, 20480 == 5120*4), i.e.
// it is already exactly a contiguous [K, ne2] matrix wearing the wrong ne. Relabel it
// so the wide kernel can see the columns. Same dot products, same order, one weight read.
static bool ggml_sycl_fold_ne2_columns(const ggml_tensor * src0, ggml_tensor & src1_f, ggml_tensor & dst_f) {
    // A batched src0 multiplies each i02 slice by a DIFFERENT weight, so folding those
    // slices into columns of one GEMM would silently use slice 0 for every column.
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;
    if (src1_f.ne[1] != 1 || dst_f.ne[1] != 1) return false;
    if (src1_f.ne[2] <= 1 || src1_f.ne[2] != dst_f.ne[2]) return false;
    if (src1_f.ne[3] != 1 || dst_f.ne[3] != 1) return false;
    // ne[1] == 1 makes nb[1] a dead stride, so the slice stride must be the row size.
    if (src1_f.nb[2] != (size_t) src1_f.ne[0] * src1_f.nb[0]) return false;
    if (dst_f.nb[2]  != (size_t) dst_f.ne[0]  * dst_f.nb[0])  return false;
    src1_f.ne[1] = src1_f.ne[2]; src1_f.ne[2] = 1; src1_f.nb[1] = src1_f.nb[2];
    dst_f.ne[1]  = dst_f.ne[2];  dst_f.ne[2]  = 1;  dst_f.nb[1]  = dst_f.nb[2];
    return true;
}

enum class ggml_sycl_mul_mat_route {
    FWHT,
    VEC_P021,
    VEC_NC,
    BATCHED_F16,
    BATCHED_BF16,
    BF16_VEC,
    DMMV,
    MMVQ,
    MMQ,
    F32_VEC,
    SYCL_GEMM,
};

struct ggml_sycl_mul_mat_plan {
    ggml_sycl_mul_mat_route       route          = ggml_sycl_mul_mat_route::SYCL_GEMM;
    std::optional<mul_mat_algo>   reorder_algo;
    bool                          uses_onednn    = false;
    bool                          uses_host_wait = false;
};

static bool ggml_sycl_prepare_mul_mat_operands(const ggml_tensor *  src0,
                                               const ggml_tensor *  src1_in,
                                               const ggml_tensor *  dst_in,
                                               ggml_tensor &        src1_folded,
                                               ggml_tensor &        dst_folded,
                                               const ggml_tensor *& src1_out,
                                               const ggml_tensor *& dst_out) {
    static const int fold_env = ggml_sycl_get_env("GGML_SYCL_FOLD_NE2_COLS", 1);
    src1_folded               = *src1_in;
    dst_folded                = *dst_in;
    const bool folded         = fold_env && ggml_sycl_fold_ne2_columns(src0, src1_folded, dst_folded);
    // Re-point the copy's own src[1] at the folded operand so helpers reading dst->src[1]
    // see the folded columns too.
    if (folded) {
        dst_folded.src[1] = &src1_folded;
    }
    src1_out = folded ? &src1_folded : src1_in;
    dst_out  = folded ? &dst_folded  : dst_in;
    return folded;
}

static ggml_sycl_mul_mat_plan ggml_sycl_plan_mul_mat(ggml_backend_sycl_context & ctx,
                                                     const ggml_tensor *         src0,
                                                     const ggml_tensor *         src1,
                                                     const ggml_tensor *         dst) {
    ggml_sycl_mul_mat_plan plan;

    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
        ggml_sycl_fwht_supported(src1, dst)) {
        plan.route = ggml_sycl_mul_mat_route::FWHT;
        return plan;
    }

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);

    const bool src1_q8_ok  = ggml_sycl_src1_prec_allows(dst, GGML_PREC_Q8);
    const bool src1_f16_ok = ggml_sycl_src1_prec_allows(dst, GGML_PREC_F16);

    bool use_dequantize_mul_mat_vec = can_use_dequantize_mul_mat_vec(src0, src1, dst);
    if (src1->ne[1] == 1 && ggml_sycl_xmx_min_cols(src0->type) == 1 && can_use_xmx_batch(ctx.device, src0, src1)) {
        use_dequantize_mul_mat_vec = false;
    }
#ifdef GGML_SYCL_F16
    // dmmv may convert src1 to f16 in this build [TAG_GGML_PREC]
    use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && ggml_sycl_src1_f16_ok(dst);
#endif

    bool use_mul_mat_vec_q = can_use_mul_mat_vec_q(ctx.device, src0, src1, dst) && src1_q8_ok;
    bool use_mul_mat_q     = can_use_mul_mat_q(src0, src1, dst) && src1_q8_ok;

    // When reorder is enabled, both ESIMD, MMVQ and DMMV kernels may be used. For
    // best performance use ESIMD when supported, followed by MMVQ, and finally DMMV.
    // But the reordered ESIMD path cannot be used without reordered MMVQ. A later
    // multi-token call (ne[1] > 1) will take the MMVQ path and it would read the
    // reordered bytes as if they were still the unreordered layout.
    if (!g_ggml_sycl_prioritize_dmmv && ((should_reorder_tensor(ctx, dst, mul_mat_algo::MMVQ) &&
                                          ggml_sycl_supports_reorder_mmvq(src0->type)))) {
        bool use = g_ggml_sycl_enable_esimd && ggml_sycl_supports_reorder_esimd(src0->type);
        // Arc770 get benefit with Q4_0 by skipping MMVQ path
        if (!(ggml_sycl_info().devices[ctx.device].hw_info.arch ==
                    gpu_arch::intel_gpu_acm_g10 &&
                src0->type == GGML_TYPE_Q4_0)) {
            use = use || !use_mul_mat_vec_q;
        }
        use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && use;
    }

    // Row-limited mat-muls (MTP shortlist) must take MMVQ where the row limit is applied.
    if (use_mul_mat_vec_q && ggml_mul_mat_get_row_limit(dst) > 0) {
        use_dequantize_mul_mat_vec = false;
    }

    if (!split && src0->type == GGML_TYPE_F16 && ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
        if (src0->ne[3] == 1 && src1->ne[3] == 1) {
            plan.route = ggml_sycl_mul_mat_route::VEC_P021;
        } else {
            plan.route = ggml_sycl_mul_mat_route::BATCHED_F16;
        }
    } else if (!split && (src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                          || src0->type == GGML_TYPE_BF16
#endif
                         ) && !ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
        plan.route = ggml_sycl_mul_mat_route::VEC_NC;
    } else if (!split && src0->type == GGML_TYPE_F16 && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1 && src1_f16_ok) {
        plan.route = ggml_sycl_mul_mat_route::BATCHED_F16;
    } else if (ggml_sycl_mul_mat_batched_bf16_native_ok(src0, src1, dst)) {
        plan.route       = ggml_sycl_mul_mat_route::BATCHED_BF16;
        plan.uses_onednn = false;
    } else if (ggml_sycl_mul_mat_batched_bf16_ok(src0, src1, dst)) {
        plan.route       = ggml_sycl_mul_mat_route::BATCHED_BF16;
        plan.uses_onednn = true;
    } else if (!(g_ggml_sycl_prioritize_dmmv && use_dequantize_mul_mat_vec) && ggml_sycl_bf16mm_routes(src0, src1, dst)) {
        plan.route       = ggml_sycl_mul_mat_route::BF16_VEC;
        plan.uses_onednn = false;
    } else if (use_dequantize_mul_mat_vec) {
        plan.route        = ggml_sycl_mul_mat_route::DMMV;
        plan.reorder_algo = mul_mat_algo::DMMV;
    } else if (use_mul_mat_vec_q) {
        plan.route        = ggml_sycl_mul_mat_route::MMVQ;
        plan.reorder_algo = mul_mat_algo::MMVQ;
    } else if (use_mul_mat_q) {
        plan.route = ggml_sycl_mul_mat_route::MMQ;
    } else if (ggml_sycl_mul_mat_vec_f32_ok(src0, src1, dst)) {
        plan.route = ggml_sycl_mul_mat_route::F32_VEC;
    } else {
        plan.route        = ggml_sycl_mul_mat_route::SYCL_GEMM;
        plan.reorder_algo = mul_mat_algo::MUL_MAT_SYCL;
    }

#if GGML_SYCL_DNNL
    const bool has_dpas_faults = !ggml_sycl_dpas_get_health(ctx.device).faults.empty();
#endif

    if (plan.route == ggml_sycl_mul_mat_route::BATCHED_BF16) {
#if GGML_SYCL_DNNL
        if (plan.uses_onednn && has_dpas_faults) {
            plan.uses_host_wait = true;
        }
#endif
    } else if (plan.route == ggml_sycl_mul_mat_route::BATCHED_F16) {
#if GGML_SYCL_DNNL
        if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ctx.device)) {
            plan.uses_onednn    = true;
            plan.uses_host_wait = has_dpas_faults;
        } else
#endif
        {
            plan.uses_host_wait = true;
        }
    } else if (plan.route == ggml_sycl_mul_mat_route::SYCL_GEMM && !split) {
        // Describe ggml_sycl_op_mul_mat_sycl() for single-device graphs (row_diff == ne01, src1_ncols == ne11).
#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
        if (src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
            ggml_sycl_src1_prec_allows(dst, GGML_PREC_BF16) &&
            ggml_sycl_dnnl_has_optimized_gemm(ctx.device) && ggml_is_contiguous(src0)) {
            plan.uses_onednn    = true;
            plan.uses_host_wait = has_dpas_faults;
            return plan;
        }
#endif
        const bool reordered_now = ggml_sycl_tensor_is_reordered(src0);
        const bool may_reorder   = !reordered_now && src0->extra != nullptr &&
                                   ggml_sycl_should_reorder_for_algo(ctx, src0, dst, mul_mat_algo::MUL_MAT_SYCL);
        if (ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) &&
            ggml_sycl_fused_dequant_gemm_supported(src0->type, reordered_now, src1->type, ggml_sycl_src1_prec(dst),
                                                   src0->ne[1], src1->ne[1], src0->ne[0], dst->ne[0], ctx.stream()) &&
            (!may_reorder ||
             ggml_sycl_fused_dequant_gemm_supported(src0->type, true, src1->type, ggml_sycl_src1_prec(dst),
                                                    src0->ne[1], src1->ne[1], src0->ne[0], dst->ne[0], ctx.stream()))) {
            return plan;
        }
#ifdef GGML_SYCL_F16
        const bool use_fp16 = ggml_sycl_src1_f16_ok(dst);
#else
        const bool use_fp16 = false;
#endif
        if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && use_fp16 &&
            ggml_is_contiguous(src0) && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
#if GGML_SYCL_DNNL
            if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ctx.device)) {
                plan.uses_onednn    = true;
                plan.uses_host_wait = has_dpas_faults;
            } else
#endif
            {
                plan.uses_host_wait = true;
            }
        } else {
#if GGML_SYCL_DNNL
            const int64_t gemm_flops = src0->ne[1] * src1->ne[1] * src0->ne[0];
            const bool use_mkl_direct = gemm_flops < SYCL_F32_DNNL_MIN_GEMM_FLOPS;
            if (g_ggml_sycl_enable_dnn && !use_mkl_direct && ggml_sycl_dnnl_has_optimized_gemm(ctx.device)) {
                plan.uses_onednn = true;
            }
#endif
        }
    }

    return plan;
}

static void ggml_sycl_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1_in, ggml_tensor * dst_in) {
    ggml_tensor         src1_folded{};
    ggml_tensor         dst_folded{};
    const ggml_tensor * src1        = nullptr;
    const ggml_tensor * dst_planned = nullptr;
    if (ggml_sycl_prepare_mul_mat_operands(src0, src1_in, dst_in, src1_folded, dst_folded, src1, dst_planned)) {
        ggml_sycl_fusion_fired(GGML_SYCL_FUSE_NE2_FOLD);
    }
    ggml_tensor * dst = (dst_planned == &dst_folded) ? &dst_folded : dst_in;

    const ggml_sycl_mul_mat_plan plan = ggml_sycl_plan_mul_mat(ctx, src0, src1, dst);
    const auto log_mul_mat_route = [&](const char * route) {
        if (UNLIKELY(g_ggml_sycl_debug)) {
            const bool split     = ggml_backend_buffer_is_sycl_split(src0->buffer);
            const int  reordered = ggml_sycl_tensor_is_reordered(src0) ? 1 : 0;
            GGML_SYCL_DEBUG(
                "[SYCL][MUL_MAT] route=%s split=%d reorder=%d dmmv=%d mmvq=%d mmq=%d dst=%s src0=%s[%lld,%lld] src1=%s[%lld,%lld]\n",
                route, (int) split, reordered,
                (int) (plan.route == ggml_sycl_mul_mat_route::DMMV),
                (int) (plan.route == ggml_sycl_mul_mat_route::MMVQ),
                (int) (plan.route == ggml_sycl_mul_mat_route::MMQ),
                dst->name, ggml_type_name(src0->type), (long long) src0->ne[0],
                (long long) src0->ne[1], ggml_type_name(src1->type), (long long) src1->ne[0], (long long) src1->ne[1]);
        }
    };

    // Dense ESIMD dequant GEMM (on by default) for the products where it beats the two GEMM routes: at most
    // ggml_sycl_dense_esimd_max_cols() columns (wider, dequantize + oneDNN wins) and a weight of at least
    // GGML_SYCL_DENSE_ESIMD_MIN_WEIGHTS values (on small matrices too few tiles fill the device). It may decline;
    // the planned route then runs, so the weight is reordered here only where that route would do it too.
    if ((plan.route == ggml_sycl_mul_mat_route::SYCL_GEMM || plan.route == ggml_sycl_mul_mat_route::MMQ) &&
        ggml_sycl_dense_esimd_may_take(dst)) {
        if (plan.route == ggml_sycl_mul_mat_route::SYCL_GEMM) {
            opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MUL_MAT_SYCL);
        }
        ggml_sycl_elide_f32_check_read(ctx, src1->data, ggml_nbytes(src1), src1);
        if (ggml_sycl_dense_dequant_gemm_esimd(src0->type, src0->data, (const float *) src1->data,
                                               ggml_sycl_src1_prec(dst), (float *) dst->data, src0->ne[1],
                                               src1->ne[1], src0->ne[0], ggml_sycl_tensor_is_reordered(src0),
                                               ctx.pool(), ctx.stream())) {
            log_mul_mat_route("dense_esimd");
            return;
        }
    }

    switch (plan.route) {
        case ggml_sycl_mul_mat_route::FWHT:
            ggml_sycl_elide_f32_check_read(ctx, src1->data, ggml_nbytes(src1), src1);
            GGML_ASSERT(ggml_sycl_op_fwht(ctx, src1, dst));
            GGML_SYCL_DEBUG("[SYCL][MUL_MAT] route=fwht dst=%s src0=%s[%lld,%lld] src1=%s[%lld,%lld]\n",
                            dst->name, ggml_type_name(src0->type), (long long) src0->ne[0], (long long) src0->ne[1],
                            ggml_type_name(src1->type), (long long) src1->ne[0], (long long) src1->ne[1]);
            break;
        case ggml_sycl_mul_mat_route::VEC_P021:
            log_mul_mat_route("vec_p021");
            ggml_sycl_mul_mat_vec_p021(ctx, src0, src1, dst);
            break;
        case ggml_sycl_mul_mat_route::VEC_NC:
            log_mul_mat_route("vec_nc");
            ggml_sycl_mul_mat_vec_nc(ctx, src0, src1, dst);
            break;
        case ggml_sycl_mul_mat_route::BATCHED_F16:
            log_mul_mat_route("batched_sycl");
            ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
            break;
        case ggml_sycl_mul_mat_route::BATCHED_BF16:
            log_mul_mat_route(plan.uses_onednn ? "batched_bf16" : "batched_bf16_vec");
            ggml_sycl_mul_mat_batched_bf16(ctx, src0, src1, dst);
            break;
        case ggml_sycl_mul_mat_route::BF16_VEC:
            log_mul_mat_route("vec_bf16");
            ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_bf16);
            break;
        case ggml_sycl_mul_mat_route::DMMV:
            opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
            log_mul_mat_route("dmmv");
            ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_dequantize_mul_mat_vec);
            break;
        case ggml_sycl_mul_mat_route::MMVQ: {
            opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
            if (ggml_sycl_tensor_is_reordered(src0)) {
                log_mul_mat_route("mmvq_reorder");
                ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
            } else {
                log_mul_mat_route("mmvq");
                ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
            }
            break;
        }
        case ggml_sycl_mul_mat_route::MMQ:
            log_mul_mat_route("mmq");
            ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_q);
            break;
        case ggml_sycl_mul_mat_route::F32_VEC:
            // f32 mat-vec bypasses GEMM setup cost for tall-thin/short F32 weights.
            log_mul_mat_route("vec_f32");
            ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_f32);
            break;
        case ggml_sycl_mul_mat_route::SYCL_GEMM:
            // Bootstrap the reorder here too so prefill prompts take wide reordered dequant kernels.
            opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MUL_MAT_SYCL);
            log_mul_mat_route("mul_mat_sycl");
            ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_sycl);
            break;
    }
}

// {mul_mat(gate), mul_mat(up), GLU} over the standard (non-reorder) weight layout,
// for quant pairs the reorder kernel does not cover (mixed gate/up types, e.g. UD-Q4_K_XL's
// iq4_xs gate + q5_K up). Two launches replace five: one shared q8_1 quantization and one
// dual-GEMV+GLU.
static bool ggml_sycl_mul_mat_glu_mmvq_plain(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // weights already migrated to the reorder layout would be misread by the plain kernel
    if (ggml_sycl_tensor_is_reordered(wu) || ggml_sycl_tensor_is_reordered(wg)) {
        return false;
    }

    // the plain kernel covers q2_K..q6_K, iq4_xs and q8_0 pairs incl. mixed gate/up types:
    // bail before quantizing the activation
    const auto plain_type = [](ggml_type t) {
        return (t >= GGML_TYPE_Q2_K && t <= GGML_TYPE_Q6_K) || t == GGML_TYPE_IQ4_XS ||
               t == GGML_TYPE_Q8_0;
    };
    if (!plain_type(wu->type) || !plain_type(wg->type)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (plain layout)");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_q8_1>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_plain(wg->type, wu->type, ggml_get_glu_op(glu), wg->data, wu->data,
                                             src1_ddq, (float *) glu->data, (int) ne00, (int) wu->ne[1],
                                             (int) ne11,
                                             /*stride_col_y=*/src1_padded_cols / QK8_1,
                                             /*stride_col_dst=*/(int) glu->ne[0], stream);
}

// Gate and up weights of one type on the XMX engines: one launch reads the activations once and applies the GLU.
// Both weights must already be in the reorder layout. Returns false if the kernel declined.
static bool ggml_sycl_mul_mat_glu_xmx(ggml_backend_sycl_context & ctx,
                                      ggml_tensor *               glu,
                                      ggml_tensor *               up,
                                      const ggml_tensor *         wu,
                                      const ggml_tensor *         wg,
                                      const ggml_tensor *         act) {
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];
    if (ne11 < ggml_sycl_xmx_min_cols(wu->type) || ne11 > g_ggml_sycl_xmx_glu_max_cols) {
        return false;
    }
    if (ne00 < 4 * QK_K && ne11 > 8) {
        return false;
    }
    if (ne00 % QK_K != 0 || (uintptr_t) wu->data % 64 != 0 || (uintptr_t) wg->data % 64 != 0) {
        return false;
    }

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int       stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    const size_t    ddq_bytes        = (size_t) ne11 * stride_y_bytes;

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (XMX)");

    const bool cacheable = ctx.cur_graph != nullptr && ggml_sycl_src1_q8_cache_enabled();
    char *     src1_ddq  = cacheable
                               ? src1_q8_lookup(ctx, act->data, (const void *) stream, ddq_bytes,
                                                (size_t) ggml_nelements(act), (size_t) ne00, /*variant=*/1)
                               : nullptr;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    if (src1_ddq == nullptr) {
        src1_ddq = cacheable
                       ? src1_q8_store(ctx, act->data, (const void *) stream, ddq_bytes,
                                       (size_t) ggml_nelements(act), (size_t) ne00, /*variant=*/1)
                       : src1_q8_alloc.alloc(ctx.pool(), ddq_bytes);
        if (src1_padded_cols != ne00) {
            SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(src1_ddq, 0, ddq_bytes)));
        }
        ggml_sycl_elide_f32_check_read(ctx, act->data, (size_t) ne11 * ne00 * sizeof(float), act);
        quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00,
                                                              (int) ne11, src1_padded_cols, stream);
    }

    return ggml_sycl_mul_mat_vec_q_glu_xmx(ctx.device, wu->type, glu_op, wu->data, wg->data, src1_ddq,
                                           (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11, stride_y_bytes,
                                           /*stride_col_dst=*/(int) glu->ne[0], stream);
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// {mul_mat(gate), mul_mat(up), GLU} on the reorder layout via the ESIMD DMMV kernel, for
// same-type K-quant or Q8_0 pairs and mixed Q2_K..Q6_K gate/up pairs, single activation column.
// It reads the F32 activation directly, so one launch replaces three and no q8_1 quantization is needed.
static bool ggml_sycl_mul_mat_glu_dmmv_esimd(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // the kernel reads the activation while writing the output; glu may reuse the dead activation's memory
    const char * act_begin = (const char *) act->data;
    const char * glu_begin = (const char *) glu->data;
    if (act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act)) {
        return false;
    }

    // install the reorder (SoA) layout the kernel needs, as the unfused DMMV path would
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::DMMV);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::DMMV);

    if (!ggml_sycl_tensor_is_reordered(wu) || !ggml_sycl_tensor_is_reordered(wg)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (ESIMD)");

    return ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(wu->type, wg->type, ggml_get_glu_op(glu), wu->data, wg->data,
                                                              (const float *) act->data, (float *) glu->data,
                                                              (int) wu->ne[0], (int) wu->ne[1], ctx.stream());
}
#endif

static int ggml_sycl_fuse_glu_max_ncols() {
    static const int v = ggml_sycl_get_env("GGML_SYCL_FUSE_GLU", 1);
    return v;
}

// Small Q8_0 shared-expert FFNs (nrows <= 2048) stay below GPU thread capacity at 256 GRF,
// so fusing gate+up+GLU via XMX up to n=8 saves launches and activation reads without the
// occupancy loss seen on large K-quant dense FFNs. GGML_SYCL_FUSE_GLU=0 still disables it.
static int ggml_sycl_fuse_glu_max_ncols_for(int device, const ggml_tensor * node) {
    const int base = ggml_sycl_fuse_glu_max_ncols();
    if (base <= 0) {
        return 0;
    }
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (node != nullptr && node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_Q8_0 &&
        node->src[0]->ne[1] <= 2048 && ggml_sycl_xmx_enabled(device)) {
        const int xmx_cap = std::min(8, std::min(g_ggml_sycl_xmx_glu_max_cols, g_ggml_sycl_xmx_max_cols));
        return std::max(base, xmx_cap);
    }
#else
    GGML_UNUSED_VARS(device, node);
#endif
    return base;
}

// Pre-reorder weights for any {mul_mat(gate), mul_mat(up), GLU} fusion before graph capture so
// compatibility sees settled layouts even when width exceeds normal MMVQ limits.
static bool ggml_sycl_glu_fused_prereorder(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (node_idx + 2 >= cgraph->n_nodes || cgraph->nodes[node_idx]->op != GGML_OP_MUL_MAT ||
        cgraph->nodes[node_idx + 2]->op != GGML_OP_GLU ||
        cgraph->nodes[node_idx + 2]->ne[1] > ggml_sycl_fuse_glu_max_ncols_for(ctx.device, cgraph->nodes[node_idx]) ||
        !ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return true;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * act  = up->src[1];

    if (ggml_backend_buffer_is_sycl_split(wu->buffer) || ggml_backend_buffer_is_sycl_split(wg->buffer)) {
        return true;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    const char * act_begin = (const char *) act->data;
    const char * glu_begin = (const char *) glu->data;
    const bool   no_overlap =
        !(act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act));
    if (g_ggml_sycl_enable_esimd && act->ne[1] == 1 && no_overlap &&
        ((wu->type == wg->type && ggml_sycl_supports_reorder_esimd(wu->type)) ||
         (!g_ggml_sycl_prioritize_dmmv && wu->type >= GGML_TYPE_Q2_K && wu->type <= GGML_TYPE_Q6_K &&
          wg->type >= GGML_TYPE_Q2_K && wg->type <= GGML_TYPE_Q6_K))) {
        if (!opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::DMMV) ||
            !opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::DMMV)) {
            return false;
        }
    }
#endif

    if (g_ggml_sycl_prioritize_dmmv) {
        return true;
    }

    if (wg->type == wu->type && gate->src[1] == act && act->ne[1] >= ggml_sycl_xmx_min_cols(wu->type) &&
        act->ne[1] <= g_ggml_sycl_xmx_glu_max_cols) {
        if (!opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ) ||
            !opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ)) {
            return false;
        }
    }

    const bool reorder_pair = wg->type == wu->type &&
        (wu->type == GGML_TYPE_Q4_K || (wu->type == GGML_TYPE_Q5_K && ggml_sycl_q5_k_mmvq_reuse(ctx.device)));
    if (act->ne[1] <= MMVQ_MAX_BATCH_SIZE && reorder_pair && !(wu->type == GGML_TYPE_Q5_K && act->ne[1] > 5)) {
        if (!opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ) ||
            !opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ)) {
            return false;
        }
    }

    return true;
}

// Fused dense-FFN mat-vec for the {mul_mat(gate), mul_mat(up), GLU} subgraph at node_idx.
// Returns false if it declined, in which case the caller runs the three nodes normally.
static bool ggml_sycl_mul_mat_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return false;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * act  = up->src[1];

    // this writes glu->data directly rather than the per-device row slices that
    // ggml_sycl_op_mul_mat() stitches back together, so it cannot serve split weights
    if (ggml_backend_buffer_is_sycl_split(wu->buffer) || ggml_backend_buffer_is_sycl_split(wg->buffer)) {
        return false;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // single-column same-type K-quant or Q8_0 pairs take the ESIMD kernel, as the unfused mul-mats
    // would via DMMV; if the reorder layout could not be installed, fall through to mmvq
    if (g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
        ggml_sycl_supports_reorder_esimd(wu->type) &&
        ggml_sycl_mul_mat_glu_dmmv_esimd(ctx, glu, gate, up, wu, wg, act)) {
        return true;
    }
#endif

    // with DMMV prioritised the unfused path would not have gone through mmvq at all
    if (g_ggml_sycl_prioritize_dmmv) {
        return false;
    }

    // gate and up of one type the XMX kernel handles, it needs the reorder layout like the unfused mmvq path
    if (wg->type == wu->type && gate->src[1] == act && act->ne[1] >= ggml_sycl_xmx_min_cols(wu->type) &&
        act->ne[1] <= g_ggml_sycl_xmx_glu_max_cols) {
        opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
        opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);
        if (can_use_xmx_batch(ctx.device, wu, act) && can_use_xmx_batch(ctx.device, wg, act) &&
            ggml_sycl_mul_mat_glu_xmx(ctx, glu, up, wu, wg, act)) {
            return true;
        }
    }

    // non-XMX fused GLU paths stay capped at GGML_SYCL_FUSE_GLU
    if (act->ne[1] > ggml_sycl_fuse_glu_max_ncols()) {
        return false;
    }

    // the kernels below take up to MMVQ_MAX_BATCH_SIZE columns, a wider batch got here for the XMX kernel
    if (act->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // single-column K-quant pairs take the ESIMD kernel, as the unfused mul-mats would via DMMV:
    // same-type Q2_K..Q8_0, or mixed Q2_K..Q6_K gate/up; if the reorder layout could not be
    // installed, fall through to mmvq
    if (g_ggml_sycl_enable_esimd && act->ne[1] == 1 &&
        ((wu->type == wg->type && ggml_sycl_supports_reorder_esimd(wu->type)) ||
         (wu->type >= GGML_TYPE_Q2_K && wu->type <= GGML_TYPE_Q6_K &&
          wg->type >= GGML_TYPE_Q2_K && wg->type <= GGML_TYPE_Q6_K)) &&
        ggml_sycl_mul_mat_glu_dmmv_esimd(ctx, glu, gate, up, wu, wg, act)) {
        return true;
    }
#endif

    // quant pairs the reorder kernel does not serve take the standard-layout fused path instead
    // (q2_K..q6_K, iq4_xs and q8_0 pairs incl. mixed have a plain kernel); same-type q4_K / q5_K
    // keep the reorder path below
    const bool reorder_pair = wg->type == wu->type &&
        (wu->type == GGML_TYPE_Q4_K || (wu->type == GGML_TYPE_Q5_K && ggml_sycl_q5_k_mmvq_reuse(ctx.device)));
    if (!reorder_pair) {
        return ggml_sycl_mul_mat_glu_mmvq_plain(ctx, glu, up, wu, wg, act);
    }

    // past 5 columns the two unfused q5_K GEMVs are faster than the fused kernel
    if (wu->type == GGML_TYPE_Q5_K && act->ne[1] > 5) {
        return false;
    }

    // install the reorder (SoA) layout the fused kernel needs, as the unfused mmvq path would;
    // a no-op once done. after the bail checks so a declined op does not pay for it.
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);

    if (!ggml_sycl_tensor_is_reordered(wu) || !ggml_sycl_tensor_is_reordered(wg)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    // one activation, quantized once and fully consumed into src1_ddq before the GEMV on this
    // in-order queue, so glu->data aliasing the dead activation needs no memory-range check
    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
                                             (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_reorder(wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                               (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11,
                                               /*stride_col_y_bytes=*/src1_padded_cols * (int) sizeof(block_q8_1) /
                                                   QK8_1,
                                               /*stride_col_dst=*/(int) glu->ne[0], stream);
}



__dpct_inline__ static void k_copy_src1_to_contiguous(
    const char *__restrict__ src1_original, char *__restrict__ src1_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping,
    int64_t ne11, int64_t ne10, size_t nb10, size_t nb11, size_t nb12,
    const sycl::nd_item<3> &item_ct1) {
    const int32_t src1_row = item_ct1.get_group(2);

    const int32_t iid1 = row_mapping[src1_row].i2;
    const int32_t id   = row_mapping[src1_row].i1;

    const int64_t i11 = id % ne11;
    const int64_t i12 = iid1;

    const char * src1_row_original = src1_original + i11 * nb11 + i12 * nb12;
    float * src1_row_contiguous = (float *)(src1_contiguous + (size_t) src1_row * ne10 * sizeof(float));

    if (nb10 == sizeof(float)) {
        const float * src1_row_f32 = (const float *) src1_row_original;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < ne10;
             i += item_ct1.get_local_range(2)) {
            src1_row_contiguous[i] = src1_row_f32[i];
        }
    } else {
        for (int i = item_ct1.get_local_id(2); i < ne10;
             i += item_ct1.get_local_range(2)) {
            src1_row_contiguous[i] = *(const float *)(src1_row_original + (size_t) i * nb10);
        }
    }
}

__dpct_inline__ static void k_copy_dst_from_contiguous(
    char *__restrict__ dst_original, const char *__restrict__ dst_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    const float * dst_row_contiguous = (const float *)(dst_contiguous + (size_t) i * ne0 * sizeof(float));
    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

#pragma unroll
    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = dst_row_contiguous[j];
    }
}

__dpct_inline__ static void k_zero_dst_rows(
    char *__restrict__ dst_original,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = 0.0f;
    }
}

// layout checks for the fused MMVQ path; the type check is ggml_sycl_mul_mat_id_should_use_mmvq
static bool ggml_sycl_mul_mat_id_mmvq_eligible(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];

    if (ne12 < 1 || ne12 > MMVQ_MAX_BATCH_SIZE) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
    // experts may be strided (nb[2] > ne[1]*nb[1]); the kernels need packed rows within an expert
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) return false;
    if (!ggml_is_contiguous(src1)) return false;

    const int64_t n_ids_per_group = ids->ne[0];
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) return false;
    if (ne11 != 1 && ne11 != n_ids_per_group) return false;

    return true;
}

// returns true when ggml_sycl_mul_mat_id takes the fused MMVQ path
static bool ggml_sycl_mul_mat_id_should_use_mmvq(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (!ggml_sycl_mul_mat_id_mmvq_eligible(src0, dst->src[1], dst->src[2], dst)) {
        return false;
    }
    const bool reordered = ggml_sycl_tensor_is_reordered(src0);
    return reordered ? ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type) :
                       ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type);
}

// Fused MoE decode / speculative verify (ne12 <= MMVQ_MAX_BATCH_SIZE) fast path. Returns false to fall back to
// the device-scheduled grouped GEMM (when eligible) or the per-expert loop below.
static bool ggml_sycl_mul_mat_id_mmvq_fused(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst)
{
    if (!ggml_sycl_mul_mat_id_should_use_mmvq(dst)) return false;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t n_ids_per_group = ids->ne[0];
    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    const int       n_experts_used   = (int) n_ids_per_group;
    const int       n_tokens         = (int) ne12;
    const int       nrows            = (int) src0->ne[1];

    // Lazily reorder supported expert weights into a per-expert SoA layout, then run the reorder
    // GEMV. Placed after the bail checks so a non-dispatchable op does not pay the reorder cost.
    opt_for_reorder_id(&ctx, src0);
    const bool use_reorder = ggml_sycl_tensor_is_reordered(src0);

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // reads the f32 activation itself, so the q8_1 quantize below is skipped (single-token only)
    if (n_tokens == 1 && use_reorder && g_ggml_sycl_enable_esimd && src0->type == GGML_TYPE_Q3_K &&
        ggml_sycl_mul_mat_vec_q_id_reorder_esimd(src0->type, src0->data, (const float *) src1->data,
            (const int32_t *) ids->data, (float *) dst->data, (int) ne10, nrows, n_experts_used,
            /*expert_weight_stride=*/ src0->nb[2], /*dst_row_stride=*/ dst->nb[1],
            /*src1_row_stride=*/ ne11 == 1 ? 0 : src1->nb[1], stream)) {
        return true;
    }
#endif

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * ne12 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();
    if (use_reorder) {
        quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    } else {
        quantize_row_q8_1_sycl<quantize_q8_1>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    }

    const size_t bytes_per_qrow    = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride   = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    if (use_reorder) {
        return ggml_sycl_mul_mat_vec_q_id_reorder(
            src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
            /*expert_weight_stride=*/ src0->nb[2],
            /*dst_row_stride=*/ dst->nb[1],
            /*dst_token_stride=*/ dst->nb[2],
            src1_row_stride, src1_token_stride,
            /*ids_token_stride=*/ ids->nb[1], stream);
    }
    return ggml_sycl_mul_mat_vec_q_id(
        src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
        (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
        /*expert_weight_stride=*/ src0->nb[2],
        /*dst_row_stride=*/ dst->nb[1],
        /*dst_token_stride=*/ dst->nb[2],
        src1_row_stride, src1_token_stride,
        /*ids_token_stride=*/ ids->nb[1], stream);
}

// Fused decode MoE {mul_mat_id(gate), mul_mat_id(up), GLU} for reordered expert weights.
// Quantizes src1 once and computes gate, up, and GLU in one launch with no intermediate stores.
static bool ggml_sycl_mul_mat_id_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, {})) {
        return false;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * act  = up->src[1];
    const ggml_tensor * ids  = up->src[2];

    if (ggml_backend_buffer_is_sycl_split(wg->buffer) || ggml_backend_buffer_is_sycl_split(wu->buffer)) {
        return false;
    }
    if (!ggml_sycl_src1_prec_allows(gate, GGML_PREC_Q8) || !ggml_sycl_src1_prec_allows(up, GGML_PREC_Q8)) {
        return false;
    }

    // ids dies after up in the unfused graph, so the graph allocator may alias glu->data over ids->data.
    const char * ids_begin = (const char *) ids->data;
    const char * glu_begin = (const char *) glu->data;
    const size_t ids_bytes = (size_t) (ids->ne[1] - 1) * ids->nb[1] + (size_t) ids->ne[0] * sizeof(int32_t);
    if (ids_begin < glu_begin + ggml_nbytes(glu) && glu_begin < ids_begin + ids_bytes) {
        return false;
    }

    opt_for_reorder_id(&ctx, wg);
    opt_for_reorder_id(&ctx, wu);
    if (!ggml_sycl_tensor_is_reordered(wg) || !ggml_sycl_tensor_is_reordered(wu)) {
        return false;
    }

    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/3, " : fused with gate + GLU (MoE)");

    const int64_t   ne10             = act->ne[0];
    const int64_t   ne11             = act->ne[1];
    const int64_t   ne12             = act->ne[2];
    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * ne12 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();
    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>(
        (const float *) act->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
        src1_padded_cols, stream);

    const size_t bytes_per_qrow    = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride   = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    const float       alpha  = ggml_get_op_params_f32(glu, 2);
    const float       limit  = ggml_get_op_params_f32(glu, 3);

    return ggml_sycl_mul_mat_vec_q_id_reorder_glu(
        wg->type, glu_op, alpha, limit, wg->data, wu->data, src1_ddq,
        (const int32_t *) ids->data, (float *) glu->data,
        (int) ne10, (int) wg->ne[1], (int) wg->ne[2], (int) ids->ne[0], (int) ne12,
        /*expert_weight_stride=*/ wg->nb[2],
        /*dst_row_stride=*/ glu->nb[1],
        /*dst_token_stride=*/ glu->nb[2],
        src1_row_stride, src1_token_stride,
        /*ids_token_stride=*/ ids->nb[1], stream);
}

// counting sort of the routed rows by expert id (row_id_i, as chosen by the router):
// builds a projection of a memory layout where each expert's slice is contiguous
static void mmid_counting_sort_rows(
        const ggml_tensor * ids, const char * ids_host,
        int64_t n_ids, int64_t n_as, int64_t n_routed_rows,
        std::vector<int64_t> & expert_counts,
        std::vector<int64_t> & expert_row_offsets,
        std::vector<mmid_row_mapping> & routed_row_src,
        std::vector<mmid_row_mapping> & skipped_row_dst) {

    // frequencies: how many routed rows each expert "owns"
    expert_counts.assign(n_as, 0);
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));
            if (row_id_i == -1) {
                continue;
            }
            expert_counts[row_id_i]++;
        }
    }

    // where each expert's slice starts (row indices) and the previous ends
    expert_row_offsets.assign(n_as + 1, 0);
    for (int64_t i02 = 0; i02 < n_as; i02++) {
        expert_row_offsets[i02 + 1] = expert_row_offsets[i02] + expert_counts[i02];
    }

    std::vector<int64_t> expert_row_next = expert_row_offsets;
    routed_row_src.resize(n_routed_rows);
    skipped_row_dst.clear();
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));

            // a skipped slot has no expert, its dst row is zeroed instead
            if (row_id_i == -1) {
                skipped_row_dst.push_back({(int32_t) id, (int32_t) iid1});
                continue;
            }

            // find and validate the next free row for a given expert (row_id_i)
            const int64_t routed_row = expert_row_next[row_id_i]++;
            GGML_ASSERT(routed_row >= expert_row_offsets[row_id_i]);
            GGML_ASSERT(routed_row < expert_row_offsets[row_id_i + 1]);
            routed_row_src[routed_row] = {(int32_t) id, (int32_t) iid1};
        }
    }
    routed_row_src.resize(expert_row_offsets[n_as]);
}

// true when the device MoE schedule may handle this MUL_MAT_ID: enabled, prefill, and an
// f32/i32 layout it accepts; ggml_sycl_grouped_dequant_gemm_device decides type and width
static bool ggml_sycl_mul_mat_id_device_sched_eligible(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    return (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_DEVICE) && src1->ne[2] != 1 && ggml_is_contiguous(src0) &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src1->nb[1] == sizeof(float)*src1->ne[0] && dst->nb[1] == sizeof(float)*dst->ne[0];
}

static bool ggml_sycl_mul_mat_id_device_wants_reorder(const ggml_tensor * src0) {
    return g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
           ggml_sycl_xmx_gather_type_enabled(src0->type);
}

// The device-scheduled grouped GEMM of dst, and of dst2 when given: a MUL_MAT_ID of the same weight type and
// shape on the same src1 and ids, which then reuses the schedule and the packed src1. False before any work
// is queued when the case is not handled.
static bool ggml_sycl_mul_mat_id_device(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * dst2) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    for (const ggml_tensor * d : { dst, dst2 }) {
        if (d && ggml_sycl_mul_mat_id_device_wants_reorder(d->src[0])) {
            opt_for_reorder_id(&ctx, d->src[0]);
        }
    }
    auto reordered_of = [](const ggml_tensor * w) {
        return ggml_sycl_tensor_is_reordered(w);
    };
    const bool reordered = reordered_of(src0);
    if (dst2 && reordered_of(dst2->src[0]) != reordered) {
        return false;
    }
    const queue_ptr stream = ctx.stream();
    const ggml_sycl_grouped_gemm_rows src1_rows = { (char *) src1->data, nullptr, src1->ne[1], src1->nb[1], src1->nb[2] };
    const ggml_sycl_grouped_gemm_rows dst_rows  = { (char *) dst->data, nullptr, dst->ne[1], dst->nb[1], dst->nb[2] };
    ggml_sycl_grouped_gemm_rows       dst2_rows = {};
    if (dst2) {
        dst2_rows = { (char *) dst2->data, nullptr, dst2->ne[1], dst2->nb[1], dst2->nb[2] };
    }
    if (!ggml_sycl_grouped_dequant_gemm_device(src0->type, reordered, src0->data, src0->nb[2], src1_rows,
            ggml_sycl_src1_prec(dst), dst_rows, (const int32_t *) ids->data, ids->nb[1], src0->ne[2], ids->ne[0],
            ids->ne[1], src0->ne[1], src0->ne[0], ctx.pool(), stream, dst2 ? dst2->src[0]->data : nullptr,
            dst2_rows)) {
        return false;
    }
    // the device schedule drops skipped slots (id == -1), so their dst rows are zeroed here
    const char *  ids_data  = (const char *) ids->data;
    const size_t  ids_nb1   = ids->nb[1];
    char *        dst_data  = (char *) dst->data;
    char *        dst2_data = dst2 ? (char *) dst2->data : nullptr;
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];
    const size_t  nb1b = dst2 ? dst2->nb[1] : 0, nb2b = dst2 ? dst2->nb[2] : 0;
    const int64_t ne0 = dst->ne[0];
    const int     nth = (int) std::min<int64_t>(ne0, 256);
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(ids->ne[1], ids->ne[0] * nth), sycl::range<2>(1, nth)),
        [=](sycl::nd_item<2> item) {
            const int64_t iid1 = item.get_group(0);
            const int64_t id   = item.get_group(1);
            if (*(const int32_t *) (ids_data + iid1*ids_nb1 + id*sizeof(int32_t)) != -1) {
                return;
            }
            float * row = (float *) (dst_data + id*nb1 + iid1*nb2);
            for (int64_t j = item.get_local_id(1); j < ne0; j += nth) {
                row[j] = 0.0f;
            }
            if (dst2_data) {
                float * row2 = (float *) (dst2_data + id*nb1b + iid1*nb2b);
                for (int64_t j = item.get_local_id(1); j < ne0; j += nth) {
                    row2[j] = 0.0f;
                }
            }
        });
    return true;
}

// true when b is a MUL_MAT_ID that ggml_sycl_mul_mat_id_device can run with a (the up and gate of a MoE
// layer): the same weight type and shape, the same src1 and ids, both past the mat-vec path
static bool ggml_sycl_mul_mat_id_pair_ok(const ggml_tensor * a, const ggml_tensor * b) {
    auto device_path = [](const ggml_tensor * d) {
        return ggml_sycl_mul_mat_id_device_sched_eligible(d) && d->src[0]->ne[3] == d->src[1]->ne[3] &&
               ggml_get_src_scale(d, 0) == nullptr && !ggml_backend_buffer_is_sycl_split(d->src[0]->buffer) &&
               !(d->src[1]->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_sycl_src1_prec_allows(d, GGML_PREC_Q8) &&
                 ggml_sycl_mul_mat_id_should_use_mmvq(d));
    };
    return b->op == GGML_OP_MUL_MAT_ID && (b->flags & GGML_TENSOR_FLAG_COMPUTE) && b->src[1] == a->src[1] &&
           b->src[2] == a->src[2] && b->src[0]->type == a->src[0]->type && ggml_are_same_shape(a->src[0], b->src[0]) &&
           a->src[0]->nb[2] == b->src[0]->nb[2] && ggml_are_same_shape(a, b) &&
           ggml_sycl_src1_prec(a) == ggml_sycl_src1_prec(b) && device_path(a) && device_path(b);
}

enum class ggml_sycl_mul_mat_id_route {
    MMVQ_FUSED,
    DEVICE_SCHED,
    HOST_LOOP,
};

struct ggml_sycl_mul_mat_id_plan {
    ggml_sycl_mul_mat_id_route route         = ggml_sycl_mul_mat_id_route::HOST_LOOP;
    bool                       reorders_src0 = false;
    bool                       needs_sync    = true;
};

static ggml_sycl_mul_mat_id_plan ggml_sycl_plan_mul_mat_id(ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    ggml_sycl_mul_mat_id_plan plan;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return plan;
    }

    if (src1->ne[2] <= MMVQ_MAX_BATCH_SIZE && ggml_sycl_src1_prec_allows(dst, GGML_PREC_Q8) &&
        ggml_sycl_mul_mat_id_should_use_mmvq(dst)) {
        plan.route         = ggml_sycl_mul_mat_id_route::MMVQ_FUSED;
        plan.reorders_src0 = true;
        plan.needs_sync    = false;
        return plan;
    }

    if (ggml_sycl_mul_mat_id_device_sched_eligible(dst)) {
        const bool want_reorder = ggml_sycl_mul_mat_id_device_wants_reorder(src0);
        const bool reordered    = ggml_sycl_tensor_is_reordered(src0);
        if (ggml_sycl_grouped_dequant_gemm_device_supported(
                src0->type, reordered, ggml_sycl_src1_prec(dst), src0->ne[2], ids->ne[0], ids->ne[1],
                src0->ne[1], src0->ne[0], ctx.stream())) {
            plan.route         = ggml_sycl_mul_mat_id_route::DEVICE_SCHED;
            plan.reorders_src0 = want_reorder;
            plan.needs_sync    = false;
            return plan;
        }
        plan.reorders_src0 = want_reorder;
    }

    return plan;
}

static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx,
                                 ggml_tensor *dst) try {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer) && "mul_mat_id does not support split buffers");

    const ggml_tensor *ids = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS

    const queue_ptr stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    if (ggml_sycl_plan_mul_mat_id(ctx, dst).route == ggml_sycl_mul_mat_id_route::MMVQ_FUSED) {
        if (ggml_sycl_mul_mat_id_mmvq_fused(ctx, src0, src1, ids, dst)) {
            return;
        }
    }
    GGML_ASSERT(!ggml_sycl_src1_prec_allows(dst, GGML_PREC_Q8) || !ggml_sycl_mul_mat_id_should_use_mmvq(dst));

    if (ggml_sycl_mul_mat_id_device_sched_eligible(dst) && ggml_sycl_mul_mat_id_device(ctx, dst, nullptr)) {
        return;
    }

    std::vector<char> ids_host(ggml_nbytes(ids));
    const char * ids_dev = (const char *) ids->data;

    SYCL_CHECK(CHECK_TRY_ERROR(
        stream->memcpy(ids_host.data(), ids_dev, ggml_nbytes(ids))));

    // also ensures ctx.mmid_row_mapping_host and ctx.mmid_tile_schedule_host are drained before we
    // refill them: the grouped GEMM enqueues an async copy out of the tile schedule, so removing
    // this wait would let the next node overwrite a buffer the device is still reading
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    ggml_tensor src0_row = *src0;
    ggml_tensor src1_row = *src1;
    ggml_tensor dst_row = *dst;

    char *src0_original = (char *)src0->data;
    char *src1_original = (char *)src1->data;
    char *dst_original = (char *)dst->data;

    src0_row.ne[2] = 1;
    src0_row.ne[3] = 1;
    src0_row.nb[3] = nb02;

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[1] = dst_row.nb[0] * ne0;
    dst_row.nb[2] = dst_row.nb[1];
    dst_row.nb[3] = dst_row.nb[1];
    if (ne12 == 1) {
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
            for (int64_t id = 0; id < n_ids; id++) {
                const int32_t i02 = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                const int64_t i11 = id % ne11;
                const int64_t i12 = iid1;

                const int64_t i1 = id;
                const int64_t i2 = i12;

            if (i02 == -1) { // skipped slot
                SYCL_CHECK(CHECK_TRY_ERROR(
                        stream->memset(dst_original + i1*nb1 + i2*nb2, 0, ne0*sizeof(float))));
                continue;
            }

            src0_row.data = src0_original + i02*nb02;
            src1_row.data = src1_original + i11*nb11 + i12*nb12;
            dst_row.data = dst_original + i1*nb1 + i2*nb2;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
            }
        }
    } else {
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        const int64_t n_routed_rows = ids->ne[1] * n_ids;
        const size_t  nb10 = src1->nb[0];
        const size_t  src1_row_bytes = sizeof(float) * ne10;
        const size_t  dst_row_bytes  = sizeof(float) * ne0;
        ggml_sycl_pool_alloc<char> src1_contiguous(ctx.pool(), n_routed_rows * src1_row_bytes);
        ggml_sycl_pool_alloc<char>  dst_contiguous(ctx.pool(), n_routed_rows * dst_row_bytes);

        src1_row.data = src1_contiguous.get();
        dst_row.data  =  dst_contiguous.get();

        // how many "owned" routed rows to pass to each expert
        std::vector<int64_t> expert_row_counts;
        // where each expert's slice starts and the previous ends (row indices, right-exclusive)
        std::vector<int64_t> expert_row_offsets;
        // the sources (slot/token pairs) of contiguous rows to guide k_copy_src1_to_contiguous
        std::vector<mmid_row_mapping> & routed_row_src = ctx.mmid_row_mapping_host;
        // the slot/token pairs of the skipped slots, whose dst rows are zeroed
        std::vector<mmid_row_mapping> skipped_row_dst;

        mmid_counting_sort_rows(ids, ids_host.data(), n_ids, n_as, n_routed_rows,
                                expert_row_counts, expert_row_offsets, routed_row_src, skipped_row_dst);

        const int64_t n_valid_rows = (int64_t) routed_row_src.size();

        ggml_sycl_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool(), n_routed_rows);
        SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(dev_row_mapping.get(), routed_row_src.data(), n_valid_rows*sizeof(mmid_row_mapping))));

        const unsigned int max_work_group_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
        assert(max_work_group_size % (WARP_SIZE * WARP_SIZE) == 0);

        if (!skipped_row_dst.empty()) {
            ggml_sycl_pool_alloc<mmid_row_mapping> dev_skipped(ctx.pool(), skipped_row_dst.size());
            SYCL_CHECK(CHECK_TRY_ERROR(
                    stream->memcpy(dev_skipped.get(), skipped_row_dst.data(), skipped_row_dst.size()*sizeof(mmid_row_mapping))));

            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, skipped_row_dst.size());
            stream->submit([&](sycl::handler &cgh) {
                mmid_row_mapping *__restrict dev_skipped_get = dev_skipped.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_zero_dst_rows(dst_original, dev_skipped_get, ne0, nb1, nb2, item_ct1);
                    });
            });
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne10, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                char *__restrict src1_contiguous_get =
                    src1_contiguous.get();
                mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_src1_to_contiguous(
                            src1_original, src1_contiguous_get,
                            dev_row_mapping_get,
                            ne11, ne10, nb10, nb11, nb12,
                            item_ct1);
                    });
            });
        }

        bool grouped = false;
        if (ggml_is_contiguous(src0) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            // the grouped GEMM reads the reorder (SoA) layout faster, and the first decode step installs it
            // anyway: install it here already, so prefill does not depend on whether a decode ran before
            if (g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
                ggml_sycl_xmx_gather_type_enabled(src0->type)) {
                opt_for_reorder_id(&ctx, src0);
            }
            const bool src0_reordered = ggml_sycl_tensor_is_reordered(src0);
            grouped = ggml_sycl_grouped_dequant_gemm(src0->type, src0_reordered, src0_original, nb02,
                                                     (const float *) src1_contiguous.get(), ggml_sycl_src1_prec(dst),
                                                     (float *) dst_contiguous.get(),
                                                     expert_row_offsets.data(), n_as, ne01, ne10, n_routed_rows,
                                                     ctx.mmid_tile_schedule_host, ctx.pool(), stream);
        }

        for (int64_t i02 = 0; i02 < n_as && !grouped; i02++) {
            const int64_t num_src1_rows = expert_row_counts[i02];

            if (num_src1_rows == 0) {
                continue;
            }

            const int64_t expert_row_offset = expert_row_offsets[i02];

            src0_row.data = src0_original + i02*nb02;

            src1_row.data = src1_contiguous.get() + expert_row_offset * src1_row_bytes;
            src1_row.ne[1] = num_src1_rows;
            src1_row.nb[0] = sizeof(float);
            src1_row.nb[1] = src1_row_bytes;
            src1_row.nb[2] = num_src1_rows * src1_row_bytes;
            src1_row.nb[3] = num_src1_rows * src1_row_bytes;

            dst_row.data = dst_contiguous.get() + expert_row_offset * dst_row_bytes;
            dst_row.ne[1] = num_src1_rows;
            dst_row.nb[0] = sizeof(float);
            dst_row.nb[1] = dst_row_bytes;
            dst_row.nb[2] = num_src1_rows * dst_row_bytes;
            dst_row.nb[3] = num_src1_rows * dst_row_bytes;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                const char *__restrict dst_contiguous_get =
                    dst_contiguous.get();
                const mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_dst_from_contiguous(dst_original,
                                                   dst_contiguous_get,
                                                   dev_row_mapping_get,
                                                   ne0, nb1, nb2, item_ct1);
                    });
            });
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}



static void ggml_sycl_set_main_device(const int main_device) try {
    if (dpct::get_current_device_id() == static_cast<unsigned int> (main_device)) {
        return;
    }
    check_allow_gpu_index(main_device);
    SYCL_CHECK(ggml_sycl_set_device(main_device));

    if (g_ggml_sycl_debug) {
        dpct::device_info prop;
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, dpct::dev_mgr::instance().get_device(main_device))));
        GGML_LOG_INFO("Using device %d (%s) as main device\n",
                main_device, prop.get_name());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_op_mul_mat_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != nullptr && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float *      dst_d   = (float *) dst->data;
    const char * scale_d = (const char *) scale->data;
    queue_ptr    stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // MUL_MAT_ID always checks ids so skipped slots (expert < 0) stay zero even for infinite per-tensor scales;
    // per-expert scales index by expert (scalar [n_expert] or 2D per-channel [n_out, n_expert]).
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    constexpr int64_t block_size = 256;
    if (is_id) {
        const ggml_tensor * ids     = dst->src[2];
        const char *        ids_d   = (const char *) ids->data;
        const size_t        ids_nb0 = ids->nb[0];
        const size_t        ids_nb1 = ids->nb[1];
        const size_t        ch_str  = per_channel_expert ? scale->nb[0] : (!per_expert && scale->ne[0] == ne0 ? scale->nb[0] : 0);
        const size_t        exp_str = per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0;
        const int64_t       total   = ne0 * ne1 * ne2;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = i / (ne0 * ne1);
                const int32_t expert = *(const int32_t *) (ids_d + i1 * ids_nb0 + i2 * ids_nb1);
                if (expert < 0) {
                    return;
                }
                dst_d[i] *= *(const float *) (scale_d + i0 * ch_str + (int64_t) expert * exp_str);
            });
    } else {
        const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
        const size_t  snb0 = scale->nb[0], snb1 = scale->nb[1], snb2 = scale->nb[2], snb3 = scale->nb[3];
        const int64_t total = ne0 * ne1 * ne2 * ne3;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const size_t  si = (i0 % sne0) * snb0 + (i1 % sne1) * snb1 + (i2 % sne2) * snb2 + (i3 % sne3) * snb3;
                dst_d[i] *= *(const float *) (scale_d + si);
            });
    }
}

static bool ggml_sycl_compute_forward(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst) try {
    GGML_SYCL_DEBUG("[SYCL] ggml_sycl_compute_forward: dst=%s, op=%s\n", dst->name, ggml_op_name(dst->op));
    if (!g_sycl_loaded) return false;

    switch (dst->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            GGML_SYCL_DEBUG("%s: Tensor NO-OP\n", __func__);
            return true;
        default:
            break;
    }

    std::optional<scope_op_debug_print> scope_dbg_print;
    if (UNLIKELY(g_ggml_sycl_debug)) {
        std::size_t num_src = 0;
        for (std::size_t i = GGML_MAX_SRC; i > 0; --i) {
            if (dst->src[i - 1] != nullptr) {
                num_src = i;
                break;
            }
        }
        scope_dbg_print.emplace(ggml_op_desc(dst), dst, num_src);
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_sycl_op_argmax(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_sycl_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_sycl_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_sycl_op_conv_3d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_sycl_op_conv_transpose_1d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_sycl_op_conv2d_transpose(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_sycl_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_sycl_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_sycl_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_sycl_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_sycl_op_set(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_sycl_op_set_rows(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_sycl_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_sycl_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_sycl_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_sycl_op_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_sycl_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_sycl_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_sycl_sub(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_sycl_count_equal(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_sycl_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_sycl_mul(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_sycl_log(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_sycl_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_NEG:
                    ggml_sycl_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_sycl_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_sycl_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_sycl_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_sycl_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_sycl_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_sycl_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_sycl_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_sycl_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_sycl_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_sycl_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_sycl_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_sycl_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_sycl_softplus(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_sycl_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_ABS:
                    ggml_sycl_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_sycl_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_sycl_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_sycl_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_sycl_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_sycl_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_sycl_trunc(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_sycl_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_sycl_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_sycl_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_sycl_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_sycl_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_sycl_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_sycl_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_sycl_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_sycl_op_group_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_sycl_op_concat(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_sycl_op_pad_reflect_1d(ctx,dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_sycl_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_sycl_op_pad(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_sycl_leaky_relu(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_sycl_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_sycl_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_sycl_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            /* ggml_sycl_mul_mat_id is dependent on ggml_sycl_mul_mat */
            ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            if (ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            ggml_sycl_mul_mat_id(ctx, dst);
            if (ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_sycl_op_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_sycl_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_sycl_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_sycl_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_sycl_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_sycl_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_sycl_clamp(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_sycl_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_sycl_op_tri(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_sycl_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_sycl_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_sycl_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_sycl_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_sycl_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_sycl_rope_back(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_sycl_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_sycl_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_sycl_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_sycl_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_sycl_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_sycl_op_sum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_sycl_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_sycl_op_mean(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_sycl_op_argsort(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_sycl_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(dst);
                if (id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                    ggml_sycl_op_top_k_rows(ctx, dst);
                } else {
                    return false;
                }
            }
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_sycl_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_sycl_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_sycl_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_sycl_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_sycl_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_sycl_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_sycl_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_sycl_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_sycl_ssm_scan(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_sycl_fill(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_sycl_cumsum(ctx, dst);
            break;
        case GGML_OP_DIAG:
            ggml_sycl_diag(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_sycl_solve_tri(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_sycl_roll(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_sycl_arange(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_sycl_flash_attn_ext(ctx, dst);
            break;
        default:
            return false;
    }

    return true;
} catch (sycl::exception & e) {
    std::cerr << e.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::cerr << "Error OP "<<ggml_op_name(dst->op)<< std::endl;
    std::exit(1);
}

GGML_API void ggml_backend_sycl_get_device_description(int device, char *description,
                                      size_t description_size) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_description\n");
    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
        prop, dpct::dev_mgr::instance().get_device(device))));
    snprintf(description, description_size, "%s", prop.get_name());
}
catch (std::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool sycl_get_mem_info(int device, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] [%s] g_ggml_sycl_get_mem_api=%d\n",
        __func__, g_ggml_sycl_get_mem_api);

    MemoryAPIType mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    mem_api_type = get_zes_init_res() == ZE_RESULT_SUCCESS ?
        (MemoryAPIType) g_ggml_sycl_get_mem_api : MemoryAPIType::MEMORY_API_TYPE_SYCL;
#else
    mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;
#endif
    bool res = get_memory_size(dpct::dev_mgr::instance().get_device(device),
        *free, *total, mem_api_type);
    GGML_SYCL_DEBUG("[SYCL] [%s] total = %zu free = %zu\n", __func__, *total, *free);
    return res;
}

void ggml_backend_sycl_get_device_memory(int device, size_t * free, size_t * total) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_memory\n");
    if (!sycl_get_mem_info(device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    ggml_sycl_memtrace_report_device("device memory query", device, *free, *total);
} catch (const std::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_sycl_get_name(ggml_backend_t backend) {

    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    return sycl_ctx->name.c_str();
}

static void ggml_backend_sycl_free(ggml_backend_t backend) {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    delete sycl_ctx;
    delete backend;
}

static void ggml_backend_sycl_set_tensor_async(ggml_backend_t backend,
                                               ggml_tensor *tensor,
                                               const void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_sycl_elided_f32_purge_overwrite(tensor, offset, size);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream();
    ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();
    if (extra && extra->optimized_feature.reorder.load(std::memory_order_acquire) && size > 0) {
        SYCL_CHECK(ggml_sycl_set_device(sycl_ctx->device));
        ggml_sycl_prepare_tensor_overwrite(tensor, offset, size, /*full_contiguous_write=*/true, stream, extra);
    }
    if (size > ggml_sycl_host_staging::chunk_size) {
        // pageable copies are erratic above the staging chunk size; keep them on the staged path
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_copy_host_to_device(sycl_ctx->device, *stream,
            (char *)tensor->data + offset, (const char *)data, size)));
    } else {
        SYCL_CHECK(CHECK_TRY_ERROR(
            (stream)->memcpy((char *)tensor->data + offset, data, size)));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_get_tensor_async(ggml_backend_t backend,
                                               const ggml_tensor *tensor,
                                               void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_sycl_elided_f32_host_read_check(tensor, __func__);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream();
    const ggml_tensor * root = ggml_sycl_reorder_root(tensor);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(root ? root->extra : nullptr);
    std::unique_lock<std::mutex> lock =
        extra ? std::unique_lock<std::mutex>(extra->reorder_mutex) : std::unique_lock<std::mutex>();
    if (extra && extra->optimized_feature.reorder.load(std::memory_order_acquire) && size > 0) {
        SYCL_CHECK(ggml_sycl_set_device(sycl_ctx->device));
        const size_t base_offset = (size_t) ((const char *) tensor->data - (const char *) root->data) + offset;
        const size_t root_bytes  = ggml_nbytes(root);
        const size_t canon_size  = base_offset < root_bytes ? std::min(size, root_bytes - base_offset) : 0;
        if (canon_size > 0) {
            ggml_sycl_unreorder_host_range(root, base_offset, data, canon_size, stream);
        }
        if (canon_size < size) {
            SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy((char *) data + canon_size,
                                                        (const char *) tensor->data + offset + canon_size,
                                                        size - canon_size)));
        }
        return;
    }
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy(
        data, (const char *)tensor->data + offset, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
static void ggml_backend_sycl_synchronize(ggml_backend_t backend) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    const queue_ptr stream = sycl_ctx->stream();
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->wait()));

    GGML_UNUSED(backend);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_sycl_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
// returns the number of following nodes to skip (0 = no fusion)
// ported from ggml_cuda_try_gdn_cache_fusion - pure graph inspection, backend-agnostic
static int ggml_sycl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                          ggml_sycl_gated_delta_net_fused_cache & fused_state_cpy) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output, and the cpy
    // found below is taken to be its only reader, as it is in every graph that builds this op
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the cpy must be the first node the compute loop below runs, so nothing can read the cache first.
    // skip exactly what that loop skips: views, no-ops, and nodes the graph does not compute.
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view, with the per-seq stride D that the kernel assumes.
    // ggml_cpy pins src to the same element count, so src needs no shape check of its own.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    // replay: the kernel reads the pending inputs (src[6..8]) while it writes the cache, so they must not share memory
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    for (int s = 6; s <= 8; ++s) {
        if (gdn->src[s] != nullptr && overlaps(gdn->src[s], dst)) {
            return 0;
        }
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // replay (not KDA): the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int     skip_in = skip;
        int     n_in    = 0;
        for (int j = node_idx + skip + 1; n_in < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + n_in];
            const ggml_tensor * s0 = n->src[0];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) ||
                d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float) ||
                overlaps(d, gdn->src[6]) || overlaps(d, gdn->src[7]) || overlaps(d, gdn->src[8])) {
                break;
            }
            in_dst[n_in] = (float *) d->data;
            in_nb2[n_in] = d->nb[2] / sizeof(float);
            in_nb3[n_in] = d->nb[3] / sizeof(float);
            skip_in      = j - node_idx;
            ++n_in;
        }
        if (n_in == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// Deferring a cache read from a GET_ROWS to its consumer is sound only if nothing WRITES
// the cache in between. Reads in between are irrelevant: the cache is not being modified,
// only read later than it used to be.
// Nodes in `skip` are folded away and never launch.
static bool region_touched_between(const ggml_cgraph * cgraph, int from, int to, const ggml_tensor * cache,
                                   bool include_reads, const ggml_tensor * const * skip = nullptr,
                                   int n_skip = 0) {
    const char * cache_beg = (const char *) cache->data;
    const size_t cache_len = ggml_nbytes(cache);
    auto hits_cache = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const char * tb = (const char *) t->data;
        return tb < cache_beg + cache_len && cache_beg < tb + ggml_nbytes(t);
    };
    for (int j = from; j < to; j++) {
        ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
            n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE ||
            (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch, writes nothing
        }
        if (std::find(skip, skip + n_skip, n) != skip + n_skip) {
            continue;
        }
        // a node writes its own tensor; CPY and SET_ROWS write through src[1] instead.
        // In-place ops alias src[0] into the node itself, so checking the node covers them.
        if (hits_cache(n)) {
            return true;
        }
        if ((n->op == GGML_OP_CPY || n->op == GGML_OP_SET_ROWS) && hits_cache(n->src[1])) {
            return true;
        }
        // Deferring a *write* also has to clear readers, which deferring a read does not:
        // a reader in between would see the previous step's state.
        if (include_reads) {
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (hits_cache(n->src[k])) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool cache_written_between(const ggml_cgraph * cgraph, int from, int to, const ggml_tensor * cache) {
    return region_touched_between(cgraph, from, to, cache, /*include_reads=*/false);
}

// The causal-conv state reaches its CONCAT as GET_ROWS(conv_state_cache, row_index), which
// copies this sequence's row into a temp so the concat can read the temp. At decode that is
// 48 gathers per token of 30720 floats, 5.75 us each -- on the ~4.8 us launch floor, i.e.
// almost pure dispatch cost. The concat can select the cache row itself.
//
// Returns the consuming CONCAT, or nullptr.
template <typename Prof>
static ggml_tensor * find_conv_state_gather(Prof & prof, const ggml_cgraph * cgraph, int i) {
    if (!ggml_sycl_conv_fold_enabled()) {
        return nullptr;
    }
    ggml_tensor * g = cgraph->nodes[i];
    if (g->op != GGML_OP_GET_ROWS || g->type != GGML_TYPE_F32) {
        return nullptr;
    }
    if (g->src[0] == nullptr || g->src[1] == nullptr) {
        return nullptr;
    }
    if (g->src[0]->type != GGML_TYPE_F32 || g->src[1]->type != GGML_TYPE_I32) {
        return nullptr;
    }
    if (!ggml_is_contiguous(g->src[0]) || !ggml_is_contiguous(g)) {
        return nullptr;
    }
    if (g->src[0]->ne[2] != 1 || g->src[0]->ne[3] != 1) {
        return nullptr;
    }
    // dropping the materialised copy must be unobservable, so it may have one consumer
    if (ggml_node_get_use_count(cgraph, i) != 1) {
        return nullptr;
    }

    // SPLIT THE MARK. Everything above is a cheap predicate -- op, type, src
    // presence, contiguity, ne2/ne3, and a use count that is a hash lookup -- and on
    // this graph most calls reject here and never reach the concat scan below. The one
    // mark that used to close the whole call therefore averaged a BIMODAL population:
    // many near-free rejects and a few that walk the tail. That is why the candidate could not
    // validated -- HOST/conv-gather-scan swung 11.0 to 37.6 us/call across two builds on
    // a fixed workload, a 3.4x range, with the effect nowhere near it. Closing the probe
    // block and the tail walk separately gives each its own row, and only the tail walk
    // is worth optimising.
    prof.mark_cheap("HOST/conv-gather-probe", 0);

    // The state reaches the concat through the reshape build_rs leaves behind. It is NOT
    // enough to look at the first concat after the gather: qwen3next.cpp builds qkv_mixed
    // from two ggml_concat calls and the conv concat consumes that, so on this model the
    // first concat downstream is concat(query, key) and stopping there rejects every
    // decode graph. Scan for the concat that actually reads the gather; the hazard scan
    // below is what makes the wider window safe.
    ggml_tensor * cat     = nullptr;
    int           cat_idx = -1;
    for (int j = i + 1; j < cgraph->n_nodes; j++) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_CONCAT) {
            continue;
        }
        const ggml_tensor * s0 = n->src[0];
        if (s0 == g || (s0 != nullptr && s0->view_src == g)) {
            cat     = n;
            cat_idx = j;
            break;
        }
    }
    prof.mark_cheap("HOST/conv-gather-scan", 0);
    if (cat == nullptr || cat->src[0] == nullptr || cat->src[1] == nullptr) {
        return nullptr;
    }

    // Only the flat non-contiguous dim-0 path implements the fold. That is exactly the
    // decode shape: ggml_concat(conv_state, ggml_transpose(x), 0) is non-contiguous by
    // construction and its ne0 is (d_conv-1) + n_tokens, i.e. 4 at one token and 7 at an
    // MTP verify width of 4. Prefill's ne0 is 515 and takes the per-row form, where the
    // gather is once per layer per *ubatch* rather than per token and is not worth it.
    if (((const int32_t *) cat->op_params)[0] != 0) {
        return nullptr;
    }
    // A per-i3 slice would have to be added to the folded address, and is not.
    if (cat->ne[3] != 1) {
        return nullptr;
    }
    // Both concat forms implement the fold, and which one runs is decided by contiguity,
    // not by anything the caller controls. That distinction is the whole reason this
    // detector has to know about it: at a decode width of one token ggml_transpose
    // produces ne[0] == 1, which ggml_is_contiguous accepts however the strides read, so
    // width-1 decode takes the contiguous kernel and every wider step takes the other.
    // Covering only one of them would have left the common case untouched while looking
    // like it worked at MTP width.
    if (!(ggml_is_contiguous(cat->src[0]) && ggml_is_contiguous(cat->src[1]))) {
        // the non-contiguous form only selects its flat kernel below a sub-group
        if (cat->ne[0] >= WARP_SIZE) {
            return nullptr;
        }
    } else if (!ggml_is_contiguous(cat->src[0])) {
        return nullptr;  // unreachable, but the flat kernel assumes it
    }

    // The whole fold is i2 -> rows[i2], which is only correct if the view's sequence
    // stride IS the cache's row stride and the sequence count matches the gathered rows.
    // Asserted rather than assumed: this server runs --parallel 2, so getting it wrong
    // would corrupt one sequence's conv state and leave the other correct -- a quality
    // complaint, not a crash.
    if (cat->src[0]->ne[2] != g->ne[1] || cat->src[0]->ne[3] != 1) {
        return nullptr;
    }
    if (cat->src[0]->nb[2] != g->src[0]->nb[1]) {
        return nullptr;
    }
    if (g->src[1]->ne[0] < cat->src[0]->ne[2]) {
        return nullptr;
    }
    // A view with a byte offset would need that offset carried into the cache address;
    // the fold only replaces the sequence term, so require the chain to start at the row.
    if ((const char *) cat->src[0]->data != (const char *) g->data) {
        return nullptr;
    }
    // Skipping the gather leaves its buffer unwritten, so EVERY reference to it or to a
    // view of it must be inside the chain that ends at this concat. Widening the search
    // above widened this obligation with it: a second consumer would read a buffer
    // nothing wrote, and would do it silently.
    for (int j = i + 1; j < cgraph->n_nodes; j++) {
        ggml_tensor * n        = cgraph->nodes[j];
        const bool    in_chain = (n == cat) || (n->view_src == g);
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * s = n->src[k];
            if (s == nullptr || (s != g && s->view_src != g)) {
                continue;
            }
            if (!in_chain) {
                return nullptr;
            }
        }
        // a view in the chain must stay a view: anything that materialises it reads the
        // buffer the gather no longer fills
        if (n->view_src == g && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
            n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE && n->op != GGML_OP_NONE) {
            return nullptr;
        }
    }

    if (cache_written_between(cgraph, i + 1, cat_idx, g->src[0])) {
        return nullptr;
    }
    return cat;
}

// The other half of the causal-conv pair. The chain collapse folds away the GET_ROWS that reads the
// state; this folds away the CPY that writes it back:
//
//   CONCAT(cache_row, x) -> conv_input -> CPY(conv_input[:, n_t:], cache_row)
//                                      -> SSM_CONV -> out
//
// The CPY's bytes are exactly the last d_conv-1 values of the LAST token's conv window,
// and the ssm_conv work-item computing that token already holds them in registers.
//
// Note the direction: `build_conv_state` calls ggml_build_forward_expand on the CPY before
// ggml_ssm_conv is ever created, so the CPY sits at a LOWER graph index than its producer's
// consumer. This fold therefore *defers* a write rather than advancing one, and is anchored
// at the CPY. Scanning forward from the ssm_conv finds nothing at all.
//
// Given the CPY at index j, returns the ssm_conv that will perform the write, or nullptr.
static ggml_tensor * find_ssm_conv_for_writeback(const ggml_cgraph * cgraph, int j) {
    if (!ggml_sycl_conv_wb_enabled()) {
        return nullptr;
    }
    ggml_tensor * cpy = cgraph->nodes[j];
    if (cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_F32) {
        return nullptr;
    }
    ggml_tensor * a = cpy->src[0];
    ggml_tensor * b = cpy->src[1];
    if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return nullptr;
    }
    ggml_tensor * base = a->view_src != nullptr ? a->view_src : a;

    // The first ssm_conv after this CPY is this layer's; a later one belongs to another
    // layer and reads another conv_input.
    ggml_tensor * conv     = nullptr;
    int           conv_idx = -1;
    for (int i = j + 1; i < cgraph->n_nodes; i++) {
        ggml_tensor * n = cgraph->nodes[i];
        if (n->op != GGML_OP_SSM_CONV) {
            continue;
        }
        if (n->src[0] == base && n->type == GGML_TYPE_F32) {
            conv     = n;
            conv_idx = i;
        }
        break;
    }
    if (conv == nullptr || conv->src[0] == nullptr || conv->src[1] == nullptr) {
        return nullptr;
    }
    if (conv->src[1]->type != GGML_TYPE_F32) {
        return nullptr;
    }

    const int64_t d_conv  = conv->src[1]->ne[0];
    const int64_t d_inner = conv->ne[0];
    const int64_t n_t     = conv->ne[1];
    const int64_t n_s     = conv->ne[2];
    if (d_conv < 2) {
        return nullptr;
    }
    // the writeback lives only in the scalar form; ask the dispatcher rather than restate
    // its condition, so the two cannot disagree
    if (ggml_sycl_ssm_conv_prefers_tiled((int) d_conv, (int) d_inner, (int) n_t)) {
        return nullptr;
    }
    // the kernel indexes src0 as a dense [d_conv-1+n_t, d_inner, n_s]
    if (base->nb[0] != sizeof(float) || base->nb[1] != (size_t) base->ne[0] * sizeof(float)) {
        return nullptr;
    }
    // the source must be exactly the trailing window, at the offset the last-token
    // work-item happens to hold
    if (a->ne[0] != d_conv - 1 || a->ne[1] != d_inner || a->ne[2] != n_s || a->ne[3] != 1) {
        return nullptr;
    }
    if (a->nb[1] != base->nb[1] || a->nb[2] != base->nb[2]) {
        return nullptr;
    }
    if ((const char *) a->data != (const char *) base->data + (size_t) n_t * sizeof(float)) {
        return nullptr;
    }
    // and the destination one contiguous cache row per sequence, so that ggml_cpy's flat
    // element order puts channel c at c*(d_conv-1) -- which is what the kernel writes
    if (b->nb[0] != sizeof(float)) {
        return nullptr;
    }
    if (b->ne[0] != (d_conv - 1) * d_inner || b->ne[1] != n_s || b->ne[2] != 1 || b->ne[3] != 1) {
        return nullptr;
    }

    // Reading conv_input at the ssm_conv rather than here needs nothing to rewrite it in
    // between.
    if (region_touched_between(cgraph, j + 1, conv_idx, base, /*include_reads=*/false)) {
        return nullptr;
    }
    // And deferring the write needs nothing to read OR write the destination in between --
    // a reader would otherwise see the previous step's state. That scan also covers any
    // consumer of the CPY node itself, whose bytes are the destination's.
    if (region_touched_between(cgraph, j + 1, conv_idx + 1, b, /*include_reads=*/true)) {
        return nullptr;
    }
    return conv;
}

// The whole causal-conv chain in one dispatch, at a decode width of one token.
//
//   GET_ROWS(cache,rows) -> CONCAT(state, x) -> CPY(concat[:,1:], cache)
//                                            -> SSM_CONV -> out
//
// The chain collapse removes the GET_ROWS and the CPY; this removes the CONCAT as well, by
// having the conv read the cache row and the projection directly. 97% of the conv
// dispatches this server issues are n_t == 1 (measured: 6048 of 6240 across --parallel 2
// with speculative decoding), and restricting to that is what keeps the change small --
// at n_t > 1 the chain keeps the chain-collapse path.
//
// Anchored at the CONCAT, whose gather the chain collapse has already folded, so `gather` is in hand.
// Fills out_conv/out_cpy and returns true when the whole chain can collapse.
// Prefill twin of find_conv_collapse. At prefill widths the concat spends its whole
// dispatch materialising ggml_transpose(qkv_mixed); the fold reads the untransposed
// buffer through its strides instead and absorbs the snapshot CPYs in the same
// registers, so CONCAT + K CPYs + SSM_CONV + SILU become one dispatch. The finder
// must account for EVERY consumer of the concat: one conv, plus view->CPY chains
// whose (s_idx, dst) sequence matches the snapshot-slot arithmetic build_conv_state
// emits. Anything else rejects -- the concat buffer is never written, so an
// unaccounted reader would read garbage silently.
struct conv_prefill_fold {
    ggml_tensor * conv = nullptr;
    ggml_tensor * silu = nullptr;
    float *       wb_base   = nullptr;
    int64_t       wb_stride = 0;   // floats between consecutive slots
    int64_t       wb_s2     = 0;   // floats between sequences within one slot
    int           wb_count  = 0;
    ggml_tensor * skip[8]   = {};  // cpy + view nodes this fold absorbs
    int           n_skip    = 0;
};

static bool find_conv_prefill_fold(const ggml_cgraph * cgraph, int cat_idx, conv_prefill_fold * out) {
    if (!ggml_sycl_conv_prefill_fold_enabled()) {
        return false;
    }
    ggml_tensor * cat = cgraph->nodes[cat_idx];
    ggml_tensor * st  = cat->src[0];
    ggml_tensor * x   = cat->src[1];
    if (st == nullptr || x == nullptr) {
        return false;
    }
    if (((const int32_t *) cat->op_params)[0] != 0 || cat->ne[3] != 1) {
        return false;
    }
    if (cat->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    // state is the gathered [DC-1, C, S] block; the kernel is instantiated at DC=4
    if (st->ne[0] != 3 || !ggml_is_contiguous(st)) {
        return false;
    }
    const int64_t n_t = cat->ne[0] - st->ne[0];
    const int64_t C   = cat->ne[1];
    const int64_t S   = cat->ne[2];
    // decode widths belong to find_conv_collapse; this fold is the prefill form
    if (n_t < 8 || x->ne[0] != n_t || x->ne[1] != C || x->ne[2] != S || st->ne[1] != C || st->ne[2] != S) {
        return false;
    }
    if (x->nb[0] % sizeof(float) != 0 || x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
        return false;
    }

    // Account for EVERY reader of the concat across the WHOLE graph: one SSM_CONV,
    // plus snapshot views whose only consumer is a CPY of the shape build_conv_state
    // emits. The concat buffer is never written under this fold, so one unaccounted
    // reader means silent garbage -- reject on anything unrecognised.
    ggml_tensor * conv = nullptr;
    int conv_idx = -1;
    struct cpy_rec { int64_t s_idx; ggml_tensor * cpy; };
    cpy_rec       cpys[4];
    int           n_cpy = 0;
    ggml_tensor * views[4];
    int           view_consumers[4] = { 0, 0, 0, 0 };
    int           n_view = 0;

    int view_idx[4] = { -1, -1, -1, -1 };

    // Bounded window: the builder emits views, CPYs, conv and silu adjacent to the
    // concat. Readers OUTSIDE the window cannot escape accounting -- the use-count
    // reconciliation below fails and the fold rejects.
    const int scan_end = std::min(cgraph->n_nodes, cat_idx + 32);
    for (int j = cat_idx + 1; j < scan_end; j++) {
        ggml_tensor * n = cgraph->nodes[j];

        // a view OF the concat: record it; its consumers are checked below
        if (n->view_src == cat) {
            if (n->op != GGML_OP_VIEW || n_view >= 4) {
                return false;
            }
            if (n->ne[0] != st->ne[0] || n->ne[1] != C || n->ne[2] != S ||
                n->view_offs % sizeof(float) != 0) {
                return false;
            }
            view_idx[n_view] = j;
            views[n_view++]  = n;
            continue;
        }

        // does n read the concat directly or through a recorded view?
        int  via_view    = -1;
        bool reads_cat   = false;
        for (int a = 0; a < GGML_MAX_SRC; a++) {
            const ggml_tensor * src = n->src[a];
            if (src == nullptr) {
                continue;
            }
            if (src == cat) {
                reads_cat = true;
            }
            for (int v = 0; v < n_view; v++) {
                if (src == views[v]) {
                    via_view = v;
                }
            }
        }
        if (!reads_cat && via_view < 0) {
            continue;
        }

        if (n->op == GGML_OP_SSM_CONV && n->src[0] == cat && via_view < 0) {
            if (conv != nullptr) {
                return false;
            }
            conv     = n;
            conv_idx = j;
            continue;
        }
        if (n->op == GGML_OP_CPY && via_view >= 0 && !reads_cat && n->src[0] == views[via_view]) {
            if (n_cpy >= 4 || n->type != GGML_TYPE_F32 || n->nb[0] != sizeof(float)) {
                return false;
            }
            view_consumers[via_view]++;
            const int64_t s_idx = (int64_t) (views[via_view]->view_offs / sizeof(float));
            // absorbed bytes must come from the x region: the owning work-item reads x
            if (s_idx < st->ne[0] || s_idx > cat->ne[0] - st->ne[0]) {
                return false;
            }
            cpys[n_cpy].s_idx = s_idx;
            cpys[n_cpy].cpy   = n;
            n_cpy++;
            continue;
        }
        return false;   // unrecognised reader
    }
    if (conv == nullptr || conv_idx + 1 >= cgraph->n_nodes || n_cpy == 0) {
        return false;
    }
    for (int v = 0; v < n_view; v++) {
        if (view_consumers[v] != 1) {
            return false;   // a snapshot view inside the window with zero or several consumers
        }
    }
    // Use-count reconciliation: the graph's own reference counts must match exactly
    // the readers this window found -- cat is read by the conv and by each view (a
    // view srcs its base), every view by exactly its one CPY. A reader beyond the
    // window shows up as a count this set cannot explain, and the fold rejects.
    if (ggml_node_get_use_count(cgraph, cat_idx) != 1 + n_view) {
        return false;
    }
    for (int v = 0; v < n_view; v++) {
        if (ggml_node_get_use_count(cgraph, view_idx[v]) != 1) {
            return false;
        }
    }
    if (conv->type != GGML_TYPE_F32 || conv->src[1] == nullptr || conv->src[1]->ne[0] != 4 ||
        conv->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv->src[1])) {
        return false;
    }
    if (conv->ne[0] != C || conv->ne[1] != n_t || conv->ne[2] != S) {
        return false;
    }
    ggml_tensor * silu = cgraph->nodes[conv_idx + 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, conv_idx) != 1 || !ggml_is_contiguous(silu)) {
        return false;
    }

    // snapshot arithmetic: s_idx consecutive descending from the final state, dst
    // pointers uniform-stride -- exactly what build_conv_state emits
    for (int a = 0; a < n_cpy; a++) {
        for (int b = a + 1; b < n_cpy; b++) {
            if (cpys[b].s_idx > cpys[a].s_idx) {
                cpy_rec t = cpys[a]; cpys[a] = cpys[b]; cpys[b] = t;
            }
        }
    }
    if (cpys[0].s_idx != cat->ne[0] - st->ne[0]) {
        return false;
    }
    int64_t wb_stride = 0;
    for (int k = 0; k < n_cpy; k++) {
        if (cpys[k].s_idx != cpys[0].s_idx - k) {
            return false;
        }
        if (cpys[k].cpy->nb[1] != cpys[0].cpy->nb[1]) {
            return false;
        }
        if (k == 1) {
            wb_stride = (int64_t) ((float *) cpys[1].cpy->data - (float *) cpys[0].cpy->data);
        }
        if (k >= 1 && (int64_t) ((float *) cpys[k].cpy->data - (float *) cpys[0].cpy->data) != k * wb_stride) {
            return false;
        }
    }

    // The fold runs at the CONCAT but writes the SiLU and the cache rows the graph only writes at the
    // SiLU and the CPYs. The allocator may hand the SiLU's buffer to a node in between (the recurrent
    // state gather of a sequence that is not in place), so any access to either range in between rejects.
    const int64_t wb_s2 = (int64_t) (cpys[0].cpy->nb[1] / sizeof(float));
    int64_t       wb_lo = 0;
    int64_t       wb_hi = 0;
    for (int k = 0; k < n_cpy; k++) {
        wb_lo = std::min(wb_lo, k * wb_stride);
        wb_hi = std::max(wb_hi, k * wb_stride + (S - 1) * wb_s2 + C * st->ne[0]);
    }
    const char * wb_beg   = (const char *) cpys[0].cpy->data + wb_lo * (int64_t) sizeof(float);
    const char * wb_end   = (const char *) cpys[0].cpy->data + wb_hi * (int64_t) sizeof(float);
    const char * silu_beg = (const char *) silu->data;
    const char * silu_end = silu_beg + ggml_nbytes(silu);
    auto touches = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const char * beg = (const char *) t->data;
        const char * end = beg + ggml_nbytes(t);
        return (beg < silu_end && silu_beg < end) || (beg < wb_end && wb_beg < end);
    };
    for (int j = cat_idx + 1; j < conv_idx; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_op_is_empty(n->op)) {
            continue;
        }
        bool absorbed = false;
        for (int k = 0; k < n_cpy; k++) {
            absorbed = absorbed || n == cpys[k].cpy;
        }
        if (absorbed) {
            continue;
        }
        if (touches(n)) {
            return false;
        }
        for (int a = 0; a < GGML_MAX_SRC; a++) {
            if (touches(n->src[a])) {
                return false;
            }
        }
    }

    out->conv      = conv;
    out->silu      = silu;
    out->wb_base   = (float *) cpys[0].cpy->data;
    out->wb_stride = wb_stride;
    out->wb_s2     = wb_s2;
    out->wb_count  = n_cpy;
    out->n_skip    = 0;
    for (int k = 0; k < n_cpy; k++) {
        out->skip[out->n_skip++] = cpys[k].cpy;
    }
    return true;
}

static bool find_conv_collapse(const ggml_cgraph * cgraph, int concat_idx, const ggml_tensor * gather,
                               ggml_tensor ** out_conv, ggml_tensor ** out_cpy, ggml_tensor ** out_silu) {
    if (!ggml_sycl_conv_collapse_enabled()) {
        return false;
    }
    ggml_tensor * cat = cgraph->nodes[concat_idx];
    ggml_tensor * x   = cat->src[1];
    if (x == nullptr || x->type != GGML_TYPE_F32 || cat->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[0] != 1 || x->ne[3] != 1 || x->ne[1] != cat->ne[1] || x->ne[2] != cat->ne[2]) {
        return false;
    }
    if (x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (gather->src[0]->nb[1] % sizeof(float) != 0) {
        return false;
    }

    ggml_tensor * conv     = nullptr;
    int           conv_idx = -1;
    for (int k = concat_idx + 1; k < cgraph->n_nodes; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (n->op != GGML_OP_SSM_CONV) {
            continue;
        }
        if (n->src[0] == cat) {
            conv     = n;
            conv_idx = k;
        }
        break;
    }
    if (conv == nullptr || conv->src[1] == nullptr) {
        return false;
    }
    if (conv->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t d_conv  = conv->src[1]->ne[0];
    const int64_t d_inner = conv->ne[0];
    const int64_t n_t     = conv->ne[1];
    const int64_t n_s     = conv->ne[2];
    // the kernel is instantiated at DC=4 for one token, and holds n_s windows in registers
    if (d_conv != 4 || n_t != 1 || n_s < 1 || n_s > 4) {
        return false;
    }
    if (cat->ne[0] != d_conv || cat->ne[1] != d_inner || cat->ne[2] != n_s || cat->ne[3] != 1) {
        return false;
    }
    if (conv->src[1]->ne[1] != d_inner) {
        return false;
    }
    if (gather->ne[1] != n_s || gather->src[1]->ne[0] < n_s) {
        return false;
    }

    ggml_tensor * cpy     = nullptr;
    int           cpy_idx = -1;
    for (int k = concat_idx + 1; k < conv_idx; k++) {
        ggml_tensor * n = cgraph->nodes[k];
        if (n->op != GGML_OP_CPY || n->type != GGML_TYPE_F32) {
            continue;
        }
        ggml_tensor * a = n->src[0];
        if (a != nullptr && (a == cat || a->view_src == cat)) {
            cpy     = n;
            cpy_idx = k;
            break;
        }
    }
    if (cpy == nullptr || cpy->src[0] == nullptr || cpy->src[1] == nullptr) {
        return false;
    }
    ggml_tensor * a = cpy->src[0];
    ggml_tensor * b = cpy->src[1];
    if (b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) || b->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (a->ne[0] != d_conv - 1 || a->ne[1] != d_inner || a->ne[2] != n_s || a->ne[3] != 1) {
        return false;
    }
    if (a->nb[1] != cat->nb[1] || a->nb[2] != cat->nb[2]) {
        return false;
    }
    if ((const char *) a->data != (const char *) cat->data + (size_t) n_t * sizeof(float)) {
        return false;
    }
    if (b->ne[0] != (d_conv - 1) * d_inner || b->ne[1] != n_s || b->ne[2] != 1 || b->ne[3] != 1) {
        return false;
    }
    // the kernel indexes the weights as [d_conv, channel]
    if (conv->src[1]->nb[0] != sizeof(float) || conv->src[1]->nb[1] != (size_t) d_conv * sizeof(float)) {
        return false;
    }
    // a fused SiLU writes in place of the conv's own output, exactly as ggml_sycl_ssm_conv_Fused does
    ggml_tensor * silu = ggml_sycl_can_fuse(cgraph, conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY },
                                            { GGML_UNARY_OP_SILU })
                             ? cgraph->nodes[conv_idx + 1]
                             : nullptr;

    // Skipping the CONCAT means conv_input is never written, so every reference to it must
    // be inside this chain.
    for (int k = concat_idx + 1; k < cgraph->n_nodes; k++) {
        ggml_tensor * n        = cgraph->nodes[k];
        const bool    in_chain = n == conv || n == cpy || n == silu || n->view_src == cat;
        for (int q = 0; q < GGML_MAX_SRC; q++) {
            const ggml_tensor * sq = n->src[q];
            if (sq == nullptr || (sq != cat && sq->view_src != cat)) {
                continue;
            }
            if (!in_chain) {
                return false;
            }
        }
        if (n->view_src == cat && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
            n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE && n->op != GGML_OP_NONE) {
            return false;
        }
    }

    // Everything happens at the CONCAT, so both reads stay at their own consumption point
    // and neither needs clearance. Only the writes move, earlier, and each one's
    // destination must be unused over the span it is hoisted across.
    //
    // Deferring the reads to the conv instead is the obvious mirror of this and does not
    // work: measured on this graph, a GET_ROWS 7 nodes downstream is handed the
    // projection's own 40 KB by the allocator, which frees it the moment the concat -- its
    // last consumer -- is done with it. That is invisible at depth 0, where the layout
    // happens to leave it alone, and appears at every production depth.
    ggml_tensor * out = silu != nullptr ? silu : conv;
    if (region_touched_between(cgraph, concat_idx + 1, conv_idx, out, /*include_reads=*/true)) {
        return false;
    }
    // the CPY is excluded because it is the write being hoisted, not a competing one
    if (region_touched_between(cgraph, concat_idx + 1, cpy_idx, b, /*include_reads=*/true) ||
        region_touched_between(cgraph, cpy_idx + 1, conv_idx, b, /*include_reads=*/true)) {
        return false;
    }

    *out_conv = conv;
    *out_cpy  = cpy;
    *out_silu = silu;
    return true;
}

// The rs_replay conv chain of build_conv_state_replay, at every width. build_rs reads the states in
// place (since upstream #28841): the histories are a view of the ubatch's cache cells, so the chain
// starts at the window gather.
//   W = GET_ROWS(view(cache cells), win_cols), the windows; CAT = CONCAT(W, x, 1);
//   CPY(view(CAT) tail, cache); SSM_CONV(CONT(TRANSPOSE(CAT))) (+ SILU).
// One dispatch at CAT reads the cache cells and x directly and writes the conv output and the
// tail; W, CPY, CONT, SSM_CONV and SILU never launch. The cache read moves down from W to CAT
// and both writes move up to CAT; the three hazard scans below clear exactly those moves.
struct conv_replay_fold {
    ggml_sycl_conv_replay_args args    = {};
    const ggml_tensor *        anchor  = nullptr;  // CAT
    const ggml_tensor *        skip[4] = {};       // CPY, CONT, SSM_CONV, SILU
    int                        n_skip  = 0;
    int                        pending = 0;        // anchor + skips not reached yet
    uint64_t                   bytes   = 0;
};

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool find_conv_replay_fold(const ggml_cgraph * cgraph, int wi, conv_replay_fold * out) {
    if (!ggml_sycl_conv_replay_fold_enabled()) {
        return false;
    }
    constexpr int64_t NC = 3;  // d_conv 4
    const ggml_tensor * w    = cgraph->nodes[wi];
    const ggml_tensor * hist = w->src[0];
    const ggml_tensor * win  = w->src[1];
    // hist [C, n_hist, n_s]: a view of the cells, one cell per seq; win [3, n_s]: the window columns
    if (w->op != GGML_OP_GET_ROWS || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || hist == nullptr ||
        win == nullptr || hist->view_src == nullptr || hist->type != GGML_TYPE_F32 || hist->ne[3] != 1 ||
        hist->nb[0] != sizeof(float) || hist->nb[1] % sizeof(float) != 0 || hist->nb[2] % sizeof(float) != 0 ||
        win->type != GGML_TYPE_I32 || win->ne[0] != NC || win->ne[1] != hist->ne[2] || win->ne[2] != 1 ||
        win->ne[3] != 1 || win->nb[0] != sizeof(int32_t) || win->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    const ggml_tensor * cache = hist->view_src;
    const int64_t       C     = hist->ne[0];
    const int64_t       n_s   = hist->ne[2];
    if (n_s < 1 || n_s > GGML_SYCL_CONV_REPLAY_MAX_NS || w->ne[0] != C || w->ne[1] != NC || w->ne[2] != n_s ||
        w->ne[3] != 1) {
        return false;
    }
    const ptrdiff_t hoff = (const char *) hist->data - (const char *) cache->data;
    if (hoff < 0 || hoff + (n_s - 1) * (ptrdiff_t) hist->nb[2] + (hist->ne[1] - 1) * (ptrdiff_t) hist->nb[1] +
                        C * (ptrdiff_t) sizeof(float) > (ptrdiff_t) ggml_nbytes(cache)) {
        return false;
    }

    // Every reader of W, CAT and CONT, directly or through views, must be a chain node: their
    // buffers are never written. The window finds the chain; the use counts prove nothing outside
    // it reads them.
    enum { T_W, T_CAT, T_TAIL, T_TR, T_CONT };
    constexpr int       MAX_TRK = 16;
    const ggml_tensor * trk[MAX_TRK];
    int                 trk_idx[MAX_TRK];
    int                 trk_role[MAX_TRK];
    int                 trk_refs[MAX_TRK] = {};
    int                 n_trk             = 0;
    auto track = [&](const ggml_tensor * t, int idx, int role) {
        if (n_trk == MAX_TRK) {
            return false;
        }
        trk[n_trk]      = t;
        trk_idx[n_trk]  = idx;
        trk_role[n_trk] = role;
        n_trk++;
        return true;
    };
    auto find = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_trk; k++) {
            if (trk[k] == t) {
                return k;
            }
        }
        return -1;
    };
    track(w, wi, T_W);

    const ggml_tensor * cat  = nullptr;
    const ggml_tensor * tail = nullptr;
    const ggml_tensor * tr   = nullptr;
    const ggml_tensor * cpy  = nullptr;
    const ggml_tensor * cont = nullptr;
    const ggml_tensor * conv = nullptr;
    int cat_idx = -1, cpy_idx = -1, conv_idx = -1;

    // CAT can follow W after the whole subgraph of x, and the conv after the layer's other state gathers
    const int end = std::min(cgraph->n_nodes, wi + 256);
    for (int j = wi + 1; j < end && conv == nullptr; j++) {
        const ggml_tensor * n = cgraph->nodes[j];
        bool reads = false;
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const int t = n->src[k] != nullptr ? find(n->src[k]) : -1;
            if (t >= 0) {
                trk_refs[t]++;
                reads = true;
                if (k != 0) {
                    return false;  // every chain node reads the chain through src[0]
                }
            }
        }
        if (!reads) {
            continue;
        }
        const int pr = trk_role[find(n->src[0])];
        bool ok = false;
        if (pr == T_W) {
            if (n->op == GGML_OP_CONCAT && cat == nullptr) {
                cat     = n;
                cat_idx = j;
                ok      = track(n, j, T_CAT);
            }
        } else if (pr == T_CAT) {
            if (n->op == GGML_OP_VIEW && tail == nullptr) {
                tail = n;
                ok   = track(n, j, T_TAIL);
            } else if (n->op == GGML_OP_TRANSPOSE && tr == nullptr) {
                tr = n;
                ok = track(n, j, T_TR);
            }
        } else if (pr == T_TAIL) {
            if (n->op == GGML_OP_CPY && cpy == nullptr) {
                cpy     = n;
                cpy_idx = j;
                ok      = true;
            }
        } else if (pr == T_TR) {
            if (n->op == GGML_OP_CONT && cont == nullptr) {
                cont = n;
                ok   = track(n, j, T_CONT);
            }
        } else if (pr == T_CONT) {
            if (n->op == GGML_OP_SSM_CONV) {
                conv     = n;
                conv_idx = j;
                ok       = true;
            }
        }
        if (!ok) {
            return false;
        }
    }
    if (cat == nullptr || tail == nullptr || tr == nullptr || cpy == nullptr || cont == nullptr || conv == nullptr) {
        return false;
    }
    for (int t = 0; t < n_trk; t++) {
        if (ggml_node_get_use_count(cgraph, trk_idx[t]) != trk_refs[t]) {
            return false;
        }
    }

    const ggml_tensor * x   = cat->src[1];
    const int64_t       n_t = cat->ne[1] - NC;
    if (n_t < 1 || cat->type != GGML_TYPE_F32 || ((const int32_t *) cat->op_params)[0] != 1 || cat->ne[0] != C ||
        cat->ne[2] != n_s || cat->ne[3] != 1) {
        return false;
    }
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->ne[0] != C || x->ne[1] != n_t || x->ne[2] != n_s ||
        x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 ||
        x->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (tr->ne[0] != NC + n_t || tr->ne[1] != C || tr->ne[2] != n_s || cont->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * wt = conv->src[1];
    if (conv->type != GGML_TYPE_F32 || conv->ne[0] != C || conv->ne[1] != n_t || conv->ne[2] != n_s ||
        wt == nullptr || wt->type != GGML_TYPE_F32 || wt->ne[0] != NC + 1 || wt->ne[1] != C ||
        wt->nb[0] != sizeof(float) || wt->nb[1] != (NC + 1) * sizeof(float)) {
        return false;
    }
    const ggml_tensor * silu =
        ggml_sycl_can_fuse(cgraph, conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) ?
            cgraph->nodes[conv_idx + 1] :
            nullptr;
    const ggml_tensor * res = silu != nullptr ? silu : conv;
    if (res->type != GGML_TYPE_F32 || res->nb[0] != sizeof(float) || res->nb[1] % sizeof(float) != 0 ||
        res->nb[2] % sizeof(float) != 0) {
        return false;
    }
    const ptrdiff_t toff = (const char *) tail->data - (const char *) cat->data;
    if (tail->ne[0] != C || tail->ne[2] != n_s || tail->ne[3] != 1 || tail->nb[0] != cat->nb[0] ||
        tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] || toff < 0 || toff % cat->nb[1] != 0) {
        return false;
    }
    const int64_t       j0    = toff / cat->nb[1];
    const int64_t       n_dst = tail->ne[1];
    const ggml_tensor * dst   = cpy->src[1];
    if (n_dst < 1 || j0 + n_dst > NC + n_t || dst == nullptr || dst->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(dst, tail) || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
        dst->nb[2] % sizeof(float) != 0) {
        return false;
    }

    // The kernel reads and writes the cache in one launch. Per-channel ownership makes that safe
    // only if every read and write offset is a multiple of the channel count from one base.
    if (tensors_overlap(dst, cache)) {
        const ptrdiff_t m = C * sizeof(float);
        const ptrdiff_t d = (const char *) dst->data - (const char *) hist->data;
        if (d % m != 0 || (ptrdiff_t) hist->nb[1] % m != 0 || (ptrdiff_t) hist->nb[2] % m != 0 ||
            (ptrdiff_t) dst->nb[1] % m != 0 || (ptrdiff_t) dst->nb[2] % m != 0) {
            return false;
        }
    }
    if (tensors_overlap(res, cache) || tensors_overlap(res, x) || tensors_overlap(res, win) ||
        tensors_overlap(res, dst) || tensors_overlap(dst, x) || tensors_overlap(dst, win)) {
        return false;
    }

    // the cache read moves from W to CAT: nothing in between may write the cache; the two writes
    // move up to CAT: nothing in between may read or write their destinations
    const ggml_tensor * chain[] = { w, cat, cpy, cont, conv, silu };
    const int           n_chain = silu != nullptr ? 6 : 5;
    const int           res_idx = silu != nullptr ? conv_idx + 1 : conv_idx;
    if (region_touched_between(cgraph, wi + 1, cat_idx, cache, /*include_reads=*/false, chain, n_chain) ||
        region_touched_between(cgraph, cat_idx + 1, cpy_idx, dst, /*include_reads=*/true, chain, n_chain) ||
        region_touched_between(cgraph, cat_idx + 1, res_idx, res, /*include_reads=*/true, chain, n_chain)) {
        return false;
    }

    ggml_sycl_conv_replay_args & a = out->args;
    a.hist       = (const float *) hist->data;
    a.hist_s     = hist->nb[2] / sizeof(float);
    a.hist_col   = hist->nb[1] / sizeof(float);
    a.win        = (const int32_t *) win->data;
    a.win_stride = win->nb[1] / sizeof(int32_t);
    a.x          = (const float *) x->data;
    a.x_t        = x->nb[1] / sizeof(float);
    a.x_s        = x->nb[2] / sizeof(float);
    a.w          = (const float *) wt->data;
    a.out        = (float *) res->data;
    a.out_t      = res->nb[1] / sizeof(float);
    a.out_s      = res->nb[2] / sizeof(float);
    a.hd         = (float *) dst->data;
    a.hd_col     = dst->nb[1] / sizeof(float);
    a.hd_s       = dst->nb[2] / sizeof(float);
    a.channels   = (int) C;
    a.n_t        = (int) n_t;
    a.n_s        = (int) n_s;
    a.j0         = (int) j0;
    a.n_dst      = (int) n_dst;
    a.silu       = silu != nullptr;

    out->anchor = cat;
    out->n_skip = 0;
    for (const ggml_tensor * t : { cpy, cont, conv, silu }) {
        if (t != nullptr) {
            out->skip[out->n_skip++] = t;
        }
    }
    out->pending = out->n_skip + 1;
    out->bytes   = (uint64_t) n_s * C * sizeof(float) * (NC + 2 * n_t + n_dst) + (uint64_t) C * (NC + 1) * sizeof(float);
    return true;
}

// What one dispatch will cover when two independent mat-vecs share an activation.
struct mul_mat_pair_fusion {
    ggml_tensor * other         = nullptr;  // the paired mat-vec
    ggml_tensor * dsa_mul       = nullptr;  // final MUL of the decay chain
    ggml_tensor * bias          = nullptr;
    ggml_tensor * scale         = nullptr;
    int           chain_lo      = -1;       // graph range of the decay chain
    int           chain_hi      = -1;
    bool          anchor_is_dsa = false;
    bool          plain         = false;   // grouped two-destination dispatch, no epilogue
};

// Locates the second of a pair of independent mat-vecs sharing one activation. Anchored at
// whichever ggml ordered first; the other sits a few nodes downstream (the delta-net's beta
// and alpha projections are separated by a reshape and the sigmoid that folds into the
// GDN), so the scan is short and stops at the first MUL_MAT it meets.
//
// Exactly one of the two must be a decay-chain (DSA) mat-vec, and carrying that epilogue
// here is a correctness requirement rather than an extra: absorbing that mat-vec means its
// own dispatch never runs, so the fold it would have performed has to happen in this
// kernel. Pairing the raw mat-vecs alone would leave the three epilogue nodes to dispatch
// separately, trading the launch this saves for the one that fold already removed.
//
// Which side is which is NOT fixed -- ggml orders these by the consuming GDN's source list,
// not by construction order -- so both arrangements are accepted.
// ggml-alloc reuses freed slots, so executing `b`'s write at the anchor's earlier
// position is only safe if b's storage is disjoint from every byte the gap touches:
// a tensor freed inside the gap may donate its slot to b's dst (early write corrupts
// its remaining readers), and a tensor allocated inside the gap may receive b's slot
// (its write corrupts b's early result). Both directions reduce to a range-overlap
// scan over the gap nodes and their sources (view sources resolve to parent storage).
static bool pair_storage_disjoint(const ggml_cgraph * cgraph, int from, int to, const ggml_tensor * b) {
    const uintptr_t b_lo = (uintptr_t) b->data;
    const uintptr_t b_hi = b_lo + ggml_nbytes(b);
    for (int k = from; k < to; k++) {
        const ggml_tensor * n = cgraph->nodes[k];
        for (int s = -1; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * t = s < 0 ? n : n->src[s];
            if (t == nullptr || t->data == nullptr) {
                continue;
            }
            const uintptr_t lo = (uintptr_t) t->data;
            const uintptr_t hi = lo + ggml_nbytes(t);
            if (lo < b_hi && b_lo < hi) {
                return false;
            }
        }
    }
    return true;
}

static bool find_mul_mat_pair(const ggml_cgraph * cgraph, int idx, mul_mat_pair_fusion & out) {
    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }
    ggml_tensor * a  = cgraph->nodes[idx];
    const int     hi = std::min(idx + 12, cgraph->n_nodes);
    ggml_tensor * b  = nullptr;
    int           bi = -1;
    for (int j = idx + 1; j < hi; j++) {
        if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT) {
            b  = cgraph->nodes[j];
            bi = j;
            break;
        }
    }
    const std::initializer_list<enum ggml_op> chain = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD,
                                                        GGML_OP_UNARY, GGML_OP_MUL };
    // The epilogue-carrying (equal-shape, two-destination) kernel only exists for
    // Q4_K (should_fuse_mul_mat_pair's type gate). A softplus decay chain on any
    // other quant type must NOT claim the dsa route -- it would die at that gate
    // and forfeit the plain grouped pairing it can still have (qwen3.8's q8_0
    // ssm_alpha is exactly this: a softplus head the dsa path cannot dispatch).
    const auto dsa_capable = [](const ggml_tensor * t) {
        return t->src[0] != nullptr && t->src[0]->type == GGML_TYPE_Q4_K;
    };
    const bool a_dsa = dsa_capable(a) && idx + 4 < cgraph->n_nodes &&
                       ggml_sycl_can_fuse(cgraph, idx, chain, { GGML_UNARY_OP_SOFTPLUS });
    const bool b_dsa = b != nullptr && dsa_capable(b) && bi + 4 < cgraph->n_nodes &&
                       ggml_sycl_can_fuse(cgraph, bi, chain, { GGML_UNARY_OP_SOFTPLUS });
    if (a_dsa && b_dsa) {
        return false;
    }
    if (!a_dsa && (b == nullptr || !b_dsa)) {
        // a plain (or partnerless) anchor never carries an epilogue; a dsa anchor
        // without a dsa partner is left for the single-mat-vec DSA fold instead.
        // No decay chain at the anchor: try the grouped (unequal-shape) pair. The
        // partner is the FIRST mat-vec in a wider window that shares the activation
        // and passes geometry -- the first mat-vec outright is usually wrong here
        // (topological order interleaves unrelated projections: V sits between Q
        // and K, and the GDN gate lands ~30 nodes downstream, next to its consumer).
        static const int fuse_pair_grouped = ggml_sycl_get_env("GGML_SYCL_FUSE_PAIR_GROUPED", 1);
        if (!fuse_pair_grouped) {
            return false;
        }
        if (ggml_sycl_can_fuse(cgraph, idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
            return false;
        }
        const int ghi = std::min(idx + 64, cgraph->n_nodes);
        for (int j = idx + 1; j < ghi; j++) {
            ggml_tensor * cand = cgraph->nodes[j];
            if (cand->op != GGML_OP_MUL_MAT) {
                continue;
            }
            // a decay-chain head belongs to its own (epilogue-carrying) pairing --
            // but only when the dsa kernel can actually dispatch its type (Q4_K)
            if (dsa_capable(cand) && j + 4 < cgraph->n_nodes &&
                ggml_sycl_can_fuse(cgraph, j, chain, { GGML_UNARY_OP_SOFTPLUS })) {
                continue;
            }
            if (!ggml_sycl_should_fuse_mul_mat_pair_grouped(a, cand)) {
                continue;
            }
            if (region_touched_between(cgraph, idx + 1, j, cand, /*include_reads=*/true)) {
                return false;
            }
            if (region_touched_between(cgraph, idx + 1, j, a->src[1], /*include_reads=*/false)) {
                return false;
            }
            if (!pair_storage_disjoint(cgraph, idx + 1, j, cand)) {
                return false;
            }
            out.other = cand;
            out.plain = true;
            return true;
        }
        return false;
    }

    if (b == nullptr) {
        return false;
    }
    // Exactly one decay chain: the equal-shape two-destination kernel carries the
    // epilogue. Its geometry requirements are stricter than the grouped form's.
    if (!ggml_sycl_should_fuse_mul_mat_pair(a, b)) {
        return false;
    }

    const int     ci  = a_dsa ? idx : bi;
    ggml_tensor * mul = cgraph->nodes[ci + 4];

    // Everything this dispatch writes lands at the anchor's position, so nothing between
    // may read or write it. The folded nodes are excluded: they never execute.
    const int lo = a_dsa ? idx + 5 : idx + 1;
    if (region_touched_between(cgraph, lo, bi, mul, /*include_reads=*/true)) {
        return false;
    }
    if (a_dsa && region_touched_between(cgraph, lo, bi, b, /*include_reads=*/true)) {
        return false;
    }
    // the paired activation read moves to the anchor, so nothing may rewrite it in between
    if (region_touched_between(cgraph, lo, bi, a->src[1], /*include_reads=*/false)) {
        return false;
    }

    out.other         = b;
    out.dsa_mul       = mul;
    out.bias          = cgraph->nodes[ci + 2]->src[1];
    out.scale         = mul->src[1];
    out.chain_lo      = ci;
    out.chain_hi      = ci + 4;
    out.anchor_is_dsa = a_dsa;
    return true;
}

// Device-side per-op profiler, enabled with GGML_SYCL_PROF=1.
//
// A host-side timer around each op has to synchronise per node, which inflates the
// small ops disproportionately and mismeasures exactly what we want to know. Instead
// this submits a barrier after every submission into the in-order queue and reads the
// device timestamps once, after the graph has drained: consecutive barrier end-stamps
// bracket one op's real GPU execution. Nothing synchronises: a sampled graph's stamps are
// read a slice at a time by the flushes of the graphs after it (see pending()).
//
// Costs nothing when disabled - the queue is then built without the profiling property
// and every hook below is a predictable branch on a cached flag.
// What rms_norm_f32's q8_1 emission moved this graph. norm_q8_emit_target
// (norm.cpp) writes it through ggml_sycl_q8_emit_record; span_bytes reads it. File-scope
// because the profiler is a stateless per-graph local (`ggml_sycl_op_prof prof;`) with
// no context to reach, and threading one through mark()/span_bytes() would touch every
// call site for a measurement-only concern. Cleared at the top of each graph compute
// beside the other per-graph resets, so it can never outlive the graph it describes.
static std::unordered_map<const ggml_tensor *, uint64_t> q8_emit_bytes;

struct ggml_sycl_op_prof {
    static bool enabled() {
        static const bool on = [] {
            // Parse the VALUE, not its presence. This knob was the only one in the backend
    // that switched on for GGML_SYCL_PROF=0, which is the one way a user
    // reasonably tries to turn something OFF. Everything else here goes
    // through ggml_sycl_get_env.
    const bool e = ggml_sycl_get_env("GGML_SYCL_PROF", 0) != 0;
            if (e) {
                atexit(&ggml_sycl_op_prof::dump);
            }
            return e;
        }();
        return on;
    }

    struct entry {
        std::string name;
        uint64_t    bytes;
        sycl::event ev;       // valid only when dev_marked
        uint64_t    host_ns;  // always valid
        bool        dev_marked = false;
    };

    std::vector<entry> marks;
    sycl::queue *      q = nullptr;

    // The instrumented sub-marks are raised from deep inside op implementations that have no
    // handle on the graph-scoped profiler, so it publishes itself here for the duration of
    // one graph. Single-threaded by construction: graph_compute_impl owns the queue.
    static ggml_sycl_op_prof *& active() {
        static ggml_sycl_op_prof * a = nullptr;
        return a;
    }

    // A device mark that does not DRAIN the queue, and is a DEVICE timestamp.
    //
    // ext_oneapi_submit_barrier() empties the pipeline at every node, so the host's
    // per-node work is fully exposed and the device idles through it: on the B70, the
    // production binary, one slot, 200 generated tokens at a 32k context, 19.81 ms per
    // token with GGML_SYCL_PROF=1 against 15.26 with it off -- 23% of the decode step,
    // and the production unit sets the profiler, so the server pays it every request.
    //
    // A null kernel is an ordinary command: the queue keeps running, it completes after
    // the node's work, and its event carries a device timestamp. An empty command group
    // is not that -- it enqueues nothing, its event completes on the host, and every
    // span then reads as the host's submit interval. An instrumented graph costs 5.3 ms
    // a token -- 20.16 ms per token against 14.85 with nothing armed -- and the device
    // rows are device time again (GEMM/f16/17408x2048x5120 at 2661.51 us/call).
    // sycl_ext_oneapi_profiling_tag is NOT cheaper here: tags in place of these kernels made
    // every instrumented decode graph ~2x slower than null kernels did (EVERY=1, 32k, B70).
    sycl::event dev_mark() {
        return q->submit([&](sycl::handler & cgh) { cgh.single_task([=] {}); });
    }

    // Instrument one graph in N, because a mark is a null kernel per node: every graph
    // instrumented is 5.3 ms of a 20.16 ms decode token, and the production unit keeps
    // GGML_SYCL_PROF set. Whole graphs are sampled rather than nodes, so a sampled graph
    // is one complete pass and its per-op means stay the same means. N=1 instruments
    // every graph, which is what a measurement run wants.
    static uint64_t sample_every() {
        static const uint64_t v = [] {
            const int e = ggml_sycl_get_env("GGML_SYCL_PROF_EVERY", 16);
            return e > 1 ? (uint64_t) e : (uint64_t) 1;
        }();
        return v;
    }

    // The first N graphs are left out: a server's warm-up moves every weight once, seconds
    // that belong to no step.
    static uint64_t skip_first() {
        static const uint64_t v = (uint64_t) ggml_sycl_get_env("GGML_SYCL_PROF_SKIP", 0);
        return v;
    }

    // A graph skipped by the sampler returns before touching q, so every mark and sub-mark
    // inside it is the disabled path; its flush() only reads a slice of the last sampled graph's.
    static uint64_t & graphs_seen() { static uint64_t v = 0; return v; }
    static uint64_t & graphs_marked() { static uint64_t v = 0; return v; }

    void begin(sycl::queue * queue) {
        if (!enabled()) {
            return;
        }
        const uint64_t n = graphs_seen()++;
        if (n < skip_first() || (n - skip_first()) % sample_every() != 0) {
            return;
        }
        graphs_marked()++;
        q = queue;
        marks.clear();
        marks.push_back({ std::string(), 0, dev_mark(), host_now_ns(), true });
        active() = this;
    }

    // Close a span early under an explicit name. The enclosing node's own mark then covers
    // only what is left after this point, so a matmul's row becomes the GEMM tail rather
    // than the whole op -- intended, and the reason DEQUANT/CONVERT/GEMM sum to the op.
    // Takes a const char* and tests first, so a disabled mark is two branches and a load.
    // TWO CLOCKS. A HOST/* row measures host work, and a device mark is not
    // free: the null kernel costs 5.3 ms a token -- one mark per node, 544 of them.
    // Timing host work with a device mark does not measure the host; it measures the
    // mark. So every entry carries a host timestamp, and only the entries that close a
    // DEVICE span take a device mark.
    static uint64_t host_now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static bool is_host_span(const char * n) {
        return std::strncmp(n, "HOST/", 5) == 0;
    }

    static bool is_host_span(const std::string & n) {
        return n.rfind("HOST/", 0) == 0;
    }

    void mark_cheap(const char * name, uint64_t bytes) {
        if (!enabled() || q == nullptr) {
            return;
        }
        if (is_host_span(name)) {
            marks.push_back({ name, bytes, sycl::event(), host_now_ns(), false });
        } else {
            marks.push_back({ name, bytes, dev_mark(), host_now_ns(), true });
        }
    }

    // Bytes a mat-mul actually TOUCHES, as opposed to the size of the tensor it names.
    //
    // A row-limited mat-mul reads only that many rows of src0. The MTP draft head sets exactly such a
    // limit on the MTP draft head -- k = (n_vocab*3)/8, i.e. 37.5% of a 248320-row head
    // -- and the kernels honour it (ggml_sycl_mul_mat_vec_q, sycl_mul_mat_row_limit in
    // mmvq.cpp). Both byte-accounting paths here charged the WHOLE tensor regardless, so
    // every draft-head call was billed for 2.67x the bytes it moved.
    //
    // That is not cosmetic: it is why MUL_MAT/q6_K/5120x248320 reads an impossible
    // 1134.2 GB/s on 5.61% of the timeline. Solving for the draft/verify call mix puts
    // its true rate at ~500-509 GB/s, i.e. AT the weights-class wall, not an
    // opportunity -- so a reader who believed the 1134 figure was chasing a prize that
    // does not exist. The CLAMP is the one sycl_mul_mat_row_limit implements and this
    // reuses that same accessor rather than inventing a second one that could drift
    // from it. The tensor-split (row_low * split_ratio) term is NOT reproduced: the
    // profiler has no split_ratio to hand it, so a split mat-mul is still charged on
    // the un-split basis. Pre-existing gap, named rather than papered over.
    static uint64_t mat_mul_bytes(const ggml_tensor * node) {
        const ggml_tensor * w = node->src[0];
        // MUL_MAT_ID's src[0] is an EXPERT STACK: ne[1] rows per expert across
        // ne[2]*ne[3] experts, of which only the selected ones are read. Charging
        // row_size * ne[1] therefore UNDER-counts by ne[2]*ne[3] and silently
        // inflates the reported GB/s -- the opposite failure from the one this
        // function exists to fix, and worse, because it looks like a correction.
        // That is NOT the row limit leaking: ggml_mul_mat_get_row_limit returns 0 for
        // every op that is not GGML_OP_MUL_MAT, so `limit > 0` is already false here.
        // The ggml_row_size * rows term is what never consults ne[2]/ne[3], for any op.
        // No row limit is defined for that path, so fall back to the whole-tensor
        // size, which over-charges as it always did. Over-counting a row is visible;
        // under-counting one is not.
        if (node->op == GGML_OP_MUL_MAT_ID) {
            return ggml_nbytes(w);
        }
        const int32_t limit = ggml_mul_mat_get_row_limit(node);
        const int64_t rows = (limit > 0) ? std::min<int64_t>(limit, w->ne[1]) : w->ne[1];
        return ggml_row_size(w->type, w->ne[0]) * (uint64_t) rows;
    }

    // Bytes this node is expected to move. For a matmul in decode the weight dwarfs
    // everything else, so attributing src0 alone gives a directly comparable
    // "achieved streaming bandwidth" across quant types.
    static uint64_t node_bytes(const ggml_tensor * node) {
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0]) {
            return mat_mul_bytes(node);
        }
        // View-like nodes are never launched, so a fused span that steps over one must not
        // be charged its bytes -- doing so inflates that row's GB/s by the full aliased
        // tensor.
        if (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
            node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_NONE || ggml_is_empty(node)) {
            return 0;
        }
        uint64_t b = ggml_nbytes(node);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            // ggml_set_rows returns ggml_view_tensor(a) and then sets op = SET_ROWS, so the
            // node is op-shaped like a real kernel while src[2] IS the destination. The
            // view-op guard above cannot see that, so the destination is charged once as
            // the node and again as a source. Measured: SET_ROWS/1024x32768x1 reported
            // 15860 GB/s against a 599 GB/s read wall, because the whole 32768-row KV
            // destination was billed per call for a scatter that writes 34 B per row and
            // never reads a dst byte. A pointer check catches it and every other op that
            // aliases its own output, with no exception list to maintain.
            if (node->src[j] && node->src[j]->data != node->data) {
                b += ggml_nbytes(node->src[j]);
            }
        }
        return b;
    }

    static std::string node_key(const ggml_tensor * node) {
        std::string key = ggml_op_name(node->op);
        // A concat's cost depends entirely on which axis it joins -- a dim-0 join with a short
        // first dimension is a different kernel and a different access pattern from a dim-1
        // join of the same tensor -- so an aggregated CONCAT row cannot say which one to look
        // at. Carry the axis and the destination shape.
        if (node->op == GGML_OP_CONCAT) {
            char buf[64];
            snprintf(buf, sizeof(buf), "/dim%d/%ldx%ldx%ld", node->op_params[0],
                     (long) node->ne[0], (long) node->ne[1], (long) node->ne[2]);
            key += buf;
            return key;
        }
        // Flash attention splits the same way, and more violently. One FA row currently
        // aggregates a prefill call (n_q = 512) with every decode call (n_q = 1), and it
        // charges that shared row the summed bytes of all of them. The byte count is
        // therefore dominated by the handful of prefill calls while the time is dominated
        // by the hundreds of decode ones, which is the two-orders error that
        // README.md:1764 measured -- the reported GB/s for this row moved 2.7x between two
        // runs of the same binary. A rate built from mismatched populations is not a rate.
        //
        // The query width is node->ne[2], not node->ne[1]: ggml_flash_attn_ext builds the
        // node as {v->ne[0], q->ne[2], q->ne[1], q->ne[3]}, so ne[1] is the HEAD COUNT --
        // 24 on this model, the same for every call -- and ne[2] is the number of query
        // tokens. The width is the population marker: a small, stable set per graph
        // (1 for decode, the MTP verify width, the prefill width) and unlike n_kv it
        // does not grow with context. Keying on it splits the row so each has a coherent
        // byte-to-time population, which is what makes the row rankable at all.
        if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1]) {
            char buf[96];
            const ggml_tensor * k = node->src[1];
            snprintf(buf, sizeof(buf), "/kv%s/q%ld/k%ldx%ld",
                     ggml_type_name(k->type),
                     (long) node->ne[2], (long) k->ne[0], (long) k->ne[1]);
            key += buf;
            return key;
        }
        // matmul cost is dominated by the weight, so keep type and shape apart. Carry the
        // higher dimensions too: an expert stack is ne[0]xne[1]xne[2] and printing only the
        // first two makes the row appear to move ne[2] times its own weight, which reads as
        // a double-counting bug in the profiler rather than as the shape it is. It would
        // also merge a genuinely 2-D tensor with a stack that shares its first two dims.
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0]) {
            const ggml_tensor * w = node->src[0];
            char buf[96];
            if (w->ne[2] > 1 || w->ne[3] > 1) {
                snprintf(buf, sizeof(buf), "/%s/%ldx%ldx%ldx%ld", ggml_type_name(w->type),
                         (long) w->ne[0], (long) w->ne[1], (long) w->ne[2], (long) w->ne[3]);
            } else {
                snprintf(buf, sizeof(buf), "/%s/%ldx%ld", ggml_type_name(w->type),
                         (long) w->ne[0], (long) w->ne[1]);
            }
            // Same population marker the FLASH_ATTN_EXT branch above uses, for the same
            // reason. ne[1] on a matmul is the activation column count, and under
            // --spec-type draft-mtp one weight row is dispatched at ncols 1, 4, 5 and 10 -
            // so without this the row's us/call and GB/s are means over populations whose
            // per-column cost differs by more than the differences being ranked. Measured
            // on the deployed flags: iq4_xs at one column is 88% of the board's best, and at
            // five it is 54%, on the same weight and the same key.
            snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), "/n%ld", (long) node->ne[1]);
            key += buf;
        }
        return key;
    }

    // Bytes a fused span actually moves: its external inputs and its live outputs. An
    // intermediate is produced AND consumed inside the span, so it never reaches memory --
    // charging it twice (once as a dst, once as the next node's src) is what made
    // SSM_CONV+SILU report 368 GB/s while moving 183, i.e. "70% of the wall" for a kernel
    // that was at 35% and had a 2.19x sitting in it.
    static uint64_t span_bytes(const ggml_cgraph * cgraph, int i, int span) {
        const int end = (i + span < cgraph->n_nodes) ? i + span : cgraph->n_nodes;
        auto produced_in_span = [&](const ggml_tensor * t) {
            for (int j = i; j < end; j++) {
                if (cgraph->nodes[j] == t) return true;
            }
            return false;
        };
        auto uses_in_span = [&](const ggml_tensor * t, int from) {
            int n = 0;
            for (int j = from; j < end; j++) {
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    n += cgraph->nodes[j]->src[s] == t;
                }
            }
            return n;
        };
        // A span's head output is not automatically an intermediate. ADD+RMS_NORM+MUL
        // deliberately materialises the residual sum because a LATER block consumes it
        // (see ggml_sycl_op_rms_norm_fused_add), so it is both fed onward in registers and
        // written to DRAM. Dropping it would under-count that row by a whole tensor and
        // report 357 GB/s for a kernel doing 476 -- inventing a gap where there is none,
        // which is the same class of error this patch removes.
        // Counted, not searched for: a scan of the later nodes ran before this span's
        // device mark and was billed to it.
        auto written = [&](int j) {
            const int inside = uses_in_span(cgraph->nodes[j], j + 1);
            return inside == 0 || ggml_node_get_use_count(cgraph, j) > inside;
        };
        uint64_t bytes = 0;
        for (int j = i; j < end; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            // MUL_MAT keeps charging only its weight, so the GEMM rows stay the
            // weight-streaming intensity their shape suffix promises.
            if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && n->src[0]) {
                bytes += mat_mul_bytes(n);
                continue;
            }
            if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
                n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE ||
                n->op == GGML_OP_NONE || ggml_is_empty(n)) {
                continue;
            }
            if (written(j)) {
                bytes += ggml_nbytes(n);
            }
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (n->src[s] && !produced_in_span(n->src[s])) {
                    bytes += ggml_nbytes(n->src[s]);
                }
            }
            // Charge the q8_1 emission this node's span performed, if any. Keyed
            // on the node, because norm_q8_emit_target is handed the span's MUL and the
            // span walk visits it -- same pointer on both sides.
            const auto emit = q8_emit_bytes.find(n);
            if (emit != q8_emit_bytes.end()) {
                bytes += emit->second;
            }
        }
        return bytes;
    }

    void mark(const ggml_tensor * node, const ggml_cgraph * cgraph = nullptr, int i = 0, int span = 0) {
        if (!enabled() || q == nullptr) {
            return;
        }
        const uint64_t bytes = (cgraph && span > 0) ? span_bytes(cgraph, i, span) : node_bytes(node);
        // Name a span by what it fuses, not by how many nodes it covers. "+2" merged two
        // unrelated 3-node spans -- ADD+RMS_NORM+MUL and ADD+SILU+MUL -- into one row whose
        // rate is an average of two different kernels, which is unreadable either way.
        std::string key = node_key(node);
        if (cgraph && span > 1) {
            for (int j = i + 1; j < i + span && j < cgraph->n_nodes; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                key += "+";
                key += (n->op == GGML_OP_UNARY) ? ggml_unary_op_name(ggml_get_unary_op(n))
                                                : ggml_op_name(n->op);
            }
        }
        marks.push_back({ std::move(key), bytes, dev_mark(), host_now_ns(), true });
    }

    // A pair-fused dispatch computes TWO mat-vecs in the anchor node's span; the paired
    // node never dispatches and never gets a mark, so without this its weight bytes
    // vanish from the table and the anchor's GB/s reads ~40% low: the GDN qkvz
    // anchor (5120x10240, 36.0 MB) carries the gate pair (5120x6144, 21.6 MB) in its
    // window -- 57.7 MB in 108.9 us is 529 GB/s, exactly the standalone rate of the
    // same kernel. Credit the pair's weight on the anchor row and say so in the key.
    void mark_pair(const ggml_tensor * node, const ggml_tensor * other,
                   const ggml_cgraph * cgraph = nullptr, int i = 0, int span = 0) {
        if (!enabled() || q == nullptr) {
            return;
        }
        uint64_t bytes = (cgraph && span > 0) ? span_bytes(cgraph, i, span) : node_bytes(node);
        std::string key = node_key(node);
        if (cgraph && span > 1) {
            for (int j = i + 1; j < i + span && j < cgraph->n_nodes; j++) {
                const ggml_tensor * n = cgraph->nodes[j];
                key += "+";
                key += (n->op == GGML_OP_UNARY) ? ggml_unary_op_name(ggml_get_unary_op(n))
                                                : ggml_op_name(n->op);
            }
        }
        if (other != nullptr && other->src[0] != nullptr) {
            const ggml_tensor * w = other->src[0];
            bytes += ggml_nbytes(w);
            char buf[48];
            snprintf(buf, sizeof(buf), "+PAIR/%ldx%ld", (long) w->ne[0], (long) w->ne[1]);
            key += buf;
        }
        marks.push_back({ std::move(key), bytes, dev_mark(), host_now_ns(), true });
    }

    // Totals are accumulated across every graph and dumped once at exit.
    struct acc {
        uint64_t ns    = 0;
        uint64_t calls = 0;
        uint64_t bytes = 0;
        // A row's us/call is a mean, and a mean cannot tell 554 uniform gaps from four huge
        // ones plus 550 empty. That distinction decides whether HOST/gpu-idle+setup is
        // dispatch overhead (attack it with fusion) or a few blocking host copies (attack it
        // with an async readback), so keep enough shape to answer it.
        uint64_t max_ns    = 0;
        uint64_t big_ns    = 0;  // ns accumulated in marks >= BIG_MARK_NS
        uint64_t big_calls = 0;
    };

    static constexpr uint64_t BIG_MARK_NS = 100000;  // 100 us

    // Deliberately leaked. atexit(dump) is registered from enabled(), which runs before
    // this map is first constructed, so a function-local static would be destroyed
    // BEFORE the handler that reads it -- dump() would walk a dead map. Leaking keeps it
    // alive for the whole process; it is bounded by the number of distinct op keys.
    static std::map<std::string, acc> & totals() {
        static std::map<std::string, acc> * t = new std::map<std::string, acc>();
        return *t;
    }

    // A sampled graph's marks are read over the flushes of the graphs after it. Reading is
    // two UR queries per mark, milliseconds a graph, and after a q->wait() the device idled
    // through all of it: that readout was the whole PROF=1 cost (+2-4% per decode step,
    // interleaved A/B on the B70; the profiled queue and the null kernels measured as
    // nothing). At a later flush that graph is queued and still running, so the reads
    // overlap it -- if they fit: an MTP draft graph leaves well under the whole readout.
    // Leaked like totals(): dump() drains it at exit.
    struct readout {
        std::vector<entry> m;
        size_t             next      = 1;  // next mark to charge
        size_t             per_flush = 0;
        uint64_t           dev_prev  = 0;  // end stamp of the nearest device mark before next
    };
    static readout & pending() {
        static readout * r = new readout();
        return *r;
    }

    void flush() {
        if (!enabled()) {
            return;
        }
        if (q == nullptr) {
            read_pending(pending().per_flush);
            return;
        }
        read_pending(SIZE_MAX);
        if (marks.size() >= 2) {
            auto & r = pending();
            r.m.swap(marks);
            // done by the time the sampler picks the next graph
            r.per_flush = r.m.size() / std::max<uint64_t>(sample_every() - 1, 1) + 1;
        }
        marks.clear();
        active() = nullptr;
    }

    static void read_pending(size_t budget) {
        auto & r = pending();
        auto & m = r.m;
        if (m.empty()) {
            return;
        }
        if (r.next == 1) {
            // In-order queue: once the last device mark is complete, every earlier one is.
            for (size_t k = m.size(); k-- > 0;) {
                if (m[k].dev_marked) {
                    m[k].ev.wait();
                    break;
                }
            }
            r.dev_prev = m[0].ev.get_profiling_info<sycl::info::event_profiling::command_end>();
        }
        auto & t = totals();
        const size_t end = m.size() - r.next > budget ? r.next + budget : m.size();
        for (size_t i = r.next; i < end; i++) {
            // A HOST/* span is host work, priced on the host clock, and costs a
            // clock read instead of a device mark. A device span is priced on the
            // device timeline against the nearest preceding DEVICE mark, because the host
            // marks in between deliberately carry no device mark of their own.
            const bool     host_span = is_host_span(m[i].name);
            const uint64_t hcur      = m[i].host_ns;
            const uint64_t hprev     = m[i - 1].host_ns;
            const uint64_t prev      = r.dev_prev;
            const uint64_t cur       = m[i].dev_marked
                ? m[i].ev.get_profiling_info<sycl::info::event_profiling::command_end>()
                : 0;
            if (m[i].dev_marked) {
                r.dev_prev = cur;
            }
            // This is a device-TIMELINE span, not a kernel duration: end-to-end between two
            // device marks. It is deliberate -- the grand total then equals the device
            // timeline, which measures decode as ~100% device-busy (36.46 ms
            // of span/token against a 35.10 ms/token unprofiled wall). Two consequences that
            // a reader WILL otherwise get wrong, both paid for once already:
            //   1. A row's us/call is exec + whatever device idle sits between the pre-node
            //      barrier completing and this op's kernel starting, i.e. non-overlapped
            //      dispatch. mark_gap() brackets the host gap into HOST/pre-node, so the
            //      residue here is small for most ops -- but it is NOT zero, and it is not
            //      uniform across rows.
            //   2. The GB/s column is therefore a timeline rate, NOT a kernel rate, and it
            //      is not bounded by DRAM: MUL_MAT/q5_K/5120x17408 reads 61.3 MB in 72.39 us
            //      = 846 GB/s against this device's measured 599 GB/s read wall, because a
            //      24 MiB L2 can serve a third of that tensor. Any row above ~599 is
            //      reporting cache hits, and any row far below may be reporting dispatch.
            // Use max_us and %in_big to tell a uniform kernel from a stalled one before
            // concluding anything about a row: a tight distribution is a kernel result, a
            // bimodal one is not.
            const uint64_t d = host_span
                ? (hcur > hprev ? hcur - hprev : 0)
                : (cur > prev ? cur - prev : 0);
            auto & slot = t[m[i].name];
            slot.ns    += d;
            slot.calls += 1;
            slot.bytes += m[i].bytes;
            if (d > slot.max_ns) {
                slot.max_ns = d;
            }
            // %in_big is a DEVICE-timeline statistic: BIG_MARK_NS is a threshold on the
            // device clock, and a HOST/* row is timed on the host clock. Comparing a host
            // duration against a device threshold is a category error, and it is worse
            // than useless here: the printer divides big_ns by ns, so a HOST row would
            // print 0.0% in a column that looks like a measurement. "Big" is undefined on a host row;
            // it reads 0.0% BY CONSTRUCTION, not by accident, and the advice to read
            // %in_big applies to device rows only.
            if (d >= BIG_MARK_NS && !host_span) {
                slot.big_ns    += d;
                slot.big_calls += 1;
            }
        }
        r.next = end;
        if (end == m.size()) {
            m.clear();
            r.next = 1;
        }
    }

    static void dump() {
        read_pending(SIZE_MAX);
        auto & t = totals();
        if (t.empty()) {
            return;
        }
        uint64_t grand = 0, grand_bytes = 0;
        for (const auto & kv : t) {
            grand       += kv.second.ns;
            grand_bytes += kv.second.bytes;
        }
        std::vector<std::pair<std::string, acc>> v(t.begin(), t.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) {
            return a.second.ns > b.second.ns;
        });
        fprintf(stderr, "\n=== SYCL device-time profile (total %.2f ms, %.2f GB over %llu of %llu graphs) ===\n",
                grand / 1e6, grand_bytes / 1e9,
                (unsigned long long) graphs_marked(), (unsigned long long) graphs_seen());
        fprintf(stderr, "%-30s %11s %9s %10s %8s %10s %10s %8s %7s\n", "op", "gpu_ms", "calls",
                "us/call", "share", "GB/s", "max_us", ">=100us", "%in_big");
        for (const auto & kv : v) {
            const double ms = kv.second.ns / 1e6;
            fprintf(stderr, "%-30s %11.3f %9llu %10.2f %7.2f%% %10.1f %10.1f %8llu %6.1f%%\n",
                    kv.first.c_str(), ms,
                    (unsigned long long) kv.second.calls,
                    kv.second.ns / 1e3 / (double) kv.second.calls,
                    grand ? 100.0 * kv.second.ns / grand : 0.0,
                    kv.second.ns ? kv.second.bytes / (double) kv.second.ns : 0.0,
                    kv.second.max_ns / 1e3,
                    (unsigned long long) kv.second.big_calls,
                    kv.second.ns ? 100.0 * kv.second.big_ns / kv.second.ns : 0.0);
        }
        // The profiler's own per-op cost is the floor under every row: two device markers
        // per op, and the cheapest op measures those markers rather than a kernel. Measured
        // at the decode shape (512-token prompt, 512 decode steps): ~30 us per op, which is
        // why rows that report 5-12 us/call (RMS_NORM+MUL 12.24, GET_ROWS 11.47, UNARY+MUL
        // ~6.2) are reporting the markers, not the kernel -- and why the MUL_MAT rows are
        // at the read wall rather than at 92% of it. Compare a row's us/call against this
        // floor before reading it as kernel time.
        {
            double floor_us = 0.0;
            for (const auto & kv : v) {
                if (kv.second.calls == 0) {
                    continue;
                }
                const double us = kv.second.ns / 1e3 / (double) kv.second.calls;
                if (floor_us == 0.0 || us < floor_us) {
                    floor_us = us;
                }
            }
            fprintf(stderr, "profiler floor: %.2f us/op (the smallest row mean; a row at this "
                            "level is measuring the markers, not a kernel)\n", floor_us);
        }
        fflush(stderr);
    }
};
// Defined BELOW `struct ggml_sycl_op_prof` so the writer can consult it:
// otherwise every rms_norm_f32 q8_1 emission, in every build, pays an
// `unordered_map` insert -- a pointer hash and a heap node -- to fill a ledger
// that `span_bytes` only reads when the profiler is on. Defining it here lets producer and reader share ONE gate:
// a sampled graph in flight, the only time span_bytes reads the ledger.
void ggml_sycl_q8_emit_record(const ggml_tensor * out, uint64_t bytes) {
    if (LIKELY(ggml_sycl_op_prof::active() == nullptr)) {
        return;
    }
    q8_emit_bytes[out] = bytes;
}


bool ggml_sycl_prof_active() {
    return ggml_sycl_op_prof::active() != nullptr;
}

void ggml_sycl_prof_mark_sub(const char * name, uint64_t bytes) {
    if (ggml_sycl_op_prof * a = ggml_sycl_op_prof::active()) {
        a->mark_cheap(name, bytes);
    }
}

// Close the span BEFORE a sub-marked submit. A mark's duration is
// marks[i].end - marks[i-1].end, so on an in-order queue a sub-mark bills every
// microsecond since the previous mark -- including GPU idle while the host was
// still setting the call up. For a sub-mark whose kernel is large that bias is
// noise; for one whose real work is sub-microsecond it is the entire row.
void ggml_sycl_prof_mark_gap(const ggml_tensor * weight) {
    GGML_UNUSED(weight);
    if (ggml_sycl_op_prof * a = ggml_sycl_op_prof::active()) {
        a->mark_cheap("HOST/gpu-idle+setup", 0);
    }
}

static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {
    ggml_sycl_set_main_device(sycl_ctx->device);
    // A tensor's bytes can be written between graphs (ggml_backend_tensor_set), and buffer
    // addresses are reused across graphs, so nothing survives the boundary.
    sycl_ctx->src1_f16_reset();
    sycl_ctx->src1_q8_reset();
    ggml_sycl_elided_f32_reset();
    sycl_ctx->cur_graph = cgraph;
    conv_prefill_fold prefill_fold;
    bool              prefill_fold_live = false;
    // graph indices already covered by a folded mat-vec pair above: the decay chain
    // [lo, hi], plus the single paired node when the anchor was the chain itself
    int           pair_skip_lo   = -1;
    int           pair_skip_hi   = -1;
    // Up to 4 pending pair-absorbed nodes: a grouped pair's partner can sit ~30
    // nodes downstream, and a DSA pair may fire inside that gap -- one slot would
    // silently drop the earlier skip and double-dispatch the partner.
    ggml_tensor * pair_skip_node[4] = {};
    ggml_sycl_conv_window_match conv_window;
    ggml_sycl_op_prof prof;
    prof.begin(sycl_ctx->stream());
    if (ggml_sycl_fusion_census_enabled()) {
        std::fill(std::begin(g_ggml_sycl_fusion_fires), std::end(g_ggml_sycl_fusion_fires), 0);
    }

    // KV reorder registration must precede every dispatch: the first graph that writes a
    // q8_0 cache also reads it through FLASH_ATTN_EXT, and the writer consults the
    // registry to pick the row layout.
    // Each census is closed by its own mark. flush() charges marks[i].end -
    // marks[i-1].end, so the span that ENDS at a mark is labelled with that mark's
    // name -- which is what makes the work between begin() and the first node mark
    // attributable at all. Without these two, that whole span arrives in the first
    // HOST/pre-node row of the graph, amortised over one node out of 544.
    ggml_sycl_kv_reorder_scan_graph(*sycl_ctx, cgraph);
    prof.mark_cheap("HOST/kv-reorder-census", 0);
    ggml_sycl_elide_f32_census(*sycl_ctx, cgraph);
    prof.mark_cheap("HOST/elide-f32-census", 0);
    // The emission ledger describes the graph about to run, not the last one.
    // Tensors are reused across graphs, so a stale entry would be charged to whatever
    // node happened to sit at that address in this graph.
    q8_emit_bytes.clear();
    // Stamp AFTER both, so the next graph can tell whether they actually ran.
    sycl_ctx->census_graph = cgraph;

    // same, for the causal-conv state's gather and the CONCAT that consumes it
    ggml_tensor * concat_fold_gather = nullptr;
    ggml_tensor * concat_gather_node = nullptr;
    // set when a CPY was skipped because the ssm_conv below it writes the state itself;
    // ssm_wb_conv is that ssm_conv, ssm_wb_cpy the copy it absorbs
    ggml_tensor * ssm_wb_conv = nullptr;
    ggml_tensor * ssm_wb_cpy  = nullptr;
    // set when the whole conv chain collapses into the CONCAT: that one dispatch gathers,
    // convolves and writes both the output and the next state, so the CPY, the ssm_conv
    // and any SiLU fused onto it are all skipped below
    ggml_tensor * collapse_conv = nullptr;
    ggml_tensor * collapse_cpy  = nullptr;
    ggml_tensor * collapse_silu = nullptr;
    // the rs_replay conv chain registered at its gather: dispatched at the CONCAT, the rest skipped
    conv_replay_fold replay;
    bool             replay_live = false;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        sycl_ctx->cur_node = i;
        // an elided f32 store must be retired by its LAST consumer; anything later means
        // a consumer did not take the mirror path, and the unwritten bytes are live
        if (UNLIKELY(sycl_ctx->elide_f32.remaining > 0 && i > sycl_ctx->elide_f32.last)) {
            GGML_ABORT("ggml-sycl: f32 store elided at node %d still has %d consumer(s) "
                       "outstanding at node %d (its last consumer is node %d); "
                       "set GGML_SYCL_ELIDE_F32=0", sycl_ctx->elide_f32.node,
                       sycl_ctx->elide_f32.remaining, i, sycl_ctx->elide_f32.last);
        }
        if (replay_live) {
            if (node == replay.anchor) {
                prof.mark_cheap("HOST/pre-node", 0);
                ggml_sycl_ssm_conv_replay(*sycl_ctx, replay.args);
                prof.mark_cheap(replay.args.n_t > GGML_SYCL_CONV_REPLAY_MAX_T ? "SSM_CONV/replay-fold-prefill" :
                                                                                 "SSM_CONV/replay-fold",
                                replay.bytes);
                replay.anchor = nullptr;
                replay_live   = --replay.pending > 0;
                continue;
            }
            const ggml_tensor ** sk = std::find(replay.skip, replay.skip + replay.n_skip, node);
            if (sk != replay.skip + replay.n_skip) {
                *sk         = nullptr;
                replay_live = --replay.pending > 0;
                continue;
            }
        }
        // the collapsed conv at the CONCAT above already did all three of these
        if (node == collapse_cpy) {
            collapse_cpy = nullptr;
            continue;
        }
        if (node == collapse_conv) {
            collapse_conv = nullptr;
            continue;
        }
        if (prefill_fold_live) {
            bool absorbed = false;
            for (int k = 0; k < prefill_fold.n_skip; k++) {
                if (node == prefill_fold.skip[k]) {
                    prefill_fold.skip[k] = nullptr;
                    absorbed = true;
                    break;
                }
            }
            if (absorbed) {
                continue;
            }
        }
        if (node == collapse_silu) {
            collapse_silu = nullptr;
            continue;
        }
        if (i >= pair_skip_lo && i <= pair_skip_hi) {
            // No dispatch: the folded pair above already produced these.
            if (i == pair_skip_hi) {
                pair_skip_lo = -1;
                pair_skip_hi = -1;
            }
            continue;
        }
        {
            bool pair_skipped = false;
            for (auto & sk : pair_skip_node) {
                if (sk == node) {
                    sk           = nullptr;
                    pair_skipped = true;
                    break;
                }
            }
            if (pair_skipped) {
                continue;
            }
        }
        if (ggml_sycl_is_view_or_noop(node)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // Close the span before this node dispatches anything. A mark's duration is
        // marks[i].end - marks[i-1].end, and prof.mark(node) is raised *after*
        // ggml_sycl_compute_forward, so without this every node's row silently absorbs
        // the host gap that preceded it. That is not uniform: an op that happens to
        // raise a sub-mark (a mat-vec quantizing its src1) already has the gap
        // intercepted, and an op following a long kernel has no gap because the host
        // ran ahead during it -- so the same kernel measures fast or slow depending on
        // what ran before it. `ffn_up` (after the 98 us `ffn_gate`) fitted the
        // cost model to -2.4 us while `attn_gate` (after a ~6 us conv) sat +15.0 us
        // above it, which reads as a 38% kernel defect and is not one.
        prof.mark_cheap("HOST/pre-node", 0);

        // Run the window and cache updates at the convolution. A concat whose gather was
        // folded reads the cache row itself; the window kernel would read the unwritten gather.
        if (conv_window.concat == nullptr && node->op == GGML_OP_CONCAT && node != concat_fold_gather &&
            ggml_sycl_match_conv_window(cgraph, i, conv_window)) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_WINDOW);
            continue;
        }
        if (conv_window.concat != nullptr) {
            if (std::find(conv_window.cont, conv_window.cont + conv_window.n_slots, node) != conv_window.cont + conv_window.n_slots ||
                std::find(conv_window.cpy, conv_window.cpy + conv_window.n_slots, node) != conv_window.cpy + conv_window.n_slots) {
                continue;
            }
            if (node == conv_window.conv) {
                ggml_sycl_ssm_conv_window(*sycl_ctx, conv_window);
                prof.mark(node);
                i           = conv_window.last_idx;
                conv_window = {};
                continue;
            }
        }

        const int nodes_to_skip = ggml_sycl_fuse(*sycl_ctx, cgraph, i);
        prof.mark_cheap("HOST/fuse-scan", 0);
        if (nodes_to_skip != 0) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_TOPK_MOE);
            prof.mark(node, cgraph, i, nodes_to_skip + 1);
            i += nodes_to_skip;
            continue;
        }
#ifndef NDEBUG
        assert(node->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                assert(node->src[j]->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
            }
        }
#endif
        if (node->op == GGML_OP_GET_ROWS && g_ggml_sycl_enable_fusion) {
            if (!replay_live && find_conv_replay_fold(cgraph, i, &replay)) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_REPLAY_FOLD);
                replay_live = true;
                continue;  // no dispatch: the CONCAT reads the cache cells itself
            }
            ggml_tensor * cat_st = find_conv_state_gather(prof, cgraph, i);
            if (ggml_tensor * cat = cat_st) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_GATHER);
                concat_fold_gather = cat;
                concat_gather_node = node;
                continue;  // no dispatch: the CONCAT reads the cache row directly
            }
        }
        if (node->op == GGML_OP_CONCAT && node == concat_fold_gather) {
            // The gather was skipped, so this concat MUST be told where the row is --
            // otherwise it reads a buffer nothing wrote, and the failure is silent wrong
            // state rather than a crash.
            ggml_tensor * gth  = concat_gather_node;
            concat_fold_gather = nullptr;
            concat_gather_node = nullptr;
            ggml_tensor * cconv = nullptr;
            ggml_tensor * ccpy  = nullptr;
            ggml_tensor * csilu = nullptr;
            if (find_conv_collapse(cgraph, i, gth, &cconv, &ccpy, &csilu)) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_COLLAPSE);
                ggml_sycl_ssm_conv_collapsed(*sycl_ctx, cconv, csilu, gth, node, ccpy);
                collapse_cpy  = ccpy;
                collapse_conv = cconv;
                collapse_silu = csilu;
                prof.mark(node);
                continue;
            }
            {
                scope_op_debug_print scope_dbg_print("CONCAT", node, /*num_src=*/2, " : fused with GET_ROWS");
                ggml_sycl_op_concat(*sycl_ctx, node, gth);
            }
            prof.mark(node);
            continue;
        }
        if (node->op == GGML_OP_CONCAT && g_ggml_sycl_enable_fusion) {
            conv_prefill_fold f;
            if (find_conv_prefill_fold(cgraph, i, &f)) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_PREFILL_FOLD);
                ggml_sycl_ssm_conv_prefill_fold(*sycl_ctx, node, f.conv, f.silu,
                                                f.wb_base, f.wb_stride, f.wb_s2, f.wb_count);
                if (prefill_fold_live) {
                    for (int k = 0; k < prefill_fold.n_skip; k++) {
                        GGML_ASSERT(prefill_fold.skip[k] == nullptr &&
                                    "prefill conv fold: previous fold's CPY was never absorbed");
                    }
                }
                collapse_conv     = f.conv;
                collapse_silu     = f.silu;
                prefill_fold      = f;
                prefill_fold_live = true;
                prof.mark(node);
                continue;
            }
        }
        // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
        if (node->op == GGML_OP_GATED_DELTA_NET && g_ggml_sycl_enable_fusion) {
            ggml_sycl_gated_delta_net_fused_cache fused_state_cpy;
            const int gdn_nodes_to_skip = ggml_sycl_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
            if (gdn_nodes_to_skip > 0) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_GDN_CACHE);
                ggml_sycl_op_gated_delta_net_fused_cache(*sycl_ctx, node, fused_state_cpy);
                prof.mark(node);
                i += gdn_nodes_to_skip;
                continue;
            }
        }
        // The tensor-parallel allreduce epilogue shape - T_ar = local + peer is followed by
        // {ADD(residual), RMS_NORM, MUL(weight)}; normalize AFTER the residual add. The existing
        // rms_norm+mul(+add) fusion below normalizes first and cannot match this order.
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_ADD_RMS_NORM_MUL);
            ggml_sycl_op_add_rms_norm_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_ROPE &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_ROPE_SET_ROWS);
            ggml_sycl_rope_fused(*sycl_ctx, node, cgraph->nodes[i + 2]);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_RMS_NORM_MUL_ADD);
            ggml_sycl_op_rms_norm_fused_add(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }
        // Mixed-type (gate-mm, up-mm, SWIGLU) triple: the equal-type triple is folded
        // whole by the GLU hook below, but this model quantizes gate=q4_K and up=q5_K,
        // which no shared-offset kernel serves. Instead, anchor at the SECOND mat-vec
        // (the first already dispatched normally on the in-order queue): its store
        // reads the sibling's row from DRAM and writes silu(gate)*up straight into the
        // GLU output, and the standalone SWIGLU kernel never dispatches. Writing the
        // GLU dst one node early is alias-safe: the only tensor whose last consumer is
        // this node is the shared activation, and its final read (the q8_1 quantize)
        // is ordered before this kernel on the same queue. Must precede the pair hook
        // or a grouped pair could claim this mat-vec first. GGML_SYCL_FUSE_GLU_EPI=0
        // disables.
        static const int fuse_glu_epi = ggml_sycl_get_env("GGML_SYCL_FUSE_GLU_EPI", 1);
        if (fuse_glu_epi && node->op == GGML_OP_MUL_MAT && i >= 1 && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_GLU &&
            ggml_get_glu_op(cgraph->nodes[i + 1]) == GGML_GLU_OP_SWIGLU) {
            ggml_tensor * glu   = cgraph->nodes[i + 1];
            ggml_tensor * first = cgraph->nodes[i - 1];
            const bool    pattern_ok =
                first->op == GGML_OP_MUL_MAT && glu->src[0] != nullptr && glu->src[1] != nullptr &&
                ((glu->src[0] == first && glu->src[1] == node) ||
                 (glu->src[0] == node && glu->src[1] == first)) &&
                node->src[0] != nullptr && node->src[1] != nullptr &&
                node->src[1]->ne[1] >= 1 && node->src[1]->ne[1] <= 8 &&
                node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                (node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K) &&
                node->src[0]->ne[0] % QK_K == 0 && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                node->type == GGML_TYPE_F32 && first->type == GGML_TYPE_F32 &&
                glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_is_contiguous(first) &&
                ggml_is_contiguous(node) &&
                glu->ne[0] == node->ne[0] && first->ne[0] == node->ne[0] &&
                glu->ne[1] == node->ne[1] && first->ne[1] == node->ne[1] &&
                ggml_sycl_tensor_is_reordered(node->src[0]) &&
                ggml_sycl_info().device_count == 1;
            // Where the XMX mat-vec takes this width, the anchor runs it unfused and the standalone SWIGLU
            // (which emits ffn_down's q8_1 copy) follows. FFN_CHAIN q4_K/q5_K/q5_K, us per layer, epilogue
            // -> unfused: n2 315.1 -> 312.9, n5 348.5 -> 333.4, n8 392.3 -> 343.1.
            const int64_t ncols      = node->src[1]->ne[1];
            const bool    xmx_anchor = ncols >= 2 && ggml_sycl_xmx_enabled(sycl_ctx->device) &&
                                    ggml_sycl_xmx_supports_type(node->src[0]->type) &&
                                    ncols >= ggml_sycl_xmx_min_cols(node->src[0]->type) &&
                                    ncols <= g_ggml_sycl_xmx_max_cols;
            if (pattern_ok && !xmx_anchor) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_GLU_EPI);
                sycl_ctx->mmvq_glu_epi_out          = glu;
                sycl_ctx->mmvq_glu_epi_other        = first;
                sycl_ctx->mmvq_glu_epi_anchor_is_up = glu->src[1] == node;
                ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(*sycl_ctx, node->src[0], node->src[1], node,
                                                                    ggml_sycl_op_mul_mat_vec_q);
                sycl_ctx->mmvq_glu_epi_out          = nullptr;
                sycl_ctx->mmvq_glu_epi_other        = nullptr;
                sycl_ctx->mmvq_glu_epi_anchor_is_up = false;
                prof.mark(node, cgraph, i, 2);
                i += 1;
                continue;
            }
        }

        // Two independent mat-vecs over one activation, folded into a single
        // two-destination dispatch. At this size both are ~99% launch overhead -- the
        // delta-net beta/alpha projections each move 138 KB in ~8.4 us, i.e. 16 GB/s
        // against a measured 598.9 GB/s wall -- so reading the second weight costs far
        // less than the launch it removes. Must precede the DSA hook below, which would
        // otherwise claim the decay-chain half on its own. GGML_SYCL_FUSE_PAIR=0 disables.
        static const int fuse_pair = ggml_sycl_get_env("GGML_SYCL_FUSE_PAIR", 1);
        if (fuse_pair && node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr &&
            node->src[1] != nullptr && node->src[1]->ne[1] == 1 &&
            (node->src[0]->type == GGML_TYPE_Q4_K || node->src[0]->type == GGML_TYPE_Q5_K) &&
            ggml_sycl_tensor_is_reordered(node->src[0])) {
            mul_mat_pair_fusion pf;
            if (find_mul_mat_pair(cgraph, i, pf)) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_MUL_MAT_PAIR);
                sycl_ctx->mmvq_pair_other         = pf.other;
                sycl_ctx->mmvq_pair_anchor_is_dsa = pf.anchor_is_dsa;
                sycl_ctx->mmvq_dsa_out            = pf.dsa_mul;
                sycl_ctx->mmvq_dsa_bias           = pf.bias;
                sycl_ctx->mmvq_dsa_scale          = pf.scale;
                ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(*sycl_ctx, node->src[0], node->src[1], node,
                                                                    ggml_sycl_op_mul_mat_vec_q);
                sycl_ctx->mmvq_pair_other         = nullptr;
                sycl_ctx->mmvq_pair_anchor_is_dsa = false;
                sycl_ctx->mmvq_dsa_out            = nullptr;
                sycl_ctx->mmvq_dsa_bias           = nullptr;
                sycl_ctx->mmvq_dsa_scale          = nullptr;
                const auto pair_skip_add = [&](ggml_tensor * t) {
                    for (auto & sk : pair_skip_node) {
                        if (sk == nullptr) {
                            sk = t;
                            return;
                        }
                    }
                    GGML_ABORT("pair skip slots exhausted");
                };
                if (pf.anchor_is_dsa) {
                    // the chain starts at this node; step over its four followers and skip
                    // the paired mat-vec wherever it lands
                    prof.mark_pair(node, pf.other, cgraph, i, 5);
                    i += 4;
                    pair_skip_add(pf.other);
                } else if (pf.plain) {
                    // grouped two-destination dispatch: only the paired mat-vec is folded
                    prof.mark_pair(node, pf.other);
                    pair_skip_add(pf.other);
                } else {
                    prof.mark_pair(node, pf.other);
                    pair_skip_lo = pf.chain_lo;
                    pair_skip_hi = pf.chain_hi;
                }
                continue;
            }
        }

        // GDN decay chain: fold +ssm_dt, softplus and *ssm_a into the mat-vec store.
        // Only the reordered Q4_K ncols==1 kernel implements the epilogue, so the
        // capability is checked HERE: if the mmvq switch fell through to any other
        // kernel the three skipped nodes would simply never run, which is a wrong
        // answer rather than a slow one.
        static const int fuse_dsa = ggml_sycl_get_env("GGML_SYCL_FUSE_DSA", 1);
        if (fuse_dsa && node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr &&
            node->src[1] != nullptr && node->src[1]->ne[1] == 1 &&
            node->src[0]->type == GGML_TYPE_Q4_K &&
            ggml_sycl_tensor_is_reordered(node->src[0]) &&
            ggml_sycl_can_fuse(cgraph, i,
                               { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL },
                               { GGML_UNARY_OP_SOFTPLUS })) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_MUL_MAT_DSA);
            ggml_tensor * mul        = cgraph->nodes[i + 4];
            sycl_ctx->mmvq_dsa_out   = mul;
            sycl_ctx->mmvq_dsa_bias  = cgraph->nodes[i + 2]->src[1];
            sycl_ctx->mmvq_dsa_scale = mul->src[1];
            ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(*sycl_ctx, node->src[0], node->src[1], node,
                                                                ggml_sycl_op_mul_mat_vec_q);
            sycl_ctx->mmvq_dsa_out   = nullptr;
            sycl_ctx->mmvq_dsa_bias  = nullptr;
            sycl_ctx->mmvq_dsa_scale = nullptr;
            prof.mark(node, cgraph, i, 5);
            i += 4;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_RMS_NORM_MUL);
            ggml_sycl_op_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            prof.mark(node, cgraph, i, 2);
            i++;
            continue;
        }
        // qwen35 GDN q/k norms are emitted as rms_norm + scalar scale (qwen35.cpp
        // build_gdn_l2_norm), so this -- not an L2_NORM batching hook -- is what serves
        // them.
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_RMS_NORM_SCALE);
            ggml_sycl_op_rms_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            prof.mark(node, cgraph, i, 2);
            i++;
            continue;
        }
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_ADD }, {})) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_ADD_ADD);
            ggml_sycl_op_add_add_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            prof.mark(node, cgraph, i, 2);
            i++;
            continue;
        }



        if (node->op == GGML_OP_CPY && g_ggml_sycl_enable_fusion && ssm_wb_conv == nullptr) {
            if (ggml_tensor * conv = find_ssm_conv_for_writeback(cgraph, i)) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CONV_WRITEBACK);
                // No dispatch: the ssm_conv below stores these bytes straight from the
                // registers it already loaded to convolve them.
                ssm_wb_conv = conv;
                ssm_wb_cpy  = node;
                continue;
            }
        }
        if (node->op == GGML_OP_SSM_CONV && g_ggml_sycl_enable_fusion) {
            ggml_tensor * wb   = node == ssm_wb_conv ? ssm_wb_cpy : nullptr;
            const bool    silu =
                ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU });
            if (wb != nullptr || silu) {
                ssm_wb_conv = nullptr;
                ssm_wb_cpy  = nullptr;
                if (silu) {
                    ggml_sycl_fusion_fired(GGML_SYCL_FUSE_SSM_CONV_SILU);
                    ggml_sycl_ssm_conv_fused(*sycl_ctx, node, cgraph->nodes[i + 1], wb);
                    prof.mark(node, cgraph, i, 2);
                    i++;
                } else {
                    scope_op_debug_print scope_dbg_print("SSM_CONV", node, /*num_src=*/2, " : fused with CPY writeback");
                    ggml_sycl_ssm_conv(*sycl_ctx, node, wb);
                    prof.mark(node);
                }
                continue;
            }
        }
        if (node->op == GGML_OP_SCALE &&
            (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) ||
             ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }))) {
            const int span = cgraph->nodes[i + 1]->op == GGML_OP_UNARY ? 2 : 3;
            ggml_sycl_op_scale_silu_fused(*sycl_ctx, node, cgraph->nodes[i + span - 1]);
            prof.mark(node, cgraph, i, span);
            i += span - 1;
            continue;
        }
        if (node->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
            ggml_sycl_op_dsv4_hc_post_sigmoid_gate(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_UNARY &&
            (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
             ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
             ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS }))) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_UNARY_MUL);
            ggml_sycl_fused_unary_mul(*sycl_ctx, node, cgraph->nodes[i + 1]);
            prof.mark(node, cgraph, i, 2);
            i++;
            continue;
        }
        if (node->op == GGML_OP_ADD &&
            (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
             ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
             ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS }))) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_ADD_UNARY_MUL);
            ggml_sycl_fused_add_unary_mul(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }

        // Batch consecutive independent same-shape f32 CPY siblings into one launch.
        //
        // What this is for: with speculative decoding a recurrent model writes its conv
        // state back once per rollback slot ([TAG_RECURRENT_ROLLBACK_SPLITS] in
        // delta-net-base.cpp emits K = n_rs_seq + 1 separate ggml_cpy per layer, sliding
        // windows of one tensor into K cache slots). On this model that is 4 x 48 = 192
        // dispatches per graph, 91% of every CPY in the profile, at 122 KB each --
        // ~50 GB/s against a 457 GB/s write wall, i.e. launch cost. Note
        // asymmetry this removes: the *ssm* state's K snapshots are already written by
        // one GDN kernel launch (that is what its K parameter is for); only the conv
        // side paid K launches.
        //
        // A single ggml_cpy of 3-D views cannot express it upstream: slot index and
        // source-window offset run in opposite directions, so one side would need a
        // negative stride, which size_t nb cannot hold. Merging at dispatch can.
        if (node->op == GGML_OP_CPY && g_ggml_sycl_enable_fusion && ggml_sycl_info().device_count == 1 &&
            node->src[0] != nullptr && node->src[1] != nullptr &&
            node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
            // leave the memcpy fast path alone: same type + both contiguous never reaches
            // the kernel this batches
            !(ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]))) {
            ggml_tensor * batch[GGML_SYCL_CPY_BATCH_MAX];
            int           count = 0;
            int           last  = i;

            // The merged copies run concurrently, so the sequential order the graph asked
            // for is only reproducible if none of them interact: no write may land on
            // another's write, and no write may land on another's read. Overlapping
            // *reads* are fine and are exactly what the rollback windows do.
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * ab = (const char *) a->data;
                const char * bb = (const char *) b->data;
                return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
            };

            for (int j = i; j < cgraph->n_nodes && count < GGML_SYCL_CPY_BATCH_MAX; ++j) {
                ggml_tensor * nj = cgraph->nodes[j];
                if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
                    nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
                    (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;  // not a launch; cannot break a run of adjacent copies
                }
                if (nj->op != GGML_OP_CPY || nj->src[0] == nullptr || nj->src[1] == nullptr ||
                    nj->src[0]->type != GGML_TYPE_F32 || nj->src[1]->type != GGML_TYPE_F32 ||
                    !ggml_are_same_shape(nj->src[0], node->src[0]) ||
                    !ggml_are_same_shape(nj->src[1], node->src[1])) {
                    break;
                }
                bool same_nb = true;  // one stride set is shared by the whole batch
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    if (nj->src[0]->nb[d] != node->src[0]->nb[d] || nj->src[1]->nb[d] != node->src[1]->nb[d]) {
                        same_nb = false;
                        break;
                    }
                }
                if (!same_nb) {
                    break;
                }
                bool indep = true;
                for (int k = 0; k < count; ++k) {
                    if (overlaps(nj->src[1], batch[k]->src[1]) || overlaps(nj->src[1], batch[k]->src[0]) ||
                        overlaps(nj->src[0], batch[k]->src[1])) {
                        indep = false;
                        break;
                    }
                }
                if (!indep) {
                    break;
                }
                batch[count++] = nj;
                last           = j;
            }
            if (count >= 2) {
                ggml_sycl_fusion_fired(GGML_SYCL_FUSE_CPY_BATCH);
                ggml_sycl_cpy_batch(*sycl_ctx, batch, count);
                prof.mark(node, cgraph, i, last - i + 1);
                i = last;
                continue;
            }
        }

        // Fusing gate+up+GLU defaults to 1 column (GGML_SYCL_FUSE_GLU) because wide dense FFNs
        // lose occupancy at 2+ columns; small Q8_0 XMX FFNs (nrows <= 2048) stay below GPU thread
        // capacity and fuse up to n=8 via ggml_sycl_fuse_glu_max_ncols_for(). 0 disables all GLU fusion.
        if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
            cgraph->nodes[i + 2]->ne[1] <= ggml_sycl_fuse_glu_max_ncols_for(sycl_ctx->device, node) &&
            ggml_sycl_mul_mat_glu_fused(*sycl_ctx, cgraph, i)) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_GLU);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT_ID && g_ggml_sycl_enable_fusion && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
            ggml_sycl_mul_mat_id_glu_fused(*sycl_ctx, cgraph, i)) {
            ggml_sycl_fusion_fired(GGML_SYCL_FUSE_MMID_GLU);
            prof.mark(node, cgraph, i, 3);
            i += 2;
            continue;
        }

        // the up and gate of a MoE prefill read the same src1 and ids: one schedule and one packed src1
        if (node->op == GGML_OP_MUL_MAT_ID && g_ggml_sycl_enable_fusion && i + 1 < cgraph->n_nodes &&
            ggml_sycl_mul_mat_id_pair_ok(node, cgraph->nodes[i + 1]) &&
            ggml_sycl_mul_mat_id_device(*sycl_ctx, node, cgraph->nodes[i + 1])) {
            prof.mark(node, cgraph, i, 2);
            i++;
            continue;
        }

        bool ok = ggml_sycl_compute_forward(*sycl_ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
        prof.mark(node);
    }
    // A skipped CPY whose ssm_conv never ran would leave the conv state unwritten, which
    // is silent wrong output on the next token rather than a crash. It cannot happen --
    // the detector found that ssm_conv at a higher index in this same graph -- so make the
    // impossible case loud instead of trusting it.
    GGML_ASSERT(ssm_wb_conv == nullptr && "conv-state writeback skipped but never performed");
    GGML_ASSERT(collapse_conv == nullptr && collapse_cpy == nullptr && collapse_silu == nullptr &&
                "conv chain collapsed but a node it absorbed was never reached");
    GGML_ASSERT(!replay_live && "replay conv chain folded but a node it absorbed was never reached");
    GGML_ASSERT(pair_skip_lo == -1 && "mat-vec pair folded but a node it absorbed was never reached");
    for (const auto & sk : pair_skip_node) {
        GGML_ASSERT(sk == nullptr && "mat-vec pair folded but a node it absorbed was never reached");
    }
    // the in-loop check above cannot see a consumer that is the graph's last node
    GGML_ASSERT(sycl_ctx->elide_f32.key == nullptr && "f32 store elided but its consumer never took the mirror");
    prof.flush();
    if (ggml_sycl_fusion_census_enabled()) {
        ggml_sycl_fusion_census_print(cgraph);
    }
}

#ifdef GGML_SYCL_GRAPH
static const void * ggml_sycl_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_sycl_graph_update_required(ggml_sycl_graph * graph, ggml_cgraph * cgraph) {
    bool res = false;
    const uint64_t reorder_epoch = ggml_sycl_current_reorder_epoch();
    if (graph->recorded_reorder_epoch != reorder_epoch) {
        graph->recorded_reorder_epoch = reorder_epoch;
        graph->exec_graph.reset();
        res = true;
    }

    if (!res && cgraph->uid != 0 && cgraph->uid == graph->uid) {
        GGML_SYCL_DEBUG("[SYCL-GRAPH] graph id %" PRIu64 " reused\n", cgraph->uid);
        GGML_ASSERT((int) graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    bool reset_exec = false;
    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        res        = true;
        reset_exec = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (const ggml_tensor * src = cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = src->data;
                memcpy(prop.node_src_ne[j], src->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], src->nb, sizeof(prop.node_src_nb[j]));
                prop.node_src_type[j]      = src->type;
                prop.node_src_view_offs[j] = src->view_offs;
                prop.node_src_view_src[j]  = src->view_src;
                prop.node_src_extra[j]     = src->extra;
            } else {
                prop.node_src_type[j] = GGML_TYPE_COUNT;
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            const auto & prev = graph->node_props[i];
            if (!reset_exec &&
                (prev.node.op != prop.node.op || prev.node.type != prop.node.type ||
                 prev.node.flags != prop.node.flags ||
                 prev.node.buffer != prop.node.buffer ||
                 prev.node.view_offs != prop.node.view_offs ||
                 prev.node.view_src != prop.node.view_src ||
                 prev.node.extra != prop.node.extra ||
                 memcmp(prev.node.src, prop.node.src, sizeof(prop.node.src)) != 0 ||
                 memcmp(prev.node.ne, prop.node.ne, sizeof(prop.node.ne)) != 0 ||
                 memcmp(prev.node.nb, prop.node.nb, sizeof(prop.node.nb)) != 0 ||
                 memcmp(prev.node.op_params, prop.node.op_params, sizeof(prop.node.op_params)) != 0 ||
                 memcmp(prev.node_src_ne, prop.node_src_ne, sizeof(prop.node_src_ne)) != 0 ||
                 memcmp(prev.node_src_nb, prop.node_src_nb, sizeof(prop.node_src_nb)) != 0 ||
                 memcmp(prev.node_src_type, prop.node_src_type, sizeof(prop.node_src_type)) != 0 ||
                 memcmp(prev.node_src_view_offs, prop.node_src_view_offs, sizeof(prop.node_src_view_offs)) != 0 ||
                 memcmp(prev.node_src_view_src, prop.node_src_view_src, sizeof(prop.node_src_view_src)) != 0 ||
                 memcmp(prev.node_src_extra, prop.node_src_extra, sizeof(prop.node_src_extra)) != 0)) {
                reset_exec = true;
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    if (reset_exec) {
        graph->exec_graph.reset();
    }

    return res;
}


// true when the node and its SYCL sources live in this device's buffers (no split or other-device buffers)
static bool graph_node_is_in_local_device(ggml_backend_buffer_type_t device_buft, const ggml_tensor * node) {
    if (!node->buffer || node->buffer->buft != device_buft) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * src = node->src[j];
        if (!src || !src->buffer) {
            continue;
        }
        if (ggml_backend_buffer_is_sycl_split(src->buffer) ||
            (ggml_backend_buffer_is_sycl(src->buffer) && src->buffer->buft != device_buft)) {
            return false;
        }
    }
    return true;
}

static bool check_graph_compatibility(ggml_backend_sycl_context * ctx, ggml_cgraph * cgraph) {
    if (ggml_sycl_info().active_device_count > 1) {
        // A sycl_ex::command_graph object can only be created for a single device
        GGML_LOG_DEBUG("%s: disabling SYCL graphs due to multiple devices\n", __func__);
        return false;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx->device));
    const ggml_backend_buffer_type_t device_buft = ggml_backend_sycl_buffer_type(ctx->device);

    // the nodes of a fused Inkling 2 depth mix run as one SYCL kernel instead of their own ops
    int  depth_mix_end = -1;
    auto in_depth_mix  = [&](int i) {
        if (g_ggml_sycl_enable_fusion && i > depth_mix_end) {
            if (const int n = ggml_sycl_inkling2_depth_mix_nodes(cgraph, i)) {
                depth_mix_end = i + n - 1;
            }
        }
        return i <= depth_mix_end;
    };

    // Pass 1: validate locality/async-mem preconditions and pre-reorder weights so Pass 2
    // sees settled layouts regardless of node ordering.
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_sycl_is_view_or_noop(node)) {
            continue;
        }

        const ggml_op node_op = node->op;
        if (!graph_node_is_in_local_device(device_buft, node)) {
            GGML_LOG_DEBUG("%s: disabling SYCL graphs due to node %s not being device local\n", __func__,
                           ggml_op_name(node_op));
            return false;
        }
        if (in_depth_mix(i)) {
            continue;
        }

        if (node_op == GGML_OP_MUL_MAT) {
            if (!g_ggml_sycl_use_async_mem_op) {
                GGML_LOG_DEBUG(
                    "%s: disabling SYCL graphs due to unsupported node type when using a compiler without the "
                    "oneAPI async memory allocation extension %s\n",
                    __func__, ggml_op_name(node_op));
                return false;
            }
            if (!ggml_sycl_glu_fused_prereorder(*ctx, cgraph, i)) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to fused GLU reorder failure in %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
            }
            ggml_tensor         src1_folded{};
            ggml_tensor         dst_folded{};
            const ggml_tensor * src1 = nullptr;
            const ggml_tensor * dst  = nullptr;
            ggml_sycl_prepare_mul_mat_operands(node->src[0], node->src[1], node, src1_folded, dst_folded, src1, dst);
            const ggml_sycl_mul_mat_plan plan = ggml_sycl_plan_mul_mat(*ctx, node->src[0], src1, dst);
            if (plan.reorder_algo.has_value() &&
                !opt_for_reorder(ctx, node->src[0], src1, dst, *plan.reorder_algo)) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to reorder failure in %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
            }
        } else if (node_op == GGML_OP_MUL_MAT_ID) {
            const ggml_sycl_mul_mat_id_plan pre_plan = ggml_sycl_plan_mul_mat_id(*ctx, node);
            if (pre_plan.reorders_src0 && !opt_for_reorder_id(ctx, node->src[0])) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to reorder failure in %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
            }
        }
    }

    // Pass 2: evaluate compatibility against settled layouts without mutating tensor layouts.
    depth_mix_end = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_sycl_is_view_or_noop(node)) {
            continue;
        }

        if (in_depth_mix(i)) {
            continue;
        }

        const ggml_op node_op = node->op;
        switch (node_op) {
            default:
                break;
            case GGML_OP_MUL_MAT_ID:
                if (ggml_sycl_plan_mul_mat_id(*ctx, node).needs_sync) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to host wait in %s\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                if (ggml_sycl_flash_attn_ext_uses_onednn(ctx->device, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#endif
                break;
            case GGML_OP_MUL_MAT: {
                ggml_tensor         src1_folded{};
                ggml_tensor         dst_folded{};
                const ggml_tensor * src1 = nullptr;
                const ggml_tensor * dst  = nullptr;
                ggml_sycl_prepare_mul_mat_operands(node->src[0], node->src[1], node, src1_folded, dst_folded, src1, dst);
                const ggml_sycl_mul_mat_plan plan = ggml_sycl_plan_mul_mat(*ctx, node->src[0], src1, dst);
                if (plan.uses_host_wait) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to host-waiting GEMM in %s\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                if (plan.uses_onednn) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#endif
                break;
            }
            case GGML_OP_CPY:
            case GGML_OP_DUP:
            case GGML_OP_CONT: {
                const ggml_tensor * cpy_src = node->src[0];
                const ggml_tensor * cpy_dst = (node_op == GGML_OP_CPY) ? node->src[1] : node;
                if (ggml_sycl_tensor_is_reordered(cpy_src, true) || ggml_sycl_tensor_is_reordered(cpy_dst, true)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to reordered layout handling in %s\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
                break;
            }
            case GGML_OP_SET_ROWS:
                if (ggml_sycl_set_rows_uses_host(node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to host wait in %s (%s)\n", __func__,
                                   ggml_op_name(node_op), ggml_type_name(node->type));
                    return false;
                }
                break;
            case GGML_OP_OUT_PROD:
            case GGML_OP_CONV_3D:
            case GGML_OP_SOLVE_TRI:
                // these call oneMKL and wait on the host
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported node type %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
        }
    }
    return true;
}
#endif

static void ggml_backend_sycl_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                                             ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(backend);
    if (g_ggml_sycl_enable_fusion) {
        ggml_sycl_moe_weighted_reduction_add_alloc_deps(cgraph, params);
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_conv_window_match match;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_sycl_match_conv_window(cgraph, i, match)) {
            continue;
        }
        // Inputs and delayed cache writes must stay allocated until the fused kernel.
        for (ggml_tensor * t : { match.concat->src[0], match.concat->src[1], match.cpy[0]->src[1] }) {
            params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, match.silu);
        }
        i = match.last_idx;
    }
}

static ggml_status ggml_backend_sycl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sycl_ctx = static_cast<ggml_backend_sycl_context *>(backend->context);

    // set the device on every call: a graph replay does not go through
    // ggml_backend_sycl_graph_compute_impl()
    ggml_sycl_set_main_device(sycl_ctx->device);

#ifdef GGML_SYCL_GRAPH
    bool              use_sycl_graph = false;
    ggml_sycl_graph * graph          = nullptr;

    if (g_ggml_sycl_enable_graph) {
        if (!ggml_sycl_info().devices[sycl_ctx->device].graph_support) {
            // the device does not change, so report this once
            if (sycl_ctx->graph_compatible != false) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported graph feature on device\n", __func__);
                GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                sycl_ctx->graph_compatible = false;
            }
        } else {
            graph = sycl_ctx->sycl_graph(ggml_sycl_graph_get_key(cgraph));

            // The nodes of a cgraph do not change while its uid does not, unless a tensor reorder
            // layout changed since the last scan. A uid of 0 means it is not set.
            const uint64_t reorder_epoch = ggml_sycl_current_reorder_epoch();
            if (cgraph->uid == 0 || cgraph->uid != graph->compatible_uid ||
                graph->compatible_reorder_epoch != reorder_epoch) {
                graph->compatible               = check_graph_compatibility(sycl_ctx, cgraph);
                graph->compatible_uid           = cgraph->uid;
                graph->compatible_reorder_epoch = ggml_sycl_current_reorder_epoch();

                if (!graph->compatible) {
                    graph->exec_graph.reset();
                    graph->warmup_complete = false;
                    graph->stable_calls    = 0;
                }

                if (sycl_ctx->graph_compatible != graph->compatible) {
                    if (graph->compatible) {
                        GGML_LOG_INFO("%s: enabling SYCL graphs\n", __func__);
                    } else {
                        GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                    }
                    sycl_ctx->graph_compatible = graph->compatible;
                }
            }

            use_sycl_graph = graph->compatible;
        }
    }
    if (use_sycl_graph) {
        const bool properties_changed = ggml_sycl_graph_update_required(graph, cgraph);
        bool replay_graph = false;
        bool sycl_graph_update_required = false;

        graph->stable_calls = properties_changed ? 0 : std::min(graph->stable_calls, g_ggml_sycl_graph_record_threshold - 1) + 1;
        if (!graph->warmup_complete) {
            // Warmup: record only after GGML_SYCL_GRAPH_RECORD_THRESHOLD calls in a row with no property change.
            if (!properties_changed && graph->stable_calls >= g_ggml_sycl_graph_record_threshold) {
                graph->warmup_complete = true;
                replay_graph = true;
                sycl_graph_update_required = true;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup complete\n");
            }
        } else {
            // Post-warmup: replay graph while properties remain stable.
            if (properties_changed) {
                graph->warmup_complete = false;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup reset\n");
            } else {
                replay_graph = true;
                sycl_graph_update_required = graph->exec_graph == nullptr;
            }
        }

        if (replay_graph) {
            if (sycl_graph_update_required) {
                const bool graph_update_support = ggml_sycl_info().devices[sycl_ctx->device].graph_update_support;

                if (!graph->matrix_info_slabs.empty()) {
                    sycl_ctx->stream()->wait_and_throw();
                    graph->reset_matrix_info();
                }

                sycl_ex::command_graph model_sycl_graph(*(sycl_ctx->stream()), {sycl_ex::property::graph::assume_buffer_outlives_graph{}});

                model_sycl_graph.begin_recording(*(sycl_ctx->stream()));
                {
                    sycl_ctx->recording_graph = graph;
                    struct reset_guard {
                        ggml_sycl_graph * & slot;
                        ~reset_guard() { slot = nullptr; }
                    } guard{sycl_ctx->recording_graph};
                    ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
                }
                model_sycl_graph.end_recording();

                if (!graph->exec_graph || !graph_update_support) {
                    auto exec_graph = graph_update_support ? model_sycl_graph.finalize(sycl_ex::property::graph::updatable{}) :
                                                             model_sycl_graph.finalize();
                    graph->exec_graph = std::make_unique<
                        sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                } else {
                    try {
                        graph->exec_graph->update(model_sycl_graph);
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] update success\n");
                    } catch (sycl::exception const & e) {
                        // the executable graph cannot be updated due to violated constraints,
                        // so finalize the recorded graph again
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] Exception when updating graph, %s\n", e.what());
                        auto exec_graph = model_sycl_graph.finalize({sycl_ex::property::graph::updatable{}});
                        graph->exec_graph = std::make_unique<
                            sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                    }
                }
            }

            sycl_ctx->stream()->ext_oneapi_graph(*(graph->exec_graph));
        } else {
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
        }
    } else
#endif
    {
        ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_sycl_event_record(ggml_backend_t backend, ggml_backend_event_t event)
try
{
    ggml_backend_sycl_context *sycl_ctx =
        (ggml_backend_sycl_context *)backend->context;

    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);

    const queue_ptr &stream = sycl_ctx->stream();
    // Record the current state of the queue
    SYCL_CHECK(CHECK_TRY_ERROR(*sycl_event = stream->ext_oneapi_submit_barrier()));
}
catch (sycl::exception const &exc)
{
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    sycl::event* sycl_event = static_cast<sycl::event*>(event->context);

    if (ggml_backend_is_sycl(backend)) {
        SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
    } else
        GGML_ABORT("fatal error");
} catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static ggml_backend_i ggml_backend_sycl_interface = {
    /* .get_name                = */ ggml_backend_sycl_get_name,
    /* .free                    = */ ggml_backend_sycl_free,
    /* .set_tensor_async        = */ ggml_backend_sycl_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_sycl_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_sycl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_sycl_graph_compute,
    /* .event_record            = */ ggml_backend_sycl_event_record,
    /* .event_wait              = */ ggml_backend_sycl_event_wait,
    /* .graph_optimize          = */ ggml_backend_sycl_graph_optimize,
};

static ggml_guid_t ggml_backend_sycl_guid() {
    static ggml_guid guid = { 0x58, 0x05, 0x13, 0x8f, 0xcd, 0x3a, 0x61, 0x9d, 0xe7, 0xcd, 0x98, 0xa9, 0x03, 0xfd, 0x7c, 0x53 };
    return &guid;
}

bool ggml_backend_is_sycl(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_sycl_guid());
}

int ggml_backend_sycl_get_device_count(void) {
    return ggml_sycl_info().device_count;
}


// backend device

static const char * ggml_backend_sycl_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_sycl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_sycl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    if (!sycl_get_mem_info(ctx->device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    GGML_SYCL_DEBUG("[SYCL] call %s total %zu free %zu\n", __func__, *total, *free);
    ggml_sycl_memtrace_report_device("device memory query (dev)", ctx->device, *free, *total);
}

static enum ggml_backend_dev_type ggml_backend_sycl_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    const sycl_device_info & info = ggml_sycl_info().devices[ctx->device];
    if (info.l0_device_type_valid && !info.l0_discrete_gpu) {
        return GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_sycl_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_sycl_device_get_name(dev);
    props->description = ggml_backend_sycl_device_get_description(dev);
    props->type        = ggml_backend_sycl_device_get_type(dev);
    ggml_backend_sycl_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = g_ggml_sycl_enable_host_pinned_mem != 0;
#ifdef GGML_SYCL_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif
    bool mmap_support = props->type != GGML_BACKEND_DEVICE_TYPE_IGPU;

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ mmap_support,
        // small input copies are queued on the in-order compute queue ahead of the graph that reads them
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_sycl_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    return ggml_backend_sycl_host_buffer_type_for_device(ctx->device);
}

static ggml_backend_buffer_t ggml_backend_sycl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

static bool ggml_sycl_strides_aligned(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    const size_t ts = ggml_type_size(t->type);
    return ts > 0 &&
           t->nb[0] % ts == 0 && t->nb[1] % ts == 0 &&
           t->nb[2] % ts == 0 && t->nb[3] % ts == 0;
}

static bool ggml_sycl_rope_supported(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * src2 = op->src[2];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }
    if (src1->type != GGML_TYPE_I32 || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (!((src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
          (src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16) ||
          (src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16))) {
        return false;
    }
    if (src2 != nullptr && (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2))) {
        return false;
    }
    if (src0->ne[0] % 2 != 0 ||
        src0->nb[0] != ggml_type_size(src0->type) ||
        op->nb[0] != ggml_type_size(op->type) ||
        !ggml_sycl_strides_aligned(src0) ||
        !ggml_sycl_strides_aligned(op)) {
        return false;
    }
    const int32_t * params = (const int32_t *) op->op_params;
    const int n_dims = params[1];
    const int mode   = params[2];
    const int n_offs = params[15];
    if (n_dims <= 0 || src0->ne[0] > INT32_MAX || ggml_nrows(src0) > INT32_MAX) {
        return false;
    }
    if ((mode & GGML_ROPE_TYPE_MROPE) &&
        !(params[11] > 0 || params[12] > 0 || params[13] > 0)) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_VISION) {
        return src0->type == op->type && n_dims == src0->ne[0] / 2 &&
               n_offs == 0 && (params[11] + params[12] > 0);
    }
    return n_dims % 2 == 0 && n_offs >= 0 && n_offs % 2 == 0 && n_offs + n_dims <= src0->ne[0];
}

static bool do_ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    const ggml_tensor * src0_scale = ggml_get_src_scale(op, 0);
    if (src0_scale != nullptr) {
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) ||
            src0_scale->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(op) ||
            (src0_scale->buffer != nullptr && ggml_backend_buffer_is_sycl_split(src0_scale->buffer)) ||
            (op->src[0]->buffer != nullptr && ggml_backend_buffer_is_sycl_split(op->src[0]->buffer))) {
            return false;
        }
    }

    ggml_backend_sycl_device_context *sycl_ctx =
        (ggml_backend_sycl_device_context *)dev->context;
    int device = sycl_ctx->device;
    switch (op->op) {
        case GGML_OP_CONV_TRANSPOSE_1D:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op) &&
                   ((const int32_t *) op->op_params)[0] > 0;
        case GGML_OP_CONV_2D: {
            const ggml_tensor * kernel = op->src[0];
            const ggml_tensor * input  = op->src[1];
            const int32_t *     p      = (const int32_t *) op->op_params;
            return kernel && input &&
                   (kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32) &&
                   input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   input->ne[2] == kernel->ne[2] &&
                   p[4] > 0 && p[5] > 0 &&
                   ggml_sycl_strides_aligned(kernel) &&
                   ggml_sycl_strides_aligned(input) &&
                   ggml_sycl_strides_aligned(op);
        }
        case GGML_OP_CONV_2D_DW: {
            // WHCN: contiguous [KW,KH,1,C] kernel and [W,H,C,N] input
            // CWHN: fully packed channel-fastest input, kernel, and dst
            const ggml_tensor * kernel = op->src[0];
            const ggml_tensor * input  = op->src[1];
            if (!kernel || !input ||
                input->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                (kernel->type != GGML_TYPE_F32 && kernel->type != GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                 && kernel->type != GGML_TYPE_BF16
#endif
                ) ||
                kernel->ne[2] != 1 || kernel->ne[3] != input->ne[2]) {
                return false;
            }
            const bool whcn = ggml_is_contiguous(kernel) && ggml_is_contiguous(input) &&
                              ggml_is_contiguous(op);
            const size_t ts_in  = ggml_type_size(input->type);
            const size_t ts_k   = ggml_type_size(kernel->type);
            const size_t ts_out = ggml_type_size(op->type);
            const bool cwhn = !ggml_is_contiguous(input) &&
                              ggml_is_contiguous_channels(input) &&
                              input->nb[2]  == ts_in &&
                              input->nb[0]  == input->ne[2]  * input->nb[2] &&
                              input->nb[1]  == input->ne[0]  * input->nb[0] &&
                              input->nb[3]  == input->ne[1]  * input->nb[1] &&
                              kernel->nb[3] == ts_k &&
                              kernel->nb[2] == kernel->ne[3] * kernel->nb[3] &&
                              kernel->nb[0] == kernel->ne[2] * kernel->nb[2] &&
                              kernel->nb[1] == kernel->ne[0] * kernel->nb[0] &&
                              ggml_is_contiguous_channels(op) &&
                              op->nb[2]     == ts_out &&
                              op->nb[0]     == op->ne[2]     * op->nb[2] &&
                              op->nb[1]     == op->ne[0]     * op->nb[0] &&
                              op->nb[3]     == op->ne[1]     * op->nb[1];
            return whcn || cwhn;
        }
        case GGML_OP_CONV_TRANSPOSE_2D:
            return ggml_sycl_conv_transpose_2d_supported(op);
        case GGML_OP_UNARY: {
            const ggml_tensor * src0 = op->src[0];
            if (!src0 || src0->type != op->type || !ggml_are_same_shape(src0, op) ||
                (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                 && src0->type != GGML_TYPE_BF16
#endif
                )) {
                return false;
            }
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_XIELU:
                    return true;
                default:
                    return false;
            }
        }
        case GGML_OP_GLU: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            if (!src0 || src0->type != op->type ||
                (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) ||
                !ggml_is_contiguous_1(src0) || src0->nb[0] != ggml_element_size(src0) ||
                src0->nb[1] % ggml_element_size(src0) != 0 ||
                (src1 == nullptr && src0->ne[0] % 2 != 0) ||
                !ggml_is_contiguous(op) || ggml_nrows(op) != ggml_nrows(src0) ||
                ggml_nelements(op) >= ((int64_t) 1 << 31)) {
                return false;
            }
            const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
            if (op->ne[0] != nc) {
                return false;
            }
            if (src1 != nullptr &&
                (!ggml_is_contiguous_1(src1) || src1->nb[0] != ggml_element_size(src1) ||
                 src1->nb[1] % ggml_element_size(src1) != 0 ||
                 src1->ne[0] != nc || src0->type != src1->type)) {
                return false;
            }
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return true;
                default:
                    return false;
            }
        }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                    return false;
                }
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (!a || !b || a->ne[3] != b->ne[3]) {
                    return false;
                }
                if ((b->buffer != nullptr && ggml_backend_buffer_is_sycl_split(b->buffer)) ||
                    (op->buffer != nullptr && ggml_backend_buffer_is_sycl_split(op->buffer))) {
                    return false;
                }

                ggml_type src0_type = op->src[0]->type;

                if (!ggml_sycl_supports_mul_mat(src0_type)) {
                    return false;
                }

                const bool split_a = a->buffer != nullptr && ggml_backend_buffer_is_sycl_split(a->buffer);
                if (op->op == GGML_OP_MUL_MAT_ID) {
                    if (split_a || op->src[2] == nullptr || op->src[2]->type != GGML_TYPE_I32 ||
                        b->type != GGML_TYPE_F32 ||
                        op->nb[0] != sizeof(float) || !ggml_sycl_strides_aligned(op)) {
                        return false;
                    }
                } else {
                    if (b->ne[2] < a->ne[2] || b->ne[2] % a->ne[2] != 0 ||
                        !ggml_is_contiguous(op) ||
                        (split_a && (a->ne[2] > 1 || a->ne[3] > 1 || a->ne[2] < b->ne[2]))) {
                        return false;
                    }
                    if (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                        && b->type != GGML_TYPE_BF16
#endif
                       ) {
                        return false;
                    }
                    if (a->type == GGML_TYPE_F16 && ggml_is_permuted(a) && ggml_is_permuted(b) &&
                        b->ne[1] == 1 && b->type != GGML_TYPE_F32) {
                        return false;
                    }
                    if (!split_a &&
                        (a->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                         || a->type == GGML_TYPE_BF16
#endif
                        ) &&
                        !ggml_is_contiguous(a) && !ggml_is_transposed(b) &&
                        b->ne[1] == 1 && b->ne[3] == 1 &&
                        (ggml_is_transposed(a) || b->type != GGML_TYPE_F32)) {
                        return false;
                    }
                }

                // TODO: The configuration below needs more work to be supported with oneDNN
                if (ggml_is_permuted(a) && !ggml_is_contiguous(a) &&
                    a->ne[2] > 1 && a->ne[3] > 1 && src0_type == GGML_TYPE_F16) {
                  return false;
                }

                // TODO: This specific configuration can fail with oneDNN and needs more debugging
                if (!ggml_is_permuted(a) && ggml_is_permuted(b) && b->ne[2] > 1 && b->ne[3] > 1 &&
                    a->ne[0] > 128 && a->ne[2] == 1 && src0_type == GGML_TYPE_F16) {
                    return false;
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src0_type == GGML_TYPE_TQ1_0 || src0_type == GGML_TYPE_PTQ1_0) {
                    return false;
                }

                if (op->op == GGML_OP_MUL_MAT &&
                    (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32)) {
                    return false;
                }

                return true;
            }
        case GGML_OP_OUT_PROD: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1 ||
                !ggml_is_contiguous(src0) || !ggml_is_contiguous(op) ||
                op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                !ggml_sycl_strides_aligned(src1)) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 &&
                !(src0->type == GGML_TYPE_Q1_0 &&
                  src0->ne[2] == src1->ne[2] &&
                  src0->ne[3] == src1->ne[3])) {
                return false;
            }
            const bool src1_T = ggml_is_transposed(src1);
            return src1_T
                ? (src1->nb[1] == sizeof(float) && src1->nb[0] >= (size_t) src1->ne[1] * sizeof(float))
                : (src1->nb[0] == sizeof(float) && src1->nb[1] >= (size_t) src1->ne[0] * sizeof(float));
        }
        case GGML_OP_GET_ROWS: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            if (!src0 || !src1 || src1->type != GGML_TYPE_I32 ||
                src0->nb[0] != ggml_type_size(src0->type) ||
                src1->nb[0] != sizeof(int32_t) ||
                op->nb[0] != ggml_type_size(op->type) ||
                !ggml_sycl_strides_aligned(src1) ||
                !ggml_sycl_strides_aligned(op) ||
                op->type != (src0->type == GGML_TYPE_I32 ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
                src0->ne[0] % ggml_blck_size(src0->type) != 0) {
                return false;
            }
            const bool quant = ggml_is_quantized(src0->type);
            if (quant && src0->ne[0] % 2 != 0) {
                return false;
            }
            const int64_t block_num_x = quant
                ? (src0->ne[0] + 2 * SYCL_GET_ROWS_BLOCK_SIZE - 1) / (2 * SYCL_GET_ROWS_BLOCK_SIZE)
                : (src0->ne[0] + SYCL_GET_ROWS_BLOCK_SIZE - 1) / SYCL_GET_ROWS_BLOCK_SIZE;
            if (src1->ne[1] * src1->ne[2] * block_num_x * SYCL_GET_ROWS_BLOCK_SIZE > INT32_MAX) {
                return false;
            }
            const bool src0_reordered = ggml_sycl_tensor_is_reordered(src0);
            if (src0_reordered && (src0->ne[2] != 1 || src0->ne[3] != 1)) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_I32:
                case GGML_TYPE_F16:
#ifdef GGML_SYCL_HAS_BF16
                case GGML_TYPE_BF16:
#endif
                case GGML_TYPE_F32:
                case GGML_TYPE_Q1_0:
                case GGML_TYPE_MXFP4:
                case GGML_TYPE_NVFP4:
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                case GGML_TYPE_IQ1_S:
                case GGML_TYPE_IQ1_M:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                    return !src0_reordered;
                case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_Q8_0:
                    return true;
                default:
                    return false;
            }
        }
        case GGML_OP_GET_ROWS_BACK:
            return op->src[0] && op->src[1] &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                   op->src[1]->nb[0] == sizeof(int32_t) &&
                   op->nb[0] == sizeof(float) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   op->src[0]->ne[2] * op->src[0]->ne[3] == 1 &&
                   op->src[1]->ne[2] * op->src[1]->ne[3] == 1 &&
                   op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET:
            return ggml_sycl_set_supported(op);

        case GGML_OP_SET_ROWS:
            return ggml_sycl_set_rows_supported(op);
        case GGML_OP_DSV4_HC_PRE: {
            const ggml_tensor * x = op->src[0];
            const ggml_tensor * w = op->src[1];
            const bool gated = ggml_get_op_params_i32(op, 1) != 0;
            return x && w &&
                   x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_sycl_strides_aligned(x) && ggml_sycl_strides_aligned(w) &&
                   ggml_sycl_strides_aligned(op) &&
                   (gated
                    ? (w->ne[0] == x->ne[0] && w->ne[1] == x->ne[1] && w->ne[2] == x->ne[2])
                    : (w->ne[0] == x->ne[1] && w->ne[1] == x->ne[2]));
        }
        case GGML_OP_DSV4_HC_COMB: {
            constexpr int64_t dsv4_hc = 4;
            constexpr int64_t hc_mix_dim = (2 + dsv4_hc) * dsv4_hc;
            const ggml_tensor * mixes = op->src[0];
            const ggml_tensor * scale = op->src[1];
            const ggml_tensor * base  = op->src[2];
            return mixes && scale && base &&
                   mixes->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
                   base->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_sycl_strides_aligned(mixes) && ggml_sycl_strides_aligned(scale) &&
                   ggml_sycl_strides_aligned(base) && ggml_sycl_strides_aligned(op) &&
                   mixes->ne[0] == hc_mix_dim && base->ne[0] == hc_mix_dim &&
                   scale->ne[0] >= 3 &&
                   op->ne[0] == dsv4_hc && op->ne[1] == dsv4_hc && op->ne[2] == mixes->ne[1];
        }
        case GGML_OP_DSV4_HC_POST:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   ggml_sycl_strides_aligned(op->src[0]) && ggml_sycl_strides_aligned(op->src[1]) &&
                   ggml_sycl_strides_aligned(op->src[2]) && ggml_sycl_strides_aligned(op) &&
                   (op->src[3] == nullptr ||
                    (op->src[3]->type == GGML_TYPE_F32 && ggml_sycl_strides_aligned(op->src[3]))) &&
                   op->type == GGML_TYPE_F32;
        case GGML_OP_LIGHTNING_INDEXER: {
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            const ggml_tensor * w = op->src[2];
            const ggml_tensor * m = op->src[3];
            return q && k && w && m &&
                   q->type == GGML_TYPE_F32 &&
                   (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 ||
                    k->type == GGML_TYPE_BF16 || k->type == GGML_TYPE_Q8_0 ||
                    k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                    k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 ||
                    k->type == GGML_TYPE_IQ4_NL) &&
                   w->type == GGML_TYPE_F32 &&
                   m->type == GGML_TYPE_F16 &&
                   op->type == GGML_TYPE_F32 &&
                   q->nb[0] == sizeof(float) &&
                   k->nb[0] == ggml_type_size(k->type) &&
                   w->nb[0] == sizeof(float) &&
                   m->nb[0] == sizeof(ggml_fp16_t) &&
                   op->nb[0] == sizeof(float) &&
                   ggml_sycl_strides_aligned(q) &&
                   ggml_sycl_strides_aligned(w) &&
                   ggml_sycl_strides_aligned(m) &&
                   ggml_sycl_strides_aligned(op) &&
                   q->ne[0] == WARP_SIZE * 8;
        }
        case GGML_OP_CPY:
            return ggml_sycl_cpy_supported(op->src[0], op->src[1]);
        case GGML_OP_DUP:
            return ggml_sycl_cpy_supported(op->src[0], op);
        case GGML_OP_REPEAT_BACK: {
            const ggml_tensor * src0 = op->src[0];
            return src0 &&
                   src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   op->ne[0] < INT_MAX && op->ne[1] < INT_MAX && op->ne[2] < INT_MAX && op->ne[3] < INT_MAX &&
                   src0->ne[0] < INT_MAX && src0->ne[1] < INT_MAX && src0->ne[2] < INT_MAX && src0->ne[3] < INT_MAX;
        }
        case GGML_OP_CONCAT:
            return ggml_sycl_concat_supported(op);
        case GGML_OP_ARGMAX: {
            const ggml_tensor * src0 = op->src[0];
            return src0 &&
                   src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_I32 &&
                   ggml_is_matrix(src0) &&
                   src0->nb[0] % sizeof(float) == 0 &&
                   src0->nb[1] % sizeof(float) == 0 &&
                   ggml_is_contiguous(op) &&
                   src0->ne[0] > 0 && src0->ne[0] <= INT32_MAX &&
                   ggml_nrows(src0) > 0;
        }
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_ADD_ID:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->src[1]->nb[0] == sizeof(float) &&
                   op->src[2]->nb[0] == sizeof(int32_t) &&
                   ggml_is_contiguous(op) &&
                   op->ne[3] == 1;
        case GGML_OP_COUNT_EQUAL:
            return ggml_sycl_count_equal_supported(op);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return op->src[0] && op->src[1] &&
                   ggml_sycl_bin_bcast_supports(op->src[0]->type, op->src[1]->type, op->type) &&
                   op->nb[0] == ggml_type_size(op->type) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   ggml_sycl_strides_aligned(op) &&
                   (!(ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                      !ggml_is_permuted(op->src[0]) && !ggml_is_permuted(op->src[1])) ||
                    ggml_is_contiguous(op));
        case GGML_OP_REPEAT:
            // the dispatch runs repeat as bin_bcast(dst, src0, dst)
            return op->src[0] &&
                   ggml_sycl_bin_bcast_supports(op->type, op->src[0]->type, op->type) &&
                   op->nb[0] == ggml_type_size(op->type) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op);
        case GGML_OP_PAD_REFLECT_1D:
            return op->src[0] &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op) &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_LEAKY_RELU:
            return op->src[0] &&
                   op->src[0]->type == op->type &&
                   ggml_are_same_shape(op->src[0], op) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || op->type == GGML_TYPE_BF16
#endif
                   );
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM: {
            float eps = 0.0f;
            memcpy(&eps, op->op_params, sizeof(float));
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   eps >= 0.0f &&
                   op->src[0]->ne[0] <= INT32_MAX && op->src[0]->ne[1] <= INT32_MAX &&
                   op->src[0]->ne[2] <= INT32_MAX && op->src[0]->ne[3] <= INT32_MAX &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op);
        }
        case GGML_OP_GROUP_NORM:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->op_params[0] > 0 &&
                   op->src[0]->ne[0] <= INT32_MAX && op->src[0]->ne[1] <= INT32_MAX &&
                   op->src[0]->ne[2] <= INT32_MAX && op->src[0]->ne[3] <= INT32_MAX &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op);
        case GGML_OP_RMS_NORM:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] <= INT32_MAX && op->src[0]->ne[1] <= INT32_MAX &&
                   op->src[0]->ne[2] <= INT32_MAX && op->src[0]->ne[3] <= INT32_MAX &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->src[1]->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   ggml_sycl_strides_aligned(op);
        case GGML_OP_SCALE:
            return op->src[0] &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_nelements(op->src[0]) <= INT32_MAX;
        case GGML_OP_CONT:
            return ggml_sycl_cpy_supported(op->src[0], op);
        case GGML_OP_TRI: {
            const ggml_tensor * src0 = op->src[0];
            return src0 &&
                   src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src0, op);
        }
        case GGML_OP_SOFT_MAX: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            const ggml_tensor * src2 = op->src[2];
            return src0 &&
                   src0->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(op) &&
                   src0->ne[0] <= INT32_MAX &&
                   ggml_nrows(src0) <= INT32_MAX &&
                   (!src1 || ((src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32) &&
                              src1->nb[0] == ggml_type_size(src1->type) &&
                              ggml_sycl_strides_aligned(src1))) &&
                   (!src2 || (src2->type == GGML_TYPE_F32 && src2->nb[0] == sizeof(float)));
        }
        case GGML_OP_SOFT_MAX_BACK: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return src0 && src1 &&
                   src0->type == GGML_TYPE_F32 &&
                   src1->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(src1) &&
                   ggml_is_contiguous(op) &&
                   src0->ne[0] <= INT32_MAX &&
                   ggml_nrows(src0) <= INT32_MAX &&
                   max_bias == 0.0f;
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return ggml_sycl_rope_supported(op);
        case GGML_OP_IM2COL: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            const bool is_2D = ((const int32_t *) op->op_params)[6] == 1;
            return src0 && src1 &&
                   src1->type == GGML_TYPE_F32 &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   ggml_is_contiguous(op) &&
                   src1->nb[0] == sizeof(float) &&
                   (!is_2D || src1->nb[1] == src1->ne[0] * sizeof(float)) &&
                   ggml_sycl_strides_aligned(src1);
        }
        case GGML_OP_IM2COL_3D: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            return src0 && src1 &&
                   src1->type == GGML_TYPE_F32 &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   ggml_is_contiguous(op) &&
                   ggml_sycl_strides_aligned(src1);
        }
        case GGML_OP_UPSCALE: {
            const ggml_scale_mode mode = (ggml_scale_mode) (op->op_params[0] & 0xFF);
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   (mode == GGML_SCALE_MODE_NEAREST ||
                    mode == GGML_SCALE_MODE_BILINEAR ||
                    mode == GGML_SCALE_MODE_BICUBIC);
        }
        case GGML_OP_COL2IM_1D: {
            const int32_t s0 = ((const int32_t *) op->op_params)[0];
            const int32_t oc = ((const int32_t *) op->op_params)[1];
            return op->src[0] &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || op->type == GGML_TYPE_BF16
#endif
                   ) &&
                   op->src[0]->type == op->type &&
                   s0 > 0 && oc > 0 && op->src[0]->ne[0] % oc == 0 &&
                   ggml_nelements(op) <= INT32_MAX;
        }
        case GGML_OP_CONV_3D: {
            if (!op->src[0] || !op->src[1]) {
                return false;
            }
            const int32_t * opts = (const int32_t *) op->op_params;
            // zero kernel volume, channels or output makes the im2col GEMM degenerate (k == 0 or m == 0)
            // and MKL BLAS rejects it; let those fall back to the CPU backend
            const int64_t knl_n_total = op->src[0]->ne[0] * op->src[0]->ne[1] * op->src[0]->ne[2] * opts[9];
            const int64_t patch_total = op->ne[0] * op->ne[1] * op->ne[2] * opts[10];
            return op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   opts[11] > 0 &&
                   knl_n_total > 0 && knl_n_total <= INT32_MAX &&
                   patch_total > 0 && patch_total <= INT32_MAX;
        }
        case GGML_OP_SUM:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op) &&
                   ggml_nelements(op->src[0]) <= INT32_MAX;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op) &&
                   ggml_nelements(op->src[0]) <= INT32_MAX;
        case GGML_OP_ARGSORT:
            return ggml_sycl_argsort_supported(op);
        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) &&
                ggml_is_contiguous(op) &&
                src0->ne[0] <= INT32_MAX &&
                ggml_nrows(src0) <= INT32_MAX &&
                k > 0 && k <= src0->ne[0];
        }
        case GGML_OP_TOP_K_MASK:
            return op->src[0] && op->src[1] &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   op->src[0]->type == op->type &&
                   op->src[1]->type == GGML_TYPE_I32 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32) &&
                   (!op->src[3] || op->src[3]->type == GGML_TYPE_I32) &&
                   (!op->src[4] || op->src[4]->type == GGML_TYPE_I32) &&
                   op->nb[0] == ggml_type_size(op->type) &&
                   op->src[0]->nb[0] == ggml_type_size(op->type) &&
                   ggml_sycl_strides_aligned(op) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   (!op->src[2] || ggml_sycl_strides_aligned(op->src[2])) &&
                   (!op->src[3] || ggml_sycl_strides_aligned(op->src[3])) &&
                   (!op->src[4] || ggml_sycl_strides_aligned(op->src[4]));
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(op);
                return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0 &&
                       ggml_sycl_internal_top_k_rows_supported(op);
            }
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_1D:
            // pool2d_nchw_kernel and pool1d_ncw_kernel index src0 and dst with dense
            // ne-derived strides, never read nb[], and instantiate float only.
            return ggml_sycl_pool_supported(op);
        case GGML_OP_ACC: {
            const int32_t * params = (const int32_t *) op->op_params;
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_are_same_shape(op->src[0], op) &&
                   ggml_nelements(op) <= INT32_MAX &&
                   ggml_nelements(op->src[1]) <= INT32_MAX &&
                   params[0] >= (int32_t) sizeof(float) && params[0] % (int32_t) sizeof(float) == 0 &&
                   params[1] >= (int32_t) sizeof(float) && params[1] % (int32_t) sizeof(float) == 0 &&
                   params[2] >= (int32_t) sizeof(float) && params[2] % (int32_t) sizeof(float) == 0 &&
                   params[3] >= 0 && params[3] % (int32_t) sizeof(float) == 0;
        }
        case GGML_OP_PAD:
            return op->src[0] != nullptr &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 8) == 0 &&
                   ggml_sycl_strides_aligned(op->src[0]);
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float);
        case GGML_OP_RWKV_WKV6:
            return ggml_sycl_rwkv_wkv6_supported(op);
        case GGML_OP_RWKV_WKV7:
            return ggml_sycl_rwkv_wkv7_supported(op);
        case GGML_OP_GATED_LINEAR_ATTN:
            return ggml_sycl_gated_linear_attn_supported(op);
        case GGML_OP_GATED_DELTA_NET:
            return ggml_sycl_gated_delta_net_supported(op);
        case GGML_OP_OPT_STEP_ADAMW:
            return op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   op->src[3]->type == GGML_TYPE_F32 &&
                   op->src[4]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op->src[2]) &&
                   ggml_is_contiguous(op->src[3]) &&
                   ggml_is_contiguous(op->src[4]) &&
                   ggml_are_same_shape(op->src[0], op->src[1]) &&
                   ggml_are_same_shape(op->src[0], op->src[2]) &&
                   ggml_are_same_shape(op->src[0], op->src[3]) &&
                   ggml_nelements(op->src[4]) == 7;
        case GGML_OP_OPT_STEP_SGD:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op->src[2]) &&
                   ggml_are_same_shape(op->src[0], op->src[1]) &&
                   ggml_nelements(op->src[2]) == 2;
        case GGML_OP_SSM_CONV: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            return src0 && src1 &&
                   op->type == GGML_TYPE_F32 &&
                   src0->type == GGML_TYPE_F32 &&
                   src1->type == GGML_TYPE_F32 &&
                   src0->ne[0] == src1->ne[0] - 1 + op->ne[1] &&
                   src0->ne[1] == src1->ne[1] &&
                   op->ne[0] == src0->ne[1] &&
                   op->ne[2] == src0->ne[2] &&
                   src0->nb[0] == sizeof(float) &&
                   src0->nb[1] % sizeof(float) == 0 &&
                   src0->nb[2] % sizeof(float) == 0 &&
                   src1->nb[0] == sizeof(float) &&
                   src1->nb[1] % sizeof(float) == 0 &&
                   op->nb[0] == sizeof(float) &&
                   op->nb[1] % sizeof(float) == 0 &&
                   op->nb[2] % sizeof(float) == 0;
        }
        case GGML_OP_ROLL: {
            const ggml_tensor * src0 = op->src[0];
            if (!src0 || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                src0->nb[0] != sizeof(float) || !ggml_is_contiguous(op) ||
                !ggml_sycl_strides_aligned(src0) || ggml_nelements(op) > INT32_MAX) {
                return false;
            }
            const int64_t max_src_off =
                (op->ne[0] - 1) +
                (op->ne[1] - 1) * (int64_t) (src0->nb[1] / sizeof(float)) +
                (op->ne[2] - 1) * (int64_t) (src0->nb[2] / sizeof(float)) +
                (op->ne[3] - 1) * (int64_t) (src0->nb[3] / sizeof(float));
            return max_src_off <= INT32_MAX;
        }
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= INT32_MAX;
        case GGML_OP_SSM_SCAN: {
            const ggml_tensor * src0 = op->src[0];
            const ggml_tensor * src1 = op->src[1];
            const ggml_tensor * src2 = op->src[2];
            const ggml_tensor * src3 = op->src[3];
            const ggml_tensor * src4 = op->src[4];
            const ggml_tensor * src5 = op->src[5];
            const ggml_tensor * src6 = op->src[6];
            const int64_t k_ssm = ggml_get_op_params_i32(op, 0);
            if (!src0 || !src1 || !src2 || !src3 || !src4 || !src5 || !src6 ||
                src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
                src2->type != GGML_TYPE_F32 || src3->type != GGML_TYPE_F32 ||
                src4->type != GGML_TYPE_F32 || src5->type != GGML_TYPE_F32 ||
                src6->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            const int64_t d_state  = src0->ne[0];
            const int64_t head_dim = src0->ne[1];
            const int64_t n_head   = src1->ne[1];
            const int64_t n_group  = src4->ne[1];
            const int64_t n_s      = src1->ne[3];
            return (d_state == 128 || d_state == 256) &&
                   head_dim % WARP_SIZE == 0 &&
                   (n_head * head_dim) % (d_state / WARP_SIZE) == 0 &&
                   n_group > 0 && n_head % n_group == 0 &&
                   src3->ne[0] == 1 && k_ssm >= 1 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   src1->nb[0] == sizeof(float) && src1->nb[1] == src1->ne[0] * sizeof(float) &&
                   src1->nb[2] % sizeof(float) == 0 && src1->nb[3] % sizeof(float) == 0 &&
                   src2->nb[0] == sizeof(float) &&
                   src2->nb[1] % sizeof(float) == 0 && src2->nb[2] % sizeof(float) == 0 &&
                   src3->nb[1] == sizeof(float) &&
                   src4->nb[0] == sizeof(float) && src4->nb[1] == src4->ne[0] * sizeof(float) &&
                   src4->nb[2] % sizeof(float) == 0 && src4->nb[3] % sizeof(float) == 0 &&
                   src5->nb[0] == sizeof(float) && src5->nb[1] == src5->ne[0] * sizeof(float) &&
                   src5->nb[2] % sizeof(float) == 0 && src5->nb[3] % sizeof(float) == 0 &&
                   src6->nb[0] == sizeof(int32_t) &&
                   src0->nb[2] <= INT32_MAX && src0->nb[3] <= INT32_MAX &&
                   src1->nb[2] <= INT32_MAX && src1->nb[3] <= INT32_MAX &&
                   src2->nb[1] <= INT32_MAX && src2->nb[2] <= INT32_MAX &&
                   src4->nb[2] <= INT32_MAX && src4->nb[3] <= INT32_MAX &&
                   src5->nb[2] <= INT32_MAX && src5->nb[3] <= INT32_MAX &&
                   ggml_nelements(src1) + k_ssm * d_state * head_dim * n_head * n_s == ggml_nelements(op);
        }
        case GGML_OP_FILL:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   ggml_is_contiguous(op);
        case GGML_OP_CUMSUM:
            return op->src[0] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op);
        case GGML_OP_DIAG:
            return ggml_sycl_diag_supported(op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_sycl_strides_aligned(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   ggml_are_same_shape(op->src[0], op->src[1]) &&
                   ggml_is_scalar(op);
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return op->src[0] && op->src[1] && op->src[2] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_scalar(op->src[0]) &&
                   ggml_sycl_strides_aligned(op->src[1]) &&
                   ggml_sycl_strides_aligned(op->src[2]) &&
                   ggml_sycl_strides_aligned(op) &&
                   ggml_are_same_shape(op->src[1], op->src[2]) &&
                   ggml_are_same_shape(op->src[1], op);
        case GGML_OP_SOLVE_TRI:
            return op->src[0] && op->src[1] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op) &&
                   op->src[0]->ne[0] <= SYCL_SOLVE_TRI_MAX_N &&
                   op->src[1]->ne[0] <= SYCL_SOLVE_TRI_MAX_K;
        case GGML_OP_FLASH_ATTN_EXT:
            // dense bias is not supported
            return (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op)) && ggml_sycl_flash_attn_ext_supported(device, op);
        default:
            return false;
    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    bool res = do_ggml_backend_sycl_device_supports_op(dev, op);
    GGML_SYCL_DEBUG("[SYCL] call %s op->op=%s op->type=%s -> %s\n", __func__, ggml_op_name(op->op),
                    ggml_type_name(op->type), res ? "true" : "false");
    return res;
}

static bool ggml_backend_sycl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name != ggml_backend_sycl_buffer_type_get_name) {
        return false;
    }
    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return buft_ctx->device == sycl_ctx->device;
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_sycl_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return get_op_batch_size(op) >= sycl_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t
ggml_backend_sycl_device_event_new(ggml_backend_dev_t dev) {

#ifdef GGML_SYCL_NO_PEER_COPY
    return nullptr;
#else
  sycl::event *event_ptr = new sycl::event();

  return new ggml_backend_event{
      /* .device = */ dev,
      /* .context = */ event_ptr,
  };
#endif
}

static void ggml_backend_sycl_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  if (event == nullptr) {
    return;
  }

  if (event->context != nullptr) {
    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
    delete sycl_event;
    event->context = nullptr;
  }

  delete event;
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


static void ggml_backend_sycl_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);

  sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
  SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static const ggml_backend_device_i ggml_backend_sycl_device_interface = {
    /* .get_name                = */ ggml_backend_sycl_device_get_name,
    /* .get_description         = */ ggml_backend_sycl_device_get_description,
    /* .get_memory              = */ ggml_backend_sycl_device_get_memory,
    /* .get_type                = */ ggml_backend_sycl_device_get_type,
    /* .get_props               = */ ggml_backend_sycl_device_get_props,
    /* .init_backend            = */ ggml_backend_sycl_device_init,
    /* .get_buffer_type         = */ ggml_backend_sycl_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_sycl_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ ggml_backend_sycl_device_buffer_from_host_ptr,
    /* .supports_op             = */ ggml_backend_sycl_device_supports_op,
    /* .supports_buft           = */ ggml_backend_sycl_device_supports_buft,
    /* .offload_op              = */ ggml_backend_sycl_device_offload_op,
    /* .event_new               = */ ggml_backend_sycl_device_event_new,
    /* .event_free              = */ ggml_backend_sycl_device_event_free,
    /* .event_synchronize       = */ ggml_backend_sycl_device_event_synchronize,
};

// backend reg

struct ggml_backend_sycl_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_sycl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_SYCL_NAME;
}

static size_t ggml_backend_sycl_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_sycl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// ==========================================================================
// Tensor parallelism (--split-mode tensor) for the SYCL backend.
//
// The meta-backend invokes these three entry points via get_proc_address:
//   * ggml_backend_sycl_comm_init             - one-time per-graph setup
//   * ggml_backend_sycl_comm_allreduce_tensor - per-allreduce step
//   * ggml_backend_sycl_comm_free             - tear-down
//
// For N=2 (dual-GPU), this is a degenerate ring allreduce with dual paths
// chosen by tensor size:
//
//   * Small (nelem < 32K): FP32 direct memcpy + per-device ADD
//     kernel. The kernel depends_on() its corresponding memcpy event
//     so it doesn't read partial data. Both devices run in parallel.
//
//   * Large (nelem >= 32K): BF16-compressed. Each device compresses
//     its FP32 partial to BF16 locally, cross-device memcpys
//     to the peer (half the PCI bandwidth), where it is decompressed
//     and added into the local FP32 partial. 6 SYCL submissions per
//     allreduce (2 compress + 2 memcpy + 2 decompress-add) vs the
//     4 for the small path, but the bandwidth saving > 6 GB/s PCIe x 2
//     dominates for larger tensors.
//
// Storage: A persistent uint8_t buffer per device, sized to
// 4 * nelem bytes. Both paths reinterpret the same bytes (small path
// as nelem floats; large path as outbox + inbox = 2*nelem uint16_t
// each, using the full 4*nelem byte budget either way). Single
// alloc+free per device makes the buffer's lifetime the pool's whole
// story: with no second tenant, no free can interleave and hand this
// range to someone else under a reader that has not finished -- a
// discipline ggml_sycl_pool_vmm's free list does not have, since it
// takes frees in any order and never learns whether submitted work
// is done.
//
// For non-(N=2 FP32 contiguous) cases, comm_init or comm_allreduce_tensor
// returns null/false, causing the meta-backend to use its generic
// butterfly all-reduce fallback.
// ==========================================================================

// Result of an async exchange: per-device event signalling that this device's H2D into its dst has
// completed. The allreduce submits its add kernels with depends_on() on these.
// The fast path currently host-waits on D2H completion (Step 2) as a workaround for the Intel event-leak
// bug; the returned events keep the adds ordered and make a future wait-free interlock a one-line change.
struct ggml_sycl_comm_xchg {
    sycl::event e[2]; // [0] = q0 side done, [1] = q1 side done
    int fast = 0;
};

struct ggml_backend_sycl_comm_context {
    std::vector<ggml_backend_t> backends;
    // ONE persistent per-device byte buffer, 4*nelem bytes.  Both the
    // FP32 small-tensor path and the BF16 large-tensor path share it
    // by reinterpreting.
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf0;
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf1;
    int64_t buf_nelem = 0;

    // Pinned host staging. The FAST path (shared SYCL context, Linux) uses a ring of XCHG_SLOTS
    // slots per direction: allreduce calls are strictly serial on the host thread, but
    // the host may run up to a full layer ahead of the GPUs, so a slot can be reused (D2H write)
    // while the peer's H2D read from K-1 calls ago is still in flight. Each slot therefore carries
    // marker events recorded on the PEER queue after its last read; reuse waits on them device-side
    // (no host block, ~free when complete). The SLOW path (separate contexts / Windows) uses only
    // slot 0: its host waits already serialize reuse, and it must keep the original single-pair +
    // host_in topology (own-context-only DMA invariant — see ggml_sycl_comm_exchange).
    static constexpr int XCHG_SLOTS = 4;
    struct xchg_slot {
        sycl::event read_done_by_q0; // q1's D2H write of host_out[1][s] must wait for this
        sycl::event read_done_by_q1; // q0's D2H write of host_out[0][s] must wait for this
        bool armed[2] = { false, false }; // [0]: read_done_by_q0 recorded, [1]: read_done_by_q1
    };
    uint8_t * host_out[2][XCHG_SLOTS] = {};
    xchg_slot slots[XCHG_SLOTS];
    int       next_slot  = 0;

    // only used by the slow 4-buffer path (separate SYCL contexts / Windows)
    uint8_t * host_in[2]  = { nullptr, nullptr };
    size_t    host_bytes  = 0; // per-slot size; all allocated slots are equal

    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    using exchange_fn_t = ggml_sycl_comm_xchg (*)(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                       void * dst0, const void * src1, void * dst1, const void * src0,
                                       size_t nbytes);
    exchange_fn_t comm_exchange = nullptr; // Moves same context check out of hot path; tests only once

    void free_host() {
        for (int i = 0; i < 2; ++i) {
            const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
            for (int s = 0; s < XCHG_SLOTS; ++s) {
                if (host_out[i][s]) { sycl::free(host_out[i][s], sctx); host_out[i][s] = nullptr;
                }
            }
            if (host_in[i]) { sycl::free(host_in[i], sctx); host_in[i] = nullptr; }
        }
        for (auto & sl : slots) { sl.armed[0] = false; sl.armed[1] = false; }
        next_slot  = 0;
        host_bytes = 0;
    }
};

// dst0 <- src1 and dst1 <- src0 through pinned host memory. Async: returns the per-device H2D
// completion events instead of waiting on them. The caller submits dependent work with
// depends_on(); in-order queues already order same-queue work, so that is a no-op today but keeps
// the code correct if the exchange moves to a dedicated comm queue later.
// NOTE: only selected by comm_init when both backends share one SYCL context — cross-buffer DMA
// (q0 reading host_out[1][s]) relies on that. Do not use this function for separate contexts.
static ggml_sycl_comm_xchg ggml_sycl_comm_exchange_fast(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                             void * dst0, const void * src1, void * dst1, const void * src0,
                                             size_t nbytes) {
    // Reallocate host buffers if they are too small. Drain both queues first: in-flight work may
    // still reference slots from up to XCHG_SLOTS-1 calls ago.
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        for (int s = 0; s < ggml_backend_sycl_comm_context::XCHG_SLOTS; ++s) {
            comm->host_out[0][s] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
            comm->host_out[1][s] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        }
        GGML_ASSERT(comm->host_out[0][0] && comm->host_out[0][ggml_backend_sycl_comm_context::XCHG_SLOTS - 1]);
        GGML_ASSERT(comm->host_out[1][0] && comm->host_out[1][ggml_backend_sycl_comm_context::XCHG_SLOTS - 1]);
        comm->host_bytes = nbytes;
    }

    const int s = comm->next_slot;
    comm->next_slot = (comm->next_slot + 1) % ggml_backend_sycl_comm_context::XCHG_SLOTS;

    // Reuse guard: wait device-side for the peer's last read of this slot's buffers. ~Free when the
    // marker is already complete; otherwise just a dependency edge. No host blocking.
    if (comm->slots[s].armed[1]) {
        q0->ext_oneapi_submit_barrier({ comm->slots[s].read_done_by_q1 }); // before q0 D2H-writes host_out[0][s]
    }
    if (comm->slots[s].armed[0]) {
        q1->ext_oneapi_submit_barrier({ comm->slots[s].read_done_by_q0 }); // before q1 D2H-writes host_out[1][s]
    }

    // Step 1: Concurrently copy from GPUs into host buffers (Asynchronous)
    sycl::event e_d2h_0 = q0->memcpy(comm->host_out[0][s], src0, nbytes);
    sycl::event e_d2h_1 = q1->memcpy(comm->host_out[1][s], src1, nbytes);

#if 1 // Remove hot-path checks
    // Step 2: Interlock - host-wait on both D2H completions before the cross-upload. The
    // device-side form (ext_oneapi_submit_barrier on the peer's memcpy events) leaks L0 events
    // on current Intel runtimes (zeEventCreate/Destroy imbalance, reported to Intel); no-arg
    // marker barriers are clean and are used for the slot reuse guards below.
    e_d2h_0.wait();
    e_d2h_1.wait();
#else
    // Step 2: Asynchronous Barrier Interlocking (NO HOST BLOCKING), wait() causes MTP conflicts
    // Pending Intel oneAPI bug report resolution:
    // ext_oneapi_submit_barrier() has slow memory leak - verified out of tree with 100,000 iteration loop
    //      zeEventCreate = 400007 \--->    zeEventDestroy = 200007 ---> LEAK = 200000
    // https://github.com/oneapi-src/level-zero/issues/556
    q0->ext_oneapi_submit_barrier({e_d2h_1}); // q0 waits for q1's device-to-host copy
    q1->ext_oneapi_submit_barrier({e_d2h_0}); // q1 waits for q0's device-to-host copy
#endif

    // Step 3: Cross-upload directly from the opposing host buffer.
    sycl::event e_h2d_0 = q0->memcpy(dst0, comm->host_out[1][s], nbytes); // q0 pulls from host_out[1]
    sycl::event e_h2d_1 = q1->memcpy(dst1, comm->host_out[0][s], nbytes); // q1 pulls from host_out[0]

    // Step 4: Record peer-consumed markers for the next reuse of this slot. Zero-cost queue
    // markers; in-order placement puts them after the H2D reads above.
    comm->slots[s].read_done_by_q0 = q0->ext_oneapi_submit_barrier();
    comm->slots[s].armed[0]        = true;
    comm->slots[s].read_done_by_q1 = q1->ext_oneapi_submit_barrier();
    comm->slots[s].armed[1]        = true;

    return { e_h2d_0, e_h2d_1, 1 };
}

// dst0 <- src1 and dst1 <- src0 through pinned host memory. Separate-SYCL-contexts / Windows
// fallback. Invariant — do not "simplify": each queue only ever DMAs to/from buffers allocated in
// ITS OWN SYCL context; cross-context data movement happens exclusively via host std::memcpy. On
// Windows (and some separate-context systems) a queue touching another context's USM-host buffer
// crashes, which is why this 4-buffer path exists at all (see comm_init). The D2H side therefore
// still blocks the host (no device-side cross-queue wait across contexts); only the H2D events are
// returned. Pinned footprint is unchanged from the original: 1 pair + host_in, slot 0.
static ggml_sycl_comm_xchg ggml_sycl_comm_exchange(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                        void * dst0, const void * src1, void * dst1, const void * src0,
                                        size_t nbytes) {
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        // single pair only: this path's host waits below already serialize reuse, so the fast-path
        // ring is not needed here (and would waste 4x pinned memory on Windows)
        comm->host_out[0][0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[1][0] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        comm->host_in[0]     = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_in[1]     = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        GGML_ASSERT(comm->host_out[0][0] && comm->host_in[0] && comm->host_out[1][0] && comm->host_in[1]);
        comm->host_bytes = nbytes;
    }

    sycl::event e0 = q0->memcpy(comm->host_out[0][0], src0, nbytes); // q0 ctx -> q0-ctx buffer
    sycl::event e1 = q1->memcpy(comm->host_out[1][0], src1, nbytes); // q1 ctx -> q1-ctx buffer
    // host wait also drains each queue's previous H2D read of its host_in[], so the std::memcpy
    // below cannot race a stale consumer (in-order queues)
    e0.wait();
    e1.wait();
    std::memcpy(comm->host_in[0], comm->host_out[1][0], nbytes); // host: q1-ctx buf -> q0-ctx buf
    std::memcpy(comm->host_in[1], comm->host_out[0][0], nbytes); // host: q0-ctx buf -> q1-ctx buf
    sycl::event e_h2d_0 = q0->memcpy(dst0, comm->host_in[0], nbytes); // q0 ctx <- q0-ctx buffer
    sycl::event e_h2d_1 = q1->memcpy(dst1, comm->host_in[1], nbytes); // q1 ctx <- q1-ctx buffer

    return { e_h2d_0, e_h2d_1, 0 };
}

void * ggml_backend_sycl_comm_init(ggml_backend_t * backends, size_t n_backends) try {
    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_sycl(backends[i])) {
            return nullptr;
        }
    }

    // Initial version: N=2 only. For N!=2, returning null makes the
    // meta-backend skip this backend-specific allreduce entirely.
    if (n_backends != 2) {
        return nullptr;
    }

    auto * ctx = new ggml_backend_sycl_comm_context;
    ctx->backends.assign(backends, backends + n_backends);
    auto * sctx0 = (ggml_backend_sycl_context *) backends[0]->context;
    auto * sctx1 = (ggml_backend_sycl_context *) backends[1]->context;
    ctx->buf0 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx0->pool());
    ctx->buf1 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx1->pool());

#if defined(_WIN32) || defined(_WIN64) // Not supported on Windows
    ctx->comm_exchange = ggml_sycl_comm_exchange;
#else
    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    ctx->comm_exchange = (g_ggml_sycl_enable_commu_fast && sctx0->stream()->get_context() == sctx1->stream()->get_context())
                       ? ggml_sycl_comm_exchange_fast
                       : ggml_sycl_comm_exchange;
#endif
    return ctx;
}
catch (const sycl::exception &) { return nullptr; }
catch (...)                     { return nullptr; }

void ggml_backend_sycl_comm_free(void * comm_ctx_v) {
    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    if (comm_ctx == nullptr) {
        return;
    }

    // Sync both per-device queues so the pool_alloc destructors don't
    // return memory still in use by the last kernel.
    if (comm_ctx->backends.size() == 2) {
        auto * sctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
        auto * sctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
        try {
            sctx0->stream()->wait();
            sctx1->stream()->wait();
            comm_ctx->free_host();
        } catch (...) { /* best effort during shutdown */ }
    }

    delete comm_ctx;
}

bool ggml_backend_sycl_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) try {
    if (comm_ctx_v == nullptr) {
        return false;
    }

    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->backends.size();

    // Fast path: N=2, F32/F16, contiguous, matching shapes.
    if (n_backends != 2) {
        return false;
    }
    // Accept F32 or F16 inputs natively (types must match). F16 takes the
    // direct 2-byte memcpy + add path below; other types return false so the
    // meta-backend uses its generic all-reduce.
    if (tensors[0]->type != tensors[1]->type) {
        return false;
    }
    if (tensors[0]->type != GGML_TYPE_F32 && tensors[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(tensors[0]) || !ggml_is_contiguous(tensors[1])) {
        return false;
    }
    if (ggml_nelements(tensors[0]) != ggml_nelements(tensors[1])) {
        return false;
    }

    const int64_t nelem  = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0) {
        return true;
    }

    auto * ctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
    auto * ctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
    queue_ptr q0 = ctx0->stream();
    queue_ptr q1 = ctx1->stream();

    // Zero tensors skipped due to a zero-sized slice before reducing (matches CUDA/fallback behavior).
    const bool compute0 = (tensors[0]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    const bool compute1 = (tensors[1]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    if (!compute0 && !compute1) {
        q0->memset(tensors[0]->data, 0, nbytes);
        q1->memset(tensors[1]->data, 0, nbytes);
        return true;
    }
    if (!compute0) {
        q0->memset(tensors[0]->data, 0, nbytes);
    }
    if (!compute1) {
        q1->memset(tensors[1]->data, 0, nbytes);
    }

    // Grow per-device byte buffers if needed (4 * nelem bytes each).
    // Rare (size growth); drain first so an in-flight H2D cannot still reference the old allocation.
    if (comm_ctx->buf_nelem < nelem) {
        q0->wait();
        q1->wait();
        comm_ctx->buf0->realloc(nelem * 4);
        comm_ctx->buf1->realloc(nelem * 4);
        comm_ctx->buf_nelem = nelem;
    }
    uint8_t * buf0 = comm_ctx->buf0->get();
    uint8_t * buf1 = comm_ctx->buf1->get();

    // The exchange returns per-device H2D completion events. The add kernels below depend
    // on them; in-order queues already order same-queue work, so this only matters if the exchange
    // later moves to a dedicated comm queue.
    // The fast path currently host-waits on D2H completion (Step 2) as a workaround for the Intel event-leak
    // bug; the returned events keep the adds ordered and make a future wait-free interlock a one-line change.
    // https://github.com/oneapi-src/level-zero/issues/556

    // F16 native path: direct 2-byte cross-device copy + add, skipping the
    // F32 round-trip the meta-backend fallback would force. The devices are in separate SYCL
    // contexts (a raw peer-USM q->memcpy would be a silent no-op), so copies go through host memory.
    if (tensors[0]->type == GGML_TYPE_F16) {
        sycl::half * f16_out0 = (sycl::half *) tensors[0]->data;
        sycl::half * f16_out1 = (sycl::half *) tensors[1]->data;
        sycl::half * f16_tmp0 = (sycl::half *) buf0;
        sycl::half * f16_tmp1 = (sycl::half *) buf1;

        ggml_sycl_comm_xchg x = comm_ctx->comm_exchange(comm_ctx, q0, q1, f16_tmp0, tensors[1]->data, f16_tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            if (x.fast) { h.depends_on(x.e[0]); }
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out0[i] = (sycl::half) ((float) f16_out0[i] + (float) f16_tmp0[i]);
            });
        });
        q1->submit([&](sycl::handler & h) {
            if (x.fast) { h.depends_on(x.e[1]); }
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out1[i] = (sycl::half) ((float) f16_out1[i] + (float) f16_tmp1[i]);
            });
        });
        return true;
    }

    float * out0 = (float *) tensors[0]->data;
    float * out1 = (float *) tensors[1]->data;

    // BF16 threshold: above this, the PCIe savings from halving the
    // cross-device bytes outweigh the 2 extra compress kernels.
    // Below: stay on the FP32 fast path.  Threshold mirrors the CUDA
    // NCCL allreduce pattern for n_backends=2.
    static constexpr int64_t BF16_THRESHOLD = 32768;

    if (nelem < BF16_THRESHOLD) {
        // FP32 small path: exchange + one add kernel per device.
        float * tmp0 = (float *) buf0;
        float * tmp1 = (float *) buf1;

        ggml_sycl_comm_xchg x = comm_ctx->comm_exchange(comm_ctx, q0, q1, tmp0, tensors[1]->data, tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            if (x.fast) { h.depends_on(x.e[0]); }
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out0[i] += tmp0[i];
            });
        });
        q1->submit([&](sycl::handler & h) {
            if (x.fast) { h.depends_on(x.e[1]); }
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out1[i] += tmp1[i];
            });
        });
        return true;
    }

    // BF16 large path: 6 SYCL submissions per allreduce, halving cross-device
    // bytes using round-to-nearest-even (matching ggml_compute_fp32_to_bf16) and
    // adding both compressed halves in the same order on both devices so replicas
    // stay bit-identical.
    auto fp32_to_bf16_rte = [](float f) -> uint16_t {
        const uint32_t u = sycl::bit_cast<uint32_t>(f);
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            return (uint16_t) ((u >> 16) | 64);
        }
        return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
    };

    uint16_t * outbox0 = (uint16_t *) buf0;
    uint16_t * inbox0  = outbox0 + nelem;
    uint16_t * outbox1 = (uint16_t *) buf1;
    uint16_t * inbox1  = outbox1 + nelem;

    // Phase A: compress each device's local partial in parallel.
    q0->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox0[i] = fp32_to_bf16_rte(out0[i]);
    });

    q1->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox1[i] = fp32_to_bf16_rte(out1[i]);
    });

    // Phase B: exchange the compressed bytes (in-order queues keep this after the compress kernels).
    const size_t bf16_bytes = nelem * sizeof(uint16_t);
    ggml_sycl_comm_xchg x = comm_ctx->comm_exchange(comm_ctx, q0, q1, inbox0, outbox1, inbox1, outbox0, bf16_bytes);

    // Phase C: decompress and add device0 + device1 in canonical order on both devices.
    q0->submit([&](sycl::handler & h) {
        if (x.fast) { h.depends_on(x.e[0]); }
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out0[i] = sycl::bit_cast<float>(((uint32_t) outbox0[i]) << 16)
                    + sycl::bit_cast<float>(((uint32_t) inbox0[i]) << 16);
        });
    });

    q1->submit([&](sycl::handler & h) {
        if (x.fast) { h.depends_on(x.e[1]); }
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out1[i] = sycl::bit_cast<float>(((uint32_t) inbox1[i]) << 16)
                    + sycl::bit_cast<float>(((uint32_t) outbox1[i]) << 16);
        });
    });

    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

static void *ggml_backend_sycl_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    GGML_UNUSED(reg);

    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_sycl_split_buffer_type;
    }

    // Tensor parallelism (--split-mode tensor) entry points.
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_sycl_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_sycl_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_sycl_get_fusion_fires") == 0) {
        return (void *)ggml_backend_sycl_get_fusion_fires;
    }

    // SYCL doesn't support registering host memory, left here for reference
    // "ggml_backend_register_host_buffer"
    // "ggml_backend_unregister_host_buffer"
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_sycl_reg_interface = {
    /* .get_name          = */ ggml_backend_sycl_reg_get_name,
    /* .get_device_count  = */ ggml_backend_sycl_reg_get_device_count,
    /* .get_device        = */ ggml_backend_sycl_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_sycl_reg_get_proc_address,
};


// backend registry

ggml_backend_reg_t ggml_backend_sycl_reg() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_reg\n");
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_check_sycl();
            ggml_backend_sycl_reg_context * ctx = new ggml_backend_sycl_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_sycl_info().device_count; i++) {
                ggml_backend_sycl_device_context * dev_ctx = new ggml_backend_sycl_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_SYCL_NAME + std::to_string(i);

                ggml_sycl_set_device(i);

                dpct::device_info prop;
                SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
                    prop, dpct::dev_mgr::instance().get_device(i))));

                dev_ctx->description = prop.get_name();
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface       = */ ggml_backend_sycl_device_interface,
                    /* .reg         = */ &reg,
                    /* .context     = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_sycl_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

static void set_device_active(int device) {
    ggml_sycl_device_info & info = ggml_sycl_info();
    info.devices[device].active = true;
    int cnt = 0;
    for (int i = 0; i < info.device_count; i++) {
        if (info.devices[i].active)
            cnt++;
    }
    info.active_device_count = cnt;
}

ggml_backend_t ggml_backend_sycl_init(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_init. device=%d\n", device);
    ggml_check_sycl();

    check_allow_gpu_index(device);

    ggml_backend_sycl_context * ctx = new ggml_backend_sycl_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return nullptr;
    };

    set_device_active(device);
    ggml_sycl_dpas_check(device);
    ggml_backend_t sycl_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_sycl_guid(),
        /* .iface   = */ ggml_backend_sycl_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), device),
        /* .context = */ ctx
    };

    return sycl_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_sycl_reg)
