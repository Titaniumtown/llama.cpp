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

#ifndef GGML_SYCL_DNNL_CTX_HPP
#define GGML_SYCL_DNNL_CTX_HPP

#include "common.hpp"

#if GGML_SYCL_DNNL

#include <memory>
#include <unordered_map>

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

struct ggml_sycl_sdpa_cache;
struct ggml_sycl_sdpa_cache_deleter {
    void operator()(ggml_sycl_sdpa_cache * p) const;
};

struct ggml_sycl_dnnl_ctx {
    // Declare engine_map before stream_map and sdpa_cache so streams and SDPA caches destroy before engines.
    std::unordered_map<sycl::queue *, dnnl::engine> engine_map;
    std::unordered_map<sycl::queue *, dnnl::stream> stream_map;
    std::unique_ptr<ggml_sycl_sdpa_cache, ggml_sycl_sdpa_cache_deleter> sdpa_cache;

    dnnl::engine make_engine(sycl::queue * q) {
        sycl::device dev = q->get_device();
        sycl::context ctx = q->get_context();
        return dnnl::sycl_interop::make_engine(dev, ctx);
    }

    dnnl::engine engine_dnnl(sycl::queue * qptr) {
        auto it = engine_map.find(qptr);
        if (it == engine_map.end()) {
            auto eng = make_engine(qptr);
            engine_map[qptr] = eng;
            return eng;
        }
        return it->second;
    }

    dnnl::stream stream_dnnl(sycl::queue * qptr) {
        auto it = stream_map.find(qptr);
        if (it == stream_map.end()) {
            auto eng = engine_dnnl(qptr);
            auto stream = dnnl::sycl_interop::make_stream(eng, *qptr);
            stream_map[qptr] = stream;
            return stream;
        }
        return it->second;
    }
};

#endif // GGML_SYCL_DNNL

#endif // GGML_SYCL_DNNL_CTX_HPP
