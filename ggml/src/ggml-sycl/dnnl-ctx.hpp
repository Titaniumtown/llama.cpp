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

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <utility>

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

struct ggml_sycl_sdpa_cache;
struct ggml_sycl_sdpa_cache_deleter {
    void operator()(ggml_sycl_sdpa_cache * p) const;
};

struct ggml_sycl_dnnl_matmul_key {
    const sycl::queue * q;
    dnnl_dim_t          m;
    dnnl_dim_t          n;
    dnnl_dim_t          k;
    int                 at;
    int                 bt;
    int                 ct;
    dnnl_dim_t          stra0;
    dnnl_dim_t          stra1;
    dnnl_dim_t          stra2;
    dnnl_dim_t          strb0;
    dnnl_dim_t          strb1;
    dnnl_dim_t          strb2;
    dnnl_dim_t          batches_a;
    dnnl_dim_t          batches_b;
    dnnl_dim_t          eff_ldc;

    bool operator==(const ggml_sycl_dnnl_matmul_key & o) const {
        return q == o.q && m == o.m && n == o.n && k == o.k &&
               at == o.at && bt == o.bt && ct == o.ct &&
               stra0 == o.stra0 && stra1 == o.stra1 && stra2 == o.stra2 &&
               strb0 == o.strb0 && strb1 == o.strb1 && strb2 == o.strb2 &&
               batches_a == o.batches_a && batches_b == o.batches_b && eff_ldc == o.eff_ldc;
    }
};

struct ggml_sycl_dnnl_matmul_key_hash {
    size_t operator()(const ggml_sycl_dnnl_matmul_key & k) const noexcept {
        auto mix = [](size_t h, uint64_t v) noexcept -> size_t {
            h ^= (size_t) (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            return h;
        };
        size_t h = (size_t) k.q;
        h = mix(h, (uint64_t) k.m);
        h = mix(h, (uint64_t) k.n);
        h = mix(h, (uint64_t) k.k);
        h = mix(h, (uint64_t) k.at);
        h = mix(h, (uint64_t) k.bt);
        h = mix(h, (uint64_t) k.ct);
        h = mix(h, (uint64_t) k.stra0);
        h = mix(h, (uint64_t) k.stra1);
        h = mix(h, (uint64_t) k.stra2);
        h = mix(h, (uint64_t) k.strb0);
        h = mix(h, (uint64_t) k.strb1);
        h = mix(h, (uint64_t) k.strb2);
        h = mix(h, (uint64_t) k.batches_a);
        h = mix(h, (uint64_t) k.batches_b);
        h = mix(h, (uint64_t) k.eff_ldc);
        return h;
    }
};

struct ggml_sycl_dnnl_matmul_entry {
    dnnl::memory::desc a_md;
    dnnl::memory::desc b_md;
    dnnl::memory::desc c_md;
    dnnl::memory::desc scratchpad_md;
    dnnl::matmul       prim;
    size_t             scratchpad_size = 0;
};

struct ggml_sycl_dnnl_ctx {
    // Declare engine_map before stream_map, sdpa_cache, and matmul caches/args so they destroy before engines.
    std::unordered_map<sycl::queue *, dnnl::engine> engine_map;
    std::unordered_map<sycl::queue *, dnnl::stream> stream_map;
    std::unique_ptr<ggml_sycl_sdpa_cache, ggml_sycl_sdpa_cache_deleter> sdpa_cache;

    static constexpr size_t MATMUL_CACHE_CAPACITY = 512;
    using matmul_lru_list = std::list<std::pair<ggml_sycl_dnnl_matmul_key, ggml_sycl_dnnl_matmul_entry>>;
    matmul_lru_list matmul_lru;
    std::unordered_map<ggml_sycl_dnnl_matmul_key, matmul_lru_list::iterator, ggml_sycl_dnnl_matmul_key_hash> matmul_cache;
    std::unordered_map<int, dnnl::memory> matmul_args;
    uint64_t matmul_cache_hits   = 0;
    uint64_t matmul_cache_misses = 0;

    ~ggml_sycl_dnnl_ctx() {
        if (matmul_cache_hits > 0 || matmul_cache_misses > 0) {
            GGML_SYCL_DEBUG("[SYCL][DNNL] matmul cache summary: hits=%llu misses=%llu entries=%zu\n",
                            (unsigned long long) matmul_cache_hits,
                            (unsigned long long) matmul_cache_misses,
                            matmul_cache.size());
        }
        matmul_args.clear();
        matmul_cache.clear();
        matmul_lru.clear();
    }

    const ggml_sycl_dnnl_matmul_entry * lookup_matmul(const ggml_sycl_dnnl_matmul_key & key) {
        auto it = matmul_cache.find(key);
        if (it == matmul_cache.end()) {
            return nullptr;
        }
        if (it->second != matmul_lru.begin()) {
            matmul_lru.splice(matmul_lru.begin(), matmul_lru, it->second);
        }
        ++matmul_cache_hits;
        return &it->second->second;
    }

    const ggml_sycl_dnnl_matmul_entry * insert_matmul(const ggml_sycl_dnnl_matmul_key & key,
                                                      ggml_sycl_dnnl_matmul_entry && entry) {
        GGML_ASSERT(matmul_cache.find(key) == matmul_cache.end());
        matmul_lru.emplace_front(key, std::move(entry));
        try {
            const bool inserted = matmul_cache.emplace(matmul_lru.front().first, matmul_lru.begin()).second;
            GGML_ASSERT(inserted);
        } catch (...) {
            matmul_lru.pop_front();
            throw;
        }
        while (matmul_cache.size() > MATMUL_CACHE_CAPACITY) {
            matmul_cache.erase(matmul_lru.back().first);
            matmul_lru.pop_back();
        }
        ++matmul_cache_misses;
        return &matmul_lru.front().second;
    }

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
