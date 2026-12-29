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

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl-ctx.hpp"
#include "dpas-eu-repair.hpp"

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    // oneDNN's f16 and bf16 GEMM is wrong when a or b does not start on a 4-byte boundary, read such an operand from a copy
    static const void * align_operand(const void * p, dt t, dnnl_dim_t n_elements, ggml_sycl_pool_alloc<uint16_t> & copy, const queue_ptr & q) {
        if ((t != dt::f16 && t != dt::bf16) || (uintptr_t) p % 4 == 0) {
            return p;
        }
        copy.alloc((size_t) n_elements);
        q->memcpy(copy.get(), p, (size_t) n_elements * sizeof(uint16_t));
        return copy.get();
    }

    static void gemm(ggml_backend_sycl_context & ctx, dnnl_dim_t m, dnnl_dim_t n, dnnl_dim_t k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b,
        dnnl_dim_t ldc = 0) {

        auto & dnnl_ctx = ctx.dnnl();
        auto stream = dnnl_ctx.stream_dnnl(q);
        auto eng = dnnl_ctx.engine_dnnl(q);

        ggml_sycl_pool_alloc<uint16_t> a_copy(ctx.pool());
        ggml_sycl_pool_alloc<uint16_t> b_copy(ctx.pool());
        a = align_operand(a, at, (batches_a - 1) * stra2 + (m - 1) * stra1 + (k - 1) * stra0 + 1, a_copy, q);
        b = align_operand(b, bt, (batches_b - 1) * strb2 + (n - 1) * strb1 + (k - 1) * strb0 + 1, b_copy, q);

        const dnnl_dim_t eff_ldc = ldc > 0 ? ldc : m;
        static const int cache_enabled = ggml_sycl_get_env("GGML_SYCL_DNNL_MATMUL_CACHE", 1);

        const ggml_sycl_dnnl_matmul_key key {
            q, m, n, k, static_cast<int>(at), static_cast<int>(bt), static_cast<int>(ct),
            stra0, stra1, stra2, strb0, strb1, strb2, batches_a, batches_b, eff_ldc,
        };

        const ggml_sycl_dnnl_matmul_entry * entry = cache_enabled ? dnnl_ctx.lookup_matmul(key) : nullptr;
        ggml_sycl_dnnl_matmul_entry uncached_entry;

        if (entry == nullptr) {
            // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
            const dnnl_dim_t outer = std::min(batches_a, batches_b);
            const dnnl_dim_t ra    = batches_a / outer;
            const dnnl_dim_t rb    = batches_b / outer;
            GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

            dnnl::memory::dims a_dims    = { outer, ra, m, k };
            dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
            const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

            dnnl::memory::dims b_dims    = { outer, rb, k, n };
            dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
            const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

            dnnl::memory::dims c_dims    = { outer, std::max(ra, rb), m, n };
            dnnl::memory::dims c_strides = { eff_ldc * n * std::max(ra, rb), eff_ldc * n, 1, eff_ldc };
            const auto c_md = dnnl::memory::desc(c_dims, ct, c_strides);

            dnnl::primitive_attr primitive_attr;
            primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);

            ggml_sycl_dnnl_matmul_entry built;
            built.a_md            = a_in_md;
            built.b_md            = b_in_md;
            built.c_md            = matmul_pd.dst_desc();
            built.scratchpad_md   = matmul_pd.scratchpad_desc();
            built.scratchpad_size = built.scratchpad_md.get_size();
            built.prim            = dnnl::matmul(matmul_pd);

            if (cache_enabled) {
                entry = dnnl_ctx.insert_matmul(key, std::move(built));
                GGML_SYCL_DEBUG("[SYCL][DNNL] matmul cache miss m=%lld n=%lld k=%lld ba=%lld bb=%lld ldc=%lld\n",
                                (long long) m, (long long) n, (long long) k,
                                (long long) batches_a, (long long) batches_b, (long long) eff_ldc);
            } else {
                uncached_entry = std::move(built);
                entry          = &uncached_entry;
            }
        }

        auto a_mem = dnnl::memory(entry->a_md, eng, const_cast<void *>(a));
        auto b_mem = dnnl::memory(entry->b_md, eng, const_cast<void *>(b));
        auto c_mem = dnnl::memory(entry->c_md, eng, c);

        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = entry->scratchpad_size > 0 ? scratchpad.alloc(entry->scratchpad_size) : nullptr;
        auto scratchpad_mem = dnnl::memory(entry->scratchpad_md, eng, scratchpad_ptr);

        struct args_guard {
            std::unordered_map<int, dnnl::memory> & args;
            ~args_guard() {
                for (auto & kv : args) {
                    kv.second = dnnl::memory();
                }
            }
        } guard{ dnnl_ctx.matmul_args };

        dnnl_ctx.matmul_args[DNNL_ARG_SRC]        = std::move(a_mem);
        dnnl_ctx.matmul_args[DNNL_ARG_WEIGHTS]    = std::move(b_mem);
        dnnl_ctx.matmul_args[DNNL_ARG_DST]        = std::move(c_mem);
        dnnl_ctx.matmul_args[DNNL_ARG_SCRATCHPAD] = std::move(scratchpad_mem);

        entry->prim.execute(stream, dnnl_ctx.matmul_args);

        // oneDNN's jit GEMM cannot repair a defective DPAS EU; recompute the rows it wrote wrong.
        if (ct == dt::f32 && (at == dt::f16 || at == dt::bf16) && at == bt) {
            GGML_ASSERT(m <= INT32_MAX && n <= INT32_MAX && k <= INT32_MAX);
            GGML_ASSERT(batches_a <= INT32_MAX && batches_b <= INT32_MAX);
            ggml_sycl_dpas_repair_gemm(ctx, a, at == dt::bf16, stra0, stra1, stra2, b, bt == dt::bf16, strb0, strb1,
                                       strb2, (float *) c, 1, eff_ldc, (int64_t) eff_ldc * n, (int) m, (int) n, (int) k,
                                       (int) batches_a, (int) batches_b);
        }
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, dnnl_dim_t m, dnnl_dim_t n, dnnl_dim_t k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q,
        dnnl_dim_t ldc = 0) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1, ldc);
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
