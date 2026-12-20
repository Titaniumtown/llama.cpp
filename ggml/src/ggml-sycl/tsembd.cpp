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

#include "ops.hpp"

static void timestep_embedding_f32(
        const float * timesteps, float * dst, const int64_t ne00, const size_t nb1,
        const int dim, const int max_period, const sycl::nd_item<3> &item_ct1) {
    // item_ct1.get_group(1)(blockIDx.y): idx of timesteps->ne[0]
    // item_ct1.get_group(2) (blockIDx.x): idx of ((dim + 1) / 2) / BLOCK_SIZE
    const int j = item_ct1.get_local_id(2) + item_ct1.get_group(2) * item_ct1.get_local_range(2);
    const int half = dim / 2;
    for (int64_t i = (int64_t)item_ct1.get_group(1); i < ne00; i += (int64_t)item_ct1.get_group_range(1)) {
        float * embed_data = (float *)((char *)dst + (size_t)i * nb1);

        if (dim % 2 != 0 && j == half) {
            embed_data[2 * half] = 0.f;
        }

        if (j >= half) {
            continue;
        }

        float timestep = timesteps[i];
        float freq = (float)sycl::native::exp(-(sycl::log((float)max_period)) * j / half);
        float arg = timestep * freq;
        embed_data[j] = sycl::cos(arg);
        embed_data[j + half] = sycl::sin(arg);
    }
}

static void timestep_embedding_f32_sycl(
        const float * x, float * dst, const int64_t ne00, const size_t nb1,
        const int dim, const int max_period, const queue_ptr& stream) {
    int half_ceil = (dim + 1) / 2;
    int num_blocks = (half_ceil + SYCL_TIMESTEP_EMBEDDING_BLOCK_SIZE - 1) / SYCL_TIMESTEP_EMBEDDING_BLOCK_SIZE;
    if (ne00 <= 0 || num_blocks <= 0) {
        return;
    }
    constexpr int64_t max_groups = INT32_MAX / SYCL_TIMESTEP_EMBEDDING_BLOCK_SIZE;
    const int64_t gx = std::min<int64_t>(num_blocks, max_groups);
    const int64_t gy = std::min<int64_t>(ne00, std::max<int64_t>(1, max_groups / gx));
    sycl::range<3> block_dims(1, 1, SYCL_TIMESTEP_EMBEDDING_BLOCK_SIZE);
    sycl::range<3> gridDim(1, (size_t)gy, (size_t)gx);
    stream->parallel_for(
        sycl::nd_range<3>(
            gridDim * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) {
            timestep_embedding_f32(
                x, dst, ne00, nb1, dim, max_period, item_ct1
            );
        });
}

void ggml_sycl_op_timestep_embedding(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor *  src0   = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    // the kernel walks src0_d[0 .. ne[0]) flat, so unit stride is assumed.
    // ggml_timestep_embedding constrains nothing, but the CPU reference
    // asserts exactly this (ggml-cpu/ops.cpp:8430), so a strided src0 is
    // valid to ggml and wrong here.
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int dim = dst->op_params[0];
    const int max_period = dst->op_params[1];

    timestep_embedding_f32_sycl(src0_d, dst_d, src0->ne[0], dst->nb[1], dim, max_period, stream);
}
