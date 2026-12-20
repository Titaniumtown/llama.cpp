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

#include <type_traits>

template <bool SmallIdx>
static void conv_transpose_1d_kernel(
        const int64_t s0, const int64_t output_size,
        const int64_t src0_ne0, const int64_t src0_ne1, const int64_t src0_ne2,
        const int64_t src1_ne0, const int64_t dst_ne0,
        const float * src0, const float * src1,  float * dst,
        const sycl::nd_item<3> &item_ct1) {
    const int64_t global_index = (int64_t) item_ct1.get_local_id(2) +
                                 (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);
    if (global_index >= output_size) {
        return;
    }

    using idx_t = std::conditional_t<SmallIdx, uint32_t, uint64_t>;
    const idx_t   g_u       = (idx_t) global_index;
    const idx_t   dst0_u    = (idx_t) dst_ne0;
    const int64_t out_index = (int64_t) (g_u / dst0_u);

    float accumulator = 0;

    const idx_t   idx_u  = g_u % dst0_u;
    const int64_t idx    = (int64_t) idx_u;
    const idx_t   s0_u   = (idx_t) s0;
    const idx_t   src0_u = (idx_t) src0_ne0;

    // only inputs with i*s0 <= idx < i*s0 + src0_ne0 contribute
    const int64_t i_begin = idx_u >= src0_u ? (int64_t) ((idx_u - src0_u) / s0_u + 1) : 0;
    const int64_t i_end   = sycl::min<int64_t>(src1_ne0, (int64_t) (idx_u / s0_u + 1));

    for (int64_t c = 0; c < src0_ne2; c++) {
        int64_t kernel_offset = (src0_ne0 * src0_ne1 * c) + (out_index * src0_ne0);
        int64_t input_offset  = src1_ne0 * c;

        for (int64_t i = i_begin; i < i_end; i++) {
            int64_t weight_idx = idx - i*s0;

            float kernel_weight = src0[kernel_offset + weight_idx];
            float input_value =  src1[input_offset+i];

            accumulator += kernel_weight * input_value;
        }
    }
    dst[global_index] = accumulator;
}

static void conv_transpose_1d_f32_f32_sycl(
    const int64_t s0, const int64_t output_size,
    const int64_t src0_ne0, const int64_t src0_ne1, const int64_t src0_ne2,
    const int64_t src1_ne0, const int64_t dst_ne0,
    const float *src0, const float *src1, float *dst,
    const queue_ptr& stream) {
    if (output_size <= 0) {
        return;
    }

    const size_t num_blocks = ((size_t) output_size + SYCL_CONV_TRANPOSE_1D_BLOCK_SIZE - 1) / SYCL_CONV_TRANPOSE_1D_BLOCK_SIZE;
    const sycl::range<3> block_dims(1, 1, SYCL_CONV_TRANPOSE_1D_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, 1, num_blocks);
    const bool small_idx = output_size <= UINT32_MAX && src0_ne0 <= UINT32_MAX && s0 > 0;
    const auto launch = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                conv_transpose_1d_kernel<SmallIdx>(
                    s0, output_size,
                    src0_ne0, src0_ne1, src0_ne2,
                    src1_ne0, dst_ne0,
                    src0, src1, dst, item_ct1);
            });
    };
    if (small_idx) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

void ggml_sycl_op_conv_transpose_1d(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    float * dst_d = (float *)dst->data;
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));

    const int32_t * opts = (const int32_t *)dst->op_params;

    const int s0 = opts[0];

    const int64_t output_size = ggml_nelements(dst);

    conv_transpose_1d_f32_f32_sycl(s0, output_size,
        src0->ne[0], src0->ne[1], src0->ne[2],
        src1->ne[0], dst->ne[0],
        src0_d, src1_d, dst_d, stream);
}

