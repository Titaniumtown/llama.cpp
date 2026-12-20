//
// MIT license
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "ops.hpp"
#include "presets.hpp"
#include <float.h>
#include <type_traits>

template <typename Ti, typename To, bool SmallIdx>
static void pool2d_nchw_kernel(
        const int64_t ih, const int64_t iw, const int64_t oh, const int64_t ow,
        const int kh, const int kw, const int sh, const int sw,
        const int ph, const int pw, const int64_t parallel_elements,
        const Ti* src, To* dst, const enum ggml_op_pool op,
        const sycl::nd_item<3> &item_ct1) {
        int64_t idx = (int64_t) item_ct1.get_local_id(2) +
                      (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);
        if (idx >= parallel_elements) {
            return;
        }

        using idx_t = std::conditional_t<SmallIdx, uint32_t, uint64_t>;
        const idx_t idx_u = (idx_t) idx;
        const idx_t ow_u  = (idx_t) ow;
        const idx_t oh_u  = (idx_t) oh;
        const idx_t r0    = idx_u / ow_u;
        const int64_t cur_ow = (int64_t) (idx_u - r0 * ow_u);
        const idx_t r1    = r0 / oh_u;
        const int64_t cur_oh = (int64_t) (r0 - r1 * oh_u);
        const int64_t nc     = (int64_t) r1;
        const int64_t I_HW   = ih * iw;
        const int64_t O_HW   = oh * ow;
        const Ti* i_ptr = src + nc * I_HW;
        To* o_ptr = dst + nc * O_HW;
        const int64_t start_h = cur_oh * sh - ph;
        const int64_t bh = sycl::max<int64_t>(0, start_h);
        const int64_t eh = sycl::min<int64_t>(ih, start_h + kh);
        const int64_t start_w = cur_ow * sw - pw;
        const int64_t bw = sycl::max<int64_t>(0, start_w);
        const int64_t ew = sycl::min<int64_t>(iw, start_w + kw);

        To res = 0;

        switch (op) {
            case GGML_OP_POOL_AVG: res = 0; break;
            case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
            default:
                res      = (To) sycl::nan(uint32_t(0));
                break;
        }

        for (int64_t i = bh; i < eh; i += 1) {
            for (int64_t j = bw; j < ew; j += 1) {
                Ti cur = i_ptr[i * iw + j];
                switch (op) {
                    case GGML_OP_POOL_AVG: res += (cur / (kh * kw)); break;
                    case GGML_OP_POOL_MAX: res = sycl::max(res, (To)cur); break;
                    default:
                        res = (To) sycl::nan(uint32_t(0));
                        break;
                }
            }
        }
        o_ptr[cur_oh * ow + cur_ow] = res;
}

template <typename Ti, typename To, bool SmallIdx>
static void pool1d_ncw_kernel(
        const int64_t iw, const int64_t ow,
        const int k, const int s,
        const int p, const int64_t parallel_elements,
        const Ti * src, To * dst, const enum ggml_op_pool op,
        const sycl::nd_item<3> & item_ct1) {
    int64_t idx = (int64_t) item_ct1.get_local_id(2) +
                  (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);
    if (idx >= parallel_elements) {
        return;
    }

    using idx_t = std::conditional_t<SmallIdx, uint32_t, uint64_t>;
    const idx_t   idx_u  = (idx_t) idx;
    const idx_t   ow_u   = (idx_t) ow;
    const idx_t   nc_u   = idx_u / ow_u;
    const int64_t nc     = (int64_t) nc_u;
    const int64_t cur_ow = (int64_t) (idx_u - nc_u * ow_u);
    const Ti * i_ptr = src + nc * iw;
    To *       o_ptr = dst + nc * ow;
    const int64_t  start = cur_ow * s - p;
    const int64_t  b     = sycl::max<int64_t>(0, start);
    const int64_t  e     = sycl::min<int64_t>(iw, start + k);

    To res = 0;
    switch (op) {
        case GGML_OP_POOL_AVG: res = 0;        break;
        case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
        default:
            res = (To) sycl::nan(uint32_t(0));
            break;
    }

    for (int64_t j = b; j < e; j += 1) {
        Ti cur = i_ptr[j];
        switch (op) {
            case GGML_OP_POOL_AVG: res += cur; break;
            case GGML_OP_POOL_MAX: res = sycl::max(res, (To) cur); break;
            default:
                res = (To) sycl::nan(uint32_t(0));
                break;
        }
    }

    const int64_t count = e - b;
    if (op == GGML_OP_POOL_AVG) {
        res = (count > 0) ? (res / count) : (To) 0;
    }
    o_ptr[cur_ow] = res;
}

bool ggml_sycl_pool_supported(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (src0 == nullptr) {
        return false;
    }
    const enum ggml_op_pool op = static_cast<ggml_op_pool>(ggml_get_op_params_i32(dst, 0));
    return src0->type == GGML_TYPE_F32 &&
           dst->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(src0) &&
           ggml_is_contiguous(dst) &&
           (op == GGML_OP_POOL_AVG || op == GGML_OP_POOL_MAX);
}

void ggml_sycl_op_pool2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_pool_supported(dst));
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int32_t * opts = (const int32_t *)dst->op_params;
    enum ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    const int64_t IH = dst->src[0]->ne[1];
    const int64_t IW = dst->src[0]->ne[0];

    const int64_t N = dst->ne[3];
    const int64_t OC = dst->ne[2];
    const int64_t OH = dst->ne[1];
    const int64_t OW = dst->ne[0];

    const int64_t parallel_elements = N * OC * OH * OW;
    if (parallel_elements <= 0) {
        return;
    }
    const size_t  num_blocks        = ((size_t) parallel_elements + SYCL_POOL2D_BLOCK_SIZE - 1) / SYCL_POOL2D_BLOCK_SIZE;
    sycl::range<3> block_nums(1, 1, num_blocks);
    const auto launch = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        main_stream->parallel_for(
            sycl::nd_range<3>(block_nums *
                                  sycl::range<3>(1, 1, SYCL_POOL2D_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_POOL2D_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                pool2d_nchw_kernel<float, float, SmallIdx>(
                    IH, IW, OH, OW, k1, k0, s1, s0, p1, p0,
                    parallel_elements, src0_dd, dst_dd, op,
                    item_ct1);
            });
    };
    if (parallel_elements <= UINT32_MAX) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

void ggml_sycl_op_pool1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_pool_supported(dst));
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int32_t * opts = (const int32_t *)dst->op_params;
    enum ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    const int64_t IW = dst->src[0]->ne[0];
    const int64_t OW = dst->ne[0];
    const int64_t NC = dst->ne[3] * dst->ne[2] * dst->ne[1];

    const int64_t parallel_elements = NC * OW;
    if (parallel_elements <= 0) {
        return;
    }
    const size_t  num_blocks        = ((size_t) parallel_elements + SYCL_POOL1D_BLOCK_SIZE - 1) / SYCL_POOL1D_BLOCK_SIZE;
    sycl::range<3> block_nums(1, 1, num_blocks);
    const auto launch = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        main_stream->parallel_for(
            sycl::nd_range<3>(block_nums *
                                  sycl::range<3>(1, 1, SYCL_POOL1D_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_POOL1D_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                pool1d_ncw_kernel<float, float, SmallIdx>(
                    IW, OW, k0, s0, p0,
                    parallel_elements, src0_dd, dst_dd, op,
                    item_ct1);
            });
    };
    if (parallel_elements <= UINT32_MAX) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}
