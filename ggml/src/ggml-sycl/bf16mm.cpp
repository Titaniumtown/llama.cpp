#include "bf16mm.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>

int g_ggml_sycl_bf16mm = 1;

#ifdef GGML_SYCL_HAS_BF16

using bf16_t = sycl::ext::oneapi::bfloat16;

static_assert(sizeof(bf16_t) == sizeof(uint16_t), "bf16_t must be 16 bits");
static_assert(WARP_SIZE >= 8, "bf16mm requires WARP_SIZE >= 8");

static __dpct_inline__ float bf16_lo(uint32_t w) {
    return sycl::bit_cast<float>(w << 16);
}

static __dpct_inline__ float bf16_hi(uint32_t w) {
    return sycl::bit_cast<float>(w & 0xFFFF0000u);
}

static __dpct_inline__ float bf16_scalar(bf16_t v) {
    return sycl::bit_cast<float>((uint32_t) sycl::bit_cast<uint16_t>(v) << 16);
}

template <typename T>
static __dpct_inline__ float load_f32(const T * p) {
    if constexpr (std::is_same_v<T, float>) {
        return *p;
    } else {
        return bf16_scalar(*p);
    }
}

static constexpr int BF16MM_SG_WG    = 128;
static constexpr int BF16MM_BATCH_WG = 128;

static_assert(BF16MM_SG_WG % WARP_SIZE == 0, "BF16MM_SG_WG must be a multiple of WARP_SIZE");
static_assert(BF16MM_BATCH_WG % WARP_SIZE == 0, "BF16MM_BATCH_WG must be a multiple of WARP_SIZE");

template <typename Src1T, int ncols_dst>
static __dpct_inline__ void bf16_dot_chunk8(
        const bf16_t * __restrict__ xrow,
        const Src1T * __restrict__ y,
        const int64_t stride_col_y,
        const int col,
        float (&sums)[ncols_dst]) {
    const sycl::uint4 xv = *(const sycl::uint4 *) (xrow + col);
    const float x0 = bf16_lo(xv.x()), x1 = bf16_hi(xv.x());
    const float x2 = bf16_lo(xv.y()), x3 = bf16_hi(xv.y());
    const float x4 = bf16_lo(xv.z()), x5 = bf16_hi(xv.z());
    const float x6 = bf16_lo(xv.w()), x7 = bf16_hi(xv.w());

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        if constexpr (std::is_same_v<Src1T, float>) {
            const float * ycol = (const float *) (y + (int64_t) c * stride_col_y + col);
            const sycl::float4 y0 = *(const sycl::float4 *) ycol;
            const sycl::float4 y1 = *(const sycl::float4 *) (ycol + 4);
            sums[c] += x0 * y0.x() + x1 * y0.y() + x2 * y0.z() + x3 * y0.w() +
                       x4 * y1.x() + x5 * y1.y() + x6 * y1.z() + x7 * y1.w();
        } else {
            const bf16_t * ycol = (const bf16_t *) (y + (int64_t) c * stride_col_y + col);
            const sycl::uint4 yv = *(const sycl::uint4 *) ycol;
            sums[c] += x0 * bf16_lo(yv.x()) + x1 * bf16_hi(yv.x()) +
                       x2 * bf16_lo(yv.y()) + x3 * bf16_hi(yv.y()) +
                       x4 * bf16_lo(yv.z()) + x5 * bf16_hi(yv.z()) +
                       x6 * bf16_lo(yv.w()) + x7 * bf16_hi(yv.w());
        }
    }
}

// Subgroup-per-row kernel: zero work-group barriers, full bandwidth once rows >= ~512
// or when K is shorter than a full work-group burst or unaligned for Vec16.
template <typename Src1T, int ncols_dst, bool Vec16>
static void mul_mat_vec_bf16_sg(
        const bf16_t * __restrict__ vx,
        const Src1T * __restrict__ y,
        float * __restrict__ dst,
        const int ncols,
        const int row_diff,
        const int nrows_compute,
        const int64_t stride_col_y,
        const int64_t stride_col_dst,
        const sycl::nd_item<1> & item) {
    constexpr int nsg = BF16MM_SG_WG / WARP_SIZE;
    const auto sg     = item.get_sub_group();
    const int  sg_id  = sg.get_group_linear_id();
    const int  lane   = sg.get_local_linear_id();
    const int  row    = (int) item.get_group(0) * nsg + sg_id;

    if (row >= row_diff) {
        return;
    }
    if (row >= nrows_compute) {
        if (lane < ncols_dst) {
            dst[(int64_t) lane * stride_col_dst + row] = sycl::bit_cast<float>(0xFF800000u);
        }
        return;
    }

    const bf16_t * xrow = vx + (int64_t) row * ncols;

    float sums[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sums[c] = 0.0f;
    }

    if constexpr (Vec16) {
        for (int col = lane * 8; col < ncols; col += WARP_SIZE * 8) {
            bf16_dot_chunk8<Src1T, ncols_dst>(xrow, y, stride_col_y, col, sums);
        }
    } else {
        for (int col = lane; col < ncols; col += WARP_SIZE) {
            const float xv = bf16_scalar(xrow[col]);
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                sums[c] += xv * load_f32(&y[(int64_t) c * stride_col_y + col]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float s = sycl::reduce_over_group(sg, sums[c], std::plus<>());
        if (lane == 0) {
            dst[(int64_t) c * stride_col_dst + row] = s;
        }
    }
}

// Work-group-per-row kernel for short-M wide-K matrices (e.g. 64x2048, 256x8192, 512x2048)
// where subgroup-per-row leaves the Xe2 hardware threads under-occupied.
template <typename Src1T, int ncols_dst, int WG>
static void mul_mat_vec_bf16_wg(
        const bf16_t * __restrict__ vx,
        const Src1T * __restrict__ y,
        float * __restrict__ dst,
        const int ncols,
        const int row_diff,
        const int nrows_compute,
        const int64_t stride_col_y,
        const int64_t stride_col_dst,
        const sycl::local_accessor<float, 1> & slm,
        const sycl::nd_item<1> & item) {
    constexpr int N_SG = WG / WARP_SIZE;
    static_assert(WG % WARP_SIZE == 0 && N_SG <= WARP_SIZE, "mul_mat_vec_bf16_wg requires N_SG <= WARP_SIZE");
    const int row = (int) item.get_group(0);
    const int tid = (int) item.get_local_linear_id();

    if (row >= row_diff) {
        return;
    }
    if (row >= nrows_compute) {
        if (tid < ncols_dst) {
            dst[(int64_t) tid * stride_col_dst + row] = sycl::bit_cast<float>(0xFF800000u);
        }
        return;
    }

    const bf16_t * xrow = vx + (int64_t) row * ncols;

    float sums[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sums[c] = 0.0f;
    }

    for (int col = tid * 8; col < ncols; col += WG * 8) {
        bf16_dot_chunk8<Src1T, ncols_dst>(xrow, y, stride_col_y, col, sums);
    }

    const auto sg    = item.get_sub_group();
    const int  sg_id = sg.get_group_linear_id();
    const int  lane  = sg.get_local_linear_id();

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float sg_sum = sycl::reduce_over_group(sg, sums[c], std::plus<>());
        if (lane == 0) {
            slm[c * N_SG + sg_id] = sg_sum;
        }
    }
    sycl::group_barrier(item.get_group());

    if (sg_id < ncols_dst) {
        for (int c = sg_id; c < ncols_dst; c += N_SG) {
            const float v   = (lane < N_SG) ? slm[c * N_SG + lane] : 0.0f;
            const float tot = sycl::reduce_over_group(sg, v, std::plus<>());
            if (lane == 0) {
                dst[(int64_t) c * stride_col_dst + row] = tot;
            }
        }
    }
}

template <typename Src1T, int ncols_dst>
static void launch_mul_mat_vec_bf16_n(
        const bf16_t * vx, const Src1T * y, float * dst,
        const int ncols, const int row_diff, const int nrows_compute,
        const int64_t stride_col_y, const int64_t stride_col_dst,
        const bool vec16, dpct::queue_ptr stream) {
    if (vec16 && row_diff <= 512 && ncols >= 2048) {
        constexpr int WG   = 256;
        constexpr int N_SG = WG / WARP_SIZE;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(N_SG * ncols_dst), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t) row_diff * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_bf16_wg<Src1T, ncols_dst, WG>(
                        vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, slm, it);
                });
        });
        return;
    }

    if (vec16 && row_diff <= 256 && ncols >= 1024) {
        constexpr int WG   = 128;
        constexpr int N_SG = WG / WARP_SIZE;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(N_SG * ncols_dst), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t) row_diff * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_bf16_wg<Src1T, ncols_dst, WG>(
                        vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, slm, it);
                });
        });
        return;
    }

    constexpr int nsg     = BF16MM_SG_WG / WARP_SIZE;
    const size_t  ngroups = ((size_t) row_diff + nsg - 1) / nsg;
    const sycl::nd_range<1> nd(sycl::range<1>(ngroups * BF16MM_SG_WG), sycl::range<1>(BF16MM_SG_WG));
    if (vec16) {
        stream->parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_bf16_sg<Src1T, ncols_dst, true>(
                vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, it);
        });
    } else {
        stream->parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_bf16_sg<Src1T, ncols_dst, false>(
                vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, it);
        });
    }
}

template <typename Src1T>
static void dispatch_mul_mat_vec_bf16(
        const bf16_t * vx, const Src1T * y, float * dst,
        const int ncols, const int row_diff, const int nrows_compute,
        const int ncols_dst, const int64_t stride_col_y, const int64_t stride_col_dst,
        dpct::queue_ptr stream) {
    const bool vec16 = (ncols % 8 == 0) &&
                       (((uintptr_t) vx & 15) == 0) &&
                       (((uintptr_t) y & 15) == 0) &&
                       (((size_t) stride_col_y * sizeof(Src1T)) % 16 == 0);

    switch (ncols_dst) {
        case 1: launch_mul_mat_vec_bf16_n<Src1T, 1>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 2: launch_mul_mat_vec_bf16_n<Src1T, 2>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 3: launch_mul_mat_vec_bf16_n<Src1T, 3>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 4: launch_mul_mat_vec_bf16_n<Src1T, 4>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 5: launch_mul_mat_vec_bf16_n<Src1T, 5>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 6: launch_mul_mat_vec_bf16_n<Src1T, 6>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 7: launch_mul_mat_vec_bf16_n<Src1T, 7>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        case 8: launch_mul_mat_vec_bf16_n<Src1T, 8>(vx, y, dst, ncols, row_diff, nrows_compute, stride_col_y, stride_col_dst, vec16, stream); break;
        default: GGML_ABORT("bf16mm: unsupported ncols_dst=%d", ncols_dst);
    }
}

void ggml_sycl_op_mul_mat_vec_bf16(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const char * src0_dd_i, const float * src1_ddf_i, const char * src1_ddq_i,
        float * dst_dd_i, int64_t row_low, int64_t row_high,
        int64_t src1_ncols, int64_t src1_padded_row_size,
        const dpct::queue_ptr & stream) {
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);

    const int64_t ne00     = src0->ne[0];
    const int64_t row_diff = row_high - row_low;
    if (row_diff <= 0 || src1_ncols <= 0 || ne00 <= 0) {
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(ne00 <= INT32_MAX && row_diff <= INT32_MAX && src1_ncols <= 8 && dst->ne[0] <= INT32_MAX);

    const int32_t limit         = ggml_mul_mat_get_row_limit(dst);
    const int     nrows_compute = limit <= 0
        ? (int) row_diff
        : (int) std::min<int64_t>(std::max<int64_t>((int64_t) limit - row_low, (int64_t) 0), row_diff);

    int id = ctx.device;
    if (row_diff != dst->ne[0]) {
        SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    }
    const int64_t stride_col_dst = (id == ctx.device) ? dst->ne[0] : row_diff;
    const bf16_t * vx            = (const bf16_t *) src0_dd_i;

    if (src1->type == GGML_TYPE_F32) {
        dispatch_mul_mat_vec_bf16<float>(
            vx, (const float *) src1_ddf_i, dst_dd_i, (int) ne00, (int) row_diff, nrows_compute,
            (int) src1_ncols, ne00, stride_col_dst, stream);
    } else {
        dispatch_mul_mat_vec_bf16<bf16_t>(
            vx, (const bf16_t *) src1_ddf_i, dst_dd_i, (int) ne00, (int) row_diff, nrows_compute,
            (int) src1_ncols, ne00, stride_col_dst, stream);
    }
}

// Batched small-batch native BF16 matmul (single kernel across dims 2 & 3).
// Covers Qwen4 PLE depthwise conv ([4, 1, 8192, 1]) and arbitrary broadcast batched BF16
// shapes without calling oneDNN or syncing host during decode/verify.
template <typename Src1T, int ncols_dst>
static void mul_mat_batched_bf16_small_k(
        const bf16_t * __restrict__ vx,
        const Src1T * __restrict__ vy,
        float * __restrict__ dst,
        const int ne00, const int64_t ne01, const int64_t nrows_compute,
        const int64_t ne12, const int64_t ne13, const int64_t r2, const int64_t r3,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const sycl::nd_item<1> & item) {
    const int64_t idx        = (int64_t) item.get_global_linear_id();
    const int64_t total_rows = ne13 * ne12 * ne01;
    if (idx >= total_rows) {
        return;
    }

    const int64_t row   = idx % ne01;
    const int64_t batch = idx / ne01;
    const int64_t i13   = batch / ne12;
    const int64_t i12   = batch % ne12;
    const int64_t i03   = i13 / r3;
    const int64_t i02   = i12 / r2;

    float * dst_row = dst + i13 * sd3 + i12 * sd2 + row;
    if (row >= nrows_compute) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            dst_row[(int64_t) c * sd1] = sycl::bit_cast<float>(0xFF800000u);
        }
        return;
    }

    const bf16_t * xrow   = vx + i03 * s03 + i02 * s02 + row * s01;
    const Src1T *  ybatch = vy + i13 * s13 + i12 * s12;

    float sums[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sums[c] = 0.0f;
    }

    for (int col = 0; col < ne00; ++col) {
        const float xv = bf16_scalar(xrow[col]);
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            sums[c] += xv * load_f32(&ybatch[(int64_t) c * s11 + col]);
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        dst_row[(int64_t) c * sd1] = sums[c];
    }
}

template <typename Src1T, int ncols_dst, bool Vec16>
static void mul_mat_batched_bf16_sg(
        const bf16_t * __restrict__ vx,
        const Src1T * __restrict__ vy,
        float * __restrict__ dst,
        const int ne00, const int64_t ne01, const int64_t nrows_compute,
        const int64_t ne12, const int64_t ne13, const int64_t r2, const int64_t r3,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const sycl::nd_item<1> & item) {
    constexpr int nsg     = BF16MM_BATCH_WG / WARP_SIZE;
    const auto    sg      = item.get_sub_group();
    const int     sg_id   = sg.get_group_linear_id();
    const int     lane    = sg.get_local_linear_id();
    const int64_t idx     = (int64_t) item.get_group(0) * nsg + sg_id;
    const int64_t total_rows = ne13 * ne12 * ne01;

    if (idx >= total_rows) {
        return;
    }

    const int64_t row   = idx % ne01;
    const int64_t batch = idx / ne01;
    const int64_t i13   = batch / ne12;
    const int64_t i12   = batch % ne12;
    const int64_t i03   = i13 / r3;
    const int64_t i02   = i12 / r2;

    float * dst_row = dst + i13 * sd3 + i12 * sd2 + row;
    if (row >= nrows_compute) {
        if (lane < ncols_dst) {
            dst_row[(int64_t) lane * sd1] = sycl::bit_cast<float>(0xFF800000u);
        }
        return;
    }

    const bf16_t * xrow   = vx + i03 * s03 + i02 * s02 + row * s01;
    const Src1T *  ybatch = vy + i13 * s13 + i12 * s12;

    float sums[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        sums[c] = 0.0f;
    }

    if constexpr (Vec16) {
        for (int col = lane * 8; col < ne00; col += WARP_SIZE * 8) {
            bf16_dot_chunk8<Src1T, ncols_dst>(xrow, ybatch, s11, col, sums);
        }
    } else {
        for (int col = lane; col < ne00; col += WARP_SIZE) {
            const float xv = bf16_scalar(xrow[col]);
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                sums[c] += xv * load_f32(&ybatch[(int64_t) c * s11 + col]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float s = sycl::reduce_over_group(sg, sums[c], std::plus<>());
        if (lane == 0) {
            dst_row[(int64_t) c * sd1] = s;
        }
    }
}

template <typename Src1T, int ncols_dst>
static void launch_batched_bf16_n(
        const bf16_t * vx, const Src1T * vy, float * dst,
        const int ne00, const int64_t ne01, const int64_t nrows_compute,
        const int64_t ne12, const int64_t ne13, const int64_t r2, const int64_t r3,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s11, const int64_t s12, const int64_t s13,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const bool vec16, dpct::queue_ptr stream) {
    const int64_t total_rows = ne13 * ne12 * ne01;
    if (ne00 <= 16) {
        const size_t ngroups = (size_t) ((total_rows + BF16MM_BATCH_WG - 1) / BF16MM_BATCH_WG);
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(ngroups * BF16MM_BATCH_WG), sycl::range<1>(BF16MM_BATCH_WG)),
            [=](sycl::nd_item<1> it) {
                mul_mat_batched_bf16_small_k<Src1T, ncols_dst>(
                    vx, vy, dst, ne00, ne01, nrows_compute, ne12, ne13, r2, r3,
                    s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, it);
            });
        return;
    }

    constexpr int nsg     = BF16MM_BATCH_WG / WARP_SIZE;
    const size_t  ngroups = (size_t) ((total_rows + nsg - 1) / nsg);
    const sycl::nd_range<1> nd(sycl::range<1>(ngroups * BF16MM_BATCH_WG), sycl::range<1>(BF16MM_BATCH_WG));
    if (vec16) {
        stream->parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_batched_bf16_sg<Src1T, ncols_dst, true>(
                vx, vy, dst, ne00, ne01, nrows_compute, ne12, ne13, r2, r3,
                s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, it);
        });
    } else {
        stream->parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_batched_bf16_sg<Src1T, ncols_dst, false>(
                vx, vy, dst, ne00, ne01, nrows_compute, ne12, ne13, r2, r3,
                s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, it);
        });
    }
}

template <typename Src1T>
static void dispatch_batched_bf16(
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int64_t nrows_compute, dpct::queue_ptr stream) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const bf16_t * vx = (const bf16_t *) src0->data;
    const Src1T *  vy = (const Src1T *)  src1->data;
    float *        vd = (float *)        dst->data;

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const int64_t s01 = (int64_t) (nb01 / sizeof(bf16_t));
    const int64_t s02 = (int64_t) (nb02 / sizeof(bf16_t));
    const int64_t s03 = (int64_t) (nb03 / sizeof(bf16_t));
    const int64_t s11 = (int64_t) (nb11 / sizeof(Src1T));
    const int64_t s12 = (int64_t) (nb12 / sizeof(Src1T));
    const int64_t s13 = (int64_t) (nb13 / sizeof(Src1T));
    const int64_t sd1 = (int64_t) (nb1  / sizeof(float));
    const int64_t sd2 = (int64_t) (nb2  / sizeof(float));
    const int64_t sd3 = (int64_t) (nb3  / sizeof(float));

    const bool vec16 = (ne00 % 8 == 0) &&
                       (((uintptr_t) vx & 15) == 0) &&
                       (((uintptr_t) vy & 15) == 0) &&
                       ((nb01 & 15) == 0) &&
                       (ne02 == 1 || (nb02 & 15) == 0) &&
                       (ne03 == 1 || (nb03 & 15) == 0) &&
                       ((nb11 & 15) == 0) &&
                       (ne12 == 1 || (nb12 & 15) == 0) &&
                       (ne13 == 1 || (nb13 & 15) == 0);

    switch ((int) ne11) {
        case 1: launch_batched_bf16_n<Src1T, 1>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 2: launch_batched_bf16_n<Src1T, 2>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 3: launch_batched_bf16_n<Src1T, 3>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 4: launch_batched_bf16_n<Src1T, 4>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 5: launch_batched_bf16_n<Src1T, 5>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 6: launch_batched_bf16_n<Src1T, 6>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 7: launch_batched_bf16_n<Src1T, 7>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        case 8: launch_batched_bf16_n<Src1T, 8>(vx, vy, vd, (int) ne00, ne01, nrows_compute, ne12, ne13, r2, r3, s01, s02, s03, s11, s12, s13, sd1, sd2, sd3, vec16, stream); break;
        default: GGML_ABORT("bf16mm batched: unsupported ne11=%lld", (long long) ne11);
    }
}

void ggml_sycl_mul_mat_batched_bf16_vec(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[0] <= INT32_MAX);
    GGML_ASSERT(src1->ne[1] >= 1 && src1->ne[1] <= 8);

    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0 ||
        src1->ne[2] <= 0 || src1->ne[3] <= 0) {
        return;
    }
    GGML_ASSERT(src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const queue_ptr stream = ctx.stream();

    const int32_t limit         = ggml_mul_mat_get_row_limit(dst);
    const int64_t nrows_compute = limit <= 0 ? src0->ne[1] : std::min<int64_t>(limit, src0->ne[1]);

    if (src1->type == GGML_TYPE_F32) {
        dispatch_batched_bf16<float>(src0, src1, dst, nrows_compute, stream);
    } else {
        dispatch_batched_bf16<bf16_t>(src0, src1, dst, nrows_compute, stream);
    }
}

#else

void ggml_sycl_op_mul_mat_vec_bf16(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const char * src0_dd_i, const float * src1_ddf_i, const char * src1_ddq_i,
        float * dst_dd_i, int64_t row_low, int64_t row_high,
        int64_t src1_ncols, int64_t src1_padded_row_size,
        const dpct::queue_ptr & stream) {
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
    GGML_UNUSED(src0_dd_i); GGML_UNUSED(src1_ddf_i); GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(dst_dd_i); GGML_UNUSED(row_low); GGML_UNUSED(row_high);
    GGML_UNUSED(src1_ncols); GGML_UNUSED(src1_padded_row_size); GGML_UNUSED(stream);
    GGML_ABORT("bf16mm requires GGML_SYCL_HAS_BF16");
}

void ggml_sycl_mul_mat_batched_bf16_vec(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
    GGML_ABORT("bf16mm requires GGML_SYCL_HAS_BF16");
}

#endif // GGML_SYCL_HAS_BF16
