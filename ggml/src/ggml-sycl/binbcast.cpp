#include "binbcast.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "convert.hpp"
#include "ggml.h"

template<float (*bin_op)(const float, const float), bool SmallIdx, typename src0_t, typename src1_t, typename dst_t>
static void k_bin_bcast(const src0_t * src0, const src1_t * src1, dst_t * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        /*size_t s0, */ size_t s1, size_t s2, size_t s3,
        size_t s00, size_t s01, size_t s02, size_t s03,
        size_t s10, size_t s11, size_t s12, size_t s13,
        const sycl::uint3 ne10_fd,
        const sycl::nd_item<3> &item_ct1) {
    const int64_t i0s = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);
    const int64_t i1  = (int64_t) item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1);
    const int64_t g0  = (int64_t) item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);

    int64_t i2, i3, i11, i12, i13;
    if constexpr (SmallIdx) {
        const uint32_t g0_u = (uint32_t) g0;
        const uint32_t n3_u = (uint32_t) ne3;
        const uint32_t i2_u = g0_u / n3_u;
        const uint32_t i3_u = g0_u - i2_u * n3_u;
        if (i0s >= ne0 || i1 >= ne1 || i2_u >= (uint32_t) ne2 || i3_u >= n3_u) {
            return;
        }
        i2  = (int64_t) i2_u;
        i3  = (int64_t) i3_u;
        i11 = (int64_t) ((uint32_t) i1 % (uint32_t) ne11);
        i12 = (int64_t) (i2_u % (uint32_t) ne12);
        i13 = (int64_t) (i3_u % (uint32_t) ne13);
    } else {
        i2 = g0 / ne3;
        i3 = g0 - i2 * ne3;
        if (i0s >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3) {
            return;
        }
        i11 = i1 % ne11;
        i12 = i2 % ne12;
        i13 = i3 % ne13;
    }

    const size_t i_src0 = (size_t) i3 * s03 + (size_t) i2 * s02 + (size_t) i1 * s01;
    const size_t i_src1 = (size_t) i13 * s13 + (size_t) i12 * s12 + (size_t) i11 * s11;
    const size_t i_dst  = (size_t) i3 * s3 + (size_t) i2 * s2 + (size_t) i1 * s1;

    const src0_t * src0_row = src0 + i_src0;
    const src1_t * src1_row = src1 + i_src1;
    dst_t * dst_row = dst + i_dst;

    const int64_t step = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group_range(2);
    for (int64_t i0 = i0s; i0 < ne0; i0 += step) {
        int64_t i10;
        if constexpr (SmallIdx) {
            i10 = (int64_t) fast_div_modulo((uint32_t) i0, ne10_fd).y();
        } else {
            i10 = i0 % ne10;
        }
        const float a = src0 ? ggml_sycl_cast<float>(src0_row[(size_t) i0 * s00]) : 0.0f;
        const float b = ggml_sycl_cast<float>(src1_row[(size_t) i10 * s10]);
        dst_row[i0] = ggml_sycl_cast<dst_t>(bin_op(a, b));
    }
}

template<float (*bin_op)(const float, const float), bool SmallIdx, typename src0_t, typename src1_t, typename dst_t>
static void k_bin_bcast_unravel(const src0_t * src0, const src1_t * src1, dst_t * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        /*size_t s0, */ size_t s1, size_t s2, size_t s3,
        size_t s00, size_t s01, size_t s02, size_t s03,
        size_t s10, size_t s11, size_t s12, size_t s13,
        const sycl::uint3 ne10_fd,
        const sycl::nd_item<3> &item_ct1) {

    const int64_t i     = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                          item_ct1.get_local_id(2);
    const size_t  total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;
    if ((size_t) i >= total) {
        return;
    }

    int64_t i0, i1, i2, i3, i10, i11, i12, i13;
    if constexpr (SmallIdx) {
        const uint32_t ui   = (uint32_t) i;
        const uint32_t u_n0 = (uint32_t) ne0;
        const uint32_t u_n1 = (uint32_t) ne1;
        const uint32_t u_n2 = (uint32_t) ne2;
        const uint32_t r0   = ui / u_n0;
        const uint32_t u_i0 = ui - r0 * u_n0;
        const uint32_t r1   = r0 / u_n1;
        const uint32_t u_i1 = r0 - r1 * u_n1;
        const uint32_t u_i3 = r1 / u_n2;
        const uint32_t u_i2 = r1 - u_i3 * u_n2;
        i0  = (int64_t) u_i0;
        i1  = (int64_t) u_i1;
        i2  = (int64_t) u_i2;
        i3  = (int64_t) u_i3;
        i11 = (int64_t) (u_i1 % (uint32_t) ne11);
        i12 = (int64_t) (u_i2 % (uint32_t) ne12);
        i13 = (int64_t) (u_i3 % (uint32_t) ne13);
        i10 = (int64_t) fast_div_modulo(u_i0, ne10_fd).y();
    } else {
        const int64_t r0 = i / ne0;
        i0  = i - r0 * ne0;
        const int64_t r1 = r0 / ne1;
        i1  = r0 - r1 * ne1;
        i3  = r1 / ne2;
        i2  = r1 - i3 * ne2;
        i11 = i1 % ne11;
        i12 = i2 % ne12;
        i13 = i3 % ne13;
        i10 = i0 % ne10;
    }

    const size_t i_src0 = (size_t) i3 * s03 + (size_t) i2 * s02 + (size_t) i1 * s01;
    const size_t i_src1 = (size_t) i13 * s13 + (size_t) i12 * s12 + (size_t) i11 * s11;
    const size_t i_dst  = (size_t) i3 * s3 + (size_t) i2 * s2 + (size_t) i1 * s1;

    const src0_t * src0_row = src0 + i_src0;
    const src1_t * src1_row = src1 + i_src1;
    dst_t * dst_row = dst + i_dst;

    const float a = src0 ? ggml_sycl_cast<float>(src0_row[(size_t) i0 * s00]) : 0.0f;
    const float b = ggml_sycl_cast<float>(src1_row[(size_t) i10 * s10]);
    dst_row[i0] = ggml_sycl_cast<dst_t>(bin_op(a, b));
}


template<float (*bin_op)(const float, const float)>
struct bin_bcast_sycl {
    template <typename src0_t, typename src1_t, typename dst_t>
    void operator()(const src0_t * src0_dd, const src1_t * src1_dd, dst_t * dst_dd, const int64_t ne00,
                    const int64_t ne01, const int64_t ne02, const int64_t ne03, const int64_t ne10, const int64_t ne11,
                    const int64_t ne12, const int64_t ne13, const int64_t ne0, const int64_t ne1, const int64_t ne2,
                    const int64_t ne3, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                    const size_t nb10, const size_t nb11, const size_t nb12, const size_t nb13, const size_t nb0,
                    const size_t nb1, const size_t nb2, const size_t nb3, const bool src0_is_contiguous,
                    const bool src1_is_contiguous, const bool src0_is_permuted, const bool src1_is_permuted,
                    queue_ptr stream) {
        int64_t nr0 = ne10 / ne0;
        int64_t nr1 = ne11 / ne1;
        int64_t nr2 = ne12 / ne2;
        int64_t nr3 = ne13 / ne3;

        int64_t nr[4] = { nr0, nr1, nr2, nr3 };

        // collapse dimensions until first broadcast dimension
        int64_t cne[] = {ne0, ne1, ne2, ne3};
        int64_t cne0[] = {ne00, ne01, ne02, ne03};
        int64_t cne1[] = {ne10, ne11, ne12, ne13};
        size_t cnb[] = {nb0, nb1, nb2, nb3};
        size_t cnb0[] = {nb00, nb01, nb02, nb03};
        size_t cnb1[] = {nb10, nb11, nb12, nb13};
        auto collapse = [](int64_t cne[]) {
            cne[0] *= cne[1];
            cne[1] = cne[2];
            cne[2] = cne[3];
            cne[3] = 1;
        };

        auto collapse_nb = [](size_t cnb[], int64_t cne[]) {
            cnb[1] *= cne[1];
            cnb[2] *= cne[2];
            cnb[3] *= cne[3];
        };

        if (src0_is_contiguous && src1_is_contiguous && !src0_is_permuted && !src1_is_permuted) {
            for (int i = 0; i < 4; i++) {
                if (nr[i] != 1) {
                    break;
                }
                if (i > 0) {
                    collapse_nb(cnb, cne);
                    collapse_nb(cnb0, cne0);
                    collapse_nb(cnb1, cne1);
                    collapse(cne);
                    collapse(cne0);
                    collapse(cne1);
                }
            }
        }
        {
            int64_t ne0 = cne[0];
            int64_t ne1 = cne[1];
            int64_t ne2 = cne[2];
            int64_t ne3 = cne[3];

            int64_t ne10 = cne1[0];
            int64_t ne11 = cne1[1];
            int64_t ne12 = cne1[2];
            int64_t ne13 = cne1[3];

            size_t nb0 = cnb[0];
            size_t nb1 = cnb[1];
            size_t nb2 = cnb[2];
            size_t nb3 = cnb[3];

            size_t nb00 = cnb0[0];
            size_t nb01 = cnb0[1];
            size_t nb02 = cnb0[2];
            size_t nb03 = cnb0[3];

            size_t nb10 = cnb1[0];
            size_t nb11 = cnb1[1];
            size_t nb12 = cnb1[2];
            size_t nb13 = cnb1[3];

            // size_t s0 = nb0 / sizeof(dst_t);
            size_t s1 = nb1 / sizeof(dst_t);
            size_t s2 = nb2 / sizeof(dst_t);
            size_t s3 = nb3 / sizeof(dst_t);

            size_t s10 = nb10 / sizeof(src1_t);
            size_t s11 = nb11 / sizeof(src1_t);
            size_t s12 = nb12 / sizeof(src1_t);
            size_t s13 = nb13 / sizeof(src1_t);

            size_t s00 = nb00 / sizeof(src0_t);
            size_t s01 = nb01 / sizeof(src0_t);
            size_t s02 = nb02 / sizeof(src0_t);
            size_t s03 = nb03 / sizeof(src0_t);

            GGML_UNUSED(s00);

            GGML_ASSERT(nb0 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb1 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb2 % sizeof(dst_t) == 0);
            GGML_ASSERT(nb3 % sizeof(dst_t) == 0);

            GGML_ASSERT(nb00 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb01 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb02 % sizeof(src0_t) == 0);
            GGML_ASSERT(nb03 % sizeof(src0_t) == 0);

            GGML_ASSERT(nb10 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb11 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb12 % sizeof(src1_t) == 0);
            GGML_ASSERT(nb13 % sizeof(src1_t) == 0);

            const int block_size = 128;

            int64_t hne0 = std::max(ne0/2LL, 1LL);

            sycl::range<3> block_dims(1, 1, 1);
            block_dims[2] = (size_t) std::min<int64_t>(hne0, block_size);
            block_dims[1] = (size_t) std::min<int64_t>(ne1, block_size / (int64_t) block_dims[2]);
            block_dims[0] = (size_t) std::min<int64_t>(
                std::min<int64_t>(ne2 * ne3, block_size / (int64_t) block_dims[2] / (int64_t) block_dims[1]),
                64);

            sycl::range<3> block_nums(
                ((size_t) (ne2 * ne3) + block_dims[0] - 1) / block_dims[0],
                ((size_t) ne1 + block_dims[1] - 1) / block_dims[1],
                ((size_t) hne0 + block_dims[2] - 1) / block_dims[2]);

            dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

            if (block_nums[0] > 65535) {
                // this is the maximum number of blocks in z direction, fallback to 1D grid kernel
                const size_t total     = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;
                const size_t block_num = ceil_div(total, (size_t) block_size);
                const bool   small_idx =
                    total <= INT32_MAX && ne10 <= INT32_MAX && ne11 <= INT32_MAX &&
                    ne12 <= INT32_MAX && ne13 <= INT32_MAX;
                const sycl::uint3 ne10_fd = small_idx ? init_fastdiv_values((uint64_t) ne10) : sycl::uint3{0, 0, 0};
                const auto launch_unravel = [&](auto small_tag) {
                    constexpr bool SmallIdx = decltype(small_tag)::value;
                    stream->parallel_for(
                        sycl::nd_range<3>(sycl::range<3>(1, 1, block_num) *
                                              sycl::range<3>(1, 1, block_size),
                                          sycl::range<3>(1, 1, block_size)),
                        [=](sycl::nd_item<3> item_ct1) {
                            k_bin_bcast_unravel<bin_op, SmallIdx>(
                                src0_dd, src1_dd, dst_dd, ne0, ne1, ne2, ne3,
                                ne10, ne11, ne12, ne13, s1, s2, s3, s00, s01, s02,
                                s03, s10, s11, s12, s13, ne10_fd, item_ct1);
                        });
                };
                if (small_idx) {
                    launch_unravel(std::true_type{});
                } else {
                    launch_unravel(std::false_type{});
                }
            } else {
                const bool small_idx =
                    ne0 <= INT32_MAX && ne1 <= INT32_MAX && ne2 <= INT32_MAX && ne3 <= INT32_MAX &&
                    ne10 <= INT32_MAX && ne11 <= INT32_MAX && ne12 <= INT32_MAX && ne13 <= INT32_MAX;
                const sycl::uint3 ne10_fd = small_idx ? init_fastdiv_values((uint64_t) ne10) : sycl::uint3{0, 0, 0};
                const auto launch_3d = [&](auto small_tag) {
                    constexpr bool SmallIdx = decltype(small_tag)::value;
                    stream->parallel_for(
                        sycl::nd_range<3>(block_nums * block_dims, block_dims),
                        [=](sycl::nd_item<3> item_ct1) {
                            k_bin_bcast<bin_op, SmallIdx>(
                                src0_dd, src1_dd, dst_dd, ne0, ne1, ne2, ne3,
                                ne10, ne11, ne12, ne13, s1, s2, s3, s00, s01, s02,
                                s03, s10, s11, s12, s13, ne10_fd, item_ct1);
                        });
                };
                if (small_idx) {
                    launch_3d(std::true_type{});
                } else {
                    launch_3d(std::false_type{});
                }
            }
        }
    }
};

// The (src0, src1, dst) type triples bin_bcast computes: f gets a null pointer of each operand's element type.
// The dispatch and supports_op both go through this list, so a triple without a kernel falls back to the CPU.
template <typename F>
static bool bin_bcast_types(ggml_type src0, ggml_type src1, ggml_type dst, F && f) {
    if (src0 == GGML_TYPE_F32 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_F32) {
        f((const float *) nullptr, (const float *) nullptr, (float *) nullptr);
    } else if (src0 == GGML_TYPE_F16 && src1 == GGML_TYPE_F16 && dst == GGML_TYPE_F16) {
        f((const sycl::half *) nullptr, (const sycl::half *) nullptr, (sycl::half *) nullptr);
    } else if (src0 == GGML_TYPE_F16 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_F16) {
        f((const sycl::half *) nullptr, (const float *) nullptr, (sycl::half *) nullptr);
    } else if (src0 == GGML_TYPE_F16 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_F32) {
        f((const sycl::half *) nullptr, (const float *) nullptr, (float *) nullptr);
    } else if (src0 == GGML_TYPE_I32 && src1 == GGML_TYPE_I32 && dst == GGML_TYPE_I32) {
        f((const int32_t *) nullptr, (const int32_t *) nullptr, (int32_t *) nullptr);
    } else if (src0 == GGML_TYPE_I16 && src1 == GGML_TYPE_I16 && dst == GGML_TYPE_I16) {
        f((const int16_t *) nullptr, (const int16_t *) nullptr, (int16_t *) nullptr);
    } else if (src0 == GGML_TYPE_F8_E4M3 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_F8_E4M3) {
        f((const ggml_fp8_e4m3_t *) nullptr, (const float *) nullptr, (ggml_fp8_e4m3_t *) nullptr);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0 == GGML_TYPE_BF16 && src1 == GGML_TYPE_BF16 && dst == GGML_TYPE_BF16) {
        f((const sycl::ext::oneapi::bfloat16 *) nullptr, (const sycl::ext::oneapi::bfloat16 *) nullptr,
          (sycl::ext::oneapi::bfloat16 *) nullptr);
    } else if (src0 == GGML_TYPE_BF16 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_BF16) {
        f((const sycl::ext::oneapi::bfloat16 *) nullptr, (const float *) nullptr,
          (sycl::ext::oneapi::bfloat16 *) nullptr);
#endif
    } else {
        return false;
    }
    return true;
}

bool ggml_sycl_bin_bcast_supports(ggml_type src0, ggml_type src1, ggml_type dst) {
    return bin_bcast_types(src0, src1, dst, [](auto, auto, auto) {});
}

template <class op>
inline void ggml_sycl_op_bin_bcast(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                   ggml_tensor * dst) {
    dpct::queue_ptr main_stream = ctx.stream();
    GGML_TENSOR_BINARY_OP_LOCALS

    const bool supported = bin_bcast_types(src0->type, src1->type, dst->type, [&](auto s0, auto s1, auto d) {
        op()(static_cast<decltype(s0)>(src0->data), static_cast<decltype(s1)>(src1->data),
             static_cast<decltype(d)>(dst->data), ne00, ne01, ne02, ne03, ne10, ne11, ne12, ne13, ne0, ne1, ne2, ne3,
             nb00, nb01, nb02, nb03, nb10, nb11, nb12, nb13, nb0, nb1, nb2, nb3, ggml_is_contiguous(src0),
             ggml_is_contiguous(src1), ggml_is_permuted(src0), ggml_is_permuted(src1), main_stream);
    });
    if (!supported) {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__, ggml_type_name(dst->type),
                ggml_type_name(src0->type), ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }
}

inline void ggml_sycl_op_add(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {

    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_add>>(ctx, dst->src[0], dst->src[1], dst);
}

inline void ggml_sycl_op_sub(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {

    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_sub>>(ctx, dst->src[0], dst->src[1], dst);
}

inline void ggml_sycl_op_mul(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    // Producer-side q8_1 emission for the mat-vec consumer one (view,) node ahead --
    // the GDN second gate. Declines cheaply for every MUL that is not that shape.
    if (ggml_sycl_mul_emit_q8_fast(ctx, dst)) {
        return;
    }
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_mul>>(ctx, dst->src[0], dst->src[1], dst);
}

inline void ggml_sycl_op_div(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {

    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_div>>(ctx, dst->src[0], dst->src[1], dst);
}

inline void ggml_sycl_op_repeat(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    ggml_sycl_op_bin_bcast<bin_bcast_sycl<op_repeat>>(ctx, dst, dst->src[0], dst);
}


void ggml_sycl_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_add(ctx, dst);
}

void ggml_sycl_sub(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_sub(ctx, dst);
}

void ggml_sycl_mul(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_mul(ctx, dst);
}

void ggml_sycl_div(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_div(ctx, dst);
}

void ggml_sycl_repeat(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_repeat(ctx, dst);
}

// fused ADD+ADD: dst = (src0 + src1) + src2. Same indexing as k_bin_bcast, so mixed
// types, broadcast, and non-contiguous layouts that add() already handles also fuse.
template<float (*bin_op)(const float, const float), bool SmallIdx, typename src0_t, typename src1_t, typename src2_t, typename dst_t>
static void k_bin_bcast3(const src0_t * src0, const src1_t * src1, const src2_t * src2, dst_t * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        int64_t ne20, int64_t ne21, int64_t ne22, int64_t ne23,
        size_t s1, size_t s2, size_t s3,
        size_t s00, size_t s01, size_t s02, size_t s03,
        size_t s10, size_t s11, size_t s12, size_t s13,
        size_t s20, size_t s21, size_t s22, size_t s23,
        const sycl::uint3 ne10_fd, const sycl::uint3 ne20_fd,
        const sycl::nd_item<3> & item_ct1) {
    const int64_t i0s = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);
    const int64_t i1  = (int64_t) item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1);
    const int64_t g0  = (int64_t) item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);

    int64_t i2, i3, i11, i12, i13, i21, i22, i23;
    if constexpr (SmallIdx) {
        const uint32_t g0_u = (uint32_t) g0;
        const uint32_t n3_u = (uint32_t) ne3;
        const uint32_t i2_u = g0_u / n3_u;
        const uint32_t i3_u = g0_u - i2_u * n3_u;
        if (i0s >= ne0 || i1 >= ne1 || i2_u >= (uint32_t) ne2 || i3_u >= n3_u) {
            return;
        }
        i2  = (int64_t) i2_u;
        i3  = (int64_t) i3_u;
        const uint32_t i1_u = (uint32_t) i1;
        i11 = (int64_t) (i1_u % (uint32_t) ne11);
        i12 = (int64_t) (i2_u % (uint32_t) ne12);
        i13 = (int64_t) (i3_u % (uint32_t) ne13);
        i21 = (int64_t) (i1_u % (uint32_t) ne21);
        i22 = (int64_t) (i2_u % (uint32_t) ne22);
        i23 = (int64_t) (i3_u % (uint32_t) ne23);
    } else {
        i2 = g0 / ne3;
        i3 = g0 - i2 * ne3;
        if (i0s >= ne0 || i1 >= ne1 || i2 >= ne2 || i3 >= ne3) {
            return;
        }
        i11 = i1 % ne11;
        i12 = i2 % ne12;
        i13 = i3 % ne13;
        i21 = i1 % ne21;
        i22 = i2 % ne22;
        i23 = i3 % ne23;
    }

    const size_t i_src0 = (size_t) i3 * s03 + (size_t) i2 * s02 + (size_t) i1 * s01;
    const size_t i_src1 = (size_t) i13 * s13 + (size_t) i12 * s12 + (size_t) i11 * s11;
    const size_t i_src2 = (size_t) i23 * s23 + (size_t) i22 * s22 + (size_t) i21 * s21;
    const size_t i_dst  = (size_t) i3 * s3 + (size_t) i2 * s2 + (size_t) i1 * s1;

    const src0_t * src0_row = src0 + i_src0;
    const src1_t * src1_row = src1 + i_src1;
    const src2_t * src2_row = src2 + i_src2;
    dst_t *        dst_row  = dst + i_dst;

    const int64_t step = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group_range(2);
    for (int64_t i0 = i0s; i0 < ne0; i0 += step) {
        int64_t i10, i20;
        if constexpr (SmallIdx) {
            const uint32_t i0_u = (uint32_t) i0;
            i10 = (int64_t) fast_div_modulo(i0_u, ne10_fd).y();
            i20 = (int64_t) fast_div_modulo(i0_u, ne20_fd).y();
        } else {
            i10 = i0 % ne10;
            i20 = i0 % ne20;
        }
        const float acc = bin_op((float) src0_row[(size_t) i0 * s00], (float) src1_row[(size_t) i10 * s10]);
        dst_row[i0]     = (dst_t) bin_op(acc, (float) src2_row[(size_t) i20 * s20]);
    }
}

template<float (*bin_op)(const float, const float), bool SmallIdx, typename src0_t, typename src1_t, typename src2_t, typename dst_t>
static void k_bin_bcast3_unravel(const src0_t * src0, const src1_t * src1, const src2_t * src2, dst_t * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t ne10, int64_t ne11, int64_t ne12, int64_t ne13,
        int64_t ne20, int64_t ne21, int64_t ne22, int64_t ne23,
        size_t s1, size_t s2, size_t s3,
        size_t s00, size_t s01, size_t s02, size_t s03,
        size_t s10, size_t s11, size_t s12, size_t s13,
        size_t s20, size_t s21, size_t s22, size_t s23,
        const sycl::uint3 ne10_fd, const sycl::uint3 ne20_fd,
        const sycl::nd_item<3> & item_ct1) {
    const int64_t i     = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                          item_ct1.get_local_id(2);
    const size_t  total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;
    if ((size_t) i >= total) {
        return;
    }

    int64_t i0, i1, i2, i3, i10, i11, i12, i13, i20, i21, i22, i23;
    if constexpr (SmallIdx) {
        const uint32_t ui   = (uint32_t) i;
        const uint32_t u_n0 = (uint32_t) ne0;
        const uint32_t u_n1 = (uint32_t) ne1;
        const uint32_t u_n2 = (uint32_t) ne2;
        const uint32_t r0   = ui / u_n0;
        const uint32_t u_i0 = ui - r0 * u_n0;
        const uint32_t r1   = r0 / u_n1;
        const uint32_t u_i1 = r0 - r1 * u_n1;
        const uint32_t u_i3 = r1 / u_n2;
        const uint32_t u_i2 = r1 - u_i3 * u_n2;
        i0  = (int64_t) u_i0;
        i1  = (int64_t) u_i1;
        i2  = (int64_t) u_i2;
        i3  = (int64_t) u_i3;
        i11 = (int64_t) (u_i1 % (uint32_t) ne11);
        i12 = (int64_t) (u_i2 % (uint32_t) ne12);
        i13 = (int64_t) (u_i3 % (uint32_t) ne13);
        i21 = (int64_t) (u_i1 % (uint32_t) ne21);
        i22 = (int64_t) (u_i2 % (uint32_t) ne22);
        i23 = (int64_t) (u_i3 % (uint32_t) ne23);
        i10 = (int64_t) fast_div_modulo(u_i0, ne10_fd).y();
        i20 = (int64_t) fast_div_modulo(u_i0, ne20_fd).y();
    } else {
        const int64_t r0 = i / ne0;
        i0  = i - r0 * ne0;
        const int64_t r1 = r0 / ne1;
        i1  = r0 - r1 * ne1;
        i3  = r1 / ne2;
        i2  = r1 - i3 * ne2;
        i11 = i1 % ne11;
        i12 = i2 % ne12;
        i13 = i3 % ne13;
        i21 = i1 % ne21;
        i22 = i2 % ne22;
        i23 = i3 % ne23;
        i10 = i0 % ne10;
        i20 = i0 % ne20;
    }

    const size_t i_src0 = (size_t) i3 * s03 + (size_t) i2 * s02 + (size_t) i1 * s01;
    const size_t i_src1 = (size_t) i13 * s13 + (size_t) i12 * s12 + (size_t) i11 * s11;
    const size_t i_src2 = (size_t) i23 * s23 + (size_t) i22 * s22 + (size_t) i21 * s21;
    const size_t i_dst  = (size_t) i3 * s3 + (size_t) i2 * s2 + (size_t) i1 * s1;

    const float acc = bin_op((float) src0[i_src0 + (size_t) i0 * s00], (float) src1[i_src1 + (size_t) i10 * s10]);
    dst[i_dst + i0] = (dst_t) bin_op(acc, (float) src2[i_src2 + (size_t) i20 * s20]);
}

template<float (*bin_op)(const float, const float), typename src0_t, typename src1_t, typename src2_t, typename dst_t>
static void launch_bin_bcast3(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                              const ggml_tensor * src2, ggml_tensor * dst) {
    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_TENSOR_TERNARY_OP_LOCALS

    int64_t nr1[4] = { ne10 / ne0, ne11 / ne1, ne12 / ne2, ne13 / ne3 };
    int64_t nr2[4] = { ne20 / ne0, ne21 / ne1, ne22 / ne2, ne23 / ne3 };

    int64_t cne[]  = { ne0, ne1, ne2, ne3 };
    int64_t cne0[] = { ne00, ne01, ne02, ne03 };
    int64_t cne1[] = { ne10, ne11, ne12, ne13 };
    int64_t cne2[] = { ne20, ne21, ne22, ne23 };
    size_t  cnb[]  = { nb0, nb1, nb2, nb3 };
    size_t  cnb0[] = { nb00, nb01, nb02, nb03 };
    size_t  cnb1[] = { nb10, nb11, nb12, nb13 };
    size_t  cnb2[] = { nb20, nb21, nb22, nb23 };

    auto collapse = [](int64_t cne[]) {
        cne[0] *= cne[1];
        cne[1] = cne[2];
        cne[2] = cne[3];
        cne[3] = 1;
    };

    auto collapse_nb = [](size_t cnb[], int64_t cne[]) {
        cnb[1] *= cne[1];
        cnb[2] *= cne[2];
        cnb[3] *= cne[3];
    };

    const bool can_collapse = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(src2) &&
                              !ggml_is_permuted(src0) && !ggml_is_permuted(src1) && !ggml_is_permuted(src2);
    if (can_collapse) {
        for (int i = 0; i < 4; i++) {
            if (nr1[i] != 1 || nr2[i] != 1) {
                break;
            }
            if (i > 0) {
                collapse_nb(cnb, cne);
                collapse_nb(cnb0, cne0);
                collapse_nb(cnb1, cne1);
                collapse_nb(cnb2, cne2);
                collapse(cne);
                collapse(cne0);
                collapse(cne1);
                collapse(cne2);
            }
        }
    }

    {
        int64_t ne0 = cne[0];
        int64_t ne1 = cne[1];
        int64_t ne2 = cne[2];
        int64_t ne3 = cne[3];

        int64_t ne10 = cne1[0];
        int64_t ne11 = cne1[1];
        int64_t ne12 = cne1[2];
        int64_t ne13 = cne1[3];

        int64_t ne20 = cne2[0];
        int64_t ne21 = cne2[1];
        int64_t ne22 = cne2[2];
        int64_t ne23 = cne2[3];

        size_t s1 = cnb[1] / sizeof(dst_t);
        size_t s2 = cnb[2] / sizeof(dst_t);
        size_t s3 = cnb[3] / sizeof(dst_t);

        size_t s00 = cnb0[0] / sizeof(src0_t);
        size_t s01 = cnb0[1] / sizeof(src0_t);
        size_t s02 = cnb0[2] / sizeof(src0_t);
        size_t s03 = cnb0[3] / sizeof(src0_t);

        size_t s10 = cnb1[0] / sizeof(src1_t);
        size_t s11 = cnb1[1] / sizeof(src1_t);
        size_t s12 = cnb1[2] / sizeof(src1_t);
        size_t s13 = cnb1[3] / sizeof(src1_t);

        size_t s20 = cnb2[0] / sizeof(src2_t);
        size_t s21 = cnb2[1] / sizeof(src2_t);
        size_t s22 = cnb2[2] / sizeof(src2_t);
        size_t s23 = cnb2[3] / sizeof(src2_t);

        GGML_ASSERT(cnb[0] % sizeof(dst_t) == 0 && cnb[1] % sizeof(dst_t) == 0 && cnb[2] % sizeof(dst_t) == 0 &&
                    cnb[3] % sizeof(dst_t) == 0);
        GGML_ASSERT(cnb0[0] % sizeof(src0_t) == 0 && cnb0[1] % sizeof(src0_t) == 0 && cnb0[2] % sizeof(src0_t) == 0 &&
                    cnb0[3] % sizeof(src0_t) == 0);
        GGML_ASSERT(cnb1[0] % sizeof(src1_t) == 0 && cnb1[1] % sizeof(src1_t) == 0 && cnb1[2] % sizeof(src1_t) == 0 &&
                    cnb1[3] % sizeof(src1_t) == 0);
        GGML_ASSERT(cnb2[0] % sizeof(src2_t) == 0 && cnb2[1] % sizeof(src2_t) == 0 && cnb2[2] % sizeof(src2_t) == 0 &&
                    cnb2[3] % sizeof(src2_t) == 0);

        const src0_t * src0_dd = (const src0_t *) src0->data;
        const src1_t * src1_dd = (const src1_t *) src1->data;
        const src2_t * src2_dd = (const src2_t *) src2->data;
        dst_t *        dst_dd  = (dst_t *) dst->data;

        const int block_size = 128;
        int64_t   hne0       = std::max(ne0 / 2LL, 1LL);

        sycl::range<3> block_dims(1, 1, 1);
        block_dims[2] = (size_t) std::min<int64_t>(hne0, block_size);
        block_dims[1] = (size_t) std::min<int64_t>(ne1, block_size / (int64_t) block_dims[2]);
        block_dims[0] = (size_t) std::min<int64_t>(
            std::min<int64_t>(ne2 * ne3, block_size / (int64_t) block_dims[2] / (int64_t) block_dims[1]),
            64);

        sycl::range<3> block_nums(((size_t) (ne2 * ne3) + block_dims[0] - 1) / block_dims[0],
                                  ((size_t) ne1 + block_dims[1] - 1) / block_dims[1],
                                  ((size_t) hne0 + block_dims[2] - 1) / block_dims[2]);

        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

        if (block_nums[0] > 65535) {
            const size_t total     = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;
            const size_t block_num = ceil_div(total, (size_t) block_size);
            const bool   small_idx =
                total <= INT32_MAX &&
                ne10 <= INT32_MAX && ne11 <= INT32_MAX && ne12 <= INT32_MAX && ne13 <= INT32_MAX &&
                ne20 <= INT32_MAX && ne21 <= INT32_MAX && ne22 <= INT32_MAX && ne23 <= INT32_MAX;
            const sycl::uint3 ne10_fd = small_idx ? init_fastdiv_values((uint64_t) ne10) : sycl::uint3{0, 0, 0};
            const sycl::uint3 ne20_fd = small_idx ? init_fastdiv_values((uint64_t) ne20) : sycl::uint3{0, 0, 0};
            const auto launch_unravel = [&](auto small_tag) {
                constexpr bool SmallIdx = decltype(small_tag)::value;
                stream->parallel_for(
                    sycl::nd_range<3>(sycl::range<3>(1, 1, block_num) * sycl::range<3>(1, 1, block_size),
                                      sycl::range<3>(1, 1, block_size)),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_bin_bcast3_unravel<bin_op, SmallIdx>(
                            src0_dd, src1_dd, src2_dd, dst_dd, ne0, ne1, ne2, ne3,
                            ne10, ne11, ne12, ne13, ne20, ne21, ne22, ne23, s1, s2, s3, s00, s01, s02,
                            s03, s10, s11, s12, s13, s20, s21, s22, s23, ne10_fd, ne20_fd,
                            item_ct1);
                    });
            };
            if (small_idx) {
                launch_unravel(std::true_type{});
            } else {
                launch_unravel(std::false_type{});
            }
        } else {
            const bool small_idx =
                ne0 <= INT32_MAX && ne1 <= INT32_MAX && ne2 <= INT32_MAX && ne3 <= INT32_MAX &&
                ne10 <= INT32_MAX && ne11 <= INT32_MAX && ne12 <= INT32_MAX && ne13 <= INT32_MAX &&
                ne20 <= INT32_MAX && ne21 <= INT32_MAX && ne22 <= INT32_MAX && ne23 <= INT32_MAX;
            const sycl::uint3 ne10_fd = small_idx ? init_fastdiv_values((uint64_t) ne10) : sycl::uint3{0, 0, 0};
            const sycl::uint3 ne20_fd = small_idx ? init_fastdiv_values((uint64_t) ne20) : sycl::uint3{0, 0, 0};
            const auto launch_3d = [&](auto small_tag) {
                constexpr bool SmallIdx = decltype(small_tag)::value;
                stream->parallel_for(
                    sycl::nd_range<3>(block_nums * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_bin_bcast3<bin_op, SmallIdx>(
                            src0_dd, src1_dd, src2_dd, dst_dd, ne0, ne1, ne2, ne3,
                            ne10, ne11, ne12, ne13, ne20, ne21, ne22, ne23, s1, s2, s3, s00,
                            s01, s02, s03, s10, s11, s12, s13, s20, s21, s22, s23,
                            ne10_fd, ne20_fd, item_ct1);
                    });
            };
            if (small_idx) {
                launch_3d(std::true_type{});
            } else {
                launch_3d(std::false_type{});
            }
        }
    }
}

void ggml_sycl_op_add_add_fused(ggml_backend_sycl_context & ctx, ggml_tensor * add0, ggml_tensor * add1) {
    const ggml_tensor * src0 = add0->src[0];
    const ggml_tensor * src1 = add0->src[1];
    const ggml_tensor * src2 = add1->src[1];
    ggml_tensor *       dst  = add1;

    GGML_ASSERT(add1->src[0] == add0);
    GGML_ASSERT(ggml_sycl_add_kernel_supports(src0->type, src1->type, add0->type));
    GGML_ASSERT(ggml_sycl_add_kernel_supports(add0->type, src2->type, dst->type));

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32) {
        launch_bin_bcast3<op_add, float, float, float, float>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && src2->type == GGML_TYPE_F16 &&
               dst->type == GGML_TYPE_F16) {
        launch_bin_bcast3<op_add, sycl::half, sycl::half, sycl::half, sycl::half>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F32 &&
               dst->type == GGML_TYPE_F16) {
        launch_bin_bcast3<op_add, sycl::half, float, float, sycl::half>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && src2->type == GGML_TYPE_F32 &&
               dst->type == GGML_TYPE_F16) {
        launch_bin_bcast3<op_add, sycl::half, sycl::half, float, sycl::half>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F16 &&
               dst->type == GGML_TYPE_F16) {
        launch_bin_bcast3<op_add, sycl::half, float, sycl::half, sycl::half>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 && src2->type == GGML_TYPE_I32 &&
               dst->type == GGML_TYPE_I32) {
        launch_bin_bcast3<op_add, int32_t, int32_t, int32_t, int32_t>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16 && src2->type == GGML_TYPE_I16 &&
               dst->type == GGML_TYPE_I16) {
        launch_bin_bcast3<op_add, int16_t, int16_t, int16_t, int16_t>(ctx, src0, src1, src2, dst);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && src2->type == GGML_TYPE_BF16 &&
               dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast3<op_add, sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16,
                          sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_F32 &&
               dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast3<op_add, sycl::ext::oneapi::bfloat16, float, float, sycl::ext::oneapi::bfloat16>(
            ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && src2->type == GGML_TYPE_F32 &&
               dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast3<op_add, sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16, float,
                          sycl::ext::oneapi::bfloat16>(ctx, src0, src1, src2, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && src2->type == GGML_TYPE_BF16 &&
               dst->type == GGML_TYPE_BF16) {
        launch_bin_bcast3<op_add, sycl::ext::oneapi::bfloat16, float, sycl::ext::oneapi::bfloat16,
                          sycl::ext::oneapi::bfloat16>(ctx, src0, src1, src2, dst);
#endif
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s, src1: %s, src2: %s\n", __func__,
                ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type),
                ggml_type_name(src2->type));
        GGML_ABORT("fatal error");
    }
}
