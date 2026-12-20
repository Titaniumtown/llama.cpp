#include "cpy.hpp"

#include <cstdint>
#include <float.h>
#include <type_traits>
#include <vector>

#include "convert.hpp"
#include "dequantize.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml-sycl/reorder.hpp"
#include "ggml.h"

static void cpy_1_f32_f32(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    float *       dsti = (float *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f32_f16(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    sycl::half *  dsti = (sycl::half *) cdsti;

    *dsti = sycl::vec<float, 1>(*xi).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

static void cpy_1_f16_f16(const char * cxi, char * cdsti) {
    const sycl::half * xi   = (const sycl::half *) cxi;
    sycl::half *       dsti = (sycl::half *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f16_f32(const char * cxi, char * cdsti) {
    const sycl::half * xi   = (const sycl::half *) cxi;
    float *            dsti = (float *) cdsti;

    *dsti = *xi;
}

static void cpy_1_i16_i16(const char * cxi, char * cdsti) {
    const int16_t * xi   = (const int16_t *) cxi;
    int16_t *       dsti = (int16_t *) cdsti;

    *dsti = *xi;
}

static void cpy_1_i32_i32(const char * cxi, char * cdsti) {
    const int32_t * xi   = (const int32_t *) cxi;
    int32_t *       dsti = (int32_t *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f32_i32(const char * cxi, char * cdsti) {
    const float * xi     = (const float *) cxi;
    int32_t *     dsti   = (int32_t *) cdsti;

    *dsti = (int32_t) *xi;
}

static void cpy_1_i32_f32(const char * cxi, char * cdsti) {
    const int32_t * xi   = (const int32_t *) cxi;
    float *         dsti = (float *) cdsti;

    *dsti = (float) *xi;
}

static void cpy_1_f8_e4m3_f8_e4m3(const char * cxi, char * cdsti) {
    const ggml_fp8_e4m3_t * xi   = (const ggml_fp8_e4m3_t *) cxi;
    ggml_fp8_e4m3_t *       dsti = (ggml_fp8_e4m3_t *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f8_e4m3_f32(const char * cxi, char * cdsti) {
    const ggml_fp8_e4m3_t * xi   = (const ggml_fp8_e4m3_t *) cxi;
    float *                 dsti = (float *) cdsti;

    *dsti = ggml_sycl_cast<float>(*xi);
}

static void cpy_1_f32_f8_e4m3(const char * cxi, char * cdsti) {
    const float *         xi   = (const float *) cxi;
    ggml_fp8_e4m3_t *     dsti = (ggml_fp8_e4m3_t *) cdsti;

    *dsti = ggml_sycl_cast<ggml_fp8_e4m3_t>(*xi);
}

static void cpy_1_f8_e4m3_f16(const char * cxi, char * cdsti) {
    const ggml_fp8_e4m3_t * xi   = (const ggml_fp8_e4m3_t *) cxi;
    sycl::half *            dsti = (sycl::half *) cdsti;

    *dsti = ggml_sycl_cast<sycl::half>(*xi);
}

static void cpy_1_f16_f8_e4m3(const char * cxi, char * cdsti) {
    const sycl::half *    xi   = (const sycl::half *) cxi;
    ggml_fp8_e4m3_t *     dsti = (ggml_fp8_e4m3_t *) cdsti;

    *dsti = ggml_sycl_cast<ggml_fp8_e4m3_t>(*xi);
}

#ifdef GGML_SYCL_HAS_BF16
static void cpy_1_f32_bf16(const char * cxi, char * cdsti) {
    const float * xi   = (const float *) cxi;
    sycl::ext::oneapi::bfloat16 *  dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = sycl::ext::oneapi::bfloat16(*xi);
}

static void cpy_1_bf16_f32(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    float *            dsti = (float *) cdsti;

    *dsti = static_cast<float>(*xi);
}

static void cpy_1_bf16_bf16(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    sycl::ext::oneapi::bfloat16 *       dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = *xi;
}

static void cpy_1_f16_bf16(const char * cxi, char * cdsti) {
    const sycl::half * xi   = (const sycl::half *) cxi;
    sycl::ext::oneapi::bfloat16 *  dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = sycl::ext::oneapi::bfloat16(static_cast<float>(*xi));
}

static void cpy_1_bf16_f16(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    sycl::half *            dsti = (sycl::half *) cdsti;

    *dsti = sycl::half(static_cast<float>(*xi));
}

static void cpy_1_f8_e4m3_bf16(const char * cxi, char * cdsti) {
    const ggml_fp8_e4m3_t *         xi   = (const ggml_fp8_e4m3_t *) cxi;
    sycl::ext::oneapi::bfloat16 *   dsti = (sycl::ext::oneapi::bfloat16 *) cdsti;

    *dsti = ggml_sycl_cast<sycl::ext::oneapi::bfloat16>(*xi);
}

static void cpy_1_bf16_f8_e4m3(const char * cxi, char * cdsti) {
    const sycl::ext::oneapi::bfloat16 * xi   = (const sycl::ext::oneapi::bfloat16 *) cxi;
    ggml_fp8_e4m3_t *                   dsti = (ggml_fp8_e4m3_t *) cdsti;

    *dsti = ggml_sycl_cast<ggml_fp8_e4m3_t>(*xi);
}
#endif

struct cpy_coords {
    int64_t i0;
    int64_t i1;
    int64_t i2;
    int64_t i3;
};

template <bool SmallIdx>
static __dpct_inline__ cpy_coords unpack_cpy_coords(
        const int64_t i, const int64_t ne0, const int64_t ne1, const int64_t ne2) {
    if constexpr (SmallIdx) {
        const uint32_t n0   = (uint32_t) ne0;
        const uint32_t n01  = n0 * (uint32_t) ne1;
        const uint32_t n012 = n01 * (uint32_t) ne2;
        const uint32_t iu   = (uint32_t) i;
        const uint32_t i3   = iu / n012;
        const uint32_t r3   = iu - i3 * n012;
        const uint32_t i2   = r3 / n01;
        const uint32_t r2   = r3 - i2 * n01;
        const uint32_t i1   = r2 / n0;
        const uint32_t i0   = r2 - i1 * n0;
        return { (int64_t) i0, (int64_t) i1, (int64_t) i2, (int64_t) i3 };
    } else {
        const int64_t n01  = ne0 * ne1;
        const int64_t n012 = n01 * ne2;
        const int64_t i3   = i / n012;
        const int64_t r3   = i - i3 * n012;
        const int64_t i2   = r3 / n01;
        const int64_t r2   = r3 - i2 * n01;
        const int64_t i1   = r2 / ne0;
        const int64_t i0   = r2 - i1 * ne0;
        return { i0, i1, i2, i3 };
    }
}

template <bool SmallIdx, int qk = 1>
static __dpct_inline__ size_t cpy_offset(const int64_t i, const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                         const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3) {
    const cpy_coords c = unpack_cpy_coords<SmallIdx>(i, ne0, ne1, ne2);
    size_t i0b;
    if constexpr (qk > 1) {
        i0b = SmallIdx ? (size_t) ((uint32_t) c.i0 / (uint32_t) qk) : (size_t) (c.i0 / qk);
    } else {
        i0b = (size_t) c.i0;
    }
    return i0b * nb0 + (size_t) c.i1 * nb1 + (size_t) c.i2 * nb2 + (size_t) c.i3 * nb3;
}

template <cpy_kernel_t cpy_1, bool SmallIdx>
static void cpy_f32_f16(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                        const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                        const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10,
                        const size_t nb11, const size_t nb12, const size_t nb13, const sycl::nd_item<3> & item_ct1) {
    const int64_t i = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= ne) {
        return;
    }

    const size_t x_offset   = cpy_offset<SmallIdx>(i, ne00, ne01, ne02, nb00, nb01, nb02, nb03);
    const size_t dst_offset = cpy_offset<SmallIdx>(i, ne10, ne11, ne12, nb10, nb11, nb12, nb13);

    cpy_1(cx + x_offset, cdst + dst_offset);
}


/* quantized type same copy */
template<typename T>
static void cpy_blck_q_q(const char * cxi, char * cdsti) {
    const T * xi = (const T *) cxi;
    T * dsti = (T *) cdsti;
    *dsti = *xi;
}


static void cpy_blck_q8_0_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *) (cdsti);

    for (int j = 0; j < QK8_0; j += 2) {
        sycl::float2 dq;
        dequantize_q8_0(cxi, 0, j, dq);
        *(cdstf + j)     = dq.x();
        *(cdstf + j + 1) = dq.y();
    }
}

static void cpy_blck_q2_0_f32(const char * cxi, char * cdsti) {
    const block_q2_0 * xi = (const block_q2_0 *) cxi;
    float * cdstf = (float *) cdsti;

    const float d = xi->d;

    for (int j = 0; j < QK2_0; ++j) {
        const int byte_index = j / 4;
        const int bit_offset = (j % 4) * 2;
        const int q = (xi->qs[byte_index] >> bit_offset) & 0x3;
        cdstf[j] = (float) (q - 1) * d;
    }
}



template <dequantize_kernel_t dequant, int qk> static void cpy_blck_q_f32(const char * cxi, char * cdsti) {
    float * cdstf = (float *) (cdsti);

    for (int j = 0; j < qk / 2; j++) {
        sycl::float2 dq;
        dequant(cxi, 0, j, dq);
        *(cdstf + j)          = dq.x();
        *(cdstf + j + qk / 2) = dq.y();
    }
}


template <typename T, int qk, bool SmallIdx>
static void cpy_q_q(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                    const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                    const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                    const size_t nb12, const size_t nb13, const sycl::nd_item<3> & item_ct1) {
    const int64_t i = ((int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2)) * qk;

    if (i >= ne) {
        return;
    }

    const size_t x_offset   = cpy_offset<SmallIdx, qk>(i, ne00, ne01, ne02, nb00, nb01, nb02, nb03);
    const size_t dst_offset = cpy_offset<SmallIdx, qk>(i, ne10, ne11, ne12, nb10, nb11, nb12, nb13);

    cpy_blck_q_q<T>(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_blck, int qk, bool SmallIdx>
static void cpy_q_f32(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                      const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                      const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                      const size_t nb12, const size_t nb13, const sycl::nd_item<3> & item_ct1) {
    const int64_t i = ((int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2)) * qk;

    if (i >= ne) {
        return;
    }

    const size_t x_offset   = cpy_offset<SmallIdx, qk>(i, ne00, ne01, ne02, nb00, nb01, nb02, nb03);
    const size_t dst_offset = cpy_offset<SmallIdx>(i, ne10, ne11, ne12, nb10, nb11, nb12, nb13);

    cpy_blck(cx + x_offset, cdst + dst_offset);
}

template <cpy_kernel_t cpy_1, bool check_fp16 = false>
static void launch_cpy_flt(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                           const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                           const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                           const size_t nb12, const size_t nb13, queue_ptr stream) {
    const size_t num_blocks = ceil_div((size_t) ne, (size_t) SYCL_CPY_BLOCK_SIZE);
    if constexpr (check_fp16) {
        dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    }
    const auto submit = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cpy_f32_f16<cpy_1, SmallIdx>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                             nb10, nb11, nb12, nb13, item_ct1);
            });
    };
    if (ne > 0 && ne <= INT32_MAX) {
        submit(std::true_type{});
    } else {
        submit(std::false_type{});
    }
}

template <cpy_kernel_t cpy_blck, int qk>
static void launch_cpy_q_f32(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                             const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                             const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                             const size_t nb12, const size_t nb13, queue_ptr stream) {
    GGML_ASSERT(ne % qk == 0);
    const size_t num_blocks = ceil_div((size_t) ne / qk, SYCL_CPY_BLOCK_SIZE);
    const auto submit = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cpy_q_f32<cpy_blck, qk, SmallIdx>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11,
                                                  ne12, nb10, nb11, nb12, nb13, item_ct1);
            });
    };
    if (ne > 0 && ne <= INT32_MAX) {
        submit(std::true_type{});
    } else {
        submit(std::false_type{});
    }
}

template <typename T, int qk>
static void launch_cpy_q_q(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                           const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                           const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                           const size_t nb12, const size_t nb13, queue_ptr stream) {
    GGML_ASSERT(ne % qk == 0);
    const size_t num_blocks = ceil_div((size_t) ne / qk, SYCL_CPY_BLOCK_SIZE);
    const auto submit = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cpy_q_q<T, qk, SmallIdx>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                         nb11, nb12, nb13, item_ct1);
            });
    };
    if (ne > 0 && ne <= INT32_MAX) {
        submit(std::true_type{});
    } else {
        submit(std::false_type{});
    }
}

static void ggml_cpy_f16_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f16_f32, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f32_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f32_f32, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

// Copy of transposed matrices to a contiguous dst, as CUDA cpy_scalar_transpose: each 32x32 tile goes through SLM, so reads and writes coalesce.
// T sets only the element size: 4 bytes for f32 and i32, 2 bytes for f16, bf16 and i16.
template <typename T>
static void ggml_cpy_transpose_sycl(const char * cx, char * cdst, const int64_t ne00, const int64_t ne01,
                                    const int64_t nmat, queue_ptr stream) {
    constexpr int TILE = 32;
    constexpr int ROWS = 8;
    const T *     src  = (const T *) cx;
    T *           dst  = (T *) cdst;
    const int64_t n    = ne00 * ne01;
    const sycl::range<3> grid(nmat, (ne00 + TILE - 1) / TILE * ROWS, (ne01 + TILE - 1) / TILE * TILE);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<T, 2> tile(sycl::range<2>(TILE, TILE + 1), cgh);
        cgh.parallel_for(sycl::nd_range<3>(grid, sycl::range<3>(1, ROWS, TILE)), [=](sycl::nd_item<3> it) {
            const int     lx = it.get_local_id(2);
            const int     ly = it.get_local_id(1);
            const int64_t r0 = it.get_group(1) * TILE;
            const int64_t c0 = it.get_group(2) * TILE;
            const T *     s  = src + it.get_group(0) * n;
            T *           d  = dst + it.get_group(0) * n;
            for (int j = 0; j < TILE; j += ROWS) {
                if (r0 + ly + j < ne00 && c0 + lx < ne01) {
                    tile[ly + j][lx] = s[(r0 + ly + j) * ne01 + c0 + lx];
                }
            }
            sycl::group_barrier(it.get_group());
            for (int j = 0; j < TILE; j += ROWS) {
                if (c0 + ly + j < ne01 && r0 + lx < ne00) {
                    d[(c0 + ly + j) * ne00 + r0 + lx] = tile[lx][ly + j];
                }
            }
        });
    });
}

// Batched flat copy: `count` independent CPY ops that share one ne/nb pair, merged
// into a single launch. The per-op index arithmetic below is cpy_f32_f16()'s verbatim --
// only the base pointers vary, selected by the second grid dimension.
//
// This exists for the recurrent rollback snapshots ([TAG_RECURRENT_ROLLBACK_SPLITS] in
// delta-net-base.cpp): with speculative decoding a conv state is written back once per
// rollback slot, so a K=4 model emits 4 ggml_cpy of 122 KB each per layer, per graph. At
// that size it is launch-bound (~50 GB/s against a 457 GB/s wall), so
// four launches cost four times one launch and move no more data.
struct cpy_batch_ptrs {
    const char * src[GGML_SYCL_CPY_BATCH_MAX];
    char *       dst[GGML_SYCL_CPY_BATCH_MAX];
};

template <cpy_kernel_t cpy_1, bool SmallIdx>
static void cpy_flt_batch(cpy_batch_ptrs p, const int64_t ne, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02,
                          const size_t nb03, const int64_t ne10, const int64_t ne11, const int64_t ne12,
                          const size_t nb10, const size_t nb11, const size_t nb12, const size_t nb13,
                          const sycl::nd_item<3> & item_ct1) {
    const int64_t i = (int64_t) item_ct1.get_local_range(2) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= ne) {
        return;
    }
    const int t = item_ct1.get_group(1);

    const size_t x_offset   = cpy_offset<SmallIdx>(i, ne00, ne01, ne02, nb00, nb01, nb02, nb03);
    const size_t dst_offset = cpy_offset<SmallIdx>(i, ne10, ne11, ne12, nb10, nb11, nb12, nb13);

    cpy_1(p.src[t] + x_offset, p.dst[t] + dst_offset);
}

static void ggml_cpy_f32_f32_batch_sycl(cpy_batch_ptrs p, const int count, const int64_t ne, const int64_t ne00,
                                        const int64_t ne01, const int64_t ne02, const size_t nb00, const size_t nb01,
                                        const size_t nb02, const size_t nb03, const int64_t ne10, const int64_t ne11,
                                        const int64_t ne12, const size_t nb10, const size_t nb11, const size_t nb12,
                                        const size_t nb13, queue_ptr stream) {
    const size_t num_blocks = ceil_div((size_t) ne, (size_t) SYCL_CPY_BLOCK_SIZE);
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    const auto submit = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, count, num_blocks) * sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE),
                              sycl::range<3>(1, 1, SYCL_CPY_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                cpy_flt_batch<cpy_1_f32_f32, SmallIdx>(p, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                                       nb10, nb11, nb12, nb13, item_ct1);
            });
    };
    if (ne > 0 && ne <= INT32_MAX) {
        submit(std::true_type{});
    } else {
        submit(std::false_type{});
    }
}

static void ggml_cpy_f32_f16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f32_f16, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f32_i32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f32_i32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_i32_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_i32_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f8_e4m3_f8_e4m3_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                          const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                          const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                          const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f8_e4m3_f8_e4m3>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f8_e4m3_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                      const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                      const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f8_e4m3_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f32_f8_e4m3_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                      const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                      const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f32_f8_e4m3>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f8_e4m3_f16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                      const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                      const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f8_e4m3_f16, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f16_f8_e4m3_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                      const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                      const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f16_f8_e4m3, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q8_0_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q8_0_f32, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q2_0_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q2_0_f32, QK2_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q4_0_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q_f32<dequantize_q4_0, QK4_0>, QK4_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q4_1_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q_f32<dequantize_q4_1, QK4_1>, QK4_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q5_0_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q_f32<dequantize_q5_0, QK5_0>, QK5_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q5_1_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q_f32<dequantize_q5_1, QK5_1>, QK5_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_mxfp4_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                    const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                    const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                    const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_f32<cpy_blck_q_f32<dequantize_mxfp4, QK_MXFP4>, QK_MXFP4>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static bool ggml_sycl_is_quantized_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_can_quantize_rows_sycl(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ4_NL:
            return true;
        default:
            return false;
    }
}

template <typename SrcScalar>
static inline float ggml_sycl_src_to_f32(const SrcScalar & x) {
    return (float) x;
}

#ifdef GGML_SYCL_HAS_BF16
template <>
inline float ggml_sycl_src_to_f32<sycl::ext::oneapi::bfloat16>(const sycl::ext::oneapi::bfloat16 & x) {
    return static_cast<float>(x);
}

template <>
inline float ggml_sycl_src_to_f32<ggml_bf16_t>(const ggml_bf16_t & x) {
    union {
        uint32_t u32;
        float f32;
    } value;

    value.u32 = (uint32_t) x.bits << 16;
    return value.f32;
}
#endif

template <typename SrcScalar, cpy_kernel_t quantize_block, int qk>
static void ggml_sycl_quantize_rows_q(const char * cx, char * cdst, const int64_t ne,
                                      const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                      const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                      const int64_t ne10, const int64_t ne11, const int64_t ne12,
                                      const size_t nb10, const size_t nb11, const size_t nb12, const size_t nb13,
                                      queue_ptr stream, const int reorder_seg = 0) {
    GGML_ASSERT(ne % qk == 0);
    GGML_ASSERT(ne00 % qk == 0);

    const int64_t total_blocks = ne / qk;
    constexpr int block_size = 256;
    const int64_t grid_size = ceil_div(total_blocks, (int64_t) block_size);

    const auto submit = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(sycl::nd_range<1>(grid_size * block_size, block_size),
                            [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t block_idx = item_ct1.get_global_linear_id();
            if (block_idx >= total_blocks) {
                return;
            }

            const int64_t i = block_idx * qk;

            const size_t x_offset = cpy_offset<SmallIdx>(i, ne00, ne01, ne02, nb00, nb01, nb02, nb03);
            const cpy_coords c1 = unpack_cpy_coords<SmallIdx>(i, ne10, ne11, ne12);
            const int64_t i10 = c1.i0;
            const int64_t i11 = c1.i1;
            const int64_t i12 = c1.i2;
            const int64_t i13 = c1.i3;
            const size_t dst_offset =
                (SmallIdx ? (size_t) ((uint32_t) i10 / (uint32_t) qk) : (size_t) (i10 / qk)) * nb10 +
                (size_t) i11 * nb11 + (size_t) i12 * nb12 + (size_t) i13 * nb13;

        float xf[qk];
        if (nb00 == sizeof(SrcScalar)) {
            const SrcScalar * src_row = (const SrcScalar *) (cx + x_offset);
            for (int j = 0; j < qk; ++j) {
                xf[j] = ggml_sycl_src_to_f32(src_row[j]);
            }
        } else {
            for (int j = 0; j < qk; ++j) {
                const SrcScalar * src_val = (const SrcScalar *) (cx + x_offset + j * nb00);
                xf[j] = ggml_sycl_src_to_f32(*src_val);
            }
        }

        if constexpr (qk == QK4_0 || qk == QK5_1) {
            if (reorder_seg > 0) {
                // Row-split layout for q4_0/q5_1, written ELEMENT-MAJOR so the tile
                // loader walks a segment as one contiguous run:
                //     [seg/2 nibble bytes][seg/8 5th-bit plane][seg/8 (d,m) half2 tail]
                // byte l of the nibble plane holds elements 2l (low) and 2l+1 (high);
                // bit e of the qh plane (byte e/8, bit e%8) is element e's 5th bit;
                // the scale pair for elements [32*jb,32*jb+32) is half2 jb of the tail.
                //
                // This is deliberately NOT the block layout. block_q4_0 packs elements
                // j and j+16 into byte j; block_q5_1 packs them with a separate 5th-bit
                // plane. The reader decides the order, so the writer must match the
                // reader -- and the reader is the side that has to be right.
                const int64_t blk    = i10 / qk;
                const int64_t segblk = reorder_seg / qk;
                const int64_t g      = blk / segblk;
                const int64_t jb     = blk - g * segblk;
                const float   *xb    = xf;
                char * segp  = cdst + i11*nb11 + i12*nb12 + i13*nb13
                             + (size_t) g * (qk == QK4_0 ? segbytes_q4(reorder_seg, segblk)
                                                         : segbytes_q5(reorder_seg, segblk));
                // Per BLOCK, not per segment: e below is the block-local element index,
                // so without the jb offset every block in a segment writes its 32
                // nibbles onto the SAME 16 bytes and block 7 overwrites blocks 0..6.
                // The tile loader reads nibbles at row + eg/2 with eg ABSOLUTE, i.e.
                // segp + jb*(qk/2) -- which was never written, so it read
                // uninitialised device memory for 7 of every 8 blocks and the logits
                // came back NaN. The 5th-bit plane and the (d,m) tail were already
                // indexed by jb; only this plane was not.
                uint8_t     * nib   = (uint8_t *) segp + (size_t) jb * (qk / 2);
                if constexpr (qk == QK4_0) {
                    float amax = 0.0f, vmax = 0.0f;
                    for (int j = 0; j < qk; ++j) {
                        const float v = xb[j];
                        if (amax < sycl::fabs(v)) { amax = sycl::fabs(v); vmax = v; }
                    }
                    const float d  = vmax / -8;
                    const float id = d ? 1.0f/d : 0.0f;
                    for (int e = 0; e < qk; ++e) {
                        const uint8_t q = dpct::min(15, (int8_t)(xb[e]*id + 8.5f));
                        nib[e>>1] = (e & 1) ? (uint8_t)((nib[e>>1] & 0x0F) | (q << 4))
                                             : (uint8_t)((nib[e>>1] & 0xF0) |  q);
                    }
                    ((sycl::half *) (segp + reorder_seg/2))[jb] = sycl::half(d);
                } else {
                    float mn = xb[0], mx = xb[0];
                    for (int j = 1; j < qk; ++j) { mn = xb[j] < mn ? xb[j] : mn; mx = xb[j] > mx ? xb[j] : mx; }
                    const float d  = (mx - mn) / 31;
                    const float id = d ? 1.0f/d : 0.0f;
                    uint32_t qh = 0;
                    for (int e = 0; e < qk; ++e) {
                        const uint8_t q = (uint8_t)((xb[e] - mn) * id + 0.5f);
                        nib[e>>1] = (e & 1) ? (uint8_t)((nib[e>>1] & 0x0F) | ((q & 0x0F) << 4))
                                             : (uint8_t)((nib[e>>1] & 0xF0) |  (q & 0x0F));
                        qh |= ((q & 0x10u) >> 4) << e;
                    }
                    memcpy(segp + reorder_seg/2 + (size_t) jb*4, &qh, sizeof(qh));
                    ((sycl::half2 *) (segp + reorder_seg/2 + (size_t) segblk*4))[jb] =
                        sycl::half2(sycl::half(d), sycl::half(mn));
                }
                return;
            }
        }
        if constexpr (qk == QK8_0) {
            if (reorder_seg > 0) {
                // row-split KV layout (see common.hpp): qs plane + half d tail per segment
                const int64_t blk      = i10 / qk;
                const int64_t segblk   = reorder_seg / qk;
                const int64_t g        = blk / segblk;
                const int64_t jb       = blk - g * segblk;
                const size_t  segbytes = (size_t) reorder_seg + (size_t) segblk * sizeof(sycl::half);
                char * segp = cdst + i11 * nb11 + i12 * nb12 + i13 * nb13 + (size_t) g * segbytes;
                float amax = 0.0f;
                for (int j = 0; j < qk; j++) {
                    amax = sycl::fmax(amax, sycl::fabs(xf[j]));
                }
                const float d  = amax / 127.0f;
                const float id = d ? 1.0f / d : 0.0f;
                int8_t * qs = (int8_t *) segp + jb * qk;
                for (int j = 0; j < qk; ++j) {
                    qs[j] = static_cast<int8_t>(sycl::round(xf[j] * id));
                }
                ((sycl::half *) (segp + reorder_seg))[jb] = sycl::half(d);
                return;
            }
        }
        quantize_block((const char *) xf, cdst + dst_offset);
        });
    };
    if (ne > 0 && ne <= INT32_MAX) {
        submit(std::true_type{});
    } else {
        submit(std::false_type{});
    }
}

template <typename SrcScalar>
static void ggml_sycl_quantize_rows_sycl(const char * cx, char * cdst, const ggml_tensor * src0, const ggml_tensor * src1,
                                         const int64_t ne, const int64_t ne00, const int64_t ne01, const int64_t ne02,
                                         const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                         const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10,
                                         const size_t nb11, const size_t nb12, const size_t nb13, queue_ptr stream) {
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);

    switch (src1->type) {
        case GGML_TYPE_Q8_0: {
            int kvseg = ggml_sycl_kv_reorder_seg(src1);
            if (kvseg > 0 && (kvseg % QK8_0 != 0 || ne10 % kvseg != 0)) {
                kvseg = 0;
            }
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q8_0, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, stream, kvseg);
            break;
        }
        case GGML_TYPE_Q1_0:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q1_0, QK1_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, stream);
            break;
        case GGML_TYPE_Q2_0:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q2_0, QK2_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, stream);
            break;
        case GGML_TYPE_Q5_1: {
            int kvseg = ggml_sycl_kv_reorder_seg(src1);
            if (kvseg > 0 && (kvseg % QK5_1 != 0 || ne10 % kvseg != 0)) {
                // D23: SILENT fallback to the standard block layout, while the tile
                // loader still reads row-split because its reachability comes from
                // registration, not from what this writer did.
                kvseg = 0;
            }
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q5_1, QK5_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                    nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                    nb12, nb13, stream, kvseg);
            break;
        }
        case GGML_TYPE_Q5_0:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q5_0, QK5_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, stream);
            break;
        case GGML_TYPE_Q4_1:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q4_1, QK4_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                                                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                                            nb12, nb13, stream);
            break;
        case GGML_TYPE_Q4_0: {
            int kvseg = ggml_sycl_kv_reorder_seg(src1);
            if (kvseg > 0 && (kvseg % QK4_0 != 0 || ne10 % kvseg != 0)) {
                // D23: SILENT fallback to the standard block layout, while the tile
                // loader still reads row-split because its reachability comes from
                // registration, not from what this writer did.
                kvseg = 0;
            }
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_q4_0, QK4_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01,
                    nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                    nb12, nb13, stream, kvseg);
            break;
        }
        case GGML_TYPE_IQ4_NL:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_iq4_nl, QK4_NL>(cx, cdst, ne, ne00, ne01, ne02, nb00,
                                                                               nb01, nb02, nb03, ne10, ne11, ne12,
                                                                               nb10, nb11, nb12, nb13, stream);
            break;
        case GGML_TYPE_MXFP4:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_mxfp4, QK_MXFP4>(cx, cdst, ne, ne00, ne01, ne02, nb00,
                                                                                nb01, nb02, nb03, ne10, ne11, ne12,
                                                                                nb10, nb11, nb12, nb13, stream);
            break;
        case GGML_TYPE_NVFP4:
            ggml_sycl_quantize_rows_q<SrcScalar, cpy_blck_f32_nvfp4, QK_NVFP4>(cx, cdst, ne, ne00, ne01, ne02, nb00,
                                                                                nb01, nb02, nb03, ne10, ne11, ne12,
                                                                                nb10, nb11, nb12, nb13, stream);
            break;
        default:
            GGML_ABORT("unsupported quantized target type in sycl quantizer src1->type=%s\n",
                       ggml_type_name(src1->type));
    }
}

static void ggml_cpy_f16_f16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f16_f16, true>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_i16_i16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_i16_i16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_i32_i32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_i32_i32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q8_0_q8_0(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q8_0, QK8_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q5_0_q5_0(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q5_0, QK5_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q5_1_q5_1(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q5_1, QK5_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q4_0_q4_0(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q4_0, QK4_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q4_1_q4_1(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q4_1, QK4_1>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q1_0_q1_0(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q1_0, QK1_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q2_0_q2_0(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q2_0, QK2_0>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_mxfp4_mxfp4(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_mxfp4, QK_MXFP4>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_nvfp4_nvfp4(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_nvfp4, QK_NVFP4>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q2_K_q2_K(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q2_K, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q3_K_q3_K(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q3_K, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q4_K_q4_K(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q4_K, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q5_K_q5_K(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q5_K, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_q6_K_q6_K(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_q6_K, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq2_xxs_iq2_xxs(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq2_xxs, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq2_xs_iq2_xs(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq2_xs, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq2_s_iq2_s(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq2_s, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq3_xxs_iq3_xxs(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq3_xxs, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq1_s_iq1_s(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq1_s, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq1_m_iq1_m(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq1_m, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq4_nl_iq4_nl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq4_nl, QK4_NL>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq3_s_iq3_s(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq3_s, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_iq4_xs_iq4_xs(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                   const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                   const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_q_q<block_iq4_xs, QK_K>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

#ifdef GGML_SYCL_HAS_BF16
static void ggml_cpy_f32_bf16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f32_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_bf16_f32_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_bf16_f32>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_bf16_bf16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_bf16_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f16_bf16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f16_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_bf16_f16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                  const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                  const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                  const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_bf16_f16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_f8_e4m3_bf16_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                       const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                       const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                       const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_f8_e4m3_bf16>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}

static void ggml_cpy_bf16_f8_e4m3_sycl(const char * cx, char * cdst, const int64_t ne, const int64_t ne00, const int64_t ne01,
                                       const int64_t ne02, const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                       const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11,
                                       const size_t nb12, const size_t nb13, queue_ptr stream) {
    launch_cpy_flt<cpy_1_bf16_f8_e4m3>(cx, cdst, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, stream);
}
#endif

// Merge `count` CPY ops into one launch. The caller guarantees every member shares the
// same ne/nb on both sides, is f32->f32, and that no member reads what another writes --
// see the scan in ggml_backend_sycl_graph_compute_impl(). Named distinctly so the fold is
// countable in a GGML_SYCL_DEBUG dispatch census.
void ggml_sycl_cpy_batch(ggml_backend_sycl_context & ctx, ggml_tensor ** nodes, int count) {
    GGML_ASSERT(count >= 2 && count <= GGML_SYCL_CPY_BATCH_MAX);
    const ggml_tensor * src0 = nodes[0]->src[0];
    const ggml_tensor * src1 = nodes[0]->src[1];
    scope_op_debug_print scope_dbg_print(__func__, src1, /*num_src=*/0, debug_get_tensor_str("\tsrc0", src0));

    const int64_t ne = ggml_nelements(src0);
    GGML_ASSERT(ne == ggml_nelements(src1));
    GGML_TENSOR_BINARY_OP_LOCALS01;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    cpy_batch_ptrs p{};
    for (int t = 0; t < count; ++t) {
        p.src[t] = (const char *) nodes[t]->src[0]->data;
        p.dst[t] = (char *) nodes[t]->src[1]->data;
    }
    ggml_cpy_f32_f32_batch_sycl(p, count, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                nb11, nb12, nb13, ctx.stream());
}

bool ggml_sycl_cpy_supported(const ggml_tensor * src0, const ggml_tensor * src1) {
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }

    const int64_t ne = ggml_nelements(src0);
    if (ne != ggml_nelements(src1)) {
        return false;
    }

    const ggml_type t0 = src0->type;
    const ggml_type t1 = src1->type;

    if (t0 == GGML_TYPE_TQ1_0 || t1 == GGML_TYPE_TQ1_0 ||
        t0 == GGML_TYPE_TQ2_0 || t1 == GGML_TYPE_TQ2_0 ||
        t0 == GGML_TYPE_PTQ1_0 || t1 == GGML_TYPE_PTQ1_0) {
        return false;
    }

    if (t0 == t1) {
        if (ggml_sycl_kv_reorder_seg(src0) != ggml_sycl_kv_reorder_seg(src1)) {
            return false;
        }
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
            return true;
        }
        switch (t0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
#ifdef GGML_SYCL_HAS_BF16
            case GGML_TYPE_BF16:
#endif
            case GGML_TYPE_I16:
            case GGML_TYPE_I32:
            case GGML_TYPE_F8_E4M3:
                return true;
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q1_0:
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_NVFP4:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_XS: {
                const int64_t qk = ggml_blck_size(t0);
                const size_t  ts = ggml_type_size(t0);
                return qk > 0 &&
                       ne % qk == 0 &&
                       src0->ne[0] % qk == 0 &&
                       src1->ne[0] % qk == 0 &&
                       src0->nb[0] == ts &&
                       src1->nb[0] == ts &&
                       (ggml_sycl_kv_reorder_seg(src0) == 0 || src0->ne[0] == src1->ne[0]);
            }
            default:
                return false;
        }
    }

    if ((t0 == GGML_TYPE_F32 || t0 == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
         || (t0 == GGML_TYPE_BF16 && t1 != GGML_TYPE_Q4_0 && t1 != GGML_TYPE_Q4_1 && t1 != GGML_TYPE_Q8_0)
#endif
        ) && ggml_sycl_can_quantize_rows_sycl(t1)) {
        const int64_t qk    = ggml_blck_size(t1);
        const int     kvseg = ggml_sycl_kv_reorder_seg(src1);
        if (kvseg > 0 &&
            ((t1 != GGML_TYPE_Q4_0 && t1 != GGML_TYPE_Q5_1 && t1 != GGML_TYPE_Q8_0) ||
             kvseg % qk != 0 || (kvseg & (kvseg - 1)) != 0 || src1->ne[0] % kvseg != 0)) {
            return false;
        }
        return qk > 0 &&
               ne % qk == 0 &&
               src0->ne[0] % qk == 0 &&
               src1->ne[0] % qk == 0 &&
               src1->nb[0] == ggml_type_size(t1);
    }

    if (t1 == GGML_TYPE_F32) {
        switch (t0) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q8_0: {
                const int kvseg = ggml_sycl_kv_reorder_seg(src0);
                if (kvseg > 0) {
                    if (ne > UINT32_MAX) {
                        return false;
                    }
                    const int64_t qk = ggml_blck_size(t0);
                    if (!ggml_is_contiguous(src1) ||
                        kvseg % qk != 0 ||
                        (kvseg & (kvseg - 1)) != 0 ||
                        src0->ne[0] % kvseg != 0 ||
                        ne % qk != 0) {
                        return false;
                    }
                    if (t0 != GGML_TYPE_Q8_0) {
                        return ggml_is_contiguous(src0);
                    }
                    if (ggml_is_contiguous(src0)) {
                        return true;
                    }
                    return !ggml_is_contiguously_allocated(src0) &&
                           src0->nb[0] == ggml_type_size(t0) &&
                           (src0->ne[0] & (src0->ne[0] - 1)) == 0;
                }
                [[fallthrough]];
            }
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_MXFP4: {
                const int64_t qk = ggml_blck_size(t0);
                return qk > 0 &&
                       ne % qk == 0 &&
                       src0->ne[0] % qk == 0 &&
                       src1->ne[0] % qk == 0 &&
                       src0->nb[0] == ggml_type_size(t0) &&
                       src1->nb[0] == sizeof(float);
            }
            default:
                break;
        }
    }

    return (t0 == GGML_TYPE_F32 && (t1 == GGML_TYPE_F16 || t1 == GGML_TYPE_I32 || t1 == GGML_TYPE_F8_E4M3)) ||
           (t0 == GGML_TYPE_F16 && (t1 == GGML_TYPE_F32 || t1 == GGML_TYPE_F8_E4M3)) ||
           (t0 == GGML_TYPE_I32 && t1 == GGML_TYPE_F32) ||
           (t0 == GGML_TYPE_F8_E4M3 && (t1 == GGML_TYPE_F32 || t1 == GGML_TYPE_F16))
#ifdef GGML_SYCL_HAS_BF16
           || (t0 == GGML_TYPE_BF16 && (t1 == GGML_TYPE_F32 || t1 == GGML_TYPE_F16 || t1 == GGML_TYPE_F8_E4M3)) ||
           ((t0 == GGML_TYPE_F32 || t0 == GGML_TYPE_F16 || t0 == GGML_TYPE_F8_E4M3) && t1 == GGML_TYPE_BF16)
#endif
        ;
}

void ggml_sycl_cpy(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1) try {
    // Unlike other operators ggml_sycl_cpy takes 2 distinct tensors instead of a dst ggml_tensor and rely on its src field
    GGML_SYCL_DEBUG("ggml_sycl_cpy: src0->type=%s, src1->type=%s\n",
        ggml_type_name(src0->type), ggml_type_name(src1->type));
    GGML_ASSERT(ggml_sycl_cpy_supported(src0, src1));
    const int64_t ne = ggml_nelements(src0);

    GGML_TENSOR_BINARY_OP_LOCALS01;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    const ggml_tensor * src0_root  = ggml_sycl_reorder_root(src0);
    ggml_tensor *       dst_root   = ggml_sycl_reorder_root(const_cast<ggml_tensor *>(src1));
    const auto *        src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0_root ? src0_root->extra : nullptr);
    auto *              dst_extra  = static_cast<ggml_tensor_extra_gpu *>(dst_root ? dst_root->extra : nullptr);

    std::unique_lock<std::mutex> lock_src0;
    std::unique_lock<std::mutex> lock_dst;
    if (src0_extra && dst_extra && src0_extra != dst_extra) {
        std::lock(src0_extra->reorder_mutex, dst_extra->reorder_mutex);
        lock_src0 = std::unique_lock<std::mutex>(src0_extra->reorder_mutex, std::adopt_lock);
        lock_dst  = std::unique_lock<std::mutex>(dst_extra->reorder_mutex, std::adopt_lock);
    } else if (src0_extra) {
        lock_src0 = std::unique_lock<std::mutex>(src0_extra->reorder_mutex);
    } else if (dst_extra) {
        lock_dst = std::unique_lock<std::mutex>(dst_extra->reorder_mutex);
    }

    char *                    src0_ddc = (char *) src0->data;
    char *                    src1_ddc = (char *) src1->data;
    ggml_sycl_pool_alloc<char> src0_canon(ctx.pool());

    const bool same_type_contig = (src0->type == src1->type) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1);
    const bool src0_reordered_init =
        src0_extra && src0_extra->optimized_feature.reorder.load(std::memory_order_acquire);
    const bool propagate_reorder =
        same_type_contig && src0_reordered_init && ggml_are_same_shape(src0, src1) &&
        src0_root == src0 && dst_root == src1 && dst_extra != nullptr &&
        ctx.opt_feature.reorder && g_ggml_sycl_enable_optimize && ggml_nbytes(src0) == ggml_nbytes(dst_root) &&
        src0->ne[2] == src1->ne[2] && src0->nb[2] == src1->nb[2] && ((uintptr_t) src1->data % 16 == 0);

    if (propagate_reorder) {
        GGML_SYCL_DEBUG("%s: memcpy path (propagating reordered layout)\n", __func__);
        main_stream->memcpy(src1_ddc, src0_ddc, ggml_nbytes(src0));
        ggml_sycl_set_reorder_state(dst_extra, true);
        return;
    }

    // Any remaining copy writes canonical blocks/elements to src1 (dst_root). Clear full overwrites or
    // un-reorder partial/view destinations before touching them. Check src0 reorder state afterwards so a
    // self-copy inside the same root sees the freshly un-reordered state.
    if (dst_extra && dst_extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        const size_t dst_base_off       = (size_t) ((const char *) src1->data - (const char *) dst_root->data);
        const bool   full_dst_overwrite = ggml_is_contiguous(src1) && dst_root == src1 && dst_base_off == 0 &&
                                        ggml_nbytes(src1) >= ggml_nbytes(dst_root) && src0_root != dst_root;
        if (!full_dst_overwrite) {
            if (!ggml_sycl_unreorder_device_raw(dst_root->type, (uint8_t *) dst_root->data, dst_root->ne[2],
                                                dst_root->nb[2], ggml_nbytes(dst_root), main_stream)) {
                GGML_ABORT("%s: failed to un-reorder destination tensor\n", __func__);
            }
        }
        ggml_sycl_set_reorder_state(dst_extra, false);
    }

    if (src0_extra && src0_extra->optimized_feature.reorder.load(std::memory_order_acquire)) {
        const size_t src0_root_bytes = ggml_nbytes(src0_root);
        src0_canon.alloc(src0_root_bytes);
        SYCL_CHECK(CHECK_TRY_ERROR(main_stream->memcpy(src0_canon.get(), src0_root->data, src0_root_bytes)));
        if (!ggml_sycl_unreorder_device_raw(src0_root->type, (uint8_t *) src0_canon.get(), src0_root->ne[2],
                                            src0_root->nb[2], src0_root_bytes, main_stream)) {
            GGML_ABORT("%s: failed to un-reorder source tensor\n", __func__);
        }
        src0_ddc = src0_canon.get() + ((const char *) src0->data - (const char *) src0_root->data);
    }

    if (same_type_contig) {
        GGML_SYCL_DEBUG("%s: memcpy path\n", __func__);
        main_stream->memcpy(src1_ddc, src0_ddc, ggml_nbytes(src0));
    } else if (src0->type == GGML_TYPE_F32 && ggml_sycl_is_quantized_type(src1->type)) {
        GGML_ASSERT(ggml_sycl_can_quantize_rows_sycl(src1->type));
        ggml_sycl_quantize_rows_sycl<float>(src0_ddc, src1_ddc, src0, src1, ne, ne00, ne01, ne02, nb00, nb01,
                                            nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && ggml_sycl_is_quantized_type(src1->type)) {
        GGML_ASSERT(ggml_sycl_can_quantize_rows_sycl(src1->type));
        ggml_sycl_quantize_rows_sycl<sycl::half>(src0_ddc, src1_ddc, src0, src1, ne, ne00, ne01, ne02, nb00,
                                                 nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13,
                                                 main_stream);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0->type == GGML_TYPE_BF16 && ggml_sycl_is_quantized_type(src1->type)) {
        GGML_ASSERT(ggml_sycl_can_quantize_rows_sycl(src1->type));
        ggml_sycl_quantize_rows_sycl<ggml_bf16_t>(src0_ddc, src1_ddc, src0, src1, ne, ne00, ne01, ne02,
                                                  nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11,
                                                  nb12, nb13, main_stream);
#endif
    } else if (src0->type == src1->type && ggml_blck_size(src0->type) == 1 &&
               (ggml_type_size(src0->type) == 4 || ggml_type_size(src0->type) == 2) && ggml_is_contiguous(src1) &&
               nb01 == ggml_type_size(src0->type) && nb00 == (size_t) ne01 * nb01 && nb02 == (size_t) ne00 * nb00 &&
               (ne03 == 1 || nb03 == (size_t) ne02 * nb02) && ne00 >= 8 && ne01 >= 8 && ne00 * ne01 >= 256 &&
               ne02 * ne03 * ((ne00 + 31) / 32) * ((ne01 + 31) / 32) * 256 <= INT32_MAX) {
        // transposed matrices, e.g. ggml_cont(ggml_transpose(x)); small matrices fill too little of a tile, and the nd_range must fit in int
        if (nb01 == 4) {
            ggml_cpy_transpose_sycl<uint32_t>(src0_ddc, src1_ddc, ne00, ne01, ne02 * ne03, main_stream);
        } else {
            ggml_cpy_transpose_sycl<uint16_t>(src0_ddc, src1_ddc, ne00, ne01, ne02 * ne03, main_stream);
        }
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_f32_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F16) {
        ggml_cpy_f32_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32) {
        ggml_cpy_f32_i32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_f16_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16) {
        ggml_cpy_f16_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16) {
        ggml_cpy_i16_i16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32) {
        ggml_cpy_i32_i32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_i32_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q4_1_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_1) &&
               src1->type == GGML_TYPE_F32) {
        // Registered ("KV reorder") caches store rows as split planes; the AoS walk
        // would misread them. Without the Q4_0/Q5_1
        // arms the K-shift read corrupts every reordered row (campaign D29).
        const int kvseg = ggml_sycl_kv_reorder_seg(src0);
        if (kvseg > 0) {
            GGML_ASSERT(ggml_is_contiguous(src1));
            if (src0->type == GGML_TYPE_Q4_0) {
                ggml_sycl_q4_0_reordered_to_fp32(src0_ddc, (float *) src1_ddc,
                                                  ggml_nelements(src0), kvseg, main_stream);
            } else {
                ggml_sycl_q5_1_reordered_to_fp32(src0_ddc, (float *) src1_ddc,
                                                  ggml_nelements(src0), kvseg, main_stream);
            }
        } else if (src0->type == GGML_TYPE_Q4_0) {
            ggml_cpy_q4_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                   nb11, nb12, nb13, main_stream);
        } else {
            ggml_cpy_q5_1_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                   nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32) {
        // Registered ("KV reorder") caches store rows as split planes; the AoS walk
        // below would misread them. This is the K-shift read (cast cache -> f32).
        const int kvseg = ggml_sycl_kv_reorder_seg(src0);
        if (kvseg > 0) {
            GGML_ASSERT(ggml_is_contiguous(src1));
            if (ggml_is_contiguously_allocated(src0)) {
                ggml_sycl_q8_0_reordered_to_fp32(src0_ddc, (float *) src1_ddc, ggml_nelements(src0), kvseg, main_stream);
            } else {
                ggml_sycl_q8_0_reordered_to_fp32_nc(src0_ddc, (float *) src1_ddc, src0->ne[0], src0->ne[1], src0->ne[2],
                                                    src0->ne[3], src0->nb[1], src0->nb[2], src0->nb[3], kvseg, main_stream);
            }
        } else {
            ggml_cpy_q8_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                   nb11, nb12, nb13, main_stream);
        }
    } else if (src0->type == GGML_TYPE_Q2_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q2_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                               nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_0 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_0_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_1 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_q5_1_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_MXFP4 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_mxfp4_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12,
                                nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_Q8_0) {
        // Byte-level row copies are layout-agnostic only when both sides agree.
        GGML_ASSERT(ggml_sycl_kv_reorder_seg(src0) == ggml_sycl_kv_reorder_seg(src1) &&
                    "q8_0 copy between reordered and plain layouts");
        ggml_cpy_q8_0_q8_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_0 && src1->type == GGML_TYPE_Q5_0) {
        ggml_cpy_q5_0_q5_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_1 && src1->type == GGML_TYPE_Q5_1) {
        ggml_cpy_q5_1_q5_1(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_0 && src1->type == GGML_TYPE_Q4_0) {
        ggml_cpy_q4_0_q4_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_1 && src1->type == GGML_TYPE_Q4_1) {
        ggml_cpy_q4_1_q4_1(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q1_0 && src1->type == GGML_TYPE_Q1_0) {
        ggml_cpy_q1_0_q1_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q2_0 && src1->type == GGML_TYPE_Q2_0) {
        ggml_cpy_q2_0_q2_0(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_MXFP4 && src1->type == GGML_TYPE_MXFP4) {
        ggml_cpy_mxfp4_mxfp4(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_NVFP4) {
        ggml_cpy_nvfp4_nvfp4(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q2_K && src1->type == GGML_TYPE_Q2_K) {
        ggml_cpy_q2_K_q2_K(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q3_K && src1->type == GGML_TYPE_Q3_K) {
        ggml_cpy_q3_K_q3_K(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q4_K && src1->type == GGML_TYPE_Q4_K) {
        ggml_cpy_q4_K_q4_K(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q5_K && src1->type == GGML_TYPE_Q5_K) {
        ggml_cpy_q5_K_q5_K(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_Q6_K && src1->type == GGML_TYPE_Q6_K) {
        ggml_cpy_q6_K_q6_K(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ2_XXS && src1->type == GGML_TYPE_IQ2_XXS) {
        ggml_cpy_iq2_xxs_iq2_xxs(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ2_XS && src1->type == GGML_TYPE_IQ2_XS) {
        ggml_cpy_iq2_xs_iq2_xs(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ2_S && src1->type == GGML_TYPE_IQ2_S) {
        ggml_cpy_iq2_s_iq2_s(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ3_XXS && src1->type == GGML_TYPE_IQ3_XXS) {
        ggml_cpy_iq3_xxs_iq3_xxs(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ1_S && src1->type == GGML_TYPE_IQ1_S) {
        ggml_cpy_iq1_s_iq1_s(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ1_M && src1->type == GGML_TYPE_IQ1_M) {
        ggml_cpy_iq1_m_iq1_m(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ4_NL && src1->type == GGML_TYPE_IQ4_NL) {
        ggml_cpy_iq4_nl_iq4_nl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ3_S && src1->type == GGML_TYPE_IQ3_S) {
        ggml_cpy_iq3_s_iq3_s(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_IQ4_XS && src1->type == GGML_TYPE_IQ4_XS) {
        ggml_cpy_iq4_xs_iq4_xs(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb13, main_stream);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_f32_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_bf16_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_bf16_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                               nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_f16_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F16) {
        ggml_cpy_bf16_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                              nb11, nb12, nb13, main_stream);
#endif
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_f8_e4m3_f8_e4m3_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                      nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F32) {
        ggml_cpy_f8_e4m3_f32_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                  nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_f32_f8_e4m3_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                  nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F16) {
        ggml_cpy_f8_e4m3_f16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                  nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_f16_f8_e4m3_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                  nb11, nb12, nb13, main_stream);
#ifdef GGML_SYCL_HAS_BF16
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_BF16) {
        ggml_cpy_f8_e4m3_bf16_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                   nb11, nb12, nb13, main_stream);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_bf16_f8_e4m3_sycl(src0_ddc, src1_ddc, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03, ne10, ne11, ne12, nb10,
                                   nb11, nb12, nb13, main_stream);
#endif
    } else {
        GGML_LOG_ERROR("%s: unsupported type combination (%s to %s)\n", __func__, ggml_type_name(src0->type),
                       ggml_type_name(src1->type));
        GGML_ABORT("fatal error");
    }
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

void ggml_sycl_dup(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_cpy(ctx, dst->src[0], dst);
}
