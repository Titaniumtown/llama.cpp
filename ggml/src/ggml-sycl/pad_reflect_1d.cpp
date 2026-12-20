#include "ops.hpp"

#define SYCL_PAD_REFLECT_1D_BLOCK_SIZE 256

template <bool use_fastdiv>
static void pad_reflect_1d_kernel_f32(
    const void *__restrict__ src0, void *__restrict__ dst, const int64_t ne0,
    const int64_t ne00, const int64_t ne01, const sycl::uint3 ne01_packed,
    const int64_t ne02, const int64_t ne03, const int64_t nblocks,
    const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
    const int64_t nb0, const int64_t nb1, const int64_t nb2, const int64_t nb3,
    const int p0, const int p1, sycl::nd_item<3> item_ct1) {

    const int64_t local_id = (int64_t)item_ct1.get_local_id(2);
    const int64_t local_range = (int64_t)item_ct1.get_local_range(2);

    for (int64_t i3 = (int64_t)item_ct1.get_group(0); i3 < ne03; i3 += (int64_t)item_ct1.get_group_range(0)) {
        for (int64_t i2 = (int64_t)item_ct1.get_group(1); i2 < ne02; i2 += (int64_t)item_ct1.get_group_range(1)) {
            for (int64_t blk = (int64_t)item_ct1.get_group(2); blk < nblocks; blk += (int64_t)item_ct1.get_group_range(2)) {
                int64_t tile1;
                int64_t tile0;
                if constexpr (use_fastdiv) {
                    const sycl::uint2 div_mod_packed = fast_div_modulo((uint32_t)blk, ne01_packed);
                    tile1 = div_mod_packed.y();
                    tile0 = div_mod_packed.x();
                } else {
                    tile1 = blk % ne01;
                    tile0 = blk / ne01;
                }
                const int64_t i1 = tile1;
                const int64_t i0 = local_id + tile0 * local_range;

                if (i0 >= ne0 || i1 >= ne01) {
                    continue;
                }

                const char *src0_ptr =
                    (const char *)src0 + i3 * nb03 + i2 * nb02 + i1 * nb01;
                char *dst_ptr = (char *)dst + i3 * nb3 + i2 * nb2 + i1 * nb1;

                const int64_t rel_i0 = i0 - p0; // relative i0 in src0
                int64_t src_idx;

                if (rel_i0 < 0) {
                    // Left padding - reflect
                    src_idx = -rel_i0;
                } else if (rel_i0 < ne00) {
                    // Middle - copy
                    src_idx = rel_i0;
                } else {
                    // Right padding - reflect
                    src_idx = 2 * ne00 - 2 - rel_i0;
                }
                const float value = *(const float *)(src0_ptr + src_idx * nb00);
                *(float *)(dst_ptr + i0 * nb0) = value;
            }
        }
    }

    GGML_UNUSED(p1);
}

void ggml_sycl_op_pad_reflect_1d(ggml_backend_sycl_context &ctx,
                                 ggml_tensor *dst) {

    const ggml_tensor *src0 = dst->src[0];
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t *opts = (const int32_t *)dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne0 = dst->ne[0];

    GGML_ASSERT(ne0 == ne00 + p0 + p1);

    constexpr int64_t bx = SYCL_PAD_REFLECT_1D_BLOCK_SIZE;
    constexpr int64_t max_groups = INT32_MAX / bx;
    const int64_t tiles0 = (ne0 + bx - 1) / bx;
    const int64_t nblocks = ne01 * tiles0;
    if (ne0 <= 0 || ne01 <= 0 || ne02 <= 0 || ne03 <= 0 || nblocks <= 0) {
        return;
    }

    const int64_t gx = std::min<int64_t>(nblocks, max_groups);
    const int64_t gy = std::min<int64_t>({ne02, int64_t{65535}, max_groups / gx});
    const int64_t gz = std::min<int64_t>({ne03, int64_t{65535}, max_groups / (gx * gy)});
    const sycl::range<3> block_dims(1, 1, (size_t)bx);
    const sycl::range<3> global_dims((size_t)gz, (size_t)gy, (size_t)gx * (size_t)bx);

    const bool use_fastdiv = (nblocks <= INT32_MAX && ne01 <= INT32_MAX);
    const sycl::uint3 ne01_packed = use_fastdiv ? init_fastdiv_values(ne01) : sycl::uint3(0, 0, 0);

    stream->submit([&](sycl::handler &cgh) {
        auto src0_data_ct0 = src0->data;
        auto dst_data_ct1 = dst->data;
        auto src0_nb_ct7 = src0->nb[0];
        auto src0_nb_ct8 = src0->nb[1];
        auto src0_nb_ct9 = src0->nb[2];
        auto src0_nb_ct10 = src0->nb[3];
        auto dst_nb_ct11 = dst->nb[0];
        auto dst_nb_ct12 = dst->nb[1];
        auto dst_nb_ct13 = dst->nb[2];
        auto dst_nb_ct14 = dst->nb[3];

        if (use_fastdiv) {
            cgh.parallel_for(sycl::nd_range<3>(global_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) {
                                 pad_reflect_1d_kernel_f32<true>(
                                     src0_data_ct0, dst_data_ct1, ne0, ne00,
                                     ne01, ne01_packed, ne02, ne03, nblocks,
                                     src0_nb_ct7, src0_nb_ct8, src0_nb_ct9, src0_nb_ct10,
                                     dst_nb_ct11, dst_nb_ct12, dst_nb_ct13, dst_nb_ct14,
                                     p0, p1, item_ct1);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(global_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) {
                                 pad_reflect_1d_kernel_f32<false>(
                                     src0_data_ct0, dst_data_ct1, ne0, ne00,
                                     ne01, ne01_packed, ne02, ne03, nblocks,
                                     src0_nb_ct7, src0_nb_ct8, src0_nb_ct9, src0_nb_ct10,
                                     dst_nb_ct11, dst_nb_ct12, dst_nb_ct13, dst_nb_ct14,
                                     p0, p1, item_ct1);
                             });
        }
    });
}
