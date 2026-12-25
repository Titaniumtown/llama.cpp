#include "repeat_back.hpp"

#include "common.hpp"

#define GGML_ASSERT_TENSOR_FITS_INT(t) \
    GGML_ASSERT((t)->ne[0] < INT_MAX && (t)->ne[1] < INT_MAX && (t)->ne[2] < INT_MAX && (t)->ne[3] < INT_MAX)

void ggml_sycl_op_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const float * src0_dd = (const float *) dst->src[0]->data;
    float *       dst_dd  = (float *) dst->data;

    GGML_ASSERT_TENSOR_FITS_INT(dst);
    GGML_ASSERT_TENSOR_FITS_INT(dst->src[0]);
    // the kernel uses 32-bit element offsets into src0
    GGML_ASSERT(ggml_nbytes(dst->src[0]) / sizeof(float) <= UINT32_MAX);

    const int ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int ne00 = dst->src[0]->ne[0], ne01 = dst->src[0]->ne[1], ne02 = dst->src[0]->ne[2],
              ne03 = dst->src[0]->ne[3];

    const int nr0 = ne00 / ne0;
    const int nr1 = ne01 / ne1;
    const int nr2 = ne02 / ne2;
    const int nr3 = ne03 / ne3;

    const uint32_t s0 = dst->src[0]->nb[0] / sizeof(float);
    const uint32_t s1 = dst->src[0]->nb[1] / sizeof(float);
    const uint32_t s2 = dst->src[0]->nb[2] / sizeof(float);
    const uint32_t s3 = dst->src[0]->nb[3] / sizeof(float);

    const size_t  total      = (size_t) ne0 * ne1 * ne2 * ne3;
    constexpr int BLOCK_SIZE = 256;
    const int     num_blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    const int repeat_count = nr0 * nr1 * nr2 * nr3;

    queue_ptr stream = ctx.stream();

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * BLOCK_SIZE), sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) {
            // SYCL limits the global range to INT_MAX by default, so 32 bits hold every index
            const uint32_t i = item_ct1.get_global_linear_id();
            if (i >= total) {
                return;
            }

            const uint32_t row = i / ne0;
            const uint32_t mat = row / ne1;

            const int i3 = mat / ne2;
            const int i2 = mat % ne2;
            const int i1 = row % ne1;
            const int i0 = i % ne0;

            int   j0 = 0, j1 = 0, j2 = 0, j3 = 0;
            float acc = 0.0f;

            for (int j = 0; j < repeat_count; ++j) {
                acc += src0_dd[(i0 + j0 * ne0) * s0 + (i1 + j1 * ne1) * s1 + (i2 + j2 * ne2) * s2 +
                               (i3 + j3 * ne3) * s3];

                int carry = (++j0 >= nr0);
                j0 -= carry * nr0;
                carry = (carry && (++j1 >= nr1));
                j1 -= carry * nr1;
                carry = (carry && (++j2 >= nr2));
                j2 -= carry * nr2;
                j3 += carry;
            }
            dst_dd[i] = acc;
        });
}
