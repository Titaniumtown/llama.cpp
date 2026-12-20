#include "ops.hpp"

#include "common.hpp"

void ggml_sycl_op_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const float * src0_dd = (const float *) dst->src[0]->data;
    float *       dst_dd  = (float *) dst->data;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t ne00 = dst->src[0]->ne[0], ne01 = dst->src[0]->ne[1], ne02 = dst->src[0]->ne[2],
                  ne03 = dst->src[0]->ne[3];

    const int64_t nr0 = ne00 / ne0;
    const int64_t nr1 = ne01 / ne1;
    const int64_t nr2 = ne02 / ne2;
    const int64_t nr3 = ne03 / ne3;

    const size_t nb0 = dst->src[0]->nb[0];
    const size_t nb1 = dst->src[0]->nb[1];
    const size_t nb2 = dst->src[0]->nb[2];
    const size_t nb3 = dst->src[0]->nb[3];

    const char * base = (const char *) src0_dd;

    const int64_t total        = ne0 * ne1 * ne2 * ne3;
    constexpr int BLOCK_SIZE   = 256;
    const size_t  num_blocks   = ((size_t) total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int64_t repeat_count = nr0 * nr1 * nr2 * nr3;

    queue_ptr stream = ctx.stream();

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * BLOCK_SIZE), sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t i = (int64_t) item_ct1.get_global_linear_id();
            if (i >= total) {
                return;
            }

            const int64_t i0 = i % ne0;
            const int64_t t1 = i / ne0;
            const int64_t i1 = t1 % ne1;
            const int64_t t2 = t1 / ne1;
            const int64_t i2 = t2 % ne2;
            const int64_t i3 = t2 / ne2;

            int64_t j0 = 0, j1 = 0, j2 = 0, j3 = 0;
            float   acc = 0.0f;

            for (int64_t j = 0; j < repeat_count; ++j) {
                const float * ptr = (const float *) (base + (size_t) (i0 + j0 * ne0) * nb0 +
                    (size_t) (i1 + j1 * ne1) * nb1 + (size_t) (i2 + j2 * ne2) * nb2 +
                    (size_t) (i3 + j3 * ne3) * nb3);
                acc += *ptr;

                int64_t carry = (++j0 >= nr0);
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
