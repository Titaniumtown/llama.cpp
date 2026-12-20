#include "ops.hpp"

#define SYCL_CONV2D_TRANSPOSE_BLOCK_SIZE 256
#include "convert.hpp"
#include <type_traits>

template <typename kernel_t, bool SmallIdx>
static void conv2d_transpose_kernel(const float * input, const kernel_t * kernel, float * output,
                                    const int64_t in_w, const int64_t in_h,
                                    const int64_t out_w, const int64_t out_h,
                                    const int64_t kernel_w, const int64_t kernel_h,
                                    const int stride,
                                    const int64_t c_in, const int64_t c_out, const int64_t batches,
                                    const sycl::nd_item<3> & item_ct1) {
    const int64_t global_idx     = (int64_t) item_ct1.get_local_id(2) +
                                   (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);
    const int64_t total_elements = out_w * out_h * c_out * batches;

    if (global_idx >= total_elements) {
        return;
    }

    int64_t out_x, out_y, c_idx, n_idx;
    if constexpr (SmallIdx) {
        const uint32_t g  = (uint32_t) global_idx;
        const uint32_t ow = (uint32_t) out_w;
        const uint32_t oh = (uint32_t) out_h;
        const uint32_t co = (uint32_t) c_out;
        const uint32_t r0 = g / ow;
        out_x             = (int64_t) (g - r0 * ow);
        const uint32_t r1 = r0 / oh;
        out_y             = (int64_t) (r0 - r1 * oh);
        const uint32_t r2 = r1 / co;
        c_idx             = (int64_t) (r1 - r2 * co);
        n_idx             = (int64_t) r2;
    } else {
        const int64_t r0 = global_idx / out_w;
        out_x            = global_idx - r0 * out_w;
        const int64_t r1 = r0 / out_h;
        out_y            = r0 - r1 * out_h;
        n_idx            = r1 / c_out;
        c_idx            = r1 - n_idx * c_out;
    }

    float acc = 0.0f;

    using coord_t        = std::conditional_t<SmallIdx, int, int64_t>;
    const coord_t oy     = (coord_t) out_y;
    const coord_t ox     = (coord_t) out_x;
    const coord_t kh_lim = (coord_t) kernel_h;
    const coord_t kw_lim = (coord_t) kernel_w;
    const coord_t ih_lim = (coord_t) in_h;
    const coord_t iw_lim = (coord_t) in_w;
    const coord_t s_val  = (coord_t) stride;

    for (int64_t c_in_idx = 0; c_in_idx < c_in; ++c_in_idx) {
        for (coord_t kh = 0; kh < kh_lim; ++kh) {
            coord_t in_y = oy - kh;
            if (in_y < 0 || in_y % s_val) {
                continue;
            }
            in_y /= s_val;
            if (in_y >= ih_lim) {
                continue;
            }

            for (coord_t kw = 0; kw < kw_lim; ++kw) {
                coord_t in_x = ox - kw;
                if (in_x < 0 || in_x % s_val) {
                    continue;
                }
                in_x /= s_val;
                if (in_x >= iw_lim) {
                    continue;
                }

                const int64_t input_idx  = (in_w * in_h * c_in) * n_idx + (in_w * in_h) * c_in_idx + in_w * in_y + in_x;
                const int64_t kernel_idx = (kernel_h * kernel_w * c_out) * c_in_idx + (kernel_h * kernel_w) * c_idx +
                                           kernel_w * kh + kw;

                acc += input[input_idx] * ggml_sycl_cast<float>(kernel[kernel_idx]);
            }
        }
    }

    output[(out_w * out_h * c_out) * n_idx + (out_w * out_h) * c_idx + out_w * out_y + out_x] = acc;
}

template <typename kernel_t>
static void conv2d_transpose_sycl(const float * input_d, const kernel_t * kernel_d, float * output_d,
                                   const int64_t in_w, const int64_t in_h,
                                   const int64_t out_w, const int64_t out_h,
                                   const int64_t kernel_w, const int64_t kernel_h,
                                   const int stride,
                                   const int64_t c_in, const int64_t c_out, const int64_t batches,
                                   const queue_ptr & stream) {
    const int64_t total      = out_w * out_h * c_out * batches;
    const size_t  num_blocks = ((size_t) total + SYCL_CONV2D_TRANSPOSE_BLOCK_SIZE - 1) / SYCL_CONV2D_TRANSPOSE_BLOCK_SIZE;
    const sycl::range<3> block_dims(1, 1, SYCL_CONV2D_TRANSPOSE_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, 1, num_blocks);
    const bool small_idx =
        (uint64_t) total <= UINT32_MAX &&
        in_w <= INT32_MAX && in_h <= INT32_MAX &&
        out_w <= INT32_MAX && out_h <= INT32_MAX &&
        kernel_w <= INT32_MAX && kernel_h <= INT32_MAX &&
        c_out <= INT32_MAX;
    const auto launch = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                conv2d_transpose_kernel<kernel_t, SmallIdx>(
                    input_d, kernel_d, output_d, in_w, in_h, out_w, out_h,
                    kernel_w, kernel_h, stride, c_in, c_out, batches, item_ct1);
            });
    };
    if (small_idx) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

bool ggml_sycl_conv_transpose_2d_supported(const ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];
    if (kernel == nullptr || input == nullptr) {
        return false;
    }
    const int stride = dst->op_params[0];
    return (kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32) &&
           input->type == GGML_TYPE_F32 &&
           dst->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(kernel) &&
           ggml_is_contiguous(input) &&
           ggml_is_contiguous(dst) &&
           input->ne[2] == kernel->ne[3] &&
           stride > 0;
}

// input:  (W, H, C_in, N)
// kernel: (W, H, C_out, C_in)
// output: (W, H, C_out, N)
void ggml_sycl_op_conv2d_transpose(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_sycl_conv_transpose_2d_supported(dst));
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];

    const float * input_d  = (const float *) input->data;
    float *       output_d = (float *) dst->data;
    const void *  kernel_d = kernel->data;

    const int64_t input_w      = input->ne[0];
    const int64_t input_h      = input->ne[1];
    const int64_t channels_in  = input->ne[2];
    const int64_t batches      = input->ne[3];
    const int64_t output_w     = dst->ne[0];
    const int64_t output_h     = dst->ne[1];
    const int64_t channels_out = kernel->ne[2];
    const int64_t kernel_w     = kernel->ne[0];
    const int64_t kernel_h     = kernel->ne[1];
    const int     stride       = dst->op_params[0];

    const queue_ptr stream = ctx.stream();

    if (kernel->type == GGML_TYPE_F16) {
        conv2d_transpose_sycl<sycl::half>(input_d, (const sycl::half *) kernel_d, output_d,
                                          input_w, input_h, output_w, output_h, kernel_w, kernel_h,
                                          stride, channels_in, channels_out, batches, stream);
    } else {
        conv2d_transpose_sycl<float>(input_d, (const float *) kernel_d, output_d,
                                     input_w, input_h, output_w, output_h, kernel_w, kernel_h,
                                     stride, channels_in, channels_out, batches, stream);
    }
}
