#include "ops.hpp"

#define SYCL_CONV2D_BLOCK_SIZE 256
#include "convert.hpp"

#include <cstdlib>
#include <type_traits>

struct conv2d_params {
    const int64_t IW, IH;
    const int64_t OW, OH;
    const int64_t KW, KH;
    const int64_t ST_X, ST_Y;
    const int64_t PD_X, PD_Y;
    const int64_t DL_X, DL_Y;
    const int64_t IC, OC;
    const int64_t B;
    const int64_t TOTAL;
    // Element strides read from ggml nb[] so WHCN, CWHN, and strided views all use
    // one unified indexing path without packed-layout assumptions.
    const int64_t IS_X, IS_Y, IS_C, IS_N;
    const int64_t KS_X, KS_Y, KS_C, KS_O;
    const int64_t OS_X, OS_Y, OS_C, OS_N;
};

struct conv2d_kernel_bounds {
    int64_t y_min, y_max;
    int64_t x_min, x_max;
};

static inline int64_t conv2d_max64(int64_t a, int64_t b) {
    return (a > b) ? a : b;
}

static inline int64_t conv2d_min64(int64_t a, int64_t b) {
    return (a < b) ? a : b;
}

template <bool SmallIdx>
static inline conv2d_kernel_bounds calculate_kernel_bounds(int64_t out_x, int64_t out_y, const conv2d_params & P) {
    conv2d_kernel_bounds bounds;
    if constexpr (SmallIdx) {
        const int ox   = (int) out_x;
        const int oy   = (int) out_y;
        const int st_y = (int) P.ST_Y;
        const int pd_y = (int) P.PD_Y;
        const int dl_y = (int) P.DL_Y;
        const int ih   = (int) P.IH;
        const int kh   = (int) P.KH;
        const int st_x = (int) P.ST_X;
        const int pd_x = (int) P.PD_X;
        const int dl_x = (int) P.DL_X;
        const int iw   = (int) P.IW;
        const int kw   = (int) P.KW;
        bounds.y_min   = sycl::max(0, (pd_y - oy * st_y + dl_y - 1) / dl_y);
        bounds.y_max   = sycl::min(kh, (ih + pd_y - oy * st_y + dl_y - 1) / dl_y);
        bounds.x_min   = sycl::max(0, (pd_x - ox * st_x + dl_x - 1) / dl_x);
        bounds.x_max   = sycl::min(kw, (iw + pd_x - ox * st_x + dl_x - 1) / dl_x);
    } else {
        bounds.y_min = conv2d_max64(0, (P.PD_Y - out_y * P.ST_Y + P.DL_Y - 1) / P.DL_Y);
        bounds.y_max = conv2d_min64(P.KH, (P.IH + P.PD_Y - out_y * P.ST_Y + P.DL_Y - 1) / P.DL_Y);
        bounds.x_min = conv2d_max64(0, (P.PD_X - out_x * P.ST_X + P.DL_X - 1) / P.DL_X);
        bounds.x_max = conv2d_min64(P.KW, (P.IW + P.PD_X - out_x * P.ST_X + P.DL_X - 1) / P.DL_X);
    }
    return bounds;
}

static inline int64_t calculate_input_coord(int64_t out_coord, int64_t kern_coord, int64_t stride,
                                            int64_t dilation, int64_t padding) {
    return out_coord * stride + kern_coord * dilation - padding;
}

static inline int64_t conv2d_input_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_params & P) {
    return n * P.IS_N + c * P.IS_C + y * P.IS_Y + x * P.IS_X;
}

static inline int64_t conv2d_kernel_index(int64_t c_out, int64_t c_in, int64_t ky, int64_t kx, const conv2d_params & P) {
    return c_out * P.KS_O + c_in * P.KS_C + ky * P.KS_Y + kx * P.KS_X;
}

static inline int64_t conv2d_output_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_params & P) {
    return n * P.OS_N + c * P.OS_C + y * P.OS_Y + x * P.OS_X;
}

template <typename T, bool ChannelFastest, bool SmallIdx>
static void conv2d_kernel(const float * input, const T * kernel, float * output,
                          const conv2d_params P, const sycl::nd_item<3> & item_ct1) {
    const int64_t global_idx = (int64_t) item_ct1.get_local_id(2) +
                               (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);

    if (global_idx >= P.TOTAL) {
        return;
    }

    int64_t out_x, out_y, c_out, n;
    if constexpr (SmallIdx) {
        const uint32_t g  = (uint32_t) global_idx;
        const uint32_t ow = (uint32_t) P.OW;
        const uint32_t oh = (uint32_t) P.OH;
        const uint32_t oc = (uint32_t) P.OC;
        if constexpr (ChannelFastest) {
            const uint32_t r0 = g / oc;
            c_out             = (int64_t) (g - r0 * oc);
            const uint32_t r1 = r0 / ow;
            out_x             = (int64_t) (r0 - r1 * ow);
            const uint32_t r2 = r1 / oh;
            out_y             = (int64_t) (r1 - r2 * oh);
            n                 = (int64_t) r2;
        } else {
            const uint32_t r0 = g / ow;
            out_x             = (int64_t) (g - r0 * ow);
            const uint32_t r1 = r0 / oh;
            out_y             = (int64_t) (r0 - r1 * oh);
            const uint32_t r2 = r1 / oc;
            c_out             = (int64_t) (r1 - r2 * oc);
            n                 = (int64_t) r2;
        }
    } else {
        if constexpr (ChannelFastest) {
            const int64_t r0 = global_idx / P.OC;
            c_out            = global_idx - r0 * P.OC;
            const int64_t r1 = r0 / P.OW;
            out_x            = r0 - r1 * P.OW;
            n                = r1 / P.OH;
            out_y            = r1 - n * P.OH;
        } else {
            const int64_t r0 = global_idx / P.OW;
            out_x            = global_idx - r0 * P.OW;
            const int64_t r1 = r0 / P.OH;
            out_y            = r0 - r1 * P.OH;
            n                = r1 / P.OC;
            c_out            = r1 - n * P.OC;
        }
    }

    float acc = 0.0f;

    const conv2d_kernel_bounds bounds = calculate_kernel_bounds<SmallIdx>(out_x, out_y, P);

    for (int64_t c_in = 0; c_in < P.IC; ++c_in) {
        for (int64_t ky = bounds.y_min; ky < bounds.y_max; ++ky) {
            const int64_t in_y = calculate_input_coord(out_y, ky, P.ST_Y, P.DL_Y, P.PD_Y);
            for (int64_t kx = bounds.x_min; kx < bounds.x_max; ++kx) {
                const int64_t in_x = calculate_input_coord(out_x, kx, P.ST_X, P.DL_X, P.PD_X);
                const float input_val  = input[conv2d_input_index(n, c_in, in_y, in_x, P)];
                const T     kernel_val = kernel[conv2d_kernel_index(c_out, c_in, ky, kx, P)];
                acc += input_val * ggml_sycl_cast<float>(kernel_val);
            }
        }
    }

    output[conv2d_output_index(n, c_out, out_y, out_x, P)] = acc;
}

template <typename T, bool ChannelFastest, bool SmallIdx>
static void conv2d_sycl(const float * X_D, const T * K_D, float * Y_D,
                        const conv2d_params P, const queue_ptr & stream) {
    if (P.TOTAL == 0) {
        return;
    }
    const size_t num_blocks = ((size_t) P.TOTAL + SYCL_CONV2D_BLOCK_SIZE - 1) / SYCL_CONV2D_BLOCK_SIZE;
    const sycl::range<3> block_dims(1, 1, SYCL_CONV2D_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, 1, num_blocks);
    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) {
            conv2d_kernel<T, ChannelFastest, SmallIdx>(X_D, K_D, Y_D, P, item_ct1);
        });
}

void ggml_sycl_op_conv2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];
    const void *        K_D    = kernel->data;
    const float *       X_D    = (const float *) input->data;
    float *             Y_D    = (float *) dst->data;

    GGML_ASSERT(kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32);
    GGML_ASSERT(input->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // same number of input channels
    GGML_ASSERT(input->ne[2] == kernel->ne[2]);

    const size_t kernel_elem_size = ggml_type_size(kernel->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        GGML_ASSERT(kernel->nb[d] % kernel_elem_size == 0);
        GGML_ASSERT(input->nb[d] % sizeof(float) == 0);
        GGML_ASSERT(dst->nb[d] % sizeof(float) == 0);
    }

    const queue_ptr stream = ctx.stream();

    const int32_t * p    = (const int32_t *) dst->op_params;
    const int64_t   ST_X = p[0];
    const int64_t   ST_Y = p[1];
    const int64_t   PD_X = p[2];
    const int64_t   PD_Y = p[3];
    const int64_t   DL_X = p[4];
    const int64_t   DL_Y = p[5];

    const int64_t IW = input->ne[0];
    const int64_t IH = input->ne[1];
    const int64_t OW = dst->ne[0];
    const int64_t OH = dst->ne[1];
    const int64_t KW = kernel->ne[0];
    const int64_t KH = kernel->ne[1];
    const int64_t IC = input->ne[2];
    const int64_t OC = kernel->ne[3];
    const int64_t B  = input->ne[3];

    const int64_t IS_X = (int64_t) (input->nb[0] / sizeof(float));
    const int64_t IS_Y = (int64_t) (input->nb[1] / sizeof(float));
    const int64_t IS_C = (int64_t) (input->nb[2] / sizeof(float));
    const int64_t IS_N = (int64_t) (input->nb[3] / sizeof(float));

    const int64_t KS_X = (int64_t) (kernel->nb[0] / kernel_elem_size);
    const int64_t KS_Y = (int64_t) (kernel->nb[1] / kernel_elem_size);
    const int64_t KS_C = (int64_t) (kernel->nb[2] / kernel_elem_size);
    const int64_t KS_O = (int64_t) (kernel->nb[3] / kernel_elem_size);

    const int64_t OS_X = (int64_t) (dst->nb[0] / sizeof(float));
    const int64_t OS_Y = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t OS_C = (int64_t) (dst->nb[2] / sizeof(float));
    const int64_t OS_N = (int64_t) (dst->nb[3] / sizeof(float));

    const int64_t       total  = B * OC * OH * OW;
    const conv2d_params params = { IW,   IH,   OW,   OH,   KW,   KH,   ST_X, ST_Y, PD_X,
                                   PD_Y, DL_X, DL_Y, IC,   OC,   B,    total,
                                   IS_X, IS_Y, IS_C, IS_N, KS_X, KS_Y, KS_C, KS_O,
                                   OS_X, OS_Y, OS_C, OS_N };

    const bool channel_fastest = dst->nb[2] == sizeof(float);
    const bool small_idx =
        (uint64_t) total <= UINT32_MAX &&
        OW <= INT32_MAX && OH <= INT32_MAX && OC <= INT32_MAX &&
        KW <= INT32_MAX && KH <= INT32_MAX &&
        std::abs(IH) + std::abs(PD_Y) + std::abs(DL_Y) <= INT32_MAX / 2 &&
        OH * std::abs(ST_Y) <= INT32_MAX / 2 &&
        std::abs(IW) + std::abs(PD_X) + std::abs(DL_X) <= INT32_MAX / 2 &&
        OW * std::abs(ST_X) <= INT32_MAX / 2;

    const auto launch = [&](auto cf_tag, auto small_tag) {
        constexpr bool ChannelFastest = decltype(cf_tag)::value;
        constexpr bool SmallIdx       = decltype(small_tag)::value;
        if (kernel->type == GGML_TYPE_F16) {
            conv2d_sycl<sycl::half, ChannelFastest, SmallIdx>(X_D, (const sycl::half *) K_D, Y_D, params, stream);
        } else {
            conv2d_sycl<float, ChannelFastest, SmallIdx>(X_D, (const float *) K_D, Y_D, params, stream);
        }
    };

    if (channel_fastest) {
        if (small_idx) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (small_idx) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
}
