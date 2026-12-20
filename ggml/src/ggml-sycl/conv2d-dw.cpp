#include "ops.hpp"

#define SYCL_CONV2D_DW_BLOCK_SIZE 256

#include <type_traits>

struct conv2d_dw_params {
    int64_t in_w, in_h;
    int64_t out_w, out_h;
    int64_t kernel_w, kernel_h;
    int64_t stride_x, stride_y;
    int64_t padding_x, padding_y;
    int64_t dilation_x, dilation_y;
    int64_t channels, batches;
};

struct conv2d_dw_kernel_bounds {
    int64_t y_min, y_max;
    int64_t x_min, x_max;
};

template <bool SmallIdx>
static inline conv2d_dw_kernel_bounds dw_calculate_kernel_bounds(int64_t out_x, int64_t out_y,
                                                                  const conv2d_dw_params & p) {
    conv2d_dw_kernel_bounds bounds;
    if constexpr (SmallIdx) {
        const int ox = (int) out_x;
        const int oy = (int) out_y;
        const int dy = (int) p.dilation_y;
        const int sy = (int) p.stride_y;
        const int py = (int) p.padding_y;
        const int ih = (int) p.in_h;
        const int kh = (int) p.kernel_h;
        const int dx = (int) p.dilation_x;
        const int sx = (int) p.stride_x;
        const int px = (int) p.padding_x;
        const int iw = (int) p.in_w;
        const int kw = (int) p.kernel_w;
        bounds.y_min = sycl::max(0, (py - oy * sy + dy - 1) / dy);
        bounds.y_max = sycl::min(kh, (ih + py - oy * sy + dy - 1) / dy);
        bounds.x_min = sycl::max(0, (px - ox * sx + dx - 1) / dx);
        bounds.x_max = sycl::min(kw, (iw + px - ox * sx + dx - 1) / dx);
    } else {
        bounds.y_min = sycl::max<int64_t>(0, (p.padding_y - out_y * p.stride_y + p.dilation_y - 1) / p.dilation_y);
        bounds.y_max = sycl::min<int64_t>(p.kernel_h,
                                          (p.in_h + p.padding_y - out_y * p.stride_y + p.dilation_y - 1) / p.dilation_y);
        bounds.x_min = sycl::max<int64_t>(0, (p.padding_x - out_x * p.stride_x + p.dilation_x - 1) / p.dilation_x);
        bounds.x_max = sycl::min<int64_t>(p.kernel_w,
                                          (p.in_w + p.padding_x - out_x * p.stride_x + p.dilation_x - 1) / p.dilation_x);
    }
    return bounds;
}

static inline int64_t dw_calculate_input_coord(int64_t out_coord, int64_t kern_coord, int64_t stride, int64_t dilation,
                                               int64_t padding) {
    return out_coord * stride + kern_coord * dilation - padding;
}

// whcn layout: input/output stored as [N, C, H, W]
struct dw_whcn_layout {
    static int64_t input_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_dw_params & p) {
        return n * (p.channels * p.in_w * p.in_h) + c * p.in_w * p.in_h + y * p.in_w + x;
    }
    static int64_t kernel_index(int64_t c, int64_t ky, int64_t kx, const conv2d_dw_params & p) {
        return c * p.kernel_h * p.kernel_w + ky * p.kernel_w + kx;
    }
    static int64_t output_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_dw_params & p) {
        return n * (p.channels * p.out_w * p.out_h) + c * p.out_w * p.out_h + y * p.out_w + x;
    }
    template <bool SmallIdx>
    static void unpack_indices(int64_t global_idx, const conv2d_dw_params & p,
                               int64_t & n, int64_t & c, int64_t & out_y, int64_t & out_x) {
        using idx_t = std::conditional_t<SmallIdx, uint32_t, uint64_t>;
        const idx_t g  = (idx_t) global_idx;
        const idx_t ow = (idx_t) p.out_w;
        const idx_t oh = (idx_t) p.out_h;
        const idx_t ch = (idx_t) p.channels;
        const idx_t r0 = g / ow;
        out_x          = (int64_t) (g - r0 * ow);
        const idx_t r1 = r0 / oh;
        out_y          = (int64_t) (r0 - r1 * oh);
        const idx_t r2 = r1 / ch;
        c              = (int64_t) (r1 - r2 * ch);
        n              = (int64_t) r2;
    }
};

// cwhn layout: input/output stored as [N, H, W, C]
struct dw_cwhn_layout {
    static int64_t input_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_dw_params & p) {
        return n * (p.channels * p.in_w * p.in_h) + (y * p.in_w + x) * p.channels + c;
    }
    static int64_t kernel_index(int64_t c, int64_t ky, int64_t kx, const conv2d_dw_params & p) {
        return (ky * p.kernel_w + kx) * p.channels + c;
    }
    static int64_t output_index(int64_t n, int64_t c, int64_t y, int64_t x, const conv2d_dw_params & p) {
        return n * (p.channels * p.out_w * p.out_h) + y * (p.out_w * p.channels) + x * p.channels + c;
    }
    template <bool SmallIdx>
    static void unpack_indices(int64_t global_idx, const conv2d_dw_params & p,
                               int64_t & n, int64_t & c, int64_t & out_y, int64_t & out_x) {
        using idx_t = std::conditional_t<SmallIdx, uint32_t, uint64_t>;
        const idx_t g  = (idx_t) global_idx;
        const idx_t ch = (idx_t) p.channels;
        const idx_t ow = (idx_t) p.out_w;
        const idx_t oh = (idx_t) p.out_h;
        const idx_t r0 = g / ch;
        c              = (int64_t) (g - r0 * ch);
        const idx_t r1 = r0 / ow;
        out_x          = (int64_t) (r0 - r1 * ow);
        const idx_t r2 = r1 / oh;
        out_y          = (int64_t) (r1 - r2 * oh);
        n              = (int64_t) r2;
    }
};

template <typename KernelT, typename Layout, bool SmallIdx>
static void conv2d_dw_kernel(const float * input, const KernelT * kernel, float * output,
                             const conv2d_dw_params p, const sycl::nd_item<3> & item_ct1) {
    const int64_t global_idx     = (int64_t) item_ct1.get_local_id(2) +
                                   (int64_t) item_ct1.get_group(2) * item_ct1.get_local_range(2);
    const int64_t total_elements = p.batches * p.channels * p.out_h * p.out_w;

    if (global_idx >= total_elements) {
        return;
    }

    int64_t n, c, out_y, out_x;
    Layout::template unpack_indices<SmallIdx>(global_idx, p, n, c, out_y, out_x);

    float acc = 0.0f;
    const conv2d_dw_kernel_bounds bounds = dw_calculate_kernel_bounds<SmallIdx>(out_x, out_y, p);

    for (int64_t ky = bounds.y_min; ky < bounds.y_max; ++ky) {
        const int64_t in_y = dw_calculate_input_coord(out_y, ky, p.stride_y, p.dilation_y, p.padding_y);
        for (int64_t kx = bounds.x_min; kx < bounds.x_max; ++kx) {
            const int64_t in_x = dw_calculate_input_coord(out_x, kx, p.stride_x, p.dilation_x, p.padding_x);
            acc += input[Layout::input_index(n, c, in_y, in_x, p)] *
                   static_cast<float>(kernel[Layout::kernel_index(c, ky, kx, p)]);
        }
    }

    output[Layout::output_index(n, c, out_y, out_x, p)] = acc;
}

template <typename KernelT, typename Layout>
static void conv2d_dw_sycl(const float * x_d, const KernelT * w_d, float * y_d,
                            const conv2d_dw_params p, const queue_ptr & stream) {
    const int64_t total = p.batches * p.channels * p.out_h * p.out_w;
    if (total <= 0) {
        return;
    }
    const size_t num_blocks = ((size_t) total + SYCL_CONV2D_DW_BLOCK_SIZE - 1) / SYCL_CONV2D_DW_BLOCK_SIZE;
    const sycl::range<3> block_dims(1, 1, SYCL_CONV2D_DW_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, 1, num_blocks);
    const bool small_idx = total <= UINT32_MAX && p.stride_x > 0 && p.stride_y > 0 &&
                           p.dilation_x > 0 && p.dilation_y > 0 &&
                           p.in_h + p.padding_y + p.dilation_y <= INT32_MAX / 2 &&
                           p.in_w + p.padding_x + p.dilation_x <= INT32_MAX / 2 &&
                           p.out_h * p.stride_y <= INT32_MAX / 2 &&
                           p.out_w * p.stride_x <= INT32_MAX / 2;
    const auto launch = [&](auto small_tag) {
        constexpr bool SmallIdx = decltype(small_tag)::value;
        stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                conv2d_dw_kernel<KernelT, Layout, SmallIdx>(x_d, w_d, y_d, p, item_ct1);
            });
    };
    if (small_idx) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

template <typename KernelT>
static void conv2d_dw_sycl_launch(const ggml_tensor * input, const float * x_d, const ggml_tensor * kernel,
                                  float * y_d, const conv2d_dw_params p, const queue_ptr & stream) {
    const KernelT * w_d = (const KernelT *) kernel->data;
    if (ggml_is_contiguous(input)) {
        conv2d_dw_sycl<KernelT, dw_whcn_layout>(x_d, w_d, y_d, p, stream);
    } else if (ggml_is_contiguous_channels(input)) {
        conv2d_dw_sycl<KernelT, dw_cwhn_layout>(x_d, w_d, y_d, p, stream);
    } else {
        GGML_ABORT("Unsupported memory layout for conv2d_dw");
    }
}

void ggml_sycl_op_conv2d_dw(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * input  = dst->src[1];

    GGML_ASSERT(input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const float * x_d = (const float *) input->data;
    float *       y_d = (float *) dst->data;

    const int32_t * p          = (const int32_t *) dst->op_params;
    const int       stride_x   = p[0];
    const int       stride_y   = p[1];
    const int       padding_x  = p[2];
    const int       padding_y  = p[3];
    const int       dilation_x = p[4];
    const int       dilation_y = p[5];

    const int64_t in_w     = input->ne[0];
    const int64_t in_h     = input->ne[1];
    const int64_t kernel_w = kernel->ne[0];
    const int64_t kernel_h = kernel->ne[1];
    const int64_t out_w    = dst->ne[0];
    const int64_t out_h    = dst->ne[1];
    const int64_t channels = dst->ne[2];
    const int64_t batches  = dst->ne[3];

    const conv2d_dw_params params = { in_w, in_h, out_w, out_h, kernel_w, kernel_h,
                                      stride_x, stride_y, padding_x, padding_y,
                                      dilation_x, dilation_y, channels, batches };

    const queue_ptr stream = ctx.stream();

    switch (kernel->type) {
        case GGML_TYPE_F32:
            conv2d_dw_sycl_launch<float>(input, x_d, kernel, y_d, params, stream);
            break;
        case GGML_TYPE_F16:
            conv2d_dw_sycl_launch<sycl::half>(input, x_d, kernel, y_d, params, stream);
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            conv2d_dw_sycl_launch<sycl::ext::oneapi::bfloat16>(input, x_d, kernel, y_d, params, stream);
            break;
#endif
        default:
            GGML_ABORT("Unsupported kernel type for conv2d_dw");
    }
}
