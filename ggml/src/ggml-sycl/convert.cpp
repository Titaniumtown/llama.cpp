#include "convert.hpp"
#include "dequantize.hpp"
#include "presets.hpp"
#include "reorder.hpp"

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k,
                             const sycl::nd_item<3> &item_ct1) {
    const int64_t i = 2 * (item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                       item_ct1.get_local_id(2));

    if (i >= k) {
        return;
    }

    const int64_t ib = i/qk; // block index
    const int64_t iqs = (i%qk)/qr; // quant index
    const int64_t iybs = i - i%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    sycl::float2 v;
    dequantize_kernel(vx, ib, iqs, v);

    y[iybs + iqs + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iybs + iqs + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_sycl(const void *__restrict__ vx,
                                  dst_t *__restrict__ y, const int64_t k,
                                  dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + 2*SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2*SYCL_DEQUANTIZE_BLOCK_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});
        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(1, 1, num_blocks) *
                    sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block<qk, qr, dequantize_kernel>(vx, y, k, item_ct1);
            });
    }
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q2_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#endif
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q3_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_0(vx, y, nb32, item_ct1);
                             });
    }
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // k % QK4_0 == 0 gives whole 32-element blocks, so the k/8 launch covers every row exactly.
    GGML_ASSERT(k % QK4_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_q4_0_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_q8_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, two pairs (4 elements) per item: no nd_range/group math, one vectorized store.
    // k % QK8_0 == 0 implies k % 4 == 0, so the wide launch covers the row exactly (no tail).
    GGML_ASSERT(k % QK8_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 4)),
        [=](sycl::id<1> idx) {
            dequantize_block_q8_0_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_q4_1_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_1(vx, y, nb32, item_ct1);
                             });
    }
}


// Work-group width for the wide dequant launchers, overridable so a width can be swept
// without a rebuild. Each launcher passes its own work-items-per-block count.
static inline int deqk_wg() {
    static const int v = [] {
        const int w = ggml_sycl_get_env("GGML_SYCL_DEQK_WG", 256);
        return (w >= 16 && w <= 1024 && w % 16 == 0) ? w : 256;
    }();
    return v;
}

// Elements per thread in the q6_K reorder dequant. 8 measured best (620 GB/s) against the
// previous shape's 434-465, with 4 within noise of it; see the table on the kernel.
static inline int q6k_deq_m() {
    static const int v = [] {
        const int m = ggml_sycl_get_env("GGML_SYCL_Q6K_DEQ_M", 8);
        return (m == 2 || m == 4 || m == 8 || m == 16) ? m : 8;
    }();
    return v;
}

#define GGML_SYCL_LAUNCH_DEQK_WIDE(KERNEL)                                                        \
    do {                                                                                          \
        const int     wg     = deqk_wg();                                                         \
        const int64_t groups = (nb * 16 + wg - 1) / wg;                                           \
        stream->parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) {       \
            KERNEL<dst_t>(vx, y, nb, it);                                                         \
        });                                                                                       \
    } while (0)

template <typename dst_t>
static void dequantize_row_q4_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q4_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q4_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    const size_t  local_size  = 32;
    const size_t  global_size = nb * local_size;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                         [=](sycl::nd_item<1> item_ct1) {
                             dequantize_block_q4_K_reorder(vx, y + item_ct1.get_group(0) * QK_K, item_ct1.get_group(0), get_pointer(scale_local_acc), item_ct1, nb);
                         });
    });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q5_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(K_SCALE_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block_q5_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), get_pointer(scale_local_acc), item_ct1, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    const auto launch = [&]<int m>() {
        constexpr int    per_ip = 32 / m;
        constexpr size_t wg     = 256;
        const int64_t    chunks = nb * 2 * per_ip;
        const int64_t    ngroup = (chunks + wg - 1) / wg;
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(ngroup * wg), sycl::range<1>(wg)),
                             [=](sycl::nd_item<1> item_ct1) {
                                 dequantize_block_q6_K_reorder_wide<dst_t, m>(vx, y, item_ct1, nb);
                             });
    };
    switch (q6k_deq_m()) {
        case 2:  launch.template operator()<2>();  break;
        case 4:  launch.template operator()<4>();  break;
        case 16: launch.template operator()<16>(); break;
        default: launch.template operator()<8>();  break;
    }
}

template <typename dst_t>
static void dequantize_row_iq1_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_s(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq1_m_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_m(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xxs(
                                     vx, y, item_ct1, iq2xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xs(
                                     vx, y, item_ct1, iq2xs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                      dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_s(vx, y, item_ct1);
                             });
        });
    }
}


template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_xxs(
                                     vx, y, item_ct1, iq3xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                                dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_xxs_reorder(
                vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb,
                iq3xxs_grid, ksigns_iq2xs, kmask_iq2xs);
        });
}

// a reordered iq2 expert slice of k values: one work-group of 32 a block, as the canonical launchers
template <typename dst_t, typename F>
static void dequantize_row_layout_reorder_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream,
                                               F block) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb * 32), sycl::range<3>(1, 1, 32)),
                         [=](sycl::nd_item<3> item_ct1) { block(vx, y, item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_xxs_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_xs_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_s_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_s(
                                     vx, y, item_ct1, kmask_iq2xs, iq3s_grid);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                              dpct::queue_ptr stream) {
    // nb counts 256-ELEMENT superblocks, matching dequantize_row_iq3_s_sycl above
    // (NOT the k/QK4_NL that the iq4_nl reorder twin uses), and 32 lanes per
    // superblock, matching that same converter's 32 work-items per block. One lane
    // owns one contiguous 8-element run.
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    const int     wg     = deqk_wg();
    const int64_t groups = (nb * 32 + wg - 1) / wg;
    stream->parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) {
        dequantize_block_iq3_s_reorder_wide<dst_t>(vx, y, nb, it);
    });
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
#if QK_K == 64
    dequantize_row_iq4_nl_sycl(vx, y, k, stream);
#else
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_xs(vx, y, item_ct1);
                      });
            });
      }
#endif
}

template <typename dst_t>
static void dequantize_row_iq4_nl_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK4_NL == 0);
    const int64_t nb   = (k + QK_K - 1) / QK_K;
    const int64_t nb32 = k / QK4_NL;
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_nl(vx, y, nb32, item_ct1);
                      });
            });
      }
}

template <ggml_type type, typename dst_t>
static void dequantize_row_iq4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, one contiguous 8-output run per item
    GGML_ASSERT(k % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_iq4_reorder_wide<type>(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_MXFP4 == 0);
    const int64_t nb   = (k + QK_K - 1) / QK_K;
    const int64_t nb32 = k / QK_MXFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_mxfp4(vx, y, nb32, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // Each 32-element block holds QK_MXFP4/2 = 16 qs bytes = 4 items, so the
    // k/8 launch covers the row exactly (k % QK_MXFP4 == 0 asserted).
    GGML_ASSERT(k % QK_MXFP4 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_mxfp4_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_nvfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            dequantize_block_nvfp4(vx, y, k);
        });
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i00 = 2 * (int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2));

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

    const int64_t ib = ibx0 + i00/qk; // block index
    const int64_t iqs = (i00%qk)/qr; // quant index
    const int64_t iybs = i00 - i00%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    sycl::float2 v;

    dequantize_kernel(vx, ib, iqs, v);

    const int64_t iy0 = ((i03*ne02 + i02)*ne01 + i01)*ne00 + iybs + iqs;
    y[iy0 + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iy0 + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}


template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_nc_sycl(const void *    vx,
                                  dst_t *         y,
                                  const int64_t   ne00,
                                  const int64_t   ne01,
                                  const int64_t   ne02,
                                  const int64_t   ne03,
                                  const int64_t   s01,
                                  const int64_t   s02,
                                  const int64_t   s03,
                                  dpct::queue_ptr stream) {
    const dpct::dim3 num_blocks((ne00 + 2 * SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2 * SYCL_DEQUANTIZE_BLOCK_SIZE), ne01,
                                ne02 * ne03);
    stream->parallel_for(sycl::nd_range<3>(num_blocks * sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) {
                             GGML_UNUSED(item_ct1);
                             dequantize_block_nc<qk, qr, dequantize_kernel>(vx, y, ne00, ne01, ne02, s01, s02, s03);
                         });
}
// `w` contiguous elements per work-item. With w == 1 this is the original one-element-per-item
// grid-stride loop, whose successive iterations are a whole global range apart -- so each item
// issues one narrow load and one narrow store, and nothing can merge them. Giving an item a
// contiguous run instead lets the compiler widen the accesses, while a subgroup still covers a
// contiguous span so coalescing is unchanged. No sycl::vec, so bf16 needs no special case.
template <typename src_t, typename dst_t, int w, bool Sat = false>
static void convert_unary_nc(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
                          const sycl::nd_item<3> & item_ct1) {

    const int64_t work_group_size = item_ct1.get_local_range(2);
    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    // make each work-item deal with more elements since sycl global range can not exceed max int
    const src_t * x = static_cast<const src_t *>(vx);
    const int64_t ix = i03 * s03 + i02 * s02 + i01 * s01;
    const int64_t iy = ((i03 * ne02 + i02) * ne01 + i01) * ne00;

    const int64_t stride = work_group_size * item_ct1.get_group_range(2) * w;

    auto convert_elem = [](src_t val) -> dst_t {
        if constexpr (Sat && std::is_same_v<dst_t, sycl::half>) {
            return ggml_sycl_f32_to_f16_sat(static_cast<float>(val));
        } else {
            return ggml_sycl_cast<dst_t>(val);
        }
    };

    for (int64_t base = global_id * w; base < ne00; base += stride) {
        if (base + w <= ne00) {
#pragma unroll
            for (int j = 0; j < w; ++j) {
                y[iy + base + j] = convert_elem(x[ix + base + j]);
            }
        } else {
            // ragged tail: only the last item of the last group can land here
            for (int64_t i00 = base; i00 < ne00; ++i00) {
                y[iy + i00] = convert_elem(x[ix + i00]);
            }
        }
    }
}

// Elements per work-item for the unary convert. 1 is the historical kernel, which gives an
// item a single element and so cannot use a wide access. Measured CONVERT rate on this
// model, prefill at ub 2048: w=1 340 GB/s, w=2 450, w=4 347, w=8 323 -- so the peak is at 2
// and it is not monotone, which is why this is a swept knob and not a derived constant.
static inline int convert_unary_w() {
    static const int v = [] {
        const int w = ggml_sycl_get_env("GGML_SYCL_CONVERT_W", 2);
        return (w == 1 || w == 2 || w == 4 || w == 8) ? w : 2;
    }();
    return v;
}

template <typename src_t, typename dst_t, int w, bool Sat = false>
static void convert_unary_nc_launch(const void * __restrict__ vx, dst_t * __restrict__ y,
                                    const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                    const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(ne00, SYCL_DEQUANTIZE_BLOCK_SIZE * (int64_t) w));

    // decrease global range when it exceeds the max int
    // TODO: Downsample logic is separated from the kernel, a rewrite is desirable
    // count every dimension: the range is (ne02*ne03) x ne01 x blocks, so ne01 alone can push it past INT_MAX
    int64_t        downsized_workgroup = downsample_sycl_global_range(
        (int64_t) (global_size[0] * global_size[1] * global_size[2]), SYCL_DEQUANTIZE_BLOCK_SIZE);
    GGML_ASSERT(downsized_workgroup >= 1);
    sycl::range<3> workgroup_size(1, 1, downsized_workgroup);

    queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size), [=](sycl::nd_item<3> item_ct1) {
        convert_unary_nc<src_t, dst_t, w, Sat>(vx, y, ne00, ne01, ne02, s01, s02, s03, item_ct1);
    });
}

template <typename src_t, typename dst_t, bool Sat = false>
static void convert_unary_nc_sycl(const void * __restrict__ vx, dst_t * __restrict__ y,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                  const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    // A wide access has to be aligned to its own width, and every row start must be too, so
    // the row strides are part of the condition and not just the row length. Anything that
    // fails it keeps the one-element-per-item kernel, which has no alignment requirement.
    const int w = convert_unary_w();
    const bool aligned = (ne00 % w == 0) && (s01 % w == 0) && (s02 % w == 0) && (s03 % w == 0) &&
                         (reinterpret_cast<uintptr_t>(vx) % (w * sizeof(src_t)) == 0) &&
                         (reinterpret_cast<uintptr_t>(y) % (w * sizeof(dst_t)) == 0);

    if (aligned) {
        switch (w) {
            case 2: convert_unary_nc_launch<src_t, dst_t, 2, Sat>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, queue); return;
            case 4: convert_unary_nc_launch<src_t, dst_t, 4, Sat>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, queue); return;
            case 8: convert_unary_nc_launch<src_t, dst_t, 8, Sat>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, queue); return;
            default: break;
        }
    }
    convert_unary_nc_launch<src_t, dst_t, 1, Sat>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, queue);
}

template <typename src_t, typename dst_t, bool Sat = false>
static void convert_unary_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr queue) {
    convert_unary_nc_sycl<src_t, dst_t, Sat>(vx, y, k, 1, 1, 1, k, k, k, queue);
}


// ---- row-split ("KV reorder") q8_0 -> f16 ----
// One work-item per QK8_0 block: 32 coalesced int8 loads from the qs plane + one half
// scale from the tail. The flat form requires k to be segment-aligned, which holds for
// every registered cache (rows are whole segments).
template <typename T>
static void ggml_sycl_q8_0_reordered_to_fp16_t(const void * vx, T * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK8_0 == 0 && k % seg == 0);
    // Two elements per work-item: consecutive lanes read consecutive qs bytes (coalesced)
    // and the 16 lanes of a block share one broadcast d load. The first cut of this
    // kernel ran one 32-iteration loop per work-item and measured 20.93 -> 14.31 t/s at
    // d32768 through the TILE prepass -- slower than the AoS converter it replaces.
    // All index math in 32 bits (64-bit integer division is emulated on Xe: the first
    // int64 cut of this kernel converted at 133 GB/s against the AoS converter's 543);
    // seg is a power of two, so / and % compile to shifts and masks.
    GGML_ASSERT((seg & (seg - 1)) == 0);
    GGML_ASSERT(k % 8 == 0 && k / 8 <= INT32_MAX);
    // Eight elements per work-item: one 8-byte qs load, one d load (8 divides the block),
    // four half2 stores. The 2-elements/WI form measured 395-445 GB/s against the AoS
    // converter's 478-543; this one matches it.
    const uint32_t noct      = (uint32_t) (k / 8);
    const uint32_t seg_u     = (uint32_t) seg;
    const uint32_t seg_shift = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t segbytes  = seg_u + (seg_u / QK8_0) * (uint32_t) sizeof(sycl::half);
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t e0 = i * 8;
        const uint32_t g  = e0 >> seg_shift;
        const uint32_t o  = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + (size_t) g * segbytes;
        int8_t qv[8];
        *(sycl::vec<int32_t, 2> *) qv = *(const sycl::vec<int32_t, 2> *) ((const int8_t *) segp + o);
        const float d = (float) ((const sycl::half *) (segp + seg_u))[o >> 5];
        // One 16-byte store instead of four half2 stores: writes are 134 MB of the
        // 205 MB this kernel moves per FA call, so store width is what is left to
        // win here. e0 is a multiple of 8, so the destination is 16-byte aligned
        // for T=half (32-byte for T=float) and the vector store is legal.
        sycl::vec<T, 8> out;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            out[l] = (T) (d * (float) qv[l]);
        }
        *(sycl::vec<T, 8> *) (y + e0) = out;
    });
}

template <typename T>
static void ggml_sycl_q8_0_reordered_to_fp16_nc_t(const void * vx, T * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK8_0 == 0 && ne00 % seg == 0);
    // Same two-elements-per-work-item layout and 32-bit index math as the flat form.
    // The row walk keeps ne00/rowpair as powers of two (head sizes); the i01 split is
    // one 32-bit division by a loop-invariant value.
    GGML_ASSERT((seg & (seg - 1)) == 0);
    GGML_ASSERT((ne00 & (ne00 - 1)) == 0);   // head sizes are powers of two
    GGML_ASSERT(ne00 % 8 == 0);
    const uint32_t rowoct  = (uint32_t) (ne00 / 8);
    const int64_t  noct64  = (int64_t) rowoct * ne01 * ne02 * ne03;
    GGML_ASSERT(noct64 <= INT32_MAX);
    const uint32_t noct          = (uint32_t) noct64;
    const uint32_t seg_u         = (uint32_t) seg;
    const uint32_t seg_shift     = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t rowoct_shift  = (uint32_t) __builtin_ctz(rowoct);
    const uint32_t segbytes      = seg_u + (seg_u / QK8_0) * (uint32_t) sizeof(sycl::half);
    const sycl::uint3 ne01_fd    = init_fastdiv_values((uint32_t) ne01);
    const sycl::uint3 ne02_fd    = init_fastdiv_values((uint32_t) ne02);
    const uint32_t ne00u         = (uint32_t) ne00;
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t row = i >> rowoct_shift;
        const sycl::uint2 dm01 = fast_div_modulo(row, ne01_fd);
        const uint32_t i01 = dm01.y();
        const sycl::uint2 dm02 = fast_div_modulo(dm01.x(), ne02_fd);
        const uint32_t i02 = dm02.y();
        const uint32_t i03 = dm02.x();
        const uint32_t e0  = (i - (row << rowoct_shift)) * 8;
        const uint32_t g   = e0 >> seg_shift;
        const uint32_t o   = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + i01 * nb01 + i02 * nb02 + i03 * nb03 + (size_t) g * segbytes;
        int8_t qv[8];
        *(sycl::vec<int32_t, 2> *) qv = *(const sycl::vec<int32_t, 2> *) ((const int8_t *) segp + o);
        const float d = (float) ((const sycl::half *) (segp + seg_u))[o >> 5];
        T * dst = y + ((size_t) row * ne00u) + e0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            dst[2 * l]     = (T) (d * (float) qv[2 * l]);
            dst[2 * l + 1] = (T) (d * (float) qv[2 * l + 1]);
        }
    });
}
// ---- row-split ("KV reorder") q4_0 -> f16/f32 ----
// Strided form of the two readers below, for the oneDNN prepass: it reads the unified
// cache ([D, n_kv, Hkv] view of [D*Hkv, n_ctx] storage), where nb[1] is the whole token
// row, so the flat form (a row is one segment) cannot be used. The q8_0 strided reader
// that used to serve this branch is a q8_0 layout and produces garbage for these types.
template <typename T>
static void ggml_sycl_q4_0_reordered_to_fp16_nc_t(const void * vx, T * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK4_0 == 0 && ne00 % seg == 0);
    GGML_ASSERT((seg & (seg - 1)) == 0);
    GGML_ASSERT((ne00 & (ne00 - 1)) == 0);   // head sizes are powers of two
    GGML_ASSERT(ne00 % 8 == 0);
    const uint32_t rowoct       = (uint32_t) (ne00 / 8);
    const int64_t  noct64       = (int64_t) rowoct * ne01 * ne02 * ne03;
    GGML_ASSERT(noct64 <= INT32_MAX);
    const uint32_t noct         = (uint32_t) noct64;
    const uint32_t seg_u        = (uint32_t) seg;
    const uint32_t seg_shift    = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t rowoct_shift = (uint32_t) __builtin_ctz(rowoct);
    const uint32_t segbytes     = seg_u / 2 + (seg_u / QK4_0) * (uint32_t) sizeof(sycl::half);
    const sycl::uint3 ne01_fd   = init_fastdiv_values((uint32_t) ne01);
    const sycl::uint3 ne02_fd   = init_fastdiv_values((uint32_t) ne02);
    const uint32_t ne00u        = (uint32_t) ne00;
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t row = i >> rowoct_shift;
        const sycl::uint2 dm01 = fast_div_modulo(row, ne01_fd);
        const uint32_t i01 = dm01.y();
        const sycl::uint2 dm02 = fast_div_modulo(dm01.x(), ne02_fd);
        const uint32_t i02 = dm02.y();
        const uint32_t i03 = dm02.x();
        const uint32_t e0  = (i - (row << rowoct_shift)) * 8;
        const uint32_t g   = e0 >> seg_shift;
        const uint32_t o   = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + i01 * nb01 + i02 * nb02 + i03 * nb03 + (size_t) g * segbytes;
        uint8_t qv[8];
        *(sycl::vec<int32_t, 2> *) qv =
            *(const sycl::vec<int32_t, 2> *) ((const uint8_t *) segp + (o >> 1));
        const float d = (float) ((const sycl::half *) (segp + seg_u / 2))[o >> 5];
        sycl::vec<T, 8> dst;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int q = (l & 1) ? ((int) (qv[l >> 1] >> 4) & 0x0F) : ((int) qv[l >> 1] & 0x0F);
            dst[l] = (T) (d * (float) (q - 8));
        }
        *(sycl::vec<T, 8> *) (y + ((size_t) row * ne00u) + e0) = dst;
    });
}
template <typename T>
static void ggml_sycl_q5_1_reordered_to_fp16_nc_t(const void * vx, T * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03,
                                         int seg, dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK5_1 == 0 && ne00 % seg == 0);
    GGML_ASSERT((seg & (seg - 1)) == 0);
    GGML_ASSERT((ne00 & (ne00 - 1)) == 0);   // head sizes are powers of two
    GGML_ASSERT(ne00 % 8 == 0);
    const uint32_t rowoct       = (uint32_t) (ne00 / 8);
    const int64_t  noct64       = (int64_t) rowoct * ne01 * ne02 * ne03;
    GGML_ASSERT(noct64 <= INT32_MAX);
    const uint32_t noct         = (uint32_t) noct64;
    const uint32_t seg_u        = (uint32_t) seg;
    const uint32_t seg_shift    = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t rowoct_shift = (uint32_t) __builtin_ctz(rowoct);
    const uint32_t segblk       = seg_u / QK5_1;
    const uint32_t segbytes     = seg_u / 2 + segblk * 4 + segblk * 4;
    const sycl::uint3 ne01_fd   = init_fastdiv_values((uint32_t) ne01);
    const sycl::uint3 ne02_fd   = init_fastdiv_values((uint32_t) ne02);
    const uint32_t ne00u        = (uint32_t) ne00;
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t row = i >> rowoct_shift;
        const sycl::uint2 dm01 = fast_div_modulo(row, ne01_fd);
        const uint32_t i01 = dm01.y();
        const sycl::uint2 dm02 = fast_div_modulo(dm01.x(), ne02_fd);
        const uint32_t i02 = dm02.y();
        const uint32_t i03 = dm02.x();
        const uint32_t e0  = (i - (row << rowoct_shift)) * 8;
        const uint32_t g   = e0 >> seg_shift;
        const uint32_t o   = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + i01 * nb01 + i02 * nb02 + i03 * nb03 + (size_t) g * segbytes;
        uint8_t qv[8];
        *(sycl::vec<int32_t, 2> *) qv =
            *(const sycl::vec<int32_t, 2> *) ((const uint8_t *) segp + (o >> 1));
        const uint8_t qh = ((const uint8_t *) segp)[seg_u / 2 + (o >> 3)];
        const sycl::half2 dm =
            ((const sycl::half2 *) (segp + seg_u / 2 + segblk * 4))[o >> 5];
        const float d = (float) dm.x();
        const float m = (float) dm.y();
        sycl::vec<T, 8> dst;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int e = o + l;
            const int q = (l & 1) ? (((int) (qv[l >> 1] >> 4) & 0x0F) | (int) (((qh >> (e & 7)) & 1u) << 4))
                                  : (((int) qv[l >> 1] & 0x0F) | (int) (((qh >> (e & 7)) & 1u) << 4));
            dst[l] = (T) (q * d + m);
        }
        *(sycl::vec<T, 8> *) (y + ((size_t) row * ne00u) + e0) = dst;
    });
}
// Layout, per segment, matching the writer in cpy.cpp EXACTLY:
//   [seg/2 nibble bytes][seg/32 f16 scales]      segbytes = seg/2 + (seg/32)*2
// byte l holds element 2l in the low nibble and 2l+1 in the high nibble.
// The scale for elements [32*j, 32*j+32) is half j of the tail.
template <typename T>
static void ggml_sycl_q4_0_reordered_to_fp16_t(const void * vx, T * y, int64_t k, int seg,
                                               dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK4_0 == 0 && k % seg == 0);
    GGML_ASSERT((seg & (seg - 1)) == 0);
    const uint32_t noct      = (uint32_t) (k / 8);
    const uint32_t seg_u     = (uint32_t) seg;
    const uint32_t seg_shift = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t segbytes  = seg_u / 2 + (seg_u / QK4_0) * (uint32_t) sizeof(sycl::half);
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t e0 = i * 8;
        const uint32_t g  = e0 >> seg_shift;
        const uint32_t o  = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + (size_t) g * segbytes;
        uint8_t qv[8];
        *(sycl::vec<int32_t, 2> *) qv =
            *(const sycl::vec<int32_t, 2> *) ((const uint8_t *) segp + (o >> 1));
        const float d = (float) ((const sycl::half *) (segp + seg_u / 2))[o >> 5];
        sycl::vec<T, 8> dst;   // vec, not T[8] -- DPC++ will not assign from a raw array (D39)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int q = (l & 1) ? ((int) (qv[l >> 1] >> 4) & 0x0F) : ((int) qv[l >> 1] & 0x0F);
            dst[l] = (T) (d * (float) (q - 8));
        }
        *(sycl::vec<T, 8> *) (y + e0) = dst;   // 8xT bytes, not vec<int32_t,2> (D39)
    });
}
void ggml_sycl_q4_0_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q4_0_reordered_to_fp16_t<sycl::half>(vx, y, k, seg, stream);
}
void ggml_sycl_q4_0_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q4_0_reordered_to_fp16_t<float>(vx, y, k, seg, stream);
}

// ---- row-split ("KV reorder") q5_1 -> f16/f32 ----
// Layout, per segment, matching the writer in cpy.cpp EXACTLY:
//   [seg/2 nibble bytes][seg/8 5th-bit plane][seg/8 (d,m) half2 tail]
// The plane is ELEMENT-MAJOR and this layout's own: bit e is element e's 5th bit,
// so it must be indexed with the chunk-relative e -- indexing a uint32_t by an
// absolute element offset would shift by up to 254, which is UB (that was a real
// bug in the tile loader, recorded as D23-adjacent in the campaign notes).
template <typename T>
static void ggml_sycl_q5_1_reordered_to_fp16_t(const void * vx, T * y, int64_t k, int seg,
                                               dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % QK5_1 == 0 && k % seg == 0);
    GGML_ASSERT((seg & (seg - 1)) == 0);
    const uint32_t noct      = (uint32_t) (k / 8);
    const uint32_t seg_u     = (uint32_t) seg;
    const uint32_t seg_shift = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t segblk    = seg_u / QK5_1;
    const uint32_t segbytes  = seg_u / 2 + segblk * 4 + segblk * 4;
    constexpr int WGS = 256;
    const int64_t ng = ((int64_t) noct + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>(ng * WGS, WGS), [=](sycl::nd_item<1> it) {
        const uint32_t i = (uint32_t) it.get_global_linear_id();
        if (i >= noct) { return; }
        const uint32_t e0 = i * 8;
        const uint32_t g  = e0 >> seg_shift;
        const uint32_t o  = e0 & (seg_u - 1);
        const char *  segp = (const char *) vx + (size_t) g * segbytes;
        uint8_t qv[8];   // 8 bytes: the vec<int32_t,2> load below stores 8 (D38)
        *(sycl::vec<int32_t, 2> *) qv =
            *(const sycl::vec<int32_t, 2> *) ((const uint8_t *) segp + (o >> 1));
        // 5th-bit plane, element-major: one byte covers 8 elements, bit e%8 is element e.
        const uint8_t qh = ((const uint8_t *) segp)[seg_u / 2 + (o >> 3)];
        const sycl::half2 dm =
            ((const sycl::half2 *) (segp + seg_u / 2 + segblk * 4))[o >> 5];
        const float d = (float) dm.x();
        const float m = (float) dm.y();
        sycl::vec<T, 8> dst;   // vec, not T[8] -- DPC++ will not assign from a raw array (D39)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int e = o + l;                       // ABSOLUTE within the segment,
            const int q = (l & 1) ? (((int) (qv[l >> 1] >> 4) & 0x0F)
                                  |  (int) (((qh >> (e & 7)) & 1u) << 4))
                                 : (((int) qv[l >> 1] & 0x0F)
                                  |  (int) (((qh >> (e & 7)) & 1u) << 4));
            dst[l] = (T) (q * d + m);
        }
        *(sycl::vec<T, 8> *) (y + e0) = dst;   // 8xT bytes, not vec<int32_t,2> (D39)
    });
}
void ggml_sycl_q5_1_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q5_1_reordered_to_fp16_t<sycl::half>(vx, y, k, seg, stream);
}
void ggml_sycl_q5_1_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q5_1_reordered_to_fp16_t<float>(vx, y, k, seg, stream);
}

void ggml_sycl_q8_0_reordered_to_fp16(const void * vx, sycl::half * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q8_0_reordered_to_fp16_t<sycl::half>(vx, y, k, seg, stream);
}

void ggml_sycl_q8_0_reordered_to_fp32(const void * vx, float * y, int64_t k, int seg,
                                      dpct::queue_ptr stream) {
    ggml_sycl_q8_0_reordered_to_fp16_t<float>(vx, y, k, seg, stream);
}

void ggml_sycl_q8_0_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                         dpct::queue_ptr stream) {
    ggml_sycl_q8_0_reordered_to_fp16_nc_t<sycl::half>(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
}

void ggml_sycl_q8_0_reordered_to_fp32_nc(const void * vx, float * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                         dpct::queue_ptr stream) {
    ggml_sycl_q8_0_reordered_to_fp16_nc_t<float>(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
}

void ggml_sycl_q4_0_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                         dpct::queue_ptr stream) {
    ggml_sycl_q4_0_reordered_to_fp16_nc_t<sycl::half>(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
}
void ggml_sycl_q5_1_reordered_to_fp16_nc(const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                         int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                         dpct::queue_ptr stream) {
    ggml_sycl_q5_1_reordered_to_fp16_nc_t<sycl::half>(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
}

void ggml_sycl_reordered_to_fp16(ggml_type type, const void * vx, sycl::half * y, int64_t k, int seg,
                                 dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            ggml_sycl_q4_0_reordered_to_fp16(vx, y, k, seg, stream);
            break;
        case GGML_TYPE_Q5_1:
            ggml_sycl_q5_1_reordered_to_fp16(vx, y, k, seg, stream);
            break;
        case GGML_TYPE_Q8_0:
            ggml_sycl_q8_0_reordered_to_fp16(vx, y, k, seg, stream);
            break;
        default:
            GGML_ABORT("reordered_to_fp16: type %d has no row-split reader", (int) type);
    }
}

void ggml_sycl_reordered_to_fp16_nc(ggml_type type, const void * vx, sycl::half * y, int64_t ne00, int64_t ne01,
                                    int64_t ne02, int64_t ne03, size_t nb01, size_t nb02, size_t nb03, int seg,
                                    dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            ggml_sycl_q4_0_reordered_to_fp16_nc(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
            break;
        case GGML_TYPE_Q5_1:
            ggml_sycl_q5_1_reordered_to_fp16_nc(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
            break;
        case GGML_TYPE_Q8_0:
            ggml_sycl_q8_0_reordered_to_fp16_nc(vx, y, ne00, ne01, ne02, ne03, nb01, nb02, nb03, seg, stream);
            break;
        default:
            GGML_ABORT("reordered_to_fp16_nc: type %d has no row-split reader", (int) type);
    }
}

bool ggml_sycl_kv_rows_to_fp16_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
#endif
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

template <typename src_t>
static void kv_rows_dense_to_fp16_kernel(const char * __restrict__ src, const int32_t * __restrict__ rows,
                                         sycl::half * __restrict__ dst,
                                         int64_t d, int64_t src_ne1, int64_t Hkv, size_t nb1, size_t nb2,
                                         int64_t n_kv_rows, int64_t s0, int64_t mb, dpct::queue_ptr stream) {
    const int64_t total = mb * Hkv * n_kv_rows * d;
    if (total == 0) {
        return;
    }
    constexpr int WGS = 256;
    const int64_t ng = (total + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>((size_t) (ng * WGS), WGS), [=](sycl::nd_item<1> it) {
        const int64_t gid = (int64_t) it.get_global_linear_id();
        if (gid >= total) {
            return;
        }
        const int64_t row_slot = gid / d;
        const int64_t e        = gid % d;
        const int64_t slot     = row_slot % n_kv_rows;
        const int64_t bh       = row_slot / n_kv_rows;
        const int64_t h        = bh % Hkv;
        const int64_t b_loc    = bh / Hkv;
        const int32_t row      = rows[(s0 + b_loc) * n_kv_rows + slot];
        if (row < 0 || row >= src_ne1) {
            dst[gid] = sycl::half(0.0f);
            return;
        }
        const src_t * p = (const src_t *) (src + (size_t) row * nb1 + (size_t) h * nb2);
        if constexpr (std::is_same_v<src_t, sycl::half>) {
            dst[gid] = p[e];
        } else {
            dst[gid] = (sycl::half) (float) p[e];
        }
    });
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void kv_rows_aos_to_fp16_kernel(const char * __restrict__ src, const int32_t * __restrict__ rows,
                                       sycl::half * __restrict__ dst,
                                       int64_t d, int64_t src_ne1, int64_t Hkv, size_t nb1, size_t nb2,
                                       int64_t n_kv_rows, int64_t s0, int64_t mb, dpct::queue_ptr stream) {
    GGML_ASSERT(d % qk == 0);
    const int64_t half_d      = d / 2;
    const int64_t total_pairs = mb * Hkv * n_kv_rows * half_d;
    if (total_pairs == 0) {
        return;
    }
    constexpr int WGS = 256;
    const int64_t ng = (total_pairs + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>((size_t) (ng * WGS), WGS), [=](sycl::nd_item<1> it) {
        const int64_t gid = (int64_t) it.get_global_linear_id();
        if (gid >= total_pairs) {
            return;
        }
        const int64_t row_slot = gid / half_d;
        const int64_t i        = 2 * (gid % half_d);
        const int64_t slot     = row_slot % n_kv_rows;
        const int64_t bh       = row_slot / n_kv_rows;
        const int64_t h        = bh % Hkv;
        const int64_t b_loc    = bh / Hkv;
        const int32_t row      = rows[(s0 + b_loc) * n_kv_rows + slot];

        const int64_t ib       = i / qk;
        const int64_t iqs      = (i % qk) / qr;
        const int64_t iybs     = i - (i % qk);
        const int64_t y_offset = (qr == 1) ? 1 : (qk / 2);
        sycl::half *  y        = dst + (size_t) row_slot * d;

        if (row < 0 || row >= src_ne1) {
            y[iybs + iqs]            = sycl::half(0.0f);
            y[iybs + iqs + y_offset] = sycl::half(0.0f);
            return;
        }
        const void *  vx = src + (size_t) row * nb1 + (size_t) h * nb2;
        sycl::float2  v;
        dequantize_kernel(vx, ib, (int) iqs, v);
        y[iybs + iqs]            = (sycl::half) v.x();
        y[iybs + iqs + y_offset] = (sycl::half) v.y();
    });
}

template <ggml_type type>
static void kv_rows_reordered_to_fp16_kernel(const char * __restrict__ src, const int32_t * __restrict__ rows,
                                             sycl::half * __restrict__ dst,
                                             int64_t d, int64_t src_ne1, int64_t Hkv, size_t nb1, size_t nb2,
                                             int64_t n_kv_rows, int64_t s0, int64_t mb, int seg,
                                             dpct::queue_ptr stream) {
    GGML_ASSERT(seg > 0 && seg % 32 == 0 && d % seg == 0 && (seg & (seg - 1)) == 0 && d % 8 == 0);
    const uint32_t noct_row   = (uint32_t) (d / 8);
    const int64_t  total_octs = mb * Hkv * n_kv_rows * noct_row;
    if (total_octs == 0) {
        return;
    }
    const uint32_t seg_u     = (uint32_t) seg;
    const uint32_t seg_shift = (uint32_t) __builtin_ctz(seg_u);
    const uint32_t segblk    = seg_u / 32;
    const uint32_t segbytes  = type == GGML_TYPE_Q8_0 ? (seg_u + segblk * (uint32_t) sizeof(sycl::half))
                             : type == GGML_TYPE_Q4_0 ? (seg_u / 2 + segblk * (uint32_t) sizeof(sycl::half))
                                                      : (seg_u / 2 + segblk * 4 + segblk * 4);
    const bool q8_align8 = seg_u >= 128 && (((uintptr_t) src | nb1 | nb2) & 7u) == 0;
    const bool q4_align4 = seg_u >= 64  && (((uintptr_t) src | nb1 | nb2) & 3u) == 0;
    const bool q5_align4 = (((uintptr_t) src | nb1 | nb2) & 3u) == 0;
    constexpr int WGS = 256;
    const int64_t ng = (total_octs + WGS - 1) / WGS;
    stream->parallel_for(sycl::nd_range<1>((size_t) (ng * WGS), WGS), [=](sycl::nd_item<1> it) {
        const int64_t gid = (int64_t) it.get_global_linear_id();
        if (gid >= total_octs) {
            return;
        }
        const int64_t  row_slot = gid / noct_row;
        const uint32_t e0       = (uint32_t) (gid % noct_row) * 8;
        const int64_t  slot     = row_slot % n_kv_rows;
        const int64_t  bh       = row_slot / n_kv_rows;
        const int64_t  h        = bh % Hkv;
        const int64_t  b_loc    = bh / Hkv;
        const int32_t  row      = rows[(s0 + b_loc) * n_kv_rows + slot];
        sycl::half *   out_p    = dst + (size_t) row_slot * d + e0;

        if (row < 0 || row >= src_ne1) {
            *(sycl::vec<sycl::half, 8> *) out_p = sycl::vec<sycl::half, 8>(sycl::half(0.0f));
            return;
        }
        const uint32_t g    = e0 >> seg_shift;
        const uint32_t o    = e0 & (seg_u - 1);
        const char *   segp = src + (size_t) row * nb1 + (size_t) h * nb2 + (size_t) g * segbytes;
        sycl::vec<sycl::half, 8> out;
        if constexpr (type == GGML_TYPE_Q8_0) {
            int8_t qv[8];
            if (q8_align8) {
                *(sycl::vec<int32_t, 2> *) qv = *(const sycl::vec<int32_t, 2> *) ((const int8_t *) segp + o);
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    qv[l] = ((const int8_t *) segp)[o + l];
                }
            }
            const float d_s = (float) ((const sycl::half *) (segp + seg_u))[o >> 5];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                out[l] = (sycl::half) (d_s * (float) qv[l]);
            }
        } else if constexpr (type == GGML_TYPE_Q4_0) {
            uint8_t qv[4];
            if (q4_align4) {
                *(uint32_t *) qv = *(const uint32_t *) ((const uint8_t *) segp + (o >> 1));
            } else {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    qv[l] = ((const uint8_t *) segp)[(o >> 1) + l];
                }
            }
            const float d_s = (float) ((const sycl::half *) (segp + seg_u / 2))[o >> 5];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int q = (l & 1) ? ((int) (qv[l >> 1] >> 4) & 0x0F) : ((int) qv[l >> 1] & 0x0F);
                out[l] = (sycl::half) (d_s * (float) (q - 8));
            }
        } else {
            uint8_t qv[4];
            if (q5_align4) {
                *(uint32_t *) qv = *(const uint32_t *) ((const uint8_t *) segp + (o >> 1));
            } else {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    qv[l] = ((const uint8_t *) segp)[(o >> 1) + l];
                }
            }
            const uint8_t     qh  = ((const uint8_t *) segp)[seg_u / 2 + (o >> 3)];
            const sycl::half * dm_p = (const sycl::half *) (segp + seg_u / 2 + segblk * 4) + (size_t) (o >> 5) * 2;
            const float       d_s = (float) dm_p[0];
            const float       m_s = (float) dm_p[1];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const uint32_t e = o + (uint32_t) l;
                const int q = (l & 1)
                    ? (((int) (qv[l >> 1] >> 4) & 0x0F) | (int) (((qh >> (e & 7u)) & 1u) << 4))
                    : (((int)  qv[l >> 1]       & 0x0F) | (int) (((qh >> (e & 7u)) & 1u) << 4));
                out[l] = (sycl::half) ((float) q * d_s + m_s);
            }
        }
        *(sycl::vec<sycl::half, 8> *) out_p = out;
    });
}

void ggml_sycl_kv_rows_to_fp16(const ggml_tensor * src, const int32_t * rows, sycl::half * dst,
                                int64_t n_kv_rows, int64_t n_slices, int64_t s0, int64_t mb,
                                int seg, dpct::queue_ptr stream) {
    GGML_ASSERT(src != nullptr && rows != nullptr && dst != nullptr);
    GGML_ASSERT(src->ne[3] == 1 && src->nb[0] == ggml_type_size(src->type));
    GGML_ASSERT(s0 >= 0 && mb >= 0 && s0 + mb <= n_slices);
    const char *  src_data = (const char *) src->data;
    const int64_t d        = src->ne[0];
    const int64_t src_ne1  = src->ne[1];
    const int64_t Hkv      = src->ne[2];
    const size_t  nb1      = src->nb[1];
    const size_t  nb2      = src->nb[2];

    if (seg > 0) {
        switch (src->type) {
            case GGML_TYPE_Q4_0:
                kv_rows_reordered_to_fp16_kernel<GGML_TYPE_Q4_0>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, seg, stream);
                return;
            case GGML_TYPE_Q5_1:
                kv_rows_reordered_to_fp16_kernel<GGML_TYPE_Q5_1>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, seg, stream);
                return;
            case GGML_TYPE_Q8_0:
                kv_rows_reordered_to_fp16_kernel<GGML_TYPE_Q8_0>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, seg, stream);
                return;
            default:
                break;
        }
    }

    switch (src->type) {
        case GGML_TYPE_F16:
            kv_rows_dense_to_fp16_kernel<sycl::half>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        case GGML_TYPE_F32:
            kv_rows_dense_to_fp16_kernel<float>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            kv_rows_dense_to_fp16_kernel<sycl::ext::oneapi::bfloat16>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
#endif
        case GGML_TYPE_Q4_0:
            kv_rows_aos_to_fp16_kernel<QK4_0, QR4_0, dequantize_q4_0>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        case GGML_TYPE_Q4_1:
            kv_rows_aos_to_fp16_kernel<QK4_1, QR4_1, dequantize_q4_1>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        case GGML_TYPE_Q5_0:
            kv_rows_aos_to_fp16_kernel<QK5_0, QR5_0, dequantize_q5_0>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        case GGML_TYPE_Q5_1:
            kv_rows_aos_to_fp16_kernel<QK5_1, QR5_1, dequantize_q5_1>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        case GGML_TYPE_Q8_0:
            kv_rows_aos_to_fp16_kernel<QK8_0, QR8_0, dequantize_q8_0>(src_data, rows, dst, d, src_ne1, Hkv, nb1, nb2, n_kv_rows, s0, mb, stream);
            break;
        default:
            GGML_ABORT("kv_rows_to_fp16: unsupported type %d", (int) src->type);
    }
}
static bool is_reordered_src0(const ggml_tensor * dst) {
    return ggml_sycl_tensor_is_reordered(dst->src[0]);
}
template <typename dst_t>
static to_t_sycl_t<dst_t> ggml_get_dequant_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_sycl<QK1_0, QR1_0, dequantize_q1_0, dst_t>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_sycl<QK2_0, QR2_0, dequantize_q2_0, dst_t>;
        case GGML_TYPE_Q4_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_0_sycl_reorder;
            } else if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_0_sycl;
            } else {
                return dequantize_block_sycl<QK4_0, QR4_0, dequantize_q4_0, dst_t>;
            }
        case GGML_TYPE_Q4_1:
            if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_1_sycl;
            } else {
                return dequantize_block_sycl<QK4_1, QR4_1, dequantize_q4_1, dst_t>;
            }
        case GGML_TYPE_Q5_0:
            return dequantize_block_sycl<QK5_0, QR5_0, dequantize_q5_0, dst_t>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_sycl<QK5_1, QR5_1, dequantize_q5_1, dst_t>;
        case GGML_TYPE_Q8_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<QK8_0, QR8_0, dequantize_q8_0, dst_t>;
            }
        case GGML_TYPE_Q2_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q2_K_sycl_reorder;
            } else {
                return dequantize_row_q2_K_sycl;
            }
        case GGML_TYPE_Q3_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q3_K_sycl_reorder;
            } else {
                return dequantize_row_q3_K_sycl;
            }
        case GGML_TYPE_Q4_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_xxs_sycl_reorder;
            }
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_xs_sycl_reorder;
            }
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_s_sycl_reorder;
            }
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_xxs_sycl_reorder;
            } else {
                return dequantize_row_iq3_xxs_sycl;
            }
        case GGML_TYPE_IQ3_S:
            // reordered layout: ggml_sycl_layout<block_iq3_s> (layout.hpp), the contract
            // dequantize_block_iq3_s_reorder_wide documents
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_s_sycl_reorder;
            } else {
                return dequantize_row_iq3_s_sycl;
            }
        case GGML_TYPE_IQ4_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_XS>;
            } else {
                return dequantize_row_iq4_xs_sycl;
            }
        case GGML_TYPE_IQ4_NL:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_NL>;
            } else {
                return dequantize_row_iq4_nl_sycl;
            }
        case GGML_TYPE_MXFP4:
            if (is_reordered_src0(dst)) {
                return dequantize_row_mxfp4_sycl_reorder;
            }
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F32:
            if constexpr (std::is_same_v<dst_t, sycl::half>) {
                return convert_unary_sycl<float>;
            }
            break;
        case GGML_TYPE_F16:
            if constexpr (std::is_same_v<dst_t, float>) {
                return convert_unary_sycl<sycl::half>;
            }
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_F8_E4M3:
            return convert_unary_sycl<ggml_fp8_e4m3_t>;
        default:
            break;
    }
    GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
}

to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    return ggml_get_dequant_sycl<sycl::half>(type, dst);
}

to_fp16_sycl_t ggml_get_src1_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float, sycl::half, true>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16, sycl::half, true>;
#endif
        default:
            return ggml_get_to_fp16_sycl(type, dst);
    }
}

to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor *dst) {
    return ggml_get_dequant_sycl<float>(type, dst);
}


#ifdef GGML_SYCL_HAS_BF16
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * /*dst*/) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
    }
}
#endif

to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_Q1_0:
            return dequantize_block_nc_sycl<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_nc_sycl<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_nc_sycl<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_nc_sycl<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_nc_sycl<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_nc_sycl<QK8_0, QR8_0, dequantize_q8_0>;
        default:
            return nullptr;
    }
}

to_fp16_nc_sycl_t ggml_get_src1_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float, sycl::half, true>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16, sycl::half, true>;
#endif
        default:
            return ggml_get_to_fp16_nc_sycl(type);
    }
}
