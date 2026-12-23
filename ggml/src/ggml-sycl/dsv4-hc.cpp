#include "fusion.hpp"
#include "ggml-impl.h"
#include "ops.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

static constexpr int DSV4_HC = 4;

// tunable: one work-item per (embedding element, token)
static constexpr int dsv4_hc_pre_block_size = 256;

// gated: the weight is a per-element gate [n_embd, hc, n_tokens] passed through a sigmoid.
// otherwise it is one weight per (stream, token).
template <bool gated>
static void dsv4_hc_pre_f32_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd0, int64_t sd1,
        float scale,
        queue_ptr stream) {
    // the token is a grid dimension: a 64-bit division per work-item is emulated on Xe and costs more than the loads
    const int64_t num_blocks = (n_embd + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_tokens, num_blocks * dsv4_hc_pre_block_size),
                          sycl::range<2>(1, dsv4_hc_pre_block_size)),
        [=](sycl::nd_item<2> item) {
            const int64_t i0 = item.get_global_id(1);
            const int64_t it = item.get_global_id(0);
            if (i0 >= n_embd) {
                return;
            }

            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
                float wv;
                if constexpr (gated) {
                    const float gv = weights[i0*sw0 + ih*sw1 + it*sw2];
                    wv = 1.0f / (1.0f + sycl::exp(-gv));
                } else {
                    wv = weights[ih*sw0 + it*sw1];
                }
                sum += xv * wv;
            }

            dst[i0*sd0 + it*sd1] = scale * sum;
        });
}

static void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_f32_sycl(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter,
        queue_ptr stream) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t block_size = 256;
    const int64_t num_blocks = (n_tokens + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t it = item_ct1.get_global_id(0);

            if (it >= n_tokens) {
                return;
            }

            const float scale_comb = scale[2*ss0];
            float comb[DSV4_HC*DSV4_HC];

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                float max = -INFINITY;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
                    comb[idx] = v;
                    max = fmaxf(max, v);
                }

                float sum = 0.0f;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = expf(comb[idx] - max);
                    comb[idx] = v;
                    sum += v;
                }

                const float inv_sum = 1.0f / sum;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    comb[idx] = comb[idx] * inv_sum + eps;
                }
            }

            dsv4_hc_comb_norm_cols(comb, eps);
            for (int32_t i = 1; i < n_iter; ++i) {
                dsv4_hc_comb_norm_rows(comb, eps);
                dsv4_hc_comb_norm_cols(comb, eps);
            }

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
                }
            }
        });
}

// tunable: one work-item per (embedding element, stream, token)
static constexpr int dsv4_hc_post_block_size = 256;

// the float4 kernel is for prefill; decode stays on the scalar one
static constexpr int64_t dsv4_hc_post_vec4_min_tokens = 32;

// the SIGMOID kernel's formula, so a fused gate gives the same bits as the unfused chain
static __dpct_inline__ float dsv4_hc_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + sycl::exp(-x));
    }
    const float ex = sycl::exp(x);
    return ex / (1.0f + ex);
}

// comb == nullptr is identity mixing: each destination stream keeps its own residual
// instead of summing across the streams.
// gated: the post weight is gate_scale*sigmoid(post) + gate_bias (a fused SIGMOID -> SCALE chain).
template <bool has_comb, bool gated>
static void dsv4_hc_post_f32_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        float gate_scale, float gate_bias,
        queue_ptr stream) {
    // one work-item writes all streams of 4 elements, so x and each residual stream are read once
    const bool vec4_ok =
        hc == DSV4_HC &&
        n_embd > 0 &&
        n_tokens >= dsv4_hc_post_vec4_min_tokens &&
        sx0 == 1 && sr0 == 1 && sd0 == 1 &&
        (n_embd & 3) == 0 &&
        (sx1 & 3) == 0 &&
        (sr1 & 3) == 0 && (sr2 & 3) == 0 &&
        (sd1 & 3) == 0 && (sd2 & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(residual) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15) == 0;

    if (vec4_ok) {
        const int64_t n4         = n_embd >> 2;
        const int64_t block_size = n4 >= 256 ? 256 : 64;
        const int64_t num_blocks = (n4 + block_size - 1) / block_size;
        const int64_t sx1_4      = sx1 >> 2;
        const int64_t sr1_4      = sr1 >> 2;
        const int64_t sr2_4      = sr2 >> 2;
        const int64_t sd1_4      = sd1 >> 2;
        const int64_t sd2_4      = sd2 >> 2;
        const sycl::float4 * __restrict__ x4 = reinterpret_cast<const sycl::float4 *>(x);
        const sycl::float4 * __restrict__ r4 = reinterpret_cast<const sycl::float4 *>(residual);
        sycl::float4 * __restrict__ d4       = reinterpret_cast<sycl::float4 *>(dst);

        GGML_SYCL_DEBUG("[SYCL][HC_POST] stream-fused vec4 comb=%d gated=%d n_embd=%lld n_tokens=%lld bs=%lld\n",
                        (int) has_comb, (int) gated, (long long) n_embd, (long long) n_tokens,
                        (long long) block_size);
        ggml_sycl_record_fusion_fire(GGML_SYCL_FUSE_DSV4_HC_POST_VEC4);

        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tokens, num_blocks * block_size),
                              sycl::range<2>(1, block_size)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int64_t i4 = item.get_global_id(1);
                const int64_t it = item.get_global_id(0);
                const auto sg    = item.get_sub_group();
                const int  lane  = (int) sg.get_local_linear_id();

                float my_p = 0.0f;
                if (lane < DSV4_HC) {
                    my_p = post[lane * sp0 + it * sp1];
                    if constexpr (gated) {
                        my_p = gate_scale * dsv4_hc_sigmoid(my_p) + gate_bias;
                    }
                }
                const float p0 = sycl::group_broadcast(sg, my_p, 0);
                const float p1 = sycl::group_broadcast(sg, my_p, 1);
                const float p2 = sycl::group_broadcast(sg, my_p, 2);
                const float p3 = sycl::group_broadcast(sg, my_p, 3);

                if constexpr (has_comb) {
                    float c0[DSV4_HC], c1[DSV4_HC], c2[DSV4_HC], c3[DSV4_HC];
                    static_assert(WARP_SIZE >= DSV4_HC * DSV4_HC, "one sub-group lane loads each comb weight");
                    float my_c = 0.0f;
                    if (lane < DSV4_HC * DSV4_HC) {
                        const int idst = lane & 3;
                        const int isrc = lane >> 2;
                        my_c = comb[idst * sc0 + isrc * sc1 + it * sc2];
                    }
#pragma unroll
                    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                        c0[isrc] = sycl::group_broadcast(sg, my_c, isrc * 4 + 0);
                        c1[isrc] = sycl::group_broadcast(sg, my_c, isrc * 4 + 1);
                        c2[isrc] = sycl::group_broadcast(sg, my_c, isrc * 4 + 2);
                        c3[isrc] = sycl::group_broadcast(sg, my_c, isrc * 4 + 3);
                    }

                    if (i4 >= n4) {
                        return;
                    }

                    const sycl::float4 xv = x4[it * sx1_4 + i4];
                    const sycl::float4 * __restrict__ r_tok = r4 + it * sr2_4 + i4;
                    const sycl::float4 r0 = r_tok[0 * sr1_4];
                    const sycl::float4 r1 = r_tok[1 * sr1_4];
                    const sycl::float4 r2 = r_tok[2 * sr1_4];
                    const sycl::float4 r3 = r_tok[3 * sr1_4];

                    sycl::float4 * __restrict__ d_tok = d4 + it * sd2_4 + i4;
                    sycl::float4 s0 = xv * p0;
                    s0 = sycl::fma(r0, sycl::float4(c0[0]), s0);
                    s0 = sycl::fma(r1, sycl::float4(c0[1]), s0);
                    s0 = sycl::fma(r2, sycl::float4(c0[2]), s0);
                    s0 = sycl::fma(r3, sycl::float4(c0[3]), s0);
                    sycl::float4 s1 = xv * p1;
                    s1 = sycl::fma(r0, sycl::float4(c1[0]), s1);
                    s1 = sycl::fma(r1, sycl::float4(c1[1]), s1);
                    s1 = sycl::fma(r2, sycl::float4(c1[2]), s1);
                    s1 = sycl::fma(r3, sycl::float4(c1[3]), s1);
                    sycl::float4 s2 = xv * p2;
                    s2 = sycl::fma(r0, sycl::float4(c2[0]), s2);
                    s2 = sycl::fma(r1, sycl::float4(c2[1]), s2);
                    s2 = sycl::fma(r2, sycl::float4(c2[2]), s2);
                    s2 = sycl::fma(r3, sycl::float4(c2[3]), s2);
                    sycl::float4 s3 = xv * p3;
                    s3 = sycl::fma(r0, sycl::float4(c3[0]), s3);
                    s3 = sycl::fma(r1, sycl::float4(c3[1]), s3);
                    s3 = sycl::fma(r2, sycl::float4(c3[2]), s3);
                    s3 = sycl::fma(r3, sycl::float4(c3[3]), s3);
                    d_tok[0 * sd1_4] = s0;
                    d_tok[1 * sd1_4] = s1;
                    d_tok[2 * sd1_4] = s2;
                    d_tok[3 * sd1_4] = s3;
                } else {
                    if (i4 >= n4) {
                        return;
                    }

                    const sycl::float4 xv = x4[it * sx1_4 + i4];
                    const sycl::float4 * __restrict__ r_tok = r4 + it * sr2_4 + i4;
                    const sycl::float4 r0 = r_tok[0 * sr1_4];
                    const sycl::float4 r1 = r_tok[1 * sr1_4];
                    const sycl::float4 r2 = r_tok[2 * sr1_4];
                    const sycl::float4 r3 = r_tok[3 * sr1_4];

                    sycl::float4 * __restrict__ d_tok = d4 + it * sd2_4 + i4;
                    d_tok[0 * sd1_4] = sycl::fma(xv, sycl::float4(p0), r0);
                    d_tok[1 * sd1_4] = sycl::fma(xv, sycl::float4(p1), r1);
                    d_tok[2 * sd1_4] = sycl::fma(xv, sycl::float4(p2), r2);
                    d_tok[3 * sd1_4] = sycl::fma(xv, sycl::float4(p3), r3);
                }
            });
        return;
    }

    // token and stream are grid dimensions, as in the pre kernel
    const int64_t block_size = dsv4_hc_post_block_size;
    const int64_t num_blocks = (n_embd + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(n_tokens, hc, num_blocks * block_size), sycl::range<3>(1, 1, block_size)),
        [=](sycl::nd_item<3> item) {
            const int64_t i0   = item.get_global_id(2);
            const int64_t idst = item.get_global_id(1);
            const int64_t it   = item.get_global_id(0);
            if (i0 >= n_embd) {
                return;
            }

            float p = post[idst*sp0 + it*sp1];
            if constexpr (gated) {
                p = gate_scale * dsv4_hc_sigmoid(p) + gate_bias;
            }
            float sum = x[i0*sx0 + it*sx1] * p;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += residual[i0*sr0 + idst*sr1 + it*sr2];
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        });
}

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    queue_ptr stream = ctx.stream();

    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    }
}

void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    queue_ptr stream = ctx.stream();

    dsv4_hc_comb_f32_sycl(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter, stream);
}

static void dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const ggml_tensor * post,
                         bool gated, float gate_scale, float gate_bias) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    queue_ptr stream = ctx.stream();

    const auto launch = [&](auto has_comb, auto is_gated) {
        dsv4_hc_post_f32_sycl<decltype(has_comb)::value, decltype(is_gated)::value>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_scale, gate_bias, stream);
    };

    if (comb) {
        gated ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{});
    } else {
        gated ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{});
    }
}

void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    dsv4_hc_post(ctx, dst, dst->src[2], false, 1.0f, 0.0f);
}

void ggml_sycl_op_dsv4_hc_post_sigmoid_gate(ggml_backend_sycl_context & ctx, const ggml_tensor * sigmoid,
                                            const ggml_tensor * scale, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4, " : fused with SIGMOID + SCALE");
    dsv4_hc_post(ctx, dst, sigmoid->src[0], true, ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));
}
