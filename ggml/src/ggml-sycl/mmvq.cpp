#include "mmvq.hpp"
#include "dpas-check.hpp"

#include "ggml.h"
#include "common.hpp"
#include "element_wise.hpp"
#include "reorder.hpp"
#include "quants.hpp"
#include "vecdotq.hpp"

#include <sycl/ext/oneapi/work_group_static.hpp>

#include <algorithm>
#include <cmath>

#ifdef GGML_SYCL_MMVQ_HAS_XMX
#    include "esimd.hpp"
#endif // GGML_SYCL_MMVQ_HAS_XMX

// vec_dot_q_sycl_t adapters for the IQ vec_dots that take their codebook tables as extra
// arguments: bind the constant tables here (as vec_dot_iq2_s_q8_1 / vec_dot_iq1_m_q8_1 already do
// internally) so they can be used as template arguments of mul_mat_vec_q_moe.
static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq2_xxs_q8_1(vbq, bq8_1, iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
}

static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, iq2xs_grid);
}

static __dpct_inline__ float vec_dot_iq3_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq3_xxs_q8_1(vbq, bq8_1, iqs, iq3xxs_grid);
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

static __dpct_inline__ float vec_dot_iq1_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq1_s_q8_1(vbq, bq8_1, iqs, iq1s_grid_gpu);
}

// Minimum weight-row count at which the Q4_K multi-column MMVQ kernel handles two output rows per
// subgroup (rows_per_sg == 2) instead of one, when ncols_dst == 2.
//
// Pairing rows lets a subgroup load each activation block once and apply it to two rows, at the cost
// of halving the number of subgroups in the launch. With only two destination columns there is too
// little work per row to hide that loss of parallelism, so pairing only pays off once there are
// enough rows to keep the device occupied. This is a measured performance crossover, not a
// correctness or hardware limit - both variants compute the same result for any nrows.
//
// Derived on Intel Arc Pro B70 with `test-backend-ops perf -o MUL_MAT` (Q4_K, ncols_dst == 2),
// sweeping nrows over 5120..6912 at ncols 17408 and 19968: one row per subgroup was up to 9% faster
// below the crossover, two rows per subgroup 8-15% faster above it, and the crossover fell inside
// (6144, 6272] for both ncols with no measurable ncols dependence. A later 32-row granularity sweep
// narrowed it to (6144, 6176], so 6272 is a conservative gate rather than the exact crossover.
// ncols_dst >= 3 amortizes the activation loads over more columns and is faster with two rows at
// every row count, so it does not consult this threshold.
static constexpr int Q4_K_MMVQ_ROW_PAIR_MIN_NROWS = 6272;

template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_reorder(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                  const int ncols, const int nrows, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row          = workgroup_id * sg_range + sg_id;

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int64_t nblocks                     = (int64_t) nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;  // x block index

        const auto         bx_offset      = block_type::get_block_offset(ibx, nblocks);
        const auto         d_offset       = block_type::get_d_offset(nrows, ncols, ibx);
        // Y block index that aligns with ibx
        const int iby = i * block_type::block_to_q8_1_ratio();
        const int8_t* q8_1_quant_ptr = (const int8_t*)vy + iby * QK8_1;
        const sycl::half2* q8_1_ds_ptr = (const sycl::half2*)((const char*)vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            // x block quant index when casting the quants to int
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
        }
    }

    auto sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum, std::plus<>());

    if (sg.leader()) {
        dst[row] = sum;
    }
}

// Two INDEPENDENT reorder mat-vecs over ONE shared q8_1 activation in one dispatch
// (decode only, one row per subgroup, ncols_dst==1). Unlike the equal-shape pair
// kernel below, the two weights may have different row counts: the padded row space
// is segmented, workgroups below rows1_padded compute tensor 1 rows, the rest
// compute tensor 2 rows. Both weights MUST share ncols and the reorder (SoA) layout.
// This exists because the per-op submission cost (~26 us host-side) dwarfs these
// mat-vecs' GPU time at ncols_dst==1; halving the launches is the entire win.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_reorder_grouped2(const void * __restrict__ vx1, float * __restrict__ dst1,
                                           const int nrows1, const void * __restrict__ vx2,
                                           float * __restrict__ dst2, const int nrows2,
                                           const void * __restrict__ vy, const int ncols,
                                           const int rows1_padded, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  grow         = workgroup_id * sg_range + sg_id;

    const void * vx;
    float *      dst;
    int          nrows;
    int          row;
    if (grow < rows1_padded) {
        vx    = vx1;
        dst   = dst1;
        nrows = nrows1;
        row   = grow;
    } else {
        vx    = vx2;
        dst   = dst2;
        nrows = nrows2;
        row   = grow - rows1_padded;
    }
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int64_t nblocks                     = (int64_t) nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
#pragma unroll(4)
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;  // x block index

        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        // Y block index that aligns with ibx
        const int          iby           = i * block_type::block_to_q8_1_ratio();
        const int8_t *     q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr   = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
        }
    }

    auto sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum, std::plus<>());

    if (sg.leader()) {
        dst[row] = sum;
    }
}

// With has_fusion, `vgate` is a second weight matrix sharing vx's shape, stride and reorder
// layout: one pass computes both row dot products and the epilogue writes glu(gate, up).
template <typename reorder_vec_dot_q_sycl, int ncols_dst, bool has_fusion = false, int rows_per_sg = 1,
          bool shared_weights = reorder_vec_dot_shared_weights<reorder_vec_dot_q_sycl::gtype>::value>
static void mul_mat_vec_q_reorder_ncols(const void * __restrict__ vx, const void * __restrict__ vgate,
                                        const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                        const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                        const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row0         = (workgroup_id * sg_range + sg_id) * rows_per_sg;

    // row is sub-group uniform, so this retires whole sub-groups and the collectives below
    // stay convergent
    if (row0 >= nrows) {
        return;
    }

    static_assert(rows_per_sg == 1 ||
                  reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value);

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int64_t nblocks                     = (int64_t) nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum[ncols_dst][rows_per_sg] = {};
    // sized 1 rather than 0 when unused: zero-length arrays are not standard C++, and the
    // array is dead and eliminated in that case
    [[maybe_unused]] float partial_gate[has_fusion ? ncols_dst : 1][has_fusion ? rows_per_sg : 1] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int  iby       = i * block_type::block_to_q8_1_ratio();

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            if constexpr (rows_per_sg > 1) {
                typename reorder_vec_dot_q_sycl::weights wx[rows_per_sg];
                [[maybe_unused]] typename reorder_vec_dot_q_sycl::weights wg[rows_per_sg];
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = sycl::min(row0 + r, nrows - 1);
                    const int64_t ibx = (int64_t) row * blocks_per_row + i;
                    const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                    const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                    wx[r] = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                    if constexpr (has_fusion) {
                        wg[r] = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + (size_t) j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));
                    const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);
#pragma unroll
                    for (int r = 0; r < rows_per_sg; ++r) {
                        partial_sum[j][r] += reorder_vec_dot_q_sycl::apply(wx[r], a);
                        if constexpr (has_fusion) {
                            partial_gate[j][r] += reorder_vec_dot_q_sycl::apply(wg[r], a);
                        }
                    }
                }
            } else if constexpr (shared_weights) {
                const int64_t ibx = (int64_t) row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                const auto wx = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                if constexpr (has_fusion) {
                    const auto wg = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + (size_t) j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        // up and gate share the activation, so load it once and apply it twice
                        const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::apply(wx, a);
                        partial_gate[j][0] += reorder_vec_dot_q_sycl::apply(wg, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + (size_t) j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::dot(wx, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            } else {
                const int64_t ibx = (int64_t) row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + (size_t) j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                    partial_sum[j][0] +=
                        reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                    if constexpr (has_fusion) {
                        partial_gate[j][0] +=
                            reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            float sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum[j][r], std::plus<>());

            if constexpr (has_fusion) {
                const float gate = sycl::reduce_over_group(nd_item.get_sub_group(), partial_gate[j][r], std::plus<>());

                // uniform across the launch; the launcher only instantiates SWIGLU and GEGLU
                sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
            }

            if (sg.leader() && row0 + r < nrows) {
                dst[(int64_t) j * stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                          const int ncols, const int nrows, const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;  // Ensuring blocks_per_warp > 0

    assert(blocks_per_warp > 0);

    // partial sum for each thread
    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;  // x block index

        const int iby = i * (qk / QK8_1);          // y block index that aligns with ibx

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) %
                                          (qi / vdr));  // x block quant index when casting the quants to int

            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_sycl_t vec_dot_q_sycl, int ncols_dst>
static void mul_mat_vec_q_ncols(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int stride_col_y,
        const int stride_col_dst,
        const sycl::nd_item<3> & item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1)
                  + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    // partial sums: one per output column
    float tmp[ncols_dst] = {0.0f};

    const block_q_t  * x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr);
         i < blocks_per_row;
         i += blocks_per_warp) {

        const int64_t ibx = (int64_t) row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        // read weight block once, dot against all columns
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmp[j] += vec_dot_q_sycl(&x[ibx], &y[(int64_t) j * stride_col_y + iby], iqs);
            }
        }
    }

    // reduce within subgroup
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmp[j] += dpct::permute_sub_group_by_xor(
                item_ct1.get_sub_group(), tmp[j], mask);
        }
    }

    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[(int64_t) j * stride_col_dst + row] = tmp[j];
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl, int assert_qk>
static void launch_mul_mat_vec_q(const void * vx, const void * vy, float * dst,
                                 const int ncols, const int nrows, const int ncols_dst,
                                 const int stride_col_y, const int stride_col_dst,
                                 dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % assert_qk == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    const auto launch = [&](auto ncols_tag) {
        constexpr int N = decltype(ncols_tag)::value;
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 if constexpr (N == 1) {
                                     mul_mat_vec_q<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                                         vx, vy, dst, ncols, nrows, item_ct1);
                                 } else {
                                     mul_mat_vec_q_ncols<qk, qi, block_q_t, vdr, vec_dot_q_sycl, N>(
                                         vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                                 }
                             });
        });
    };

    switch (ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported ncols_dst=%d", ncols_dst);
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);

// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xxs_q8_1(&x[ibx], &y[iby], iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xs_q8_1(&x[ibx], &y[iby], iqs, iq2xs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_s_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, iq3xxs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_adapter(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_s_q8_1(&x[ibx], &y[iby], iqs, iq3s_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_s_q8_1(&x[ibx], &y[iby], iqs, iq1s_grid_gpu);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_m_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_m_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_nl_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_nl_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}


template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_xs_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_0 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for MXFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for NVFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q8_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (g_ggml_sycl_mmvq_wide) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q_reorder<reorder_vec_dot_q8_0_wide>(vx, vy, dst, ncols, nrows, nd_item);
                             });
        });
        return;
    }

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q8_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q8_0 reorder multi-col MMVQ", ncols_dst);
    }
}

// MXFP4 reorder GEMV. Only MoE expert slices are reordered (opt_for_reorder_id); these dense entry
// points serve per-expert ggml_sycl_mul_mat calls from multi-token MUL_MAT_ID after that reorder.
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(vx, vy, dst, ncols, nrows,
                                                                                            nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_mxfp4_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for MXFP4 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q8_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q8_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q1_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q2_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q2_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q2_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void reorder_mul_mat_vec_q3_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q3_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q3_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q3_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_q4_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}

// Compute one lane's Q4_K partial from an already-loaded weight quad vq (+ its
// group scales sc / mins m / block dm4f) against one column's activation halves
// u0/u1. Split out so the multi-column kernel can load the weight once per block
// and reuse it across every activation column.
static inline float mul_mat_vec_q4_K_reorder_wide_dot(const sycl::int4 & vq, const uint8_t * sc, const uint8_t * m,
                                 const sycl::float2 & dm4f, int half, const sycl::int4 & u0, const sycl::int4 & u1,
                                 float d8_0, float d8_1, float s8_0, float s8_1) {
    // Accumulate the two dot products in int32 and apply the scales once, instead of
    // scaling every term.
    //
    // `d8_0`/`d8_1` (activation block scales) and `sc[0]`/`sc[1]` (weight group scales)
    // are all invariant across p, yet the previous form paid, for each of the 8 terms,
    // an int multiply by sc, an int->float convert, a float multiply by d8 and a float
    // add -- while passing 0 as dp4a's accumulator and discarding it. dp4a carries the
    // accumulator for free, so the whole p-loop collapses to 8 dp4a, and the scaling
    // becomes 2 converts + 4 multiplies + 1 add for the entire call.
    //
    // Exact, and strictly better rounded than what it replaces: the nibbles are 0..15
    // and the activations int8, so |dot| <= 4 lanes * 4 iters * 15 * 127 = 30480, and
    // after the 6-bit scale still under 2e6 -- three orders inside int32. Integer
    // accumulation cannot round at all, where the old float chain rounded 8 times.
    int dot0 = 0;
    int dot1 = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int vp = vq[p];
        dot0 = dpct::dp4a((vp >> 0) & 0x0F0F0F0F, u0[p], dot0);
        dot1 = dpct::dp4a((vp >> 4) & 0x0F0F0F0F, u1[p], dot1);
    }
    const float sumf_d = d8_0 * (float) (dot0 * sc[0]) + d8_1 * (float) (dot1 * sc[1]);
    const float sumf_m = (half == 0) ? (s8_0 * m[0] + s8_1 * m[1]) : 0.0f;
    return dm4f.x() * sumf_d - dm4f.y() * sumf_m;
}

// Per-lane Q4_K contribution for the wide (128-bit) reorder MMVQ kernels below.
// One lane owns int4 index c (0..7) of a 128-byte block: scale group g=c/2, and
// half=c&1 selects the v[0] (even) or v[1] (odd) nibble quad. Loads the weight
// quad as one contiguous sycl::int4, dp4a's it against the shared activation
// halves u0/u1, and returns dm.x*sum_d - dm.y*sum_m (the min term is added only
// on the even lane, once per group). Matches vec_dot_q4_K_q8_1_impl_vmmq_presum.
static inline float mul_mat_vec_q4_K_reorder_wide_lane_partial(const uint8_t * qs, const uint16_t * scales, const sycl::half2 * dms,
                                          int c, const sycl::int4 & u0, const sycl::int4 & u1, float d8_0,
                                          float d8_1, float s8_0, float s8_1) {
    const int g    = c >> 1;
    const int half = c & 1;

    // contiguous 128-bit weight load (fully coalesced across the wave)
    const sycl::int4 vq = *(reinterpret_cast<const sycl::int4 *>(qs) + c);

    // per-group scales / mins -- identical extraction to the scalar path
    uint16_t  aux[2];
    const int j = g;
    if (j < 2) {
        aux[0] = scales[j + 0] & 0x3f3f;
        aux[1] = scales[j + 2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = reinterpret_cast<const uint8_t *>(aux);
    const uint8_t * m  = sc + 2;

    const sycl::float2 dm4f = (*dms).convert<float, sycl::rounding_mode::automatic>();

    return mul_mat_vec_q4_K_reorder_wide_dot(vq, sc, m, dm4f, half, u0, u1, d8_0, d8_1, s8_0, s8_1);
}

// WG-cooperative q8_1 SoA emission of the GLU output a glu-epi anchor just stored.
// The wide kernels map one row per subgroup; the EMIT launchers pick QK8_1 subgroups
// per WG, so a WG owns exactly QK8_1 consecutive rows = one q8_1 block per activation
// column for ANY WARP_SIZE dividing QK8_1 (production INTEL builds are 16-lane). After
// a WG barrier makes the leaders' f32 stores visible, subgroup 0 re-reads the block's
// 32 values (EPW per lane) and quantizes -- arithmetic matches producer_q8_emit /
// quantize_and_reorder_q8_1_soa bit-for-bit, so the consumer cannot tell who filled
// the mirror. Callers gate on nrows % QK8_1 == 0 (full WGs: the early row-guard is
// then dead and every work-item reaches the barrier).
//
// This restores the emission the glu-epi fusion silently dropped: before it, the
// standalone GLU kernel emitted this mirror and ffn_down never quantized at decode;
// anchoring the GLU into the up mat-vec bypassed that producer, and the down
// projection has been paying an in-window quantize kernel per layer since. The
// same-type fully-fused GLU path (mul_mat_vec_q_reorder_glu) still bypasses its
// producer the same way; no model on this box dispatches it, so it is left alone.
static __dpct_inline__ void mmvq_glu_q8_emit(const float * glu_dst, char * q8_out, const int q8_kx,
                                             const int ncols_dst, const int stride_col_dst,
                                             const sycl::nd_item<3> & nd_item) {
    nd_item.barrier(sycl::access::fence_space::global_and_local);
    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = (int) sg.get_group_linear_range();
    const int  sg_id    = (int) sg.get_group_linear_id();
    static_assert(QK8_1 % WARP_SIZE == 0, "a subgroup must cover a whole q8_1 block");
    constexpr int EPW = QK8_1 / WARP_SIZE;  // elements per lane
    // one q8_1 block (QK8_1 rows) per subgroup; sg_range rows per WG
    if (sg_id >= sg_range / QK8_1) {
        return;
    }
    const int     lane     = sg.get_local_linear_id();
    const int     wg_base  = nd_item.get_group_linear_id() * sg_range + sg_id * QK8_1;
    const int64_t rowbytes = (int64_t) q8_kx + (q8_kx / QK8_1) * (int) sizeof(sycl::half2);
    for (int col = 0; col < ncols_dst; ++col) {
        float vv[EPW];
        float sum = 0.0f, amax = 0.0f;
#pragma unroll
        for (int e = 0; e < EPW; e++) {
            vv[e] = glu_dst[(int64_t) col * stride_col_dst + wg_base + lane * EPW + e];
            sum  += vv[e];
            amax  = sycl::fmax(amax, sycl::fabs(vv[e]));
        }
        sum  = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        const float d    = amax == 0.0f ? 1.0f : amax / 127.0f;
        char *      rowp = q8_out + col * rowbytes;
#pragma unroll
        for (int e = 0; e < EPW; e++) {
            ((int8_t *) rowp)[wg_base + lane * EPW + e] = static_cast<int8_t>(sycl::round(vv[e] / d));
        }
        if (lane == 0) {
            *(sycl::half2 *) (rowp + q8_kx + (wg_base / QK8_1) * (int) sizeof(sycl::half2)) =
                sycl::half2(sycl::half(amax == 0.0f ? 0.0f : d), sycl::half(sum));
        }
    }
}

// --- Wide (128-bit load) Q4_K reorder MMVQ, ncols_dst == 1 ---
// The scalar reorder path issues 32-bit loads (q4[0], q4[4]); on Battlemage
// those cap near half of achievable DRAM bandwidth. Here 8 lanes per 128-byte
// block issue *contiguous* sycl::int4 (128-bit) loads (fully coalesced across
// the whole sub-group wave), and the v[0]/v[1] halves of each dp4a are split
// across even/odd lanes so no sub-group shuffle is needed -- reduce_over_group
// sums the additive halves. Numerically identical to
// vec_dot_q4_K_q8_1_impl_vmmq_presum (min term added once per scale group).
template <bool EMIT_Q8 = false>
static void mul_mat_vec_q4_K_reorder_wide(const void * __restrict__ vx, const void * __restrict__ vy,
                                          float * __restrict__ dst, const int ncols, const int nrows,
                                          const sycl::nd_item<3> & nd_item,
                                          const float * __restrict__ glu_other = nullptr,
                                          float * __restrict__ glu_dst = nullptr,
                                          const bool glu_anchor_is_up = false,
                                          char * __restrict__ q8_out = nullptr, const int q8_kx = 0) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;   // 8 lanes cover one 128-byte block
    const int lb              = lane / 8;         // block within the wave
    const int c               = lane % 8;         // int4 index within the block (0..7)
    const int g               = c >> 1;           // scale group (0..3)
    const int half            = c & 1;            // 0 -> v[0] quad, 1 -> v[1] quad
    const int uoff            = half ? 4 : 0;     // int offset into each q8_1 sub-block

    const uint8_t *     base = static_cast<const uint8_t *>(vx);
    const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols);
    const int8_t *      vy8  = static_cast<const int8_t *>(vy);

    float partial = 0.0f;

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const int         gq8 = blk * (QK_K / QK8_1) + 2 * g;  // global q8_1 sub-block (i=0); i=1 -> +1
        const sycl::half2 ds0 = vyds[gq8 + 0];
        const sycl::half2 ds1 = vyds[gq8 + 1];
        // this lane's activation halves (L2-resident): one int4 per q8_1 sub-block
        const sycl::int4  u0  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 0) * QK8_1) + uoff);
        const sycl::int4  u1  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 1) * QK8_1) + uoff);

        partial += mul_mat_vec_q4_K_reorder_wide_lane_partial(base + ibx_off.first, reinterpret_cast<const uint16_t *>(base + d_off.first),
                                         reinterpret_cast<const sycl::half2 *>(base + d_off.second), c, u0, u1,
                                         ds0[0], ds1[0], ds0[1], ds1[1]);
    }

    const float row_sum = sycl::reduce_over_group(sg, partial, std::plus<>());
    if (sg.leader()) {
        if (glu_dst != nullptr) {
            // SWIGLU epilogue: the sibling mat-vec already wrote its row; fold
            // silu(gate)*up into this store and skip the standalone GLU kernel.
            const float other = glu_other[row];
            const float g     = glu_anchor_is_up ? other : row_sum;
            const float u     = glu_anchor_is_up ? row_sum : other;
            glu_dst[row]      = g / (1.0f + sycl::exp(-g)) * u;
        } else {
            dst[row] = row_sum;
        }
    }
    if constexpr (EMIT_Q8) {
        mmvq_glu_q8_emit(glu_dst, q8_out, q8_kx, 1, 0, nd_item);
    }
}

static void reorder_mul_mat_vec_q4_k_q8_1_wide_sycl(const void * vx, const void * vy, float * dst,
                                                    const int ncols, const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_K_reorder_wide(vx, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

// SWIGLU-epilogue wide mat-vec launchers (mixed-type gate/up triples): the anchor
// runs its own optimal wide kernel; the store reads the sibling's row and writes
// the GLU output. The anchor's own dst tensor is never written (GLU is its only
// consumer, same contract as the fully-fused GLU path).
static void reorder_mul_mat_vec_q4_k_q8_1_wide_glu_epi_sycl(const void * vx, const void * vy,
                                                            const float * glu_other, float * glu_dst,
                                                            const bool glu_anchor_is_up, const int ncols,
                                                            const int nrows, char * q8_out, const int q8_kx,
                                                            dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        if (q8_out != nullptr) {
            // the emission needs one q8_1 block (QK8_1 rows) per WG, so the EMIT
            // launch packs QK8_1 subgroups per WG regardless of WARP_SIZE
            const int            emit_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * QK8_1);
            const sycl::range<3> emit_nums(1, 1, emit_num_y);
            const sycl::range<3> emit_dims(1, GGML_SYCL_MMV_Y, QK8_1 * WARP_SIZE);
            cgh.parallel_for(sycl::nd_range<3>(emit_nums * emit_dims, emit_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide<true>(vx, vy, nullptr, ncols, nrows, nd_item,
                                                                     glu_other, glu_dst, glu_anchor_is_up,
                                                                     q8_out, q8_kx);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide(vx, vy, nullptr, ncols, nrows, nd_item,
                                                               glu_other, glu_dst, glu_anchor_is_up);
                             });
        }
    });
}

// Wide (128-bit load) SwiGLU-fused Q4_K reorder mat-vec, ncols_dst == 1.
// Same 8-lane coalesced int4 scheme as mul_mat_vec_q4_K_reorder_wide, but each
// block loads BOTH the up (vx) and gate (vgate) weights against the shared
// activation and writes silu(gate) * up. Matches mul_mat_vec_q_reorder_glu.
static void mul_mat_vec_q4_K_reorder_wide_glu(const void * __restrict__ vx, const void * __restrict__ vgate,
                                              const void * __restrict__ vy, float * __restrict__ dst,
                                              const int ncols, const int nrows, const sycl::nd_item<3> & nd_item) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int uoff            = (c & 1) ? 4 : 0;

    const uint8_t *     base_up   = static_cast<const uint8_t *>(vx);
    const uint8_t *     base_gate = static_cast<const uint8_t *>(vgate);
    const sycl::half2 * vyds      = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols);
    const int8_t *      vy8       = static_cast<const int8_t *>(vy);

    float partial_up   = 0.0f;
    float partial_gate = 0.0f;

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const int         gq8 = blk * (QK_K / QK8_1) + 2 * g;
        const sycl::half2 ds0 = vyds[gq8 + 0];
        const sycl::half2 ds1 = vyds[gq8 + 1];
        const sycl::int4  u0  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 0) * QK8_1) + uoff);
        const sycl::int4  u1  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 1) * QK8_1) + uoff);

        partial_up += mul_mat_vec_q4_K_reorder_wide_lane_partial(base_up + ibx_off.first,
                                            reinterpret_cast<const uint16_t *>(base_up + d_off.first),
                                            reinterpret_cast<const sycl::half2 *>(base_up + d_off.second), c, u0, u1,
                                            ds0[0], ds1[0], ds0[1], ds1[1]);
        partial_gate += mul_mat_vec_q4_K_reorder_wide_lane_partial(base_gate + ibx_off.first,
                                              reinterpret_cast<const uint16_t *>(base_gate + d_off.first),
                                              reinterpret_cast<const sycl::half2 *>(base_gate + d_off.second), c, u0, u1,
                                              ds0[0], ds1[0], ds0[1], ds1[1]);
    }

    const float up_sum   = sycl::reduce_over_group(sg, partial_up, std::plus<>());
    const float gate_sum = sycl::reduce_over_group(sg, partial_gate, std::plus<>());
    if (sg.leader()) {
        // SwiGLU: silu(gate) * up, silu(x) = x / (1 + exp(-x))
        const float silu = gate_sum / (1.0f + sycl::exp(-gate_sum));
        dst[row]         = silu * up_sum;
    }
}

// Wide (128-bit load) Q4_K reorder mat-vec serving TWO independent weight matrices over one
// activation, ncols_dst == 1. The loop is mul_mat_vec_q4_K_reorder_wide_glu's verbatim --
// identical weight geometry lets the second reuse the first's block offsets, and the q8_1
// activation is read once for both -- but the sums go to two destinations instead of being
// combined, one of them carrying the GDN decay epilogue of
// mul_mat_vec_q4_K_reorder_wide_dsa. DSA_FIRST says which side that is: the anchor of the
// fusion is whichever mat-vec ggml ordered first, and that is not fixed.
// Wide (128-bit load) Q4_K reorder mat-vec serving TWO independent weight matrices over one
// activation, ncols_dst == 1, in a single dispatch.
//
// One subgroup owns ONE (weight, row), so the grid is 2*nrows subgroups and each lane does
// exactly the work it does in the unfused kernel. That is the whole point and it is the
// opposite of what the SwiGLU pair kernel does: that one must carry both partials per lane
// because it combines them into one value, and it pays ~2x the per-lane work for it. Two
// destinations need no combining, so the second weight can be spent on parallelism instead
// -- which matters precisely here, where nrows is 48 and there is no occupancy to hide a
// second serial weight stream behind. Measured: the per-lane form cost +3.61 us/call on the
// absorbing kernel (9.53 -> 13.14) and gave back only +0.14% at the token level.
//
// DSA_FIRST says which of the two carries the GDN decay epilogue of
// mul_mat_vec_q4_K_reorder_wide_dsa; the anchor is whichever mat-vec ggml ordered first,
// and that is not fixed.
template <bool DSA_FIRST>
static void mul_mat_vec_q4_K_reorder_wide_pair_dsa(const void * __restrict__ vx, const void * __restrict__ vx2,
                                                   const void * __restrict__ vy, float * __restrict__ dst_raw,
                                                   const float * __restrict__ bias, const float * __restrict__ scale,
                                                   float * __restrict__ dst_dsa, const int ncols, const int nrows,
                                                   const sycl::nd_item<3> & nd_item) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  gid      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (gid >= 2 * nrows) {
        return;
    }
    const int second = gid >= nrows;  // 0 -> vx, 1 -> vx2
    const int row    = gid - second * nrows;

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int uoff            = (c & 1) ? 4 : 0;

    const uint8_t *     base = static_cast<const uint8_t *>(second ? vx2 : vx);
    const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols);
    const int8_t *      vy8  = static_cast<const int8_t *>(vy);

    float partial = 0.0f;

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const int         gq8 = blk * (QK_K / QK8_1) + 2 * g;
        const sycl::half2 ds0 = vyds[gq8 + 0];
        const sycl::half2 ds1 = vyds[gq8 + 1];
        const sycl::int4  u0  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 0) * QK8_1) + uoff);
        const sycl::int4  u1  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 1) * QK8_1) + uoff);

        partial += mul_mat_vec_q4_K_reorder_wide_lane_partial(base + ibx_off.first,
                                         reinterpret_cast<const uint16_t *>(base + d_off.first),
                                         reinterpret_cast<const sycl::half2 *>(base + d_off.second), c, u0, u1,
                                         ds0[0], ds1[0], ds0[1], ds1[1]);
    }

    const float sum = sycl::reduce_over_group(sg, partial, std::plus<>());
    if (sg.leader()) {
        if ((second == 0) == DSA_FIRST) {
            // identical spelling to mul_mat_vec_q4_K_reorder_wide_dsa, not an approximation
            const float x  = sum + bias[row];
            const float ax = sycl::fabs(x);
            const float m  = sycl::fmax(x, 0.0f);
            dst_dsa[row]   = (m + sycl::log1p(sycl::exp(-ax))) * scale[row];
        } else {
            dst_raw[row] = sum;
        }
    }
}

static void reorder_mul_mat_vec_q4_k_q8_1_pair_dsa_wide_sycl(const void * vx, const void * vx2, const void * vy,
                                                             float * dst_raw, const float * bias, const float * scale,
                                                             float * dst_dsa, const int ncols, const int nrows,
                                                             const bool dsa_first, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    // 2*nrows subgroups: one per (weight, row)
    const int            block_num_y   = ceil_div(2 * nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        if (dsa_first) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_pair_dsa<true>(vx, vx2, vy, dst_raw, bias, scale,
                                                                              dst_dsa, ncols, nrows, nd_item);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_pair_dsa<false>(vx, vx2, vy, dst_raw, bias, scale,
                                                                               dst_dsa, ncols, nrows, nd_item);
                             });
        }
    });
}


// Wide (128-bit load) Q4_K reorder mat-vec, ncols_dst == 1, with the GDN decay
// epilogue folded into the store: out[row] = softplus(sum + bias[row]) * scale[row].
// softplus is spelled exactly as op_softplus in element_wise.cpp (max(x,0) +
// log1p(exp(-|x|))), so the fused result is the same expression, not an approximation.
static void mul_mat_vec_q4_K_reorder_wide_dsa(const void * __restrict__ vx, const void * __restrict__ vy,
                                              const float * __restrict__ bias, const float * __restrict__ scale,
                                              float * __restrict__ dst, const int ncols, const int nrows,
                                              const sycl::nd_item<3> & nd_item) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int uoff            = (c & 1) ? 4 : 0;

    const uint8_t *     base = static_cast<const uint8_t *>(vx);
    const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols);
    const int8_t *      vy8  = static_cast<const int8_t *>(vy);

    float partial = 0.0f;

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const int         gq8 = blk * (QK_K / QK8_1) + 2 * g;
        const sycl::half2 ds0 = vyds[gq8 + 0];
        const sycl::half2 ds1 = vyds[gq8 + 1];
        const sycl::int4  u0  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 0) * QK8_1) + uoff);
        const sycl::int4  u1  = *reinterpret_cast<const sycl::int4 *>(reinterpret_cast<const int *>(vy8 + (gq8 + 1) * QK8_1) + uoff);

        partial += mul_mat_vec_q4_K_reorder_wide_lane_partial(base + ibx_off.first,
                                         reinterpret_cast<const uint16_t *>(base + d_off.first),
                                         reinterpret_cast<const sycl::half2 *>(base + d_off.second), c, u0, u1,
                                         ds0[0], ds1[0], ds0[1], ds1[1]);
    }

    const float sum = sycl::reduce_over_group(sg, partial, std::plus<>());
    if (sg.leader()) {
        const float x  = sum + bias[row];
        const float ax = sycl::fabs(x);
        const float m  = sycl::fmax(x, 0.0f);
        dst[row]       = (m + sycl::log1p(sycl::exp(-ax))) * scale[row];
    }
}

static void reorder_mul_mat_vec_q4_k_q8_1_dsa_wide_sycl(const void * vx, const void * vy, const float * bias,
                                                        const float * scale, float * dst, const int ncols,
                                                        const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_K_reorder_wide_dsa(vx, vy, bias, scale, dst, ncols, nrows, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_k_q8_1_glu_fused_wide_sycl(const void * vx, const void * vgate, const void * vy,
                                                              float * dst, const int ncols, const int nrows,
                                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_K_reorder_wide_glu(vx, vgate, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

// One dispatch covering two independent reorder mat-vecs that share an activation.
// Type-generic: instantiated for the K-quants whose reorder layout the pair fusion
// accepts (q4_K, q5_K). Row counts may differ; ncols must match.
template <ggml_type qtype>
static void reorder_mul_mat_vec_q_grouped2_sycl(const void * vx1, float * dst1, const int nrows1,
                                                const void * vx2, float * dst2, const int nrows2,
                                                const void * vy, const int ncols, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int        rows_per_wg   = GGML_SYCL_MMV_Y * (int) num_subgroups;
    const int        b1            = ceil_div(nrows1, rows_per_wg);
    const int        b2            = ceil_div(nrows2, rows_per_wg);
    const int        rows1_padded  = b1 * rows_per_wg;

    const sycl::range<3> block_nums(1, 1, b1 + b2);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder_grouped2<reorder_vec_dot_q_sycl<qtype>>(
                                    vx1, dst1, nrows1, vx2, dst2, nrows2, vy, ncols, rows1_padded, nd_item);
                            });
    });
}

// Wide (128-bit load) multi-column Q4_K reorder MMVQ (MTP verify, ncols_dst 2..8).
// Loads each block's weight quad + scales ONCE and dp4a's it against all
// ncols_dst activation columns -- hoisting the weight load / nibble unpack /
// scale extraction out of the column loop (the scalar path redoes all of that
// per column). Numerically matches mul_mat_vec_q_reorder_ncols.
// --- Interleaved activation staging for the 16-column wide kernels ---
//
// The strided layout makes every column its own gather: a lane's u0/u1/ds for
// column c sit col*stride_col_y_bytes (~5.7 KB) apart, so the column loop pays
// three per-lane a64 addresses per column -- measured at ~55 instructions per
// column for 8 dp4a, with nothing left to hoist at source level.
//
// This kernel permutes the group's ncols_dst columns once into lane-major order:
//
//   quants: [j 0..J)[c 0..8)[col 0..nc)  32 B   = the (j,c) lane's u0 || u1
//   scales: [j 0..J)[g 0..4)[col 0..nc)   8 B   = (ds[j*8+2g], ds[j*8+2g+1])
//
// so the consuming kernel's column loop reads at base + col*32 / base + col*8 --
// small immediates instead of per-column address chains. Same bytes, permuted;
// the scale region starts at ncols*nc, exactly where the strided layout's total
// quant bytes end. Q4_K and Q5_K share this lane map (lb/c/g/half), Q6_K does not.
static void ggml_sycl_mmvq_interleave_pack(const char * vy, char * out, const int ncols, const int nc,
                                           const int stride_col_y_bytes, dpct::queue_ptr stream) {
    const int J     = ncols / QK_K;
    const int items = J * 8 * nc;
    const int wg    = 256;

    stream->parallel_for(sycl::nd_range<1>(ceil_div(items, wg) * wg, wg), [=](sycl::nd_item<1> it) {
        const int t = it.get_global_linear_id();
        if (t >= items) {
            return;
        }
        // one item = one 32-byte slice: slice s of block j of column col
        const int col = (t / 8) % nc;
        const int s   = t % 8;
        const int j   = t / (8 * nc);

        const char * src = vy + (size_t) col * stride_col_y_bytes;

        // quants keep their in-block byte order (the consuming wavefront's 8 lanes
        // cover one contiguous 256-byte block, exactly as in the strided layout --
        // coalescing is untouched); only the COLUMN axis moves, from a ~5.7 KB
        // stride to 256 bytes.
        {
            const sycl::int4 * sq = reinterpret_cast<const sycl::int4 *>(src + (j * 8 + s) * QK8_1);
            sycl::int4 *       dq = reinterpret_cast<sycl::int4 *>(out + ((size_t) (j * nc + col) * 8 + s) * 32);
            dq[0] = sq[0];
            dq[1] = sq[1];
        }

        if (s < 4) {
            const int g = s;
            // One slice per (j,g) carries the two half2 scales -- converted to float
            // HERE, once, because the consumer cannot convert them cheaply: IGC will
            // not convert from a strided half source, so each of the four halves cost
            // an extract mov + a convert mov per column per block in the hot kernel
            // (132 of its 236 movs). As float4 the consumer just loads (d0,s0,d1,s1)
            // at base + col*64 + g*16.
            const sycl::half2 ds0 = *reinterpret_cast<const sycl::half2 *>(src + ncols + (j * 8 + 2 * g + 0) * 4);
            const sycl::half2 ds1 = *reinterpret_cast<const sycl::half2 *>(src + ncols + (j * 8 + 2 * g + 1) * 4);
            const sycl::float2 f0 = ds0.convert<float, sycl::rounding_mode::automatic>();
            const sycl::float2 f1 = ds1.convert<float, sycl::rounding_mode::automatic>();
            *reinterpret_cast<sycl::float4 *>(out + (size_t) ncols * nc + ((size_t) (j * nc + col) * 4 + g) * 16) =
                sycl::float4(f0.x(), f0.y(), f1.x(), f1.y());
        }
    });
}

// scratch bytes for one interleaved group: quants (ncols*nc) + float4 scale pairs
// ((ncols/QK_K)*4 pairs of 16 B per column)
static inline size_t ggml_sycl_mmvq_interleave_bytes(const int ncols, const int nc) {
    return (size_t) ncols * nc + (size_t) (ncols / QK8_1) * 8 * nc;
}
template <int ncols_dst, bool ILV = false, bool EMIT_Q8 = false, bool kExact = false>
static void mul_mat_vec_q4_K_reorder_wide_ncols(const void * __restrict__ vx, const void * __restrict__ vy,
                                                float * __restrict__ dst, const int ncols, const int nrows,
                                                const int stride_col_y_bytes, const int stride_col_dst,
                                                const sycl::nd_item<3> & nd_item, const int ncols_act = ncols_dst,
                                                const float * __restrict__ glu_other = nullptr,
                                                float * __restrict__ glu_dst = nullptr,
                                                const bool glu_anchor_is_up = false,
                                                char * __restrict__ q8_out = nullptr, const int q8_kx = 0) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int half            = c & 1;
    const int uoff            = half ? 4 : 0;

    const uint8_t * base = static_cast<const uint8_t *>(vx);

    // kExact: the host proved ncols_act == ncols_dst, so the column break is dead.
    // A runtime break here blocks the compiler from issuing all column loads together.
    const int nact = kExact ? ncols_dst : (ncols_act < ncols_dst ? ncols_act : ncols_dst);

    float partial[ncols_dst] = { 0.0f };

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const uint8_t *     qs     = base + ibx_off.first;
        const uint16_t *    scales = reinterpret_cast<const uint16_t *>(base + d_off.first);
        const sycl::half2 * dms    = reinterpret_cast<const sycl::half2 *>(base + d_off.second);

        // weight quad + scales/dm: loaded ONCE, reused across every column
        const sycl::int4 vq = *(reinterpret_cast<const sycl::int4 *>(qs) + c);
        uint16_t  aux[2];
        const int j = g;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t *    sc   = reinterpret_cast<const uint8_t *>(aux);
        const uint8_t *    m    = sc + 2;
        const sycl::float2 dm4f = (*dms).convert<float, sycl::rounding_mode::automatic>();

        const int gq8 = blk * (QK_K / QK8_1) + 2 * g;

        // Per-lane load addresses, formed once per block instead of once per column.
        //
        // The lane-varying part of every activation address is (gq8, uoff), which does not
        // depend on the column; only the uniform `col * stride_col_y_bytes` does. Written
        // per column, IGC rebuilt a full per-lane a64 address for each of the three loads,
        // and 64-bit adds issue at half width -- measured over the n=8 -> n=16 delta, that
        // was 11 adds and 13.5 movs per column against 8 dp4a of real work. Hoisting the
        // lane bases leaves one uniform offset per column for the addresser to fold.
        if constexpr (ILV) {
            // Block-major staging (see ggml_sycl_mmvq_interleave_pack): the 8-lane
            // cluster still covers one contiguous 256-byte block per column, exactly
            // as in the strided layout -- coalescing untouched -- but the column axis
            // is now 256 bytes (quants) / 64 bytes (float4 scales, pre-converted by
            // the pack, so no half extraction lands in this loop). The column loop
            // reads at base + col*256 / col*64: immediates, not address chains.
            const char * pq = static_cast<const char *>(vy) +
                              (size_t) blk * nact * 256 + (2 * g) * QK8_1 + half * 16;
            const char * ps = static_cast<const char *>(vy) + (size_t) ncols * nact +
                              (size_t) blk * nact * 64 + g * 16;
#pragma unroll
            for (int col = 0; col < ncols_dst; ++col) {
                if constexpr (!kExact) {
                    if (col >= nact) {
                        break;
                    }
                }
                const sycl::float4 dsw = *reinterpret_cast<const sycl::float4 *>(ps + (size_t) col * 64);
                const sycl::int4   u0  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256);
                const sycl::int4   u1  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256 + QK8_1);

                partial[col] += mul_mat_vec_q4_K_reorder_wide_dot(vq, sc, m, dm4f, half, u0, u1, dsw.x(), dsw.z(), dsw.y(), dsw.w());
            }
        } else {
        const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 0) * QK8_1 + uoff * (int) sizeof(int);
        const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 1) * QK8_1 + uoff * (int) sizeof(int);
        const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols) + gq8;

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            const size_t off = (size_t) col * stride_col_y_bytes;

            const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
            const sycl::half2   ds0  = vyds[0];
            const sycl::half2   ds1  = vyds[1];
            const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
            const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);

            partial[col] += mul_mat_vec_q4_K_reorder_wide_dot(vq, sc, m, dm4f, half, u0, u1, ds0[0], ds1[0], ds0[1], ds1[1]);
        }
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        if (col >= nact) {
            break;
        }
        const float sum = sycl::reduce_over_group(sg, partial[col], std::plus<>());
        if (sg.leader()) {
            if (glu_dst != nullptr) {
                // SWIGLU epilogue (mixed-type gate/up triple): the sibling mat-vec
                // already wrote this column; fold silu(gate)*up into the store and
                // skip the standalone GLU kernel. Both siblings and the GLU output
                // share nrows, so stride_col_dst indexes all three.
                const float other = glu_other[(int64_t) col * stride_col_dst + row];
                const float g     = glu_anchor_is_up ? other : sum;
                const float u     = glu_anchor_is_up ? sum : other;
                glu_dst[(int64_t) col * stride_col_dst + row] = g / (1.0f + sycl::exp(-g)) * u;
            } else {
                dst[(int64_t) col * stride_col_dst + row] = sum;
            }
        }
    }
    if constexpr (EMIT_Q8) {
        mmvq_glu_q8_emit(glu_dst, q8_out, q8_kx, ncols_dst, stride_col_dst, nd_item);
    }
}


// One subgroup per output row is all the parallelism this kernel has, and for a narrow
// projection that is ruinous. The GDN alpha/beta heads are 5120x48: 48 subgroups in 2
// work-groups, each walking its row in 5 SERIAL dependent DRAM round-trips with nothing
// else resident to hide them. Measured 11.58 us to move 138 KB -- 0.23 us of traffic at
// this card's 599 GB/s wall, a 50x latency gap, and 2.09% of decode device time spent
// almost entirely waiting.
//
// So hand each row to SPLIT subgroups that interleave whole block-waves, and reduce their
// partials through SLM. This is the mirror image of the split-K experiment, which was a monotone LOSS -- and the reason it lost says exactly
// when to use it: there nrows was 5120..17408, already far more subgroups than the device
// can hold, so splitting only paid the reduction more often. The launcher engages this
// ONLY when nrows is too small to fill the device; wide shapes keep the kernel above,
// unchanged.
template <int ncols_dst, int SPLIT, bool ILV = false, bool kExact = false>
static void mul_mat_vec_q4_K_reorder_wide_ncols_split(const void * __restrict__ vx, const void * __restrict__ vy,
                                                      float * __restrict__ dst, const int ncols, const int nrows,
                                                      const int stride_col_y_bytes, const int stride_col_dst,
                                                      float * __restrict__ slm,
                                                      const sycl::nd_item<3> & nd_item,
                                                      const int ncols_act = ncols_dst) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  sg_id    = sg.get_group_linear_id();

    const int rows_per_group = sg_range / SPLIT;
    const int row_local      = sg_id / SPLIT;
    const int part           = sg_id % SPLIT;
    const int row            = nd_item.get_group_linear_id() * rows_per_group + row_local;

    // No early return anywhere in this kernel: every subgroup must reach the barrier.
    const bool active = row < nrows && row_local < rows_per_group;

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int half            = c & 1;
    const int uoff            = half ? 4 : 0;

    const uint8_t * base = static_cast<const uint8_t *>(vx);

    // kExact: host proved ncols_act == ncols_dst. A runtime break blocks the column loads.
    const int nact = kExact ? ncols_dst : (ncols_act < ncols_dst ? ncols_act : ncols_dst);

    float partial[ncols_dst] = { 0.0f };

    if (active) {
        // interleave by whole block-waves, so each subgroup keeps the 8-lane/128-byte
        // coalescing of the unsplit kernel exactly
        for (int blk = lb + part * blocks_per_wave; blk < blocks_per_row; blk += SPLIT * blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);

        const uint8_t *     qs     = base + ibx_off.first;
        const uint16_t *    scales = reinterpret_cast<const uint16_t *>(base + d_off.first);
        const sycl::half2 * dms    = reinterpret_cast<const sycl::half2 *>(base + d_off.second);

        // weight quad + scales/dm: loaded ONCE, reused across every column
        const sycl::int4 vq = *(reinterpret_cast<const sycl::int4 *>(qs) + c);
        uint16_t  aux[2];
        const int j = g;
        if (j < 2) {
            aux[0] = scales[j + 0] & 0x3f3f;
            aux[1] = scales[j + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t *    sc   = reinterpret_cast<const uint8_t *>(aux);
        const uint8_t *    m    = sc + 2;
        const sycl::float2 dm4f = (*dms).convert<float, sycl::rounding_mode::automatic>();

        const int gq8 = blk * (QK_K / QK8_1) + 2 * g;

        if constexpr (ILV) {
            // block-major staging, identical to the plain kernel above
            const char * pq = static_cast<const char *>(vy) +
                              (size_t) blk * nact * 256 + (2 * g) * QK8_1 + half * 16;
            const char * ps = static_cast<const char *>(vy) + (size_t) ncols * nact +
                              (size_t) blk * nact * 64 + g * 16;
#pragma unroll
            for (int col = 0; col < ncols_dst; ++col) {
                if constexpr (!kExact) {
                    if (col >= nact) {
                        break;
                    }
                }
                const sycl::float4 dsw = *reinterpret_cast<const sycl::float4 *>(ps + (size_t) col * 64);
                const sycl::int4   u0  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256);
                const sycl::int4   u1  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256 + QK8_1);

                partial[col] += mul_mat_vec_q4_K_reorder_wide_dot(vq, sc, m, dm4f, half, u0, u1, dsw.x(), dsw.z(), dsw.y(), dsw.w());
            }
        } else {
        const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 0) * QK8_1 + uoff * (int) sizeof(int);
        const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 1) * QK8_1 + uoff * (int) sizeof(int);
        const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols) + gq8;

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            const size_t        off  = (size_t) col * stride_col_y_bytes;
            const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
            const sycl::half2   ds0  = vyds[0];
            const sycl::half2   ds1  = vyds[1];
            const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
            const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);

            partial[col] += mul_mat_vec_q4_K_reorder_wide_dot(vq, sc, m, dm4f, half, u0, u1, ds0[0], ds1[0], ds0[1], ds1[1]);
        }
        }
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        if constexpr (!kExact) {
            if (col >= nact) {
                break;
            }
        }
        const float sum = sycl::reduce_over_group(sg, partial[col], std::plus<>());
        if (sg.leader()) {
            slm[sg_id * ncols_dst + col] = sum;
        }
    }

    nd_item.barrier(sycl::access::fence_space::local_space);

    if (part == 0 && active) {
#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            float total = 0.0f;
#pragma unroll
            for (int pt = 0; pt < SPLIT; ++pt) {
                total += slm[(row_local * SPLIT + pt) * ncols_dst + col];
            }
            if (sg.leader()) {
                dst[(int64_t) col * stride_col_dst + row] = total;
            }
        }
    }
}

// Pick the split for a shape. Engages only below `target` subgroups, i.e. only when the
// row count alone cannot fill the device, and never hands out more parts than a row has
// block-waves. The default target is width-aware, from the 3-arm target sweep on the
// B70 (Qwen3.8, gate-q4k file): batch-1 (ncols_dst==1) wanted 16384 -- ffn_down
// (K=17408) runs 532.7 -> 557.0 GB/s at split4 and tg64 gained +0.5% with ±0.00
// spreads -- while ncols_dst>=2 wanted 8192 (npl4 S_TG 89.27 -> 89.96; 16384 regressed
// it to 88.91: the SLM/barrier reduce scales with ncols_dst, so wider columns tolerate
// less split). Short-K rows (20-24 blocks) barely move either way; long-K rows carry
// the win. GGML_SYCL_MMVQ_SPLIT_TARGET=0 disables outright (the A/B control), >0
// overrides both widths; GGML_SYCL_MMVQ_SPLIT=N forces one value for sweeps.
static inline int ggml_sycl_mmvq_split(const int ncols, const int nrows, const int ncols_dst) {
    static const int forced     = ggml_sycl_get_env("GGML_SYCL_MMVQ_SPLIT", 0);
    static const int target_env = ggml_sycl_get_env("GGML_SYCL_MMVQ_SPLIT_TARGET", -1);

    const int target = target_env >= 0 ? target_env : (ncols_dst == 1 ? 16384 : 8192);

    const int waves_per_row = ceil_div(ncols / QK_K, WARP_SIZE / 8);

    int split = forced;
    if (split <= 0) {
        split = 1;
        if (target > 0 && nrows > 0 && nrows < target) {
            const int want = ceil_div(target, nrows);
            split = want >= 8 ? 8 : (want >= 4 ? 4 : (want >= 2 ? 2 : 1));
        }
    }
    while (split > 1 && split > waves_per_row) {
        split /= 2;
    }
    return split;
}

template <int ncols_dst, int SPLIT, bool ILV = false>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_split(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act = ncols_dst) {
    constexpr size_t num_subgroups  = WARP_SIZE;
    constexpr int    rows_per_group = (int) num_subgroups / SPLIT;

    const int block_num_y = ceil_div(nrows, rows_per_group);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (ncols_act >= ncols_dst) {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(num_subgroups * ncols_dst), cgh);
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols_split<ncols_dst, SPLIT, ILV, true>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                     get_pointer(slm), nd_item);
                             });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(num_subgroups * ncols_dst), cgh);
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols_split<ncols_dst, SPLIT, ILV>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                     get_pointer(slm), nd_item, ncols_act);
                             });
        });
    }
}

template <int ncols_dst, bool ILV = false>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act = ncols_dst) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;

    switch (ggml_sycl_mmvq_split(ncols, nrows, ncols_dst)) {
        case 2:
            reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_split<ncols_dst, 2, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        case 4:
            reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_split<ncols_dst, 4, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        case 8:
            reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_split<ncols_dst, 8, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        default:
            break;
    }

    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (ncols_act >= ncols_dst) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols<ncols_dst, ILV, false, true>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item);
                             });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols<ncols_dst, ILV>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item, ncols_act);
                             });
        });
    }
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 16: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<16>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder multi-col MMVQ", ncols_dst);
    }
}

// SWIGLU-epilogue twins for the multi-column (MTP verify) path. There is no
// split variant of the epilogue kernel, so this path always launches the
// unsplit one and the split knob does not apply to it. It used to assert
// split == 1 instead, on the reasoning that gate/up row counts (>= 17408 here)
// sit above every split target so the natural heuristic could only ever
// return 1. True of the heuristic, false of the two env overrides that feed
// it: GGML_SYCL_MMVQ_SPLIT=2 forces a split directly, and any
// GGML_SYCL_MMVQ_SPLIT_TARGET above nrows induces one. Either aborted the
// process here -- and only at ncols_dst > 1, so a tuning sweep would survive
// plain decode and die the moment speculative verify handed it 4 columns,
// which is exactly the shape whose dispatch the knobs exist to tune.
template <int ncols_dst>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi(
        const void * vx, const void * vy, const float * glu_other, float * glu_dst,
        const bool glu_anchor_is_up, const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        char * q8_out, const int q8_kx,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // no split variant of the epilogue: the knob is deliberately ignored here

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        if (q8_out != nullptr) {
            // one q8_1 block (QK8_1 rows) per WG for the emission, any WARP_SIZE
            const int            emit_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * QK8_1);
            const sycl::range<3> emit_nums(1, 1, emit_num_y);
            const sycl::range<3> emit_dims(1, GGML_SYCL_MMV_Y, QK8_1 * WARP_SIZE);
            cgh.parallel_for(sycl::nd_range<3>(emit_nums * emit_dims, emit_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols<ncols_dst, false, true>(
                                     vx, vy, nullptr, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item,
                                     ncols_dst, glu_other, glu_dst, glu_anchor_is_up, q8_out, q8_kx);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_K_reorder_wide_ncols<ncols_dst>(
                                     vx, vy, nullptr, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item,
                                     ncols_dst, glu_other, glu_dst, glu_anchor_is_up);
                             });
        }
    });
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols_glu_epi(
        const void * vx, const void * vy, const float * glu_other, float * glu_dst,
        const bool glu_anchor_is_up, const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        char * q8_out, const int q8_kx,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 2: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<2>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<3>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<4>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<5>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<6>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<7>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_glu_epi<8>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder multi-col MMVQ GLU epilogue", ncols_dst);
    }
}

// Wide (128-bit load) SwiGLU-fused multi-column Q4_K reorder MMVQ (MTP verify).
// Loads each block's up (vx) and gate (vgate) weight quads + scales ONCE and
// dp4a's them against all ncols_dst activation columns, writing silu(gate)*up.
// Matches mul_mat_vec_q_reorder_ncols_glu.
template <int ncols_dst>
static void mul_mat_vec_q4_K_reorder_wide_ncols_glu(const void * __restrict__ vx, const void * __restrict__ vgate,
                                                    const void * __restrict__ vy, float * __restrict__ dst,
                                                    const int ncols, const int nrows, const int stride_col_y_bytes,
                                                    const int stride_col_dst, const sycl::nd_item<3> & nd_item) {
    using q4_k_block = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int half            = c & 1;
    const int uoff            = half ? 4 : 0;

    const uint8_t * base_up   = static_cast<const uint8_t *>(vx);
    const uint8_t * base_gate = static_cast<const uint8_t *>(vgate);

    float partial_up[ncols_dst]   = { 0.0f };
    float partial_gate[ncols_dst] = { 0.0f };

    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx  = (int64_t) row * blocks_per_row + blk;
        const auto ibx_off = q4_k_block::get_block_offset(ibx, nblocks);
        const auto d_off   = q4_k_block::get_d_offset(nrows, ncols, ibx);
        const int  gq8     = blk * (QK_K / QK8_1) + 2 * g;

        // up + gate weight quads + scales/dm: loaded ONCE, reused across every column
        const sycl::int4 vq_u = *(reinterpret_cast<const sycl::int4 *>(base_up + ibx_off.first) + c);
        const sycl::int4 vq_g = *(reinterpret_cast<const sycl::int4 *>(base_gate + ibx_off.first) + c);
        const uint16_t * scu = reinterpret_cast<const uint16_t *>(base_up + d_off.first);
        const uint16_t * scg = reinterpret_cast<const uint16_t *>(base_gate + d_off.first);
        uint16_t  au[2], ag[2];
        const int j = g;
        if (j < 2) {
            au[0] = scu[j + 0] & 0x3f3f;  au[1] = scu[j + 2] & 0x3f3f;
            ag[0] = scg[j + 0] & 0x3f3f;  ag[1] = scg[j + 2] & 0x3f3f;
        } else {
            au[0] = ((scu[j + 2] >> 0) & 0x0f0f) | ((scu[j - 2] & 0xc0c0) >> 2);
            au[1] = ((scu[j + 2] >> 4) & 0x0f0f) | ((scu[j - 0] & 0xc0c0) >> 2);
            ag[0] = ((scg[j + 2] >> 0) & 0x0f0f) | ((scg[j - 2] & 0xc0c0) >> 2);
            ag[1] = ((scg[j + 2] >> 4) & 0x0f0f) | ((scg[j - 0] & 0xc0c0) >> 2);
        }
        const uint8_t *    scu8 = reinterpret_cast<const uint8_t *>(au);
        const uint8_t *    scg8 = reinterpret_cast<const uint8_t *>(ag);
        const sycl::float2 dmu  = (*reinterpret_cast<const sycl::half2 *>(base_up + d_off.second)).convert<float, sycl::rounding_mode::automatic>();
        const sycl::float2 dmg  = (*reinterpret_cast<const sycl::half2 *>(base_gate + d_off.second)).convert<float, sycl::rounding_mode::automatic>();

        // per-lane bases, formed once per block (see the q4_K wide kernel)
        const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 0) * QK8_1 + uoff * (int) sizeof(int);
        const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 1) * QK8_1 + uoff * (int) sizeof(int);
        const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols) + gq8;

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            const size_t        off  = (size_t) col * stride_col_y_bytes;
            const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
            const sycl::half2   ds0  = vyds[0];
            const sycl::half2   ds1  = vyds[1];
            const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
            const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);

            partial_up[col]   += mul_mat_vec_q4_K_reorder_wide_dot(vq_u, scu8, scu8 + 2, dmu, half, u0, u1, ds0[0], ds1[0], ds0[1], ds1[1]);
            partial_gate[col] += mul_mat_vec_q4_K_reorder_wide_dot(vq_g, scg8, scg8 + 2, dmg, half, u0, u1, ds0[0], ds1[0], ds0[1], ds1[1]);
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        const float up_sum   = sycl::reduce_over_group(sg, partial_up[col], std::plus<>());
        const float gate_sum = sycl::reduce_over_group(sg, partial_gate[col], std::plus<>());
        if (sg.leader()) {
            const float silu              = gate_sum / (1.0f + sycl::exp(-gate_sum));
            dst[(int64_t) col * stride_col_dst + row] = silu * up_sum;
        }
    }
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl(const void * vx, const void * vgate, const void * vy,
        float * dst, const int ncols, const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_K_reorder_wide_ncols_glu<ncols_dst>(
                                 vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_k_q8_1_glu_fused_switch_ncols(const void * vx, const void * vgate, const void * vy,
        float * dst, const int ncols, const int nrows, const int ncols_dst, const int stride_col_y_bytes,
        const int stride_col_dst, dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_wide_sycl(vx, vgate, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<2>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<3>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<4>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<5>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<6>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<7>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_glu_fused_ncols_sycl<8>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder glu-fused MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q5_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}

template <int ncols_dst, bool ILV = false, bool EMIT_Q8 = false, bool kExact = false>
static void mul_mat_vec_q5_K_reorder_wide_ncols(const void * __restrict__ vx, const void * __restrict__ vy,
                                                float * __restrict__ dst, const int ncols, const int nrows,
                                                const int stride_col_y_bytes, const int stride_col_dst,
                                                const sycl::nd_item<3> & nd_item, const int ncols_act = ncols_dst,
                                                const float * __restrict__ glu_other = nullptr,
                                                float * __restrict__ glu_dst = nullptr,
                                                const bool glu_anchor_is_up = false,
                                                char * __restrict__ q8_out = nullptr, const int q8_kx = 0);

template <int ncols_dst, int SPLIT, bool ILV = false>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act = ncols_dst);

static void reorder_mul_mat_vec_q5_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    switch (ggml_sycl_mmvq_split(ncols, nrows, 1)) {
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<1, 2>(vx, vy, dst, ncols, nrows, 0, 0, stream); return;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<1, 4>(vx, vy, dst, ncols, nrows, 0, 0, stream); return;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<1, 8>(vx, vy, dst, ncols, nrows, 0, 0, stream); return;
        default: break;
    }

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    // Decode (n=1) ran the scalar generic kernel; the q6_K launcher below measured
    // this same rerouting for q5_K as WORSE (+0.89%) and kept the generic path --
    // but that was against the old scalar-load wide body. The wide kernel now
    // runs on int4 lanes (2 vector weight loads instead of 8 scalar, activation
    // int4s instead of 8 scalar ints), which invalidates that measurement's
    // premise: at one column there is no column loop left to lose on, so it is
    // simply the better loader, exactly the q6_K argument. Both strides are dead
    // at ncols_dst == 1 (col == 0), so passing 0/0 is safe.
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q5_K_reorder_wide_ncols<1>(vx, vy, dst, ncols, nrows, 0, 0, nd_item);
                            });
    });
}

// SWIGLU-epilogue twin of the wide n=1 launch above (mixed-type gate/up triples).
// nrows here is ffn-sized (>= the split target), so the split cases never apply.
static void reorder_mul_mat_vec_q5_k_q8_1_wide_glu_epi_sycl(const void * vx, const void * vy,
                                                            const float * glu_other, float * glu_dst,
                                                            const bool glu_anchor_is_up, const int ncols,
                                                            const int nrows, char * q8_out, const int q8_kx,
                                                            dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        if (q8_out != nullptr) {
            // one q8_1 block (QK8_1 rows) per WG for the emission, any WARP_SIZE
            const int            emit_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * QK8_1);
            const sycl::range<3> emit_nums(1, 1, emit_num_y);
            const sycl::range<3> emit_dims(1, GGML_SYCL_MMV_Y, QK8_1 * WARP_SIZE);
            cgh.parallel_for(sycl::nd_range<3>(emit_nums * emit_dims, emit_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<1, false, true>(
                                     vx, vy, nullptr, ncols, nrows, 0, 0, nd_item,
                                     1, glu_other, glu_dst, glu_anchor_is_up, q8_out, q8_kx);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<1>(vx, vy, nullptr, ncols, nrows, 0, 0, nd_item,
                                                                        1, glu_other, glu_dst, glu_anchor_is_up);
                             });
        }
    });
}

// Wide multi-column Q5_K reorder MMVQ (MTP verify). Same lane->iqs mapping as
// the generic mul_mat_vec_q_reorder_ncols, but the weight load + 5-bit decode
// (vl|vh, scales, mins, dm) is hoisted out of the per-column loop -- the scalar
// path redid all of it per column. Math is identical to
// vec_dot_q5_K_q8_1_impl_vmmq_presum.
template <int ncols_dst, bool ILV, bool EMIT_Q8, bool kExact>
static void mul_mat_vec_q5_K_reorder_wide_ncols(const void * __restrict__ vx, const void * __restrict__ vy,
                                                float * __restrict__ dst, const int ncols, const int nrows,
                                                const int stride_col_y_bytes, const int stride_col_dst,
                                                const sycl::nd_item<3> & nd_item, const int ncols_act,
                                                const float * __restrict__ glu_other,
                                                float * __restrict__ glu_dst,
                                                const bool glu_anchor_is_up,
                                                char * __restrict__ q8_out, const int q8_kx) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q5_K>;
    using block_traits = typename block_type::traits;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    // Same lane geometry as the q4_K wide kernel above: lane c (0..7) owns one
    // contiguous sycl::int4 (16 low-nibble bytes) of a 128-byte block -- scale
    // group g = c/2, byte-half `half` = c&1 -- plus one int4 of the 32-byte qh
    // plane at byte 16*half. That replaces the vdr=4 scalar form's 8 int weight
    // loads with 2 int4 loads and its 8 per-column q8 int loads with 2 int4
    // loads, and the 5-bit decode is still hoisted out of the column loop.
    // The geometry is self-contained (block_traits is used only for ::qk); the
    // trait's vdr_mmvq stays 2 for the batch-1 generic-template path, where the
    // same widening measured -1.2% (a deeper dp4a chain with no second column
    // to overlap it). Block partition matches the vdr=4 form it replaces:
    // WARP_SIZE/8 blocks per wave, lane/8 selects the block.
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int half            = c & 1;
    const int uoff            = half ? 4 : 0;

    const int     blocks_per_row = ncols / block_traits::qk;
    const int64_t nblocks        = (int64_t) nrows * blocks_per_row;

    const uint8_t * vbq = static_cast<const uint8_t *>(vx);

    // kExact: host proved ncols_act == ncols_dst. A runtime break blocks the column loads.
    const int nact = kExact ? ncols_dst : (ncols_act < ncols_dst ? ncols_act : ncols_dst);

    float partial[ncols_dst] = { 0.0f };
    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx    = (int64_t) row * blocks_per_row + blk;
        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        const int  iby       = blk * block_type::block_to_q8_1_ratio();

        const uint8_t *     qs      = vbq + bx_offset.first;
        const uint8_t *     qh_base = vbq + bx_offset.second;
        const uint16_t *    scales  = reinterpret_cast<const uint16_t *>(vbq + d_offset.first);
        const sycl::half2 * dms     = reinterpret_cast<const sycl::half2 *>(vbq + d_offset.second);

        // ---- weight load + 5-bit decode: hoisted once, reused across columns ----
        const sycl::int4 vq  = *(reinterpret_cast<const sycl::int4 *>(qs) + c);
        const sycl::int4 qh4 = *(reinterpret_cast<const sycl::int4 *>(qh_base) + half);

        uint16_t  aux[2];
        const int jsc = g;
        if (jsc < 2) {
            aux[0] = scales[jsc + 0] & 0x3f3f;
            aux[1] = scales[jsc + 2] & 0x3f3f;
        } else {
            aux[0] = ((scales[jsc + 2] >> 0) & 0x0f0f) | ((scales[jsc - 2] & 0xc0c0) >> 2);
            aux[1] = ((scales[jsc + 2] >> 4) & 0x0f0f) | ((scales[jsc - 0] & 0xc0c0) >> 2);
        }
        const uint8_t *    sc   = reinterpret_cast<const uint8_t *>(aux);
        const uint8_t *    m    = sc + 2;
        const sycl::float2 dm5f = (*dms).convert<float, sycl::rounding_mode::automatic>();

        // 5-bit values for the two sub-blocks of group g: low nibbles carry sub
        // 2g, high nibbles sub 2g+1, and qh bit (2g+i) of each byte supplies the
        // fifth bit for position = byte index. qh4 covers exactly this lane's 16
        // positions (bytes 16*half..+15), so vq[p] and qh4[p] are position-matched.
        int v_lo[4], v_hi[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            v_lo[p] = ((vq[p] >> 0) & 0x0F0F0F0F) | (((qh4[p] >> (2 * g + 0)) << 4) & 0x10101010);
            v_hi[p] = ((vq[p] >> 4) & 0x0F0F0F0F) | (((qh4[p] >> (2 * g + 1)) << 4) & 0x10101010);
        }

        const int gq8 = iby + 2 * g;

        // ---- per-column dot (activation-dependent) ----
        if constexpr (ILV) {
            // Block-major staging (see ggml_sycl_mmvq_interleave_pack): block bytes
            // keep their strided-layout order (coalescing untouched); the column axis
            // moves to stride 256 (quants) / 64 (scales).
            const char * pq = static_cast<const char *>(vy) +
                              (size_t) blk * nact * 256 + (2 * g) * QK8_1 + half * 16;
            const char * ps = static_cast<const char *>(vy) + (size_t) ncols * nact +
                              (size_t) blk * nact * 64 + g * 16;
#pragma unroll
            for (int col = 0; col < ncols_dst; ++col) {
                if constexpr (!kExact) {
                    if (col >= nact) {
                        break;
                    }
                }
                const sycl::float4 dsw = *reinterpret_cast<const sycl::float4 *>(ps + (size_t) col * 64);
                const sycl::int4   u0  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256);
                const sycl::int4   u1  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256 + QK8_1);

                int dot0 = 0;
                int dot1 = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    dot0 = dpct::dp4a(v_lo[p], u0[p], dot0);
                    dot1 = dpct::dp4a(v_hi[p], u1[p], dot1);
                }
                const float sumf_d = dsw.x() * (float) (dot0 * sc[0]) + dsw.z() * (float) (dot1 * sc[1]);
                const float sumf_m = (half == 0) ? (dsw.y() * m[0] + dsw.w() * m[1]) : 0.0f;
                partial[col] += dm5f.x() * sumf_d - dm5f.y() * sumf_m;
            }
        } else {
        // per-lane bases, formed once per block (see the q4_K wide kernel)
        const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 0) * QK8_1 + uoff * (int) sizeof(int);
        const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 1) * QK8_1 + uoff * (int) sizeof(int);
        const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols) + gq8;

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            const size_t        off  = (size_t) col * stride_col_y_bytes;
            const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
            const sycl::float2  ds0  = vyds[0].convert<float, sycl::rounding_mode::automatic>();
            const sycl::float2  ds1  = vyds[1].convert<float, sycl::rounding_mode::automatic>();
            const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
            const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);

            int dot0 = 0;
            int dot1 = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                dot0 = dpct::dp4a(v_lo[p], u0[p], dot0);
                dot1 = dpct::dp4a(v_hi[p], u1[p], dot1);
            }
            const float sumf_d = ds0.x() * (float) (dot0 * sc[0]) + ds1.x() * (float) (dot1 * sc[1]);
            const float sumf_m = (half == 0) ? (ds0.y() * m[0] + ds1.y() * m[1]) : 0.0f;
            partial[col] += dm5f.x() * sumf_d - dm5f.y() * sumf_m;
        }
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        if constexpr (!kExact) {
            if (col >= nact) {
                break;
            }
        }
        const float sum = sycl::reduce_over_group(sg, partial[col], std::plus<>());
        if (sg.leader()) {
            if (glu_dst != nullptr) {
                // SWIGLU epilogue (mixed-type gate/up triple): the sibling mat-vec
                // already wrote this column; fold silu(gate)*up into the store and
                // skip the standalone GLU kernel. Both siblings and the GLU output
                // share nrows, so stride_col_dst indexes all three.
                const float other = glu_other[(int64_t) col * stride_col_dst + row];
                const float g     = glu_anchor_is_up ? other : sum;
                const float u     = glu_anchor_is_up ? sum : other;
                glu_dst[(int64_t) col * stride_col_dst + row] = g / (1.0f + sycl::exp(-g)) * u;
            } else {
                dst[(int64_t) col * stride_col_dst + row] = sum;
            }
        }
    }
    if constexpr (EMIT_Q8) {
        // 1-col glu-epi passes stride_col_dst == 0 (dead at col == 0); the emission
        // indexes glu_dst exactly as the store above did.
        mmvq_glu_q8_emit(glu_dst, q8_out, q8_kx, ncols_dst, stride_col_dst, nd_item);
    }
}

// K-split twin of the wide kernel above, structured like the q4_K split pair:
// SPLIT subgroups share one row, interleaved by whole block-waves so each
// subgroup keeps the 8-lane/128-byte coalescing of the unsplit kernel exactly,
// then reduce through SLM. Exists for medium-N shapes (attn_gate 6144, ssm_out
// / ffn_down 5120 rows): row count alone leaves too few in-flight loads to
// hide latency there -- measured 434-461 GB/s against ffn_up's 560 at n=1,
// and rows-per-WG packing (GGML_SYCL_MMV_NSG sweep) moved nothing, so the
// deficit is per-row read streams, which splitting doubles.
template <int ncols_dst, int SPLIT, bool ILV = false, bool kExact = false>
static void mul_mat_vec_q5_K_reorder_wide_ncols_split(const void * __restrict__ vx, const void * __restrict__ vy,
                                                      float * __restrict__ dst, const int ncols, const int nrows,
                                                      const int stride_col_y_bytes, const int stride_col_dst,
                                                      float * __restrict__ slm,
                                                      const sycl::nd_item<3> & nd_item,
                                                      const int ncols_act = ncols_dst) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q5_K>;
    using block_traits = typename block_type::traits;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  sg_id    = sg.get_group_linear_id();

    const int rows_per_group = sg_range / SPLIT;
    const int row_local      = sg_id / SPLIT;
    const int part           = sg_id % SPLIT;
    const int row            = nd_item.get_group_linear_id() * rows_per_group + row_local;

    // No early return anywhere in this kernel: every subgroup must reach the barrier.
    const bool active = row < nrows;

    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;
    const int g               = c >> 1;
    const int half            = c & 1;
    const int uoff            = half ? 4 : 0;

    const int     blocks_per_row = ncols / block_traits::qk;
    const int64_t nblocks        = (int64_t) nrows * blocks_per_row;

    const uint8_t * vbq = static_cast<const uint8_t *>(vx);

    // kExact: host proved ncols_act == ncols_dst. A runtime break blocks the column loads.
    const int nact = kExact ? ncols_dst : (ncols_act < ncols_dst ? ncols_act : ncols_dst);

    float partial[ncols_dst] = { 0.0f };
    if (active) {
        for (int blk = lb + part * blocks_per_wave; blk < blocks_per_row; blk += SPLIT * blocks_per_wave) {
            const int64_t ibx    = (int64_t) row * blocks_per_row + blk;
            const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
            const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
            const int  iby       = blk * block_type::block_to_q8_1_ratio();

            const uint8_t *     qs      = vbq + bx_offset.first;
            const uint8_t *     qh_base = vbq + bx_offset.second;
            const uint16_t *    scales  = reinterpret_cast<const uint16_t *>(vbq + d_offset.first);
            const sycl::half2 * dms     = reinterpret_cast<const sycl::half2 *>(vbq + d_offset.second);

            const sycl::int4 vq  = *(reinterpret_cast<const sycl::int4 *>(qs) + c);
            const sycl::int4 qh4 = *(reinterpret_cast<const sycl::int4 *>(qh_base) + half);

            uint16_t  aux[2];
            const int jsc = g;
            if (jsc < 2) {
                aux[0] = scales[jsc + 0] & 0x3f3f;
                aux[1] = scales[jsc + 2] & 0x3f3f;
            } else {
                aux[0] = ((scales[jsc + 2] >> 0) & 0x0f0f) | ((scales[jsc - 2] & 0xc0c0) >> 2);
                aux[1] = ((scales[jsc + 2] >> 4) & 0x0f0f) | ((scales[jsc - 0] & 0xc0c0) >> 2);
            }
            const uint8_t *    sc   = reinterpret_cast<const uint8_t *>(aux);
            const uint8_t *    m    = sc + 2;
            const sycl::float2 dm5f = (*dms).convert<float, sycl::rounding_mode::automatic>();

            int v_lo[4], v_hi[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                v_lo[p] = ((vq[p] >> 0) & 0x0F0F0F0F) | (((qh4[p] >> (2 * g + 0)) << 4) & 0x10101010);
                v_hi[p] = ((vq[p] >> 4) & 0x0F0F0F0F) | (((qh4[p] >> (2 * g + 1)) << 4) & 0x10101010);
            }

            const int gq8 = iby + 2 * g;

            if constexpr (ILV) {
                // Block-major staging (see ggml_sycl_mmvq_interleave_pack): block bytes
                // keep their strided-layout order, so the wavefront's coalescing is
                // untouched; the column axis moves to stride 256 (quants) / 64 (scales).
                const char * pq = static_cast<const char *>(vy) +
                                  (size_t) blk * nact * 256 + (2 * g) * QK8_1 + half * 16;
                const char * ps = static_cast<const char *>(vy) + (size_t) ncols * nact +
                                  (size_t) blk * nact * 64 + g * 16;
#pragma unroll
                for (int col = 0; col < ncols_dst; ++col) {
                    if constexpr (!kExact) {
                        if (col >= nact) {
                            break;
                        }
                    }
                    const sycl::float4 dsw = *reinterpret_cast<const sycl::float4 *>(ps + (size_t) col * 64);
                    const sycl::int4   u0  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256);
                    const sycl::int4   u1  = *reinterpret_cast<const sycl::int4 *>(pq + (size_t) col * 256 + QK8_1);

                    int dot0 = 0;
                    int dot1 = 0;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        dot0 = dpct::dp4a(v_lo[p], u0[p], dot0);
                        dot1 = dpct::dp4a(v_hi[p], u1[p], dot1);
                    }
                    const float sumf_d = dsw.x() * (float) (dot0 * sc[0]) + dsw.z() * (float) (dot1 * sc[1]);
                    const float sumf_m = (half == 0) ? (dsw.y() * m[0] + dsw.w() * m[1]) : 0.0f;
                    partial[col] += dm5f.x() * sumf_d - dm5f.y() * sumf_m;
                }
            } else {
            // per-lane bases, formed once per block (see the q4_K wide kernel)
            const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 0) * QK8_1 + uoff * (int) sizeof(int);
            const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + (gq8 + 1) * QK8_1 + uoff * (int) sizeof(int);
            const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols) + gq8;

#pragma unroll
            for (int col = 0; col < ncols_dst; ++col) {
                if constexpr (!kExact) {
                    if (col >= nact) {
                        break;
                    }
                }
                const size_t        off  = (size_t) col * stride_col_y_bytes;
                const sycl::half2 * vyds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
                const sycl::float2  ds0  = vyds[0].convert<float, sycl::rounding_mode::automatic>();
                const sycl::float2  ds1  = vyds[1].convert<float, sycl::rounding_mode::automatic>();
                const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
                const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);

                int dot0 = 0;
                int dot1 = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    dot0 = dpct::dp4a(v_lo[p], u0[p], dot0);
                    dot1 = dpct::dp4a(v_hi[p], u1[p], dot1);
                }
                const float sumf_d = ds0.x() * (float) (dot0 * sc[0]) + ds1.x() * (float) (dot1 * sc[1]);
                const float sumf_m = (half == 0) ? (ds0.y() * m[0] + ds1.y() * m[1]) : 0.0f;
                partial[col] += dm5f.x() * sumf_d - dm5f.y() * sumf_m;
            }
            }
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        if constexpr (!kExact) {
            if (col >= nact) {
                break;
            }
        }
        const float sum = sycl::reduce_over_group(sg, partial[col], std::plus<>());
        if (sg.leader()) {
            slm[sg_id * ncols_dst + col] = sum;
        }
    }

    nd_item.barrier(sycl::access::fence_space::local_space);

    if (part == 0 && active) {
#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            float total = 0.0f;
#pragma unroll
            for (int pt = 0; pt < SPLIT; ++pt) {
                total += slm[(row_local * SPLIT + pt) * ncols_dst + col];
            }
            if (sg.leader()) {
                dst[(int64_t) col * stride_col_dst + row] = total;
            }
        }
    }
}

template <int ncols_dst, int SPLIT, bool ILV>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act) {
    constexpr size_t num_subgroups  = WARP_SIZE;
    constexpr int    rows_per_group = (int) num_subgroups / SPLIT;

    const int block_num_y = ceil_div(nrows, rows_per_group);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (ncols_act >= ncols_dst) {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(num_subgroups * ncols_dst), cgh);
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols_split<ncols_dst, SPLIT, ILV, true>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                     get_pointer(slm), nd_item);
                             });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(num_subgroups * ncols_dst), cgh);
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols_split<ncols_dst, SPLIT, ILV>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                     get_pointer(slm), nd_item, ncols_act);
                             });
        });
    }
}

// Wide multi-column Q6_K reorder MMVQ (MTP verify). Hoists the weight load +
// 6-bit decode (vl|vh, int8 scales, d; Q6_K is symmetric, no min) out of the
// per-column loop. Math is identical to vec_dot_q6_K_q8_1_impl_mmvq_scalar.
template <int ncols_dst, bool kExact = false>
static void mul_mat_vec_q6_K_reorder_wide_ncols(const void * __restrict__ vx, const void * __restrict__ vy,
                                                float * __restrict__ dst, const int ncols, const int nrows,
                                                const int nrows_compute,
                                                const int stride_col_y_bytes, const int stride_col_dst,
                                                const sycl::nd_item<3> & nd_item,
                                                const int ncols_act = ncols_dst) {
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q6_K>;

    const auto sg       = nd_item.get_sub_group();
    const int  sg_range = sg.get_group_linear_range();
    const int  row      = nd_item.get_group_linear_id() * sg_range + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }

    // kExact: host proved ncols_act == ncols_dst. A runtime break blocks the column loads.
    const int nact = kExact ? ncols_dst : (ncols_act < ncols_dst ? ncols_act : ncols_dst);

    // Rows at or above the limit are not computed, which is the entire point: their weights
    // are never read, and the weight read is the whole cost of a decode mat-vec. They must
    // still be WRITTEN. dst is graph scratch, so leaving them alone hands the sampler
    // whatever the previous graph left there -- stale logits that can and will win an
    // argmax. -INFINITY is the one value that cannot: it loses every comparison and is
    // exactly zero after a softmax, so an omitted row is unobservable rather than merely
    // unlikely. nrows_compute == nrows disables all of this, and is what every caller that
    // has not opted in passes.
    if (row >= nrows_compute) {
        if (sg.leader()) {
#pragma unroll
            for (int col = 0; col < ncols_dst; ++col) {
                if constexpr (!kExact) {
                    if (col >= nact) {
                        break;
                    }
                }
                dst[(int64_t) col * stride_col_dst + row] = -INFINITY;
            }
        }
        return;
    }

    // 128-bit-load layout mirroring the Q4_K wide kernel: 8 lanes own one Q6_K
    // block -- each lane a 16-byte int4 of ql (4 quant groups iqs=4c..4c+3) -- with
    // WARP_SIZE/8 blocks per sub-group. ql, qh and the activation quads all load as
    // int4 (fewer, wider, coalesced transactions) and the per-block offset math runs
    // 1/4 as often. Numerically identical to the scalar VDR=1 path.
    const int     blocks_per_row  = ncols / QK_K;
    const int64_t nblocks         = (int64_t) nrows * blocks_per_row;
    const int lane            = sg.get_local_linear_id();
    const int blocks_per_wave = WARP_SIZE / 8;
    const int lb              = lane / 8;
    const int c               = lane % 8;

    // per-lane constants (constant across the lane's 4 quant groups iqs=4c..4c+3)
    const int qh_i4_idx = 2 * (c / 4) + (c % 2);
    const int vh_shift  = 2 * (((4 * c) % 16) / 8);
    const int scale_off = 8 * (c / 4) + ((4 * c) % 16) / 4;
    const int bq8       = 4 * (c / 4) + ((4 * c) % 16) / 8;
    const int uoff_i4   = ((4 * c) % 8) / 4;

    const uint8_t * base = static_cast<const uint8_t *>(vx);

    float partial[ncols_dst] = { 0.0f };
    for (int blk = lb; blk < blocks_per_row; blk += blocks_per_wave) {
        const int64_t ibx    = (int64_t) row * blocks_per_row + blk;
        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        const int  iby       = blk * block_type::block_to_q8_1_ratio();

        // ql/qh/scales/d: loaded ONCE per block via 128-bit int4, reused across columns
        const sycl::int4 ql4 = *(reinterpret_cast<const sycl::int4 *>(base + bx_offset.first) + c);
        const sycl::int4 qh4 = *(reinterpret_cast<const sycl::int4 *>(base + bx_offset.second) + qh_i4_idx);
        const int8_t *   scs = reinterpret_cast<const int8_t *>(base + d_offset.first) + scale_off;
        const int8_t     sc0 = scs[0], sc1 = scs[4];
        const float      d   = *reinterpret_cast<const ggml_half *>(base + d_offset.second);

        // 6-bit decode for the 4 quant groups, hoisted out of the column loop
        int vi0[4], vi1[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int vl   = ql4[p];
            const int vh   = qh4[p] >> vh_shift;
            const int vih0 = ((vh >> 0) << 4) & 0x30303030;
            const int vih1 = ((vh >> 4) << 4) & 0x30303030;
            vi0[p] = byte_sub_4(((vl >> 0) & 0x0F0F0F0F) | vih0, 0x20202020);
            vi1[p] = byte_sub_4(((vl >> 4) & 0x0F0F0F0F) | vih1, 0x20202020);
        }

        // per-lane bases, formed once per block (see the q4_K wide kernel)
        const int8_t *      p_u0 = reinterpret_cast<const int8_t *>(vy) + iby * QK8_1 + bq8 * QK8_1 + uoff_i4 * (int) sizeof(sycl::int4);
        const int8_t *      p_u1 = reinterpret_cast<const int8_t *>(vy) + iby * QK8_1 + (bq8 + 2) * QK8_1 + uoff_i4 * (int) sizeof(sycl::int4);
        const sycl::half2 * p_ds = reinterpret_cast<const sycl::half2 *>(static_cast<const char *>(vy) + ncols + iby * sizeof(sycl::half2)) + bq8;

#pragma unroll
        for (int col = 0; col < ncols_dst; ++col) {
            if constexpr (!kExact) {
                if (col >= nact) {
                    break;
                }
            }
            const size_t        off  = (size_t) col * stride_col_y_bytes;
            const sycl::half2 * q8ds = reinterpret_cast<const sycl::half2 *>(reinterpret_cast<const char *>(p_ds) + off);
            const sycl::int4    u0   = *reinterpret_cast<const sycl::int4 *>(p_u0 + off);
            const sycl::int4    u1   = *reinterpret_cast<const sycl::int4 *>(p_u1 + off);
            const float         d80  = (*(q8ds + 0))[0];
            const float         d81  = (*(q8ds + 2))[0];
            // dp4a carries its own accumulator, and sc0/sc1/d80/d81/d are all invariant
            // across p -- so chain the four dp4a's in int32 and apply the scales once,
            // exactly the transformation `mul_mat_vec_q4_K_reorder_wide_dot` already documents for Q4_K and
            // that Q6_K never got. Passing 0 as the accumulator and discarding it cost,
            // per block per column, 8 int multiplies by sc, 8 int->float converts, 12
            // float multiplies and 8 float adds; this pays 2, 2, 3 and 2 for the same 8
            // dp4a. The int sums are exact (|acc| <= 4*4*32*127 = 65024, times |sc| <= 127
            // is 8.3e6, inside both int32 and float's exact-integer range), so the only
            // numerical change is float summation order, and in the direction of fewer
            // roundings.
            int acc0 = 0;
            int acc1 = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc0 = dpct::dp4a(vi0[p], u0[p], acc0);
                acc1 = dpct::dp4a(vi1[p], u1[p], acc1);
            }
            partial[col] += d * (d80 * (float) (acc0 * sc0) + d81 * (float) (acc1 * sc1));
        }
    }

#pragma unroll
    for (int col = 0; col < ncols_dst; ++col) {
        if constexpr (!kExact) {
            if (col >= nact) {
                break;
            }
        }
        const float sum = sycl::reduce_over_group(sg, partial[col], std::plus<>());
        if (sg.leader()) {
            dst[(int64_t) col * stride_col_dst + row] = sum;
        }
    }
}

template <int ncols_dst, bool ILV = false>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act = ncols_dst) {
    GGML_ASSERT(ncols % QK_K == 0);

    switch (ggml_sycl_mmvq_split(ncols, nrows, ncols_dst)) {
        case 2:
            reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<ncols_dst, 2, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        case 4:
            reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<ncols_dst, 4, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        case 8:
            reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_split<ncols_dst, 8, ILV>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream, ncols_act);
            return;
        default:
            break;
    }

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (ncols_act >= ncols_dst) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<ncols_dst, ILV, false, true>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item, ncols_dst);
                             });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<ncols_dst, ILV>(
                                     vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item, ncols_act);
                             });
        });
    }
}

// SWIGLU-epilogue twin, q5_K. Same contract as the q4_K one above: no split
// variant exists, so the split knob does not apply and is ignored rather than
// asserted on.
template <int ncols_dst>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi(
        const void * vx, const void * vy, const float * glu_other, float * glu_dst,
        const bool glu_anchor_is_up, const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        char * q8_out, const int q8_kx,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // no split variant of the epilogue: the knob is deliberately ignored here

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        if (q8_out != nullptr) {
            // one q8_1 block (QK8_1 rows) per WG for the emission, any WARP_SIZE
            const int            emit_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * QK8_1);
            const sycl::range<3> emit_nums(1, 1, emit_num_y);
            const sycl::range<3> emit_dims(1, GGML_SYCL_MMV_Y, QK8_1 * WARP_SIZE);
            cgh.parallel_for(sycl::nd_range<3>(emit_nums * emit_dims, emit_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<ncols_dst, false, true>(
                                     vx, vy, nullptr, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item,
                                     ncols_dst, glu_other, glu_dst, glu_anchor_is_up, q8_out, q8_kx);
                             });
        } else {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q5_K_reorder_wide_ncols<ncols_dst>(
                                     vx, vy, nullptr, ncols, nrows, stride_col_y_bytes, stride_col_dst, nd_item,
                                     ncols_dst, glu_other, glu_dst, glu_anchor_is_up);
                             });
        }
    });
}

static void reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols_glu_epi(
        const void * vx, const void * vy, const float * glu_other, float * glu_dst,
        const bool glu_anchor_is_up, const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        char * q8_out, const int q8_kx,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<2>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 3: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<3>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<4>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 5: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<5>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 6: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<6>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 7: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<7>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_glu_epi<8>(vx, vy, glu_other, glu_dst, glu_anchor_is_up, ncols, nrows, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q5_K reorder multi-col MMVQ GLU epilogue", ncols_dst);
    }
}

static void reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q5_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 16: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<16>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q5_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, const int nrows_compute, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    // Decode (n=1) ran the scalar generic kernel while ncols_dst >= 2 already got the
    // 128-bit wide loader defined above. At one column there is no column loop left for
    // the wide path to lose on, so it is simply the better loader here. Measured on Arc
    // Pro B70, test-backend-ops m=4096 k=14336 n=1, 4 paired interleaved rounds:
    // generic 88.82 us -> wide 85.50 us (-3.74%, per-config spread <0.4%). End-to-end
    // paired against the previous build, 3 rounds: tg64 d0 26.52 -> 26.69 t/s (+0.65%),
    // d65536 15.95 -> 15.99 (+0.27%), 6/6 round-deltas positive. Correctness: 11/11
    // q6_K MUL_MAT cases against the CPU reference.
    // q4_K (+0.39%) and q5_K (+0.89%) were measured the same way and got WORSE, so
    // both kept the generic kernel at the time. q5_K has since moved to its wide
    // kernel (see the launcher above): the +0.89% was measured against the
    // scalar-load wide body, and the int4-lane rebuild flipped it. q4_K's
    // result stands -- its wide kernel already had int4 loads when it lost.
    // ncols_dst == 1 makes both strides dead (col == 0), so passing 0/0 is safe.
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q6_K_reorder_wide_ncols<1>(vx, vy, dst, ncols, nrows, nrows_compute, 0, 0, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int nrows_compute,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream, const int ncols_act = ncols_dst) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (ncols_act >= ncols_dst) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q6_K_reorder_wide_ncols<ncols_dst, true>(
                                     vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, nd_item);
                             });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q6_K_reorder_wide_ncols<ncols_dst>(
                                     vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, nd_item, ncols_act);
                             });
        });
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int nrows_compute, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q6_k_q8_1_sycl(vx, vy, dst, ncols, nrows, nrows_compute, stream); break;
        case 2: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        // 16 halves the weight passes for a 16-column batch. Only the plain reorder
        // switches get it (see mmvq_group_width): the glu-epi and glu-fused twins stay
        // at 8, so their eligibility checks must too.
        case 16: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<16>(vx, vy, dst, ncols, nrows, nrows_compute, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q6_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q6_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q6_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_iq2_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xxs_q8_1<QK_K, QI2_XXS/2, block_iq2_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_xs_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xs_q8_1<QK_K, QI2_XS/2, block_iq2_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_s_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_s_q8_1<QK_K, QI2_S/2, block_iq2_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq3_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_xxs_q8_1<QK_K, QI3_XXS/2, block_iq3_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

// The IQ4_XS mat-vec reads the nibble -> value table from local memory, not the global-const
// kvalues_iq4nl: the array-index lookup compiles to 8 divergent per-lane global byte gathers per
// q-word, which contend with the weight stream on the one pipe this kernel saturates. Probed
// standalone at 17408x5120: global table 213 GB/s, local table 868, no-table ceiling 997,
// sub-group-shuffle table 66 (select_from_group with a dynamic index is emulated on Xe).
static __dpct_inline__ uint8_t * iq4_xs_lut_slm() {
    // block scope: one allocation per work-group, the same for every call in the kernel
    sycl::ext::oneapi::experimental::work_group_static<uint8_t[16]> lut;
    return &lut[0];
}

struct reorder_vec_dot_iq4_xs_slm : reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS> {
    // the barrier must be reached by the whole work-group, so this runs ahead of the kernel's
    // row-bound early return (partial trailing work-groups)
    static __dpct_inline__ void stage(const sycl::nd_item<3> & nd_item) {
        const size_t t = nd_item.get_local_linear_id();
        if (t < 16) {
            iq4_xs_lut_slm()[t] = (uint8_t) kvalues_iq4nl[t];
        }
        nd_item.barrier(sycl::access::fence_space::local_space);
    }

    __dpct_inline__ static weights load(const void * __restrict__ vbq, const std::pair<int64_t, int64_t> ibx_offset,
                                        const std::pair<int64_t, int64_t> d_offset, const int & iqs) {
        const uint8_t *  base   = static_cast<const uint8_t *>(vbq);
        const sycl::int4 q4     = *reinterpret_cast<const sycl::int4 *>(base + ibx_offset.first + sizeof(int) * iqs);
        const uint8_t *  values = iq4_xs_lut_slm();

        weights w;
        get_int_from_table_16((uint32_t) q4.x(), values, w.v[0], w.v[4]);
        get_int_from_table_16((uint32_t) q4.y(), values, w.v[1], w.v[5]);
        get_int_from_table_16((uint32_t) q4.z(), values, w.v[2], w.v[6]);
        get_int_from_table_16((uint32_t) q4.w(), values, w.v[3], w.v[7]);
        w.d = ggml_sycl_reordered::block_q_t<GGML_TYPE_IQ4_XS>::group_scale(base + d_offset.first, iqs / 4);
        return w;
    }

    __dpct_inline__ float operator()(const void * __restrict__ vbq, const std::pair<int64_t, int64_t> ibx_offset,
                                     const std::pair<int64_t, int64_t> d_offset, const int8_t * q8_1_quant_ptr,
                                     const sycl::half2 * q8_1_ds, const int & iqs) {
        return dot(load(vbq, ibx_offset, d_offset, iqs), q8_1_quant_ptr, q8_1_ds, iqs);
    }
};

template <ggml_type type>
using reorder_iq_vec_dot =
    std::conditional_t<type == GGML_TYPE_IQ4_XS, reorder_vec_dot_iq4_xs_slm, reorder_vec_dot_q_sycl<type>>;

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                             const int nrows, dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ2_S);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             if constexpr (type == GGML_TYPE_IQ4_XS) {
                                 reorder_vec_dot_iq4_xs_slm::stage(nd_item);
                             }
                             mul_mat_vec_q_reorder<reorder_iq_vec_dot<type>>(
                                 vx, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

template <ggml_type type, int ncols_dst>
static void reorder_mul_mat_vec_iq_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ2_S);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             if constexpr (type == GGML_TYPE_IQ4_XS) {
                                 reorder_vec_dot_iq4_xs_slm::stage(nd_item);
                             }
                             mul_mat_vec_q_reorder_ncols<reorder_iq_vec_dot<type>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_iq_q8_1_sycl<type>(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default:
            // A group's cost is dominated by reading the weight once, so a wide batch must not
            // be split into ceil(n/8) groups: each group re-reads the whole weight. The 10-column
            // MTP verify batch was two groups of five and two weight passes; at these widths it
            // is one launch and one pass. The widths are instantiated exactly (9..16) because
            // this kernel has no runtime act count -- the partial-wide path picks the
            // instantiation that matches the remainder, so the column loop stays unrolled.
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                switch (ncols_dst) {
                    case 9: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 9>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 10: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 10>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 11: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 11>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 12: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 12>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 13: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 13>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 14: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 14>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 15: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 15>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    case 16: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 16>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                    default: break;
                }
            }
            GGML_ABORT("unsupported ncols_dst=%d for reordered IQ multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq3_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_s_q8_1<QK_K, QI3_S/2, block_iq3_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq3_s_q8_1_sycl_ncols(const void *    vx,
                                              const void *    vy,
                                              float *         dst,
                                              const int       ncols,
                                              const int       nrows,
                                              const int       stride_col_y,
                                              const int       stride_col_dst,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_ncols<QK_K, QI3_S / 2, block_iq3_s, 1, vec_dot_iq3_s_q8_1_moe, ncols_dst>(
                                 vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                         });
    });
}

static void mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(const void *    vx,
                                                     const void *    vy,
                                                     float *         dst,
                                                     const int       ncols,
                                                     const int       nrows,
                                                     const int       ncols_dst,
                                                     const int       stride_col_y,
                                                     const int       stride_col_dst,
                                                     dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1:
            mul_mat_vec_iq3_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);
            break;
        case 2:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 3:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 4:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 5:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 6:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 7:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 8:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported ncols_dst=%d for IQ3_S multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq1_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_s_q8_1<QK_K, QI1_S, block_iq1_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq1_m_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_m_q8_1<QK_K, QI1_S, block_iq1_m, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_nl_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_NL == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_nl_q8_1<QK4_NL, QI4_NL, block_iq4_nl, 2>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_xs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_xs_q8_1<QK_K, QI4_XS/4, block_iq4_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq4_xs_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_ncols<QK_K, QI4_XS/4, block_iq4_xs,
                                        1,
                                        vec_dot_iq4_xs_q8_1,
                                        ncols_dst>(
                        vx, vy, dst, ncols, nrows,
                        stride_col_y, stride_col_dst, item_ct1);
                });
    });
}

static void mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_iq4_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ4_XS multi-col MMVQ", ncols_dst);
    }
}

// Dedicated reordered IQ3_S mat-vec, same lane-per-32-elements shape as the reordered IQ4_NL mat-vec:
// one 32-element plane per lane per iteration -- one aligned 8 B qs load, one qh byte,
// one 4 B signs word, one scales nibble, and one q8_1 block on the activation side. The
// point of the twin is the loop nest, not the block shape: the weight-side load + unpack
// runs ONCE per plane and every ncols_dst column then reuses it, so the weight tensor is
// read once per mat-vec call instead of once per activation column.
//
// IQ3_S is 3.4375 bpw (110 B per 256 elements), NOT the 4.5 bpw of its IQ4_NL twin, so
// none of IQ4_NL's block constants carry over. A block_iq3_s is 256 elements split into 8
// planes of 32; the plane is the unit a lane owns, and 32 elements is exactly what an
// IQ4_NL lane owns, so the lane -> 32-element-block mapping is unchanged from the twin.
// What differs is only where those 32 elements' bytes live: IQ4_NL has them in one
// contiguous 16 B run, IQ3_S has them spread over four field planes.
//
// SoA plane bases: ggml_sycl_layout<block_iq3_s> (layout.hpp), written by reorder_qw_iq3_s in
// ggml-sycl.cpp as [qs][qh][signs][d, scales] over nb superblocks with no per-block padding (110
// is not a multiple of 64, and padding would overflow ggml_nbytes in an in-place repack). With
// n = nb superblocks in the tensor, i = this lane's superblock index = row*bpr + u/8, p = this
// lane's plane in 0..7, the reader expects, for the 32 elements of plane p (elements [32p, 32p+32) of block i):
//   qs     base     0   width 64   p: 64*i       + 8*p        8 B, byte copy of x[i].qs[8p..8p+7]
//   qh     base    64n  width  8   p: 64n  + 8*i + p           1 B, x[i].qh[p]
//   signs  base    72n  width 32   p: 72n + 32*i + 4*p         4 B, x[i].signs[4p..4p+3]
//   meta   base   104n  width  6       104n + 6*i             ggml_half d, then scales[4]; the
//                                                                  scales byte of plane p is
//                                                                  meta[2 + (p>>1)], shifted by 4*(p&1)
//   end    110n == nb * sizeof(block_iq3_s), so the repack is size-preserving by construction
//
// The per-plane byte map above is the one dequantize_row_iq3_s (ggml/src/ggml-quants.c,
// upstream, untouched by the patch series) defines, and three of its properties are not
// byte copies and must not be "simplified" into copies here:
//   * scales is a NIBBLE plane, read as (scales[p>>1] >> (4*(p&1))) & 0xf -- 4*(p&1) is a
//     BIT SHIFT, not a nibble index; the nibble taken is the low one for even p and the
//     high one for odd p. Upstream packs two planes per byte (ib32 and ib32+1 share
//     scales[ib32/2]), so a byte copy of the plane is wrong. The meta record of block i sits
//     at 104n + 6i, which is only 2 B aligned, so d is a plain scalar ggml_half load and the
//     scales are read as single bytes, never a wider vector load -- a misaligned vector load
//     here is a silent corruption, same class as the ggml_sycl_memcpy_1 note.
//   * signs is indexed by il within the plane, not by p alone -- signs[4*p + il], il
//     0..3. Indexing by p alone silently reuses plane 0's signs for all eight planes.
//   * qh cannot be folded into qs, and its shift differs between the two grid indices:
//     grid1 uses qh << (8 - 2*il), grid2 uses qh << (7 - 2*il).
//
// Per-plane tile granularity, stated because it is NOT uniform. Modulo 64 the four plane
// bases are qs 0, qh 0, signs 8n, meta 40n, so for a general nb only the qs and qh planes
// have a 64 B-aligned base. A lane's 8 B qs load is what actually buys a whole line here --
// 8 consecutive lanes cover one superblock's 64 B of qs exactly.
template <int ncols_dst>
static void mul_mat_vec_iq3_s_reorder_flat(const void * __restrict__ vx, const void * __restrict__ vy,
                                           float * __restrict__ dst, const int ncols, const int nrows,
                                           const int stride_col_y_bytes, const int stride_col_dst,
                                           const sycl::nd_item<3> & nd_item) {
    const auto sg  = nd_item.get_sub_group();
    const int  row = nd_item.get_group(2) * sg.get_group_linear_range() + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }
    const int lane = sg.get_local_linear_id();
    const int     bpr   = ncols / QK_K;                     // 256-element superblocks per row
    const int64_t nb    = (int64_t) nrows * bpr;            // superblocks in the whole tensor
    const int     units = bpr * (QK_K / 32);                // 32-element planes per row

    // SoA plane bases -- see the table above; these four pointers are the whole contract.
    const uint8_t * qs_ptr    = static_cast<const uint8_t *>(vx);
    const uint8_t * qh_ptr    = qs_ptr + (size_t) nb * 64;
    const uint8_t * signs_ptr = qh_ptr + (size_t) nb * 8;
    const uint8_t * meta_ptr  = signs_ptr + (size_t) nb * 32;

    float acc[ncols_dst] = {};

    // u is the row-local 32-element plane index, so a lane's activation window is
    // [32u, 32u+32) and u is also its q8_1 block index (QK8_1 == 32).
    for (int u = lane; u < units; u += WARP_SIZE) {
        const int64_t i = (int64_t) row * bpr + u / (QK_K / 32);
        const int p = u % (QK_K / 32);

        const sycl::vec<uint8_t, 8> qs = vec_aligned_load<uint8_t, 8>(qs_ptr + (size_t) i * 64 + 8 * p);
        const uint8_t qh = qh_ptr[(size_t) i * 8 + p];
        const uint32_t sgn = *reinterpret_cast<const uint32_t *>(signs_ptr + (size_t) i * 32 + 4 * p);
        const uint8_t * meta = meta_ptr + (size_t) i * (sizeof(ggml_half) + IQ3S_N_SCALE);
        const uint8_t   sc   = (meta[sizeof(ggml_half) + (p >> 1)] >> (4 * (p & 1))) & 0xf;
        const float     d    = (float) *reinterpret_cast<const ggml_half *>(meta) * (1 + 2 * sc);

        const int col0 = u * QK8_1;

        // one q8_1 block and its ds per column, hoisted out of the l loop
        float ds[ncols_dst];
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const char * ycol = (const char *) vy + (size_t) c * stride_col_y_bytes;
            ds[c] = (float) (*(const sycl::half2 *) (ycol + ncols + (col0 / QK8_1) * sizeof(sycl::half2)))[0];
        }

        int sumi[ncols_dst] = {};

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            // grid lookup and sign application, once per plane -- the part every column reuses
            const uint32_t grid1  = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t grid2  = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            const uint32_t sgn_l  = sgn >> (8 * l);
            const uint32_t signs0 = iq_sign_mask(sgn_l);
            const uint32_t signs1 = iq_sign_mask(sgn_l >> 4);
            const int      grid_l = (grid1 ^ signs0) + (signs0 & 0x01010101u);
            const int      grid_h = (grid2 ^ signs1) + (signs1 & 0x01010101u);

#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                const char * ycol = (const char *) vy + (size_t) c * stride_col_y_bytes;
                const int *  q8   = (const int *) (ycol + col0);
                sumi[c] = dpct::dp4a(grid_l, q8[2 * l + 0], sumi[c]);
                sumi[c] = dpct::dp4a(grid_h, q8[2 * l + 1], sumi[c]);
            }
        }

        // (d * (1 + 2*scales nibble)) * ds * sumi -- identical operand order to
        // vec_dot_iq3_s_q8_1, so per-term products and per-lane accumulation are
        // bit-identical; the cross-lane sum is not (see the header's numerics note).
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            acc[c] += d * ds[c] * sumi[c];
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float sum = sycl::reduce_over_group(sg, acc[c], std::plus<>());
        if (sg.leader()) {
            dst[(int64_t) c * stride_col_dst + row] = sum;
        }
    }
}

static void mul_mat_vec_iq3_s_q8_1_sycl_reorder(const void * vx, const void * vy, float * dst, const int ncols,
                                                const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, 1, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_iq3_s_reorder_flat<1>(vx, vy, dst, ncols, nrows, 0, 0, nd_item);
                         });
    });
}

template <int ncols_dst>
static void mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, 1, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_iq3_s_reorder_flat<ncols_dst>(vx, vy, dst, ncols, nrows,
                                                                        stride_col_y_bytes, stride_col_dst, nd_item);
                         });
    });
}

// ncols_dst is deliberately capped at 8 and aborts above it, same as the IQ4_NL twin (and
// every other reorder switch in this file). Production decode is ncols_dst == 5, which is
// inside the range; the abort guards an unsupported wide batch, it is not the path
// production takes.
static void mul_mat_vec_iq3_s_q8_1_sycl_reorder_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_iq3_s_q8_1_sycl_reorder(vx, vy, dst, ncols, nrows, stream); break;
        case 2: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq3_s_q8_1_sycl_reorder_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ3_S reorder multi-col MMVQ", ncols_dst);
    }
}

// Translate a graph-level row limit into this device's slice of the output.
//
// The limit counts global output rows. Under a tensor split this device owns global rows
// [row_low, row_high), so a limit falling inside another device's slice must clamp to "all
// of mine" or "none of mine" rather than being applied verbatim -- applying a global index
// to a local buffer is how a split turns a speed hint into wrong logits. With no split
// (row_low == 0) this is just min(limit, row_diff).
//
// Returning row_diff means "no limit", which is what an unset op param produces, and is
// therefore what every op that has not opted in gets.
static int sycl_mul_mat_row_limit(const ggml_tensor * dst, int64_t row_low, int64_t row_diff) {
    const int32_t limit = ggml_mul_mat_get_row_limit(dst);
    if (limit <= 0) {
        return (int) row_diff;
    }
    const int64_t local = limit - row_low;
    return (int) std::min<int64_t>(std::max<int64_t>(local, (int64_t) 0), row_diff);
}

// q8_1 mirror emission for a glu-epi anchor: ask the rendezvous whether the GLU
// output's consumer will quantize it, and accept only when the anchor's WG geometry
// can emit -- full QK8_1-row workgroups (the wide kernels map one row per subgroup,
// WARP_SIZE per WG, so nrows % QK8_1 == 0 makes the row guard dead and every
// work-item reaches the emission barrier). Ordering matters: the rendezvous call
// REGISTERS the store, so every non-null return must be followed by an emitting
// launch -- geometry is checked first, and the kx/nrows identity (guaranteed by the
// fusion pattern: glu->ne[0] == anchor rows) is asserted rather than declined.
static char * mmvq_glu_epi_q8_target(ggml_backend_sycl_context & ctx, const char * src1_ddq,
                                     const int nrows, int * q8_kx) {
    *q8_kx = 0;
    if (nrows % QK8_1 != 0) {
        return nullptr;
    }
    // Decline if this kernel's own src1 lies in src1_q8_ext_buf: writing ext would race
    // with our reads, and growing ext would free the buffer before launch.
    if (ctx.src1_q8_ext_buf != nullptr && ctx.src1_q8_ext_cap > 0) {
        const uintptr_t p   = (uintptr_t) src1_ddq;
        const uintptr_t beg = (uintptr_t) ctx.src1_q8_ext_buf;
        if (p >= beg && p - beg < ctx.src1_q8_ext_cap) {
            return nullptr;
        }
    }
    int    kx = 0;
    char * p  = ggml_sycl_q8_emit_for_next_matvec(ctx, ctx.mmvq_glu_epi_out, &kx, /*self_reading=*/true);
    if (p == nullptr) {
        return nullptr;
    }
    GGML_ASSERT(kx == nrows);
    *q8_kx = kx;
    return p;
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// the lane the XMX mat-vec recomputes, from the DPAS self-test; matches no EU when nothing needs it
static ggml_sycl_esimd::xmx_repair ggml_sycl_xmx_repair_of(int device) {
    const ggml_sycl_dpas_health & h = ggml_sycl_dpas_get_health(device);
    ggml_sycl_esimd::xmx_repair   rp;
    int                           lane;
    if (ggml_sycl_dpas_lane_repair(h, rp.eu, lane) && lane >= 0) {
        rp.eu_mask = ggml_sycl_dpas_eu_mask(h.layout);
        rp.bad     = lane;
    }
    return rp;
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

bool ggml_sycl_xmx_usable(int device) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    uint32_t eu;
    int      lane;
    return ggml_sycl_dpas_lane_repair(ggml_sycl_dpas_get_health(device), eu, lane);
#else
    GGML_UNUSED(device);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// vgate is the gate weight of the fused gate and up kernel, nullptr for a plain mat-vec
template <template <bool> class Traits>
static void ggml_sycl_mul_mat_vec_q_xmx_run(bool                                short_rows,
                                            const void *                        vx,
                                            const void *                        vgate,
                                            const char *                        vy,
                                            float *                             dst,
                                            int                                 ne00,
                                            int64_t                             nrows,
                                            int64_t                             ncols_dst,
                                            int                                 stride_y_bytes,
                                            int                                 ldd,
                                            int                                 glu_op,
                                            const ggml_sycl_esimd::xmx_repair & rp,
                                            dpct::queue_ptr                     stream) {
    namespace esimd = ggml_sycl_esimd;
    if (vgate) {
        if (short_rows) {
            esimd::xmx_mul_mat_ncols<Traits<true>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                         ldd, glu_op, rp, stream);
        } else {
            esimd::xmx_mul_mat_ncols<Traits<false>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                          ldd, glu_op, rp, stream);
        }
    } else if (short_rows) {
        esimd::xmx_mul_mat_ncols<Traits<true>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0, rp,
                                               stream);
    } else {
        esimd::xmx_mul_mat_ncols<Traits<false>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                                rp, stream);
    }
}

static bool ggml_sycl_mul_mat_vec_q_xmx_type(ggml_type                           type,
                                             bool                                short_rows,
                                             const void *                        vx,
                                             const void *                        vgate,
                                             const char *                        vy,
                                             float *                             dst,
                                             int                                 ne00,
                                             int64_t                             nrows,
                                             int64_t                             ncols_dst,
                                             int                                 stride_y_bytes,
                                             int                                 ldd,
                                             int                                 glu_op,
                                             const ggml_sycl_esimd::xmx_repair & rp,
                                             dpct::queue_ptr                     stream) {
#    define XMX_RUN(TRAITS)                                                                                           \
        ggml_sycl_mul_mat_vec_q_xmx_run<ggml_sycl_esimd::TRAITS>(short_rows, vx, vgate, vy, dst, ne00, nrows,         \
                                                                 ncols_dst, stride_y_bytes, ldd, glu_op, rp, stream); \
        return true
    switch (type) {
        case GGML_TYPE_Q2_K:
            XMX_RUN(xmx_traits_q2_k);
        case GGML_TYPE_Q3_K:
            XMX_RUN(xmx_traits_q3_k);
        case GGML_TYPE_Q4_K:
            XMX_RUN(xmx_traits_q4_k);
        case GGML_TYPE_Q5_K:
            XMX_RUN(xmx_traits_q5_k);
        case GGML_TYPE_Q6_K:
            XMX_RUN(xmx_traits_q6_k);
        case GGML_TYPE_Q8_0:
            XMX_RUN(xmx_traits_q8_0);
        case GGML_TYPE_IQ4_XS:
            XMX_RUN(xmx_traits_iq4_xs);
        default:
            return false;
    }
#    undef XMX_RUN
}

// multi-column XMX path for reordered weights. a row limit is a q6_K shortlist this kernel does not implement,
// and a fused dispatch (pair, GLU epilogue, DSA) writes more than this node's dst, which is all the XMX kernel writes.
static bool ggml_sycl_mul_mat_vec_q_xmx(const ggml_backend_sycl_context & ctx,
                                        const ggml_tensor *               src0,
                                        const ggml_tensor *               dst,
                                        const char *                      src0_dd_i,
                                        const char *                      src1_ddq_i,
                                        float *                           dst_dd_i,
                                        int64_t                           row_diff,
                                        int64_t                           nrows_dst,
                                        int64_t                           src1_ncols,
                                        int64_t                           src1_padded_col_size,
                                        dpct::queue_ptr                   stream) {
    const int device = ctx.device;
    if (ctx.mmvq_glu_epi_out != nullptr || ctx.mmvq_pair_other != nullptr || ctx.mmvq_dsa_out != nullptr) {
        return false;
    }
    if (ggml_mul_mat_get_row_limit(dst) > 0 || !ggml_sycl_xmx_enabled(device) ||
        !ggml_sycl_xmx_supports_type(src0->type) || !ggml_sycl_tensor_is_reordered(src0)) {
        return false;
    }
    if (src1_ncols < ggml_sycl_xmx_min_cols(src0->type) || src1_ncols > g_ggml_sycl_xmx_max_cols) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ldd  = (int) nrows_dst;
    if (!ggml_sycl_esimd::xmx_supported(src0_dd_i, ne00)) {
        return false;
    }

    // rows under 64 bytes use the variant without 2D block loads, it is not built for the widest tile
    const bool short_rows = ne00 < 4 * QK_K;
    if (short_rows && src1_ncols > 8) {
        return false;
    }

    const int stride_y_bytes = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;
    // the 2D block loads of the activations need a 64 byte aligned base and a pitch of 16 bytes
    if ((uintptr_t) src1_ddq_i % 64 != 0 || stride_y_bytes % 16 != 0) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0->type, short_rows, src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, ne00,
                                            row_diff, src1_ncols, stride_y_bytes, ldd, 0,
                                            ggml_sycl_xmx_repair_of(device), stream);
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

bool ggml_sycl_mul_mat_vec_q_glu_xmx(int              device,
                                     enum ggml_type   src0_type,
                                     enum ggml_glu_op glu_op,
                                     const void *     vx,
                                     const void *     vgate,
                                     const void *     vy,
                                     float *          dst,
                                     int              ncols,
                                     int              nrows,
                                     int              ncols_dst,
                                     int              stride_col_y_bytes,
                                     int              stride_col_dst,
                                     dpct::queue_ptr  stream) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0_type)) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols_dst < ggml_sycl_xmx_min_cols(src0_type) || ncols_dst > g_ggml_sycl_xmx_glu_max_cols) {
        return false;
    }
    if (!ggml_sycl_esimd::xmx_supported(vx, ncols) || !ggml_sycl_esimd::xmx_supported(vgate, ncols) ||
        (uintptr_t) vy % 64 != 0 || stride_col_y_bytes % 16 != 0) {
        return false;
    }
    const bool short_rows = ncols < 4 * QK_K;
    if (short_rows && ncols_dst > 8) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0_type, short_rows, vx, vgate, (const char *) vy, dst, ncols, nrows,
                                            ncols_dst, stride_col_y_bytes, stride_col_dst, (int) glu_op,
                                            ggml_sycl_xmx_repair_of(device), stream);
#else
    GGML_UNUSED_VARS(device, src0_type, glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                     stride_col_dst, stream);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

// one launch of at most MMVQ_MAX_BATCH_SIZE columns, or of ggml_sycl_mmvq_type_max_group_cols for a reordered wide type;
// ggml_sycl_op_mul_mat_vec_q tries XMX and splits wider batches
static void mul_mat_vec_q_col_group(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low,
                                const int64_t row_high, const int64_t nrows_dst, const int64_t src1_ncols,
                                const int64_t src1_padded_col_size, const dpct::queue_ptr & stream) {
    const int64_t ne00     = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    const bool reordered = ggml_sycl_tensor_is_reordered(dst->src[0]);

    for (int i = 0; i < src1_ncols; i++) {
        const size_t src1_ddq_i_offset = i * src1_padded_col_size * q8_1_ts / q8_1_bs;
        const char * src1_ddq_i_bs     = src1_ddq_i + src1_ddq_i_offset;
        float *      dst_dd_i_bs       = dst_dd_i + i * nrows_dst;
        // a reordered iq2 weight (MoE experts): true when it did every column at once
        auto reorder_iq = [&](auto tc) {
            constexpr ggml_type type = decltype(tc)::value;
            if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<type>(src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                                                                     src1_ncols, stride_col_y_bytes, (int) nrows_dst, stream);
                return true;
            }
            reorder_mul_mat_vec_iq_q8_1_sycl<type>(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
            return false;
        };
        switch (src0->type) {
            case GGML_TYPE_Q4_0:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl\n");
                    mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q4_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q8_0:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl\n");
                    mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q1_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl\n");
                    mul_mat_vec_q1_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl\n");
                    mul_mat_vec_q2_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_K:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q2_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl\n");
                    mul_mat_vec_q2_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q3_K:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q3_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl\n");
                    mul_mat_vec_q3_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_K:
                if (reordered) {
                    // 16 exists only on the plain switch below; the glu-epi twin stops at
                    // MMVQ_MAX_BATCH_SIZE, so a group wider than that must never reach it.
                    const int wide_ok_q4 = ctx.mmvq_glu_epi_out == nullptr
                                               ? ggml_sycl_mmvq_wide_batch_size() : MMVQ_MAX_BATCH_SIZE;
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= wide_ok_q4) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        if (ctx.mmvq_glu_epi_out != nullptr) {
                            int    q8_kx  = 0;
                            char * q8_out = mmvq_glu_epi_q8_target(ctx, src1_ddq_i, row_diff, &q8_kx);
                            GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols_glu_epi ncols=%d\n", (int)src1_ncols);
                            reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols_glu_epi(
                                src0_dd_i, src1_ddq_i,
                                (const float *) ctx.mmvq_glu_epi_other->data,
                                (float *) ctx.mmvq_glu_epi_out->data,
                                ctx.mmvq_glu_epi_anchor_is_up, ne00, row_diff,
                                src1_ncols, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream);
                            return;
                        }
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else if (ctx.mmvq_pair_other != nullptr && ctx.mmvq_dsa_out != nullptr &&
                               src1_ncols == 1) {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_pair_dsa_wide_sycl\n");
                        const ggml_tensor * w2    = ctx.mmvq_pair_other->src[0];
                        const float *       bias  = (const float *) ctx.mmvq_dsa_bias->data;
                        const float *       scl   = (const float *) ctx.mmvq_dsa_scale->data;
                        float *             o_dsa = (float *) ctx.mmvq_dsa_out->data + i * dst->ne[0];
                        // the raw half lands in whichever of the two is NOT the decay chain
                        float * o_raw = ctx.mmvq_pair_anchor_is_dsa
                                            ? (float *) ctx.mmvq_pair_other->data + i * dst->ne[0]
                                            : dst_dd_i_bs;
                        reorder_mul_mat_vec_q4_k_q8_1_pair_dsa_wide_sycl(src0_dd_i, (const char *) w2->data,
                                                                         src1_ddq_i_bs, o_raw, bias, scl, o_dsa, ne00,
                                                                         row_diff, ctx.mmvq_pair_anchor_is_dsa, stream);
                    } else if (ctx.mmvq_pair_other != nullptr && src1_ncols == 1) {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q_grouped2_sycl q4_K (plain pair)\n");
                        // two independent mat-vecs over this activation, one dispatch; the
                        // paired node never dispatches (skipped in the graph loop). Unequal
                        // row counts, so this cannot take the equal-shape pair kernel above.
                        const ggml_tensor * o = ctx.mmvq_pair_other;
                        reorder_mul_mat_vec_q_grouped2_sycl<GGML_TYPE_Q4_K>(
                            src0_dd_i, dst_dd_i_bs, row_diff,
                            o->src[0]->data, (float *) o->data, (int) o->ne[0],
                            src1_ddq_i_bs, ne00, stream);
                    } else if (ctx.mmvq_glu_epi_out != nullptr && src1_ncols == 1) {
                        int    q8_kx  = 0;
                        char * q8_out = mmvq_glu_epi_q8_target(ctx, src1_ddq_i_bs, row_diff, &q8_kx);
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_wide_glu_epi_sycl\n");
                        // second mat-vec of a mixed-type (gate, up, SWIGLU) triple: read the
                        // sibling's row, write silu(gate)*up into the GLU output directly,
                        // and emit its q8_1 mirror so the next mat-vec skips its quantize
                        reorder_mul_mat_vec_q4_k_q8_1_wide_glu_epi_sycl(
                            src0_dd_i, src1_ddq_i_bs,
                            (const float *) ctx.mmvq_glu_epi_other->data,
                            (float *) ctx.mmvq_glu_epi_out->data,
                            ctx.mmvq_glu_epi_anchor_is_up, ne00, row_diff, q8_out, q8_kx, stream);
                    } else if (ctx.mmvq_dsa_out != nullptr && src1_ncols == 1) {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_dsa_wide_sycl\n");
                        // dst is the mat-vec (correct reorder detection); the fused kernel
                        // folds +bias, softplus and *scale and writes the chain's output
                        float * dsa_out = (float *) ctx.mmvq_dsa_out->data + i * dst->ne[0];
                        reorder_mul_mat_vec_q4_k_q8_1_dsa_wide_sycl(
                            src0_dd_i, src1_ddq_i_bs, (const float *) ctx.mmvq_dsa_bias->data,
                            (const float *) ctx.mmvq_dsa_scale->data, dsa_out, ne00, row_diff, stream);
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_k_q8_1_wide_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl\n");
                    mul_mat_vec_q4_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_K:
                if (reordered) {
                    // 16 exists only on the plain switch; the glu-epi twin stops at 8.
                    const int wide_ok_q5 = ctx.mmvq_glu_epi_out == nullptr
                                               ? ggml_sycl_mmvq_wide_batch_size() : MMVQ_MAX_BATCH_SIZE;
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= wide_ok_q5) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        if (ctx.mmvq_glu_epi_out != nullptr) {
                            int    q8_kx  = 0;
                            char * q8_out = mmvq_glu_epi_q8_target(ctx, src1_ddq_i, row_diff, &q8_kx);
                            GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols_glu_epi ncols=%d\n", (int)src1_ncols);
                            reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols_glu_epi(
                                src0_dd_i, src1_ddq_i,
                                (const float *) ctx.mmvq_glu_epi_other->data,
                                (float *) ctx.mmvq_glu_epi_out->data,
                                ctx.mmvq_glu_epi_anchor_is_up, ne00, row_diff,
                                src1_ncols, stride_col_y_bytes, stride_col_dst, q8_out, q8_kx, stream);
                            return;
                        }
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else if (ctx.mmvq_pair_other != nullptr && src1_ncols == 1) {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q_grouped2_sycl q5_K (plain pair)\n");
                        // two independent mat-vecs over this activation, one dispatch; the
                        // paired node never dispatches (skipped in the graph loop)
                        const ggml_tensor * o = ctx.mmvq_pair_other;
                        reorder_mul_mat_vec_q_grouped2_sycl<GGML_TYPE_Q5_K>(
                            src0_dd_i, dst_dd_i_bs, row_diff,
                            o->src[0]->data, (float *) o->data, (int) o->ne[0],
                            src1_ddq_i_bs, ne00, stream);
                    } else if (ctx.mmvq_glu_epi_out != nullptr && src1_ncols == 1) {
                        int    q8_kx  = 0;
                        char * q8_out = mmvq_glu_epi_q8_target(ctx, src1_ddq_i_bs, row_diff, &q8_kx);
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_wide_glu_epi_sycl\n");
                        // second mat-vec of a mixed-type (gate, up, SWIGLU) triple: read the
                        // sibling's row, write silu(gate)*up into the GLU output directly,
                        // and emit its q8_1 mirror so the next mat-vec skips its quantize
                        reorder_mul_mat_vec_q5_k_q8_1_wide_glu_epi_sycl(
                            src0_dd_i, src1_ddq_i_bs,
                            (const float *) ctx.mmvq_glu_epi_other->data,
                            (float *) ctx.mmvq_glu_epi_out->data,
                            ctx.mmvq_glu_epi_anchor_is_up, ne00, row_diff, q8_out, q8_kx, stream);
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q5_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl\n");
                    mul_mat_vec_q5_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q6_K:
                if (reordered) {
                    const int wide_ok_q6 = ctx.mmvq_glu_epi_out == nullptr
                                               ? ggml_sycl_mmvq_wide_batch_size() : MMVQ_MAX_BATCH_SIZE;
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= wide_ok_q6) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            sycl_mul_mat_row_limit(dst, row_low, row_diff),
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q6_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff,
                                                           sycl_mul_mat_row_limit(dst, row_low, row_diff), stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_k_q8_1_sycl\n");
                    mul_mat_vec_q6_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ1_S:
                mul_mat_vec_iq1_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ1_M:
                mul_mat_vec_iq1_m_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XXS:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_xxs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ2_XS:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ2_S:
                if (reordered) {
                    if (reorder_iq(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{})) {
                        return;
                    }
                } else {
                    mul_mat_vec_iq2_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_XXS:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq3_xxs_q8_1_sycl(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_S:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl_reorder_switch_ncols ncols=%d\n", (int)src1_ncols);
                        mul_mat_vec_iq3_s_q8_1_sycl_reorder_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl_reorder\n");
                        mul_mat_vec_iq3_s_q8_1_sycl_reorder(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl\n");
                    mul_mat_vec_iq3_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_NL:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq4_nl_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_XS:
                if (reordered) {
                    // The reordered switch is instantiated up to the wide width, so a group
                    // wider than MMVQ_MAX_BATCH_SIZE is one launch and one weight read.
                    const int wide_ok_iq4 = ggml_sycl_mmvq_type_max_group_cols(src0->type);
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= wide_ok_iq4) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq4_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_MXFP4:
                if (reordered) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = (int) nrows_dst;
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl\n");
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_NVFP4:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = (int) nrows_dst;
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_nvfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            default:
                GGML_ABORT("fatal error: unsupport src0 data type %s\n", ggml_type_name(src0->type));
        }
    }
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddf_i);
    GGML_UNUSED(ctx);
}

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low,
                                const int64_t row_high, const int64_t src1_ncols, const int64_t src1_padded_col_size,
                                const dpct::queue_ptr & stream) {
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    int id;
    SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? dst->ne[0] : (row_high - row_low);

#ifdef GGML_SYCL_MMVQ_HAS_XMX
    // one launch for the whole batch; the 16-wide chunker below never sees a batch this kernel took
    if (ggml_sycl_mul_mat_vec_q_xmx(ctx, src0, dst, src0_dd_i, src1_ddq_i, dst_dd_i, row_high - row_low, nrows_dst,
                                    src1_ncols, src1_padded_col_size, stream)) {
        return;
    }
#endif
    if (src1_ncols <= MMVQ_MAX_BATCH_SIZE) {
        mul_mat_vec_q_col_group(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i, row_low, row_high,
                                nrows_dst, src1_ncols, src1_padded_col_size, stream);
        return;
    }

    // the fused epilogues have single-column paths and are only set up for batches of up to MMVQ_MAX_BATCH_SIZE
    GGML_ASSERT(ctx.mmvq_glu_epi_out == nullptr && ctx.mmvq_pair_other == nullptr && ctx.mmvq_dsa_out == nullptr);

    const size_t y_stride_bytes = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;

    auto emit = [&](int64_t col0, int64_t n) {
        mul_mat_vec_q_col_group(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i,
                                src1_ddq_i + (size_t) col0 * y_stride_bytes,
                                dst_dd_i + col0 * nrows_dst, row_low, row_high, nrows_dst, n, src1_padded_col_size, stream);
    };

    // A group's cost is dominated by reading the weight once, so take the widest
    // instantiated group first: the reordered Q4_K/Q5_K/Q6_K/IQ4_XS weights have a
    // wide kernel, everything else stops at MMVQ_MAX_BATCH_SIZE.
    const int64_t wide = ggml_sycl_tensor_is_reordered(dst->src[0])
                             ? ggml_sycl_mmvq_type_max_group_cols(src0->type)
                             : MMVQ_MAX_BATCH_SIZE;

    int64_t col0 = 0;
    if (wide > MMVQ_MAX_BATCH_SIZE) {
        // Interleaved staging (see ggml_sycl_mmvq_interleave_pack): permute the group's
        // 16 columns into lane-major order once, so the wide kernel's column loop reads
        // base + col*32 / col*8 instead of paying three per-lane a64 gathers per column.
        // Q4_K and Q5_K share the wide lane map; Q6_K does not and keeps strided reads.
        // The pack's traffic is 16 x K*9/8 bytes against the ~nrows x that the kernel
        // reads back out of it. GGML_SYCL_MMVQ_INTERLEAVE=0 is the A/B control.
        const bool ilv = ggml_sycl_mmvq_interleave() &&
                         (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
                         src1_padded_col_size == src1->ne[0];

        ggml_sycl_pool_alloc<uint8_t> ilv_buf(ctx.pool());
        char * ilv_ptr = nullptr;
        if (ilv) {
            ilv_ptr = (char *) ilv_buf.alloc(ggml_sycl_mmvq_interleave_bytes((int) src1->ne[0], (int) wide));
        }

        for (; src1_ncols - col0 >= wide; col0 += wide) {
            if (ilv_ptr != nullptr) {
                const int ncols    = (int) src1->ne[0];
                const int row_diff = (int) (row_high - row_low);
                ggml_sycl_mmvq_interleave_pack(src1_ddq_i + (size_t) col0 * y_stride_bytes, ilv_ptr,
                                               ncols, (int) wide, (int) y_stride_bytes, stream);
                float * dst_ptr = dst_dd_i + col0 * nrows_dst;
                if (src0->type == GGML_TYPE_Q4_K) {
                    reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<16, true>(
                        src0_dd_i, ilv_ptr, dst_ptr, ncols, row_diff, 0, (int) nrows_dst, stream);
                } else {
                    reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<16, true>(
                        src0_dd_i, ilv_ptr, dst_ptr, ncols, row_diff, 0, (int) nrows_dst, stream);
                }
            } else {
                emit(col0, wide);
            }
        }
        // A remainder above MMVQ_MAX_BATCH_SIZE but at most `wide` is ONE launch, not
        // ceil(rem/8) narrow ones: a group costs the weight read, paid once per launch.
        // 9..12 (the two-slot MTP verify) get an exact-width kernel: the 16-wide one run
        // with a runtime column count cost 1.45x (q4_K) to 2.4x (q6_K) the 8-column kernel
        // at 10 columns. Wider remainders take the 16-wide kernel and skip the tail columns.
        const int64_t wide_rem = src1_ncols - col0;
        if (wide_rem > MMVQ_MAX_BATCH_SIZE) {
            const int ncols          = (int) src1->ne[0];
            const int row_diff       = (int) (row_high - row_low);
            const int stride_col_dst = (int) nrows_dst;
            const int nact           = (int) wide_rem;
            float *      dst_ptr = dst_dd_i + (size_t) col0 * stride_col_dst;
            const char * vy_ptr  = src1_ddq_i + (size_t) col0 * y_stride_bytes;

            const auto by_width = [nact](auto && launch) {
                switch (nact) {
                    case 9:  launch(std::integral_constant<int, 9>{});  break;
                    case 10: launch(std::integral_constant<int, 10>{}); break;
                    case 11: launch(std::integral_constant<int, 11>{}); break;
                    case 12: launch(std::integral_constant<int, 12>{}); break;
                    default: launch(std::integral_constant<int, 16>{}); break;
                }
            };

            if (ilv_ptr != nullptr) {
                ggml_sycl_mmvq_interleave_pack(vy_ptr, ilv_ptr, ncols, nact, (int) y_stride_bytes, stream);
                if (src0->type == GGML_TYPE_Q4_K) {
                    by_width([&](auto w) {
                        reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<decltype(w)::value, true>(
                            src0_dd_i, ilv_ptr, dst_ptr, ncols, row_diff, 0, stride_col_dst, stream, nact);
                    });
                } else {
                    by_width([&](auto w) {
                        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<decltype(w)::value, true>(
                            src0_dd_i, ilv_ptr, dst_ptr, ncols, row_diff, 0, stride_col_dst, stream, nact);
                    });
                }
            } else {
                switch (ggml_sycl_mmvq_type_wide_kind(src0->type)) {
                    case GGML_SYCL_MMVQ_WIDE_Q4_K:
                        by_width([&](auto w) {
                            reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<decltype(w)::value>(
                                src0_dd_i, vy_ptr, dst_ptr, ncols, row_diff, (int) y_stride_bytes,
                                stride_col_dst, stream, nact);
                        });
                        break;
                    case GGML_SYCL_MMVQ_WIDE_Q5_K:
                        by_width([&](auto w) {
                            reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<decltype(w)::value>(
                                src0_dd_i, vy_ptr, dst_ptr, ncols, row_diff, (int) y_stride_bytes,
                                stride_col_dst, stream, nact);
                        });
                        break;
                    case GGML_SYCL_MMVQ_WIDE_Q6_K:
                        by_width([&](auto w) {
                            reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<decltype(w)::value>(
                                src0_dd_i, vy_ptr, dst_ptr, ncols, row_diff,
                                sycl_mul_mat_row_limit(dst, row_low, row_diff),
                                (int) y_stride_bytes, stride_col_dst, stream, nact);
                        });
                        break;
                    case GGML_SYCL_MMVQ_WIDE_IQ4_XS:
                        // The reordered IQ4_XS mat-vec carries no runtime act count, so the
                        // remainder is served by the instantiation that matches it exactly.
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, vy_ptr, dst_ptr, ncols, row_diff, nact,
                            (int) y_stride_bytes, stride_col_dst, stream);
                        break;
                    default:
                        GGML_ABORT("no wide reorder MMVQ kernel for %s", ggml_type_name(src0->type));
                }
            }
            col0 = src1_ncols;
        }
    }
    // Balance whatever is left across groups of at most MMVQ_MAX_BATCH_SIZE: the launch
    // count is fixed by the remainder either way, and the narrower instantiation carries
    // less register pressure.
    const int64_t rem = src1_ncols - col0;
    if (rem > 0) {
        const int64_t ngroup = (int64_t) ceil_div((size_t) rem, (size_t) MMVQ_MAX_BATCH_SIZE);
        const int64_t width  = (int64_t) ceil_div((size_t) rem, (size_t) ngroup);
        for (; col0 < src1_ncols; col0 += width) {
            emit(col0, std::min<int64_t>(width, src1_ncols - col0));
        }
    }
}

// src1_row_stride: 0 for shared src1 (gate/up proj), else per-expert stride (down proj).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q_moe(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const sycl::nd_item<3> & item_ct1) {

    const int token_idx  = item_ct1.get_local_id(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    if (i02 == -1) { // skipped slot
        if (item_ct1.get_local_id(2) == 0) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    dpct::queue_ptr stream) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims((unsigned) n_tokens, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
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

bool ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
            launch_mul_mat_vec_q_moe<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_1:
            launch_mul_mat_vec_q_moe<QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_0:
            launch_mul_mat_vec_q_moe<QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_1:
            launch_mul_mat_vec_q_moe<QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_0:
            launch_mul_mat_vec_q_moe<QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe<QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe<QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_vec_q_moe<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe<QK_K, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI3_XXS/2, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe<QK_K, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_adapter>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ1_S:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ1_M:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_vec_q_moe<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI4_XS/4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        default:
            return false;
    }
}

// Reorder (SoA) MoE expert GEMV: MoE expert/row/lane indexing (from mul_mat_vec_q_moe) with the
// dense-reorder per-block reads (from mul_mat_vec_q_reorder). Each expert slice in vx_base is a
// self-contained SoA, so nblocks = nrows*(ncols/qk) per expert and the constant expert stride holds.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_reorder(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int token_idx  = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) { // skipped slot
        if (sg.leader()) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int64_t nblocks                     = (int64_t) nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;

        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);

        const int           iby            = i * block_type::block_to_q8_1_ratio();
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
            } else {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
            }
        }
    }

    float sum = partial_sum;
    if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
        // Keep the accumulation order of the non-reordered MoE kernel.
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
        }
    } else {
        sum = sycl::reduce_over_group(sg, partial_sum, std::plus<>());
    }
    if (sg.leader()) {
        dst[row] = sum;
    }
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    dpct::queue_ptr stream) {
    constexpr int        rows_per_wg = 4;
    const int            block_num_y = ceil_div(nrows, rows_per_wg);
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, rows_per_wg, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_reorder(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XXS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_S>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride, stream);
            return true;
        default:
            return false;
    }
}

static __dpct_inline__ float apply_moe_glu(float g, float u, ggml_glu_op glu_op, float alpha, float limit) {
    switch (glu_op) {
        case GGML_GLU_OP_SWIGLU:
            return op_silu(g) * u;
        case GGML_GLU_OP_GEGLU:
            return op_gelu(g) * u;
        case GGML_GLU_OP_SWIGLU_CLAMP: {
            const float gv = sycl::fmin(g, limit);
            const float uv = sycl::fmax(sycl::fmin(u, limit), -limit);
            return (gv / (1.0f + sycl::native::exp(-gv))) * uv;
        }
        case GGML_GLU_OP_SWIGLU_OAI: {
            const float gv = sycl::fmin(g, limit);
            const float uv = sycl::fmax(sycl::fmin(u, limit), -limit);
            return (gv / (1.0f + sycl::native::exp(-gv * alpha))) * (1.0f + uv);
        }
        default:
            return 0.0f;
    }
}

template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_reorder_glu(
    const void * vgate_base, const void * vup_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows, const int n_experts,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t dst_token_stride, const size_t src1_row_stride,
    const size_t src1_token_stride, const size_t ids_token_stride,
    const ggml_glu_op glu_op, const float glu_alpha, const float glu_limit,
    const sycl::nd_item<3> & item_ct1) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int token_idx  = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int32_t * ids_tok = (const int32_t *) ((const char *) ids_dev + (size_t) token_idx * ids_token_stride);
    const int i02        = ids_tok[expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) token_idx * src1_token_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) token_idx * dst_token_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 < 0 || i02 >= n_experts) {
        if (sg.leader()) {
            dst[row] = (glu_op == GGML_GLU_OP_SWIGLU_OAI)
                ? apply_moe_glu(0.0f, 0.0f, glu_op, glu_alpha, glu_limit)
                : 0.0f;
        }
        return;
    }

    const char * vgate = (const char *) vgate_base + (size_t) i02 * expert_weight_stride;
    const char * vup   = (const char *) vup_base   + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int64_t nblocks                     = (int64_t) nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_gate = 0.0f;
    float partial_up   = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int64_t ibx = (int64_t) row * blocks_per_row + i;

        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);

        const int           iby            = i * block_type::block_to_q8_1_ratio();
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                partial_gate += reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
                partial_up   += reorder_vec_dot_q_sycl()(vup,   bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
            } else {
                partial_gate += reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                partial_up   += reorder_vec_dot_q_sycl()(vup,   bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
            }
        }
    }

    float sum_gate = partial_gate;
    float sum_up   = partial_up;
    if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            sum_gate += dpct::permute_sub_group_by_xor(sg, sum_gate, mask);
            sum_up   += dpct::permute_sub_group_by_xor(sg, sum_up, mask);
        }
    } else {
        sum_gate = sycl::reduce_over_group(sg, partial_gate, std::plus<>());
        sum_up   = sycl::reduce_over_group(sg, partial_up, std::plus<>());
    }
    if (sg.leader()) {
        dst[row] = apply_moe_glu(sum_gate, sum_up, glu_op, glu_alpha, glu_limit);
    }
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder_glu(
    const void * vgate_base, const void * vup_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts, const int n_experts_used, const int n_tokens,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t dst_token_stride,
    const size_t src1_row_stride, const size_t src1_token_stride, const size_t ids_token_stride,
    const ggml_glu_op glu_op, const float glu_alpha, const float glu_limit,
    dpct::queue_ptr stream) {
    constexpr int        rows_per_wg = 4;
    const int            block_num_y = ceil_div(nrows, rows_per_wg);
    const sycl::range<3> block_nums((unsigned) n_tokens, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, rows_per_wg, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl>(
                    vgate_base, vup_base, vy, dst_base, ids_dev, ncols, nrows, n_experts,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, ids_token_stride,
                    glu_op, glu_alpha, glu_limit, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_glu(
    enum ggml_type     src0_type,
    enum ggml_glu_op   glu_op,
    float              glu_alpha,
    float              glu_limit,
    const void *       vgate_base,
    const void *       vup_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts,
    int                n_experts_used,
    int                n_tokens,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             dst_token_stride,
    size_t             src1_row_stride,
    size_t             src1_token_stride,
    size_t             ids_token_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_XXS>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ3_S>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XXS>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_XS>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_S>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe_reorder_glu<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vgate_base, vup_base, vy, ids_dev, dst_base, ncols, nrows, n_experts, n_experts_used, n_tokens,
                expert_weight_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, ids_token_stride,
                glu_op, glu_alpha, glu_limit, stream);
            return true;
        default:
            return false;
    }
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst, int rows_per_sg>
static void launch_mul_mat_vec_q_reorder_glu_impl(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;

    const int            block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl, ncols_dst, /*has_fusion=*/ true,
                                                        rows_per_sg>(
                                 vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op,
                                 nd_item);
                         });
    });
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst>
static void launch_mul_mat_vec_q_reorder_glu(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    // q4_K pairs rows for 3..4 columns, q5_K for 3..5
    constexpr int row_pair_max = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q5_K ? 5 : 4;
    constexpr int rows_per_sg =
        reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value && ncols_dst >= 3 &&
                ncols_dst <= row_pair_max
            ? 2
            : 1;
    launch_mul_mat_vec_q_reorder_glu_impl<reorder_vec_dot_q_sycl, ncols_dst, rows_per_sg>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
}

// ---------------------------------------------------------------------------
// Fused dense-FFN GEMV + GLU over the standard (non-reorder) weight layout.
//
// Unlike the reorder variant below, the two weights may carry different block
// types (e.g. an unsloth UD mix with an iq4_xs gate and a q5_K up), as long as
// both quantize in QK_K-sized super-blocks so that one q8_1 activation
// quantization serves both dots. Per-operand accumulation order matches
// mul_mat_vec_q exactly, so results are bit-identical to running the three
// nodes separately.
// ---------------------------------------------------------------------------
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g, int sub_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int sub_u,
          int ncols_dst>
static void mul_mat_vec_q_glu(const void * __restrict__ vxg, const void * __restrict__ vxu,
                              const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                              const int nrows, const int stride_col_y, const int stride_col_dst,
                              const ggml_glu_op glu_op, const sycl::nd_item<3> & item_ct1) {
    static_assert(QK_K % QK8_1 == 0);
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }
    const int     blocks_per_row  = ncols / QK_K;
    constexpr int blocks_per_warp_g = (vdr_g * WARP_SIZE + qi_g - 1) / qi_g;
    constexpr int blocks_per_warp_u = (vdr_u * WARP_SIZE + qi_u - 1) / qi_u;
    // one partial sum per output column, per operand
    float tmpg[ncols_dst] = {0.0f};
    float tmpu[ncols_dst] = {0.0f};
    const block_g_t  * xg = (const block_g_t *) vxg;
    const block_u_t  * xu = (const block_u_t *) vxu;
    const block_q8_1 * y  = (const block_q8_1 *) vy;
    // sub_g sub-blocks per QK_K super-block: 1 for the 256-wide blocks, 8 for q8_0 (32-wide)
    for (int i = item_ct1.get_local_id(2) / (qi_g / vdr_g); i < blocks_per_row; i += blocks_per_warp_g) {
        const int64_t ibx = ((int64_t) row * blocks_per_row + i) * sub_g;
        const int iby = i * (QK_K / QK8_1);
        for (int s = 0; s < sub_g; ++s) {
            for (size_t elem = 0; elem < qi_g / vdr_g; elem += WARP_SIZE) {
                const int iqs = elem + vdr_g * (item_ct1.get_local_id(2) % (qi_g / vdr_g));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmpg[j] += vec_dot_g(&xg[ibx + s], &y[(int64_t) j * stride_col_y + iby + s], iqs);
                }
            }
        }
    }
    for (int i = item_ct1.get_local_id(2) / (qi_u / vdr_u); i < blocks_per_row; i += blocks_per_warp_u) {
        const int64_t ibx = ((int64_t) row * blocks_per_row + i) * sub_u;
        const int iby = i * (QK_K / QK8_1);
        for (int s = 0; s < sub_u; ++s) {
            for (size_t elem = 0; elem < qi_u / vdr_u; elem += WARP_SIZE) {
                const int iqs = elem + vdr_u * (item_ct1.get_local_id(2) % (qi_u / vdr_u));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmpu[j] += vec_dot_u(&xu[ibx + s], &y[(int64_t) j * stride_col_y + iby + s], iqs);
                }
            }
        }
    }
    // sum up partial sums and write back the activated product
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmpg[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpg[j], mask);
            tmpu[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpu[j], mask);
        }
    }
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            // uniform across the launch; the dispatcher only accepts SWIGLU and GEGLU
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(tmpg[j]) : op_gelu(tmpg[j]);
            dst[(int64_t) j * stride_col_dst + row] = gate * tmpu[j];
        }
    }
}

template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g, int sub_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int sub_u,
          int ncols_dst>
static void launch_mul_mat_vec_q_glu(const void * vxg, const void * vxu, const void * vy, float * dst,
                                     const int ncols, const int nrows, const int stride_col_y,
                                     const int stride_col_dst, const ggml_glu_op glu_op,
                                     dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                               qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, ncols_dst>(
                                 vxg, vxu, vy, dst, ncols, nrows, stride_col_y, stride_col_dst,
                                 glu_op, nd_item);
                         });
    });
}

// Dispatch the plain-layout fused GLU GEMV over the activation batch: ncols_dst
// selects the kernel's per-column template parameter. Returns false when the
// batch exceeds the instantiated range; the caller falls back to unfused nodes.
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g, int sub_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int sub_u>
static bool dispatch_mul_mat_vec_q_glu_plain(const void * vgate, const void * vup, const void * vy,
                                             float * dst, const int ncols, const int nrows,
                                             const int stride_col_y, const int stride_col_dst,
                                             const ggml_glu_op glu_op, dpct::queue_ptr stream,
                                             const int ncols_dst) {
    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 1>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 2:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 2>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 3:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 3>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 4:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 4>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 5:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 5>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 6:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 6>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 7:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 7>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 8:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 8>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        default:
            return false;
    }
}
// Decode-only twin of the dispatch above: instantiates just the single-column kernel.
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g, int sub_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int sub_u>
static bool dispatch_mul_mat_vec_q_glu_plain_decode(const void * vgate, const void * vup,
                                                   const void * vy, float * dst, const int ncols,
                                                   const int nrows, const int stride_col_y,
                                                   const int stride_col_dst, const ggml_glu_op glu_op,
                                                   dpct::queue_ptr stream) {
    launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g, sub_g,
                             qi_u, block_u_t, vdr_u, vec_dot_u, sub_u, 1>(
        vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
    return true;
}
// Per-type dequant traits for the plain-layout fused GLU kernel. sub is the number of weight
// sub-blocks per QK_K super-block: 1 for the 256-wide blocks, 8 for q8_0.
template <ggml_type t>
struct plain_glu_dequant;

#define GGML_SYCL_PLAIN_GLU_DEQUANT(T, QI, BLK, VDR, VDOT, SUB) \
    template <>                                               \
    struct plain_glu_dequant<GGML_TYPE_##T> {                  \
        static constexpr int qi  = QI;                      \
        static constexpr int vdr = VDR;                  \
        static constexpr int sub = SUB;                  \
        using block_t = BLK;                           \
        static constexpr vec_dot_q_sycl_t vec_dot = VDOT; \
    };

GGML_SYCL_PLAIN_GLU_DEQUANT(Q2_K,   QI2_K,      block_q2_K,   VDR_Q2_K_Q8_1_MMVQ,   vec_dot_q2_K_q8_1,   1)
GGML_SYCL_PLAIN_GLU_DEQUANT(Q3_K,   QI3_K,      block_q3_K,   VDR_Q3_K_Q8_1_MMVQ,   vec_dot_q3_K_q8_1,   1)
GGML_SYCL_PLAIN_GLU_DEQUANT(Q4_K,   QI4_K,      block_q4_K,   VDR_Q4_K_Q8_1_MMVQ,   vec_dot_q4_K_q8_1,   1)
GGML_SYCL_PLAIN_GLU_DEQUANT(Q5_K,   QI5_K,      block_q5_K,   VDR_Q5_K_Q8_1_MMVQ,   vec_dot_q5_K_q8_1,   1)
GGML_SYCL_PLAIN_GLU_DEQUANT(Q6_K,   QI6_K,      block_q6_K,   VDR_Q6_K_Q8_1_MMVQ,   vec_dot_q6_K_q8_1,   1)
GGML_SYCL_PLAIN_GLU_DEQUANT(IQ4_XS, QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1, 1)
GGML_SYCL_PLAIN_GLU_DEQUANT(Q8_0,   QI8_0,      block_q8_0,   VDR_Q8_0_Q8_1_MMVQ,   vec_dot_q8_0_q8_1,   QK_K / QK8_0)

#undef GGML_SYCL_PLAIN_GLU_DEQUANT

template <ggml_type tg, ggml_type tu>
static bool plain_glu_pair(const void * vgate, const void * vup, const void * vy, float * dst,
                           const int ncols, const int nrows, const int stride_col_y,
                           const int stride_col_dst, const ggml_glu_op glu_op,
                           dpct::queue_ptr stream, const int ncols_dst) {
    using dg = plain_glu_dequant<tg>;
    using du = plain_glu_dequant<tu>;
    // The original four plain pairs keep the full 1-8 column range; the rest are decode-only,
    // bounding the kernel count. Multi-column runs of the rest fall back to unfused nodes.
    constexpr bool full_range = (tg == GGML_TYPE_Q5_K || tg == GGML_TYPE_IQ4_XS) &&
                               (tu == GGML_TYPE_Q5_K || tu == GGML_TYPE_IQ4_XS);
    if constexpr (full_range) {
        return dispatch_mul_mat_vec_q_glu_plain<dg::qi, typename dg::block_t, dg::vdr, dg::vec_dot, dg::sub,
                                              du::qi, typename du::block_t, du::vdr, du::vec_dot, du::sub>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    } else {
        if (ncols_dst != 1) {
            return false;
        }
        return dispatch_mul_mat_vec_q_glu_plain_decode<dg::qi, typename dg::block_t, dg::vdr, dg::vec_dot, dg::sub,
                                                    du::qi, typename du::block_t, du::vdr, du::vec_dot, du::sub>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
    }
}

#define GGML_SYCL_PLAIN_GLU_UP(GG, TU) \
    case GGML_TYPE_##TU:               \
        return plain_glu_pair<GGML_TYPE_##GG, GGML_TYPE_##TU>(vgate, vup, vy, dst, ncols, nrows, \
                                                             stride_col_y, stride_col_dst, glu_op, \
                                                             stream, ncols_dst);

#define GGML_SYCL_PLAIN_GLU_CASES(GG) \
    case GGML_TYPE_##GG:             \
        switch (up_type) {          \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q2_K) \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q3_K) \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q4_K) \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q5_K) \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q6_K) \
            GGML_SYCL_PLAIN_GLU_UP(GG, IQ4_XS) \
            GGML_SYCL_PLAIN_GLU_UP(GG, Q8_0) \
            default: \
                return false; \
        }

// Fused dense-FFN GEMV + GLU for weight pairs the reorder kernel does not cover.
// vgate/vup must be in the standard block layout; vy must be quantized with plain
// quantize_q8_1 (padded rows). stride_col_y is in block_q8_1 units.
// Only the original four pairs run multi-column batches; the rest are decode-only.
// Returns false if the type pair or batch is unhandled; caller should fall back.
bool ggml_sycl_mul_mat_vec_q_glu_plain(enum ggml_type gate_type, enum ggml_type up_type,
                                       enum ggml_glu_op glu_op, const void * vgate, const void * vup,
                                       const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                       int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols % QK_K != 0) {
        return false;
    }
    switch (gate_type) {
        GGML_SYCL_PLAIN_GLU_CASES(Q2_K)
        GGML_SYCL_PLAIN_GLU_CASES(Q3_K)
        GGML_SYCL_PLAIN_GLU_CASES(Q4_K)
        GGML_SYCL_PLAIN_GLU_CASES(Q5_K)
        GGML_SYCL_PLAIN_GLU_CASES(Q6_K)
        GGML_SYCL_PLAIN_GLU_CASES(IQ4_XS)
        GGML_SYCL_PLAIN_GLU_CASES(Q8_0)
        default:
            return false;
    }
}

#undef GGML_SYCL_PLAIN_GLU_CASES
#undef GGML_SYCL_PLAIN_GLU_UP

template <ggml_type type, int... Ns>
static bool mul_mat_vec_q_glu_reorder_ncols(enum ggml_glu_op glu_op, const void * vx, const void * vgate,
                                            const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                            int stride_col_y_bytes, int stride_col_dst, dpct::queue_ptr stream) {
    using vec_dot = reorder_vec_dot_q_sycl<type>;

    auto launch = [&](auto I) -> bool {
        constexpr int n = decltype(I)::value;
        if (ncols_dst != n) {
            return false;
        }
        if constexpr (type == GGML_TYPE_Q4_K && n == 2) {
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                launch_mul_mat_vec_q_reorder_glu_impl<vec_dot, 2, 2>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
                return true;
            }
        }
        launch_mul_mat_vec_q_reorder_glu<vec_dot, n>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                     stride_col_dst, glu_op, stream);
        return true;
    };

    // unary fold over launch
    return (launch(std::integral_constant<int, Ns>{}) || ...);
}

bool ggml_sycl_mul_mat_vec_q_glu_reorder(enum ggml_type src0_type, enum ggml_glu_op glu_op, const void * vx,
                                         const void * vgate, const void * vy, float * dst, int ncols, int nrows,
                                         int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                         dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    // SwiGLU takes the wide (128-bit load) fused kernels: one weight-quad load feeds
    // both dot products, and the multi-column form hoists it across all columns.
    if (src0_type == GGML_TYPE_Q4_K && glu_op == GGML_GLU_OP_SWIGLU) {
        if (ncols_dst == 1) {
            reorder_mul_mat_vec_q4_k_q8_1_glu_fused_wide_sycl(vx, vgate, vy, dst, ncols, nrows, stream);
            return true;
        }
        if (ncols_dst >= 2 && ncols_dst <= 8) {
            reorder_mul_mat_vec_q4_k_q8_1_glu_fused_switch_ncols(vx, vgate, vy, dst, ncols, nrows, ncols_dst,
                                                                 stride_col_y_bytes, stride_col_dst, stream);
            return true;
        }
    }

    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q4_K, 1, 2, 3, 4, 5, 6, 7, 8>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q5_K:
            // fusion declines q5_K past 5 columns
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q5_K, 1, 2, 3, 4, 5>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        default:
            return false;
    }
}
