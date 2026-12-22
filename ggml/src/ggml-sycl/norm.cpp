#include "ops.hpp"

#include "fusion.hpp"
#include "quantize.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/presets.hpp"

static void norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, sycl::float2* s_sum, int block_size) {

    const int nthreads = item_ct1.get_local_range(2);
    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x += src_offset;
    dst += dst_offset;

    sycl::float2 mean_var = sycl::float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        mean_var.x() += xi;
        mean_var.y() += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var, item_ct1);
    if  (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = mean_var;
        }
        sycl::group_barrier(item_ct1.get_group());
        mean_var = 0.f;
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        for (size_t i = 0; i < nreduce; i += 1)
        {
            mean_var += s_sum[wi_in_sg + i * WARP_SIZE];
        }
        mean_var = warp_reduce_sum(mean_var, item_ct1);
    }

    const float mean = mean_var.x() / ncols;
    const float var = mean_var.y() / ncols - mean * mean;
    const float inv_std = sycl::rsqrt(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = (x[col * src_stride_col] - mean) * inv_std;
    }
}

static void group_norm_f32(const float* x, float* dst, const int64_t group_size, const int64_t sample_size, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size) {
    const int64_t group_start = item_ct1.get_group(2) * group_size;
    if (group_start >= sample_size) {
        return;
    }
    const int64_t count = sycl::min(group_size, sample_size - group_start);
    const int64_t offset = item_ct1.get_group(1) * sample_size + group_start;
    x += offset;
    dst += offset;

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = block_size / WARP_SIZE;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int64_t j = tid; j < count; j += block_size) {
        tmp += x[j];
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        sycl::group_barrier(item_ct1.get_group());
        tmp = 0.f;
        for (int i = lane_id; i < nwarps; i += WARP_SIZE) {
            tmp += s_sum[i];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float mean = tmp / count;
    if (block_size > WARP_SIZE) {
        // All subgroups must finish reading the mean before reusing the scratch space for variance.
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    tmp = 0.0f;

    for (int64_t j = tid; j < count; j += block_size) {
        float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        sycl::group_barrier(item_ct1.get_group());
        tmp = 0.f;
        for (int i = lane_id; i < nwarps; i += WARP_SIZE) {
            tmp += s_sum[i];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float variance = tmp / count;
    float scale = sycl::rsqrt(variance + eps);
    for (int64_t j = tid; j < count; j += block_size) {
        dst[j] *= scale;
    }
}

// Emit the q8_1 copy of a just-written normed row that the consuming mat-vec would otherwise
// launch a separate kernel for (5 us/launch at decode, pure launch latency). One q8_1 block
// per SUB-GROUP, QK8_1 / WARP_SIZE columns per lane: the mapping and arithmetic of
// quantize_and_reorder_q8_1_soa, so the bytes are bit-identical. A block spans 32 columns and
// a sub-group 16 on Intel, so a column-per-lane fold into the store loop would reduce over half
// a block; iterating whole blocks also keeps every reduce_over_group full-width.
static void rms_norm_emit_q8_1(const float * dst, const int64_t dst_stride_col, char * q8_out, const int q8_kx,
                               const int ncols, const sycl::nd_item<3> & item_ct1, const int tid,
                               const int block_size) {
    constexpr int EPW = QK8_1 / WARP_SIZE;
    // block b was written by the threads holding columns [32b, 32b+32), not this sub-group's
    item_ct1.barrier(sycl::access::fence_space::global_and_local);

    const auto sg   = item_ct1.get_sub_group();
    const int  lane = tid % WARP_SIZE;
    const int  nsg  = block_size / WARP_SIZE;
    const int  nblk = ncols / QK8_1;

    for (int b = tid / WARP_SIZE; b < nblk; b += nsg) {
        const int c0 = b * QK8_1 + lane * EPW;

        float vv[EPW];
        float sum  = 0.0f;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < EPW; i++) {
            vv[i] = dst[(c0 + i) * dst_stride_col];
            sum += vv[i];
            amax = sycl::fmax(amax, sycl::fabs(vv[i]));
        }
        sum  = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());

        const float d = amax == 0.0f ? 1.0f : amax / 127.0f;
#pragma unroll
        for (int i = 0; i < EPW; i++) {
            ((int8_t *) q8_out)[c0 + i] = static_cast<int8_t>(sycl::round(vv[i] / d));
        }
        if (lane == 0) {
            *(sycl::half2 *) (q8_out + q8_kx + b * (int) sizeof(sycl::half2)) =
                sycl::half2(sycl::half(amax == 0.0f ? 0.0f : d), sycl::half(sum));
        }
    }
}

// Single-subgroup variant of rms_norm_emit_q8_1 for multi-row work-groups where
// each subgroup owns one independent row (avoids work-group barriers).
static void rms_norm_emit_q8_1_sg(const float * dst, char * q8_out, const int q8_kx,
                                  const int ncols, const sycl::sub_group & sg, const int lane) {
    constexpr int EPW = QK8_1 / WARP_SIZE;
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
    sycl::group_barrier(sg);

    const int nblk = ncols / QK8_1;
    for (int b = 0; b < nblk; b++) {
        const int c0 = b * QK8_1 + lane * EPW;

        float vv[EPW];
        float sum  = 0.0f;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < EPW; i++) {
            vv[i] = dst[c0 + i];
            sum += vv[i];
            amax = sycl::fmax(amax, sycl::fabs(vv[i]));
        }
        sum  = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());

        const float d = amax == 0.0f ? 1.0f : amax / 127.0f;
#pragma unroll
        for (int i = 0; i < EPW; i++) {
            ((int8_t *) q8_out)[c0 + i] = static_cast<int8_t>(sycl::round(vv[i] / d));
        }
        if (lane == 0) {
            *(sycl::half2 *) (q8_out + q8_kx + b * (int) sizeof(sycl::half2)) =
                sycl::half2(sycl::half(amax == 0.0f ? 0.0f : d), sycl::half(sum));
        }
    }
}

// Pre_add: the add operand is folded into x BEFORE normalization -
// dst = rsqrt(mean((x+add)^2)+eps) * (x+add) * mul. The existing do_add computes scale*x*mul + add
// (normalize first). Both keep the exact f32 evaluation order of their unfused kernel chains, so
// results are bit-identical to running them separately.
// store_pre_add: also write the raw per-row sum (x + add) into dst2, the ADD node's output.
template <bool do_multiply = false, bool do_add = false, bool pre_add = false, bool store_pre_add = false,
          bool do_mirror = false>
static void rms_norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size,
    const float* mul = nullptr, const int64_t mul_stride_row = 0, const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0, const int mul_nrows = 0, const int mul_nchannels = 0, const int mul_nsamples = 0,
    const float* add = nullptr, const int64_t add_stride_row = 0, const int64_t add_stride_channel = 0,
    const int64_t add_stride_sample = 0, const int add_nrows = 0, const int add_nchannels = 0, const int add_nsamples = 0,
    const float scale_mul = 1.0f,
    float* dst2 = nullptr, const int64_t dst2_stride_col = 0, const int64_t dst2_stride_row = 0,
    const int64_t dst2_stride_channel = 0, const int64_t dst2_stride_sample = 0,
    char * q8_out = nullptr, int q8_kx = 0, int q8_row_stride = 0, sycl::half * mir = nullptr,
    const float scale_bias = 0.0f) {

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!pre_add || (do_multiply && !do_add), "pre_add fuses with multiply only");
    static_assert(!store_pre_add || pre_add, "store_pre_add requires pre_add");
    static_assert(!do_mirror || (do_multiply && !do_add && !pre_add), "the f16 mirror serves the plain norm * w");

    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int nthreads = item_ct1.get_local_range(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x   += src_offset;
    dst += dst_offset;
    if constexpr (do_mirror) {
        // only enabled for a contiguous dst, so the mirror shares dst's offset
        mir += dst_offset;
    }
    if constexpr (store_pre_add) {
        const auto dst2_offset = calculate_offset<3>({dst2_stride_sample, dst2_stride_channel, dst2_stride_row},
                                                     {sample, channel, row});
        dst2 += dst2_offset;
    }
    if (q8_out != nullptr) {
        // q8_1 rows are padded to MATRIX_ROW_PADDING, so this stride is not dst's. A grouped norm
        // (q8_kx = ncols * nrows) fills group `row` of consumer row `channel`, whose block scales
        // follow all q8_kx quants of that row.
        const int seg = q8_kx != ncols ? row : 0;
        q8_out += (size_t) (q8_kx != ncols ? channel : row) * (size_t) q8_row_stride + (size_t) seg * ncols;
        q8_kx += seg * (ncols / QK8_1 * (int) sizeof(sycl::half2) - ncols);
    }

    if constexpr (do_multiply) {
        const int mul_row     = row     % mul_nrows;
        const int mul_channel = channel % mul_nchannels;
        const int mul_sample  = sample  % mul_nsamples;
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    // Pre_add must advance `add` per row as well. Gating this on do_add only left
    // the pointer at residual ROW 0 for every row, so all tokens past the first added token 0's
    // residual (PPL blew up ~6e5 for batch > 1; b1 was accidentally correct).
    if constexpr (do_add || pre_add) {
        const int add_row     = row     % add_nrows;
        const int add_channel = channel % add_nchannels;
        const int add_sample  = sample  % add_nsamples;
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        if constexpr (pre_add) {
            // same f32 add as the unfused GGML_OP_ADD kernel, squared before the reduction -
            // bit-identical to normalizing the ADD output buffer
            const float s = xi + add[col];
            tmp += s * s;
        } else {
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = tmp;
        }

        sycl::group_barrier(item_ct1.get_group());
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        tmp = 0.f;
        for (size_t i = 0; i < nreduce; i += 1)
        {
            tmp += s_sum[wi_in_sg + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    const float mean = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && pre_add) {
            // left-to-right (scale*s)*mul matches the unfused rms_norm -> MUL chain exactly
            const float s = x[col * src_stride_col] + add[col];
            if constexpr (store_pre_add) {
                // same f32 sum the standalone GGML_OP_ADD kernel would write - bit-identical for
                // every other consumer of the ADD result (the pre-norm residual stream).
                dst2[col * dst2_stride_col] = s;
            }
            dst[col * dst_stride_col] = (scale * s) * mul[col];
        } else if constexpr (do_multiply && do_add) {
            dst[col * dst_stride_col] = scale * x[col * src_stride_col] * mul[col] + add[col];
        } else if constexpr (do_multiply) {
            const float v = scale * x[col * src_stride_col] * mul[col];
            dst[col * dst_stride_col] = v;
            if constexpr (do_mirror) {
                mir[col] = ggml_sycl_f32_to_f16_sat(v);
            }
        } else {
            // folded epilogue of a fused GGML_OP_SCALE consumer (qwen35 GDN l2 norms);
            // the explicit temporary keeps the float evaluation order identical to
            // running rms_norm and scale as two separate kernels
            const float v = scale * x[col * src_stride_col];
            const float s = v * scale_mul;
            dst[col * dst_stride_col] = scale_bias != 0.0f ? s + scale_bias : s;
        }
    }

    if (q8_out != nullptr) {
        rms_norm_emit_q8_1(dst, dst_stride_col, q8_out, q8_kx, ncols, item_ct1, tid, block_size);
    }
}

static constexpr int RMS_NORM_VEC_WG_SIZE = 256;
static constexpr int RMS_NORM_VEC_MAX_COLS = 8192;

static inline bool rms_norm_ptr_rows_aligned16(const void * ptr, int nrows, int nchannels, int nsamples,
                                               int64_t stride_row, int64_t stride_channel, int64_t stride_sample) {
    if (((uintptr_t) ptr & 15) != 0) { return false; }
    if (nrows > 1 && (stride_row & 3) != 0) { return false; }
    if (nchannels > 1 && (stride_channel & 3) != 0) { return false; }
    if (nsamples > 1 && (stride_sample & 3) != 0) { return false; }
    return true;
}

template <bool do_multiply, bool do_add, bool pre_add, bool store_pre_add, bool do_elide = false>
static inline bool rms_norm_vec_can_run(
    const float * x, const float * dst, const int64_t ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float * mul, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
    const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
    const float * add, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
    const int add_nrows, const int add_nchannels, const int add_nsamples,
    const float * dst2, const int64_t dst2_stride_col, const int64_t dst2_stride_row,
    const int64_t dst2_stride_channel, const int64_t dst2_stride_sample,
    const sycl::half * mir, const char * q8_out, int device) {
    if (ncols <= 0 || (ncols & 3) != 0 || ncols > RMS_NORM_VEC_MAX_COLS) { return false; }
    if (q8_out != nullptr && (do_elide || (ncols % QK8_1) != 0)) { return false; }
    if (nrows <= 0 || nchannels <= 0 || nsamples <= 0) { return false; }
    if (src_stride_col != 1 || dst_stride_col != 1) { return false; }
    if (ncols >= 1024 && ggml_sycl_info().max_work_group_sizes[device] < RMS_NORM_VEC_WG_SIZE) { return false; }
    if (!rms_norm_ptr_rows_aligned16(x, nrows, nchannels, nsamples, src_stride_row, src_stride_channel, src_stride_sample)) {
        return false;
    }
    if (!rms_norm_ptr_rows_aligned16(dst, nrows, nchannels, nsamples, dst_stride_row, dst_stride_channel, dst_stride_sample)) {
        return false;
    }
    if constexpr (do_multiply) {
        if (!rms_norm_ptr_rows_aligned16(mul, mul_nrows, mul_nchannels, mul_nsamples,
                                         mul_stride_row, mul_stride_channel, mul_stride_sample)) {
            return false;
        }
    }
    if constexpr (do_add || pre_add) {
        if (!rms_norm_ptr_rows_aligned16(add, add_nrows, add_nchannels, add_nsamples,
                                         add_stride_row, add_stride_channel, add_stride_sample)) {
            return false;
        }
    }
    if constexpr (store_pre_add) {
        if (dst2_stride_col != 1 ||
            !rms_norm_ptr_rows_aligned16(dst2, nrows, nchannels, nsamples,
                                         dst2_stride_row, dst2_stride_channel, dst2_stride_sample)) {
            return false;
        }
    }
    if (mir != nullptr && ((uintptr_t) mir & 7) != 0) { return false; }
    return true;
}

// Contiguous float4 register-cached RMS norm for ncols in [1024, 8192]: one 256-thread WG
// per row caches x in registers across the reduction and reduces 16 subgroups in one step.
template <int K_MAX, bool do_multiply = false, bool do_add = false, bool pre_add = false,
          bool store_pre_add = false, bool do_mirror = false, bool do_elide = false>
static void rms_norm_vec_wg_f32(
    const float * x, float * dst, const int ncols,
    const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3> & item_ct1, float * s_sum,
    const float * mul, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
    const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
    const float * add, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
    const int add_nrows, const int add_nchannels, const int add_nsamples,
    const float scale_mul,
    float * dst2, const int64_t dst2_stride_row, const int64_t dst2_stride_channel, const int64_t dst2_stride_sample,
    char * q8_out, int q8_kx, int q8_row_stride, sycl::half * mir, const float scale_bias) {

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!pre_add || (do_multiply && !do_add), "pre_add fuses with multiply only");
    static_assert(!store_pre_add || pre_add, "store_pre_add requires pre_add");
    static_assert(!do_mirror || (do_multiply && !do_add), "f16 mirror requires multiply without post-add");
    static_assert(!do_elide || do_mirror, "eliding f32 store requires f16 mirror");
    constexpr int BLOCK_SIZE = RMS_NORM_VEC_WG_SIZE;
    constexpr int nwarps     = BLOCK_SIZE / WARP_SIZE;
    static_assert(BLOCK_SIZE % WARP_SIZE == 0 && nwarps <= WARP_SIZE, "single-step cross-warp reduction");

    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);
    const int tid     = item_ct1.get_local_id(2);

    const int64_t src_offset = (int64_t) sample * src_stride_sample + (int64_t) channel * src_stride_channel + (int64_t) row * src_stride_row;
    const int64_t dst_offset = (int64_t) sample * dst_stride_sample + (int64_t) channel * dst_stride_channel + (int64_t) row * dst_stride_row;

    x   += src_offset;
    dst += dst_offset;
    if constexpr (do_mirror) {
        mir += dst_offset;
    }
    if constexpr (store_pre_add) {
        const int64_t dst2_offset = (int64_t) sample * dst2_stride_sample + (int64_t) channel * dst2_stride_channel + (int64_t) row * dst2_stride_row;
        dst2 += dst2_offset;
    }
    if (q8_out != nullptr) {
        const int seg = q8_kx != ncols ? row : 0;
        q8_out += (size_t) (q8_kx != ncols ? channel : row) * (size_t) q8_row_stride + (size_t) seg * ncols;
        q8_kx += seg * (ncols / QK8_1 * (int) sizeof(sycl::half2) - ncols);
    }
    if constexpr (do_multiply) {
        const int mul_row     = mul_nrows     == 1 ? 0 : row     % mul_nrows;
        const int mul_channel = mul_nchannels == 1 ? 0 : channel % mul_nchannels;
        const int mul_sample  = mul_nsamples  == 1 ? 0 : sample  % mul_nsamples;
        mul += (int64_t) mul_sample * mul_stride_sample + (int64_t) mul_channel * mul_stride_channel + (int64_t) mul_row * mul_stride_row;
    }
    if constexpr (do_add || pre_add) {
        const int add_row     = add_nrows     == 1 ? 0 : row     % add_nrows;
        const int add_channel = add_nchannels == 1 ? 0 : channel % add_nchannels;
        const int add_sample  = add_nsamples  == 1 ? 0 : sample  % add_nsamples;
        add += (int64_t) add_sample * add_stride_sample + (int64_t) add_channel * add_stride_channel + (int64_t) add_row * add_stride_row;
    }

    const int            n4 = ncols / 4;
    const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
    const sycl::float4 * a4 = nullptr;
    if constexpr (do_add || pre_add) {
        a4 = reinterpret_cast<const sycl::float4 *>(add);
    }

    sycl::float4 v[K_MAX];
    float        tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        const int i = tid + k * BLOCK_SIZE;
        if (i < n4) {
            sycl::float4 vi = x4[i];
            if constexpr (pre_add) {
                vi = vi + a4[i];
            }
            v[k] = vi;
            tmp += sycl::dot(vi, vi);
        }
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    const auto sub_group = item_ct1.get_sub_group();
    const int  sg_id     = sub_group.get_group_linear_id();
    const int  wi_in_sg  = sub_group.get_local_linear_id();
    if (wi_in_sg == 0) {
        s_sum[sg_id] = tmp;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    tmp = wi_in_sg < nwarps ? s_sum[wi_in_sg] : 0.0f;
    tmp = warp_reduce_sum(tmp, item_ct1);

    const float mean  = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    sycl::float4 *             d4   = reinterpret_cast<sycl::float4 *>(dst);
    const sycl::float4 *       m4   = nullptr;
    sycl::float4 *             d2_4 = nullptr;
    sycl::vec<sycl::half, 4> * h4   = nullptr;
    if constexpr (do_multiply) {
        m4 = reinterpret_cast<const sycl::float4 *>(mul);
    }
    if constexpr (store_pre_add) {
        d2_4 = reinterpret_cast<sycl::float4 *>(dst2);
    }
    if constexpr (do_mirror) {
        h4 = reinterpret_cast<sycl::vec<sycl::half, 4> *>(mir);
    }
    const bool has_scale = scale_mul != 1.0f || scale_bias != 0.0f;

#pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        const int i = tid + k * BLOCK_SIZE;
        if (i < n4) {
            if constexpr (do_multiply && do_add) {
                d4[i] = (scale * v[k]) * m4[i] + a4[i];
            } else if constexpr (do_multiply) {
                if constexpr (store_pre_add) {
                    d2_4[i] = v[k];
                }
                const sycl::float4 u = (scale * v[k]) * m4[i];
                if constexpr (!do_elide) {
                    d4[i] = u;
                }
                if constexpr (do_mirror) {
                    h4[i] = sycl::vec<sycl::half, 4>(
                        ggml_sycl_f32_to_f16_sat(u[0]), ggml_sycl_f32_to_f16_sat(u[1]),
                        ggml_sycl_f32_to_f16_sat(u[2]), ggml_sycl_f32_to_f16_sat(u[3]));
                }
            } else {
                const sycl::float4 u = scale * v[k];
                if (has_scale) {
                    const sycl::float4 s = u * scale_mul;
                    d4[i] = scale_bias != 0.0f ? s + scale_bias : s;
                } else {
                    d4[i] = u;
                }
            }
        }
    }

    if (q8_out != nullptr) {
        rms_norm_emit_q8_1(dst, 1, q8_out, q8_kx, ncols, item_ct1, tid, BLOCK_SIZE);
    }
}

// Multi-row float4 register-cached RMS norm for ncols < 1024: one subgroup per row,
// multiple rows packed per work-group with zero SLM and zero work-group barriers.
template <int K_MAX, bool do_multiply = false, bool do_add = false, bool pre_add = false,
          bool store_pre_add = false, bool do_mirror = false, bool do_elide = false>
static void rms_norm_vec_sg_f32(
    const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t total_rows,
    const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3> & item_ct1,
    const float * mul, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
    const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
    const float * add, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
    const int add_nrows, const int add_nchannels, const int add_nsamples,
    const float scale_mul,
    float * dst2, const int64_t dst2_stride_row, const int64_t dst2_stride_channel, const int64_t dst2_stride_sample,
    char * q8_out, int q8_kx, int q8_row_stride, sycl::half * mir, const float scale_bias) {

    static_assert(16 * WARP_SIZE >= 256 && QK8_1 % WARP_SIZE == 0,
                  "rms_norm_vec_sg_f32 assumes WARP_SIZE divides QK8_1 and 16*WARP_SIZE >= 256");

    const int64_t linear_row = (int64_t) item_ct1.get_global_id(1);
    if (linear_row >= total_rows) {
        return;
    }
    const int lane = item_ct1.get_local_id(2);

    int row, channel, sample;
    if (nsamples == 1 && nchannels == 1) {
        row     = (int) linear_row;
        channel = 0;
        sample  = 0;
    } else if (nsamples == 1 && total_rows <= (int64_t) UINT32_MAX) {
        const uint32_t lr = (uint32_t) linear_row;
        const uint32_t nr = (uint32_t) nrows;
        row     = (int) (lr % nr);
        channel = (int) (lr / nr);
        sample  = 0;
    } else {
        row = (int) (linear_row % nrows);
        const int64_t rem = linear_row / nrows;
        channel = (int) (rem % nchannels);
        sample  = (int) (rem / nchannels);
    }

    const int64_t src_offset = (int64_t) sample * src_stride_sample + (int64_t) channel * src_stride_channel + (int64_t) row * src_stride_row;
    const int64_t dst_offset = (int64_t) sample * dst_stride_sample + (int64_t) channel * dst_stride_channel + (int64_t) row * dst_stride_row;

    x   += src_offset;
    dst += dst_offset;
    if constexpr (do_mirror) {
        mir += dst_offset;
    }
    if constexpr (store_pre_add) {
        const int64_t dst2_offset = (int64_t) sample * dst2_stride_sample + (int64_t) channel * dst2_stride_channel + (int64_t) row * dst2_stride_row;
        dst2 += dst2_offset;
    }
    if (q8_out != nullptr) {
        const int seg = q8_kx != ncols ? row : 0;
        q8_out += (size_t) (q8_kx != ncols ? channel : row) * (size_t) q8_row_stride + (size_t) seg * ncols;
        q8_kx += seg * (ncols / QK8_1 * (int) sizeof(sycl::half2) - ncols);
    }
    if constexpr (do_multiply) {
        const int mul_row     = mul_nrows     == 1 ? 0 : row     % mul_nrows;
        const int mul_channel = mul_nchannels == 1 ? 0 : channel % mul_nchannels;
        const int mul_sample  = mul_nsamples  == 1 ? 0 : sample  % mul_nsamples;
        mul += (int64_t) mul_sample * mul_stride_sample + (int64_t) mul_channel * mul_stride_channel + (int64_t) mul_row * mul_stride_row;
    }
    if constexpr (do_add || pre_add) {
        const int add_row     = add_nrows     == 1 ? 0 : row     % add_nrows;
        const int add_channel = add_nchannels == 1 ? 0 : channel % add_nchannels;
        const int add_sample  = add_nsamples  == 1 ? 0 : sample  % add_nsamples;
        add += (int64_t) add_sample * add_stride_sample + (int64_t) add_channel * add_stride_channel + (int64_t) add_row * add_stride_row;
    }

    const int            n4 = ncols / 4;
    const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
    const sycl::float4 * a4 = nullptr;
    if constexpr (do_add || pre_add) {
        a4 = reinterpret_cast<const sycl::float4 *>(add);
    }

    sycl::float4 v[K_MAX];
    float        tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        const int i = lane + k * WARP_SIZE;
        if (i < n4) {
            sycl::float4 vi = x4[i];
            if constexpr (pre_add) {
                vi = vi + a4[i];
            }
            v[k] = vi;
            tmp += sycl::dot(vi, vi);
        }
    }

    tmp = warp_reduce_sum(tmp, item_ct1);

    const float mean  = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    sycl::float4 *             d4   = reinterpret_cast<sycl::float4 *>(dst);
    const sycl::float4 *       m4   = nullptr;
    sycl::float4 *             d2_4 = nullptr;
    sycl::vec<sycl::half, 4> * h4   = nullptr;
    if constexpr (do_multiply) {
        m4 = reinterpret_cast<const sycl::float4 *>(mul);
    }
    if constexpr (store_pre_add) {
        d2_4 = reinterpret_cast<sycl::float4 *>(dst2);
    }
    if constexpr (do_mirror) {
        h4 = reinterpret_cast<sycl::vec<sycl::half, 4> *>(mir);
    }
    const bool has_scale = scale_mul != 1.0f || scale_bias != 0.0f;

#pragma unroll
    for (int k = 0; k < K_MAX; ++k) {
        const int i = lane + k * WARP_SIZE;
        if (i < n4) {
            if constexpr (do_multiply && do_add) {
                d4[i] = (scale * v[k]) * m4[i] + a4[i];
            } else if constexpr (do_multiply) {
                if constexpr (store_pre_add) {
                    d2_4[i] = v[k];
                }
                const sycl::float4 u = (scale * v[k]) * m4[i];
                if constexpr (!do_elide) {
                    d4[i] = u;
                }
                if constexpr (do_mirror) {
                    h4[i] = sycl::vec<sycl::half, 4>(
                        ggml_sycl_f32_to_f16_sat(u[0]), ggml_sycl_f32_to_f16_sat(u[1]),
                        ggml_sycl_f32_to_f16_sat(u[2]), ggml_sycl_f32_to_f16_sat(u[3]));
                }
            } else {
                const sycl::float4 u = scale * v[k];
                if (has_scale) {
                    const sycl::float4 s = u * scale_mul;
                    d4[i] = scale_bias != 0.0f ? s + scale_bias : s;
                } else {
                    d4[i] = u;
                }
            }
        }
    }

    if (q8_out != nullptr) {
        rms_norm_emit_q8_1_sg(dst, q8_out, q8_kx, ncols, item_ct1.get_sub_group(), lane);
    }
}

template <bool do_multiply = false, bool do_add = false, bool pre_add = false,
          bool store_pre_add = false, bool do_mirror = false, bool do_elide = false>
static bool rms_norm_vec_launch(
    const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, queue_ptr stream, int device,
    const float * mul = nullptr, const int64_t mul_stride_row = 0, const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0, const int mul_nrows = 0, const int mul_nchannels = 0, const int mul_nsamples = 0,
    const float * add = nullptr, const int64_t add_stride_row = 0, const int64_t add_stride_channel = 0,
    const int64_t add_stride_sample = 0, const int add_nrows = 0, const int add_nchannels = 0, const int add_nsamples = 0,
    const float scale_mul = 1.0f,
    float * dst2 = nullptr, const int64_t dst2_stride_col = 0, const int64_t dst2_stride_row = 0,
    const int64_t dst2_stride_channel = 0, const int64_t dst2_stride_sample = 0,
    char * q8_out = nullptr, int q8_kx = 0, int q8_row_stride = 0, sycl::half * mir = nullptr,
    const float scale_bias = 0.0f) {

    if (!rms_norm_vec_can_run<do_multiply, do_add, pre_add, store_pre_add, do_elide>(
            x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
            add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
            dst2, dst2_stride_col, dst2_stride_row, dst2_stride_channel, dst2_stride_sample, mir, q8_out, device)) {
        return false;
    }

    const int n4 = ncols / 4;
    if (ncols < 1024) {
        const int64_t total_rows = (int64_t) nsamples * nchannels * nrows;
        const int max_wg_rows = std::min(8, ggml_sycl_info().max_work_group_sizes[device] / WARP_SIZE);
        // keep small decode row counts spread across Xe-cores before packing rows per WG
        int rows_per_wg = 1;
        while (rows_per_wg < max_wg_rows && total_rows >= (int64_t) rows_per_wg * 128) {
            rows_per_wg *= 2;
        }
        const size_t n_wg = (size_t) ((total_rows + rows_per_wg - 1) / rows_per_wg);
        const sycl::range<3> block_dims(1, (size_t) rows_per_wg, WARP_SIZE);
        const sycl::range<3> global_dims(1, n_wg * (size_t) rows_per_wg, WARP_SIZE);

        const auto run_sg = [&](auto k_tag) {
            constexpr int K_MAX = decltype(k_tag)::value;
            stream->submit([&](sycl::handler & cgh) {
                cgh.parallel_for(
                    sycl::nd_range<3>(global_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        rms_norm_vec_sg_f32<K_MAX, do_multiply, do_add, pre_add, store_pre_add, do_mirror, do_elide>(
                            x, dst, ncols, nrows, nchannels, nsamples, total_rows,
                            src_stride_row, src_stride_channel, src_stride_sample,
                            dst_stride_row, dst_stride_channel, dst_stride_sample,
                            eps, item_ct1,
                            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                            add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                            scale_mul,
                            dst2, dst2_stride_row, dst2_stride_channel, dst2_stride_sample,
                            q8_out, q8_kx, q8_row_stride, mir, scale_bias);
                    });
            });
        };
        if (n4 <= 2 * WARP_SIZE)       { run_sg(std::integral_constant<int, 2>{}); }
        else if (n4 <= 4 * WARP_SIZE)  { run_sg(std::integral_constant<int, 4>{}); }
        else if (n4 <= 8 * WARP_SIZE)  { run_sg(std::integral_constant<int, 8>{}); }
        else                           { run_sg(std::integral_constant<int, 16>{}); }
        return true;
    }

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    const sycl::range<3> block_dims(1, 1, RMS_NORM_VEC_WG_SIZE);
    const auto run_wg = [&](auto k_tag) {
        constexpr int K_MAX = decltype(k_tag)::value;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> s_sum(sycl::range<1>(RMS_NORM_VEC_WG_SIZE / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_vec_wg_f32<K_MAX, do_multiply, do_add, pre_add, store_pre_add, do_mirror, do_elide>(
                        x, dst, ncols,
                        src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum),
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        scale_mul,
                        dst2, dst2_stride_row, dst2_stride_channel, dst2_stride_sample,
                        q8_out, q8_kx, q8_row_stride, mir, scale_bias);
                });
        });
    };
    if (n4 <= 2 * RMS_NORM_VEC_WG_SIZE)      { run_wg(std::integral_constant<int, 2>{}); }
    else if (n4 <= 4 * RMS_NORM_VEC_WG_SIZE) { run_wg(std::integral_constant<int, 4>{}); }
    else                                     { run_wg(std::integral_constant<int, 8>{}); }
    return true;
}

template<int warp_size>
static void l2_norm_f32(const float * x, float * dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel,
    const int64_t src_stride_sample, const int64_t dst_stride_col, const int64_t dst_stride_row,
    const int64_t dst_stride_channel, const int64_t dst_stride_sample, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, const int block_size) {

    const int row     = item_ct1.get_group(2);
    const int channel = item_ct1.get_group(1);
    const int sample  = item_ct1.get_group(0);
    const int tid     = item_ct1.get_local_id(2);

    x   += sample*src_stride_sample + channel*src_stride_channel + row*src_stride_row;
    dst += sample*dst_stride_sample + channel*dst_stride_channel + row*dst_stride_row;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, s_sum, block_size);
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = scale * x[col * src_stride_col];
    }
}

static void norm_f32_sycl(const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const float eps, queue_ptr stream, int device) {

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:17: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<sycl::float2, 1> s_sum_acc_ct1(
                            sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void group_norm_f32_sycl(const float* x, float* dst,
    const int num_groups, const float eps, const int64_t group_size,
    const int64_t sample_size, const int64_t batch_size, queue_ptr stream, int device) {
    const sycl::range<3> groups(1, batch_size, num_groups);
    if (group_size < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            const float eps_ct4 = eps;
            cgh.parallel_for(
                sycl::nd_range<3>(groups * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(
                        x, dst, group_size, sample_size, eps_ct4, item_ct1,
                        nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int max_work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        const int work_group_size = max_work_group_size / WARP_SIZE * WARP_SIZE;
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:18: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);

            const float eps_ct4 = eps;

            cgh.parallel_for(
                sycl::nd_range<3>(groups * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(x, dst, group_size, sample_size,
                        eps_ct4, item_ct1,
                        get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void rms_norm_f32_sycl(const float* x, float* dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, queue_ptr stream, int device) {
    if (rms_norm_vec_launch<false, false, false, false, false, false>(
            x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device)) {
        return;
    }

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:19: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void rms_norm_scale_f32_sycl(const float* x, float* dst, const int ncols, const int nrows,
    const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const float scale_mul, const float scale_bias, queue_ptr stream, int device) {
    if (rms_norm_vec_launch<false, false, false, false, false, false>(
            x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            nullptr, 0, 0, 0, 0, 0, 0,
            nullptr, 0, 0, 0, 0, 0, 0,
            scale_mul,
            nullptr, 0, 0, 0, 0,
            nullptr, 0, 0, nullptr,
            scale_bias)) {
        return;
    }
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        scale_mul,
                        nullptr, 0, 0, 0, 0,
                        nullptr, 0, 0, nullptr,
                        scale_bias);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        scale_mul,
                        nullptr, 0, 0, 0, 0,
                        nullptr, 0, 0, nullptr,
                        scale_bias);
                });
            });
    }
}

static void rms_norm_mul_f32_sycl(const float* x, const float* mul, float* dst, const int ncols, const int nrows,
        const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const float eps, queue_ptr stream, int device,
        char * q8_out = nullptr, int q8_kx = 0, int q8_row_stride = 0, sycl::half * mir = nullptr) {
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    const auto launch = [&](auto mirror_tag) {
        constexpr bool MIR = decltype(mirror_tag)::value;
        if (rms_norm_vec_launch<true, false, false, false, MIR, false>(
                x, dst, ncols, nrows, nchannels, nsamples,
                src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                eps, stream, device,
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                nullptr, 0, 0, 0, 0, 0, 0, 1.0f, nullptr, 0, 0, 0, 0, q8_out, q8_kx, q8_row_stride, mir)) {
            return;
        }
        if (ncols < 1024) {
            const sycl::range<3> block_dims(1, 1, WARP_SIZE);
            stream->submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<3>(global_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        rms_norm_f32<true, false, false, false, MIR>(x, dst, ncols,
                            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                            eps, item_ct1, nullptr, WARP_SIZE,
                            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                            nullptr, 0, 0, 0, 0, 0, 0, 1.0f, nullptr, 0, 0, 0, 0, q8_out, q8_kx, q8_row_stride, mir);
                    });
                });
        } else {
            const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
            assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
            const sycl::range<3> block_dims(1, 1, work_group_size);
            stream->submit([&](sycl::handler& cgh) {
                sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
                cgh.parallel_for(
                    sycl::nd_range<3>(global_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        rms_norm_f32<true, false, false, false, MIR>(x, dst, ncols,
                            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                            eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                            nullptr, 0, 0, 0, 0, 0, 0, 1.0f, nullptr, 0, 0, 0, 0, q8_out, q8_kx, q8_row_stride, mir);
                    });
                });
        }
    };
    if (mir != nullptr) { launch(std::true_type{}); } else { launch(std::false_type{}); }
}

static void rms_norm_mul_add_f32_sycl(const float* x, const float* mul, const float* add, float* dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const int add_nrows, const int add_nchannels, const int add_nsamples,
        const float eps, queue_ptr stream, int device) {
    if (rms_norm_vec_launch<true, true, false, false, false, false>(
            x, dst, ncols, nrows, nchannels, nsamples,
            src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
            dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
            eps, stream, device,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
            add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples)) {
        return;
    }
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples);
                });
            });
    }
}

// Pre-norm residual add fused with rms_norm and the weight multiply -
// dst = rsqrt(mean((x+pre_add)^2)+eps) * (x+pre_add) * mul.
static void add_rms_norm_mul_f32_sycl(const float* x, const float* pre_add, const float* mul, float* dst,
        float* dst2,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t dst2_stride_col, const int64_t dst2_stride_row, const int64_t dst2_stride_channel, const int64_t dst2_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const int add_nrows, const int add_nchannels, const int add_nsamples,
        const float eps, queue_ptr stream, int device) {
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        rms_norm_f32<true, false, true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        pre_add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        1.0f, dst2, dst2_stride_col, dst2_stride_row, dst2_stride_channel, dst2_stride_sample);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        rms_norm_f32<true, false, true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        pre_add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        1.0f, dst2, dst2_stride_col, dst2_stride_row, dst2_stride_channel, dst2_stride_sample);
                });
            });
    }
}

template<int warp_size>
static void l2_norm_f32_sycl(const float *   x,
                             float *         dst,
                             const int       ncols,
                             const int       nrows,
                             const int       nchannels,
                             const int       nsamples,
                             const int64_t   src_stride_col,
                             const int64_t   src_stride_row,
                             const int64_t   src_stride_channel,
                             const int64_t   src_stride_sample,
                             const int64_t   dst_stride_col,
                             const int64_t   dst_stride_row,
                             const int64_t   dst_stride_channel,
                             const int64_t   dst_stride_sample,
                             const float     eps,
                             queue_ptr       stream,
                             int             device) {
    const dpct::dim3 blocks_num(nrows, nchannels, nsamples);

    if (ncols < 1024) {
        const dpct::dim3 block_dims(warp_size, 1, 1);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1,
                        nullptr, warp_size);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (warp_size * warp_size) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        int lsm_size =  block_dims[2] > warp_size ? work_group_size / warp_size * sizeof(float): 0;
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(lsm_size),
                cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

void ggml_sycl_op_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

void ggml_sycl_op_group_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    int num_groups = dst->op_params[0];
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    const int64_t channel_size = src0->ne[0] * src0->ne[1];
    const int64_t group_size = channel_size * ((src0->ne[2] + num_groups - 1) / num_groups);
    const int64_t sample_size = channel_size * src0->ne[2];
    group_norm_f32_sycl(src0_dd, dst_dd, num_groups, eps, group_size, sample_size, src0->ne[3], main_stream, ctx.device);
}

void ggml_sycl_op_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;
    rms_norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

// Fused rms_norm + scale (the qwen35 GDN l2-norm pair build_gdn_l2_norm emits):
// the scale factor is a host scalar in the GGML_OP_SCALE node's op_params, so
// unlike the mul variants there is no second device tensor to wire up.
void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                       ggml_tensor * scale_tensor) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(scale_tensor->data);

    const float eps        = ggml_get_op_params_f32(dst, 0);
    const float scale_mul  = ggml_get_op_params_f32(scale_tensor, 0);
    const float scale_bias = ggml_get_op_params_f32(scale_tensor, 1);

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(scale_tensor->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(scale_tensor->nb[0] % tdst == 0 && scale_tensor->nb[1] % tdst == 0 &&
                scale_tensor->nb[2] % tdst == 0 && scale_tensor->nb[3] % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = scale_tensor->nb[0] / tdst;
    const int64_t ds1 = scale_tensor->nb[1] / tdst;
    const int64_t ds2 = scale_tensor->nb[2] / tdst;
    const int64_t ds3 = scale_tensor->nb[3] / tdst;
    rms_norm_scale_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, scale_mul, scale_bias, main_stream, ctx.device);
}

// Gate + register for the producer-side q8_1 emission. Returns the buffer to write into, or
// nullptr when the shape is one no mat-vec consumer reads (or the block mapping cannot cover).
static char * norm_q8_emit_target(ggml_backend_sycl_context & ctx, const ggml_tensor * out,
                                  int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
                                  int64_t d00, const void * strm, int * q8_kx,
                                  int * q8_row_stride) {
    static const int emit_q8 = ggml_sycl_get_env("GGML_SYCL_NORM_EMIT_Q8", 1);
    *q8_kx         = 0;
    *q8_row_stride = 0;
    if (emit_q8 != 1) { return nullptr; }

    // Emit only where a mat-vec consumer could use it: up to MMVQ_MAX_BATCH_SIZE columns always, and
    // up to the widest split width (GGML_SYCL_MMVQ_TYPE_MAX_COLS, or GGML_SYCL_MMVQ_MAX_COLS when set).
    // A wider batch mostly takes the f16 GEMM, which never looks up the q8_1 cache: a -d 8192
    // prefill emitting there turned decode 26.29 -> 26.23 t/s.
    const int max_cols = std::max<int>(MMVQ_MAX_BATCH_SIZE, g_ggml_sycl_mmvq_max_cols >= 0 ? g_ggml_sycl_mmvq_max_cols
                                                                                      : GGML_SYCL_MMVQ_TYPE_MAX_COLS);
    // a grouped norm fed through its [ne00 * ne01, T] reshape is quantized wide, saving the mat-vec's own quantize
    const ggml_cgraph * g = ctx.cur_graph;
    int                 p = ctx.cur_node;
    while (g != nullptr && p < g->n_nodes && p < ctx.cur_node + 3 && g->nodes[p] != out) {
        p++;
    }
    const ggml_tensor * wide    = nullptr;
    bool                grouped = false;
    bool                quant   = false;
    for (int j = p + 1; g != nullptr && p < g->n_nodes && g->nodes[p] == out && ne01 > 1 && j < g->n_nodes &&
                        j <= p + 4; j++) {
        const ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) {
            if (n->src[0] == out && n->data == out->data && n->ne[0] == ne00 * ne01 && n->ne[1] == ne02 &&
                ggml_nelements(n) == ggml_nelements(out) && ggml_is_contiguous(n)) {
                wide = n;
            }
            continue;
        }
        grouped = wide != nullptr && n->op == GGML_OP_MUL_MAT && n->src[1] == wide;
        quant   = grouped && ggml_is_quantized(n->src[0]->type);
        break;
    }
    const int64_t kx    = grouped ? ne00 * ne01 : ne00;
    const int64_t nrows = grouped ? ne02 : ne01;
    // grouped rows are quantized whole, so their padded tail must be empty (nothing here writes it)
    if ((grouped ? !quant || ne02 < 2 || kx % MATRIX_ROW_PADDING != 0 : ne02 != 1) || ne03 != 1 || nrows > max_cols ||
        ne00 % QK8_1 != 0 || !ggml_is_contiguous(out) || d00 != 1) {
        return nullptr;
    }
    const int bs = ne00 < 1024 ? WARP_SIZE : ggml_sycl_info().max_work_group_sizes[ctx.device];
    if (ne00 % bs != 0) {
        return nullptr;
    }

    const int64_t padded  = GGML_PAD(kx, MATRIX_ROW_PADDING);
    const size_t  rstride = (size_t) padded * sizeof(block_q8_1) / QK8_1;
    const size_t  bytes   = rstride * (size_t) nrows;
    const size_t  src_ne  = (size_t) ggml_nelements(out);
    char * q8 = ggml_sycl_src1_q8_store_ext(ctx, (const void *) out->data, strm, bytes, src_ne, (size_t) kx, /*SoA=*/1, out);
    // the kernel re-reads its f32 dst and writes a padded q8_1 side buffer the profiler's
    // span_bytes cannot see; charged after the decline so a refused shape costs nothing
    ggml_sycl_q8_emit_record(out, (uint64_t) bytes + 4 * (uint64_t) src_ne);

    *q8_kx         = (int) kx;
    *q8_row_stride = (int) rstride;
    return q8;
}

void ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }
    float * dst_dd = static_cast<float *>(mul_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(mul_tensor->type);
    GGML_ASSERT(mul_tensor->nb[0] == tdst);
    const int64_t d00 = mul_tensor->nb[0] / tdst;
    const int64_t d01 = mul_tensor->nb[1] / tdst;
    const int64_t d02 = mul_tensor->nb[2] / tdst;
    const int64_t d03 = mul_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // a prefill GEMM reading this output takes its f16 copy from here (the hyper-connection norm
    // into down_inject); a decode mat-vec takes the q8_1 copy instead
    sycl::half * mir = ggml_is_contiguous(mul_tensor) ?
        ggml_sycl_f16_mirror_for_next_matmul(ctx, mul_tensor, (size_t) ggml_nelements(mul_tensor)) : nullptr;
    int    q8_kx         = 0;
    int    q8_row_stride = 0;
    char * q8_out = mir == nullptr ? norm_q8_emit_target(ctx, mul_tensor, ne00, ne01, ne02, ne03, d00,
                                                         (const void *) main_stream, &q8_kx, &q8_row_stride)
                                   : nullptr;

    rms_norm_mul_f32_sycl(src0_dd, mul_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples, eps, main_stream, ctx.device,
        q8_out, q8_kx, q8_row_stride, mir);
}

void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                     ggml_tensor * mul_tensor, ggml_tensor * add_tensor) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_dd  = nullptr;
    const ggml_tensor * add_src = nullptr;
    if (add_tensor->src[0] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[1]->data);
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[0]->data);
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_dd = static_cast<float *>(add_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(add_tensor->type);
    GGML_ASSERT(add_tensor->nb[0] == tdst);
    const int64_t d00 = add_tensor->nb[0] / tdst;
    const int64_t d01 = add_tensor->nb[1] / tdst;
    const int64_t d02 = add_tensor->nb[2] / tdst;
    const int64_t d03 = add_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_add_f32_sycl(src0_dd, mul_dd, add_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
        add_s01, add_s02, add_s03, add_nrows, add_nchannels, add_nsamples, eps, main_stream, ctx.device);
}

// Fused {ADD(residual), RMS_NORM, MUL(weight)} - the tensor-parallel allreduce epilogue
// shape. The add is folded into x before normalization.
void ggml_sycl_op_add_rms_norm_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                         ggml_tensor * rmsnorm, ggml_tensor * mul_tensor) {
    ggml_tensor *       add = dst;
    ggml_tensor *       mul = mul_tensor;
    ggml_tensor *       a   = add->src[0];
    ggml_tensor *       b   = add->src[1];
    ggml_tensor *       w   = mul->src[0] == rmsnorm ? mul->src[1] : mul->src[0];
    const int64_t       ncols = add->ne[0];
    float               eps   = 0.0f;
    memcpy(&eps, rmsnorm->op_params, sizeof(float));

    const auto st = [](const ggml_tensor * t, int d) { return (int64_t) (t->nb[d] / sizeof(float)); };
    for (const ggml_tensor * t : { a, b, add, mul, w }) {
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float));
    }

    const int nrows     = (int) add->ne[1];
    const int nchannels = (int) add->ne[2];
    const int nsamples  = (int) add->ne[3];
    const bool fast_vec = rms_norm_vec_can_run<true, false, true, true>(
        (const float *) a->data, (const float *) mul->data, ncols, nrows, nchannels, nsamples,
        st(a, 0), st(a, 1), st(a, 2), st(a, 3), st(mul, 0), st(mul, 1), st(mul, 2), st(mul, 3),
        (const float *) w->data, st(w, 1), st(w, 2), st(w, 3), (int) w->ne[1], (int) w->ne[2], (int) w->ne[3],
        (const float *) b->data, st(b, 1), st(b, 2), st(b, 3), (int) b->ne[1], (int) b->ne[2], (int) b->ne[3],
        (const float *) add->data, st(add, 0), st(add, 1), st(add, 2), st(add, 3), nullptr, nullptr, ctx.device);

    if (!fast_vec) {
        add_rms_norm_mul_f32_sycl((const float *) a->data, (const float *) b->data, (const float *) w->data,
            (float *) mul->data, (float *) add->data, add->ne[0], add->ne[1], add->ne[2], add->ne[3],
            st(a, 0), st(a, 1), st(a, 2), st(a, 3), st(mul, 0), st(mul, 1), st(mul, 2), st(mul, 3),
            st(add, 0), st(add, 1), st(add, 2), st(add, 3),
            st(w, 1), st(w, 2), st(w, 3), w->ne[1], w->ne[2], w->ne[3],
            st(b, 1), st(b, 2), st(b, 3), b->ne[1], b->ne[2], b->ne[3], eps, ctx.stream(), ctx.device);
        return;
    }

    // Emit f16 mirror when the next GEMM consumes this output; at decode widths emit q8_1 instead.
    sycl::half * mir = ggml_is_contiguous(mul) ?
        ggml_sycl_f16_mirror_for_next_matmul(ctx, mul, (size_t) ggml_nelements(mul)) : nullptr;
    GGML_ASSERT(mir == nullptr || ((uintptr_t) mir & 7) == 0);
    const bool elide = mir != nullptr && ggml_sycl_elide_f32_norm_enabled() &&
                       ggml_sycl_elide_f32_arm(ctx, mul, (size_t) ggml_nbytes(mul));
    int    q8_kx         = 0;
    int    q8_row_stride = 0;
    char * q8_out = mir == nullptr ? norm_q8_emit_target(ctx, mul, ncols, nrows, nchannels, nsamples, 1,
                                                         (const void *) ctx.stream(), &q8_kx, &q8_row_stride)
                                   : nullptr;
    const auto launch = [&](auto mir_tag, auto elide_tag) {
        constexpr bool MIR   = decltype(mir_tag)::value;
        constexpr bool ELIDE = decltype(elide_tag)::value;
        const bool ok = rms_norm_vec_launch<true, false, true, true, MIR, ELIDE>(
            (const float *) a->data, (float *) mul->data, (int) ncols, nrows, nchannels, nsamples,
            st(a, 0), st(a, 1), st(a, 2), st(a, 3), st(mul, 0), st(mul, 1), st(mul, 2), st(mul, 3),
            eps, ctx.stream(), ctx.device,
            (const float *) w->data, st(w, 1), st(w, 2), st(w, 3), (int) w->ne[1], (int) w->ne[2], (int) w->ne[3],
            (const float *) b->data, st(b, 1), st(b, 2), st(b, 3), (int) b->ne[1], (int) b->ne[2], (int) b->ne[3],
            1.0f,
            (float *) add->data, st(add, 0), st(add, 1), st(add, 2), st(add, 3),
            q8_out, q8_kx, q8_row_stride, mir);
        GGML_ASSERT(ok);
    };
    if (mir == nullptr) {
        launch(std::false_type{}, std::false_type{});
    } else if (elide) {
        launch(std::true_type{}, std::true_type{});
    } else {
        launch(std::true_type{}, std::false_type{});
    }
}

void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32); // dz
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_F32); // x
    GGML_ASSERT(dst->type         == GGML_TYPE_F32);

    float eps = 1e-5f;
    std::memcpy(&eps, dst->op_params, sizeof(float));
    if (!ggml_sycl_f32_isfinite(eps) || !(eps > 0.0f)) eps = 1e-5f;

    const float * g_base  = static_cast<const float *>(dst->src[0]->data); // dz
    const float * x_base  = static_cast<const float *>(dst->src[1]->data); // x
          float * dx_base = static_cast<      float *>(dst->data);

    const int64_t D  = dst->ne[0];
    const int64_t n1 = dst->ne[1], n2 = dst->ne[2], n3 = dst->ne[3]; (void) n3;
    const int64_t N  = ggml_nrows(dst);
    if (D == 0 || N == 0) return;

    const ggml_tensor *G = dst->src[0];
    const ggml_tensor *X = dst->src[1];
    const int ts = (int) ggml_type_size(X->type);
    GGML_ASSERT((size_t) X->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) G->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) dst->nb[0] == (size_t) ts);

    const int64_t xs1 = X->nb[1] / ts, xs2 = X->nb[2] / ts, xs3 = X->nb[3] / ts;
    const int64_t gs1 = G->nb[1] / ts, gs2 = G->nb[2] / ts, gs3 = G->nb[3] / ts;
    const int64_t ds1 = dst->nb[1] / ts, ds2 = dst->nb[2] / ts, ds3 = dst->nb[3] / ts;

    dpct::queue_ptr q = ctx.stream();

    // work-group size: multiple of WARP_SIZE, capped by device and 256, and not larger than D
    const int device_max_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];
    auto roundup = [](int v, int m) { return ((v + m - 1) / m) * m; };
    int wg_cap = 256;
    if (device_max_wg > 0) wg_cap = std::min(wg_cap, device_max_wg);
    int WG = std::max(WARP_SIZE, std::min(roundup((int)std::min<int64_t>(D, wg_cap), WARP_SIZE), wg_cap));

    // FP32 path: per-thread compensated accumulation + hierarchical reduction
    q->submit([&](sycl::handler &cgh) {
        const int nwarps_loc = std::max(1, WG / WARP_SIZE);
        // store one partial value per warp (xx and xg) for cross-warp reduction
        auto l_xx   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);
        auto l_xg   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, WG),
                              sycl::range<3>(1, 1, WG)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row = item_ct1.get_group(2);
                const int tid = item_ct1.get_local_id(2);

                const int64_t i1 = row % n1;
                const int64_t i2 = (row / n1) % n2;
                const int64_t i3 = row / (n1 * n2);

                const float *__restrict x_row = x_base + i3 * xs3 + i2 * xs2 + i1 * xs1;
                const float *__restrict g_row = g_base + i3 * gs3 + i2 * gs2 + i1 * gs1;
                float *__restrict d_row       = dx_base + i3 * ds3 + i2 * ds2 + i1 * ds1;

                // per-thread accumulation (compensated by default)
                float sum_xx = 0.f, sum_xg = 0.f;
#ifndef GGML_SYCL_RMS_BACK_FAST
                float c_xx = 0.f, c_xg = 0.f;
#endif
                for (int64_t col = tid; col < D; col += WG) {
                    const float xv = x_row[col];
                    const float gv = g_row[col];
#ifdef GGML_SYCL_RMS_BACK_FAST
                    sum_xx += xv * xv;
                    sum_xg += xv * gv;
#else
                    float y1 = xv * xv - c_xx;
                    float t1 = sum_xx + y1;
                    c_xx = (t1 - sum_xx) - y1;
                    sum_xx = t1;

                    float y2 = xv * gv - c_xg;
                    float t2 = sum_xg + y2;
                    c_xg = (t2 - sum_xg) - y2;
                    sum_xg = t2;
#endif
                }

                // warp-level reduction
                sycl::float2 xx = sycl::float2(sum_xx,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xx
#else
                    0.f
#endif
                );
                sycl::float2 xg = sycl::float2(sum_xg,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xg
#else
                    0.f
#endif
                );
                xx = warp_reduce_sum(xx, item_ct1);
                xg = warp_reduce_sum(xg, item_ct1);

                // cross-warp reduction using local memory (single barrier)
                const auto sub_group = item_ct1.get_sub_group();
                const auto sg_id     = sub_group.get_group_linear_id();
                const auto wi_in_sg  = sub_group.get_local_linear_id();
                const int nthreads   = item_ct1.get_local_range(2);
                const int nwarps     = nthreads / WARP_SIZE;

                sycl::float2 xx_total = xx;
                sycl::float2 xg_total = xg;
                if (nwarps > 1) {
                    if (wi_in_sg == 0) {
                        l_xx[sg_id] = xx;
                        l_xg[sg_id] = xg;
                    }
                    sycl::group_barrier(item_ct1.get_group());

                    if (sg_id == 0) {
                        const unsigned wi_u = wi_in_sg;
                        sycl::float2 xx_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xx[wi_u] : sycl::float2(0.f, 0.f);
                        sycl::float2 xg_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xg[wi_u] : sycl::float2(0.f, 0.f);
                        xx_total = warp_reduce_sum(xx_first, item_ct1);
                        xg_total = warp_reduce_sum(xg_first, item_ct1);
                    } else {
                        // other subgroups keep their local totals; they'll be ignored
                        xx_total = xx;
                        xg_total = xg;
                    }
                    // ensure all threads see the first-subgroup result via broadcast below
                }

                // compute inv_r and coeff once per row and broadcast to the whole work-group
                float inv_r = 0.f;
                float coeff = 0.f;
                if (tid == 0) {
                    const float sum_xx_f  = xx_total.x() + xx_total.y();
                    const float sum_xdz_f = xg_total.x() + xg_total.y();
                    const float mean_eps  = sum_xx_f / (float) D + eps;
                    const float sum_eps   = sum_xx_f + eps * (float) D;
                    inv_r = sycl::rsqrt(mean_eps);
                    coeff = -sum_xdz_f / sum_eps;
                }
                inv_r = sycl::group_broadcast(item_ct1.get_group(), inv_r);
                coeff = sycl::group_broadcast(item_ct1.get_group(), coeff);

                for (int64_t col = tid; col < D; col += WG) {
                    d_row[col] = (g_row[col] + coeff * x_row[col]) * inv_r;
                }
            });
    });

}

void ggml_sycl_op_l2_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    /*support both WARP_SIZE or WARP_32_SIZE in code
      choose by hardware for better performance
    */
    l2_norm_f32_sycl<WARP_SIZE>(src0_d, dst_d, ne00, ne01, ne02, ne03,
            ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, stream, ctx.device);
}
