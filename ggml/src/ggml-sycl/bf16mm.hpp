#ifndef GGML_SYCL_BF16MM_HPP
#define GGML_SYCL_BF16MM_HPP

#include "common.hpp"

extern int g_ggml_sycl_bf16mm;

void ggml_sycl_op_mul_mat_vec_bf16(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
    const char * src0_dd_i, const float * src1_ddf_i, const char * src1_ddq_i,
    float * dst_dd_i, int64_t row_low, int64_t row_high,
    int64_t src1_ncols, int64_t src1_padded_row_size,
    const dpct::queue_ptr & stream);

void ggml_sycl_mul_mat_batched_bf16_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

#endif // GGML_SYCL_BF16MM_HPP
