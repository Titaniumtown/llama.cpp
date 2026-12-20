#ifndef GGML_SYCL_OPS_HPP
#define GGML_SYCL_OPS_HPP

#include "common.hpp"

void ggml_sycl_add_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_col2im_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_concat_supported(const ggml_tensor * dst);
void ggml_sycl_op_concat(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                         const ggml_tensor * gather = nullptr);
// GGML_SYCL_CONV_FOLD=0 disables the conv-state gather fold (same-binary control).
bool ggml_sycl_conv_fold_enabled();

void ggml_sycl_op_conv_transpose_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_conv2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_conv2d_dw(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_conv_transpose_2d_supported(const ggml_tensor * dst);
void ggml_sycl_op_conv2d_transpose(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_conv_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_count_equal_supported(const ggml_tensor * dst);
void ggml_sycl_count_equal(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_cross_entropy_loss(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_cross_entropy_loss_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_cumsum(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_diag_supported(const ggml_tensor * dst);
void ggml_sycl_diag(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
// hc_post whose post weights are SCALE(SIGMOID(gate)): the chain's two nodes run inside the hc_post kernel
void ggml_sycl_op_dsv4_hc_post_sigmoid_gate(ggml_backend_sycl_context & ctx, const ggml_tensor * sigmoid,
                                            const ggml_tensor * scale, ggml_tensor * dst);

void ggml_sycl_fill(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Fast Walsh-Hadamard transform, the fast path for a MUL_MAT whose src0 ggml has
// tagged GGML_HINT_SRC0_IS_HADAMARD. src0 is not read at all. Returns false if the
// shape is not one this can serve, in which case the caller must fall through to the
// ordinary mat-mul dispatch.
bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

// true when ggml_sycl_op_fwht() will run (a plain kernel, so it can be recorded into a SYCL graph)
bool ggml_sycl_fwht_supported(const ggml_tensor * src, const ggml_tensor * dst);

void ggml_sycl_op_get_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_get_rows_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_gated_linear_attn_supported(const ggml_tensor * dst);
void ggml_sycl_op_gated_linear_attn(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_im2col(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_im2col_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * mul);
void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);
void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor, ggml_tensor * add_tensor);
void ggml_sycl_op_add_rms_norm_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * rmsnorm, ggml_tensor * mul);
void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_group_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_l2_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_opt_step_adamw(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_opt_step_sgd(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_out_prod(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_pad(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_pad_reflect_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_pool_supported(const ggml_tensor * dst);
void ggml_sycl_op_pool2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_pool1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_roll(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_rope(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_rope_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_rope_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

bool ggml_sycl_set_supported(const ggml_tensor * dst);
void ggml_sycl_op_set(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_set_rows_supported(const ggml_tensor * dst);
void ggml_sycl_op_set_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_set_rows_uses_host(const ggml_tensor * dst);

void ggml_sycl_op_soft_max(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_soft_max_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#define SYCL_SOLVE_TRI_MAX_N 64
#define SYCL_SOLVE_TRI_MAX_K 64
void ggml_sycl_solve_tri(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_ssm_scan(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op);
void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_timestep_embedding(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_upscale(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_rwkv_wkv6_supported(const ggml_tensor * dst);
bool ggml_sycl_rwkv_wkv7_supported(const ggml_tensor * dst);
void ggml_sycl_op_rwkv_wkv6(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_rwkv_wkv7(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_OPS_HPP
