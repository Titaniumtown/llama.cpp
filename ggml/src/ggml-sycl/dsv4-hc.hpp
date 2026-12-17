#ifndef GGML_SYCL_DSV4_HC_HPP
#define GGML_SYCL_DSV4_HC_HPP

#include "common.hpp"

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
// hc_post whose post weights are SCALE(SIGMOID(gate)): the chain's two nodes run inside the hc_post kernel
void ggml_sycl_op_dsv4_hc_post_sigmoid_gate(ggml_backend_sycl_context & ctx, const ggml_tensor * sigmoid,
                                            const ggml_tensor * scale, ggml_tensor * dst);

#endif // GGML_SYCL_DSV4_HC_HPP
