#ifndef GGML_SYCL_MOE_WEIGHTED_REDUCTION_HPP
#define GGML_SYCL_MOE_WEIGHTED_REDUCTION_HPP

#include "common.hpp"
#include "ggml-backend-impl.h"

// replaces the MUL, n_expert_used views and chained ADDs of the MoE expert sum with one kernel, so a layer
// does one launch; returns the number of following nodes consumed (0 = no fusion at i)
int ggml_sycl_fuse_moe_weighted_reduction(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// keeps the inputs of every match allocated until its output, so the output cannot alias them and the
// memory-range check does not decline the fusion
void ggml_sycl_moe_weighted_reduction_add_alloc_deps(const ggml_cgraph * cgraph,
                                                     const ggml_backend_graph_optimize_params * params);

#endif  // GGML_SYCL_MOE_WEIGHTED_REDUCTION_HPP
