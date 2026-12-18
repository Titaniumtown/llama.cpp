#include <vector>

#include "ggml-impl.h"
#include "moe-weighted-reduction.hpp"
#include "topk-moe.hpp"

// keeps the SYCL port of ggml-cuda/moe-weighted-reduction.cu and the matcher from ggml-cuda/fusion.cu
// graph-shaped like CUDA so both backends compute the same sum in the same order

// type T is the experts and dst type (float or bfloat16); the sum runs in F32 to match the unfused MUL+ADDs
template <typename T>
static void moe_weighted_reduction(const T * __restrict__ experts, const float * __restrict__ expert_scale,
                                   const float * __restrict__ weights, T * __restrict__ dst, const int64_t n_embd,
                                   const int n_expert_used, const sycl::nd_item<3> & item) {
    const int64_t token = item.get_group(1);
    const int64_t col   = item.get_global_id(2);
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = ((float) experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += ((float) experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = (T) sum;
}

template <typename T>
static void launch_moe_weighted_reduction(const T * experts, const float * expert_scale, const float * weights, T * dst,
                                          const int64_t n_embd, const int64_t n_tokens, const int n_expert_used,
                                          dpct::queue_ptr stream) {
    constexpr int64_t threads  = 256;
    const int64_t     n_blocks = (n_embd + threads - 1) / threads;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, n_tokens, n_blocks * threads), sycl::range<3>(1, 1, threads)),
        [=](sycl::nd_item<3> item) {
            moe_weighted_reduction<T>(experts, expert_scale, weights, dst, n_embd, n_expert_used, item);
        });
}

static void ggml_sycl_op_moe_weighted_reduction(ggml_backend_sycl_context & ctx, const ggml_tensor * experts,
                                                const ggml_tensor * expert_scale, const ggml_tensor * weights,
                                                ggml_tensor * dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t   n_embd        = experts->ne[0];
    const int64_t   n_expert_used = experts->ne[1];
    const int64_t   n_tokens      = experts->ne[2] * experts->ne[3];
    dpct::queue_ptr stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
#ifdef GGML_SYCL_HAS_BF16
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const sycl::ext::oneapi::bfloat16 *) experts->data, expert_scale_d,
                                      (const float *) weights->data, (sycl::ext::oneapi::bfloat16 *) dst->data, n_embd,
                                      n_tokens, (int) n_expert_used, stream);
        return;
    }
#endif
    launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
}

// ggml_can_fuse_subgraph() accepts at most 31 nodes and the long form spans 2*k + 1,
// so only k <= 15 experts fuse; larger counts stay on the per-operation path
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_sycl_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_sycl_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx,
                                                   ggml_sycl_moe_weighted_reduction_match & match) {
    // the kernel reads the experts, products, views and sums as one activation type (F32 or BF16)
    // with F32 router weights, matching the tensors build_moe_ffn emits
    const ggml_tensor * first = cgraph->nodes[node_idx];
#ifdef GGML_SYCL_HAS_BF16
    const bool type_ok = first->type == GGML_TYPE_F32 || first->type == GGML_TYPE_BF16;
#else
    const bool type_ok = first->type == GGML_TYPE_F32;
#endif
    if (first->op != GGML_OP_MUL || !type_ok || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                   tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                   ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // build_moe_ffn emits (experts * expert_scale) * router_weight or experts * router_weight,
    // so both operand forms are accepted regardless of the model's quantization
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
            split_mul(second, scaled, route) && scaled == first && route != first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int                 n_adds   = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset]                   = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                candidate->type != act_type || candidate->ne[0] != weighted->ne[0] || candidate->ne[1] != n_tokens ||
                candidate->ne[2] != 1 || candidate->ne[3] != 1 || candidate->nb[0] != weighted->nb[0] ||
                candidate->nb[1] != weighted->nb[2] || candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] || previous->ne[1] != n_tokens ||
        previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

void ggml_sycl_moe_weighted_reduction_add_alloc_deps(const ggml_cgraph * cgraph,
                                                     const ggml_backend_graph_optimize_params * params) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_moe_weighted_reduction_match match;
        if (cgraph->nodes[i]->op != GGML_OP_MUL || !ggml_sycl_match_moe_weighted_reduction(cgraph, i, match)) {
            continue;
        }
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
        if (match.expert_scale != nullptr) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
        }
        i += match.node_count - 1;
    }
}

int ggml_sycl_fuse_moe_weighted_reduction(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL) {
        return 0;
    }

    ggml_sycl_moe_weighted_reduction_match match;
    if (!ggml_sycl_match_moe_weighted_reduction(cgraph, i, match)) {
        return 0;
    }

    const int output_idx = i + match.node_count - 1;
    if (!ggml_sycl_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
        return 0;
    }

    ggml_sycl_op_moe_weighted_reduction(ctx, match.experts, match.expert_scale, match.weights, match.dst);
    return match.node_count - 1;
}
