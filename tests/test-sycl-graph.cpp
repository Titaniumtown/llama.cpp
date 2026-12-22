// Checks SYCL graph recording, cached replay, and buffer-pointer updates under
// GGML_SYCL_ENABLE_GRAPH=1 with updated activation and routing inputs.
//
// Build and run without a model:
//   cmake -B build && cmake --build build --target test-sycl-graph && ./build/bin/test-sycl-graph

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void set_env_if_unset(const char * key, const char * val) {
#ifdef _WIN32
    if (std::getenv(key) == nullptr) {
        _putenv_s(key, val);
    }
#else
    setenv(key, val, 0);
#endif
}

static std::vector<float> make_floats(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static void init_quantized(ggml_tensor * t, uint32_t seed) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::vector<float> src = make_floats((size_t) ne0 * nrows, seed);
    std::vector<uint8_t> q(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), (ggml_fp16_t *) q.data(), ne0 * nrows);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src.data(), (ggml_bf16_t *) q.data(), ne0 * nrows);
    } else if (ggml_is_quantized(t->type)) {
        ggml_quantize_chunk(t->type, src.data(), q.data(), 0, nrows, ne0, nullptr);
    } else {
        std::memcpy(q.data(), src.data(), q.size());
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static double compute_nmse(const float * a, const float * b, size_t n) {
    double mse = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        const double d = (double) a[i] - (double) b[i];
        mse += d * d;
        norm += (double) b[i] * (double) b[i];
    }
    return norm > 0.0 ? mse / norm : mse;
}

static uint64_t get_sycl_fusion_fires(ggml_backend_t sycl, const char * site) {
    using fn_t = uint64_t (*)(const char *);
    if (auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(sycl))) {
        if (auto * fn = (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_get_fusion_fires")) {
            return fn(site);
        }
    }
    return 0;
}

static bool check_outputs(const char * label, int iter, ggml_tensor * out_sycl, ggml_tensor * out_cpu, double max_nmse) {
    const size_t n = ggml_nelements(out_sycl);
    std::vector<float> v_sycl(n), v_cpu(n);
    ggml_backend_tensor_get(out_sycl, v_sycl.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(out_cpu, v_cpu.data(), 0, n * sizeof(float));
    const double err = compute_nmse(v_sycl.data(), v_cpu.data(), n);
    if (!std::isfinite(err) || err > max_nmse) {
        fprintf(stderr, "FAIL %s iter=%d: NMSE=%.9f > %.9f\n", label, iter, err, max_nmse);
        return false;
    }
    return true;
}

static bool test_dense_chain_replay(ggml_backend_t sycl, ggml_backend_t cpu) {
    constexpr int64_t k = 512;
    constexpr int64_t m = 256;
    constexpr int64_t n = 1;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, k, m);
    ggml_set_name(w, "w");
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_set_name(x, "x");
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, m, n);
    ggml_set_name(b, "bias");

    ggml_tensor * x_norm = ggml_rms_norm(ctx.get(), x, 1e-5f);
    ggml_tensor * mm = ggml_mul_mat(ctx.get(), w, x_norm);
    ggml_tensor * out = ggml_add(ctx.get(), mm, b);
    ggml_set_name(out, "out");

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    if (!buf) {
        return false;
    }

    init_quantized(w, 100);
    {
        auto x0 = make_floats((size_t) k * n, 1);
        auto b0 = make_floats((size_t) m * n, 2);
        ggml_backend_tensor_set(x, x0.data(), 0, x0.size() * sizeof(float));
        ggml_backend_tensor_set(b, b0.data(), 0, b0.size() * sizeof(float));
    }

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_x = ggml_graph_node(copy.graph, 0)->src[0];
    ggml_tensor * cpu_b = ggml_graph_node(copy.graph, 2)->src[1];
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, 2);

    bool ok = true;
    for (int iter = 0; iter < 6 && ok; ++iter) {
        if (iter > 0) {
            auto xi = make_floats((size_t) k * n, 10u + (uint32_t) iter * 2u);
            auto bi = make_floats((size_t) m * n, 11u + (uint32_t) iter * 2u);
            ggml_backend_tensor_set(x, xi.data(), 0, xi.size() * sizeof(float));
            ggml_backend_tensor_set(cpu_x, xi.data(), 0, xi.size() * sizeof(float));
            ggml_backend_tensor_set(b, bi.data(), 0, bi.size() * sizeof(float));
            ggml_backend_tensor_set(cpu_b, bi.data(), 0, bi.size() * sizeof(float));
        }
        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs("dense_chain_replay", iter, out, cpu_out, 5e-4);
    }

    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_pointer_update_replay(ggml_backend_t sycl, ggml_backend_t cpu) {
    constexpr int64_t k = 512;
    constexpr int64_t m = 256;
    constexpr int64_t n = 1;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_context_ptr ctx_alt0(ggml_init(params));
    ggml_context_ptr ctx_alt1(ggml_init(params));

    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_tensor * x0 = ggml_new_tensor_2d(ctx_alt0.get(), GGML_TYPE_F32, k, n);
    ggml_tensor * x1 = ggml_new_tensor_2d(ctx_alt1.get(), GGML_TYPE_F32, k, n);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    ggml_backend_buffer_ptr buf0(ggml_backend_alloc_ctx_tensors(ctx_alt0.get(), sycl));
    ggml_backend_buffer_ptr buf1(ggml_backend_alloc_ctx_tensors(ctx_alt1.get(), sycl));
    if (!buf || !buf0 || !buf1) {
        return false;
    }

    init_quantized(w, 200);
    {
        auto init_x = make_floats((size_t) k * n, 201);
        ggml_backend_tensor_set(x, init_x.data(), 0, init_x.size() * sizeof(float));
    }

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, 0);
    ggml_tensor * cpu_x = cpu_out->src[1];
    void * const orig_x_data = x->data;

    bool ok = true;
    for (int iter = 0; iter < 8 && ok; ++iter) {
        const bool use_alt1 = (iter >= 3 && iter <= 5);
        ggml_tensor * active_x = use_alt1 ? x1 : x0;
        auto xi = make_floats((size_t) k * n, 300u + (uint32_t) iter);
        ggml_backend_tensor_set(active_x, xi.data(), 0, xi.size() * sizeof(float));
        ggml_backend_tensor_set(cpu_x, xi.data(), 0, xi.size() * sizeof(float));
        x->data = active_x->data;

        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs("pointer_update_replay", iter, out, cpu_out, 5e-4);
    }

    x->data = orig_x_data;
    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_moe_replay(ggml_backend_t sycl, ggml_backend_t cpu, int64_t n, const char * label) {
    constexpr int n_mats = 8;
    constexpr int n_used = 2;
    constexpr int64_t m = 256;
    constexpr int64_t k = 512;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * as = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_K, k, m, n_mats);
    ggml_tensor * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, n_used, n);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n);
    ggml_tensor * out = ggml_mul_mat_id(ctx.get(), as, b, ids);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    if (!buf) {
        return false;
    }

    init_quantized(as, 400);
    auto fill_moe_inputs = [&](int iter, ggml_tensor * b_dst, ggml_tensor * ids_dst) {
        auto bi = make_floats((size_t) k * n_used * n, 500u + (uint32_t) iter);
        std::vector<int32_t> idv((size_t) n_used * n);
        for (int64_t row = 0; row < n; ++row) {
            if (row % 4 == 3) {
                idv[row * n_used + 0] = -1;
                idv[row * n_used + 1] = -1;
            } else {
                idv[row * n_used + 0] = (int32_t) ((row + iter) % n_mats);
                idv[row * n_used + 1] = (row % 2 == 0) ? -1 : (int32_t) ((row + iter + 3) % n_mats);
            }
        }
        ggml_backend_tensor_set(b_dst, bi.data(), 0, bi.size() * sizeof(float));
        ggml_backend_tensor_set(ids_dst, idv.data(), 0, idv.size() * sizeof(int32_t));
    };

    fill_moe_inputs(0, b, ids);
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, 0);

    bool ok = true;
    for (int iter = 0; iter < 5 && ok; ++iter) {
        if (iter > 0) {
            fill_moe_inputs(iter, b, ids);
            fill_moe_inputs(iter, cpu_out->src[1], cpu_out->src[2]);
        }
        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs(label, iter, out, cpu_out, 5e-4);
    }

    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_moe_glu_replay(ggml_backend_t sycl, ggml_backend_t cpu, int64_t n, const char * label) {
    constexpr int n_mats = 8;
    constexpr int n_used = 4;
    constexpr int64_t m = 256;
    constexpr int64_t k = 512;

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 24 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * wg   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_IQ3_S, k, m, n_mats);
    ggml_tensor * wu   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_IQ3_S, k, m, n_mats);
    ggml_tensor * b    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, 1, n);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n);
    ggml_tensor * gate = ggml_mul_mat_id(ctx.get(), wg, b, ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx.get(), wu, b, ids);
    ggml_tensor * out  = ggml_swiglu_split(ctx.get(), gate, up);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    if (!buf) {
        return false;
    }

    init_quantized(wg, 600);
    init_quantized(wu, 601);
    auto fill_inputs = [&](int iter, ggml_tensor * b_dst, ggml_tensor * ids_dst) {
        auto bi = make_floats((size_t) k * n, 650u + (uint32_t) iter);
        std::vector<int32_t> idv((size_t) n_used * n);
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t s = 0; s < n_used; ++s) {
                idv[row * n_used + s] = (s == n_used - 1 && (row + iter) % 2 == 0)
                    ? -1
                    : (int32_t) ((row * 3 + s + iter) % n_mats);
            }
        }
        ggml_backend_tensor_set(b_dst, bi.data(), 0, bi.size() * sizeof(float));
        ggml_backend_tensor_set(ids_dst, idv.data(), 0, idv.size() * sizeof(int32_t));
    };

    fill_inputs(0, b, ids);
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out  = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    ggml_tensor * cpu_gate = cpu_out->src[0];
    ggml_tensor * cpu_b    = cpu_gate->src[1];
    ggml_tensor * cpu_ids  = cpu_gate->src[2];

    bool ok = true;
    for (int iter = 0; iter < 5 && ok; ++iter) {
        if (iter > 0) {
            fill_inputs(iter, b, ids);
            fill_inputs(iter, cpu_b, cpu_ids);
        }
        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs(label, iter, out, cpu_out, 5e-3);
    }

    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_reused_key_shape_change(ggml_backend_t sycl, ggml_backend_t cpu) {
    struct case_cfg {
        ggml_type type_a;
        int64_t   ne11;
        const char * label;
    };
    const case_cfg cases[] = {
        { GGML_TYPE_Q4_0,  4, "q4_0_b0" },
        { GGML_TYPE_Q4_0,  1, "q4_0_b1" },
        { GGML_TYPE_Q8_0,  1, "q8_0_b1" },
    };
    const size_t mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> mem(mem_size);
    const ggml_tensor * first_node = nullptr;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        std::fill(mem.begin(), mem.end(), 0);
        ggml_init_params params = {
            /* .mem_size = */ mem_size,
            /* .mem_base = */ mem.data(),
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params));

        constexpr int n_mats = 8;
        constexpr int n_used = 4;
        constexpr int64_t m = 128;
        constexpr int64_t n = 2;
        constexpr int64_t k = 768;

        ggml_tensor * as  = ggml_new_tensor_3d(ctx.get(), c.type_a, k, m, n_mats);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, c.ne11, n);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n);
        ggml_tensor * out = ggml_mul_mat_id(ctx.get(), as, b, ids);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        if (ci == 0) {
            first_node = ggml_graph_node(gf, 0);
        } else if (ggml_graph_node(gf, 0) != first_node) {
            fprintf(stderr, "test-sycl-graph: expected reused nodes[0] pointer in case %s\n", c.label);
            return false;
        }

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
        if (!buf) {
            return false;
        }

        init_quantized(as, 700u + (uint32_t) ci);
        auto fill_inputs = [&](int iter, ggml_tensor * b_dst, ggml_tensor * ids_dst) {
            auto bi = make_floats((size_t) k * c.ne11 * n, 800u + (uint32_t) (ci * 16 + iter));
            std::vector<int32_t> idv((size_t) n_used * n);
            for (int64_t row = 0; row < n; ++row) {
                for (int64_t s = 0; s < n_used; ++s) {
                    idv[row * n_used + s] = (int32_t) ((row * 3 + s + iter) % n_mats);
                }
            }
            ggml_backend_tensor_set(b_dst, bi.data(), 0, bi.size() * sizeof(float));
            ggml_backend_tensor_set(ids_dst, idv.data(), 0, idv.size() * sizeof(int32_t));
        };

        fill_inputs(0, b, ids);
        struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
        if (!copy.buffer) {
            return false;
        }
        ggml_tensor * cpu_out = ggml_graph_node(copy.graph, 0);

        for (int iter = 0; iter < 5; ++iter) {
            if (iter > 0) {
                fill_inputs(iter, b, ids);
                fill_inputs(iter, cpu_out->src[1], cpu_out->src[2]);
            }
            if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
                ggml_backend_graph_copy_free(copy);
                return false;
            }
            if (!check_outputs(c.label, iter, out, cpu_out, 5e-4)) {
                ggml_backend_graph_copy_free(copy);
                return false;
            }
        }
        ggml_backend_graph_copy_free(copy);
    }
    return true;
}

static bool test_bf16_replay(ggml_backend_t sycl, ggml_backend_t cpu,
                             int64_t m, int64_t n, int64_t k,
                             ggml_type src1_type, bool misalign_w, const char * label) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_context_ptr ctx_alt0(ggml_init(params));
    ggml_context_ptr ctx_alt1(ggml_init(params));

    ggml_tensor * w_store = misalign_w
        ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_BF16, m * k + 1)
        : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, k, m);
    ggml_tensor * w = misalign_w
        ? ggml_view_2d(ctx.get(), w_store, k, m, (size_t) k * sizeof(uint16_t), sizeof(uint16_t))
        : w_store;
    ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), src1_type, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_tensor * x0 = ggml_new_tensor_2d(ctx_alt0.get(), src1_type, k, n);
    ggml_tensor * x1 = ggml_new_tensor_2d(ctx_alt1.get(), src1_type, k, n);

    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(sycl), out)) {
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    ggml_backend_buffer_ptr buf0(ggml_backend_alloc_ctx_tensors(ctx_alt0.get(), sycl));
    ggml_backend_buffer_ptr buf1(ggml_backend_alloc_ctx_tensors(ctx_alt1.get(), sycl));
    if (!buf || !buf0 || !buf1) {
        return false;
    }

    init_quantized(w_store, 900);
    init_quantized(x, 901);

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, -1);
    ggml_tensor * cpu_x = cpu_out->src[1];
    void * const orig_x_data = x->data;

    bool ok = true;
    for (int iter = 0; iter < 8 && ok; ++iter) {
        const bool use_alt1 = (iter >= 3 && iter <= 5);
        ggml_tensor * active_x = use_alt1 ? x1 : x0;
        const uint32_t seed = 920u + (uint32_t) iter;
        init_quantized(active_x, seed);
        init_quantized(cpu_x, seed);
        x->data = active_x->data;

        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs(label, iter, out, cpu_out, 5e-4);
    }

    x->data = orig_x_data;
    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_batched_bf16_replay(ggml_backend_t sycl, ggml_backend_t cpu,
                                     int64_t m, int64_t n, int64_t k,
                                     int64_t batches_a, int64_t batches_b,
                                     ggml_type src1_type, bool misalign_w, const char * label) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_context_ptr ctx_alt0(ggml_init(params));
    ggml_context_ptr ctx_alt1(ggml_init(params));

    ggml_tensor * w_store = misalign_w
        ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_BF16, batches_a * m * k + 1)
        : ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, k, m, batches_a);
    ggml_tensor * w = misalign_w
        ? ggml_view_3d(ctx.get(), w_store, k, m, batches_a,
                       (size_t) k * sizeof(uint16_t),
                       (size_t) m * k * sizeof(uint16_t),
                       sizeof(uint16_t))
        : w_store;
    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), src1_type, k, n, batches_b);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_tensor * x0 = ggml_new_tensor_3d(ctx_alt0.get(), src1_type, k, n, batches_b);
    ggml_tensor * x1 = ggml_new_tensor_3d(ctx_alt1.get(), src1_type, k, n, batches_b);

    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(sycl), out)) {
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    ggml_backend_buffer_ptr buf0(ggml_backend_alloc_ctx_tensors(ctx_alt0.get(), sycl));
    ggml_backend_buffer_ptr buf1(ggml_backend_alloc_ctx_tensors(ctx_alt1.get(), sycl));
    if (!buf || !buf0 || !buf1) {
        return false;
    }

    init_quantized(w_store, 950);
    init_quantized(x, 951);

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, -1);
    ggml_tensor * cpu_x = cpu_out->src[1];
    void * const orig_x_data = x->data;

    bool ok = true;
    for (int iter = 0; iter < 8 && ok; ++iter) {
        const bool use_alt1 = (iter >= 3 && iter <= 5);
        ggml_tensor * active_x = use_alt1 ? x1 : x0;
        const uint32_t seed = 960u + (uint32_t) iter;
        init_quantized(active_x, seed);
        init_quantized(cpu_x, seed);
        x->data = active_x->data;

        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ok = check_outputs(label, iter, out, cpu_out, 5e-4);
    }

    x->data = orig_x_data;
    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool test_bf16_row_limit_replay(ggml_backend_t sycl, ggml_backend_t cpu,
                                       int64_t m, int64_t n, int64_t k,
                                       int64_t batches, int32_t limit, const char * label) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_context_ptr ctx_alt0(ggml_init(params));
    ggml_context_ptr ctx_alt1(ggml_init(params));

    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, k, m, batches);
    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, n, batches);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_mul_mat_set_row_limit(out, limit);
    ggml_tensor * x0 = ggml_new_tensor_3d(ctx_alt0.get(), GGML_TYPE_F32, k, n, batches);
    ggml_tensor * x1 = ggml_new_tensor_3d(ctx_alt1.get(), GGML_TYPE_F32, k, n, batches);

    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(sycl), out)) {
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    ggml_backend_buffer_ptr buf0(ggml_backend_alloc_ctx_tensors(ctx_alt0.get(), sycl));
    ggml_backend_buffer_ptr buf1(ggml_backend_alloc_ctx_tensors(ctx_alt1.get(), sycl));
    if (!buf || !buf0 || !buf1) {
        return false;
    }

    init_quantized(w, 970);
    init_quantized(x, 971);

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, -1);
    ggml_tensor * cpu_x = cpu_out->src[1];
    void * const orig_x_data = x->data;

    bool ok = true;
    const size_t total = ggml_nelements(out);
    const int64_t ncols_total = n * batches;
    std::vector<float> v_sycl(total), v_cpu(total);

    for (int iter = 0; iter < 8 && ok; ++iter) {
        const bool use_alt1 = (iter >= 3 && iter <= 5);
        ggml_tensor * active_x = use_alt1 ? x1 : x0;
        const uint32_t seed = 980u + (uint32_t) iter;
        init_quantized(active_x, seed);
        init_quantized(cpu_x, seed);
        x->data = active_x->data;

        if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }

        ggml_backend_tensor_get(out, v_sycl.data(), 0, total * sizeof(float));
        ggml_backend_tensor_get(cpu_out, v_cpu.data(), 0, total * sizeof(float));

        double mse = 0.0;
        double norm = 0.0;
        for (int64_t c = 0; c < ncols_total && ok; ++c) {
            const int64_t base = c * m;
            for (int64_t r = 0; r < limit; ++r) {
                const float a = v_sycl[base + r];
                const float b = v_cpu[base + r];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    fprintf(stderr, "FAIL %s iter=%d: non-finite live row (%lld, %lld)\n",
                            label, iter, (long long) c, (long long) r);
                    ok = false;
                    break;
                }
                const double d = (double) a - (double) b;
                mse += d * d;
                norm += (double) b * (double) b;
            }
            for (int64_t r = limit; r < m && ok; ++r) {
                const float a = v_sycl[base + r];
                if (!(std::isinf(a) && a < 0.0f)) {
                    fprintf(stderr, "FAIL %s iter=%d: tail row (%lld, %lld)=%.6g expected -inf\n",
                            label, iter, (long long) c, (long long) r, a);
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            const double err = norm > 0.0 ? mse / norm : mse;
            if (!std::isfinite(err) || err > 5e-4) {
                fprintf(stderr, "FAIL %s iter=%d: NMSE=%.9f > 5e-4\n", label, iter, err);
                ok = false;
            }
        }
    }

    x->data = orig_x_data;
    ggml_backend_graph_copy_free(copy);
    return ok;
}

// after a pointer change the backend runs this many calls eagerly, then records and replays
static int graph_record_threshold() {
    const char * s = std::getenv("GGML_SYCL_GRAPH_RECORD_THRESHOLD");
    const int    t = s != nullptr ? std::atoi(s) : 8;
    return t < 1 ? 1 : t;
}

// src1 alternates between an aligned and a misaligned buffer, which moves the BF16 kernels between
// their vec16 and strided summation orders. At each address the first call is eager and the last two
// record and replay; the replayed output must equal that address's eager output bit for bit.
static bool test_bf16_eager_replay_bitwise(ggml_backend_t sycl, ggml_backend_t cpu,
                                           int64_t m, int64_t n, int64_t k,
                                           int64_t batches_a, int64_t batches_b,
                                           ggml_type src1_type, int32_t row_limit,
                                           const char * label) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_context_ptr ctx_alt0(ggml_init(params));
    ggml_context_ptr ctx_alt1(ggml_init(params));

    ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, k, m, batches_a);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx.get(), src1_type, k, n, batches_b);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    if (row_limit > 0) {
        ggml_mul_mat_set_row_limit(out, row_limit);
    }
    ggml_tensor * x0  = ggml_new_tensor_3d(ctx_alt0.get(), src1_type, k, n, batches_b);
    ggml_tensor * x1_store = ggml_new_tensor_1d(ctx_alt1.get(), src1_type, k * n * batches_b + 1);
    ggml_tensor * x1  = ggml_view_3d(ctx_alt1.get(), x1_store, k, n, batches_b, x->nb[1], x->nb[2],
                                     ggml_type_size(src1_type));

    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(sycl), out)) {
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    ggml_backend_buffer_ptr buf0(ggml_backend_alloc_ctx_tensors(ctx_alt0.get(), sycl));
    ggml_backend_buffer_ptr buf1(ggml_backend_alloc_ctx_tensors(ctx_alt1.get(), sycl));
    if (!buf || !buf0 || !buf1) {
        return false;
    }
    if (((uintptr_t) x0->data & 15) != 0 || ((uintptr_t) x1->data & 15) == 0) {
        fprintf(stderr, "FAIL %s: expected an aligned and a misaligned src1\n", label);
        return false;
    }

    init_quantized(w, 1000);
    init_quantized(x, 1001);

    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
    if (!copy.buffer) {
        return false;
    }
    ggml_tensor * cpu_out = ggml_graph_node(copy.graph, -1);
    ggml_tensor * cpu_x   = cpu_out->src[1];
    void * const  orig_x_data = x->data;

    const int    calls = graph_record_threshold() + 2;
    const size_t total = ggml_nelements(out);
    std::vector<float> poison(total, -12345.0f), eager(total), got(total), v_cpu(total);

    bool ok = true;
    for (int round = 0; round < 6 && ok; ++round) {
        ggml_tensor *  active = (round % 2 == 0) ? x0 : x1;
        const uint32_t seed   = 1010u + (uint32_t) round;
        init_quantized(active, seed);
        init_quantized(cpu_x, seed);
        x->data = active->data;

        for (int call = 0; call < calls && ok; ++call) {
            ggml_backend_tensor_set(out, poison.data(), 0, total * sizeof(float));
            if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            std::vector<float> & dst = call == 0 ? eager : got;
            ggml_backend_tensor_get(out, dst.data(), 0, total * sizeof(float));
            if (call > 0 && std::memcmp(eager.data(), got.data(), total * sizeof(float)) != 0) {
                size_t diff = 0, first = total;
                for (size_t i = 0; i < total; ++i) {
                    if (std::memcmp(&eager[i], &got[i], sizeof(float)) != 0) {
                        first = first == total ? i : first;
                        ++diff;
                    }
                }
                fprintf(stderr, "FAIL %s round=%d call=%d: %zu of %zu values differ from eager, first [%zu] %.9g vs %.9g\n",
                        label, round, call, diff, total, first, eager[first], got[first]);
                ok = false;
            }
        }
        if (ok) {
            if (ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
                ok = false;
            } else if (row_limit <= 0) {
                ok = check_outputs(label, round, out, cpu_out, 5e-4);
            } else {
                ggml_backend_tensor_get(cpu_out, v_cpu.data(), 0, total * sizeof(float));
                double mse = 0.0, norm = 0.0;
                const int64_t ncols_total = n * batches_b;
                for (int64_t c = 0; c < ncols_total && ok; ++c) {
                    const int64_t base = c * m;
                    for (int64_t r = 0; r < row_limit; ++r) {
                        const float a = got[base + r];
                        const float b = v_cpu[base + r];
                        if (!std::isfinite(a) || !std::isfinite(b)) {
                            fprintf(stderr, "FAIL %s round=%d: non-finite live row (%lld, %lld)\n",
                                    label, round, (long long) c, (long long) r);
                            ok = false;
                            break;
                        }
                        const double d = (double) a - (double) b;
                        mse += d * d;
                        norm += (double) b * (double) b;
                    }
                    for (int64_t r = row_limit; r < m && ok; ++r) {
                        if (!(std::isinf(got[base + r]) && got[base + r] < 0.0f)) {
                            fprintf(stderr, "FAIL %s round=%d: tail row (%lld, %lld)=%.6g expected -inf\n",
                                    label, round, (long long) c, (long long) r, got[base + r]);
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    const double err = norm > 0.0 ? mse / norm : mse;
                    if (!std::isfinite(err) || err > 5e-4) {
                        fprintf(stderr, "FAIL %s round=%d: NMSE=%.9f > 5e-4\n", label, round, err);
                        ok = false;
                    }
                }
            }
        }
    }

    x->data = orig_x_data;
    ggml_backend_graph_copy_free(copy);
    return ok;
}

static bool warm_sycl_weight(ggml_backend_t sycl, ggml_tensor * w) {
    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * x   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[0], 1);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_cgraph * gf  = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
    if (!buf) {
        return false;
    }
    std::vector<float> zeros((size_t) w->ne[0], 0.0f);
    ggml_backend_tensor_set(x, zeros.data(), 0, zeros.size() * sizeof(float));
    return ggml_backend_graph_compute(sycl, gf) == GGML_STATUS_SUCCESS;
}

// Covers self-reading glu-epi q8 emission into src1_q8_ext_buf:
//   1. ext allocation + replay (case A, n_ff=512),
//   2. eager ext growth + exec_graph invalidation + re-recording of A (case B, n_ff=1024),
//   3. un-prewarmed ext growth across lazy reorder (GRAPH=0) and Pass-1 pre-reorder + re-record (GRAPH=1) (case C, n_ff=2048),
//   4. chained glu-epi reading ext so mmvq_glu_epi_q8_target must decline (case D, n_ff2=4096).
static bool test_glu_epi_ext_growth_replay(ggml_backend_t sycl, ggml_backend_t cpu) {
    const char * graph_env    = std::getenv("GGML_SYCL_ENABLE_GRAPH");
    const bool   graph_enable = graph_env == nullptr || std::atoi(graph_env) != 0;

    struct glu_epi_case {
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_cgraph *           gf      = nullptr;
        ggml_tensor *           x       = nullptr;
        ggml_tensor *           w_up    = nullptr;
        ggml_tensor *           out     = nullptr;
        struct ggml_backend_graph_copy copy = {};
        ggml_tensor *           cpu_x   = nullptr;
        ggml_tensor *           cpu_out = nullptr;
        int64_t                 n_embd  = 0;
        uint32_t                seed    = 0;

        ~glu_epi_case() {
            if (copy.buffer != nullptr) {
                ggml_backend_graph_copy_free(copy);
            }
        }

        bool init(ggml_backend_t sycl_be, ggml_backend_t cpu_be, int64_t embd, int64_t n_ff,
                  bool pre_warm_up, uint32_t seed_base) {
            n_embd = embd;
            seed   = seed_base;
            ggml_init_params params = {
                /* .mem_size = */ ggml_tensor_overhead() * 24 + ggml_graph_overhead(),
                /* .mem_base = */ nullptr,
                /* .no_alloc = */ true,
            };
            ctx.reset(ggml_init(params));
            ggml_tensor * w_gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_embd, n_ff);
            w_up                 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, n_embd, n_ff);
            ggml_tensor * w_down = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_ff, n_embd);
            x                    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, 1);

            ggml_tensor * gate = ggml_mul_mat(ctx.get(), w_gate, x);
            ggml_tensor * up   = ggml_mul_mat(ctx.get(), w_up, x);
            ggml_tensor * glu  = ggml_swiglu_split(ctx.get(), gate, up);
            out                = ggml_mul_mat(ctx.get(), w_down, glu);

            gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, out);
            buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl_be));
            if (!buf) {
                return false;
            }
            init_quantized(w_gate, seed_base);
            init_quantized(w_up, seed_base + 1);
            init_quantized(w_down, seed_base + 2);
            auto xv = make_floats((size_t) n_embd, seed_base + 10);
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));

            copy = ggml_backend_graph_copy(cpu_be, gf);
            if (!copy.buffer) {
                return false;
            }
            const int n_nodes = ggml_graph_n_nodes(copy.graph);
            cpu_out           = ggml_graph_node(copy.graph, n_nodes - 1);
            cpu_x             = ggml_graph_node(copy.graph, 0)->src[1];
            return !pre_warm_up || warm_sycl_weight(sycl_be, w_up);
        }

        bool step(ggml_backend_t sycl_be, ggml_backend_t cpu_be, const char * label, int iter,
                  uint64_t * d_glu_epi = nullptr, uint64_t * d_q8_emit = nullptr,
                  uint64_t * d_q8_hit = nullptr) {
            if (iter > 0) {
                auto xv = make_floats((size_t) n_embd, seed + 10u + (uint32_t) iter);
                ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(cpu_x, xv.data(), 0, xv.size() * sizeof(float));
            }
            const uint64_t e0 = get_sycl_fusion_fires(sycl_be, "glu_epi");
            const uint64_t q0 = get_sycl_fusion_fires(sycl_be, "q8_emit");
            const uint64_t h0 = get_sycl_fusion_fires(sycl_be, "src1_q8_hit");
            if (ggml_backend_graph_compute(sycl_be, gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(cpu_be, copy.graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            if (d_glu_epi) { *d_glu_epi = get_sycl_fusion_fires(sycl_be, "glu_epi") - e0; }
            if (d_q8_emit) { *d_q8_emit = get_sycl_fusion_fires(sycl_be, "q8_emit") - q0; }
            if (d_q8_hit)  { *d_q8_hit  = get_sycl_fusion_fires(sycl_be, "src1_q8_hit") - h0; }
            return check_outputs(label, iter, out, cpu_out, 2e-3);
        }
    };

    glu_epi_case case_a, case_b, case_c;
    if (!case_a.init(sycl, cpu, 512, 512, /*pre_warm_up=*/true, 1100) ||
        !case_b.init(sycl, cpu, 512, 1024, /*pre_warm_up=*/true, 1200) ||
        !case_c.init(sycl, cpu, 512, 2048, /*pre_warm_up=*/false, 1300)) {
        return false;
    }

    // Phase 1: initial ext allocation, record, and replay on case A.
    for (int iter = 0; iter < 3; ++iter) {
        uint64_t de = 0, dq = 0, dh = 0;
        if (!case_a.step(sycl, cpu, "glu_epi_ext_a", iter, &de, &dq, &dh)) {
            return false;
        }
        if (iter == 0 && (de < 1 || dq < 1 || dh < 2)) {
            fprintf(stderr, "FAIL glu_epi_ext_a iter=0: glu_epi=%llu q8_emit=%llu src1_q8_hit=%llu\n",
                    (unsigned long long) de, (unsigned long long) dq, (unsigned long long) dh);
            return false;
        }
    }

    // Phase 2: eager ext growth on case B must invalidate A's exec_graph; A then re-records cleanly.
    for (int iter = 0; iter < 3; ++iter) {
        uint64_t de = 0, dq = 0, dh = 0;
        if (!case_b.step(sycl, cpu, "glu_epi_ext_b", iter, &de, &dq, &dh)) {
            return false;
        }
        if (iter == 0 && (de < 1 || dq < 1 || dh < 2)) {
            fprintf(stderr, "FAIL glu_epi_ext_b iter=0: glu_epi=%llu q8_emit=%llu src1_q8_hit=%llu\n",
                    (unsigned long long) de, (unsigned long long) dq, (unsigned long long) dh);
            return false;
        }
    }
    for (int iter = 3; iter < 6; ++iter) {
        if (!case_a.step(sycl, cpu, "glu_epi_ext_a_rerecord", iter)) {
            return false;
        }
    }

    // Phase 3: case C (un-prewarmed w_up, n_ff=2048 > ext_cap). With graphs off, iter 0 lazily
    // reorders w_up unfused and iter 1 grows ext eagerly. With graphs on, check_graph_compatibility
    // pre-reorders w_up before iter 0 so iter 0 grows ext eagerly, iter 1 records, and case B
    // must re-record cleanly after ext grew.
    for (int iter = 0; iter < 4; ++iter) {
        uint64_t de = 0, dq = 0, dh = 0;
        if (!case_c.step(sycl, cpu, "glu_epi_ext_c_grow", iter, &de, &dq, &dh)) {
            return false;
        }
        if (iter == 0) {
            if (!graph_enable && de != 0) {
                fprintf(stderr, "FAIL glu_epi_ext_c iter=0: expected lazy pre-reorder glu_epi=0, got %llu\n",
                        (unsigned long long) de);
                return false;
            }
            if (graph_enable && (de != 1 || dq < 1 || dh < 2)) {
                fprintf(stderr, "FAIL glu_epi_ext_c iter=0: glu_epi=%llu q8_emit=%llu src1_q8_hit=%llu\n",
                        (unsigned long long) de, (unsigned long long) dq, (unsigned long long) dh);
                return false;
            }
        }
        if (iter == 1 && (de != 1 || dq < 1 || dh < 2)) {
            fprintf(stderr, "FAIL glu_epi_ext_c iter=1: glu_epi=%llu q8_emit=%llu src1_q8_hit=%llu\n",
                    (unsigned long long) de, (unsigned long long) dq, (unsigned long long) dh);
            return false;
        }
    }
    for (int iter = 3; iter < 6; ++iter) {
        if (!case_b.step(sycl, cpu, "glu_epi_ext_b_rerecord", iter)) {
            return false;
        }
    }

    // Phase 4: chained glu_epi #1 -> mid -> glu_epi #2 where #2 reads ext and wants a larger ext.
    // mmvq_glu_epi_q8_target must decline #2's emit rather than racing or freeing ext before launch.
    {
        constexpr int64_t n_embd = 512;
        constexpr int64_t n_ff1  = 512;
        constexpr int64_t n_ff2  = 4096;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead() * 48 + ggml_graph_overhead(),
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };
        ggml_context_ptr ctx(ggml_init(params));

        ggml_tensor * x       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, 1);
        ggml_tensor * w_g1    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_embd, n_ff1);
        ggml_tensor * w_u1    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, n_embd, n_ff1);
        ggml_tensor * w_mid   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_ff1, n_embd);
        ggml_tensor * w_g2    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_ff1, n_ff2);
        ggml_tensor * w_u2    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, n_ff1, n_ff2);
        ggml_tensor * w_down2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, n_ff2, n_embd);

        ggml_tensor * g1    = ggml_mul_mat(ctx.get(), w_g1, x);
        ggml_tensor * u1    = ggml_mul_mat(ctx.get(), w_u1, x);
        ggml_tensor * glu1  = ggml_swiglu_split(ctx.get(), g1, u1);
        ggml_tensor * mid   = ggml_mul_mat(ctx.get(), w_mid, glu1);
        ggml_tensor * g2    = ggml_mul_mat(ctx.get(), w_g2, glu1);
        ggml_tensor * u2    = ggml_mul_mat(ctx.get(), w_u2, glu1);
        ggml_tensor * glu2  = ggml_swiglu_split(ctx.get(), g2, u2);
        ggml_tensor * down2 = ggml_mul_mat(ctx.get(), w_down2, glu2);
        ggml_tensor * out   = ggml_add(ctx.get(), mid, down2);

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), sycl));
        if (!buf) {
            return false;
        }
        init_quantized(w_g1, 1400);
        init_quantized(w_u1, 1401);
        init_quantized(w_mid, 1402);
        init_quantized(w_g2, 1403);
        init_quantized(w_u2, 1404);
        init_quantized(w_down2, 1405);
        // Scale inputs so two cascaded SwiGLUs stay well inside block_q8_1's fp16 scale/sum range.
        auto make_chain_x = [](size_t n, uint32_t seed) {
            auto v = make_floats(n, seed);
            for (float & f : v) {
                f *= 0.02f;
            }
            return v;
        };
        auto x0 = make_chain_x((size_t) n_embd, 1410);
        ggml_backend_tensor_set(x, x0.data(), 0, x0.size() * sizeof(float));

        struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(cpu, gf);
        if (!copy.buffer) {
            return false;
        }
        const int     n_nodes = ggml_graph_n_nodes(copy.graph);
        ggml_tensor * cpu_out = ggml_graph_node(copy.graph, n_nodes - 1);
        ggml_tensor * cpu_x   = ggml_graph_node(copy.graph, 0)->src[1];

        bool ok = warm_sycl_weight(sycl, w_u1) && warm_sycl_weight(sycl, w_u2);
        for (int iter = 0; iter < 4 && ok; ++iter) {
            if (iter > 0) {
                auto xv = make_chain_x((size_t) n_embd, 1410u + (uint32_t) iter);
                ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(cpu_x, xv.data(), 0, xv.size() * sizeof(float));
            }
            const uint64_t e0 = get_sycl_fusion_fires(sycl, "glu_epi");
            const uint64_t q0 = get_sycl_fusion_fires(sycl, "q8_emit");
            const uint64_t h0 = get_sycl_fusion_fires(sycl, "src1_q8_hit");
            if (ggml_backend_graph_compute(sycl, gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(cpu, copy.graph) != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (iter == 0) {
                const uint64_t de = get_sycl_fusion_fires(sycl, "glu_epi") - e0;
                const uint64_t dq = get_sycl_fusion_fires(sycl, "q8_emit") - q0;
                const uint64_t dh = get_sycl_fusion_fires(sycl, "src1_q8_hit") - h0;
                if (de != 2 || dq != 1 || dh < 3) {
                    fprintf(stderr, "FAIL glu_epi_ext_chain iter=0: glu_epi=%llu q8_emit=%llu src1_q8_hit=%llu\n",
                            (unsigned long long) de, (unsigned long long) dq, (unsigned long long) dh);
                    ok = false;
                    break;
                }
            }
            ok = check_outputs("glu_epi_ext_chain", iter, out, cpu_out, 5e-3);
        }
        ggml_backend_graph_copy_free(copy);
        if (!ok) {
            return false;
        }
    }

    return true;
}

int main() {
    set_env_if_unset("GGML_SYCL_ENABLE_GRAPH", "1");
    set_env_if_unset("GGML_SYCL_GRAPH_RECORD_THRESHOLD", "1");
    ggml_backend_load_all();

    ggml_backend_dev_t sycl_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            std::strcmp(ggml_backend_reg_name(reg), "SYCL") == 0) {
            sycl_dev = dev;
            break;
        }
    }
    if (sycl_dev == nullptr) {
        printf("test-sycl-graph: no SYCL GPU device found, skipping\n");
        return 0;
    }

    ggml_backend_ptr sycl(ggml_backend_dev_init(sycl_dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!sycl || !cpu) {
        fprintf(stderr, "test-sycl-graph: failed to initialize backends\n");
        return 1;
    }

    using ggml_backend_cpu_set_use_ref_t = void (*)(ggml_backend_t, bool);
    if (auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()))) {
        if (auto * fn = (ggml_backend_cpu_set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref")) {
            fn(cpu.get(), true);
        }
    }

    bool ok = true;
    ok = test_dense_chain_replay(sycl.get(), cpu.get()) && ok;
    ok = test_pointer_update_replay(sycl.get(), cpu.get()) && ok;
    ok = test_moe_replay(sycl.get(), cpu.get(), 4, "moe_mmvq_replay") && ok;
    ok = test_moe_glu_replay(sycl.get(), cpu.get(), 3, "moe_mmvq_glu_replay") && ok;
    ok = test_moe_replay(sycl.get(), cpu.get(), 16, "moe_sched_replay") && ok;
    ok = test_reused_key_shape_change(sycl.get(), cpu.get()) && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 256, 3, 512, GGML_TYPE_F32, false, "bf16_sg_replay") && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 64, 6, 2048, GGML_TYPE_F32, false, "bf16_wg_replay") && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 256, 3, 512, GGML_TYPE_BF16, false, "bf16_src1_bf16_sg_replay") && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 64, 6, 2048, GGML_TYPE_BF16, false, "bf16_src1_bf16_wg_replay") && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 256, 3, 517, GGML_TYPE_F32, false, "bf16_odd_k_replay") && ok;
    ok = test_bf16_replay(sycl.get(), cpu.get(), 256, 3, 512, GGML_TYPE_F32, true, "bf16_misalign_replay") && ok;
    ok = test_batched_bf16_replay(sycl.get(), cpu.get(), 1, 3, 4, 256, 256, GGML_TYPE_F32, false, "bf16_batched_small_k_replay") && ok;
    ok = test_batched_bf16_replay(sycl.get(), cpu.get(), 8, 3, 33, 4, 4, GGML_TYPE_F32, false, "bf16_batched_odd_sg_replay") && ok;
    ok = test_batched_bf16_replay(sycl.get(), cpu.get(), 8, 3, 32, 4, 4, GGML_TYPE_F32, true, "bf16_batched_misalign_sg_replay") && ok;
    ok = test_batched_bf16_replay(sycl.get(), cpu.get(), 8, 3, 32, 2, 6, GGML_TYPE_BF16, false, "bf16_batched_bcast_bf16_replay") && ok;
    ok = test_bf16_row_limit_replay(sycl.get(), cpu.get(), 1024, 3, 512, 1, 300, "bf16_row_limit_sg_replay") && ok;
    ok = test_bf16_row_limit_replay(sycl.get(), cpu.get(), 256, 6, 2048, 1, 120, "bf16_row_limit_wg_replay") && ok;
    ok = test_bf16_row_limit_replay(sycl.get(), cpu.get(), 64, 3, 32, 4, 20, "bf16_row_limit_batched_sg_replay") && ok;
    ok = test_bf16_row_limit_replay(sycl.get(), cpu.get(), 64, 3, 4, 4, 20, "bf16_row_limit_batched_small_k_replay") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 512, 1, 1024, 1, 1, GGML_TYPE_F32, 0, "bf16_bitwise_n1") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 256, 3, 512, 1, 1, GGML_TYPE_F32, 0, "bf16_bitwise_sg") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 64, 6, 2048, 1, 1, GGML_TYPE_F32, 0, "bf16_bitwise_wg") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 256, 3, 512, 1, 1, GGML_TYPE_BF16, 0, "bf16_bitwise_src1_bf16") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 8, 3, 64, 4, 4, GGML_TYPE_F32, 0, "bf16_bitwise_batched") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 8, 3, 64, 2, 6, GGML_TYPE_BF16, 0, "bf16_bitwise_batched_bcast") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 256, 6, 2048, 1, 1, GGML_TYPE_F32, 120, "bf16_bitwise_row_limit_wg") && ok;
    ok = test_bf16_eager_replay_bitwise(sycl.get(), cpu.get(), 64, 3, 32, 4, 4, GGML_TYPE_F32, 20, "bf16_bitwise_row_limit_batched") && ok;
    ok = test_glu_epi_ext_growth_replay(sycl.get(), cpu.get()) && ok;

    if (ok) {
        printf("test-sycl-graph: all replay checks passed\n");
    }
    return ok ? 0 : 1;
}
