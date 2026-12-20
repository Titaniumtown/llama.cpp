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
    ok = test_moe_replay(sycl.get(), cpu.get(), 16, "moe_sched_replay") && ok;
    ok = test_reused_key_shape_change(sycl.get(), cpu.get()) && ok;

    if (ok) {
        printf("test-sycl-graph: all replay checks passed\n");
    }
    return ok ? 0 : 1;
}
