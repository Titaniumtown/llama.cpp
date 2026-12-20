#pragma once

// Pure integer arithmetic core for llama-server hardware energy attribution.
// Zero STL / heap dependencies so bounded model checkers (CBMC) can verify
// 64/128-bit overflow safety, exact conservation, quota bounds, and dummy immunity.

#include <cstddef>
#include <cstdint>

enum energy_phase : uint8_t {
    ENERGY_PHASE_PROMPT  = 0,
    ENERGY_PHASE_PREDICT = 1,
};

struct energy_model_params {
    // Shared per-step base/weight-read energy in microjoules (read once per batch).
    uint64_t e0_uj = 2500000ULL;
    // Private marginal compute/MoE energy per token in microjoules.
    uint64_t alpha_prompt_uj  = 220000ULL;
    uint64_t alpha_predict_uj = 800000ULL;
    // Private FlashAttention KV-bandwidth energy in microjoules per 10^6 causal token-pairs.
    // Decode scans KV per query without Q-tile amortization (~64x higher per pair than prefill).
    uint64_t beta_prompt_uj_per_mpair  = 80000ULL;
    uint64_t beta_predict_uj_per_mpair = 4500000ULL;
    // Glitch ceiling in watts: reject a single sysfs delta exceeding max_power_w * max(dt, 1s).
    uint64_t max_power_w = 1000ULL;
};

inline energy_model_params energy_model_params_default() {
    energy_model_params p;
    p.e0_uj                     = 2500000ULL;
    p.alpha_prompt_uj           = 220000ULL;
    p.alpha_predict_uj          = 800000ULL;
    p.beta_prompt_uj_per_mpair  = 80000ULL;
    p.beta_predict_uj_per_mpair = 4500000ULL;
    p.max_power_w               = 1000ULL;
    return p;
}

struct energy_step_participant {
    int32_t      slot_id      = -1;
    int32_t      task_id      = -1;
    energy_phase phase        = ENERGY_PHASE_PROMPT;
    uint32_t     n_tokens     = 0;
    uint32_t     kv_start_pos = 0;
};

// Exact causal attention token-pair count for n_tokens starting at kv_start_pos:
// sum_{j=0}^{n-1} (L + j) = n*L + n*(n-1)/2.
inline uint64_t energy_causal_attn_pairs(uint32_t n_tokens, uint32_t kv_start_pos) {
    if (n_tokens == 0) {
        return 0ULL;
    }
    const uint64_t n = (uint64_t) n_tokens;
    const uint64_t L = (uint64_t) kv_start_pos;
    const unsigned __int128 tri = ((unsigned __int128) n * (unsigned __int128) (n - 1ULL)) / 2ULL;
    const unsigned __int128 sum = (unsigned __int128) n * (unsigned __int128) L + tri;
    return sum > (unsigned __int128) UINT64_MAX ? UINT64_MAX : (uint64_t) sum;
}

inline uint64_t energy_sat_add_u64(uint64_t a, uint64_t b) {
    return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

// Closed-form Shapley value weight (in nanojoules) for one active participant in a
// batch of n_active_participants under C(S) = E0 * 1[S != empty] + sum_{i in S} (alpha * n_i + beta * A_i).
inline uint64_t energy_shapley_weight_nj(
    const energy_model_params & p,
    const energy_step_participant & part,
    uint32_t n_active_participants) {
    if (part.n_tokens == 0 || n_active_participants == 0) {
        return 0ULL;
    }
    const uint64_t alpha_uj = (part.phase == ENERGY_PHASE_PROMPT) ? p.alpha_prompt_uj : p.alpha_predict_uj;
    const uint64_t beta_uj  = (part.phase == ENERGY_PHASE_PROMPT) ? p.beta_prompt_uj_per_mpair : p.beta_predict_uj_per_mpair;

    const uint64_t e0_nj            = (p.e0_uj <= UINT64_MAX / 1000ULL) ? (p.e0_uj * 1000ULL) : UINT64_MAX;
    const unsigned __int128 w_fixed = (unsigned __int128) (e0_nj / (uint64_t) n_active_participants);
    const unsigned __int128 w_tok   = (unsigned __int128) alpha_uj * 1000ULL * (unsigned __int128) part.n_tokens;
    const uint64_t pairs            = energy_causal_attn_pairs(part.n_tokens, part.kv_start_pos);
    const unsigned __int128 w_attn  = ((unsigned __int128) beta_uj * (unsigned __int128) pairs) / 1000ULL;

    const unsigned __int128 total = w_fixed + w_tok + w_attn;
    return total > (unsigned __int128) UINT64_MAX ? UINT64_MAX : (uint64_t) total;
}

// Safe monotonic counter delta with glitch ceiling (unit identity: 1 W * 1 us = 1 uJ).
inline uint64_t energy_safe_delta_uj(uint64_t e_now, uint64_t e_prev, int64_t dt_us, uint64_t max_power_w) {
    if (e_now < e_prev) {
        return 0ULL;
    }
    const uint64_t d = e_now - e_prev;
    if (max_power_w == 0) {
        return d;
    }
    const uint64_t span_us = (dt_us > 1000000LL) ? (uint64_t) dt_us : 1000000ULL;
    const unsigned __int128 cap = (unsigned __int128) max_power_w * (unsigned __int128) span_us;
    if ((unsigned __int128) d > cap) {
        return 0ULL;
    }
    return d;
}

// Zero-allocation Hamilton (largest-remainder) apportionment over caller-provided scratch buffers
// rem_buf[0..n-1] and used_buf[0..n-1].
// Guarantees:
//   1. Exact conservation: sum_{i=0}^{n-1} out_uj[i] == total_uj (for n > 0).
//   2. Balinski-Young quota: floor(total_uj * w_i / W) <= out_uj[i] <= ceil(total_uj * w_i / W).
//   3. Dummy axiom: when sum(weights) > 0 and weights[i] == 0, out_uj[i] == 0.
//   4. Single-participant identity: n == 1 => out_uj[0] == total_uj.
//   5. Uniform fallback when sum(weights) == 0 so conservation always holds.
inline void energy_apportion_hamilton_buf(
    uint64_t total_uj,
    const uint64_t * weights,
    uint64_t * out_uj,
    unsigned __int128 * rem_buf,
    uint8_t * used_buf,
    size_t n) {
    if (n == 0) {
        return;
    }
    if (total_uj == 0) {
        for (size_t i = 0; i < n; ++i) {
            out_uj[i] = 0ULL;
        }
        return;
    }
    if (n == 1) {
        out_uj[0] = total_uj;
        return;
    }

    unsigned __int128 w_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        w_sum += (unsigned __int128) weights[i];
        used_buf[i] = 0;
    }

    const bool uniform_fallback = (w_sum == 0);
    if (uniform_fallback) {
        w_sum = (unsigned __int128) n;
    }

    uint64_t q_sum = 0;
    const bool fast_u64 = (total_uj <= UINT32_MAX && w_sum <= (unsigned __int128) UINT32_MAX);
    const uint64_t w_sum_u64 = fast_u64 ? (uint64_t) w_sum : 0ULL;
    for (size_t i = 0; i < n; ++i) {
        if (fast_u64) {
            const uint64_t w   = uniform_fallback ? 1ULL : weights[i];
            const uint64_t num = total_uj * w;
            const uint64_t q   = num / w_sum_u64;
            out_uj[i]  = q;
            rem_buf[i] = (unsigned __int128) (num % w_sum_u64);
            q_sum     += q;
        } else {
            const unsigned __int128 w   = uniform_fallback ? (unsigned __int128) 1 : (unsigned __int128) weights[i];
            const unsigned __int128 num = (unsigned __int128) total_uj * w;
            const uint64_t q = (uint64_t) (num / w_sum);
            out_uj[i]  = q;
            rem_buf[i] = num % w_sum;
            q_sum     += q;
        }
    }

    const uint64_t leftover = total_uj - q_sum;
    for (uint64_t step = 0; step < leftover && step < n; ++step) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            if (used_buf[i] != 0) {
                continue;
            }
            if (best == n) {
                best = i;
                continue;
            }
            if (rem_buf[i] > rem_buf[best]) {
                best = i;
            } else if (rem_buf[i] == rem_buf[best]) {
                const uint64_t wi = uniform_fallback ? 1ULL : weights[i];
                const uint64_t wb = uniform_fallback ? 1ULL : weights[best];
                if (wi > wb) {
                    best = i;
                }
            }
        }
        if (best < n) {
            out_uj[best] += 1ULL;
            used_buf[best] = 1;
        }
    }
}
