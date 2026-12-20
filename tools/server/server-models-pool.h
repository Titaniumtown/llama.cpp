#pragma once

// Dispatch policy of a router replica pool and the text helpers of its metrics.
// Pure functions and containers: no locks, no clocks, no I/O, so they are unit tested alone.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// one replica of a pool as the policy sees it
struct server_pool_replica {
    std::string name;
    bool    ready              = false; // child up, slot count known, not stopping
    bool    draining           = false;
    int     slots              = 1;
    int     in_flight          = 0;
    int     priority           = 0;     // tie-break: lower first
    double  decode_tps         = 0.0;   // per-replica solo decode tok/s; <= 0 uses cost.decode_tps
    double  prefill_tps        = 0.0;   // per-replica prefill tok/s; <= 0 uses cost.prefill_tps
    int64_t prefill_backlog_ms = 0;     // committed in-flight prefill remaining on this replica

    bool takes_requests() const { return ready && !draining; }
    int  free_slots()     const { return std::max(0, slots - in_flight); }
};

// a request waiting for a slot, in arrival order
struct server_pool_waiter {
    std::string affine;                // replica that served its session last, empty when unknown
    int64_t     waited_ms         = 0;
    int64_t     affinity_wait_ms  = 0; // how long it waits for `affine` before it spills
    int64_t     cached_tokens     = 0; // prompt tokens cached on `affine`, 0 if unknown
    int64_t     delta_tokens      = 0; // new prompt tokens beyond `cached_tokens`
    int64_t     expect_gen        = 0; // expected decode tokens, 0 ignores decode contention
    bool        on_disk           = false; // cached prefix readable via copy_bps
};

struct server_pool_cost {
    double  prefill_tps        = 0;
    double  decode_tps         = 0;
    double  contend_scale      = 0;
    double  kv_bytes_per_token = 0;
    double  copy_bps           = 0;
    int64_t hysteresis_ms      = 1000;
    int64_t wait_cap_ms        = 240000;
    int64_t expect_gen         = 0;
};

static constexpr int64_t SERVER_POOL_MS_CAP = std::numeric_limits<int64_t>::max() / 4;

inline double server_pool_finite_pos(double v) {
    return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

inline int64_t server_pool_sat_ms(double ms) {
    if (!std::isfinite(ms)) {
        return ms > 0.0 ? SERVER_POOL_MS_CAP : 0;
    }
    if (!(ms > 0.0)) {
        return 0;
    }
    if (ms >= (double) SERVER_POOL_MS_CAP) {
        return SERVER_POOL_MS_CAP;
    }
    return std::min<int64_t>(SERVER_POOL_MS_CAP, (int64_t) std::llround(ms));
}

inline int64_t server_pool_add_ms(int64_t a, int64_t b) {
    if (a >= SERVER_POOL_MS_CAP || b >= SERVER_POOL_MS_CAP) {
        return SERVER_POOL_MS_CAP;
    }
    if (a > SERVER_POOL_MS_CAP - b) {
        return SERVER_POOL_MS_CAP;
    }
    return std::max<int64_t>(0, a + b);
}

inline int64_t server_pool_mul_ms(int64_t n, int64_t ms) {
    if (n <= 0 || ms <= 0) {
        return 0;
    }
    if (ms >= SERVER_POOL_MS_CAP / n) {
        return SERVER_POOL_MS_CAP;
    }
    return n * ms;
}

inline double server_pool_eff_decode_tps(const server_pool_replica & r, const server_pool_cost & cost) {
    const double rt = server_pool_finite_pos(r.decode_tps);
    return rt > 0.0 ? rt : server_pool_finite_pos(cost.decode_tps);
}

inline double server_pool_eff_prefill_tps(const server_pool_replica & r, const server_pool_cost & cost) {
    const double rt = server_pool_finite_pos(r.prefill_tps);
    return rt > 0.0 ? rt : server_pool_finite_pos(cost.prefill_tps);
}

inline bool server_pool_uses_copy_channel(const server_pool_waiter & w, const server_pool_cost & cost) {
    return w.on_disk && server_pool_finite_pos(cost.copy_bps) > 0.0 && server_pool_finite_pos(cost.kv_bytes_per_token) > 0.0;
}

inline int64_t server_pool_copy_cost_ms(
        const server_pool_waiter & w,
        const server_pool_cost & cost) {
    if (w.cached_tokens <= 0) {
        return 0;
    }
    if (server_pool_uses_copy_channel(w, cost)) {
        return server_pool_sat_ms((double) w.cached_tokens * cost.kv_bytes_per_token / cost.copy_bps * 1000.0);
    }
    const double ptps = server_pool_finite_pos(cost.prefill_tps);
    if (ptps > 0.0) {
        return server_pool_sat_ms((double) w.cached_tokens / ptps * 1000.0);
    }
    return std::clamp<int64_t>(cost.wait_cap_ms, 0, SERVER_POOL_MS_CAP);
}

inline int64_t server_pool_copy_ms_to(
        const server_pool_waiter & w,
        const server_pool_replica & r,
        const server_pool_cost & cost) {
    if (w.affine.empty() || r.name == w.affine || w.cached_tokens <= 0) {
        return 0;
    }
    if (server_pool_uses_copy_channel(w, cost)) {
        return server_pool_sat_ms((double) w.cached_tokens * cost.kv_bytes_per_token / cost.copy_bps * 1000.0);
    }
    const double ptps = server_pool_eff_prefill_tps(r, cost);
    if (ptps > 0.0) {
        return server_pool_sat_ms((double) w.cached_tokens / ptps * 1000.0);
    }
    return std::clamp<int64_t>(cost.wait_cap_ms, 0, SERVER_POOL_MS_CAP);
}

inline int64_t server_pool_copy_ms(
        const server_pool_waiter & w,
        const std::string & replica_name,
        const server_pool_cost & cost) {
    if (w.affine.empty() || replica_name == w.affine || w.cached_tokens <= 0) {
        return 0;
    }
    return server_pool_copy_cost_ms(w, cost);
}

inline int64_t server_pool_wait_ms_for(
        const server_pool_waiter & w,
        const server_pool_cost & cost) {
    const int64_t cap = std::clamp<int64_t>(cost.wait_cap_ms, 0, SERVER_POOL_MS_CAP);
    if (w.affine.empty() || w.cached_tokens <= 0) {
        return cap;
    }
    return std::min<int64_t>(cap, server_pool_copy_cost_ms(w, cost));
}

inline int64_t server_pool_eff_wait_ms(
        const server_pool_waiter & w,
        const server_pool_cost & cost) {
    const int64_t aw = std::clamp<int64_t>(w.affinity_wait_ms, 0, SERVER_POOL_MS_CAP);
    if (w.affine.empty() || w.cached_tokens <= 0) {
        return aw;
    }
    return std::min<int64_t>(aw, server_pool_copy_cost_ms(w, cost));
}

inline int64_t server_pool_decode_ms(
        int64_t tokens,
        int k_others,
        const server_pool_replica & r,
        const server_pool_cost & cost) {
    const double dtps = server_pool_eff_decode_tps(r, cost);
    if (tokens <= 0 || dtps <= 0.0) {
        return 0;
    }
    const int k = std::max(0, k_others);
    const double scale = server_pool_finite_pos(cost.contend_scale);
    const double factor = (k == 0 || scale == 0.0) ? 1.0 : (1.0 + scale * (double) k);
    const double rate = dtps / factor;
    if (!(std::isfinite(rate) && rate > 0.0)) {
        return SERVER_POOL_MS_CAP;
    }
    return server_pool_sat_ms((double) tokens / rate * 1000.0);
}

inline int64_t server_pool_latency_ms(
        const server_pool_waiter & w,
        const server_pool_replica & r,
        int extra_in_flight,
        int64_t earlier_prefill_tokens,
        const server_pool_cost & cost) {
    int64_t total = server_pool_copy_ms_to(w, r, cost);
    if (r.prefill_backlog_ms > 0) {
        total = server_pool_add_ms(total, r.prefill_backlog_ms);
    }
    const double ptps = server_pool_eff_prefill_tps(r, cost);
    if (ptps > 0.0) {
        if (earlier_prefill_tokens > 0) {
            total = server_pool_add_ms(total, server_pool_sat_ms((double) earlier_prefill_tokens / ptps * 1000.0));
        }
        if (w.delta_tokens > 0) {
            total = server_pool_add_ms(total, server_pool_sat_ms((double) w.delta_tokens / ptps * 1000.0));
        }
    }
    if (w.expect_gen > 0) {
        total = server_pool_add_ms(total, server_pool_decode_ms(w.expect_gen, r.in_flight + extra_in_flight, r, cost));
    }
    return total;
}

inline int64_t server_pool_inflight_ext_ms(
        const server_pool_replica & r,
        int added,
        int64_t ref_gen,
        const server_pool_cost & cost) {
    if (r.in_flight <= 0 || added <= 0 || ref_gen <= 0) {
        return 0;
    }
    const int64_t rem_gen = ref_gen / 2;
    if (rem_gen <= 0) {
        return 0;
    }
    const int64_t base_ms = server_pool_decode_ms(rem_gen, r.in_flight - 1, r, cost);
    const int64_t new_ms  = server_pool_decode_ms(rem_gen, r.in_flight + added - 1, r, cost);
    return new_ms > base_ms ? server_pool_mul_ms(r.in_flight, new_ms - base_ms) : 0;
}

inline int64_t server_pool_post_release_stay_ms(
        const server_pool_waiter & w,
        const server_pool_replica & r,
        const server_pool_cost & cost) {
    int64_t total = 0;
    const double ptps = server_pool_eff_prefill_tps(r, cost);
    if (ptps > 0.0 && w.delta_tokens > 0) {
        total = server_pool_add_ms(total, server_pool_sat_ms((double) w.delta_tokens / ptps * 1000.0));
    }
    if (w.expect_gen > 0) {
        total = server_pool_add_ms(total, server_pool_decode_ms(w.expect_gen, std::max(0, r.slots - 1), r, cost));
    }
    return total;
}

inline int64_t server_pool_est_slot_release_ms(
        const server_pool_replica & r,
        int64_t batch_prefill_tokens,
        int64_t ref_gen,
        const server_pool_cost & cost) {
    int64_t pf_wait = std::max<int64_t>(0, r.prefill_backlog_ms);
    const double ptps = server_pool_eff_prefill_tps(r, cost);
    if (ptps > 0.0 && batch_prefill_tokens > 0) {
        pf_wait = server_pool_add_ms(pf_wait, server_pool_sat_ms((double) batch_prefill_tokens / ptps * 1000.0));
    }
    if (server_pool_eff_decode_tps(r, cost) > 0.0 && ref_gen > 0 && r.slots > 0) {
        const int64_t turn_ms = server_pool_decode_ms(ref_gen, std::max(0, r.slots - 1), r, cost);
        // Mid-flight requests finish on average in turn_ms / slots; freshly started batch requests at t=0 take full turn_ms
        const int64_t dec_wait = r.in_flight > 0 ? (turn_ms / r.slots) : turn_ms;
        return server_pool_add_ms(pf_wait, dec_wait);
    }
    return pf_wait;
}

inline int64_t server_pool_wait_latency_ms(
        const server_pool_waiter & w,
        const server_pool_replica & r,
        int64_t batch_prefill_tokens,
        int64_t ref_gen,
        const server_pool_cost & cost) {
    const int64_t eff_wait = server_pool_eff_wait_ms(w, cost);
    int64_t wait_part = std::clamp<int64_t>(eff_wait - w.waited_ms, 0, SERVER_POOL_MS_CAP);
    const int64_t gen = ref_gen > 0 ? ref_gen : w.expect_gen;
    const int64_t est_rel = server_pool_est_slot_release_ms(r, batch_prefill_tokens, gen, cost);
    wait_part = std::min<int64_t>(wait_part, est_rel);
    return server_pool_add_ms(wait_part, server_pool_post_release_stay_ms(w, r, cost));
}

// bytes of a request body per prompt token, for the estimate below (median of agent traffic)
static constexpr double SERVER_POOL_BYTES_PER_TOKEN = 3.5;

// how long a request waits for its affine replica: as long as re-processing its prompt on another
// replica would take, up to cap_ms. Waiting longer than a spill costs never pays, and a spill
// that costs more than the wait can be avoided. prefill_tps <= 0 waits cap_ms for every request.
inline int64_t server_pool_affinity_wait_ms(size_t prompt_bytes, int64_t cap_ms, double prefill_tps) {
    if (prefill_tps <= 0) {
        return cap_ms;
    }
    const double ms = (double) prompt_bytes / SERVER_POOL_BYTES_PER_TOKEN / prefill_tps * 1000.0;
    return std::min<int64_t>(cap_ms, (int64_t) ms);
}

enum server_pool_reason {
    SERVER_POOL_REASON_AFFINITY, // the replica that served the session last
    SERVER_POOL_REASON_FREE,     // a free slot, the request had no replica to prefer
    SERVER_POOL_REASON_SPILL,    // a free slot on another replica than the affine one
    SERVER_POOL_REASON_BALANCE,  // another replica even though the affine one had a free slot
};

static constexpr int SERVER_POOL_REASON_COUNT = 4;

inline const char * server_pool_reason_to_string(server_pool_reason reason) {
    switch (reason) {
        case SERVER_POOL_REASON_AFFINITY: return "affinity";
        case SERVER_POOL_REASON_FREE:     return "free";
        case SERVER_POOL_REASON_SPILL:    return "spill";
        case SERVER_POOL_REASON_BALANCE:  return "balance";
    }
    return "free";
}

struct server_pool_choice {
    enum kind_t {
        PLACE,         // send it to replicas[index]
        WAIT_AFFINE,   // keep waiting for the affine replica, later requests may go ahead
        WAIT,          // no replica has a free slot
    } kind = WAIT;
    size_t             index  = 0;
    server_pool_reason reason = SERVER_POOL_REASON_FREE;
};

inline int server_pool_find(const std::vector<server_pool_replica> & replicas, const std::string & name) {
    if (name.empty()) {
        return -1;
    }
    for (size_t i = 0; i < replicas.size(); i++) {
        if (replicas[i].name == name) {
            return (int) i;
        }
    }
    return -1;
}

// the rules for one request:
//  1. the affine replica takes requests and has a free slot: it
//  2. the affine replica takes requests, but waited_ms < affinity_wait_ms: keep waiting for it
//  3. the replica that takes requests with the most free slots (ties: fewest in flight, lowest priority, then name)
//  4. wait
inline server_pool_choice server_pool_choose(
        const std::vector<server_pool_replica> & replicas,
        const server_pool_waiter & waiter) {
    server_pool_choice out;
    const int affine = server_pool_find(replicas, waiter.affine);

    if (affine >= 0 && replicas[affine].takes_requests()) {
        if (replicas[affine].free_slots() > 0) {
            out.kind   = server_pool_choice::PLACE;
            out.index  = (size_t) affine;
            out.reason = SERVER_POOL_REASON_AFFINITY;
            return out;
        }
        if (waiter.waited_ms < waiter.affinity_wait_ms) {
            out.kind = server_pool_choice::WAIT_AFFINE;
            return out;
        }
    }

    int best = -1;
    for (size_t i = 0; i < replicas.size(); i++) {
        const auto & r = replicas[i];
        if (!r.takes_requests() || r.free_slots() == 0) {
            continue;
        }
        if (best < 0) {
            best = (int) i;
            continue;
        }
        const auto & b = replicas[best];
        if (r.free_slots() != b.free_slots() ? r.free_slots() > b.free_slots()
          : r.in_flight    != b.in_flight    ? r.in_flight    < b.in_flight
          : r.priority     != b.priority     ? r.priority     < b.priority
                                             : r.name         < b.name) {
            best = (int) i;
        }
    }
    if (best < 0) {
        return out; // WAIT
    }
    out.kind   = server_pool_choice::PLACE;
    out.index  = (size_t) best;
    out.reason = affine >= 0 ? SERVER_POOL_REASON_SPILL : SERVER_POOL_REASON_FREE;
    return out;
}

struct server_pool_pick {
    size_t             waiter       = 0; // index in the FIFO queue
    size_t             replica      = 0;
    server_pool_reason reason       = SERVER_POOL_REASON_FREE;
    int64_t            copy_ms      = 0; // copy paid by this placement
    int64_t            saved_ms     = 0; // stay_latency - chosen_latency, 0 if not positive
    bool               balance_held = false; // stayed on a free affine slot while another replica had more free slots
};

// Joint assignment over the first 8 waiters: minimizes unplaced eligible waiters,
// total completion latency (copy + prefill queue + delta + contended decode),
// prefix copies, balance breaks, then server_pool_choose replica preference.
inline std::optional<server_pool_pick> server_pool_assign(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue,
        const server_pool_cost & cost) {
    if (replicas.empty() || queue.empty()) {
        return std::nullopt;
    }

    const size_t R = replicas.size();
    std::vector<int> avail(R, 0);
    size_t active_replicas = 0;
    for (size_t ri = 0; ri < R; ri++) {
        if (replicas[ri].takes_requests()) {
            avail[ri] = replicas[ri].free_slots();
            if (avail[ri] > 0) {
                active_replicas++;
            }
        }
    }
    if (active_replicas == 0) {
        return std::nullopt;
    }

    auto can_break_full = [&](const server_pool_waiter & w, int ai, size_t ri, int extra_ri, int64_t d_before_ri) -> bool {
        if (w.cached_tokens <= 0 || ai < 0 || ri == (size_t) ai || !replicas[ai].takes_requests()) {
            return false;
        }
        const int64_t stay = server_pool_post_release_stay_ms(w, replicas[ai], cost);
        const int64_t ref_g = cost.expect_gen > 0 ? cost.expect_gen : w.expect_gen;
        const int64_t ext = (w.expect_gen > 0 && replicas[ri].in_flight > 0)
            ? server_pool_inflight_ext_ms(replicas[ri], 1, ref_g, cost) : 0;
        const int64_t chosen = server_pool_add_ms(server_pool_latency_ms(w, replicas[ri], extra_ri, d_before_ri, cost), ext);
        return stay > chosen && (stay - chosen) > std::max<int64_t>(0, cost.hysteresis_ms);
    };

    // Filter out waiters unconditionally waiting on a full live affine replica BEFORE sizing
    // the search window so >8 waiting affine entries never starve a placeable waiter behind them.
    std::vector<size_t> active_indices;
    active_indices.reserve(std::min<size_t>(queue.size(), 16));
    for (size_t qi = 0; qi < queue.size(); qi++) {
        const auto & w = queue[qi];
        const int ai = server_pool_find(replicas, w.affine);
        const int64_t ew = server_pool_eff_wait_ms(w, cost);
        if (ai >= 0 && replicas[ai].takes_requests() && avail[ai] == 0 && w.waited_ms < ew) {
            bool any_break = false;
            for (size_t ri = 0; ri < R; ri++) {
                if (avail[ri] > 0 && can_break_full(w, ai, ri, 0, 0)) {
                    any_break = true;
                    break;
                }
            }
            if (!any_break) {
                continue;
            }
        }
        active_indices.push_back(qi);
    }
    if (active_indices.empty()) {
        return std::nullopt;
    }

    // bound search states while always keeping full window=8 for <=3 active replicas
    size_t n = std::min<size_t>(active_indices.size(), 8);
    if (active_replicas > 3) {
        uint64_t states = 1;
        size_t bounded = 0;
        while (bounded < n && states <= 65536 / (active_replicas + 1)) {
            states *= (active_replicas + 1);
            bounded++;
        }
        n = std::max<size_t>(1, bounded);
    }

    std::vector<int> affine_idx(n, -1);
    std::vector<int64_t> eff_wait(n, 0);
    for (size_t i = 0; i < n; i++) {
        const auto & w = queue[active_indices[i]];
        affine_idx[i] = server_pool_find(replicas, w.affine);
        eff_wait[i]   = server_pool_eff_wait_ms(w, cost);
    }

    struct score_t {
        int     failed    = 0;
        int64_t eff_total = 0; // total + breaks * hysteresis_ms
        int64_t total     = 0;
        int     unplaced  = 0;
        int     copies    = 0;
        int     breaks    = 0;
    };

    bool has_best = false;
    score_t best_score;
    std::vector<int> best_placed(n, -1);
    bool has_no_break = false;
    score_t best_no_break_score;
    std::vector<int> cu(R, 0);
    std::vector<int> bu(R, 0);
    std::vector<int> u_before(R, 0);
    std::vector<int64_t> d_before(R, 0);
    std::vector<int64_t> max_gen_on(R, 0);

    auto replica_better = [&](size_t a_idx, int a_before, size_t b_idx, int b_before) {
        const int a_rem = avail[a_idx] - a_before;
        const int b_rem = avail[b_idx] - b_before;
        if (a_rem != b_rem) {
            return a_rem > b_rem;
        }
        const int a_inf = replicas[a_idx].in_flight + a_before;
        const int b_inf = replicas[b_idx].in_flight + b_before;
        if (a_inf != b_inf) {
            return a_inf < b_inf;
        }
        if (replicas[a_idx].priority != replicas[b_idx].priority) {
            return replicas[a_idx].priority < replicas[b_idx].priority;
        }
        return replicas[a_idx].name < replicas[b_idx].name;
    };

    auto tie_better = [&](const std::vector<int> & cand, const std::vector<int> & best) {
        std::fill(cu.begin(), cu.end(), 0);
        std::fill(bu.begin(), bu.end(), 0);
        for (size_t i = 0; i < n; i++) {
            const int cp = cand[i];
            const int bp = best[i];
            if (cp != bp) {
                if (cp < 0) {
                    return false;
                }
                if (bp < 0) {
                    return true;
                }
                const bool ca = affine_idx[i] >= 0 && cp == affine_idx[i];
                const bool ba = affine_idx[i] >= 0 && bp == affine_idx[i];
                if (ca != ba) {
                    return ca;
                }
                return replica_better((size_t) cp, cu[cp], (size_t) bp, bu[bp]);
            }
            if (cp >= 0) {
                cu[cp]++;
                bu[bp]++;
            }
        }
        return false;
    };

    auto score_better = [&](const score_t & a, const score_t & b, const std::vector<int> & cand) {
        if (a.failed    != b.failed)    { return a.failed    < b.failed;    }
        if (a.eff_total != b.eff_total) { return a.eff_total < b.eff_total; }
        if (a.copies    != b.copies)    { return a.copies    < b.copies;    }
        if (a.breaks    != b.breaks)    { return a.breaks    < b.breaks;    }
        if (a.unplaced  != b.unplaced)  { return a.unplaced  < b.unplaced;  }
        return tie_better(cand, best_placed);
    };

    std::vector<int> placed(n, -1);
    std::vector<int> used(R, 0);
    std::vector<int> decode_used(R, 0);
    std::vector<int64_t> prefill_sum(R, 0);

    // Evaluate a complete batch assignment with symmetric decode contention,
    // committed + re-prefill serialization, in-flight externality, and joint hysteresis.
    auto eval_leaf = [&]() {
        int failed = 0;
        int unplaced = 0;
        int copies = 0;
        int breaks = 0;
        int64_t total = 0;
        bool saw_non_legal_wait = false;
        bool any_free_left = false;
        for (size_t ri = 0; ri < R; ri++) {
            if (used[ri] < avail[ri]) {
                any_free_left = true;
                break;
            }
        }
        std::fill(u_before.begin(), u_before.end(), 0);
        std::fill(d_before.begin(), d_before.end(), 0);
        std::fill(max_gen_on.begin(), max_gen_on.end(), 0);
        for (size_t j = 0; j < n; j++) {
            const auto & w = queue[active_indices[j]];
            const int ai = affine_idx[j];
            if (placed[j] >= 0) {
                if (saw_non_legal_wait) {
                    return; // cannot place j behind an unplaced waiter that is not legally waiting
                }
                const size_t ri = (size_t) placed[j];
                const int dec_extra = std::max(0, decode_used[ri] - (w.expect_gen > 0 ? 1 : 0));
                const int64_t chosen = server_pool_latency_ms(w, replicas[ri], dec_extra, d_before[ri], cost);
                if (ai >= 0 && ri != (size_t) ai && replicas[ai].takes_requests()) {
                    if (u_before[ai] < avail[ai]) {
                        // Anti-ping-pong invariant on heterogeneous GPUs: breaking off a free
                        // affine replica must strictly reduce concurrency, vacate a full affine
                        // replica for heavier batch waiters, or dodge a deeper prefill queue.
                        const int stay_k = replicas[ai].in_flight + used[ai];
                        const int chosen_k = replicas[ri].in_flight + used[ri] - 1;
                        const bool vacates_full_affine = used[ai] >= avail[ai];
                        const bool prefill_ahead =
                            replicas[ai].prefill_backlog_ms > replicas[ri].prefill_backlog_ms ||
                            d_before[ai] > d_before[ri];
                        if (w.cached_tokens <= 0 || (chosen_k >= stay_k && !vacates_full_affine && !prefill_ahead)) {
                            return;
                        }
                        breaks++;
                    } else if (w.waited_ms < eff_wait[j]) {
                        if (!can_break_full(w, ai, ri, dec_extra, d_before[ri])) {
                            return;
                        }
                        breaks++;
                    }
                }
                const bool is_copy = !w.affine.empty() && replicas[ri].name != w.affine && w.cached_tokens > 0;
                if (is_copy) {
                    copies++;
                }
                total = server_pool_add_ms(total, chosen);
                u_before[ri]++;
                int64_t pf_tok = std::max<int64_t>(0, w.delta_tokens);
                if (is_copy && !server_pool_uses_copy_channel(w, cost)) {
                    pf_tok += std::max<int64_t>(0, w.cached_tokens);
                }
                d_before[ri] += pf_tok;
                max_gen_on[ri] = std::max<int64_t>(max_gen_on[ri], w.expect_gen);
                continue;
            }
            unplaced++;
            const bool legal_wait = ai >= 0 && replicas[ai].takes_requests() &&
                u_before[ai] >= avail[ai] && w.waited_ms < eff_wait[j];
            if (legal_wait) {
                const int64_t ref_g = cost.expect_gen > 0 ? cost.expect_gen : std::max<int64_t>(max_gen_on[ai], w.expect_gen);
                total = server_pool_add_ms(total, server_pool_wait_latency_ms(w, replicas[ai], d_before[ai], ref_g, cost));
                continue;
            }
            saw_non_legal_wait = true;
            if (any_free_left) {
                failed++;
            } else {
                // Charge capacity-blocked waiters comparable future wait+execution latency so
                // leaves cannot earn a phantom discount by displacing a cache-less waiter.
                int64_t min_future = SERVER_POOL_MS_CAP;
                for (size_t ri = 0; ri < R; ri++) {
                    if (!replicas[ri].takes_requests()) {
                        continue;
                    }
                    const int64_t ref_g = cost.expect_gen > 0 ? cost.expect_gen : std::max<int64_t>(max_gen_on[ri], w.expect_gen);
                    const int64_t rel = server_pool_est_slot_release_ms(replicas[ri], d_before[ri], ref_g, cost);
                    const int64_t exec = server_pool_add_ms(
                        server_pool_copy_ms_to(w, replicas[ri], cost),
                        server_pool_post_release_stay_ms(w, replicas[ri], cost));
                    min_future = std::min(min_future, server_pool_add_ms(rel, exec));
                }
                if (min_future < SERVER_POOL_MS_CAP) {
                    total = server_pool_add_ms(total, min_future);
                }
            }
        }
        for (size_t ri = 0; ri < R; ri++) {
            if (decode_used[ri] > 0 && replicas[ri].in_flight > 0) {
                const int64_t ref_g = cost.expect_gen > 0 ? cost.expect_gen : max_gen_on[ri];
                total = server_pool_add_ms(total, server_pool_inflight_ext_ms(replicas[ri], decode_used[ri], ref_g, cost));
            }
        }
        const int64_t hyst_pen = server_pool_mul_ms(breaks, std::max<int64_t>(0, cost.hysteresis_ms));
        const int64_t eff_total = server_pool_add_ms(total, hyst_pen);
        const score_t sc{ failed, eff_total, total, unplaced, copies, breaks };
        if (breaks == 0 && (!has_no_break || sc.failed < best_no_break_score.failed ||
                (sc.failed == best_no_break_score.failed && sc.total < best_no_break_score.total))) {
            has_no_break = true;
            best_no_break_score = sc;
        }
        if (!has_best || score_better(sc, best_score, placed)) {
            has_best    = true;
            best_score  = sc;
            best_placed = placed;
        }
    };

    auto dfs = [&](auto && self, size_t i) -> void {
        if (i == n) {
            eval_leaf();
            return;
        }

        const auto & w = queue[active_indices[i]];
        const int ai = affine_idx[i];

        // option 1: leave waiter i unplaced (waiting); if not legally waiting, FIFO forbids placing k > i
        placed[i] = -1;
        const bool can_skip = ai >= 0 && replicas[ai].takes_requests() &&
            used[ai] >= avail[ai] && w.waited_ms < eff_wait[i];
        if (can_skip) {
            self(self, i + 1);
        } else {
            for (size_t k = i + 1; k < n; k++) {
                placed[k] = -1;
            }
            eval_leaf();
        }

        // option 2: place waiter i on each legal replica with remaining capacity
        for (size_t ri = 0; ri < R; ri++) {
            if (used[ri] >= avail[ri]) {
                continue;
            }
            if (ai >= 0 && ri != (size_t) ai && replicas[ai].takes_requests()) {
                if (used[ai] < avail[ai]) {
                    if (w.cached_tokens <= 0) {
                        continue;
                    }
                } else if (w.waited_ms < eff_wait[i] && !can_break_full(w, ai, ri, decode_used[ri], prefill_sum[ri])) {
                    continue;
                }
            }
            const bool is_copy = !w.affine.empty() && replicas[ri].name != w.affine && w.cached_tokens > 0;
            int64_t pf_tok = std::max<int64_t>(0, w.delta_tokens);
            if (is_copy && !server_pool_uses_copy_channel(w, cost)) {
                pf_tok += std::max<int64_t>(0, w.cached_tokens);
            }
            placed[i] = (int) ri;
            used[ri]++;
            if (w.expect_gen > 0) {
                decode_used[ri]++;
            }
            prefill_sum[ri] += pf_tok;
            self(self, i + 1);
            prefill_sum[ri] -= pf_tok;
            if (w.expect_gen > 0) {
                decode_used[ri]--;
            }
            used[ri]--;
        }
        placed[i] = -1;
    };

    dfs(dfs, 0);
    if (!has_best) {
        return std::nullopt;
    }

    for (size_t i = 0; i < n; i++) {
        if (best_placed[i] < 0) {
            continue;
        }
        const size_t qi = active_indices[i];
        const size_t ri = (size_t) best_placed[i];
        const auto & w = queue[qi];
        const auto & r = replicas[ri];
        const int ai = affine_idx[i];

        server_pool_pick pick;
        pick.waiter  = qi;
        pick.replica = ri;
        pick.copy_ms = server_pool_copy_ms_to(w, r, cost);
        if (w.affine.empty() || ai < 0) {
            pick.reason = SERVER_POOL_REASON_FREE;
        } else if (ri == (size_t) ai) {
            pick.reason = SERVER_POOL_REASON_AFFINITY;
        } else if (replicas[ai].takes_requests() && (avail[ai] > 0 || w.waited_ms < eff_wait[i])) {
            pick.reason = SERVER_POOL_REASON_BALANCE;
            const int64_t diff = (has_no_break && best_no_break_score.total > best_score.total)
                ? (best_no_break_score.total - best_score.total) : 0;
            const int b = std::max(1, best_score.breaks);
            pick.saved_ms = diff > 0 ? (diff + b - 1) / b : 0;
        } else {
            pick.reason = SERVER_POOL_REASON_SPILL;
        }
        if (pick.reason == SERVER_POOL_REASON_AFFINITY && w.cached_tokens > 0) {
            for (size_t k = 0; k < R; k++) {
                if (k != ri && avail[k] > 0 && replicas[k].in_flight < r.in_flight) {
                    pick.balance_held = true;
                    break;
                }
            }
        }
        return pick;
    }

    // Fallback scan past window cap n if all n active entries chose to wait
    for (size_t idx = n; idx < active_indices.size(); idx++) {
        const size_t qi = active_indices[idx];
        auto sub = server_pool_assign(replicas, { queue[qi] }, cost);
        if (sub) {
            sub->waiter = qi;
            return sub;
        }
    }
    return std::nullopt;
}

// the request to place next, nullopt when none can be placed now.
// The first request in line goes first. A later one goes ahead of it only while the earlier one
// waits for its affine replica (rule 2): the earlier one is not blocked by a lack of free slots.
inline std::optional<server_pool_pick> server_pool_next(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue) {
    for (size_t i = 0; i < queue.size(); i++) {
        const server_pool_choice c = server_pool_choose(replicas, queue[i]);
        if (c.kind == server_pool_choice::PLACE) {
            return server_pool_pick{ i, c.index, c.reason };
        }
        if (c.kind == server_pool_choice::WAIT) {
            return std::nullopt; // no free slot anywhere, nobody behind it can be placed either
        }
    }
    return std::nullopt;
}

// milliseconds until the first request that waits for its affine replica gives up on it,
// -1 when no request is in that state
inline int64_t server_pool_next_deadline_ms(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue,
        const server_pool_cost & cost) {
    int64_t out = -1;
    for (const auto & w : queue) {
        const int ai = server_pool_find(replicas, w.affine);
        if (ai < 0 || !replicas[ai].takes_requests() || replicas[ai].free_slots() > 0) {
            continue;
        }
        const int64_t ew = server_pool_eff_wait_ms(w, cost);
        if (w.waited_ms >= ew) {
            continue;
        }
        const int64_t left = std::max<int64_t>(0, ew - w.waited_ms);
        out = out < 0 ? left : std::min(out, left);
    }
    return out;
}

inline int64_t server_pool_next_deadline_ms(
        const std::vector<server_pool_replica> & replicas,
        const std::vector<server_pool_waiter> & queue) {
    return server_pool_next_deadline_ms(replicas, queue, server_pool_cost{});
}

struct server_pool_session {
    std::string replica;
    int64_t     prompt_tokens = 0;
};

// session key -> replica that served it last and its prompt token estimate, LRU eviction
struct server_pool_affinity {
    explicit server_pool_affinity(size_t capacity = 8192) : capacity(capacity) {}

    server_pool_session get_session(const std::string & key) {
        auto it = index.find(key);
        if (it == index.end()) {
            return {};
        }
        order.splice(order.begin(), order, it->second);
        return it->second->second;
    }

    std::string get(const std::string & key) {
        return get_session(key).replica;
    }

    void put(const std::string & key, const std::string & replica, int64_t prompt_tokens = 0) {
        if (key.empty()) {
            return;
        }
        const server_pool_session val{ replica, std::max<int64_t>(0, prompt_tokens) };
        auto it = index.find(key);
        if (it != index.end()) {
            it->second->second = val;
            order.splice(order.begin(), order, it->second);
            return;
        }
        order.emplace_front(key, val);
        index[key] = order.begin();
        if (order.size() > capacity) {
            index.erase(order.back().first);
            order.pop_back();
        }
    }

    size_t size() const { return order.size(); }

private:
    using entry_t = std::pair<std::string, server_pool_session>;
    size_t                                                      capacity;
    std::list<entry_t>                                          order;
    std::unordered_map<std::string, std::list<entry_t>::iterator> index;
};

//
// metrics text
//

inline std::string server_pool_label_escape(const std::string & value) {
    std::string out;
    for (char c : value) {
        if (c == '\\' || c == '"') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else {
            out += c;
        }
    }
    return out;
}

// add replica="<replica>" to a sample line: `name value`, `name{a="b"} value`, `name{} value`
inline std::string server_pool_label_sample(const std::string & line, const std::string & replica) {
    const std::string label = "replica=\"" + server_pool_label_escape(replica) + "\"";
    size_t i = 0;
    while (i < line.size() && line[i] != '{' && line[i] != ' ' && line[i] != '\t') {
        i++;
    }
    if (i >= line.size() || line[i] != '{') {
        return line.substr(0, i) + "{" + label + "}" + line.substr(i);
    }
    // find the closing brace outside quoted label values
    size_t j = i + 1;
    bool in_quote = false;
    for (; j < line.size(); j++) {
        const char c = line[j];
        if (in_quote) {
            if (c == '\\') {
                j++;
            } else if (c == '"') {
                in_quote = false;
            }
        } else if (c == '"') {
            in_quote = true;
        } else if (c == '}') {
            break;
        }
    }
    if (j >= line.size()) {
        return line; // malformed, keep it as it is
    }
    const bool empty = line.find_first_not_of(" \t", i + 1) == j;
    return line.substr(0, j) + (empty ? "" : ",") + label + line.substr(j);
}

// merge the /metrics texts of several replicas: every sample gets a replica label, HELP and TYPE
// appear once per metric name, and the samples of one name stay together
inline std::string server_pool_merge_metrics(const std::vector<std::pair<std::string, std::string>> & texts) {
    struct family_t {
        std::string              name;
        std::string              help;
        std::string              type;
        std::vector<std::string> samples;
    };
    std::vector<family_t>              families;
    std::map<std::string, size_t>      by_name;

    auto family_of = [&](const std::string & name) -> family_t & {
        auto it = by_name.find(name);
        if (it == by_name.end()) {
            it = by_name.emplace(name, families.size()).first;
            families.push_back({ name, "", "", {} });
        }
        return families[it->second];
    };

    for (const auto & [replica, text] : texts) {
        std::string current; // the metric name of the last HELP or TYPE line
        size_t pos = 0;
        while (pos < text.size()) {
            size_t end = text.find('\n', pos);
            if (end == std::string::npos) {
                end = text.size();
            }
            std::string line = text.substr(pos, end - pos);
            pos = end + 1;
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            if (line[0] == '#') {
                const bool help = line.compare(0, 7, "# HELP ") == 0;
                const bool type = line.compare(0, 7, "# TYPE ") == 0;
                if (!help && !type) {
                    continue;
                }
                const size_t b = 7;
                const size_t e = line.find(' ', b);
                const std::string name = line.substr(b, e == std::string::npos ? std::string::npos : e - b);
                family_t & f = family_of(name);
                std::string & slot = help ? f.help : f.type;
                if (slot.empty()) {
                    slot = line;
                }
                current = name;
                continue;
            }
            size_t n = 0;
            while (n < line.size() && line[n] != '{' && line[n] != ' ' && line[n] != '\t') {
                n++;
            }
            const std::string sample_name = line.substr(0, n);
            // a histogram or summary sample carries a suffix after its family name
            const bool in_current = !current.empty() &&
                (sample_name == current || sample_name.compare(0, current.size() + 1, current + "_") == 0);
            family_t & f = family_of(in_current ? current : sample_name);
            f.samples.push_back(server_pool_label_sample(line, replica));
        }
    }

    std::string out;
    for (const auto & f : families) {
        if (f.samples.empty()) {
            continue;
        }
        if (!f.help.empty()) {
            out += f.help + "\n";
        }
        if (!f.type.empty()) {
            out += f.type + "\n";
        }
        for (const auto & s : f.samples) {
            out += s + "\n";
        }
    }
    return out;
}
