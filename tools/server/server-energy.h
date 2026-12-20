#pragma once

// Stateful hardware energy odometer, sysfs hwmon reader, and bounded-cardinality
// monotonic session ledger for llama-server. Built over the formally verified
// integer arithmetic core in server-energy-math.h.

#include "server-energy-math.h"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

inline void energy_apportion_hamilton(
    uint64_t total_uj,
    const uint64_t * weights,
    uint64_t * out_uj,
    size_t n) {
    constexpr size_t STACK_CAP = 64;
    if (n <= STACK_CAP) {
        unsigned __int128 rem_stack[STACK_CAP];
        uint8_t           used_stack[STACK_CAP];
        energy_apportion_hamilton_buf(total_uj, weights, out_uj, rem_stack, used_stack, n);
        return;
    }
    std::vector<unsigned __int128> rem_heap(n);
    std::vector<uint8_t>           used_heap(n, 0);
    energy_apportion_hamilton_buf(total_uj, weights, out_uj, rem_heap.data(), used_heap.data(), n);
}

struct energy_attr_key {
    std::string session;
    std::string session_name;
    std::string agent;
    std::string role;
    std::string kind;

    bool operator==(const energy_attr_key & o) const {
        return session == o.session &&
               session_name == o.session_name &&
               agent == o.agent &&
               role == o.role &&
               kind == o.kind;
    }
};

struct energy_ledger_entry {
    energy_attr_key key;
    uint64_t prompt_uj  = 0;
    uint64_t predict_uj = 0;
};

struct server_energy_snapshot {
    bool     sensor_active    = false;
    uint64_t e_hw_total_uj    = 0;
    uint64_t e_prompt_total_uj  = 0;
    uint64_t e_predict_total_uj = 0;
    uint64_t e_ready_total_uj   = 0;

    std::vector<energy_ledger_entry> sessions;
    uint64_t overflow_prompt_uj  = 0;
    uint64_t overflow_predict_uj = 0;
};

// Bounded-cardinality monotonic attribution ledger for Prometheus counters.
// Once max_entries distinct attribution tuples exist, new tuples accumulate in
// overflow_prompt_uj / overflow_predict_uj so series count is strictly bounded
// and every exported counter stays monotonic (no counter drops from eviction).
struct energy_session_ledger {
    size_t max_entries = 64;
    std::vector<energy_ledger_entry> entries;
    uint64_t overflow_prompt_uj  = 0;
    uint64_t overflow_predict_uj = 0;

    void add_energy(const energy_attr_key & raw_key, energy_phase phase, uint64_t uj) {
        if (uj == 0) {
            return;
        }
        auto clean_label = [](const std::string & s) -> std::string {
            if (s.empty()) {
                return "-";
            }
            if (s == "__overflow__") {
                return "_overflow_";
            }
            return s;
        };
        energy_attr_key key;
        key.session      = clean_label(raw_key.session);
        key.session_name = clean_label(raw_key.session_name);
        key.agent        = clean_label(raw_key.agent);
        key.role         = clean_label(raw_key.role);
        key.kind         = clean_label(raw_key.kind);

        for (auto & e : entries) {
            if (e.key == key) {
                if (phase == ENERGY_PHASE_PROMPT) {
                    e.prompt_uj += uj;
                } else {
                    e.predict_uj += uj;
                }
                return;
            }
        }

        if (entries.size() < max_entries) {
            energy_ledger_entry e;
            e.key = std::move(key);
            if (phase == ENERGY_PHASE_PROMPT) {
                e.prompt_uj = uj;
            } else {
                e.predict_uj = uj;
            }
            entries.push_back(std::move(e));
        } else {
            if (phase == ENERGY_PHASE_PROMPT) {
                overflow_prompt_uj += uj;
            } else {
                overflow_predict_uj += uj;
            }
        }
    }

    uint64_t total_prompt_uj() const {
        uint64_t s = overflow_prompt_uj;
        for (const auto & e : entries) {
            s += e.prompt_uj;
        }
        return s;
    }

    uint64_t total_predict_uj() const {
        uint64_t s = overflow_predict_uj;
        for (const auto & e : entries) {
            s += e.predict_uj;
        }
        return s;
    }
};

struct energy_pending_work {
    int32_t         slot_id   = -1;
    int32_t         task_id   = -1;
    energy_phase    phase     = ENERGY_PHASE_PROMPT;
    energy_attr_key attr;
    uint64_t        weight_nj = 0;
};

inline bool energy_read_sysfs_u64(const std::string & path, uint64_t & out_uj) {
    if (path.empty()) {
        return false;
    }
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    uint64_t val = 0;
    if (!(f >> val)) {
        return false;
    }
    out_uj = val;
    return true;
}

inline uint64_t energy_parse_env_u64(const char * name, uint64_t fallback) {
    const char * raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return fallback;
    }
    return (uint64_t) v;
}

struct energy_odometer {
    energy_model_params params = energy_model_params_default();

    bool     sensor_valid = false;
    uint64_t e_last_uj    = 0;
    int64_t  t_last_us    = 0;

    uint64_t e_hw_total_uj      = 0;
    uint64_t e_prompt_total_uj  = 0;
    uint64_t e_predict_total_uj = 0;
    uint64_t e_ready_total_uj   = 0;

    std::vector<energy_pending_work> pending;
    energy_session_ledger            ledger;

    void init(uint64_t e_init_uj, int64_t t_init_us) {
        sensor_valid = true;
        e_last_uj    = e_init_uj;
        t_last_us    = t_init_us;
        pending.clear();
    }

    void reanchor(uint64_t e_now_uj, int64_t t_now_us) {
        if (!sensor_valid) {
            return;
        }
        e_last_uj = e_now_uj;
        t_last_us = t_now_us;
        pending.clear();
    }

    bool has_pending() const {
        return !pending.empty();
    }

    // Sweep elapsed hardware energy into ready (loaded-idle) ONLY when no async compute is pending.
    uint64_t sweep_ready(uint64_t e_now, int64_t t_now_us) {
        if (!sensor_valid || !pending.empty()) {
            return 0ULL;
        }
        const int64_t  dt_us = (t_now_us >= t_last_us) ? (t_now_us - t_last_us) : 0;
        const uint64_t dE    = energy_safe_delta_uj(e_now, e_last_uj, dt_us, params.max_power_w);
        e_last_uj        = e_now;
        t_last_us        = t_now_us;
        e_hw_total_uj   += dE;
        e_ready_total_uj += dE;
        return dE;
    }

    // Queue a compute step's active participants (pure prompt, pure decode, hybrid, or spec draft).
    void record_batch(
        const energy_step_participant * parts,
        const energy_attr_key * attrs,
        size_t n) {
        if (!sensor_valid || n == 0) {
            return;
        }
        uint32_t n_active = 0;
        for (size_t i = 0; i < n; ++i) {
            if (parts[i].n_tokens > 0) {
                ++n_active;
            }
        }
        if (n_active == 0) {
            return;
        }

        for (size_t i = 0; i < n; ++i) {
            if (parts[i].n_tokens == 0) {
                continue;
            }
            const uint64_t w = energy_shapley_weight_nj(params, parts[i], n_active);
            bool merged = false;
            for (auto & p : pending) {
                if (p.slot_id == parts[i].slot_id &&
                    p.task_id == parts[i].task_id &&
                    p.phase == parts[i].phase) {
                    p.weight_nj = energy_sat_add_u64(p.weight_nj, w);
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                energy_pending_work pw;
                pw.slot_id   = parts[i].slot_id;
                pw.task_id   = parts[i].task_id;
                pw.phase     = parts[i].phase;
                pw.attr      = attrs[i];
                pw.weight_nj = w;
                pending.push_back(std::move(pw));
            }
        }
    }

    // Flush all pending compute participants after GPU synchronization.
    template <typename Fn>
    uint64_t flush_sync(uint64_t e_now, int64_t t_now_us, Fn && on_credit) {
        if (!sensor_valid) {
            pending.clear();
            return 0ULL;
        }
        if (pending.empty()) {
            return 0ULL;
        }
        const int64_t  dt_us = (t_now_us >= t_last_us) ? (t_now_us - t_last_us) : 0;
        const uint64_t dE    = energy_safe_delta_uj(e_now, e_last_uj, dt_us, params.max_power_w);
        e_last_uj = e_now;
        t_last_us = t_now_us;

        const size_t n = pending.size();
        constexpr size_t STACK_CAP = 64;
        uint64_t w_stack[STACK_CAP];
        uint64_t s_stack[STACK_CAP];
        std::vector<uint64_t> w_heap;
        std::vector<uint64_t> s_heap;
        uint64_t * w_ptr = w_stack;
        uint64_t * s_ptr = s_stack;
        if (n > STACK_CAP) {
            w_heap.resize(n);
            s_heap.resize(n);
            w_ptr = w_heap.data();
            s_ptr = s_heap.data();
        }
        for (size_t i = 0; i < n; ++i) {
            w_ptr[i] = pending[i].weight_nj;
        }

        energy_apportion_hamilton(dE, w_ptr, s_ptr, n);
        e_hw_total_uj += dE;

        for (size_t i = 0; i < n; ++i) {
            const uint64_t share = s_ptr[i];
            if (share == 0) {
                continue;
            }
            if (pending[i].phase == ENERGY_PHASE_PROMPT) {
                e_prompt_total_uj += share;
            } else {
                e_predict_total_uj += share;
            }
            ledger.add_energy(pending[i].attr, pending[i].phase, share);
            on_credit(pending[i].slot_id, pending[i].task_id, pending[i].phase, share);
        }

        pending.clear();
        return dE;
    }

    server_energy_snapshot make_snapshot() const {
        server_energy_snapshot snap;
        snap.sensor_active       = sensor_valid;
        snap.e_hw_total_uj       = e_hw_total_uj;
        snap.e_prompt_total_uj   = e_prompt_total_uj;
        snap.e_predict_total_uj  = e_predict_total_uj;
        snap.e_ready_total_uj    = e_ready_total_uj;
        snap.sessions            = ledger.entries;
        snap.overflow_prompt_uj  = ledger.overflow_prompt_uj;
        snap.overflow_predict_uj = ledger.overflow_predict_uj;
        return snap;
    }
};

// Thread-safe wrapper for server_context_impl: guards concurrent /metrics scrapes
// running on the yield_to_queue worker thread against main-thread decode transitions.
// Mutex is NEVER held across GPU compute or yield_to_queue.
class server_energy_tracker {
public:
    class compute_scope {
    public:
        explicit compute_scope(server_energy_tracker * owner) : owner_(owner) {}
        compute_scope(const compute_scope &) = delete;
        compute_scope & operator=(const compute_scope &) = delete;
        compute_scope(compute_scope && o) noexcept : owner_(o.owner_) { o.owner_ = nullptr; }
        ~compute_scope() {
            if (owner_) {
                owner_->end_compute();
            }
        }
    private:
        server_energy_tracker * owner_ = nullptr;
    };

    void init_from_env(int64_t t_now_us) {
        std::lock_guard<std::mutex> lock(mu_);
        const char * env_file = std::getenv("LLAMA_ENERGY_FILE");
        if (env_file == nullptr || *env_file == '\0') {
            energy_file_.clear();
            odo_.sensor_valid = false;
            return;
        }
        energy_file_ = env_file;
        odo_.params.e0_uj                     = energy_parse_env_u64("LLAMA_ENERGY_E0_UJ",                     odo_.params.e0_uj);
        odo_.params.alpha_prompt_uj           = energy_parse_env_u64("LLAMA_ENERGY_ALPHA_PROMPT_UJ",           odo_.params.alpha_prompt_uj);
        odo_.params.alpha_predict_uj          = energy_parse_env_u64("LLAMA_ENERGY_ALPHA_PREDICT_UJ",          odo_.params.alpha_predict_uj);
        odo_.params.beta_prompt_uj_per_mpair  = energy_parse_env_u64("LLAMA_ENERGY_BETA_PROMPT_UJ_PER_MPAIR",  odo_.params.beta_prompt_uj_per_mpair);
        odo_.params.beta_predict_uj_per_mpair = energy_parse_env_u64("LLAMA_ENERGY_BETA_PREDICT_UJ_PER_MPAIR", odo_.params.beta_predict_uj_per_mpair);
        odo_.params.max_power_w               = energy_parse_env_u64("LLAMA_ENERGY_MAX_POWER_W",               odo_.params.max_power_w);
        const uint64_t max_sess               = energy_parse_env_u64("LLAMA_ENERGY_MAX_SESSIONS",              64ULL);
        odo_.ledger.max_entries               = (size_t) (max_sess > 0 ? max_sess : 64ULL);

        sleeping_       = false;
        needs_reanchor_ = false;
        in_compute_     = false;

        uint64_t e_init = 0;
        if (energy_read_sysfs_u64(energy_file_, e_init)) {
            odo_.init(e_init, t_now_us);
        } else {
            odo_.sensor_valid = false;
        }
    }

    bool active() const {
        std::lock_guard<std::mutex> lock(mu_);
        return odo_.sensor_valid;
    }

    bool has_pending() const {
        std::lock_guard<std::mutex> lock(mu_);
        return odo_.has_pending();
    }

    // Called immediately before submitting GPU compute (outside yield_to_queue).
    // Sweeps idle ready energy if no async compute is pending, then marks in_compute = true.
    compute_scope begin_compute(int64_t t_now_us) {
        std::lock_guard<std::mutex> lock(mu_);
        if (odo_.sensor_valid && !sleeping_) {
            if (needs_reanchor_) {
                try_reanchor_locked(t_now_us);
            } else if (!in_compute_ && !odo_.has_pending()) {
                uint64_t e_now = 0;
                if (energy_read_sysfs_u64(energy_file_, e_now)) {
                    odo_.sweep_ready(e_now, t_now_us);
                } else {
                    needs_reanchor_ = true;
                }
            }
        }
        in_compute_ = true;
        return compute_scope(this);
    }

    void end_compute() {
        std::lock_guard<std::mutex> lock(mu_);
        in_compute_ = false;
    }

    void record_batch(
        const energy_step_participant * parts,
        const energy_attr_key * attrs,
        size_t n) {
        std::lock_guard<std::mutex> lock(mu_);
        if (sleeping_) {
            return;
        }
        odo_.record_batch(parts, attrs, n);
    }

    template <typename Fn>
    uint64_t flush_sync(int64_t t_now_us, Fn && on_credit) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!odo_.sensor_valid || !odo_.has_pending()) {
            return 0ULL;
        }
        if (sleeping_) {
            odo_.pending.clear();
            return 0ULL;
        }
        if (needs_reanchor_) {
            odo_.pending.clear();
            try_reanchor_locked(t_now_us);
            return 0ULL;
        }
        uint64_t e_now = 0;
        if (!energy_read_sysfs_u64(energy_file_, e_now)) {
            odo_.pending.clear();
            needs_reanchor_ = true;
            return 0ULL;
        }
        return odo_.flush_sync(e_now, t_now_us, std::forward<Fn>(on_credit));
    }

    // Called when entering sleep: sweep final loaded-idle energy before unloading.
    void on_sleep(int64_t t_now_us) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!odo_.sensor_valid) {
            sleeping_ = true;
            return;
        }
        if (!sleeping_ && !needs_reanchor_ && !odo_.has_pending()) {
            uint64_t e_now = 0;
            if (energy_read_sysfs_u64(energy_file_, e_now)) {
                odo_.sweep_ready(e_now, t_now_us);
            }
        }
        odo_.pending.clear();
        sleeping_   = true;
        in_compute_ = false;
    }

    // Called after waking from sleep and reloading the model: re-anchor without
    // attributing unloaded sleep draw to ready energy, even if the first read fails.
    void on_wake(int64_t t_now_us) {
        std::lock_guard<std::mutex> lock(mu_);
        sleeping_ = false;
        if (!odo_.sensor_valid) {
            return;
        }
        needs_reanchor_ = true;
        try_reanchor_locked(t_now_us);
    }

    // Thread-safe snapshot for /metrics (called from main thread or yield worker thread).
    // Sweeps idle ready energy ONLY when awake, anchored, not yielding, not in compute,
    // no pending batch, and no slot is processing.
    server_energy_snapshot snapshot(bool is_yielding, bool any_slot_processing, int64_t t_now_us) {
        std::lock_guard<std::mutex> lock(mu_);
        if (odo_.sensor_valid && !sleeping_ && !is_yielding && !in_compute_ && !any_slot_processing && !odo_.has_pending()) {
            if (needs_reanchor_) {
                try_reanchor_locked(t_now_us);
            } else {
                uint64_t e_now = 0;
                if (energy_read_sysfs_u64(energy_file_, e_now)) {
                    odo_.sweep_ready(e_now, t_now_us);
                }
            }
        }
        return odo_.make_snapshot();
    }

private:
    bool try_reanchor_locked(int64_t t_now_us) {
        uint64_t e_now = 0;
        if (energy_read_sysfs_u64(energy_file_, e_now)) {
            odo_.reanchor(e_now, t_now_us);
            needs_reanchor_ = false;
            return true;
        }
        return false;
    }

    mutable std::mutex mu_;
    std::string        energy_file_;
    bool               in_compute_     = false;
    bool               sleeping_       = false;
    bool               needs_reanchor_ = false;
    energy_odometer    odo_;
};
