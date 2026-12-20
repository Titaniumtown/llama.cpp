// Build and run without a model: unit and property-based tests for hardware energy accounting.

#include "server-energy.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static void test_causal_attn_pairs() {
    assert(energy_causal_attn_pairs(0, 0) == 0ULL);
    assert(energy_causal_attn_pairs(0, 1000) == 0ULL);
    assert(energy_causal_attn_pairs(1, 0) == 0ULL);
    assert(energy_causal_attn_pairs(1, 4096) == 4096ULL);
    assert(energy_causal_attn_pairs(4, 0) == 6ULL);
    assert(energy_causal_attn_pairs(512, 8192) == 512ULL * 8192ULL + 512ULL * 511ULL / 2ULL);
    assert(energy_causal_attn_pairs(UINT32_MAX, UINT32_MAX) == UINT64_MAX);
}

static void test_safe_delta() {
    // Normal monotonic advance within ceiling
    assert(energy_safe_delta_uj(10500000ULL, 10000000ULL, 1000000LL, 1000ULL) == 500000ULL);
    // Counter wrap / GPU reset returns 0
    assert(energy_safe_delta_uj(100ULL, 10000000ULL, 1000000LL, 1000ULL) == 0ULL);
    // Spike above max_power_w * max(dt, 1s) rejected
    assert(energy_safe_delta_uj(5000000000ULL, 10000000ULL, 1000000LL, 1000ULL) == 0ULL);
    // Negative dt safely floors span to 1s
    assert(energy_safe_delta_uj(10500000ULL, 10000000ULL, -500LL, 1000ULL) == 500000ULL);
}

static void test_shapley_and_delineation() {
    const energy_model_params p = energy_model_params_default();

    energy_step_participant pp{ 0, 10, ENERGY_PHASE_PROMPT,  512, 8192 };
    energy_step_participant tg{ 1, 11, ENERGY_PHASE_PREDICT, 1,   16384 };

    const uint64_t w_pp = energy_shapley_weight_nj(p, pp, 2);
    const uint64_t w_tg = energy_shapley_weight_nj(p, tg, 2);
    assert(w_pp > 0 && w_tg > 0);
    assert(w_pp > w_tg);

    // Deeper KV context strictly increases decode weight
    energy_step_participant tg_deep{ 1, 11, ENERGY_PHASE_PREDICT, 1, 65536 };
    assert(energy_shapley_weight_nj(p, tg_deep, 2) > w_tg);

    // Dummy participant (0 tokens) gets 0 weight
    energy_step_participant dummy{ 2, 12, ENERGY_PHASE_PROMPT, 0, 1000 };
    assert(energy_shapley_weight_nj(p, dummy, 2) == 0ULL);
}

static void test_hamilton_properties() {
    std::mt19937_64 rng(0xC0FFEE42ULL);
    for (int trial = 0; trial < 20000; ++trial) {
        const size_t n = (trial % 250 == 0) ? (65 + (rng() % 32)) : (1 + (rng() % 12));
        std::vector<uint64_t> w(n), out(n);
        unsigned __int128 w_sum = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = rng() % 10;
            w[i] = (r == 0) ? 0ULL : (r == 1 ? (rng() % 7) : (rng() % 1000000000000ULL));
            w_sum += w[i];
        }
        const uint64_t total_uj = (trial % 15 == 0) ? (rng() % 17) : (rng() % 5000000000ULL);
        energy_apportion_hamilton(total_uj, w.data(), out.data(), n);

        unsigned __int128 sum = 0;
        for (size_t i = 0; i < n; ++i) {
            sum += out[i];
        }
        assert(sum == (unsigned __int128) total_uj);

        if (w_sum > 0) {
            for (size_t i = 0; i < n; ++i) {
                if (w[i] == 0) {
                    assert(out[i] == 0ULL);
                }
                const unsigned __int128 num = (unsigned __int128) total_uj * (unsigned __int128) w[i];
                const uint64_t fl = (uint64_t) (num / w_sum);
                const uint64_t cl = (num % w_sum == 0) ? fl : (fl + 1ULL);
                assert(out[i] >= fl && out[i] <= cl);
            }
        }
    }
}

static void test_odometer_conservation_and_ledger() {
    std::mt19937_64 rng(0xBEEF1337ULL);
    energy_odometer odo;
    odo.ledger.max_entries = 4;
    uint64_t hw = 1000000000ULL;
    int64_t  t  = 1000000LL;
    odo.init(hw, t);

    uint64_t credited_prompt = 0;
    uint64_t credited_predict = 0;

    for (int step = 0; step < 30000; ++step) {
        const uint64_t action = rng() % 10;
        const int64_t dt = 10000LL + (int64_t) (rng() % 200000ULL);
        t += dt;

        if (action == 0) {
            hw = rng() % 500ULL; // GPU counter wrap/reset
        } else if (action == 1) {
            hw += 999999999999ULL; // sysfs glitch spike
        } else {
            hw += (rng() % 40000000ULL); // plausible <= 40 J step
        }

        if (action == 2 || action == 3) {
            odo.sweep_ready(hw, t);
        } else {
            const size_t k = 1 + (rng() % 4);
            std::vector<energy_step_participant> parts(k);
            std::vector<energy_attr_key> attrs(k);
            for (size_t i = 0; i < k; ++i) {
                parts[i].slot_id      = (int32_t) i;
                parts[i].task_id      = (int32_t) (100 + (step / 20));
                parts[i].phase        = (rng() & 1) ? ENERGY_PHASE_PROMPT : ENERGY_PHASE_PREDICT;
                parts[i].n_tokens     = (parts[i].phase == ENERGY_PHASE_PROMPT) ? (uint32_t) (1 + rng() % 512) : (uint32_t) (1 + rng() % 3);
                parts[i].kv_start_pos = (uint32_t) (rng() % 65536);
                const int sid = (int) (rng() % 8); // exceeds max_entries=4 to exercise overflow
                attrs[i].session      = "sess_" + std::to_string(sid);
                attrs[i].session_name = "name_" + std::to_string(sid);
                attrs[i].agent        = "agent_" + std::to_string(sid % 3);
                attrs[i].role         = (sid % 2 == 0) ? "default" : "task";
                attrs[i].kind         = "turn";
            }
            odo.record_batch(parts.data(), attrs.data(), k);

            if ((rng() % 3) != 0) {
                odo.flush_sync(hw, t, [&](int32_t, int32_t, energy_phase ph, uint64_t uj) {
                    if (ph == ENERGY_PHASE_PROMPT) {
                        credited_prompt += uj;
                    } else {
                        credited_predict += uj;
                    }
                });
            }
        }

        // Exact global conservation
        assert(odo.e_hw_total_uj == odo.e_prompt_total_uj + odo.e_predict_total_uj + odo.e_ready_total_uj);
        // Exact session ledger + overflow conservation
        assert(odo.ledger.total_prompt_uj() == odo.e_prompt_total_uj);
        assert(odo.ledger.total_predict_uj() == odo.e_predict_total_uj);
        assert(odo.ledger.entries.size() <= odo.ledger.max_entries);
        // Exact callback credit conservation
        assert(credited_prompt == odo.e_prompt_total_uj);
        assert(credited_predict == odo.e_predict_total_uj);
    }
}

static void test_tracker_file_and_yield_isolation() {
    const std::string path = "/tmp/test-server-energy-hwmon-" + std::to_string((unsigned long long) std::rand()) + ".txt";
    auto write_e = [&](uint64_t uj) {
        std::ofstream f(path, std::ios::trunc);
        f << uj << "\n";
    };

    write_e(100000000ULL);
    setenv("LLAMA_ENERGY_FILE", path.c_str(), 1);
    setenv("LLAMA_ENERGY_MAX_SESSIONS", "2", 1);

    server_energy_tracker tracker;
    tracker.init_from_env(1000000LL);
    assert(tracker.active());

    // Idle ready sweep: +5 J
    write_e(105000000ULL);
    auto s1 = tracker.snapshot(false, false, 2000000LL);
    assert(s1.sensor_active);
    assert(s1.e_ready_total_uj == 5000000ULL);
    assert(s1.e_hw_total_uj == 5000000ULL);

    // During compute yield, a concurrent /metrics scrape MUST NOT steal energy into ready!
    {
        auto guard = tracker.begin_compute(2100000LL);
        write_e(125000000ULL); // +20 J during active GPU compute
        auto during = tracker.snapshot(true, true, 2200000LL);
        assert(during.e_ready_total_uj == 5000000ULL);
        assert(during.e_hw_total_uj == 5000000ULL);

        energy_step_participant pp{ 0, 1, ENERGY_PHASE_PROMPT, 512, 0 };
        energy_attr_key attr{ "s1", "my-session", "main", "default", "turn" };
        tracker.record_batch(&pp, &attr, 1);
        uint64_t slot0_pp = 0;
        tracker.flush_sync(2300000LL, [&](int32_t sid, int32_t tid, energy_phase ph, uint64_t uj) {
            assert(sid == 0 && tid == 1 && ph == ENERGY_PHASE_PROMPT);
            slot0_pp += uj;
        });
        assert(slot0_pp == 20000000ULL);
    }

    auto s2 = tracker.snapshot(false, false, 2300000LL);
    assert(s2.e_prompt_total_uj == 20000000ULL);
    assert(s2.e_ready_total_uj == 5000000ULL);
    assert(s2.e_hw_total_uj == 25000000ULL);
    assert(s2.sessions.size() == 1);
    assert(s2.sessions[0].key.session == "s1");
    assert(s2.sessions[0].prompt_uj == 20000000ULL);

    // Sleep & wake: energy burned during unloaded sleep must NOT enter ready_total,
    // even if a /metrics snapshot arrives mid-sleep or on_wake sees a transient sysfs failure.
    tracker.on_sleep(3000000LL);
    write_e(400000000ULL);
    auto mid_sleep = tracker.snapshot(false, false, 4000000LL);
    assert(mid_sleep.e_ready_total_uj == 5000000ULL);
    assert(mid_sleep.e_hw_total_uj == 25000000ULL);

    // Simulate transient sysfs disappearance during wake
    std::remove(path.c_str());
    tracker.on_wake(10000000LL);
    // Sensor returns at a much higher counter: must re-anchor, NOT sweep into ready_total
    write_e(500000000ULL);
    auto s3 = tracker.snapshot(false, false, 11000000LL);
    assert(s3.e_ready_total_uj == 5000000ULL);
    assert(s3.e_hw_total_uj == 25000000ULL);

    // Simulate sysfs read failure during flush_sync: unmeasured compute must re-anchor
    // rather than leaking into ready_total on the next successful snapshot.
    {
        auto guard = tracker.begin_compute(12000000LL);
        energy_step_participant pp{ 0, 2, ENERGY_PHASE_PROMPT, 256, 0 };
        energy_attr_key attr{ "s2", "session-2", "main", "default", "turn" };
        tracker.record_batch(&pp, &attr, 1);
        std::remove(path.c_str());
        uint64_t credited = 0;
        tracker.flush_sync(12500000LL, [&](int32_t, int32_t, energy_phase, uint64_t uj) {
            credited += uj;
        });
        assert(credited == 0ULL);
    }
    write_e(540000000ULL); // +40 J during failed flush
    auto s4 = tracker.snapshot(false, false, 13000000LL);
    assert(s4.e_ready_total_uj == 5000000ULL);
    assert(s4.e_hw_total_uj == 25000000ULL);
    // Subsequent idle interval (+3 J) sweeps cleanly after re-anchor
    write_e(543000000ULL);
    auto s5 = tracker.snapshot(false, false, 14000000LL);
    assert(s5.e_ready_total_uj == 8000000ULL);
    assert(s5.e_hw_total_uj == 28000000ULL);

    std::remove(path.c_str());
    unsetenv("LLAMA_ENERGY_FILE");
    unsetenv("LLAMA_ENERGY_MAX_SESSIONS");
}

static void test_overflow_sentinel_collision_guard() {
    energy_session_ledger ledger;
    ledger.max_entries = 1;
    // Client maliciously sends the reserved __overflow__ sentinel across all labels
    energy_attr_key spoofing{ "__overflow__", "__overflow__", "__overflow__", "__overflow__", "__overflow__" };
    ledger.add_energy(spoofing, ENERGY_PHASE_PROMPT, 1000ULL);
    // Second distinct session triggers the real overflow bucket
    energy_attr_key other{ "s2", "s2", "a2", "r2", "k2" };
    ledger.add_energy(other, ENERGY_PHASE_PROMPT, 2000ULL);

    assert(ledger.entries.size() == 1);
    assert(ledger.entries[0].key.session != "__overflow__");
    assert(ledger.entries[0].key.agent != "__overflow__");
    assert(ledger.entries[0].prompt_uj == 1000ULL);
    assert(ledger.overflow_prompt_uj == 2000ULL);
    assert(ledger.total_prompt_uj() == 3000ULL);
}

int main() {
    test_causal_attn_pairs();
    test_safe_delta();
    test_shapley_and_delineation();
    test_hamilton_properties();
    test_odometer_conservation_and_ledger();
    test_tracker_file_and_yield_isolation();
    test_overflow_sentinel_collision_guard();
    std::printf("test-server-energy: PASS\n");
    return 0;
}
