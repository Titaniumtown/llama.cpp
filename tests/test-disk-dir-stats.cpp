// Disk tier (--cache-disk-dir) Prometheus stats accounting: saves, duplicate skips,
// loads, evictions, LoRA skips, and directory footprint exposed via disk_get_stats().
//
// Build and run without a model:
//   cmake --build build --target test-disk-dir-stats && ./build/bin/test-disk-dir-stats
#include "server-slot-sched.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
    printf("ok: %s\n", what);
}

struct temp_dir_guard {
    fs::path path;

    temp_dir_guard() {
        const auto base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; attempt++) {
            fs::path cand = base / ("test-disk-dir-stats-" + std::to_string(server_prompt_cache_self_pid()) + "-" + std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directory(cand, ec) && !ec) {
                path = cand;
                return;
            }
        }
        fprintf(stderr, "FAIL: could not create temp dir\n");
        exit(1);
    }

    ~temp_dir_guard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

static server_prompt_cache_state make_state(llama_token base_tok, size_t n_tokens, size_t main_bytes) {
    server_prompt_cache_state st;
    llama_tokens toks;
    toks.reserve(n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        toks.push_back(base_tok + (llama_token) i);
    }
    st.prompt.tokens = server_tokens(toks, false);
    st.data.main.resize(main_bytes);
    for (size_t i = 0; i < main_bytes; i++) {
        st.data.main[i] = (uint8_t) ((i * 17 + (size_t) base_tok) & 0xff);
    }
    return st;
}

int main() {
    temp_dir_guard tmp;

    server_prompt_cache cache(0, 0, 8, 4096);
    cache.disk_dir         = tmp.path.string();
    cache.disk_limit       = 0;
    cache.disk_fingerprint = 0x1122334455667788ull;
    cache.slot_tokens      = 4096;

    // 1. Initial stats are all zero.
    {
        const auto st = cache.disk_get_stats();
        check(st.n_saves == 0 && st.n_loads == 0 && st.n_evictions == 0, "initial counters zero");
        check(st.n_files == 0 && st.size == 0 && st.n_skips_lora == 0, "initial footprint and skips zero");
    }

    // 2. LoRA state is skipped and counted.
    {
        auto st_lora = make_state(100, 32, 1024);
        common_adapter_lora_info lora;
        lora.path  = "test.lora";
        lora.scale = 1.0f;
        st_lora.prompt.lora.push_back(lora);
        cache.disk_spill(st_lora);

        const auto st = cache.disk_get_stats();
        check(st.n_skips_lora == 1, "lora skip incremented");
        check(st.n_saves == 0 && st.n_files == 0, "lora state not written");
    }

    // 3. First save records bytes, count, and footprint.
    uint64_t first_size = 0;
    {
        auto st_a = make_state(1000, 64, 4096);
        cache.disk_spill(st_a);
        cache.disk_flush();

        const auto st = cache.disk_get_stats();
        check(st.n_saves == 1, "first save counted");
        check(st.size_saved > 4096, "first save bytes recorded");
        check(st.n_files == 1 && st.size == st.size_saved, "footprint matches saved file");
        first_size = st.size;
    }

    // 4. Duplicate save of identical tokens and size is skipped without incrementing n_saves.
    {
        auto st_a_dup = make_state(1000, 64, 4096);
        cache.disk_spill(st_a_dup);
        cache.disk_flush();

        const auto st = cache.disk_get_stats();
        check(st.n_saves == 1, "duplicate entry did not increment n_saves");
        check(st.size_saved == first_size, "duplicate entry did not add size_saved");
        check(st.n_files == 1 && st.size == first_size, "footprint unchanged after duplicate");
    }

    // 5. Fetch reads entry back and increments n_loads and size_loaded.
    {
        server_prompt_cache::disk_hit hit;
        check(cache.disk_states.size() == 1, "index holds saved entry");
        hit.path    = cache.disk_states[0].path;
        hit.size    = cache.disk_states[0].size;
        hit.lcp     = 64;
        hit.keep    = 1.0f;
        hit.sim     = 1.0f;
        hit.partial = true; // read in place without claiming away the entry

        server_prompt_cache_state loaded;
        check(cache.disk_fetch(hit, loaded), "disk_fetch restored saved entry");
        check(loaded.data.main.size() == 4096, "restored payload matches");

        const auto st = cache.disk_get_stats();
        check(st.n_loads == 1, "load count incremented");
        check(st.size_loaded == first_size, "loaded bytes recorded");
    }

    // 6. Second save under tight disk_limit evicts one entry and increments n_evictions.
    {
        cache.disk_limit = (size_t) first_size;
        auto st_b = make_state(5000, 64, 4096);
        cache.disk_spill(st_b);
        cache.disk_flush();

        const auto st = cache.disk_get_stats();
        check(st.n_saves == 2, "second save counted");
        check(st.n_evictions == 1, "eviction counted when disk_limit exceeded");
        check(st.n_files == 1 && st.size <= cache.disk_limit, "footprint stays within disk_limit");
    }

    // 7. Prometheus formatting exposes every counter and gauge from disk_get_stats().
    {
        server_task_result_metrics res;
        res.cache_disk = cache.disk_get_stats();
        const std::string prom = res.to_metrics();
        check(prom.find("llamacpp:prompt_cache_disk_saves_total 2\n") != std::string::npos, "prom saves_total");
        check(prom.find("llamacpp:prompt_cache_disk_loads_total 1\n") != std::string::npos, "prom loads_total");
        check(prom.find("llamacpp:prompt_cache_disk_evictions_total 1\n") != std::string::npos, "prom evictions_total");
        check(prom.find("llamacpp:prompt_cache_disk_files 1\n") != std::string::npos, "prom disk_files");
        check(prom.find("llamacpp:prompt_cache_disk_skips_total{reason=\"lora\"} 1\n") != std::string::npos, "prom lora skips");
    }

    printf("all ok\n");
    return 0;
}
