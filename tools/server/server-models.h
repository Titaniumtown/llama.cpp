#pragma once

#include "common.h"
#include "download.h"
#include "preset.h"
#include "server-common.h"
#include "server-http.h"
#include "server-models-pool.h"
#include "server-models-sched.h"
#include "server-queue.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * state diagram:
 *
 * DOWNLOADING ──► DOWNLOADED ──► (replaced by new instance)
 *
 * UNLOADED ──► LOADING ──► LOADED ◄──── SLEEPING
 *  ▲            │            │               ▲
 *  └───failed───┘            │               │
 *  ▲                         └──sleeping─────┘
 *  └────────unloaded─────────┘
 */
enum server_model_status {
    // TODO: also add downloading state when the logic is added
    SERVER_MODEL_STATUS_DOWNLOADING,
    SERVER_MODEL_STATUS_INCOMPLETE, // a download that never finished, listed without an instance
    SERVER_MODEL_STATUS_DOWNLOADED,
    SERVER_MODEL_STATUS_UNLOADED,
    SERVER_MODEL_STATUS_LOADING,
    SERVER_MODEL_STATUS_LOADED,
    SERVER_MODEL_STATUS_SLEEPING
};

enum server_model_source {
    SERVER_MODEL_SOURCE_PRESET,
    SERVER_MODEL_SOURCE_MODELS_DIR,
    SERVER_MODEL_SOURCE_CACHE,
    SERVER_MODEL_SOURCE_SPAWNED, // started through the service API with its own args
};

static std::string server_model_status_to_string(server_model_status status) {
    switch (status) {
        case SERVER_MODEL_STATUS_DOWNLOADING: return "downloading";
        case SERVER_MODEL_STATUS_INCOMPLETE:  return "incomplete";
        case SERVER_MODEL_STATUS_DOWNLOADED:  return "downloaded";
        case SERVER_MODEL_STATUS_UNLOADED:    return "unloaded";
        case SERVER_MODEL_STATUS_LOADING:     return "loading";
        case SERVER_MODEL_STATUS_LOADED:      return "loaded";
        case SERVER_MODEL_STATUS_SLEEPING:    return "sleeping";
        default:                              return "unknown";
    }
}

static std::string server_model_source_to_string(server_model_source source) {
    switch (source) {
        case SERVER_MODEL_SOURCE_PRESET:     return "preset";
        case SERVER_MODEL_SOURCE_MODELS_DIR: return "models_dir";
        case SERVER_MODEL_SOURCE_CACHE:      return "cache";
        case SERVER_MODEL_SOURCE_SPAWNED:    return "spawned";
        default:                             return "unknown";
    }
}

struct server_model_meta {
    server_model_source source = SERVER_MODEL_SOURCE_CACHE;
    common_preset preset;
    std::string name;
    std::set<std::string> aliases; // additional names that resolve to this model
    std::set<std::string> tags;    // informational tags, not used for routing
    int port = 0;
    server_model_status status = SERVER_MODEL_STATUS_UNLOADED;
    int64_t last_used = 0; // for LRU unloading
    std::vector<std::string> args; // args passed to the model instance, will be populated by render_args()
    json loaded_info; // info to be reflected via /v1/models endpoint ; if in DOWNLOADING state, it should contain download progress info
    json progress; // reflect load or download progress info, if any
    int exit_code = 0; // exit code of the model instance process (only valid if status == FAILED)
    int stop_timeout = 0; // seconds to wait before force-killing the model instance during shutdown
    bool hidden = false; // hidden from GET /models, but still accept if requested
    json architecture = server_model_architecture_json(false, false, false, {"text"});
    uint32_t n_ctx_train = 0; // trained context, read from the GGUF metadata; 0 when unknown

    // only populated with --models-memory-margin, see server_models_sched
    server_model_memory_info memory = {};

    // a spawned model runs in the cwd and with the extra env of the request that started it
    std::string              spawn_cwd = {};
    std::vector<std::string> spawn_env = {}; // KEY=VALUE

    // a spawned model stopped to make room keeps its entry, so an autoload runs it with the same args
    bool evicted = false;

    // preset-only options, see parse_instance_options()
    std::string              pool           = {}; // replica of this pool, empty for a plain model
    std::vector<std::string> child_env      = {}; // KEY=VALUE added to the child environment
    std::string              child_launcher = {}; // run `<launcher> <llama-server> <args...>`
    int                      drain_timeout = 0;   // seconds an unload waits for in-flight requests
    int                      fixed_port    = 0;   // port the preset asks for, 0 = any free port
    int                      pool_priority    = 0;   // dispatch tie-break among equally free replicas, lower first
    double                   pool_decode_tps  = 0.0; // per-replica solo decode tok/s (<= 0 falls back to --pool-decode-tps)
    double                   pool_prefill_tps = 0.0; // per-replica prefill tok/s (<= 0 falls back to --pool-prefill-tps)

    // replica state
    int  slots          = 0;     // concurrent requests the child takes, valid once slots_known
    int  max_slots      = 0;     // initial configured slot ceiling, valid once slots_known
    bool slots_known    = false;
    bool slots_resizing = false; // POST /models/slots in flight for this instance
    int  pool_in_flight = 0;     // requests the router dispatched to this replica and that are not done
    std::chrono::steady_clock::time_point pool_prefill_until = {}; // estimated completion of committed prefill backlog
    bool draining       = false; // unload requested, takes no new request
    bool held           = false; // unloaded on purpose, a crash restart leaves it down

    bool is_replica() const {
        return !pool.empty();
    }

    bool is_spawned() const {
        return source == SERVER_MODEL_SOURCE_SPAWNED;
    }

    bool is_ready() const {
        return status == SERVER_MODEL_STATUS_LOADED;
    }

    bool is_running() const {
        return status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_LOADING || status == SERVER_MODEL_STATUS_SLEEPING;
    }

    bool is_ready_or_sleep() const {
        return status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_SLEEPING;
    }

    bool is_failed() const {
        return status == SERVER_MODEL_STATUS_UNLOADED && exit_code != 0;
    }

    void update_args(common_preset_context & ctx_presets, std::string bin_path);
    void update_caps(const common_params & base);
};

// a download that never finished: the tag it was asked under, the sidecar kinds it
// pulls and the partial files its plan writes
struct server_unfinished_download {
    std::string                          model;
    std::vector<std::string>             sidecars;
    std::vector<common_download_partial> partials;
};

// the downloads that never finished, recorded next to the model cache. The cache names
// partial files after their content hash, so this record is the only trace of what is
// still incomplete: it lets a restarted router list, resume or remove them
// a partial another recorded download also writes is never deleted
// these functions are thread-safe
struct server_unfinished_downloads {
    // read the record an earlier run left
    void load();

    // record a download that starts, replacing an earlier record of the same model,
    // and delete the partials of that record the new plan no longer writes
    void add(const server_unfinished_download & download);

    // forget a download whose files are complete
    void forget(const std::string & model);

    // forget a download and delete its partials; returns false when it is not recorded
    bool remove(const std::string & model);

    // drop the sidecar `kind` from a download and delete its partials; returns false
    // when the download is not recorded with that kind
    bool remove_sidecar(const std::string & model, const std::string & kind);

    // every recorded download
    std::vector<server_unfinished_download> get_all();

private:
    std::mutex mutex;
    std::vector<server_unfinished_download> downloads;

    // write the record back; callers hold the mutex
    void save();

    // delete the partials of `parts` no recorded download writes; callers hold the mutex
    void delete_partials(const std::vector<common_download_partial> & parts);
};

// broadcasts model events to the clients of GET /models/sse, used by both router and single-model mode
struct server_models_sse {
    // send the last event to each new client, for single-model mode where GET /models is unavailable while loading
    const bool replay_last;

    server_models_sse(bool replay_last = false) : replay_last(replay_last) {}

    // thread-safe
    void notify(const std::string & event, const std::string & model_id, const json & data = nullptr);

    // handler for GET /models/sse, a client is disconnected once should_stop() returns true
    server_http_context::handler_t make_handler(std::function<bool()> should_stop);

private:
    std::mutex      mutex;
    json            last_event;
    server_response queue;
};

struct server_models_routes;
struct server_monitor; // defined in server-models.cpp

// the last lines a child wrote, for the service logs route; closed once the child exited
struct server_log_ring {
    static constexpr size_t max_lines = 2000;

    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::string> lines;
    uint64_t first  = 0; // sequence number of lines.front()
    bool     closed = false;

    void push(const std::string & line) {
        std::lock_guard<std::mutex> lk(mutex);
        lines.push_back(line);
        if (lines.size() > max_lines) {
            lines.pop_front();
            first++;
        }
        cv.notify_all();
    }

    void close() {
        std::lock_guard<std::mutex> lk(mutex);
        closed = true;
        cv.notify_all();
    }

    // the lines from `seq` on, waiting up to timeout_ms for new ones; false once closed and drained
    bool read(uint64_t & seq, std::vector<std::string> & out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mutex);
        cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return closed || first + lines.size() > seq; });
        if (seq < first) {
            seq = first; // the reader fell behind the ring
        }
        for (size_t i = seq - first; i < lines.size(); i++) {
            out.push_back(lines[i]);
        }
        seq = first + lines.size();
        return !(closed && out.empty());
    }
};

struct server_models {
    friend struct server_models_routes;
    friend struct server_models_sched;
    friend struct server_monitor;

private:
    struct instance_t {
        std::shared_ptr<server_subproc> subproc; // shared with the monitor thread
        server_model_meta meta;
        int req_count = 0; // number of active proxy requests

        // replicas: told apart from an earlier instance of the name, a restart backoff that
        // outlives the instance, and the start of the current one
        uint64_t gen = 0;
        uint64_t slots_resize_gen = 0;
        int      restart_backoff_ms = 1000;
        int64_t  started_ms = 0;
        bool     slots_fetching = false;

        // a drain in progress: its thread stops the instance at the deadline, a later unload may lower it
        bool drain_active = false;
        std::chrono::steady_clock::time_point drain_deadline = {};
        bool download_stop_requested = false; // a client asked the download to stop (pause or cancel)

        // the entry a spawned model took the name of, put back when it exits
        std::optional<server_model_meta> shadow = std::nullopt;

        // the output of this child, also in log_rings under the model name
        std::shared_ptr<server_log_ring> log = nullptr;

        bool occupies_slot() const {
            return meta.is_running();
        }

        bool can_proxy() const {
            return subproc && meta.is_running();
        }

        bool can_evict() const {
            return req_count == 0 && meta.is_ready_or_sleep();
        }

        // ask the child to exit (it handles the command on its stdin, see server_role::setup)
        void request_exit() const;
    };

    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, instance_t> mapping;

    // models asked to stop, still counted as running until the monitor records their exit
    std::set<std::string> stopping_models;

    // downloads that never finished, with the sidecar kinds they pull
    server_unfinished_downloads unfinished_downloads;

    // set to true while load_models() is executing a reload; load() will wait until clear
    bool is_reloading = false;

    // set once the router shuts down: waiting requests and background work give up
    bool stopping_all = false;
    uint64_t next_gen = 1;

    // replica pools by name, guarded by mutex
    struct pool_waiter_t {
        uint64_t    id;
        std::string affine;
        std::chrono::steady_clock::time_point since;
        int64_t     affinity_wait_ms;
        int64_t     cached_tokens;
        int64_t     delta_tokens;
        int64_t     expect_gen;
        bool        on_disk;
    };
    struct pool_counters_t {
        uint64_t dispatched[SERVER_POOL_REASON_COUNT] = {0, 0, 0, 0}; // by server_pool_reason
        uint64_t scrape_errors = 0;
    };
    struct pool_t {
        std::deque<pool_waiter_t>              queue;
        server_pool_affinity                   affinity;
        std::map<std::string, pool_counters_t> replicas;
        uint64_t next_waiter   = 1;
        uint64_t dispatched    = 0;
        double   queue_wait_s  = 0;
        double   copy_balance_s = 0;
        double   copy_spill_s   = 0;
        double   saved_s        = 0;
        uint64_t balance_held   = 0;
    };
    server_pool_cost pool_cost() const {
        server_pool_cost c;
        c.prefill_tps        = base_params.pool_prefill_tps;
        c.decode_tps         = base_params.pool_decode_tps;
        c.contend_scale      = base_params.pool_contend;
        c.kv_bytes_per_token = base_params.pool_kv_bytes;
        c.copy_bps           = base_params.pool_copy_bps;
        c.hysteresis_ms      = base_params.pool_balance_hysteresis_ms;
        c.wait_cap_ms        = base_params.pool_affinity_wait_ms;
        c.expect_gen         = base_params.pool_expect_gen;
        return c;
    }
    std::map<std::string, pool_t> pools;

    // background threads (slot count fetch, drain, crash restart): detached, counted, joined by the destructor
    std::mutex bg_mutex;
    std::condition_variable bg_cv;
    int bg_count = 0;
    void spawn_bg(std::function<void()> fn);

    // the replicas of a pool as the dispatch policy sees them, in name order; caller holds mutex
    std::vector<server_pool_replica> pool_snapshot(const std::string & pool);

    // wait for the in-flight requests of an instance, then ask it to stop
    void drain_then_stop(const std::string & name, uint64_t gen);
    // read total_slots from the child of a replica that reported ready
    void fetch_replica_slots(const std::string & name, uint64_t gen, int port, int fallback);
    // load a replica again after a crash, once the backoff has passed
    void schedule_restart(const std::string & name, uint64_t gen, int delay_ms);

    // if true, the next get_meta() will trigger a reload of model list
    bool need_reload = false;

    // models marked with load-on-startup, unset once load_startup_models() drains it
    // no value means the startup phase is over, so a reload must not queue anything
    std::optional<std::vector<std::string>> startup_models{std::in_place};

    // conv_id -> model name that currently serves its stream session, lets the resumable stream
    // routes go straight to the owning child instead of polling every one. populated when
    // proxy_request forwards a POST carrying an X-Conversation-Id. best effort: a stale entry just
    // makes the child answer not found and the client recovers. owns its lock, one mutex per struct
    struct conv_model_tracker {
        // returns the ticket of this registration, 0 when nothing was registered. erasing or
        // replacing the entry invalidates the ticket, which is how a stop cancels a request
        // parked in the model load wait
        uint64_t remember(const std::string & conv_id, const std::string & model) {
            if (conv_id.empty() || model.empty()) {
                return 0;
            }
            std::lock_guard<std::mutex> lock(mu);
            uint64_t ticket = next_ticket++;
            map[conv_id] = { model, ticket };
            return ticket;
        }

        // false means a stop erased the entry or a newer request replaced it
        bool alive(const std::string & conv_id, uint64_t ticket) {
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(conv_id);
            return it != map.end() && it->second.ticket == ticket;
        }

        std::optional<std::string> lookup(const std::string & conv_id) {
            if (conv_id.empty()) {
                return std::nullopt;
            }
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(conv_id);
            if (it == map.end()) {
                return std::nullopt;
            }
            return it->second.model;
        }

        void forget(const std::string & conv_id) {
            if (conv_id.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mu);
            map.erase(conv_id);
        }

        // point a live registration at another model, keeps its ticket; false when it is gone
        bool rebind(const std::string & conv_id, uint64_t ticket, const std::string & model) {
            std::lock_guard<std::mutex> lock(mu);
            auto it = map.find(conv_id);
            if (it == map.end() || it->second.ticket != ticket) {
                return false;
            }
            it->second.model = model;
            return true;
        }

      private:
        struct entry_t {
            std::string model;
            uint64_t    ticket;
        };
        std::mutex                               mu;
        uint64_t                                 next_ticket = 1;
        std::unordered_map<std::string, entry_t> map;
    };

    common_preset_context ctx_preset;

    common_params base_params;
    std::string bin_path;
    std::vector<std::string> base_env;
    common_preset base_preset; // base preset from llama-server CLI args

    // request queue (models_max) and memory accounting
    std::unique_ptr<server_models_sched> sched;

    // if true, add some delay to simulate works (useful for testing)
    bool debug_fake_timing = false;

    // the recent output of each child, by model name; guarded by logs_mutex
    std::mutex logs_mutex;
    std::map<std::string, std::shared_ptr<struct server_log_ring>> log_rings;

    void update_meta(const std::string & name, const server_model_meta & meta);

    // not thread-safe, caller must hold mutex
    void add_model(server_model_meta && meta);

    // ask the monitor to stop a running instance; send_exit is false for a child that was already force-killed
    // not thread-safe, caller must hold mutex
    void request_stop(const std::string & name, bool send_exit = true);

    // let the monitor watch a child; kill_after > 0 force-kills it after that many seconds
    void watch_child(const std::string & name, std::shared_ptr<server_subproc> proc, server_role_type role, int port, int kill_after = 0);

    // called by the monitor once a child exited and was reaped
    void on_child_exit(const std::string & name, const std::shared_ptr<server_subproc> & proc, server_role_type role, int exit_code);

    // notify SSE clients
    void notify_sse(const std::string & event, const std::string & model_id, const json & data = nullptr);

public:
    // conv_id -> model tracker for the resumable stream routes, owns its lock
    conv_model_tracker conv_models;

    server_models(const common_params & params, int argc, char ** argv);
    ~server_models();

    server_models_sse sse; // for real-time updates via SSE endpoint

    // (re-)load the list of models from various sources and prepare the metadata mapping
    // - if this is called the first time, simply populate the metadata
    // - if this is called subsequently (e.g. when refreshing from disk):
    //   - if a model is running but updated or removed from the source, it will be unloaded
    //   - if a model is not running, it will be added or updated according to the source
    void load_models();

    // lazy-load startup_models, to be called after main() setup phase
    void load_startup_models();

    // check if a model instance exists (thread-safe)
    bool has_model(const std::string & name);

    // downloads that never finished, with their sidecar kinds (thread-safe)
    std::vector<server_unfinished_download> unfinished_downloads_get();

    // drop a download that will never be resumed, its record and its partial files;
    // throws for a name that is not recorded (thread-safe)
    void unfinished_downloads_remove(const std::string & name);

    // remove the sidecar `kind` of a model that is not in use, its files and partials (thread-safe)
    bool remove_sidecar(const std::string & name, const std::string & kind);

    // return a copy of model metadata (thread-safe)
    std::optional<server_model_meta> get_meta(const std::string & name);

    // return a copy of all model metadata (thread-safe)
    std::vector<server_model_meta> get_all_meta();

    struct load_options {
        server_role_type role = SERVER_ROLE_INSTANCE;
        // a replica coming back after a crash: leaves a held one down and keeps the restart backoff
        bool restart = false;
        // POST /models/load: a held replica is started and no longer held; any other load of a held replica is refused
        bool clear_held = false;
        // used for spawning a downloading child process
        std::optional<server_model_meta> custom_meta = std::nullopt;
        // download mode: the sidecar kinds pulled with the model, as -hf would, and
        // the partial files the download plan writes
        std::vector<std::string>             sidecars;
        std::vector<common_download_partial> partials;
    };

    // load and unload model instances
    // these functions are thread-safe
    void load(const std::string & name);
    void load(const std::string & name, const load_options & opts);
    void unload(const std::string & name);
    void unload_all();

    struct unload_options {
        std::optional<int> drain_timeout = std::nullopt; // seconds, the preset's drain-timeout when unset
        bool hold = false; // a replica stays down until it is loaded again
    };
    // a replica that is not running is only held
    void unload(const std::string & name, const unload_options & opts);

    // dynamically resize a running model/replica's active slots ("duck" or restore)
    struct resize_slots_result {
        int  status = 200;
        json body;
    };
    resize_slots_result resize_slots(const std::string & name, int n_slots, bool wait, double drain_timeout_s);

    //
    // replica pools
    //

    // the pool a request for `name` goes to: a pool name, or an alias of a replica; empty for
    // a model name, a replica addressed by its own name, or anything else (thread-safe)
    std::string resolve_pool(const std::string & name);

    // the replicas of a pool by name, running or not (thread-safe)
    std::vector<std::string> pool_replicas(const std::string & pool);

    // a replica to answer a request that takes no slot: the first one that takes requests, else a loaded
    // one that drains; empty when none is loaded. Never starts anything
    std::string pool_serving_replica(const std::string & pool);

    // the loaded replicas of a pool, in name order
    std::vector<server_model_meta> pool_loaded_replicas(const std::string & pool);

    // `replica` when it is a loaded replica of the pool, else empty
    std::string pool_loaded_replica(const std::string & pool, const std::string & replica);

    // the replica that served a session key last, empty when unknown
    std::string pool_affine(const std::string & pool, const std::string & key);

    // a request that holds a slot of a replica
    struct pool_lease {
        std::string replica;
        uint64_t    gen              = 0;
        bool        waited           = false; // the request was not placed at once
        std::string pool;
        std::string key;
        int64_t     prompt_tokens    = 0;
        std::chrono::steady_clock::time_point acquired_at = {};
        int64_t     prefill_added_ms = 0;
    };

    // wait for a replica of the pool to take a request, FIFO per pool; the lease counts the request in flight
    // throws if should_stop fires or the router shuts down
    pool_lease pool_acquire(const std::string & pool, const std::string & key, size_t prompt_bytes, const std::function<bool()> & should_stop);
    void pool_commit_affinity(const pool_lease & lease);
    void pool_release(const pool_lease & lease);

    // the entries of GET /models for the pools: pool name -> {"pool": {...}, "loaded": bool, "loading": bool}
    std::map<std::string, json> pool_summary();

    // the pool series of GET /metrics, Prometheus text
    std::string pool_metrics_text();
    void pool_count_scrape_error(const std::string & pool, const std::string & replica);

    // a model started through the service API: the args of a `llama serve` invocation
    struct spawn_options {
        std::vector<std::string>           args; // server CLI args, without the program name
        std::string                        cwd;
        std::map<std::string, std::string> env; // only the variables of the arg table are forwarded
        std::string                        name;  // defaults to the model name derived from the args
        bool                               replace = false; // unload a running model of the same name first
        bool                               check_router_options = false;
    };

    // register the model and start it; returns its name
    // throws std::invalid_argument on a bad request, std::runtime_error when it cannot start (thread-safe)
    std::string spawn(const spawn_options & opts);

    // the output of a model, nullptr when nothing was spawned under this name yet (thread-safe)
    std::shared_ptr<server_log_ring> get_log_ring(const std::string & name);

    // called by the monitor for every log line of a child
    void on_child_log(const std::string & name, const std::string & line);

    struct update_status_args {
        server_model_status status;
        int exit_code = 0; // only valid if status == UNLOADED
        json loaded_info = nullptr;
        json progress = nullptr;
        std::optional<server_model_memory> memory = std::nullopt; // what the instance allocated, sent with READY
    };
    // update the status of a model instance (thread-safe)
    // also send SSE notification to /models/sse endpoint
    void update_status(const std::string & name, const update_status_args & args);
    void update_status(std::unique_lock<std::mutex> & lk, const std::string & name, const update_status_args & args);
    void update_download_progress(const std::string & name, const common_download_progress & progress, bool done, bool ok = true);

    // remove a cache model from disk and update the list (thread-safe)
    // note: only cache models can be removed; returns false if the model doesn't exist or is not a cache model
    bool remove(const std::string & name);

    // wait until the model instance is fully loaded (thread-safe)
    // note: predicate is called while holding the lock
    // return when the model no longer in "loading" state
    void wait(const std::string & name, std::function<bool(const server_model_meta &)> predicate);
    void wait(std::unique_lock<std::mutex> & lk, const std::string & name, std::function<bool(const server_model_meta &)> predicate);

    struct request_guard {
        server_models & models;
        const std::string name;
        const std::shared_ptr<server_subproc> proc;
        const int port;
        const bool waited;
        const std::optional<pool_lease> lease = std::nullopt; // released through pool_release()

        request_guard(server_models & models, const std::string & name, instance_t & inst, bool waited);
        // takes over a lease from pool_acquire(), which already counted the request
        request_guard(server_models & models, const pool_lease & lease, const instance_t & inst);
        request_guard(const request_guard &) = delete;
        ~request_guard();
    };

    std::unique_ptr<request_guard> acquire_request(const std::string & name, bool autoload, bool update_last_used, const std::function<bool()> & should_stop);
    // the lease of a pool request as a guard; releases it and throws when the replica left
    std::unique_ptr<request_guard> lease_request(const pool_lease & lease);

    // return false if model is ready
    // otherwise, load the model and blocking wait until it's ready, then return true (meta may need to be refreshed)
    // if models_max is reached, the request waits in a queue until a slot frees up
    // throws if the load fails, or if should_stop fires while waiting
    bool ensure_model_ready(std::unique_lock<std::mutex> & lk, const std::string & name, const std::function<bool()> & should_stop);

    // proxy an HTTP request to the model instance
    server_http_res_ptr proxy_request(const server_http_req & req, const std::string & method, std::unique_ptr<request_guard> guard, bool detached = false);
    // forward a websocket connection to the child, returns when either side closes
    void proxy_ws(const server_http_req & req, server_http_context::ws_conn & conn, const std::string & name, bool autoload);

    // handle message sent from server_role::notify_to_router()
    // raw input must starts with CMD_CHILD_TO_ROUTER_STATE, followed by a JSON string
    // called from the monitor thread
    // payload per state:
    //     state = downloading -> payload = {url, downloaded, total}, or {result: "download_finished" | "download_failed"} to end it
    //     state = loading     -> payload = {} (TODO: add progress info)
    //     state = ready       -> payload = model_info (json) with a "memory" field, or {} if wakeup from sleeping
    //     state = sleeping    -> payload = {}
    //     state = measuring   -> payload = {result: "measured", min, max} or {result: "failed", error}
    void handle_child_state(const std::string & name, server_role_type role, const std::string & raw_input);

private:
    // end the download feed of an instance that pulls files while loading (thread-safe)
    void finish_instance_download(const std::string & name, bool ok);

    // one thread watching every child; keep last, the destructor joins the thread
    std::unique_ptr<server_monitor> monitor;
};

struct server_models_routes {
    common_params params;
    json ui_settings = json::object();     // Primary: new name
    std::atomic<bool> stopping = false;    // for graceful disconnecting SSE clients during shutdown
    server_models models;
    server_models_routes(const common_params & params, int argc, char ** argv)
            : params(params), models(params, argc, argv) {
        const std::string & cfg = this->params.ui_config_json;
        if (!cfg.empty()) {
            try {
                json json_settings = json::parse(cfg);
                ui_settings = json_settings;
            } catch (const std::exception & e) {
                LOG_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                throw;
            }
        }
        init_routes();
    }

    void init_routes();
    // handlers using lambda function, so that they can capture `this` without `std::bind`
    server_http_context::handler_t get_router_props;
    server_http_context::handler_t proxy_get;
    // POST handlers, the same for a model name; they differ for a pool: proxy_post takes a slot of a
    // replica, the others take none (control: the replica of the conversation, agent plan: every
    // loaded replica, plain: any loaded replica)
    server_http_context::handler_t proxy_post;
    server_http_context::handler_t proxy_post_control;
    server_http_context::handler_t proxy_post_agent_plan;
    server_http_context::handler_t proxy_post_plain;
    server_http_context::ws_handler_t proxy_ws;

    server_http_context::handler_t get_router_models;
    server_http_context::handler_t post_router_models_load;
    server_http_context::handler_t post_router_models_unload;
    server_http_context::handler_t post_router_models_slots;
    // GET /metrics: the pool series and the replicas' own, or one child with ?model=
    server_http_context::handler_t get_router_metrics;
    // management API
    server_http_context::handler_t get_router_models_sse;
    server_http_context::handler_t post_router_models;
    server_http_context::handler_t del_router_models;

    // router side handlers for the resumable streaming routes. each resolves the child that owns
    // a conversation through the conv_id -> model map, no probing or fan out
    server_http_context::handler_t router_stream_get;
    server_http_context::handler_t router_streams_lookup;
    server_http_context::handler_t router_stream_delete;
};

/**
 * A simple HTTP proxy that forwards requests to another server
 * and relays the responses back.
 */
struct server_http_proxy : server_http_res {
    std::unique_ptr<server_models::request_guard> guard;
    server_http_proxy(const std::string & method,
                      const std::string & scheme,
                      const std::string & host,
                      int port,
                      const std::string & path,
                      const std::map<std::string, std::string> & headers,
                      const std::string & body,
                      const std::map<std::string, uploaded_file> & files,
                      const std::function<bool()> should_stop,
                      int32_t timeout_read,
                      int32_t timeout_write,
                      const std::string & resolved_addr = "" // if set: connect to this address only, do not follow redirects
                      );
    ~server_http_proxy() {
        if (cleanup_pipes) {
            cleanup_pipes();
        }
    }
private:
    std::function<void()> cleanup_pipes = nullptr;
    std::thread thread;
    struct msg_t {
        std::map<std::string, std::string> headers;
        int status = 0;
        std::string data;
        std::string content_type;
    };
};

common_preset server_models_router_options(const common_preset & preset);

// the variables of this process environment that a spawn request forwards, see server_models::spawn()
std::map<std::string, std::string> server_models_spawn_env();
