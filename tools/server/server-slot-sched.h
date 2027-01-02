#pragma once

#include "server-common.h"
#include "server-task.h"
#include "server-prompt-cache-disk.h"
#include "server-prompt-cache-read.h"
#include "server-prompt-cache-shared.h"
#include "server-prompt-cache-value.h"
#include "server-prompt-cache-spread.h"

#include <filesystem>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_checkpoint_candidate {
    int64_t n_tokens = 0;
    int id_task = -1;
    bool is_user = false;
};

std::vector<size_t> server_checkpoint_select(
        const std::vector<server_checkpoint_candidate> & candidates,
        int32_t max_checkpoints,
        int32_t min_step,
        bool preserve_tail);

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_system,
            last_user_pos,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // can_truncate: false if the live state cannot be cut back to an earlier position
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min, bool can_truncate = true) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

// fault in the pages of a freshly allocated buffer from several threads
void server_state_prefault(void * p, size_t size);

// free a buffer from server_state_allocator; a large one is unmapped on a background thread
void server_state_release(uint8_t * p, size_t size);

// buffers freed off the caller's thread so far
size_t server_state_released();

// allocator for the KV state buffers: they are large (GiBs) and fully overwritten by the
// device->host copy right after allocation, so the zero fill of std::allocator is skipped
// and the pages are faulted in from several threads instead of one by one from the copy
// (first touch of fresh pages: 2.4 GB/s single-threaded, 15 GB/s from 8 threads, measured
// on a 16-thread Zen 3)
template <typename T>
struct server_state_allocator : std::allocator<T> {
    template <typename U> struct rebind { using other = server_state_allocator<U>; };

    server_state_allocator() = default;
    template <typename U> server_state_allocator(const server_state_allocator<U> &) {}

    T * allocate(size_t n) {
        T * p = std::allocator<T>::allocate(n);
        server_state_prefault(p, n * sizeof(T));
        return p;
    }

    void deallocate(T * p, size_t n) {
        static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__, "server_state_release frees with the default alignment");
        server_state_release((uint8_t *) p, n * sizeof(T));
    }

    template <typename U> void construct(U * p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new ((void *) p) U;
    }

    template <typename U, typename... Args> void construct(U * p, Args &&... args) {
        ::new ((void *) p) U(std::forward<Args>(args)...);
    }
};

using server_state_buffer = std::vector<uint8_t, server_state_allocator<uint8_t>>;

struct server_prompt_data {
    server_state_buffer main;
    server_state_buffer drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // when this state was last used: the tier prices it by how long ago that was, so an entry
    // nothing continues decays out of the tier and one asked for a minute ago keeps its place
    int64_t last_use_us = 0;

    // who owned the slot this state was saved from. empty if the client sent no header
    std::string agent;
    std::string session;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);


// what each tier offered one request, and what was taken. the near-cold line prints it, so a
// prompt the cache barely served says why: neither tier had a head for it, or the head was
// there and the keep gate or the RAM-first rule refused it
struct server_prompt_cache_decision {
    int  slot_lcp    = -1;    // tokens the slot's own prompt already shares with the request
    int  ram_count   = 0;     // entries in the RAM tier
    int  ram_best    = -1;    // best lcp among the RAM entries that pass the keep gate
    int  ram_seen    = -1;    // best lcp over every RAM entry, gate included
    int  disk_count  = 0;     // entries in the disk tier
    int  disk_best   = -1;    // best lcp among the disk entries that pass the keep gate
    int  disk_seen   = -1;    // best lcp over every disk entry, gate included
    int  chosen_lcp  = -1;    // lcp of the entry that was restored
    bool chosen_disk = false; // the restored entry came off the disk
    bool chosen_partial = false; // ... and reused under a quarter of it, so it was kept
    // set when load() restored a state, so the slot can take its identity before the erase
    std::string restored_agent;
    std::string restored_session;
    bool restored_id = false;
};

struct server_prompt_cache {
    ~server_prompt_cache();

    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, int32_t max_checkpoints = 0, int32_t min_step = 8192,
            bool size_in_slots = false, size_t slot_tokens = 0) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->max_checkpoints = max_checkpoints > 0 ? (size_t) max_checkpoints : 0;
        this->min_step = min_step > 0 ? (size_t) min_step : 8192;
        this->size_in_slots = size_in_slots;
        this->slot_tokens = slot_tokens > 0 ? slot_tokens : limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit. in slots mode (--cache-ram-slots) this is derived instead: the
    // cost of the states the tier has actually seen, times the token budget (see update())
    size_t limit_size = 0;

    // the byte limit is the cost of limit_tokens tokens, measured rather than assumed: the
    // model's KV depends on its architecture, the KV types, the checkpoint density and the
    // draft context, so a number fixed at startup is either too small (thrash, which is a
    // frozen server) or too generous (the cgroup was set from it). 0 disables the derivation
    // and the bit limit is the authority
    bool   size_in_slots = false;

    // one slot's full context: a state cannot serve more than this and no entry is worth more
    size_t slot_tokens = 0;

    // bytes per token, the max over the states this tier has saved. the derived byte limit is
    // limit_tokens * this, so it can only ever be generous by how many checkpoints an entry
    // carries -- never by how much memory the model needs for a token
    float  density_max = 0.0f;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // max number of context checkpoints kept in a stored entry, 0 = keep all
    size_t max_checkpoints = 0;

    // min spacing between context checkpoints, used to place the kept ones
    size_t min_step = 8192;

    size_t size() const;

    size_t n_tokens() const;

    // state_size(tgt, dft) reports the bytes of the slot's state; it is called only when
    // the tier does not already hold the prompt
    server_prompt_cache_state * alloc(const server_prompt & prompt, const std::function<void(size_t &, size_t &)> & state_size);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the entry with the longest usable head, from either tier, into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot,
            server_prompt_cache_decision * decision = nullptr, int task_id = -1,
            const std::string & agent = "", const std::string & session = "");

    // what a state is worth keeping: the tokens a future request takes from it per byte it
    // holds, decayed by the time since it was last used
    float value(const server_prompt_cache_state & state) const;

    // set by the server. true when this (agent, session) is inside the live plan's pin
    // cap. empty: no plan, and victim() is the value minimum. must not do disk IO
    std::function<bool(const std::string &, const std::string &)> protect;

    // the state to make room with: the least valuable one, not the oldest
    std::list<server_prompt_cache_state>::iterator victim();


    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

    uint64_t context_fingerprint(const llama_model * model, const std::string & model_path, const llama_context * ctx, ggml_type type_k, ggml_type type_v) const;

    // level 2 on disk (--cache-disk-dir): one file per entry, states live there and
    // disk_states is the RAM index (tokens + path) that matching runs against
    struct disk_state {
        server_tokens tokens;
        std::string   path;
        size_t        size        = 0; // bytes on disk
        int64_t       last_use_us = 0;
        std::string   agent;
        std::string   session;
    };

    bool disk_init(const std::string & dir, size_t limit, const std::string & model_path,
            const llama_model * model, const llama_context * ctx, ggml_type type_k, ggml_type type_v, bool fsync,
            bool has_mtmd = false);

    bool disk_enabled() const;

    server_prompt_cache_disk_stats disk_get_stats() const;

    // write every state the cache still holds (and the writer's backlog) to the disk tier;
    // best effort under a deadline, meant for shutdown
    void disk_flush();

    // hand one state to the writer thread; the caller's copy is gone afterwards
    void disk_spill(server_prompt_cache_state & state);

    // a disk entry that survived the keep gate, before its state is read
    struct disk_hit {
        std::string path;
        size_t      size = 0;
        int         lcp  = -1;     // < 0: the tier held nothing that beats the slot
        float       keep = 0.0f;   // lcp / entry tokens
        float       sim  = 0.0f;   // lcp / request tokens
        bool        partial = false; // the head reuses under a quarter of the entry
        int         first_rung = 0;  // the first checkpoint the entry can land on
    };

    // which entry the disk tier would serve this request with, without materializing it
    disk_hit disk_find(const server_prompt & prompt_slot, const server_tokens & tokens_new, server_prompt_cache_decision & decision);

    // read `hit` into `out`. the caller commits once the slot holds the state. false leaves
    // the tier untouched
    bool disk_fetch(const disk_hit & hit, server_prompt_cache_state & out);

    // skip: no disk read. pending: the fread is on the reader thread, the caller must not
    // take a slot yet. ready: the buffer is in hand and load() will restore it.
    enum class disk_wait { skip, pending, ready };

    // prompt_slot: what the slot the task would get holds, nullptr for none
    disk_wait disk_prepare(int task_id, const server_tokens & tokens, const server_prompt * prompt_slot);
    void disk_cancel(int task_id);

    struct disk_taken {
        std::shared_ptr<server_prompt_cache_state> state;
        disk_hit hit;
        bool     unlink = false;
        bool     last   = false; // the last waiter on this read: it decides the entry's fate
    };

    disk_taken disk_take(int task_id);

    // posted from the reader thread when a waited read finishes. empty until the server sets it.
    std::function<void(int)> on_read_ready;

    std::string disk_dir;
    size_t      disk_limit       = 0;
    size_t      disk_used        = 0;
    uint64_t    disk_fingerprint = 0;

    // wait for the device on every entry write. the entries carry a checksum, so a write
    // that a power cut tore is refused when it is read back; the wait buys durability the
    // checksum does not, at the cost of the device's latency on every entry
    bool        disk_fsync       = false;
    bool        disk_has_mtmd    = false;

    std::vector<disk_state> disk_states;

    // bring disk_states in line with the directory when it changed since the last scan:
    // add entries other processes wrote, forget the ones that are gone, then prune to the limit
    void disk_refresh();

    struct disk_agent_row {
        std::string agent;
        std::string session;
        size_t tokens = 0;
    };
    std::vector<disk_agent_row> disk_agent_rows();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();

    void disk_writer();
    void disk_reader();
    void disk_write(server_prompt_cache_state & state);
    void disk_prune();
    bool disk_read_file(const disk_hit & hit, server_prompt_cache_state & out);
    void disk_copy_identity(const std::string & path, server_prompt_cache_state & out);
    void disk_drop_path(const std::string & path, bool claimed);
    void disk_forget_path(const std::string & path);
    // final: the last user of a read; only it consumes or releases the claim
    void disk_commit(const disk_hit & hit, bool unlink_file, bool final = true);
    // give a claimed entry back to the directory without consuming it
    void disk_release(const disk_hit & hit);
    void disk_release_ready();
    FILE * disk_open(const disk_hit & hit);
    int  disk_load_entry(const std::string & path, disk_state & out);
    void note_read_rate(double mb_s);
    void disk_record_load(size_t bytes, int64_t t_read_us);

    std::thread             disk_thread;
    mutable std::mutex      disk_mutex;
    std::condition_variable disk_cv;
    std::list<server_prompt_cache_state> disk_queue;
    std::atomic<bool>       disk_stop { false };
    server_prompt_cache_disk_stats disk_stats;

    std::mutex                       disk_scan_mutex;
    server_prompt_cache_dir_scan     disk_scan;
    long                             disk_pid = 0;

    std::thread             read_thread;
    std::mutex              read_mu;
    std::condition_variable read_cv;
    std::deque<disk_hit>    read_q;
    server_prompt_cache_read_sched read_sched;
    std::map<std::string, std::shared_ptr<server_prompt_cache_state>> read_ready;
    std::map<std::string, disk_hit> read_hits;
    std::atomic<int>        fetch_bpt { SERVER_PROMPT_CACHE_UNCONTENDED_BPT };
    double                  rate_samples[8] = {};
    int                     rate_n = 0;
    int                     rate_i = 0;
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;

    // the agent and session whose prompt state the slot holds, nullptr when unknown
    const std::string * agent   = nullptr;
    const std::string * session = nullptr;

    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
    bool is_draining = false; // slot is being ducked by a pending resize and takes no new tasks
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
