#include "llama-moe-stream.h"

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#ifdef _WIN32
#include <io.h>
#include <malloc.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

static const uint32_t MOE_STREAM_IO_THREADS_DEFAULT = 16;
static const uint32_t MOE_STREAM_IO_THREADS_MAX     = 32;
static const int64_t  MOE_STREAM_HOT_DECAY_TOKENS   = 64;
static const size_t   MOE_STREAM_STAGING_MAX        = 1ull*1024*1024*1024; // cap on the total staging of the I/O workers

// O_DIRECT alignment: 4096 is a multiple of any device logical block size (512/4096), so it is
// universally valid, and reading a few extra KB of head/tail padding per slab is negligible
static const size_t MOE_STREAM_DIRECT_ALIGN = 4096;

// saturating increment - route-hotness counters accumulate over a whole run and must not wrap
static uint32_t sat_inc(uint32_t & c) {
    if (c < UINT32_MAX - 1) {
        c++;
    }
    return c;
}

// page-aligned allocation, required both for O_DIRECT reads and for Metal private-buffer uploads
static void * moe_aligned_alloc(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, MOE_STREAM_DIRECT_ALIGN);
#else
    void * p = nullptr;
    if (posix_memalign(&p, MOE_STREAM_DIRECT_ALIGN, n) != 0) {
        p = nullptr;
    }
    return p;
#endif
}

static void moe_aligned_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static size_t moe_stream_staging_size(size_t max_nb_expert) {
    return max_nb_expert + 4*MOE_STREAM_DIRECT_ALIGN;
}

// read len bytes at file offset offs into staging (thread-safe positional read); staging must have
// room for len (+ 2*MOE_STREAM_DIRECT_ALIGN when direct). returns a pointer to the len bytes
// within staging, or nullptr on failure
static const uint8_t * llama_moe_stream_pread(llama_file & file, uint8_t * staging, size_t len, size_t offs, bool direct) {
#ifdef _WIN32
    // ReadFile with an explicit offset is a positional read, so the I/O workers do not share a
    // file pointer and can load experts in parallel. direct reads use the unbuffered handle and
    // the aligned window [aoffs, aoffs + total), then return the slice holding the requested bytes.
    const size_t a     = MOE_STREAM_DIRECT_ALIGN;
    size_t       aoffs = offs;
    size_t       head  = 0;
    size_t       total = len;

    HANDLE h = direct ? (HANDLE) file.direct_handle() : INVALID_HANDLE_VALUE;
    if (h != nullptr && h != INVALID_HANDLE_VALUE) {
        aoffs = offs & ~(a - 1);
        head  = offs - aoffs;
        total = ((head + len + a - 1)/a)*a;
    } else {
        const intptr_t os_handle = _get_osfhandle(file.file_id());
        if (os_handle == -1) {
            return nullptr;
        }
        h = (HANDLE) os_handle;
    }

    // a direct read of the aligned window may run past EOF: only head + len bytes must be present
    const size_t need = head + len;
    uint8_t * p    = staging;
    size_t    got  = 0;
    ULONGLONG off  = (ULONGLONG) aoffs;
    while (got < total) {
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (off & 0xffffffffull);
        ov.OffsetHigh = (DWORD) (off >> 32);
        const DWORD chunk = (DWORD) std::min<size_t>(total - got, (size_t) 1 << 30);
        DWORD nread = 0;
        if (!ReadFile(h, p, chunk, &nread, &ov) || nread == 0) {
            break;
        }
        p   += nread;
        off += nread;
        got += nread;
    }
    if (got < need) {
        return nullptr;
    }
    return staging + head;
#else
    const int fd = file.file_id();

    if (direct) {
        // O_DIRECT requires the offset, length, and buffer all block-aligned
        const size_t a     = MOE_STREAM_DIRECT_ALIGN;
        const size_t aoffs = offs & ~(a - 1);
        const size_t head  = offs - aoffs;
        const size_t total = ((head + len + a - 1)/a)*a;
        ssize_t r;
        do {
            r = pread(fd, staging, total, aoffs);
        } while (r < 0 && errno == EINTR);
        if (r < 0 || (size_t) r < head + len) {
            return nullptr;
        }
        return staging + head;
    }

    uint8_t * p    = staging;
    size_t    left = len;
    while (left > 0) {
        const ssize_t r = pread(fd, p, left, offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return nullptr;
        }
        if (r == 0) {
            return nullptr; // unexpected EOF
        }
        p    += r;
        offs += (size_t) r;
        left -= (size_t) r;
    }
    return staging;
#endif
}

// true iff all of the given exps tensors are this layer's cache tensors - guards against a second,
// non-streamed expert group on the same layer index (e.g. grovemoe chexps)
bool llama_moe_stream_layer::matches(const ggml_tensor * gate, const ggml_tensor * up,
                                     const ggml_tensor * down, const ggml_tensor * gate_up) const {
    auto is_cache = [this](const ggml_tensor * t) {
        for (const auto & w : weights) {
            if (w.cache == t) {
                return true;
            }
        }
        return false;
    };

    size_t n = 0;
    for (const ggml_tensor * t : { gate, up, down, gate_up }) {
        if (t == nullptr) {
            continue;
        }
        if (!is_cache(t)) {
            return false;
        }
        n++;
    }

    return n > 0 && n == weights.size();
}

// map the exps tensors of one build_moe_ffn call to their streamed layer. looking at the pointers
// instead of the layer index also covers archs that evaluate several expert groups on one layer
// index, and archs that pass a different bid to the graph. a mix of streamed and non-streamed
// weights cannot be remapped safely, so abort instead of using expert ids on a resized cache.
llama_moe_stream_layer * llama_moe_stream::find_layer(
        const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * down, const ggml_tensor * gate_up) const {
    size_t n_cached = 0;
    for (const ggml_tensor * t : { gate, up, down, gate_up }) {
        if (t == nullptr) {
            continue;
        }
        for (const auto & sl : layers) {
            if (!sl) {
                continue;
            }
            for (const auto & wt : sl->weights) {
                if (wt.cache == t) {
                    n_cached++;
                    break;
                }
            }
        }
    }

    if (n_cached == 0) {
        return nullptr;
    }

    for (const auto & sl : layers) {
        if (sl && sl->matches(gate, up, down, gate_up)) {
            return sl.get();
        }
    }

    GGML_ABORT("MoE expert streaming: build_moe_ffn got a mix of streamed and non-streamed expert tensors "
               "(unsupported expert group or layer mapping)");
    return nullptr;
}

// sizes the per-layer table and clamps the I/O thread count; workers are spawned lazily on first use
llama_moe_stream::llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct)
        : n_slots(n_slots) {
    layers.resize(n_layer);

    this->n_io_threads = n_io_threads <= 0 ? MOE_STREAM_IO_THREADS_DEFAULT : n_io_threads;
    if ((uint32_t) this->n_io_threads > MOE_STREAM_IO_THREADS_MAX) {
        LLAMA_LOG_WARN("%s: clamping MoE I/O threads from %d to %u\n", __func__, this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);
    }
    this->n_io_threads = std::min<int32_t>(this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);

    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    use_direct_io = direct;
}

// stop and join the I/O workers before the cache buffers and files they use are destroyed
llama_moe_stream::~llama_moe_stream() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
        q_demand.clear();
    }
    cv_work.notify_all();
    for (auto & w : workers) {
        w.join();
    }
}

ggml_tensor * llama_moe_stream::create_cache_tensor(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size());
    GGML_ASSERT(ggml_is_contiguous(meta));
    GGML_ASSERT(meta->ne[2] > 0 && meta->ne[3] == 1);

    const uint32_t n_expert  = meta->ne[2];
    const size_t   nb_expert = ggml_nbytes(meta) / n_expert;
    GGML_ASSERT(nb_expert * n_expert == ggml_nbytes(meta));
    GGML_ASSERT(n_slots > 0 && n_slots < n_expert);

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    if (ctx == nullptr) {
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*4 + 1),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to create ggml context for MoE expert streaming");
        }
        ctxs.emplace_back(buft, ctx);
    }

    ggml_tensor * cache = ggml_new_tensor_3d(ctx, meta->type, meta->ne[0], meta->ne[1], n_slots);
    ggml_set_name(cache, meta->name);
    GGML_ASSERT(ggml_nbytes(cache) == nb_expert * n_slots);

    auto & sl = layers[il];
    if (!sl) {
        sl = std::make_unique<llama_moe_stream_layer>();
        sl->mgr      = this;
        sl->il       = il;
        sl->n_expert = n_expert;
        sl->n_slots  = n_slots;
        sl->slot_expert  .resize(n_slots, -1);
        sl->slot_state   .resize(n_slots, LLAMA_MOE_STREAM_SLOT_EMPTY);
        sl->slot_claimed .resize(n_slots, 0);
        sl->slot_gen     .resize(n_slots, 0);
        sl->slot_last_use.resize(n_slots, 0);
        sl->route_hotness.resize(n_expert, 0);
        sl->expert_slot  .resize(n_expert, -1);
        sl->keep         .resize(n_slots, 0);
    }
    GGML_ASSERT(sl->n_expert == n_expert);

    sl->weights.push_back({ cache, file_idx, offs, nb_expert });

    max_nb_expert = std::max(max_nb_expert, nb_expert);

    return cache;
}

void llama_moe_stream::alloc_bufs(bool no_alloc) {
    this->no_alloc = no_alloc;
    for (auto & [buft, ctx_ptr] : ctxs) {
        ggml_context * ctx = ctx_ptr.get();
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        ggml_backend_buffer_t buf;
        if (no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        }
        if (buf == nullptr) {
            throw std::runtime_error(format("unable to allocate %s buffer for MoE expert streaming", ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);

        // the dummy buffer has size 0, report the size the cache tensors would need
        const size_t size = no_alloc ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft) : ggml_backend_buffer_get_size(buf);
        LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer)\n",
                __func__, ggml_backend_buffer_name(buf), size / 1024.0 / 1024.0, n_slots);
    }
}

void llama_moe_stream::clamp_io_staging() {
    const size_t staging_size = moe_stream_staging_size(max_nb_expert);
    const int32_t max_threads = (int32_t) std::max<size_t>(MOE_STREAM_STAGING_MAX / staging_size, 1);
    if (n_io_threads > max_threads) {
        LLAMA_LOG_WARN("%s: reducing MoE I/O threads from %d to %d (staging %.2f MiB per worker, %.2f MiB total, cap %.2f MiB)\n",
                __func__, n_io_threads, max_threads, staging_size / 1024.0 / 1024.0,
                staging_size * (size_t) max_threads / 1024.0 / 1024.0,
                MOE_STREAM_STAGING_MAX / 1024.0 / 1024.0);
        n_io_threads = max_threads;
    }

    LLAMA_LOG_INFO("%s: MoE I/O threads = %d, staging = %.2f MiB per worker, %.2f MiB total (cap %.2f MiB)\n",
            __func__, n_io_threads, staging_size / 1024.0 / 1024.0,
            staging_size * (size_t) n_io_threads / 1024.0 / 1024.0,
            MOE_STREAM_STAGING_MAX / 1024.0 / 1024.0);
}

void llama_moe_stream::open_files(const std::vector<std::string> & paths) {
    if (paths.empty()) {
        throw std::runtime_error("MoE expert streaming requires a file-based model");
    }
    for (const auto & path : paths) {
        if (path.empty() || path[0] == '(') {
            throw std::runtime_error("MoE expert streaming requires a file-based model (not a stream/file descriptor)");
        }
        std::error_code ec;
        const auto st = std::filesystem::status(std::filesystem::path(path), ec);
        if (ec || !std::filesystem::is_regular_file(st)) {
            throw std::runtime_error(format("MoE expert streaming requires a regular file, cannot stream '%s'", path.c_str()));
        }
    }

    file_paths = paths;

    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
        }
    };

    open_all(use_direct_io);

    for (const auto & sl : layers) {
        if (sl) {
            for (const auto & wt : sl->weights) {
                if (wt.file_idx >= files.size()) {
                    throw std::runtime_error(format("MoE expert streaming: tensor file index %u out of range (%zu files)", wt.file_idx, files.size()));
                }
            }
        }
    }

    // fall back to buffered when direct I/O is unusable: either the open did not honor it
    // (unsupported filesystems), an alignment exceeds the staging alignment, or a probe read
    // fails (some network/overlay filesystems accept the flag then reject aligned reads).
    // reopening is needed because the flag is a property of the handle. done here,
    // single-threaded, before any worker starts.
    if (use_direct_io) {
        bool ok = !files.empty();
        for (const auto & file : files) {
            ok = ok && file->has_direct_io();
#ifdef _WIN32
            ok = ok && file->read_alignment() <= MOE_STREAM_DIRECT_ALIGN;
#endif
        }
        if (ok) {
            uint8_t * probe = (uint8_t *) moe_aligned_alloc(MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(probe != nullptr);
            for (const auto & file : files) {
                if (llama_moe_stream_pread(*file, probe, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) == nullptr) {
                    ok = false;
                    break;
                }
            }
            moe_aligned_free(probe);
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: --moe-stream-direct not usable here, falling back to buffered streaming reads\n", __func__);
            use_direct_io = false;
            open_all(false);
        }
    }

    if (use_direct_io) {
#ifdef _WIN32
        LLAMA_LOG_INFO("%s: MoE expert streaming uses unbuffered reads (FILE_FLAG_NO_BUFFERING, page cache bypassed)\n", __func__);
#else
        LLAMA_LOG_INFO("%s: MoE expert streaming uses O_DIRECT (page cache bypassed)\n", __func__);
#endif
    }

    // one token drives ~one remap per streamed layer, so decaying every 64 tokens is
    //   64 * n_streamed_layers remap calls (computed once here, off the hot path)
    int64_t n_streamed = 0;
    for (const auto & sl : layers) {
        n_streamed += sl != nullptr;
    }
    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;
}

// spawn the I/O thread pool on first use (from the remap callback, under mtx)
void llama_moe_stream::start_workers_locked() {
    if (workers_started) {
        return;
    }
    workers_started = true;
    workers.reserve(n_io_threads);
    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

// I/O worker: pops a reserved load, reads its expert slab(s) from the GGUF file into the cache
// slot, and marks the slot RESIDENT (or flags load_failed); stale/duplicate items are skipped
void llama_moe_stream::worker_loop() {
    // pinned host staging when the device exposes it: pageable H2D copies are slow and serialize
    //   on CUDA/ROCm, which back-pressures the expert reads themselves. page-aligned anyway
    //   (Metal private buffers; O_DIRECT needs the extra head/tail slack for its aligned reads)
    ggml_backend_buffer_ptr staging_buf;
    uint8_t * staging = nullptr;
    const size_t staging_size = moe_stream_staging_size(max_nb_expert);

    for (const auto & [buft, ctx] : ctxs) {
        GGML_UNUSED(ctx);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        ggml_backend_buffer_type_t host_buft = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft == nullptr || !ggml_backend_buft_is_host(host_buft)) {
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, staging_size);
        if (buf == nullptr) {
            continue;
        }
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        if (base == nullptr) {
            ggml_backend_buffer_free(buf);
            continue;
        }
        // O_DIRECT requires a 4096-aligned buffer; pinned allocations only guarantee 256 bytes
        base = (uint8_t *) (((uintptr_t) base + MOE_STREAM_DIRECT_ALIGN - 1) & ~(uintptr_t)(MOE_STREAM_DIRECT_ALIGN - 1));
        if (use_direct_io && !files.empty() &&
                llama_moe_stream_pread(*files.front(), base, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) == nullptr) {
            // device-mapped host memory (e.g. Vulkan) rejects O_DIRECT reads into it
            ggml_backend_buffer_free(buf);
            continue;
        }
        staging_buf.reset(buf);
        staging = base;
        break;
    }
    if (staging == nullptr) {
        staging = (uint8_t *) moe_aligned_alloc(staging_size);
    }
    GGML_ASSERT(staging != nullptr);

#ifdef _WIN32
    // each worker opens its own handles: concurrent reads on one synchronous file object serialize
    llama_files worker_files;
    try {
        for (const auto & path : file_paths) {
            worker_files.emplace_back(new llama_file(path.c_str(), "rb", use_direct_io));
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(mtx);
        load_failed = true;
        cv_done.notify_all();
        moe_aligned_free(staging);
        return;
    }
#endif

    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_work.wait(lk, [&]{ return shutting_down || !q_demand.empty(); });
        if (shutting_down) {
            break;
        }

        llama_moe_stream_work w = q_demand.front();
        q_demand.pop_front();

        auto & sl = *w.sl;
        if (w.gen != sl.slot_gen[w.slot] ||
            sl.slot_state[w.slot] != LLAMA_MOE_STREAM_SLOT_LOADING ||
            sl.slot_expert[w.slot] != w.expert ||
            sl.slot_claimed[w.slot]) {
            continue; // stale or duplicate item
        }
        sl.slot_claimed[w.slot] = 1;

        lk.unlock();

        bool ok = true;
        for (const auto & wt : sl.weights) {
#ifdef _WIN32
            llama_file & wf = *worker_files[wt.file_idx];
#else
            llama_file & wf = *files[wt.file_idx];
#endif
            const uint8_t * data = llama_moe_stream_pread(wf, staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
            if (data == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
        }

        lk.lock();

        sl.slot_claimed[w.slot] = 0;
        if (!ok) {
            load_failed = true;
        } else {
            sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            if (debug) {
                LLAMA_LOG_DEBUG("%s: layer %d: expert %d -> slot %d\n", __func__, sl.il, w.expert, w.slot);
            }
        }
        cv_done.notify_all();
    }
    lk.unlock();

    if (!staging_buf) {
        moe_aligned_free(staging);
    }
}

// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
// as tiebreak); LOADING and keep slots are never candidates. returns -1 when no candidate exists
int32_t llama_moe_stream::pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const {
    int32_t v = -1;

    for (uint32_t s = 0; s < sl.n_slots; s++) {
        if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
            return s;
        }
        if (v < 0) {
            v = s;
            continue;
        }
        const uint32_t hs = sl.route_hotness[sl.slot_expert[s]];
        const uint32_t hv = sl.route_hotness[sl.slot_expert[v]];
        if (hs < hv || (hs == hv && sl.slot_last_use[s] < sl.slot_last_use[v])) {
            v = s;
        }
    }

    return v;
}

// bind expert -> slot and mark it LOADING: evict the slot's prior occupant, bump slot_gen (so any
// in-flight load for the old occupant is recognized as stale), and update the expert_slot index
void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if (sl.slot_expert[slot] >= 0) {
        if (debug) {
            LLAMA_LOG_DEBUG("%s: layer %d: evict expert %d from slot %d\n", __func__, sl.il, sl.slot_expert[slot], slot);
        }
        sl.expert_slot[sl.slot_expert[slot]] = -1;
    }

    sl.slot_expert[slot] = expert;
    sl.slot_state[slot]  = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.slot_gen[slot]++;
    sl.slot_last_use[slot] = ++sl.use_counter;
    sl.expert_slot[expert] = slot;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_stream::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (no_alloc) {
        for (const auto & [buft, ctx_ptr] : ctxs) {
            res[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_ptr.get(), buft);
        }
    } else {
        for (const auto & buf : bufs) {
            res[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return res;
}

// custom-op callback (single-threaded on ith 0): given the router's expert ids, ensure every touched
// expert is resident - reserving cache slots and demand-loading misses, stalling until they commit -
// then rewrite each id to its cache slot. this only relabels ids, so the same experts are computed
// in the same order; the result matches a non-streamed run (bit-exact when both paths use the same
// kernels, as on CUDA; a CPU build that repacks the non-streamed weights can differ in the last bits).
void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;

    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_are_same_shape(a, dst));

    const int64_t n = ggml_nelements(a);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->n_calls++;
    mgr->start_workers_locked();

    // distinct experts touched by this ubatch, in first-use order
    sl->touched.assign(sl->n_expert, 0);
    sl->uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        if (e < 0 || (uint32_t) e >= sl->n_expert) {
            GGML_ABORT("MoE expert streaming: layer %d got expert id %d (valid range 0..%u)",
                    sl->il, e, sl->n_expert - 1);
        }
        if (!sl->touched[e]) {
            sl->touched[e] = 1;
            sl->uniq.push_back(e);
        }
    }

    if (sl->uniq.size() > sl->n_slots) {
        GGML_ABORT("MoE expert streaming: layer %d needs %zu distinct experts but the cache has only %u slots; "
                   "increase --moe-stream-cache or reduce the ubatch size (-ub)",
                sl->il, sl->uniq.size(), sl->n_slots);
    }

    // route hotness for eviction; halved periodically so a formerly-hot expert ages out
    mgr->update_hotness_locked(*sl);

    // classify the touched experts; reserve and enqueue demand loads in deterministic order
    std::fill(sl->keep.begin(), sl->keep.end(), 0);
    sl->demand_slots.clear();

    bool waited = false;
    for (const int32_t e : sl->uniq) {
        const int32_t s = sl->expert_slot[e];
        if (s >= 0) {
            if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                mgr->q_demand.push_back({ sl, e, s, sl->slot_gen[s] });
                mgr->cv_work.notify_one();
                waited = true;
            }
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
        } else {
            int32_t v;
            while ((v = mgr->pick_victim_locked(*sl, sl->keep.data())) < 0) {
                // every allowed slot is loading; wait for a commit and retry
                mgr->cv_done.wait(lk);
                if (mgr->load_failed) {
                    GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                }
            }
            mgr->reserve_slot_locked(*sl, e, v);
            mgr->q_demand.push_back({ sl, e, v, sl->slot_gen[v] });
            mgr->cv_work.notify_one();
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }

    if (waited) {
        mgr->cv_done.wait(lk, [&]{
            if (mgr->load_failed) {
                return true;
            }
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (mgr->load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
    }

    for (int64_t i = 0; i < n; i++) {
        const int32_t s = sl->expert_slot[ids[i]];
        GGML_ASSERT(s >= 0);
        sl->slot_last_use[s] = ++sl->use_counter;
        out[i] = s;
    }
}

// bump the route hotness of the touched experts (sl.uniq) and halve every counter periodically so
// a formerly-hot expert ages out
void llama_moe_stream::update_hotness_locked(llama_moe_stream_layer & sl) {
    for (const int32_t e : sl.uniq) {
        sat_inc(sl.route_hotness[e]);
    }
    if (hot_decay_interval > 0 && n_calls % hot_decay_interval == 0) {
        for (auto & sl2 : layers) {
            if (sl2) {
                for (auto & h : sl2->route_hotness) {
                    h >>= 1;
                }
            }
        }
    }
}
