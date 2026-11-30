#include "llama-moe-stream.h"

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <atomic>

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
static const uint64_t MOE_STREAM_RAM_OS_RESERVE      =  2ull*1024*1024*1024; // keep this much of MemAvailable free for the OS
static const uint64_t MOE_STREAM_RAM_PLE_DIV         = 4; // the PLE reserve is a quarter of the per-layer table
static const uint64_t MOE_STREAM_RAM_PLE_MIN         =  1ull*1024*1024*1024; // lower bound of the PLE reserve
static const uint64_t MOE_STREAM_RAM_PLE_MAX         = 32ull*1024*1024*1024; // upper bound of the PLE reserve
static const size_t   MOE_STREAM_FILL_CHUNK         = 64ull*1024*1024; // bulk read size of the load-time mirror fill
static const int32_t  MOE_STREAM_FILL_THREADS_MAX   = 8;

// hot host cache admission: admit an expert when the gap since its previous missed load (seen on
// any layer) is at most this many remap calls (hot policy only)
static const int64_t  MOE_STREAM_HOST_ADMIT_WINDOW  = 1024;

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

// total physical RAM, 0 when unknown
static uint64_t llama_moe_stream_phys_total() {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        return 0;
    }
    return status.ullTotalPhys;
#else
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != nullptr) {
        char line[256];
        uint64_t total_kb = 0;
        while (fgets(line, sizeof(line), f) != nullptr) {
            if (sscanf(line, "MemTotal: %" SCNu64 " kB", &total_kb) == 1) {
                break;
            }
        }
        fclose(f);
        if (total_kb > 0) {
            return total_kb * 1024;
        }
    }
    return 0;
#endif
}

// available physical RAM, 0 when unknown
static uint64_t llama_moe_stream_phys_avail() {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        return 0;
    }
    return status.ullAvailPhys;
#else
    // MemAvailable includes reclaimable page cache; without it the auto budget stays disabled
    // instead of falling back to MemFree, which is not the memory the tier may use
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != nullptr) {
        char line[256];
        uint64_t avail_kb = 0;
        while (fgets(line, sizeof(line), f) != nullptr) {
            if (sscanf(line, "MemAvailable: %" SCNu64 " kB", &avail_kb) == 1) {
                break;
            }
        }
        fclose(f);
        if (avail_kb > 0) {
            return avail_kb * 1024;
        }
    }
    return 0;
#endif
}

// PLE reserve: max(5% of MemTotal, a quarter of the PLE table), bounded by [1 GiB, min(MemTotal/4, 32 GiB)]; 0 when the model has no such table
uint64_t llama_moe_stream_ple_reserve(uint64_t total, uint64_t ple_bytes) {
    if (ple_bytes == 0) {
        return 0;
    }
    const uint64_t from_ram   = total / 20;                 // 5% of MemTotal
    const uint64_t from_table = ple_bytes / MOE_STREAM_RAM_PLE_DIV;
    uint64_t rsv = std::max(from_ram, from_table);
    uint64_t cap = MOE_STREAM_RAM_PLE_MAX;
    if (total > 0) {
        cap = std::min(cap, total / 4);
    }
    rsv = std::min(rsv, cap);
    return std::max(rsv, MOE_STREAM_RAM_PLE_MIN);
}

// host RAM tier budget: MemAvailable minus the PLE reserve and 2 GiB for the OS, capped by the expert bytes; 0 available means unknown
uint64_t llama_moe_stream_ram_budget(uint64_t total, uint64_t avail, uint64_t ple_bytes, uint64_t expert_bytes) {
    if (avail == 0) {
        return 0;
    }
    const uint64_t ple_rsv = llama_moe_stream_ple_reserve(total, ple_bytes);
    const uint64_t reserve = ple_rsv + MOE_STREAM_RAM_OS_RESERVE;
    const uint64_t budget  = avail > reserve ? avail - reserve : 0;
    return std::min(budget, expert_bytes);
}

// experts of one layer that a budget share can hold; 0 means the layer gets no host slab
uint32_t llama_moe_stream_layer_share(uint64_t budget_per_layer, uint64_t nb_layer_expert, uint32_t n_expert) {
    if (nb_layer_expert == 0 || n_expert == 0) {
        return 0;
    }
    return (uint32_t) std::min<uint64_t>(n_expert, budget_per_layer / nb_layer_expert);
}

// a host tier layer uses pinned memory only when the device exposes a host buffer and the private
// force switch is off
bool llama_moe_stream_use_pinned_host_buffer(bool force_pageable, bool device_has_host_buffer,
        bool buft_is_cpu, bool buft_is_host) {
    return !force_pageable && device_has_host_buffer && !buft_is_cpu && buft_is_host;
}

// test/measurement only: force the pageable host buffer even when the device exposes pinned memory
static bool moe_stream_force_pageable() {
    const char * v = std::getenv("LLAMA_MOE_STREAM_RAM_FORCE_PAGEABLE");
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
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
llama_moe_stream::llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct,
        uint64_t ram_budget, bool ram_auto, bool ram_hot, bool ram_seed, bool ram_prefill, bool waves)
        : n_slots(n_slots), ram_budget(ram_budget), ram_auto(ram_auto), ram_hot(ram_hot),
          ram_seed(ram_seed), ram_prefill(ram_prefill), waves(waves) {
    layers.resize(n_layer);

    this->n_io_threads = n_io_threads <= 0 ? MOE_STREAM_IO_THREADS_DEFAULT : n_io_threads;
    if ((uint32_t) this->n_io_threads > MOE_STREAM_IO_THREADS_MAX) {
        LLAMA_LOG_WARN("%s: clamping MoE I/O threads from %d to %u\n", __func__, this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);
    }
    this->n_io_threads = std::min<int32_t>(this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);

    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;
    trace         = std::getenv("LLAMA_MOE_STREAM_TRACE") != nullptr;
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
        uint16_t file_idx, size_t offs, uint32_t n_route_per_token) {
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
        sl->n_route_per_token = n_route_per_token;
    }
    GGML_ASSERT(sl->n_expert == n_expert);

    sl->weights.push_back({ cache, file_idx, offs, nb_expert });

    max_nb_expert = std::max(max_nb_expert, nb_expert);
    max_n_expert  = std::max(max_n_expert, n_expert);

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

// budget that mirrors one expert on every candidate layer: the sum of one expert per layer, no cap
static uint64_t llama_moe_stream_mirror_one_expert_budget(const uint64_t * nb_one_expert, size_t n) {
    uint64_t want = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t need = nb_one_expert[i];
        want = want > UINT64_MAX - need ? UINT64_MAX : want + need;
    }
    return want;
}

// mirror an even share of the experts of every streamed layer in host memory, so their device
// misses are a PCIe copy instead of a file read. The budget is split by layer, not consumed as a
// prefix. Pinned host memory is used when the device exposes it, pageable host memory otherwise.
void llama_moe_stream::fill_host_mirror() {
    if (ram_budget == 0 && !ram_auto) {
        return;
    }

    const uint64_t ram_budget_asked = ram_budget; // as requested, before any clamp

    const uint64_t ram_total = llama_moe_stream_phys_total();
    const uint64_t ram_free  = llama_moe_stream_phys_avail();

    auto expert_bytes = [](const llama_moe_stream_layer & sl) {
        uint64_t nb = 0;
        for (const auto & wt : sl.weights) {
            nb += wt.nb_expert;
        }
        return nb;
    };

    uint32_t n_mirror_layers = 0;
    uint32_t n_device        = 0;
    uint32_t n_host          = 0;
    uint64_t expert_total    = 0;

    for (const auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        const auto & sl = *sl_ptr;

        if (ggml_backend_buffer_is_host(sl.weights[0].cache->buffer)) {
            n_host++;
            continue; // the cache already lives in RAM, a mirror would duplicate it
        }
        n_device++;
        const uint64_t nb = expert_bytes(sl);
        if (nb > 0) {
            n_mirror_layers++;
            expert_total += nb * sl.n_expert;
        }
    }

    if (n_mirror_layers == 0) {
        if (n_host > 0 && n_device == 0) {
            LLAMA_LOG_WARN("%s: expert cache is in host memory, host mirror is redundant -- disabled\n", __func__);
        }
        return;
    }

    const uint64_t ple_rsv = llama_moe_stream_ple_reserve(ram_total, ple_bytes);
    const uint64_t ram_cap = llama_moe_stream_ram_budget(ram_total, ram_free, ple_bytes, expert_total);

    if (ram_auto) {
        ram_budget = ram_cap;
        if (ram_budget == 0) {
            LLAMA_LOG_WARN("%s: cannot size the auto host mirror budget (MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB), host mirror disabled\n",
                    __func__, ram_total / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                    ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0);
            return;
        }
        LLAMA_LOG_INFO("%s: host mirror budget = %.2f GiB (auto: MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB, expert bytes %.2f GiB, cap %.2f GiB)\n",
                __func__, ram_budget / 1024.0 / 1024.0 / 1024.0,
                ram_total / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0,
                expert_total / 1024.0 / 1024.0 / 1024.0, ram_cap / 1024.0 / 1024.0 / 1024.0);
    } else if (ram_free == 0) {
        // MemAvailable is unknown on this host: keep the explicit request, as the old policy did
        ram_budget = ram_budget_asked;
        LLAMA_LOG_WARN("%s: MemAvailable is unknown, host mirror budget requested %.2f GiB granted as-is\n",
                __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0);
    } else {
        ram_budget = std::min(ram_budget_asked, ram_cap);
        if (ram_budget_asked > ram_budget) {
            LLAMA_LOG_WARN("%s: host mirror budget requested %.2f GiB, granted %.2f GiB, cap %.2f GiB (MemAvailable %.2f GiB minus PLE reserve %.2f GiB minus OS reserve %.2f GiB, capped by %.2f GiB of expert bytes)\n",
                    __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0, ram_budget / 1024.0 / 1024.0 / 1024.0,
                    ram_cap / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                    ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0,
                    expert_total / 1024.0 / 1024.0 / 1024.0);
        }
        LLAMA_LOG_INFO("%s: host mirror budget requested %.2f GiB, granted %.2f GiB, cap %.2f GiB (MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB, expert bytes %.2f GiB)\n",
                __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0, ram_budget / 1024.0 / 1024.0 / 1024.0,
                ram_cap / 1024.0 / 1024.0 / 1024.0, ram_total / 1024.0 / 1024.0 / 1024.0,
                ram_free / 1024.0 / 1024.0 / 1024.0, ple_rsv / 1024.0 / 1024.0 / 1024.0,
                MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0, expert_total / 1024.0 / 1024.0 / 1024.0);
    }
    if (ram_budget == 0) {
        return;
    }

    // budget really granted: ram_budget is the effective value after the RAM cap
    const uint64_t budget_granted = ram_budget;

    const int64_t t_start = ggml_time_us();

    struct job {
        llama_moe_stream_weight * wt;
        uint32_t first;
        uint32_t last;
        uint8_t * dst;
    };
    std::vector<job> jobs;

    const uint64_t budget_per_layer = ram_budget / n_mirror_layers;

    uint32_t n_layers     = 0;
    size_t   n_mirrored   = 0;
    uint32_t n_pinned     = 0;                 // layers served by pinned host memory
    uint32_t n_pageable   = 0;                 // layers served by pageable host memory
    size_t   nb_min       = SIZE_MAX;          // one expert, per layer
    size_t   nb_max       = 0;                 // one expert, per layer
    size_t   nb_cand      = 0;                 // layers that were candidates for a job
    uint64_t nb_cand_sum  = 0;                 // one expert bytes per candidate layer, summed
    std::vector<uint64_t> nb_one_experts;      // one expert per candidate layer

    // reasons a layer gets no mirror job; the first skip keeps its key values for the warning
    enum skip_reason {
        SKIP_HOST_CACHE, // the cache already lives in host memory
        SKIP_EXPERT_ZERO, // the layer reports no expert bytes
        SKIP_BUDGET_ZERO, // the per-layer budget cannot hold one expert
        SKIP_OVERFLOW,   // the mirror size overflows size_t
        SKIP_ALLOC_FAIL, // the host buffer cannot be allocated
        SKIP_NO_HOST_BASE, // the host buffer exposes no host pointer
        SKIP_COUNT,
    };
    static const char * const skip_names[SKIP_COUNT] = {
        "cache already in host memory", "no expert bytes", "budget too small",
        "size overflow", "allocation failed", "no host base",
    };
    uint32_t n_skip[SKIP_COUNT] = { 0 };
    int32_t  first_skip        = -1;
    int32_t  first_skip_reason = -1;
    uint32_t first_skip_n_host = 0;
    double   first_skip_budget = 0.0;
    double   first_skip_expert = 0.0;

    // count a skip and keep the key values of the first one
    auto record_skip = [&](skip_reason r, int32_t il, uint32_t n_host_expert, double nb_expert) {
        n_skip[r]++;
        if (first_skip < 0) {
            first_skip        = il;
            first_skip_reason = r;
            first_skip_n_host = n_host_expert;
            first_skip_budget = budget_per_layer / 1024.0 / 1024.0;
            first_skip_expert = nb_expert / 1024.0 / 1024.0;
        }
    };

    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        auto & sl = *sl_ptr;

        if (ggml_backend_buffer_is_host(sl.weights[0].cache->buffer)) {
            record_skip(SKIP_HOST_CACHE, sl.il, 0, 0.0);
            continue;
        }

        const size_t   nb_expert = expert_bytes(sl);
        const uint32_t n_expert  = sl.n_expert;
        if (nb_expert == 0 || n_expert == 0) {
            record_skip(SKIP_EXPERT_ZERO, sl.il, 0, 0.0);
            continue;
        }

        const size_t nb_one = nb_expert / n_expert; // one expert, not the layer total
        nb_cand++;
        nb_cand_sum += nb_one;
        nb_one_experts.push_back(nb_one);
        nb_min = std::min(nb_min, nb_one);
        nb_max = std::max(nb_max, nb_one);

        const uint32_t n_host_expert = llama_moe_stream_layer_share(budget_per_layer, nb_expert, n_expert);
        if (n_host_expert == 0) {
            record_skip(SKIP_BUDGET_ZERO, sl.il, 0, nb_expert);
            LLAMA_LOG_WARN("%s: layer %d skipped: budget share %.2f MiB cannot hold one expert (%.2f MiB)\n",
                    __func__, sl.il, budget_per_layer / 1024.0 / 1024.0, nb_expert / 1024.0 / 1024.0);
            continue;
        }
        if (nb_expert > SIZE_MAX / n_host_expert) {
            record_skip(SKIP_OVERFLOW, sl.il, n_host_expert, nb_expert);
            if (debug) {
                LLAMA_LOG_DEBUG("%s: layer %d skipped (%s): n_expert = %u, nb_expert = %.2f MiB, n_host_expert = %u, budget_per_layer = %.2f MiB\n",
                        __func__, sl.il, skip_names[SKIP_OVERFLOW], n_expert, nb_expert / 1024.0 / 1024.0,
                        n_host_expert, budget_per_layer / 1024.0 / 1024.0);
            }
            continue;
        }

        const size_t nb_layer = (size_t) n_host_expert*nb_expert;

        // prefer a pinned host buffer so the mirror feeds device copies directly, then pageable
        // host memory, then the layer is skipped
        const ggml_backend_buffer_type_t cache_buft = ggml_backend_buffer_get_type(sl.weights[0].cache->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(cache_buft);
        ggml_backend_dev_props props = {};
        if (dev != nullptr) {
            ggml_backend_dev_get_props(dev, &props);
        }
        ggml_backend_buffer_type_t buft = dev != nullptr && props.caps.host_buffer ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        bool layer_pinned = llama_moe_stream_use_pinned_host_buffer(moe_stream_force_pageable(),
                props.caps.host_buffer, buft == ggml_backend_cpu_buffer_type(),
                buft != nullptr && ggml_backend_buft_is_host(buft));
        if (!layer_pinned) {
            buft = ggml_backend_cpu_buffer_type();
        }

        ggml_backend_buffer_ptr buf;
        if (layer_pinned) {
            buf.reset(ggml_backend_buft_alloc_buffer(buft, nb_layer));
        }
        if (!buf) {
            // a pinned allocation can fail under pressure; the mirror still works pageable
            buft = ggml_backend_cpu_buffer_type();
            layer_pinned = false;
            buf.reset(ggml_backend_buft_alloc_buffer(buft, nb_layer));
        }
        if (!buf) {
            record_skip(SKIP_ALLOC_FAIL, sl.il, n_host_expert, nb_expert);
            LLAMA_LOG_WARN("%s: host mirror allocation failed at layer %d, layer reads from file\n", __func__, sl.il);
            continue;
        }

        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        if (base == nullptr || !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buf.get()))) {
            record_skip(SKIP_NO_HOST_BASE, sl.il, n_host_expert, nb_expert);
            if (debug) {
                LLAMA_LOG_DEBUG("%s: layer %d skipped (%s): n_expert = %u, nb_expert = %.2f MiB, n_host_expert = %u, %.2f MiB, budget_per_layer = %.2f MiB\n",
                        __func__, sl.il, skip_names[SKIP_NO_HOST_BASE], n_expert, nb_expert / 1024.0 / 1024.0,
                        n_host_expert, nb_layer / 1024.0 / 1024.0, budget_per_layer / 1024.0 / 1024.0);
            }
            LLAMA_LOG_WARN("%s: host mirror buffer has no host base at layer %d, layer reads from file\n", __func__, sl.il);
            continue;
        }
        // a pinned allocator can fall back to pageable memory; report the memory really used
        layer_pinned = layer_pinned && ggml_backend_buffer_get_type(buf.get()) == buft;
        if (layer_pinned) {
            n_pinned++;
        } else {
            n_pageable++;
        }

        for (auto & wt : sl.weights) {
            jobs.push_back({ &wt, 0, n_host_expert, base });
            base += (size_t) n_host_expert*wt.nb_expert;
        }

        host_bufs.emplace_back(std::move(buf));
        n_mirrored += nb_layer;
        n_layers++;
    }

    if (jobs.empty()) {
        if (n_mirror_layers == 0) {
            if (n_host > 0 && n_device == 0) {
                LLAMA_LOG_WARN("%s: expert cache is in host memory, host mirror is redundant -- disabled\n", __func__);
            }
            return;
        }

        const char * first_name = first_skip_reason >= 0 ? skip_names[first_skip_reason] : "none";

        if (n_skip[SKIP_BUDGET_ZERO] == n_mirror_layers) {
            const double nb_mean = nb_cand > 0 ? nb_cand_sum / (double) nb_cand : 0.0;
            // a bare --moe-stream-ram N means N bytes, often meant as GiB
            static const char * budget_hint = !ram_auto && ram_budget_asked > 0 && ram_budget_asked < 1024*1024
                    ? ", the value has no G/M suffix, so it was read as bytes: add G/M or use auto" : "";
            char asked[64];
            if (ram_auto) {
                snprintf(asked, sizeof(asked), "auto");
            } else {
                snprintf(asked, sizeof(asked), "%" PRIu64 " B", ram_budget_asked);
            }
            LLAMA_LOG_WARN("%s: host mirror budget %.2f GiB (asked %s%s; RAM available %.2f, cap %.2f) cannot hold one expert per layer: %.2f MiB per layer over %u layer(s), one expert is %.2f to %.2f MiB (mean %.2f MiB) -- one expert on each layer needs %.2f GiB, raise --moe-stream-ram\n",
                    __func__, budget_granted / 1024.0 / 1024.0 / 1024.0, asked, budget_hint,
                    ram_free / 1024.0 / 1024.0 / 1024.0, ram_cap / 1024.0 / 1024.0 / 1024.0,
                    budget_per_layer / 1024.0 / 1024.0, n_mirror_layers,
                    nb_min / 1024.0 / 1024.0, nb_max / 1024.0 / 1024.0, nb_mean / 1024.0 / 1024.0,
                    llama_moe_stream_mirror_one_expert_budget(nb_one_experts.data(), nb_one_experts.size()) / 1024.0 / 1024.0 / 1024.0);
        } else {
            // compact list of the reasons that actually occurred
            std::string reason;
            uint32_t n_skip_total = 0;
            for (int r = 0; r < SKIP_COUNT; ++r) {
                if (n_skip[r] == 0) {
                    continue;
                }
                reason += reason.empty() ? "" : ", ";
                reason += format("%u %s", n_skip[r], skip_names[r]);
                n_skip_total += n_skip[r];
            }
            LLAMA_LOG_WARN("%s: no job created: %u/%u layer(s) skipped (%s); first: layer %d %s (n_host_expert %u), budget_per_layer %.2f MiB, one expert %.2f MiB (budget %.2f GiB, RAM available %.2f, cap %.2f)\n",
                    __func__, n_skip_total, n_mirror_layers,
                    reason.c_str(), first_skip, first_name, first_skip_n_host,
                    first_skip_budget, first_skip_expert,
                    budget_granted / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0, ram_cap / 1024.0 / 1024.0 / 1024.0);
        }
        host_bufs.clear();
        return;
    }

    const int32_t n_threads = std::max<int32_t>(1, std::min<int32_t>(
            std::min<int32_t>(n_io_threads, MOE_STREAM_FILL_THREADS_MAX), (int32_t) jobs.size()));
    const size_t fill_staging = std::max(MOE_STREAM_FILL_CHUNK, max_nb_expert) + 4*MOE_STREAM_DIRECT_ALIGN;

    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};

    auto fill_worker = [&]() {
        llama_files thread_files;
        try {
            for (const auto & path : file_paths) {
                thread_files.emplace_back(new llama_file(path.c_str(), "rb", use_direct_io));
            }
        } catch (...) {
            failed = true;
            return;
        }

        uint8_t * staging = (uint8_t *) moe_aligned_alloc(fill_staging);
        if (staging == nullptr) {
            failed = true;
            return;
        }

        while (!failed) {
            const size_t i = next++;
            if (i >= jobs.size()) {
                break;
            }
            const job & j = jobs[i];
            const size_t   nb = j.wt->nb_expert;
            const uint32_t g  = (uint32_t) std::max<size_t>(MOE_STREAM_FILL_CHUNK/nb, 1);
            llama_file & wf = *thread_files[j.wt->file_idx];

            for (uint32_t e = j.first; e < j.last && !failed; e += g) {
                const uint32_t n  = std::min(g, j.last - e);
                const size_t   sz = (size_t) n*nb;

                const uint8_t * src = llama_moe_stream_pread(wf, staging, sz, j.wt->offs + (size_t) e*nb, use_direct_io);
                if (src == nullptr) {
                    failed = true;
                    break;
                }
                memcpy(j.dst + (size_t) (e - j.first)*nb, src, sz);
            }
        }
        moe_aligned_free(staging);
    };

    std::vector<std::thread> fill_threads;
    fill_threads.reserve(n_threads - 1);
    try {
        for (int32_t i = 0; i + 1 < n_threads; i++) {
            fill_threads.emplace_back(fill_worker);
        }
    } catch (const std::exception &) {
        // let the already started threads drain and exit before the vector is destroyed
        failed = true;
        next   = jobs.size();
        for (auto & t : fill_threads) {
            t.join();
        }
        host_bufs.clear();
        LLAMA_LOG_WARN("%s: cannot start the host mirror fill threads, host mirror disabled\n", __func__);
        return;
    }
    fill_worker();
    for (auto & t : fill_threads) {
        t.join();
    }

    if (failed) {
        // nothing was published yet, so the workers still fall back to the file on every miss
        host_bufs.clear();
        throw std::runtime_error("MoE expert streaming: failed to fill the expert host mirror");
    }

    // publish only once every slab is in place, so a partial fill is never visible to the workers
    for (const auto & j : jobs) {
        j.wt->host       = j.dst;
        j.wt->host_first = j.first;
        j.wt->host_last  = j.last;
    }

    LLAMA_LOG_INFO("%s: expert host mirror = %.2f GiB over %u layers (pinned %u, pageable %u, %.2f s)\n",
            __func__, n_mirrored / 1024.0 / 1024.0 / 1024.0, n_layers, n_pinned, n_pageable,
            (ggml_time_us() - t_start)/1e6);
}

// allocate the hot host cache: n_host_slots slabs per device layer, left empty when allocated. The
// I/O workers fill slots on admitted misses and evict them by hotness + LRU. A pinned host buffer
// is used when the device exposes one, pageable host memory otherwise. A layer whose budget share
// covers all its experts gets n_expert slots, i.e. a complete mirror with no eviction.
void llama_moe_stream::setup_host_cache() {
    if (!ram_hot) {
        return;
    }
    if (ram_budget == 0 && !ram_auto) {
        throw std::runtime_error("MoE expert streaming: --moe-stream-ram-policy hot requires --moe-stream-ram N|auto");
    }

    const uint64_t ram_budget_asked = ram_budget;
    const uint64_t ram_total = llama_moe_stream_phys_total();
    const uint64_t ram_free  = llama_moe_stream_phys_avail();

    auto expert_bytes = [](const llama_moe_stream_layer & sl) {
        uint64_t nb = 0;
        for (const auto & wt : sl.weights) {
            nb += wt.nb_expert;
        }
        return nb;
    };

    uint32_t n_mirror_layers = 0;
    uint32_t n_device        = 0;
    uint32_t n_host          = 0;
    uint64_t expert_total    = 0;

    for (const auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        const auto & sl = *sl_ptr;
        if (ggml_backend_buffer_is_host(sl.weights[0].cache->buffer)) {
            n_host++;
            continue;
        }
        n_device++;
        const uint64_t nb = expert_bytes(sl);
        if (nb > 0) {
            n_mirror_layers++;
            expert_total += nb * sl.n_expert;
        }
    }

    if (n_device == 0) {
        // the cache already lives in RAM, a second tier would only duplicate it
        if (n_host > 0) {
            LLAMA_LOG_WARN("%s: expert cache is in host memory, host cache is redundant -- disabled\n", __func__);
        }
        return;
    }
    if (n_mirror_layers == 0) {
        LLAMA_LOG_WARN("%s: no layer can hold a host slot, host cache disabled\n", __func__);
        return;
    }

    const uint64_t ple_rsv = llama_moe_stream_ple_reserve(ram_total, ple_bytes);
    const uint64_t ram_cap = llama_moe_stream_ram_budget(ram_total, ram_free, ple_bytes, expert_total);

    if (ram_auto) {
        ram_budget = ram_cap;
        if (ram_budget == 0) {
            throw std::runtime_error(format(
                    "MoE expert streaming: cannot size the auto host cache budget (MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB)",
                    ram_total / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                    ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0));
        }
        LLAMA_LOG_INFO("%s: host cache budget = %.2f GiB (auto: MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB, expert bytes %.2f GiB, cap %.2f GiB)\n",
                __func__, ram_budget / 1024.0 / 1024.0 / 1024.0,
                ram_total / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0,
                expert_total / 1024.0 / 1024.0 / 1024.0, ram_cap / 1024.0 / 1024.0 / 1024.0);
    } else if (ram_free == 0) {
        ram_budget = ram_budget_asked;
        LLAMA_LOG_WARN("%s: MemAvailable is unknown, host cache budget requested %.2f GiB granted as-is\n",
                __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0);
    } else {
        ram_budget = std::min(ram_budget_asked, ram_cap);
        if (ram_budget_asked > ram_budget) {
            LLAMA_LOG_WARN("%s: host cache budget requested %.2f GiB, granted %.2f GiB, cap %.2f GiB (MemAvailable %.2f GiB minus PLE reserve %.2f GiB minus OS reserve %.2f GiB, capped by %.2f GiB of expert bytes)\n",
                    __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0, ram_budget / 1024.0 / 1024.0 / 1024.0,
                    ram_cap / 1024.0 / 1024.0 / 1024.0, ram_free / 1024.0 / 1024.0 / 1024.0,
                    ple_rsv / 1024.0 / 1024.0 / 1024.0, MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0,
                    expert_total / 1024.0 / 1024.0 / 1024.0);
        }
        LLAMA_LOG_INFO("%s: host cache budget requested %.2f GiB, granted %.2f GiB, cap %.2f GiB (MemTotal %.2f GiB, MemAvailable %.2f GiB, PLE reserve %.2f GiB, OS reserve %.2f GiB, expert bytes %.2f GiB)\n",
                __func__, ram_budget_asked / 1024.0 / 1024.0 / 1024.0, ram_budget / 1024.0 / 1024.0 / 1024.0,
                ram_cap / 1024.0 / 1024.0 / 1024.0, ram_total / 1024.0 / 1024.0 / 1024.0,
                ram_free / 1024.0 / 1024.0 / 1024.0, ple_rsv / 1024.0 / 1024.0 / 1024.0,
                MOE_STREAM_RAM_OS_RESERVE / 1024.0 / 1024.0 / 1024.0, expert_total / 1024.0 / 1024.0 / 1024.0);
    }
    if (ram_budget == 0) {
        throw std::runtime_error("MoE expert streaming: host cache budget is empty");
    }

    // hot mode does not allocate the static mirror (an expert lives in one tier only), so the
    // static share subtracted from the budget is zero and the whole budget feeds the hot tier
    const uint64_t budget_per_layer = ram_budget / n_mirror_layers;
    const int64_t  t_start          = ggml_time_us();

    uint32_t n_layers      = 0;
    uint32_t n_full_layers = 0;
    uint32_t n_slots_max   = 0;
    size_t   n_allocated   = 0;
    uint32_t n_pinned      = 0; // layers served by pinned host memory
    uint32_t n_pageable    = 0; // layers served by pageable host memory

    // drop every host cache reference before an error unwinds, so no partial tier stays visible
    auto disable = [&]() {
        for (const auto & sl_ptr : layers) {
            if (!sl_ptr) {
                continue;
            }
            sl_ptr->n_host_slots = 0;
            for (auto & wt : sl_ptr->weights) {
                wt.host_cache = nullptr;
            }
        }
        host_bufs.clear();
    };

    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        auto & sl = *sl_ptr;

        if (ggml_backend_buffer_is_host(sl.weights[0].cache->buffer)) {
            continue;
        }

        const size_t   nb_expert = expert_bytes(sl);
        const uint32_t n_expert  = sl.n_expert;
        if (nb_expert == 0) {
            continue;
        }

        const uint32_t n_host_expert = llama_moe_stream_layer_share(budget_per_layer, nb_expert, n_expert);
        if (n_host_expert == 0) {
            LLAMA_LOG_WARN("%s: layer %d skipped: budget share %.2f MiB cannot hold one expert (%.2f MiB); raise --moe-stream-ram\n",
                    __func__, sl.il, budget_per_layer / 1024.0 / 1024.0, nb_expert / 1024.0 / 1024.0);
            continue;
        }
        // a share that covers every expert still gets a cache: the slab is a 1:1 mirror of the
        // layer, so once every slot is resident no expert can miss and no eviction happens
        const bool full_layer = n_host_expert >= n_expert;
        if (nb_expert > SIZE_MAX / n_host_expert) {
            disable();
            throw std::runtime_error(format("MoE expert streaming: host cache size overflows at layer %d", sl.il));
        }

        const size_t nb_layer = (size_t) n_host_expert*nb_expert;

        // prefer a pinned host buffer so the cache feeds device copies directly, then pageable
        // host memory, then the layer is skipped
        const ggml_backend_buffer_type_t cache_buft = ggml_backend_buffer_get_type(sl.weights[0].cache->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(cache_buft);
        ggml_backend_dev_props props = {};
        if (dev != nullptr) {
            ggml_backend_dev_get_props(dev, &props);
        }
        ggml_backend_buffer_type_t buft = dev != nullptr && props.caps.host_buffer ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        bool layer_pinned = llama_moe_stream_use_pinned_host_buffer(moe_stream_force_pageable(),
                props.caps.host_buffer, buft == ggml_backend_cpu_buffer_type(),
                buft != nullptr && ggml_backend_buft_is_host(buft));
        if (!layer_pinned) {
            buft = ggml_backend_cpu_buffer_type();
        }

        ggml_backend_buffer_ptr buf;
        if (layer_pinned) {
            buf.reset(ggml_backend_buft_alloc_buffer(buft, nb_layer));
        }
        if (!buf) {
            // a pinned allocation can fail under pressure; the tier still works pageable
            buft = ggml_backend_cpu_buffer_type();
            layer_pinned = false;
            buf.reset(ggml_backend_buft_alloc_buffer(buft, nb_layer));
        }
        if (!buf) {
            LLAMA_LOG_WARN("%s: host cache allocation failed at layer %d, layer has no host slots\n", __func__, sl.il);
            continue;
        }

        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        if (base == nullptr || !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buf.get()))) {
            LLAMA_LOG_WARN("%s: host cache buffer has no host base at layer %d, layer has no host slots\n", __func__, sl.il);
            continue;
        }
        // a pinned allocator can fall back to pageable memory; report the memory really used
        layer_pinned = layer_pinned && ggml_backend_buffer_get_type(buf.get()) == buft;
        if (layer_pinned) {
            n_pinned++;
        } else {
            n_pageable++;
        }

        for (auto & wt : sl.weights) {
            wt.host_cache = base;
            base += (size_t) n_host_expert*wt.nb_expert;
        }

        sl.n_host_slots = n_host_expert;
        sl.host_slot_expert  .assign(n_host_expert, -1);
        sl.host_slot_state   .assign(n_host_expert, LLAMA_MOE_STREAM_SLOT_EMPTY);
        sl.host_slot_ref     .assign(n_host_expert, 0);
        sl.host_slot_gen     .assign(n_host_expert, 0);
        sl.host_slot_last_use.assign(n_host_expert, 0);
        sl.expert_host_slot  .assign(n_expert, -1);
        sl.host_use_counter = 0;
        last_host_miss.assign(max_n_expert, -1);

        host_bufs.emplace_back(std::move(buf));

        n_allocated += nb_layer;
        n_slots_max  = std::max(n_slots_max, n_host_expert);
        n_layers++;
        if (full_layer) {
            n_full_layers++;
        }
    }

    if (n_layers == 0) {
        disable();
        throw std::runtime_error(format(
                "MoE expert streaming: no streamed layer can hold one expert with the %.2f GiB host cache "
                "budget; raise --moe-stream-ram",
                ram_budget / 1024.0 / 1024.0 / 1024.0));
    }

    LLAMA_LOG_INFO("%s: %u layer(s) fully covered by the host tier, %u partial\n",
            __func__, n_full_layers, n_layers - n_full_layers);

    LLAMA_LOG_INFO("%s: dynamic host cache = %.2f GiB over %u layers, up to %u slots per layer (pinned %u, pageable %u, %.2f s)\n",
            __func__, n_allocated / 1024.0 / 1024.0 / 1024.0, n_layers, n_slots_max,
            n_pinned, n_pageable, (ggml_time_us() - t_start)/1e6);
}

// hot-seeded policy: copy the experts the static mirror would hold into the dynamic host cache,
// so the tier starts warm and admission/eviction adapt from there
void llama_moe_stream::fill_host_cache_seed() {
    if (!ram_hot || !ram_seed) {
        return;
    }
    if (host_bufs.empty()) {
        LLAMA_LOG_DEBUG("%s: host cache is not available, nothing to seed\n", __func__);
        return;
    }

    const int64_t t_start = ggml_time_us();

    struct job {
        llama_moe_stream_weight * wt;
        uint32_t count;
        uint8_t * dst;
    };
    std::vector<job> jobs;

    uint32_t n_layers = 0;
    size_t   n_seeded = 0;

    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        auto & sl = *sl_ptr;
        if (sl.n_host_slots == 0) {
            continue;
        }
        const uint32_t n_seed = std::min(sl.n_host_slots, sl.n_expert);
        for (auto & wt : sl.weights) {
            jobs.push_back({ &wt, n_seed, wt.host_cache });
            n_seeded += (size_t) n_seed*wt.nb_expert;
        }
        n_layers++;
    }

    if (jobs.empty()) {
        LLAMA_LOG_WARN("%s: no layer to seed, host cache stays empty\n", __func__);
        return;
    }

    const int32_t n_threads = std::max<int32_t>(1, std::min<int32_t>(
            std::min<int32_t>(n_io_threads, MOE_STREAM_FILL_THREADS_MAX), (int32_t) jobs.size()));
    const size_t fill_staging = std::max(MOE_STREAM_FILL_CHUNK, max_nb_expert) + 4*MOE_STREAM_DIRECT_ALIGN;

    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};

    auto fill_worker = [&]() {
        llama_files thread_files;
        try {
            for (const auto & path : file_paths) {
                thread_files.emplace_back(new llama_file(path.c_str(), "rb", use_direct_io));
            }
        } catch (...) {
            failed = true;
            return;
        }

        uint8_t * staging = (uint8_t *) moe_aligned_alloc(fill_staging);
        if (staging == nullptr) {
            failed = true;
            return;
        }

        while (!failed) {
            const size_t i = next++;
            if (i >= jobs.size()) {
                break;
            }
            const job & j = jobs[i];
            const size_t   nb = j.wt->nb_expert;
            const uint32_t g  = (uint32_t) std::max<size_t>(MOE_STREAM_FILL_CHUNK/nb, 1);
            llama_file & wf = *thread_files[j.wt->file_idx];

            for (uint32_t e = 0; e < j.count && !failed; e += g) {
                const uint32_t n  = std::min(g, j.count - e);
                const size_t   sz = (size_t) n*nb;

                const uint8_t * src = llama_moe_stream_pread(wf, staging, sz, j.wt->offs + (size_t) e*nb, use_direct_io);
                if (src == nullptr) {
                    failed = true;
                    break;
                }
                memcpy(j.dst + (size_t) e*nb, src, sz);
            }
        }
        moe_aligned_free(staging);
    };

    std::vector<std::thread> fill_threads;
    fill_threads.reserve(n_threads - 1);
    try {
        for (int32_t i = 0; i + 1 < n_threads; i++) {
            fill_threads.emplace_back(fill_worker);
        }
    } catch (const std::exception &) {
        // let the already started threads drain and exit before the vector is destroyed
        failed = true;
        next   = jobs.size();
        for (auto & t : fill_threads) {
            t.join();
        }
        throw std::runtime_error("MoE expert streaming: failed to start the host cache seed threads");
    }
    fill_worker();
    for (auto & t : fill_threads) {
        t.join();
    }

    if (failed) {
        // slots stay EMPTY, so no partial seed is ever visible to the workers
        throw std::runtime_error("MoE expert streaming: failed to seed the expert host cache");
    }

    // publish only once every slab is in place
    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        auto & sl = *sl_ptr;
        if (sl.n_host_slots == 0) {
            continue;
        }
        const uint32_t n_seed = std::min(sl.n_host_slots, sl.n_expert);
        for (uint32_t s = 0; s < n_seed; s++) {
            const int32_t e = (int32_t) s;
            sl.host_slot_expert[s]   = e;
            sl.host_slot_state[s]    = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            sl.host_slot_gen[s]      = 1;
            sl.host_slot_last_use[s] = ++sl.host_use_counter;
            sl.expert_host_slot[e]   = (int32_t) s;
            stats.n_host_seeds++;
        }
    }

    LLAMA_LOG_INFO("%s: seeded host cache = %.2f GiB over %u layers (%.2f s)\n",
            __func__, n_seeded / 1024.0 / 1024.0 / 1024.0, n_layers, (ggml_time_us() - t_start)/1e6);
}

// auto policy: the budget depends on MemAvailable after the first context allocated its KV cache
// and compute buffers, so the tier is allocated here instead of at load time. Runs once: a later
// context reuses the frozen budget and the filled tier.
void llama_moe_stream::alloc_auto_host_ram() {
    if (!ram_auto || ram_auto_done) {
        return;
    }
    ram_auto_done = true;

    if (ram_hot) {
        setup_host_cache();
        fill_host_cache_seed();
    } else {
        fill_host_mirror();
    }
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

        // resolve the hot host cache under the lock, then copy outside it; a claimed slot is
        // pinned by host_slot_ref and cannot be evicted while the slab copy runs
        int32_t  host_slot   = -1;
        uint64_t host_gen    = 0;
        bool     host_hit    = false;
        bool     host_insert = false;

        if (ram_hot) {
            if (sl.n_host_slots == 0) {
                // tier disabled (e.g. the expert cache already lives in host memory): every load
                // still counts as a host lookup so host hits + misses == loads
                stats.n_host_miss++;
            } else {
                const int32_t hs = sl.expert_host_slot[w.expert];
                if (hs >= 0 && sl.host_slot_state[hs] == LLAMA_MOE_STREAM_SLOT_RESIDENT &&
                        sl.host_slot_expert[hs] == w.expert) {
                    host_hit  = true;
                    host_slot = hs;
                    host_gen  = sl.host_slot_gen[hs];
                    sl.host_slot_ref[hs]++;
                    stats.n_host_hit++;
                } else {
                    stats.n_host_miss++;
                    if (w.admit) {
                        // second-access admission: a slab is inserted only when this expert missed
                        // within the window, i.e. it is likely to be asked again; the count is over
                        // all layers, so a miss at one layer sees the selection seen by the others
                        const int64_t prev = last_host_miss[w.expert];
                        if (hs < 0 && prev >= 0 && n_calls >= prev && n_calls - prev <= MOE_STREAM_HOST_ADMIT_WINDOW) {
                            const int32_t v = pick_host_victim_locked(sl);
                            if (v >= 0) {
                                reserve_host_slot_locked(sl, w.expert, v);
                                sl.host_slot_ref[v]++;
                                host_slot   = v;
                                host_gen    = sl.host_slot_gen[v];
                                host_insert = true;
                            }
                        }
                        if (n_calls > prev) {
                            last_host_miss[w.expert] = n_calls;
                        }
                    }
                }
            }
        }

        lk.unlock();

        bool ok = true;
        bool from_ram = true;
        int64_t insert_us = 0;
        for (const auto & wt : sl.weights) {
            const uint8_t * data = nullptr;
            if (host_hit) {
                GGML_ASSERT(wt.host_cache != nullptr);
                data = wt.host_cache + (size_t) host_slot*wt.nb_expert;
            } else if (wt.host != nullptr && (uint32_t) w.expert >= wt.host_first && (uint32_t) w.expert < wt.host_last) {
                // static host mirror: the miss is a PCIe copy, not a file read
                data = wt.host + (size_t) (w.expert - wt.host_first)*wt.nb_expert;
            } else {
                from_ram = false;
#ifdef _WIN32
                llama_file & wf = *worker_files[wt.file_idx];
#else
                llama_file & wf = *files[wt.file_idx];
#endif
                data = llama_moe_stream_pread(wf, staging, wt.nb_expert, wt.offs + (size_t) w.expert*wt.nb_expert, use_direct_io);
            }
            if (data == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(wt.cache, data, (size_t) w.slot*wt.nb_expert, wt.nb_expert);
            if (host_insert) {
                GGML_ASSERT(wt.host_cache != nullptr);
                const int64_t t0 = ggml_time_us();
                memcpy(wt.host_cache + (size_t) host_slot*wt.nb_expert, data, wt.nb_expert);
                insert_us += ggml_time_us() - t0;
            }
        }

        lk.lock();

        if (host_slot >= 0) {
            sl.host_slot_ref[host_slot]--;
            if (host_hit) {
                if (sl.host_slot_gen[host_slot] == host_gen) {
                    sl.host_slot_last_use[host_slot] = ++sl.host_use_counter;
                }
            } else {
                stats.t_host_insert_us += insert_us;
                if (ok && sl.host_slot_gen[host_slot] == host_gen &&
                        sl.host_slot_state[host_slot] == LLAMA_MOE_STREAM_SLOT_LOADING &&
                        sl.host_slot_expert[host_slot] == w.expert) {
                    sl.host_slot_state[host_slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
                    sl.host_slot_last_use[host_slot] = ++sl.host_use_counter;
                    stats.n_host_insertions++;
                } else {
                    // failed or stale insert: do not publish a partial slab
                    sl.host_slot_state[host_slot] = LLAMA_MOE_STREAM_SLOT_EMPTY;
                    sl.host_slot_expert[host_slot] = -1;
                    if (sl.expert_host_slot[w.expert] == host_slot) {
                        sl.expert_host_slot[w.expert] = -1;
                    }
                }
            }
        }

        sl.slot_claimed[w.slot] = 0;
        if (!ok) {
            load_failed = true;
        } else {
            sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            if (from_ram) {
                stats.n_ram_hit++;
            } else {
                stats.n_ram_miss++;
            }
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
        stats.n_evictions++;
    }

    sl.slot_expert[slot] = expert;
    sl.slot_state[slot]  = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.slot_gen[slot]++;
    sl.slot_last_use[slot] = ++sl.use_counter;
    sl.expert_slot[expert] = slot;
}

// least valuable evictable host slot: empty first, then coldest resident (min route hotness, oldest
// use as tiebreak); slots claimed by a worker or still loading are never candidates
int32_t llama_moe_stream::pick_host_victim_locked(llama_moe_stream_layer & sl) const {
    int32_t v = -1;

    for (uint32_t s = 0; s < sl.n_host_slots; s++) {
        if (sl.host_slot_ref[s] != 0 || sl.host_slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
        if (sl.host_slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
            return s;
        }
        if (v < 0) {
            v = s;
            continue;
        }
        const uint32_t hs = sl.route_hotness[sl.host_slot_expert[s]];
        const uint32_t hv = sl.route_hotness[sl.host_slot_expert[v]];
        if (hs < hv || (hs == hv && sl.host_slot_last_use[s] < sl.host_slot_last_use[v])) {
            v = s;
        }
    }

    return v;
}

// bind expert -> host slot, dropping the prior occupant and bumping host_slot_gen so a stale
// insertion cannot publish over a newer reservation; the caller owns the slot until it releases
// host_slot_ref
void llama_moe_stream::reserve_host_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if (sl.host_slot_expert[slot] >= 0) {
        sl.expert_host_slot[sl.host_slot_expert[slot]] = -1;
        stats.n_host_evictions++;
    }

    sl.host_slot_expert[slot]   = expert;
    sl.host_slot_state[slot]    = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.host_slot_gen[slot]++;
    sl.host_slot_last_use[slot] = ++sl.host_use_counter;
    sl.expert_host_slot[expert] = slot;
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

void llama_moe_stream::print_stats() const {
    std::lock_guard<std::mutex> lock(mtx);

    const int64_t n_touched = stats.n_dev_hit + stats.n_dev_miss;
    const int64_t n_loads   = stats.n_ram_hit + stats.n_ram_miss;
    LLAMA_LOG_INFO("%s: moe stream: remap calls = %" PRId64 ", device hits = %" PRId64 ", device misses = %" PRId64 ", hit rate = %.2f%%\n",
            __func__, n_calls, stats.n_dev_hit, stats.n_dev_miss,
            n_touched > 0 ? 100.0*stats.n_dev_hit/n_touched : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: ram hits = %" PRId64 ", ram misses = %" PRId64 ", loads = %" PRId64 " (disk = %" PRId64 "), ram hit rate = %.2f%%, evictions = %" PRId64 "\n",
            __func__, stats.n_ram_hit, stats.n_ram_miss, n_loads, stats.n_ram_miss,
            n_loads > 0 ? 100.0*stats.n_ram_hit/n_loads : 0.0, stats.n_evictions);
    LLAMA_LOG_INFO("%s: moe stream: device misses = %" PRId64 ", ram hits + ram misses = %" PRId64 ", load stall = %.2f ms total (%.3f ms per remap call)\n",
            __func__, stats.n_dev_miss, n_loads, stats.t_stall_us/1000.0, n_calls > 0 ? stats.t_stall_us/1000.0/n_calls : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: wave calls = %" PRId64 ", waves = %" PRId64 ", preloads = %" PRId64 ", ready on arrival = %" PRId64 ", wave stall = %.2f ms total (%.3f ms per wave)\n",
            __func__, stats.n_wave_calls, stats.n_waves_run, stats.n_preload_issued, stats.n_preload_ready,
            stats.t_stall_wave_us/1000.0, stats.n_waves_run > 0 ? stats.t_stall_wave_us/1000.0/stats.n_waves_run : 0.0);

    // hot policy: one host lookup per committed load, so host hits + host misses == ram hits + ram
    // misses == device misses. No static mirror is allocated in this mode, so host misses are disk
    // loads, host insertions count only runtime slabs (seeds are reported separately) and host
    // evictions never exceed host insertions + seeded slots. A disabled layer counts every load as
    // a miss.
    if (ram_hot) {
        const int64_t n_lookups = stats.n_host_hit + stats.n_host_miss;
        LLAMA_LOG_INFO("%s: moe stream: host hits = %" PRId64 ", host misses = %" PRId64 ", host hit rate = %.2f%%, host seeds = %" PRId64 ", host evictions = %" PRId64 ", host insertions = %" PRId64 "\n",
                __func__, stats.n_host_hit, stats.n_host_miss,
                n_lookups > 0 ? 100.0*stats.n_host_hit/n_lookups : 0.0,
                stats.n_host_seeds, stats.n_host_evictions, stats.n_host_insertions);
        LLAMA_LOG_INFO("%s: moe stream: host insertion = %.2f ms total\n",
                __func__, stats.t_host_insert_us/1000.0);
    }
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

    // decode loads may always insert into the hot host cache; prefill loads only with the opt-in
    // flag, since the measurements show it can help or hurt depending on the model
    const bool host_admit = mgr->ram_hot && (!mgr->prefill_active.load(std::memory_order_relaxed) || mgr->ram_prefill);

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

    // admission check: the single-pass remap loads every distinct expert of the ubatch at once. Done
    // before any eviction or load, so a ubatch that does not fit fails cleanly with nothing touched
    if (sl->uniq.size() > sl->n_slots) {
        const size_t n_distinct = sl->uniq.size();
        const size_t n_rec      = std::min<size_t>((n_distinct*5 + 3)/4, sl->n_expert); // +25%, capped at n_expert
        const size_t n_tok      = n/std::max<uint32_t>(sl->n_route_per_token, 1);
        LLAMA_LOG_ERROR("%s: MoE expert streaming: layer %d ubatch touches %zu distinct experts but the cache has %u slots per layer\n",
                __func__, sl->il, n_distinct, sl->n_slots);
        GGML_ABORT("MoE expert streaming: a ubatch of %zu tokens on layer %d routes to %zu distinct experts, more than the %u cache slots; "
                   "raise --moe-stream-cache to %zus (at least %zu), or keep the ubatch at %u tokens or less, "
                   "or pass --moe-stream-waves (faster, not bit-exact on CPU)",
                n_tok, sl->il, n_distinct, sl->n_slots, n_rec, n_distinct, sl->n_slots);
    }

    // routing trace (off by default); n = number of router ids, so a single-token decode call has n == n_expert_used
    if (mgr->trace) {
        LLAMA_LOG_INFO("%s: moe trace: layer=%d call=%" PRId64 " ids=%" PRId64 " distinct=%zu\n",
                __func__, sl->il, mgr->n_calls, n, sl->uniq.size());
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
                mgr->q_demand.push_back({ sl, e, s, sl->slot_gen[s], host_admit });
                mgr->cv_work.notify_one();
                waited = true;
            }
            mgr->stats.n_dev_hit++;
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
            mgr->q_demand.push_back({ sl, e, v, sl->slot_gen[v], host_admit });
            mgr->cv_work.notify_one();
            mgr->stats.n_dev_miss++;
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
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
        mgr->stats.t_stall_us += ggml_time_us() - t0;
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

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
llama_moe_stream_wave * llama_moe_stream_layer::wave_userdata(int32_t wave, uint32_t capacity) {
    GGML_ASSERT(capacity >= 1 && capacity <= n_slots);
    plan_capacity = capacity;
    while ((size_t) wave >= wave_ud.size()) {
        auto ud = std::make_unique<llama_moe_stream_wave>();
        ud->sl   = this;
        ud->wave = (int32_t) wave_ud.size();
        wave_ud.push_back(std::move(ud));
    }
    return wave_ud[wave].get();
}

// splits the touched experts of a ubatch into waves: consecutive first-use order, plan_capacity
// experts per wave. Returns the number of waves; expert_wave[e] is e's wave or 0xffff when untouched
uint32_t llama_moe_stream_layer::plan_waves(const int32_t * ids, int64_t n_tok, uint32_t n_used,
        uint32_t n_expert, uint32_t plan_capacity, std::vector<uint16_t> & expert_wave,
        std::vector<int32_t> & uniq) {
    GGML_ASSERT(plan_capacity > 0 && n_expert <= 0xfffe); // 0xffff marks an untouched expert

    expert_wave.assign(n_expert, 0xffff);
    uniq.clear();
    for (int64_t i = 0; i < n_tok*n_used; i++) {
        const int32_t e = ids[i];
        if (e < 0 || (uint32_t) e >= n_expert) {
            GGML_ABORT("MoE expert streaming: got expert id %d (valid range 0..%u)", e, n_expert - 1);
        }
        if (expert_wave[e] != 0xffff) {
            continue;
        }
        // (uniq.size() + plan_capacity - 1)/plan_capacity <= n_expert so the wave index fits
        expert_wave[e] = (uint16_t) (uniq.size()/plan_capacity);
        uniq.push_back(e);
    }

    return (uint32_t) ((uniq.size() + plan_capacity - 1)/plan_capacity);
}

void llama_moe_stream_layer::emit_wave_slots(const std::vector<uint16_t> & expert_wave, const int32_t * ids,
        const int32_t * expert_slot, int32_t * out, int32_t w, uint32_t n_used, int64_t n_tok) {
    for (int64_t t = 0; t < n_tok; t++) {
        for (uint32_t kk = 0; kk < n_used; kk++) {
            const int64_t i = t*n_used + kk;
            const int32_t e = ids[i];
            if (expert_wave[e] != (uint16_t) w) {
                out[i] = -1;
                continue;
            }
            out[i] = expert_slot[e];
        }
    }
}

// wave 0 of a ubatch: record the distinct touched experts (sl.uniq, first-use order) and split them
// into consecutive groups of plan_capacity, one group per wave (sl.expert_wave[e] = e's wave)
void llama_moe_stream::plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n_tok, uint32_t n_used) {
    n_calls++;
    start_workers_locked();

    const uint32_t n_waves = llama_moe_stream_layer::plan_waves(ids, n_tok, n_used, sl.n_expert,
            sl.plan_capacity, sl.expert_wave, sl.uniq);

    sl.touched.assign(sl.n_expert, 0);
    for (const int32_t e : sl.uniq) {
        sl.touched[e] = 1;
    }

    update_hotness_locked(sl);

    GGML_ASSERT(n_waves <= 0xff);
    sl.plan_next_wave = 0;
}

// make wave w's expert slice (uniq[w*cap .. +count)) resident, waiting for its loads, and best-effort
// preload the next wave so its loads overlap this wave's compute; leaves sl.demand_slots = this wave's slots
void llama_moe_stream::stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl,
        int32_t w, bool host_admit) {
    const size_t first = (size_t) w*sl.plan_capacity;
    const size_t count = first < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - first) : 0;

    std::fill(sl.keep.begin(), sl.keep.end(), 0);
    sl.demand_slots.clear();

    // protect the next wave's already-resident experts so this wave's victims do not evict them
    const size_t nfirst = first + sl.plan_capacity;
    const size_t ncount = nfirst < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - nfirst) : 0;
    for (size_t i = nfirst; i < nfirst + ncount; i++) {
        const int32_t s = sl.expert_slot[sl.uniq[i]];
        if (s >= 0) {
            sl.keep[s] = 1;
        }
    }

    // reserve and demand-load this wave's experts (per-expert, same path as the decode remap)
    bool waited = false;
    if (count > 0) {
        stats.n_waves_run++;
        for (size_t i = first; i < first + count; i++) {
            const int32_t e = sl.uniq[i];
            const int32_t s = sl.expert_slot[e];
            if (s >= 0) {
                // resident, or still loading from the previous wave's preload
                if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                    q_demand.push_back({ &sl, e, s, sl.slot_gen[s], host_admit });
                    cv_work.notify_one();
                    waited = true;
                } else {
                    stats.n_preload_ready++;
                }
                stats.n_dev_hit++;
                sl.keep[s] = 1;
                sl.demand_slots.push_back(s);
            } else {
                int32_t v;
                while ((v = pick_victim_locked(sl, sl.keep.data())) < 0) {
                    cv_done.wait(lk);
                    if (load_failed) {
                        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                    }
                }
                reserve_slot_locked(sl, e, v);
                q_demand.push_back({ &sl, e, v, sl.slot_gen[v], host_admit });
                cv_work.notify_one();
                stats.n_dev_miss++;
                waited = true;
                sl.keep[v] = 1;
                sl.demand_slots.push_back(v);
            }
        }
    }

    // best-effort preload of the next wave so its loads overlap this wave's compute; never waits,
    // whatever cannot be reserved now becomes the next wave's demand load
    for (size_t i = nfirst; i < nfirst + ncount; i++) {
        const int32_t e = sl.uniq[i];
        if (sl.expert_slot[e] >= 0) {
            continue;
        }
        const int32_t v = pick_victim_locked(sl, sl.keep.data());
        if (v < 0) {
            continue;
        }
        reserve_slot_locked(sl, e, v);
        sl.keep[v] = 1;
        q_demand.push_back({ &sl, e, v, sl.slot_gen[v], host_admit });
        cv_work.notify_one();
        stats.n_preload_issued++;
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
        cv_done.wait(lk, [&]{
            if (load_failed) {
                return true;
            }
            for (const int32_t s : sl.demand_slots) {
                if (sl.slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
        stats.t_stall_wave_us += ggml_time_us() - t0;
    }
}

// write out[i] = the cache slot the GEMM should index for each (token, expert) pair of wave w;
// pairs whose expert belongs to another wave get -1 and are skipped by mul_mat_id
void llama_moe_stream::emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out,
        int32_t w, uint32_t n_ids, int64_t n_tok) {
    llama_moe_stream_layer::emit_wave_slots(sl.expert_wave, ids, sl.expert_slot.data(), out, w, n_ids, n_tok);

    // LRU stamp the slots this wave uses, so eviction sees the reuse of this call
    for (int64_t i = 0; i < n_tok*n_ids; i++) {
        if (out[i] < 0) {
            continue;
        }
        GGML_ASSERT(sl.slot_state[out[i]] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
        sl.slot_last_use[out[i]] = ++sl.use_counter;
    }
}

// Custom-op callback for one pass of multi-pass prefill. When a ubatch touches more experts than the
// cache holds, build_moe_ffn runs the expert GEMMs in several waves; this runs once per wave (single-
// threaded on ith 0), in wave order. For wave w it makes that wave's expert slice resident (preloading
// the next wave), then writes the slot ids the GEMM indexes. Out-of-wave pairs get -1, so the GEMM
// skips them. The router's expert choice is untouched, so the output matches a non-streamed run.
void llama_moe_stream_wave_ids(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));
    GGML_ASSERT(dst->data != a->data); // the emit must not clobber the ids the other waves read

    // wave order and previous-wave completion: the graph appends a 1-element view of the previous
    //   wave's output to src[1], so MUL_MAT_ID runs only after this op and this op only after the
    //   previous wave's GEMMs have finished reading their slots (GGML_OP_CUSTOM is atomic to the
    //   scheduler, and the view pins the previous wave's allocation for the whole graph)
    GGML_ASSERT(w == 0 || dst->src[1] != nullptr);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->stats.n_wave_calls++;

    const uint32_t n_ids = (uint32_t) a->ne[0]; // experts per token (n_expert_used)

    if (w == 0) {
        mgr->plan_waves_locked(*sl, ids, a->ne[1], n_ids);
    }
    GGML_ASSERT(sl->plan_next_wave == w); // waves must run in order (enforced by the graph ordering token)

    const bool host_admit = mgr->ram_hot && (!mgr->prefill_active.load(std::memory_order_relaxed) || mgr->ram_prefill);

    mgr->stage_wave_locked(lk, *sl, w, host_admit); // make this wave resident, preload the next
    sl->plan_next_wave = w + 1;

    mgr->emit_wave_slots(*sl, ids, out, w, n_ids, a->ne[1]);
}
