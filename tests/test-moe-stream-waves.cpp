//
// test-moe-stream-waves - the wave grouping of the MoE expert streaming multi-pass prefill, and
// the pure host RAM budget rules
//
// No model needed: the grouping is a pure function of the router ids, and the budget rules are
// pure arithmetic. The wave checks verify the invariants the engine relies on: the waves cover
// every (token, route) pair exactly once, each token's routes stay inside one wave, and a wave
// writes -1 for the pairs of the other waves.
//

#include "llama-moe-stream.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { printf("%s:%d: FAIL %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

// one case: plan the waves of n_tok tokens routed to n_used experts of a 0..n_expert pool, then
// check the grouping and the per-wave slot emission. run_token_check requires every token's routes
// to stay inside one wave, which only holds when the case keeps a token's experts close in the
// first-use order (the engine relies on plan_capacity >= n_expert_used, not on this layout)
static void check_case(const char * name, const std::vector<int32_t> & ids, int64_t n_tok, uint32_t n_used,
        uint32_t n_expert, uint32_t plan_capacity, bool run_token_check) {
    const int failures_before = n_failed;

    std::vector<uint16_t> expert_wave;
    std::vector<int32_t> uniq;
    const uint32_t n_waves = llama_moe_stream_layer::plan_waves(ids.data(), n_tok, n_used, n_expert,
            plan_capacity, expert_wave, uniq);

    // the number of waves covers every distinct expert, plan_capacity at a time
    CHECK(n_waves == (uint32_t) ((uniq.size() + plan_capacity - 1)/plan_capacity));

    // every distinct touched expert is listed once, in first-use order
    {
        std::vector<uint8_t> seen(n_expert, 0);
        std::vector<int32_t> expect;
        for (const int32_t e : ids) {
            if (!seen[e]) {
                seen[e] = 1;
                expect.push_back(e);
            }
        }
        CHECK(expect == uniq);
        for (uint32_t e = 0; e < n_expert; e++) {
            CHECK((expert_wave[e] != 0xffff) == (seen[e] != 0));
        }
        for (size_t i = 0; i < uniq.size(); i++) {
            CHECK(expert_wave[uniq[i]] == (uint16_t) (i/plan_capacity));
            CHECK(expert_wave[uniq[i]] < n_waves);
        }
    }

    // a token's routes stay in one wave (the load-time invariant is n_expert_used <= plan_capacity)
    if (run_token_check) {
        for (int64_t t = 0; t < n_tok; t++) {
            const uint16_t w = expert_wave[ids[t*n_used]];
            for (uint32_t k = 1; k < n_used; k++) {
                CHECK(expert_wave[ids[t*n_used + k]] == w);
            }
        }
    }

    // the slot ids: expert e sits in cache slot e+1 so a 0 output is distinguishable from -1
    std::vector<int32_t> expert_slot(n_expert);
    for (uint32_t e = 0; e < n_expert; e++) {
        expert_slot[e] = (int32_t) e + 1;
    }

    std::vector<int32_t> out(ids.size());
    std::vector<int32_t> covered(ids.size(), 0);
    for (uint32_t w = 0; w < n_waves; w++) {
        std::fill(out.begin(), out.end(), -7);
        llama_moe_stream_layer::emit_wave_slots(expert_wave, ids.data(), expert_slot.data(), out.data(),
                (int32_t) w, n_used, n_tok);
        for (size_t i = 0; i < ids.size(); i++) {
            const int32_t e = ids[i];
            if (expert_wave[e] == w) {
                CHECK(out[i] == expert_slot[e]);
                covered[i]++;
            } else {
                CHECK(out[i] == -1);
            }
        }
    }

    // every pair is covered exactly once across the waves
    for (const int32_t c : covered) {
        CHECK(c == 1);
    }

    if (n_failed == failures_before) {
        printf("%s: %u tokens, %u used, %u experts, cap %u -> %u waves, %zu distinct: OK\n",
                name, (unsigned) n_tok, n_used, n_expert, plan_capacity, n_waves, uniq.size());
    } else {
        printf("%s: FAILED\n", name);
    }
}

// the host RAM budget rules: pure arithmetic, no model needed. GiB is the unit of the checks.
static void check_budget() {
    const uint64_t GiB = 1024ull*1024*1024;
    const int failures_before = n_failed;

    // auto: min(MemTotal - 10 GiB, MemAvailable_post - 5 GiB)
    CHECK(llama_moe_stream_auto_budget(24*GiB, 22*GiB) == 14*GiB);
    CHECK(llama_moe_stream_auto_budget(122*GiB, 115*GiB) == 110*GiB);
    CHECK(llama_moe_stream_auto_budget(8*GiB, 20*GiB) == 0);
    CHECK(llama_moe_stream_auto_budget(0, 20*GiB) == 15*GiB);
    CHECK(llama_moe_stream_auto_budget(24*GiB, 4*GiB) == 0);
    CHECK(llama_moe_stream_auto_budget(24*GiB, 0) == 0);

    // the exact bounds: 10 GiB of total and 5 GiB of available leave nothing
    CHECK(llama_moe_stream_auto_budget(10*GiB, 100*GiB) == 0);
    CHECK(llama_moe_stream_auto_budget(100*GiB, 5*GiB) == 0);
    CHECK(llama_moe_stream_auto_budget(10*GiB + 1, 5*GiB + 1) == 1);
    // no unsigned underflow below the reserves
    CHECK(llama_moe_stream_auto_budget(1, 1) == 0);
    CHECK(llama_moe_stream_auto_budget(0, 1) == 0);

    // explicit N: kept unless MemTotal caps it, never rewritten by a ratio
    CHECK(llama_moe_stream_explicit_budget(200*GiB, 0) == 200*GiB);
    CHECK(llama_moe_stream_explicit_budget(200*GiB, 122*GiB) == 112*GiB);
    CHECK(llama_moe_stream_explicit_budget(1*GiB, 122*GiB) == 1*GiB);
    CHECK(llama_moe_stream_explicit_budget(200*GiB, 8*GiB) == 0);
    CHECK(llama_moe_stream_explicit_budget(0, 122*GiB) == 0);

    // per-layer share: budget split evenly, capped by the expert count, 0 means skip
    // 100 MiB over 10 layers = 10 MiB per layer, one expert is 2 MiB -> 5 experts
    CHECK(llama_moe_stream_layer_share(100*1024*1024/10, 2*1024*1024, 64) == 5);
    CHECK(llama_moe_stream_layer_share(1*1024*1024, 2*1024*1024, 64) == 0);
    CHECK(llama_moe_stream_layer_share(100*GiB, 1*GiB, 8) == 8);
    CHECK(llama_moe_stream_layer_share(100*GiB, 0, 8) == 0);
    CHECK(llama_moe_stream_layer_share(100*GiB, 1*GiB, 0) == 0);

    // the buffer type decision: pinned only when the device exposes a host buffer and no force
    CHECK(llama_moe_stream_use_pinned_host_buffer(false, true,  false, true));
    CHECK(!llama_moe_stream_use_pinned_host_buffer(true,  true,  false, true)); // forced pageable
    CHECK(!llama_moe_stream_use_pinned_host_buffer(false, false, false, true)); // no host buffer
    CHECK(!llama_moe_stream_use_pinned_host_buffer(false, true,  true,  true)); // CPU buffer
    CHECK(!llama_moe_stream_use_pinned_host_buffer(false, true,  false, false)); // not a host type

    // hot partial plan: a 20 MiB share serves the 5 MiB layer, skips the 30 MiB one
    {
        const uint64_t share = 20*1024*1024;
        const uint32_t n_a = llama_moe_stream_layer_share(share,  5*1024*1024, 64);
        const uint32_t n_b = llama_moe_stream_layer_share(share, 30*1024*1024, 64);
        CHECK(n_a == 4);
        CHECK(n_b == 0);
        CHECK((n_a > 0) + (n_b > 0) == 1);
    }

    printf("budget checks: %s\n", n_failed == failures_before ? "OK" : "FAILED");
}

// the hot tier plan: budget/n_layers is the per-layer share and every layer gets
// layer_share(share, nb_expert, n_expert) slots, including the layers whose share covers all their
// experts (a 1:1 cache, not a skip). setup_host_cache applies exactly this rule.
static void check_hot_plan() {
    const uint64_t MiB = 1024ull*1024;
    const uint64_t GiB = 1024ull*MiB;
    const int failures_before = n_failed;

    auto deepseek_layers = [&]() {
        // 5 layers of 6.592 MiB/expert, 15 of 7.295, 10 of 9.404, 8 of 9.07, 2 of 9.756
        const double mib[]    = { 6.592, 7.295, 9.404, 9.07, 9.756 };
        const int    counts[] = { 5, 15, 10, 8, 2 };
        std::vector<uint64_t> layer_bytes;
        for (int g = 0; g < 5; g++) {
            for (int i = 0; i < counts[g]; i++) {
                layer_bytes.push_back((uint64_t) (mib[g]*MiB));
            }
        }
        return layer_bytes;
    };
    auto plan = [](uint64_t budget, const std::vector<uint64_t> & layer_bytes, uint32_t n_expert) {
        const uint64_t share = budget / layer_bytes.size();
        std::vector<uint32_t> slots;
        for (const uint64_t nb : layer_bytes) {
            slots.push_back(llama_moe_stream_layer_share(share, nb, n_expert));
        }
        return slots;
    };
    auto plan_bytes = [](const std::vector<uint32_t> & slots, const std::vector<uint64_t> & layer_bytes) {
        uint64_t total = 0;
        for (size_t i = 0; i < slots.size(); i++) {
            total += (uint64_t) slots[i]*layer_bytes[i];
        }
        return total;
    };
    auto check_invariants = [&](uint64_t budget, const std::vector<uint64_t> & layer_bytes,
            uint32_t n_expert, const std::vector<uint32_t> & slots) {
        const uint64_t share = budget / layer_bytes.size();
        CHECK(slots.size() == layer_bytes.size());
        CHECK(plan_bytes(slots, layer_bytes) <= budget);
        for (size_t i = 0; i < slots.size(); i++) {
            CHECK(slots[i] <= n_expert);
            // 0 slots only when the share cannot hold a single expert
            CHECK((slots[i] == 0) == (share < layer_bytes[i]));
            // a partial layer is filled up to the last expert that fits under its share
            if (slots[i] < n_expert) {
                CHECK((uint64_t) (slots[i] + 1)*layer_bytes[i] > share);
            }
        }
    };

    // 112 GiB over 40 heterogeneous layers: the share covers layers 0-19 completely (384 slots,
    // previously skipped) and gives 304/316/293 elsewhere; the plan is about 109.24 GiB, not the
    // 55.85 GiB left by the old full-layer skip
    {
        const uint64_t budget   = 112*GiB;
        const uint32_t n_expert = 384;
        const std::vector<uint64_t> layer_bytes = deepseek_layers();
        std::vector<uint32_t> expect;
        const uint32_t group_slots[] = { 384, 384, 304, 316, 293 };
        const int      group_counts[] = { 5, 15, 10, 8, 2 };
        for (int g = 0; g < 5; g++) {
            expect.insert(expect.end(), group_counts[g], group_slots[g]);
        }
        const std::vector<uint32_t> slots = plan(budget, layer_bytes, n_expert);
        CHECK(slots == expect);
        check_invariants(budget, layer_bytes, n_expert, slots);
        const uint64_t total = plan_bytes(slots, layer_bytes);
        CHECK(total <= budget);
        CHECK(total > (uint64_t) (109.0*GiB));
        CHECK(total < (uint64_t) (109.6*GiB));
        printf("hot plan 112G: %.2f GiB over %zu layers: %s\n", (double) total / (double) GiB,
                slots.size(), n_failed == failures_before ? "OK" : "FAILED");
    }

    // lower budgets: all 40 layers keep at least one slot, the smallest expert layer sets the max
    {
        const std::vector<uint64_t> layer_bytes = deepseek_layers();
        const uint32_t n_expert  = 384;
        const uint64_t budgets[] = { 96*GiB, 64*GiB };
        const uint32_t expect_max[] = { 372, 248 };
        for (int b = 0; b < 2; b++) {
            const std::vector<uint32_t> slots = plan(budgets[b], layer_bytes, n_expert);
            uint32_t n_slots_max = 0;
            uint32_t n_layers    = 0;
            for (const uint32_t s : slots) {
                n_slots_max = std::max(n_slots_max, s);
                n_layers   += s > 0;
            }
            CHECK(slots.size() == 40);
            CHECK(n_layers == 40);
            CHECK(n_slots_max == expect_max[b]);
            check_invariants(budgets[b], layer_bytes, n_expert, slots);
            printf("hot plan %uG: max %u slots, %u/40 layers: %s\n", (unsigned) (budgets[b]/GiB),
                    n_slots_max, n_layers, n_failed == failures_before ? "OK" : "FAILED");
        }
    }

    // a budget larger than the whole expert set: every layer is a full 1:1 cache, nothing throws
    {
        const uint64_t budget   = 200*GiB;
        const uint32_t n_expert = 384;
        const std::vector<uint64_t> layer_bytes = deepseek_layers();
        const std::vector<uint32_t> slots = plan(budget, layer_bytes, n_expert);
        CHECK(slots == std::vector<uint32_t>(40, 384));
        check_invariants(budget, layer_bytes, n_expert, slots);
    }

    // a share below one expert yields 0 slots for that layer (documented skip), never a partial slab
    CHECK(plan(5*MiB, std::vector<uint64_t>{ 10*MiB }, 384) == std::vector<uint32_t>{ 0 });
    CHECK(plan(10*MiB, std::vector<uint64_t>{ 10*MiB }, 384) == std::vector<uint32_t>{ 1 });

    // full-layer boundary: a share of exactly n_expert experts keeps every expert, one byte less
    // drops the last slot
    {
        const uint64_t nb = 10*MiB;
        const uint32_t n_expert = 8;
        CHECK(llama_moe_stream_layer_share((uint64_t) n_expert*nb, nb, n_expert) == n_expert);
        CHECK(llama_moe_stream_layer_share((uint64_t) n_expert*nb - 1, nb, n_expert) == n_expert - 1);
    }

    // a budget exactly equal to the full expert set: every layer is full and the whole budget is
    // used, without the old skip losing any layer
    {
        const uint64_t nb = 10*MiB;
        const uint32_t n_expert = 8;
        const std::vector<uint64_t> layer_bytes(3, nb);
        const uint64_t budget = (uint64_t) layer_bytes.size()*n_expert*nb;
        const std::vector<uint32_t> slots = plan(budget, layer_bytes, n_expert);
        CHECK(slots == std::vector<uint32_t>(layer_bytes.size(), n_expert));
        CHECK(plan_bytes(slots, layer_bytes) == budget);
    }

    // fuzz: random layer counts, expert sizes and budgets; the plan never overcommits the budget
    {
        std::mt19937 rng(20261129);
        for (int it = 0; it < 500; it++) {
            const uint32_t n_layers = 1 + rng() % 48;
            const uint32_t n_expert = 8 + rng() % 505;
            std::vector<uint64_t> layer_bytes(n_layers);
            uint64_t sum_full = 0;
            for (auto & nb : layer_bytes) {
                nb = (1 + rng() % 12)*MiB + rng() % MiB;
                sum_full += nb*n_expert;
            }
            const double ratio  = 0.2 + (rng() % 1000)/1000.0;
            const uint64_t budget = 1 + (uint64_t) ((double) sum_full*ratio);
            check_invariants(budget, layer_bytes, n_expert, plan(budget, layer_bytes, n_expert));
        }
        printf("hot plan fuzz: %s\n", n_failed == failures_before ? "OK" : "FAILED");
    }
}

int main() {
    // deterministic routing: each token takes n_used consecutive experts, wrapping around
    {
        const int64_t  n_tok = 30;
        const uint32_t n_used = 8, n_expert = 64;
        std::vector<int32_t> ids(n_tok*n_used);
        for (int64_t t = 0; t < n_tok; t++) {
            for (uint32_t k = 0; k < n_used; k++) {
                ids[t*n_used + k] = (int32_t) ((t*n_used + k) % n_expert);
            }
        }
        check_case("balanced", ids, n_tok, n_used, n_expert, 8, true);
        check_case("balanced, wide wave", ids, n_tok, n_used, n_expert, 32, true);
    }

    // shuffled routing, seed fixed: the grouping covers every pair once whatever the order
    {
        std::mt19937 rng(1234);
        const int64_t  n_tok = 24;
        const uint32_t n_used = 8, n_expert = 64;
        std::vector<int32_t> ids(n_tok*n_used);
        for (int64_t t = 0; t < n_tok; t++) {
            std::vector<int32_t> e(n_expert);
            for (uint32_t i = 0; i < n_expert; i++) {
                e[i] = (int32_t) i;
            }
            std::shuffle(e.begin(), e.end(), rng);
            for (uint32_t k = 0; k < n_used; k++) {
                ids[t*n_used + k] = e[k];
            }
        }
        check_case("shuffled", ids, n_tok, n_used, n_expert, 16, false);
    }

    // the decode shape: one token in a 2*n_expert_used cache keeps its routes in one wave
    {
        std::vector<int32_t> ids = { 5, 9, 2, 40, 17, 63, 0, 31 };
        check_case("one token", ids, 1, 8, 64, 8, true);
    }

    // more experts than a single byte can address: the wave index and the untouched marker no
    // longer collide (512 experts, 8 per wave -> 64 waves)
    {
        const int64_t  n_tok = 64;
        const uint32_t n_used = 8, n_expert = 512;
        std::vector<int32_t> ids(n_tok*n_used);
        for (int64_t t = 0; t < n_tok; t++) {
            for (uint32_t k = 0; k < n_used; k++) {
                ids[t*n_used + k] = (int32_t) ((t*n_used + k) % n_expert);
            }
        }
        check_case("512 experts", ids, n_tok, n_used, n_expert, 8, true);
    }

    check_budget();
    check_hot_plan();

    if (n_failed != 0) {
        printf("test-moe-stream-waves: %d check(s) failed\n", n_failed);
        return 1;
    }

    printf("test-moe-stream-waves: all checks passed\n");
    return 0;
}
