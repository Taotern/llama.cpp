#include "llama-tea-memory.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

static void test_decoupled_admission_anti_monopolization() {
    // 350 high-salience Domain-A tokens (regions 0..3) + 16 subtle Domain-B facts (regions 4..19)
    std::vector<llama_tea_candidate> cands;
    for (uint32_t i = 0; i < 350; ++i) {
        cands.push_back({ i, (int32_t) i, 10.0f + 0.01f * i, i % 4 });
    }
    for (uint32_t j = 0; j < 16; ++j) {
        cands.push_back({ 350 + j, (int32_t) (350 + j), 0.5f + 0.01f * j, 4 + j });
    }

    // Flat global Top-128 would wipe out 100% of Domain-B!
    // TEA Decoupled Admission with b_res=32, w_res=2 protects all 16 Domain-B facts
    // while filling the remaining slots via strict global Top-K dominance.
    const auto surv = llama_tea_decoupled_admit(cands, /*keep_budget=*/128, /*b_res=*/32, /*w_res=*/2);
    assert(surv.size() == 128);

    std::set<size_t> kept(surv.begin(), surv.end());
    uint32_t domain_b_kept = 0;
    for (size_t j = 350; j < 366; ++j) {
        if (kept.count(j)) {
            domain_b_kept++;
        }
    }
    assert(domain_b_kept == 16); // 100% anti-monopolization preservation!
    // Verify top global Domain-A tokens are strictly preserved too
    assert(kept.count(349) == 1);
    assert(kept.count(348) == 1);
    std::printf("[PASS] test_decoupled_admission_anti_monopolization (Domain-B=%u/16)\n", domain_b_kept);
}

static void test_balanced_pca_tree_and_ellipsoid_routing() {
    constexpr size_t   N = 1024;
    constexpr size_t   D = 64;
    constexpr uint32_t B = 64; // 16 slots per bucket (exact 100% occupancy)

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Create 16 distinct semantic clusters + embed a sharp target needle in cluster 7
    std::vector<float> centers(16 * D);
    for (float & x : centers) x = dist(rng) * 3.0f;

    std::vector<float> keys(N * D);
    std::vector<uint32_t> cids(N);
    for (size_t i = 0; i < N; ++i) {
        cids[i] = (uint32_t) i;
        const size_t c = i % 16;
        for (size_t d = 0; d < D; ++d) {
            keys[i * D + d] = centers[c * D + d] + dist(rng) * 0.2f;
        }
    }

    const size_t needle_idx = 777;
    std::vector<float> needle_q(D);
    for (size_t d = 0; d < D; ++d) {
        needle_q[d] = keys[needle_idx * D + d];
    }

    const auto perm = llama_tea_balanced_pca_tree(keys.data(), N, D, B);
    assert(perm.size() == N);

    const auto envs = llama_tea_build_ellipsoids(keys.data(), cids, perm, D, B);
    assert(envs.size() == B);
    for (const auto & e : envs) {
        assert(e.cell_ids.size() == N / B); // 100% balanced slot occupancy!
    }

    // Route Top-8 buckets (12.5% of bank) via L2 Ellipsoidal Quantile Bound
    const auto top_b = llama_tea_route_ellipsoid(needle_q.data(), envs, D, /*n_probes=*/8, /*lambda=*/1.5f);
    assert(top_b.size() == 8);

    bool found_needle = false;
    for (uint32_t b : top_b) {
        for (uint32_t cid : envs[b].cell_ids) {
            if (cid == needle_idx) {
                found_needle = true;
            }
        }
    }
    assert(found_needle);
    std::printf("[PASS] test_balanced_pca_tree_and_ellipsoid_routing (B=%u, 100%% balanced, Top-8 recall=PASS)\n", B);
}

static void test_natural_salience_mlp() {
    constexpr size_t H = 8, M = 4, K = 2;
    std::vector<float> h(H, 1.0f);
    std::vector<float> nw(H, 1.0f);
    std::vector<float> w1(M * H, 0.25f), b1(M, 0.0f);
    std::vector<float> w2(K * M, 0.5f),  b2(K, 0.1f);
    const float s = llama_tea_eval_natural_salience(h.data(), nw.data(), w1.data(), b1.data(), w2.data(), b2.data(), H, M, K);
    assert(std::isfinite(s) && s > 0.0f);
    std::printf("[PASS] test_natural_salience_mlp (score=%.4f)\n", s);
}

static void test_o1_streaming_invariance_100k() {
    llama_tea_config cfg;
    cfg.enabled         = true;
    cfg.num_buckets     = 64;
    cfg.way_size        = 16; // C = 1024
    cfg.w_local         = 128;
    cfg.n_sink          = 8;
    cfg.b_res           = 16;
    cfg.w_res           = 4;
    cfg.repack_interval = 256;

    const uint32_t phys = cfg.physical_kv_size(256); // strictly O(1) = 1536 cells
    llama_kv_cells cells;
    cells.resize(phys);
    llama_tea_manager mgr(cfg, phys, 1);
    uint32_t head = 0;

    // Stream 100,000 tokens in chunks of 64 through strictly 1,536 physical cells
    for (int32_t pos = 0; pos < 100000; pos += 64) {
        mgr.evict_if_needed(0, cells, head, 64, pos + 63);
        uint32_t placed = 0;
        for (uint32_t i = 0; i < phys && placed < 64; ++i) {
            uint32_t idx = (head + i) % phys;
            if (cells.is_empty(idx)) {
                cells.pos_set(idx, pos + placed);
                cells.seq_add(idx, 0);
                mgr.record_cell(0, idx, pos + placed, (llama_token) (1000 + ((pos + placed) % 50000)));
                head = (idx + 1) % phys;
                placed++;
            }
        }
        assert(placed == 64);
        assert(cells.get_used() <= phys);
    }

    // Verify 100% of Tier-1 Sinks (pos 0..7) and Tier-2 Local Window (last 128) survived after 100K tokens!
    uint32_t sinks_alive = 0;
    uint32_t local_alive = 0;
    for (uint32_t i = 0; i < phys; ++i) {
        if (!cells.is_empty(i)) {
            const llama_pos p = cells.pos_get(i);
            if (p >= 0 && p < 8) sinks_alive++;
            if (p >= 100000 - 128) local_alive++;
        }
    }
    assert(sinks_alive == 8);
    assert(local_alive == 128);
    assert(mgr.total_evictions() > 98000);
    assert(mgr.total_repacks() > 0);
    std::printf("[PASS] test_o1_streaming_invariance_100k (phys=%u, sinks=%u/8, local=%u/128, evictions=%llu, repacks=%llu)\n",
            phys, sinks_alive, local_alive,
            (unsigned long long) mgr.total_evictions(),
            (unsigned long long) mgr.total_repacks());
}

int main() {
    test_decoupled_admission_anti_monopolization();
    test_balanced_pca_tree_and_ellipsoid_routing();
    test_natural_salience_mlp();
    test_o1_streaming_invariance_100k();
    std::printf("ALL TEA MEMORY TESTS PASSED!\n");
    return 0;
}
