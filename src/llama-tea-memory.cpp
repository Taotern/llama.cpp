#include "llama-tea-memory.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>

namespace {

static bool env_parse_bool(const char * name, bool fallback) {
    const char * val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return fallback;
    }
    return std::atoi(val) != 0;
}

static uint32_t env_parse_u32(const char * name, uint32_t fallback) {
    const char * val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return fallback;
    }
    const long v = std::atol(val);
    return v > 0 ? static_cast<uint32_t>(v) : fallback;
}

static uint32_t next_pow2_floor(uint32_t v) {
    uint32_t p = 1;
    while ((p << 1) <= v) {
        p <<= 1;
    }
    return p;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Deterministic lightweight semantic/lexical fingerprint & fallback salience score
// used when per-token GPU salience hooks are not active (training-free mode).
static void make_token_fingerprint(llama_token tok, int32_t pos, float * out_fp, size_t dim, uint32_t b_res, uint32_t & out_region, float & out_sal) {
    const uint64_t h0 = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x517cc1b727220a95ULL);
    float norm2 = 0.0f;
    uint32_t bits = 0;
    for (size_t d = 0; d < dim; ++d) {
        const uint64_t hd = splitmix64(h0 ^ (d * 0x9e3779b97f4a7c15ULL));
        const float v = static_cast<float>(static_cast<int32_t>(hd & 0xFFFF) - 32768) / 32768.0f;
        out_fp[d] = v;
        norm2 += v * v;
        if (d < 16 && v >= 0.0f) {
            bits |= (1u << d);
        }
    }
    const float inv_n = 1.0f / std::sqrt(std::max(norm2, 1e-8f));
    for (size_t d = 0; d < dim; ++d) {
        out_fp[d] *= inv_n;
    }
    out_region = b_res > 0 ? (bits % b_res) : 0;

    // Higher token IDs in BPE vocabs correlate strongly with rarer entities, identifiers,
    // and numeric literals; combine with subtle positional diversity tie-breaker.
    const float rarity = std::log1p(static_cast<float>(std::max<int32_t>(tok, 0))) / 12.5f;
    const float jitter = static_cast<float>((splitmix64(static_cast<uint64_t>(pos)) & 0xFF)) * 1e-4f;
    out_sal = rarity + jitter;
}

} // namespace

llama_tea_config llama_tea_resolve_config(const llama_hparams & hparams) {
    llama_tea_config cfg;
    cfg.enabled          = env_parse_bool("LLAMA_TEA_ENABLED", hparams.tea_enabled);
    cfg.num_buckets      = hparams.tea_num_buckets > 0 ? hparams.tea_num_buckets : 512;
    cfg.way_size         = hparams.tea_way_size    > 0 ? hparams.tea_way_size    : 16;
    cfg.n_probes         = env_parse_u32("LLAMA_TEA_N_PROBES", hparams.tea_n_probes > 0 ? hparams.tea_n_probes : 64);
    cfg.w_local          = env_parse_u32("LLAMA_TEA_W_LOCAL",  hparams.tea_w_local  > 0 ? hparams.tea_w_local  : 2048);
    cfg.n_sink           = env_parse_u32("LLAMA_TEA_N_SINK",   hparams.tea_n_sink   > 0 ? hparams.tea_n_sink   : 8);
    cfg.b_res            = hparams.tea_b_res       > 0 ? hparams.tea_b_res       : 64;
    cfg.w_res            = hparams.tea_w_res       > 0 ? hparams.tea_w_res       : 16;
    cfg.repack_interval  = env_parse_u32("LLAMA_TEA_REPACK_INTERVAL", hparams.tea_repack_interval > 0 ? hparams.tea_repack_interval : 1024);
    cfg.nope_start       = hparams.tea_nope_start;
    cfg.ellipsoid_lambda = hparams.tea_ellipsoid_lambda > 0.0f ? hparams.tea_ellipsoid_lambda : 1.5f;

    const uint32_t env_cap = env_parse_u32("LLAMA_TEA_CAPACITY", 0);
    if (env_cap > 0) {
        const uint32_t B = next_pow2_floor(std::max<uint32_t>(16u, env_cap / cfg.way_size));
        cfg.num_buckets = B;
    }
    if (cfg.n_probes > cfg.num_buckets) {
        cfg.n_probes = cfg.num_buckets;
    }
    if (cfg.b_res * cfg.w_res > cfg.capacity() / 2) {
        cfg.w_res = std::max<uint32_t>(1u, (cfg.capacity() / 2) / std::max<uint32_t>(1u, cfg.b_res));
    }
    return cfg;
}

std::vector<size_t> llama_tea_decoupled_admit(
        const std::vector<llama_tea_candidate> & candidates,
        uint32_t keep_budget,
        uint32_t b_res,
        uint32_t w_res) {
    const size_t n = candidates.size();
    if (n <= keep_budget) {
        std::vector<size_t> all(n);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }

    std::vector<uint8_t> selected(n, 0);
    std::vector<size_t>  survivors;
    survivors.reserve(keep_budget);

    // Stage 1: Virtual Diversity Floor (protect Top-w_res per coarse semantic region)
    const uint32_t max_floor = std::min<uint32_t>(keep_budget / 2, b_res * w_res);
    if (b_res > 0 && w_res > 0 && max_floor > 0) {
        std::vector<std::vector<size_t>> by_region(b_res);
        for (size_t i = 0; i < n; ++i) {
            by_region[candidates[i].region % b_res].push_back(i);
        }
        for (uint32_t r = 0; r < b_res && survivors.size() < keep_budget; ++r) {
            auto & grp = by_region[r];
            if (grp.empty()) {
                continue;
            }
            const size_t k = std::min<size_t>(grp.size(), w_res);
            std::partial_sort(grp.begin(), grp.begin() + k, grp.end(), [&](size_t a, size_t b) {
                return candidates[a].salience > candidates[b].salience;
            });
            for (size_t j = 0; j < k && survivors.size() < keep_budget; ++j) {
                selected[grp[j]] = 1;
                survivors.push_back(grp[j]);
            }
        }
    }

    // Stage 2: Elastic Global Pool (Strict Global Top-K Dominance over remaining slots)
    const size_t need_flex = keep_budget - survivors.size();
    if (need_flex > 0) {
        std::vector<size_t> rest;
        rest.reserve(n - survivors.size());
        for (size_t i = 0; i < n; ++i) {
            if (!selected[i]) {
                rest.push_back(i);
            }
        }
        const size_t k = std::min<size_t>(need_flex, rest.size());
        std::nth_element(rest.begin(), rest.begin() + k, rest.end(), [&](size_t a, size_t b) {
            return candidates[a].salience > candidates[b].salience;
        });
        for (size_t j = 0; j < k; ++j) {
            survivors.push_back(rest[j]);
        }
    }

    return survivors;
}

std::vector<size_t> llama_tea_balanced_pca_tree(
        const float * keys,
        size_t        n_items,
        size_t        dim,
        uint32_t      num_buckets) {
    std::vector<size_t> perm(n_items);
    std::iota(perm.begin(), perm.end(), 0);
    if (n_items <= 1 || dim == 0 || num_buckets <= 1) {
        return perm;
    }

    const uint32_t B = next_pow2_floor(num_buckets);
    uint32_t depth = 0;
    while ((1u << depth) < B) {
        depth++;
    }

    std::vector<float> mean(dim);
    std::vector<float> v(dim);
    std::vector<float> v_next(dim);
    std::vector<float> proj(n_items);

    struct span {
        size_t lo;
        size_t hi;
    };
    std::vector<span> cur_spans = { { 0, n_items } };
    std::vector<span> next_spans;

    for (uint32_t d = 0; d < depth; ++d) {
        next_spans.clear();
        next_spans.reserve(cur_spans.size() * 2);

        for (const auto & sp : cur_spans) {
            const size_t count = sp.hi - sp.lo;
            if (count <= 1) {
                next_spans.push_back(sp);
                continue;
            }

            // 1. Group mean
            std::fill(mean.begin(), mean.end(), 0.0f);
            for (size_t i = sp.lo; i < sp.hi; ++i) {
                const float * row = keys + perm[i] * dim;
                for (size_t j = 0; j < dim; ++j) {
                    mean[j] += row[j];
                }
            }
            const float inv_c = 1.0f / static_cast<float>(count);
            for (size_t j = 0; j < dim; ++j) {
                mean[j] *= inv_c;
            }

            // 2. Deterministic initialization: max-norm centered row (zero RNG variance)
            size_t best_idx = sp.lo;
            float  best_n2  = -1.0f;
            for (size_t i = sp.lo; i < sp.hi; ++i) {
                const float * row = keys + perm[i] * dim;
                float n2 = 0.0f;
                for (size_t j = 0; j < dim; ++j) {
                    const float c = row[j] - mean[j];
                    n2 += c * c;
                }
                if (n2 > best_n2) {
                    best_n2  = n2;
                    best_idx = i;
                }
            }

            const float * init_row = keys + perm[best_idx] * dim;
            float inv_v = 1.0f / std::sqrt(std::max(best_n2, 1e-12f));
            for (size_t j = 0; j < dim; ++j) {
                v[j] = (init_row[j] - mean[j]) * inv_v;
            }

            // 3. Two power iterations: v <- norm(X^T (X v))
            for (int iter = 0; iter < 2; ++iter) {
                std::fill(v_next.begin(), v_next.end(), 0.0f);
                for (size_t i = sp.lo; i < sp.hi; ++i) {
                    const float * row = keys + perm[i] * dim;
                    float dot = 0.0f;
                    for (size_t j = 0; j < dim; ++j) {
                        dot += (row[j] - mean[j]) * v[j];
                    }
                    proj[i] = dot;
                    for (size_t j = 0; j < dim; ++j) {
                        v_next[j] += (row[j] - mean[j]) * dot;
                    }
                }
                float n2 = 0.0f;
                for (size_t j = 0; j < dim; ++j) {
                    n2 += v_next[j] * v_next[j];
                }
                const float inv_n = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                for (size_t j = 0; j < dim; ++j) {
                    v[j] = v_next[j] * inv_n;
                }
            }

            // 4. Final projection & exact balanced median bisection
            for (size_t i = sp.lo; i < sp.hi; ++i) {
                const float * row = keys + perm[i] * dim;
                float dot = 0.0f;
                for (size_t j = 0; j < dim; ++j) {
                    dot += (row[j] - mean[j]) * v[j];
                }
                proj[perm[i]] = dot;
            }
            const size_t mid = sp.lo + count / 2;
            std::nth_element(perm.begin() + sp.lo, perm.begin() + mid, perm.begin() + sp.hi, [&](size_t a, size_t b) {
                return proj[a] < proj[b];
            });

            next_spans.push_back({ sp.lo, mid });
            next_spans.push_back({ mid, sp.hi });
        }
        cur_spans.swap(next_spans);
    }

    return perm;
}

std::vector<llama_tea_bucket_envelope> llama_tea_build_ellipsoids(
        const float *                 keys,
        const std::vector<uint32_t> & cell_ids,
        const std::vector<size_t>   & perm,
        size_t                        dim,
        uint32_t                      num_buckets) {
    const uint32_t B = std::max<uint32_t>(1u, num_buckets);
    std::vector<llama_tea_bucket_envelope> envs(B);
    const size_t n = perm.size();
    if (n == 0 || dim == 0) {
        return envs;
    }

    for (uint32_t b = 0; b < B; ++b) {
        const size_t lo = (n * b) / B;
        const size_t hi = (n * (b + 1)) / B;
        auto & env = envs[b];
        env.mean.assign(dim, 0.0f);
        env.var.assign(dim, 0.0f);
        if (hi <= lo) {
            continue;
        }
        env.cell_ids.reserve(hi - lo);
        const float inv_c = 1.0f / static_cast<float>(hi - lo);

        for (size_t i = lo; i < hi; ++i) {
            const size_t idx = perm[i];
            env.cell_ids.push_back(cell_ids[idx]);
            const float * row = keys + idx * dim;
            for (size_t j = 0; j < dim; ++j) {
                env.mean[j] += row[j];
            }
        }
        for (size_t j = 0; j < dim; ++j) {
            env.mean[j] *= inv_c;
        }
        for (size_t i = lo; i < hi; ++i) {
            const float * row = keys + perm[i] * dim;
            for (size_t j = 0; j < dim; ++j) {
                const float diff = row[j] - env.mean[j];
                env.var[j] += diff * diff;
            }
        }
        for (size_t j = 0; j < dim; ++j) {
            env.var[j] *= inv_c;
        }
    }
    return envs;
}

std::vector<uint32_t> llama_tea_route_ellipsoid(
        const float *                                  q,
        const std::vector<llama_tea_bucket_envelope> & envelopes,
        size_t                                         dim,
        uint32_t                                       n_probes,
        float                                          lambda) {
    const size_t B = envelopes.size();
    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(B);

    for (size_t b = 0; b < B; ++b) {
        const auto & env = envelopes[b];
        if (env.cell_ids.empty()) {
            continue;
        }
        float dot_mu = 0.0f;
        float dot_v  = 0.0f;
        for (size_t j = 0; j < dim; ++j) {
            const float qj = q[j];
            dot_mu += qj * env.mean[j];
            dot_v  += (qj * qj) * env.var[j];
        }
        const float s = dot_mu + lambda * std::sqrt(std::max(dot_v, 1e-8f));
        scored.emplace_back(s, static_cast<uint32_t>(b));
    }

    const size_t k = std::min<size_t>(n_probes, scored.size());
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });

    std::vector<uint32_t> top_b(k);
    for (size_t i = 0; i < k; ++i) {
        top_b[i] = scored[i].second;
    }
    return top_b;
}

float llama_tea_eval_natural_salience(
        const float * h,
        const float * norm_w,
        const float * fc1_w,
        const float * fc1_b,
        const float * fc2_w,
        const float * fc2_b,
        size_t        hidden_dim,
        size_t        mlp_dim,
        size_t        n_kv_heads,
        float         rms_eps) {
    float ms = 0.0f;
    for (size_t i = 0; i < hidden_dim; ++i) {
        ms += h[i] * h[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ms / static_cast<float>(hidden_dim) + rms_eps);

    std::vector<float> mid(mlp_dim);
    for (size_t m = 0; m < mlp_dim; ++m) {
        const float * wrow = fc1_w + m * hidden_dim;
        float acc = fc1_b ? fc1_b[m] : 0.0f;
        for (size_t i = 0; i < hidden_dim; ++i) {
            acc += (h[i] * inv_rms * norm_w[i]) * wrow[i];
        }
        // SiLU activation
        mid[m] = acc / (1.0f + std::exp(-acc));
    }

    float max_score = -1e30f;
    for (size_t kh = 0; kh < n_kv_heads; ++kh) {
        const float * wrow = fc2_w + kh * mlp_dim;
        float acc = fc2_b ? fc2_b[kh] : 0.0f;
        for (size_t m = 0; m < mlp_dim; ++m) {
            acc += mid[m] * wrow[m];
        }
        if (acc > max_score) {
            max_score = acc;
        }
    }
    return max_score;
}

llama_tea_manager::llama_tea_manager(const llama_tea_config & cfg, uint32_t kv_size, uint32_t n_stream)
    : cfg(cfg), kv_size(kv_size), streams(n_stream) {
    for (auto & st : streams) {
        st.salience.assign(kv_size, 0.0f);
        st.region.assign(kv_size, 0u);
        st.fingerprints.assign(static_cast<size_t>(kv_size) * FINGERPRINT_DIM, 0.0f);
        st.freq_sketch.assign(65536u, 0u);
    }
}

void llama_tea_manager::record_cell(uint32_t stream_id, uint32_t cell_id, int32_t pos, llama_token tok, float salience_override) {
    if (!cfg.enabled || stream_id >= streams.size() || cell_id >= kv_size) {
        return;
    }
    auto & st = streams[stream_id];
    float auto_sal = 0.0f;
    uint32_t r = 0;
    make_token_fingerprint(tok, pos, st.fingerprints.data() + static_cast<size_t>(cell_id) * FINGERPRINT_DIM, FINGERPRINT_DIM, cfg.b_res, r, auto_sal);
    st.region[cell_id]   = r;
    float final_sal = salience_override >= 0.0f ? salience_override : auto_sal;
    // Streaming O(1) token-novelty weighting + entity salience continuity:
    // unique entities/numbers outrank repetitive background tokens and keep multi-token
    // numeric literals intact across eviction.
    if (salience_override < 0.0f) {
        const uint32_t bucket = static_cast<uint32_t>(tok) & 65535u;
        const uint16_t cnt = st.freq_sketch[bucket];
        if (cnt < 65535u) {
            st.freq_sketch[bucket] = cnt + 1;
        }
        const float novelty = 1.0f / std::log2(2.0f + static_cast<float>(cnt));
        final_sal = std::max(final_sal * novelty, st.prev_salience * 0.92f);
    }
    st.prev_salience     = final_sal;
    st.salience[cell_id] = final_sal;
    st.tokens_since_repack++;
}

void llama_tea_manager::clear_stream(uint32_t stream_id) {
    if (stream_id >= streams.size()) {
        return;
    }
    auto & st = streams[stream_id];
    std::fill(st.salience.begin(), st.salience.end(), 0.0f);
    std::fill(st.region.begin(), st.region.end(), 0u);
    st.envelopes.clear();
    std::fill(st.freq_sketch.begin(), st.freq_sketch.end(), 0u);
    st.tokens_since_repack = 0;
    st.prev_salience = 0.0f;
}

void llama_tea_manager::clear_cell(uint32_t stream_id, uint32_t cell_id) {
    if (stream_id >= streams.size() || cell_id >= kv_size) {
        return;
    }
    streams[stream_id].salience[cell_id] = 0.0f;
    streams[stream_id].region[cell_id]   = 0u;
}

uint32_t llama_tea_manager::evict_if_needed(
        uint32_t         stream_id,
        llama_kv_cells & cells,
        uint32_t &       head,
        uint32_t         needed_free,
        llama_pos        incoming_max_pos) {
    if (!cfg.enabled || stream_id >= streams.size()) {
        return 0;
    }

    const uint32_t n_size = cells.size();
    const uint32_t n_used = cells.get_used();
    const uint32_t n_free = n_size > n_used ? (n_size - n_used) : 0;

    if (n_free >= needed_free) {
        return 0;
    }

    // Evict a clean chunk (at least needed_free, or cfg.repack_interval for amortized O(1))
    const uint32_t min_to_evict = needed_free - n_free;
    const uint32_t target_evict = std::max<uint32_t>(min_to_evict, std::min<uint32_t>(cfg.repack_interval / 2, n_size / 8));

    auto & st = streams[stream_id];

    // Determine current max pos across cells in this stream
    llama_pos max_pos = incoming_max_pos;
    for (uint32_t i = 0; i < n_size; ++i) {
        if (!cells.is_empty(i)) {
            max_pos = std::max(max_pos, cells.pos_get(i));
        }
    }
    const llama_pos local_floor = max_pos > static_cast<llama_pos>(cfg.w_local)
        ? (max_pos - static_cast<llama_pos>(cfg.w_local))
        : static_cast<llama_pos>(cfg.n_sink);

    // Partition occupied cells into:
    //   Tier 1 (Sinks: pos < n_sink) -> Protected
    //   Tier 2 (Local Window: pos > local_floor) -> Protected
    //   Tier 3 (Historical Bank) -> Eligible for TEA Decoupled Admission
    std::vector<llama_tea_candidate> tier3;
    tier3.reserve(n_used);

    for (uint32_t i = 0; i < n_size; ++i) {
        if (cells.is_empty(i)) {
            continue;
        }
        const llama_pos p = cells.pos_get(i);
        if (p < static_cast<llama_pos>(cfg.n_sink) || p > local_floor) {
            continue; // Protected Tier 1 / Tier 2
        }
        tier3.push_back({ i, p, st.salience[i], st.region[i] });
    }

    if (tier3.empty()) {
        // Fallback if window exceeds physical size: evict oldest non-sink cells
        for (uint32_t i = 0; i < n_size; ++i) {
            if (!cells.is_empty(i) && cells.pos_get(i) >= static_cast<llama_pos>(cfg.n_sink)) {
                tier3.push_back({ i, cells.pos_get(i), st.salience[i], st.region[i] });
            }
        }
    }

    const uint32_t evict_count = std::min<uint32_t>(target_evict, static_cast<uint32_t>(tier3.size()));
    if (evict_count == 0) {
        return 0;
    }
    const uint32_t keep_budget = static_cast<uint32_t>(tier3.size()) - evict_count;

    // Decoupled Admission: Virtual Diversity Floor + Strict Global Dominance
    const auto keep_indices = llama_tea_decoupled_admit(tier3, keep_budget, cfg.b_res, cfg.w_res);

    std::vector<uint8_t> keep_mask(tier3.size(), 0);
    for (size_t idx : keep_indices) {
        keep_mask[idx] = 1;
    }

    uint32_t evicted   = 0;
    uint32_t first_freed = n_size;
    for (size_t i = 0; i < tier3.size(); ++i) {
        if (!keep_mask[i]) {
            const uint32_t cid = tier3[i].cell_id;
            cells.rm(cid);
            st.salience[cid] = 0.0f;
            if (cid < first_freed) {
                first_freed = cid;
            }
            evicted++;
        }
    }

    if (first_freed < head) {
        head = first_freed;
    }

    // Periodic Unified Balanced PCA-Tree Re-packing + L2 Ellipsoidal Envelope Refresh
    if (st.tokens_since_repack >= cfg.repack_interval && !keep_indices.empty()) {
        std::vector<float>    surv_keys;
        std::vector<uint32_t> surv_cids;
        surv_keys.reserve(keep_indices.size() * FINGERPRINT_DIM);
        surv_cids.reserve(keep_indices.size());
        for (size_t idx : keep_indices) {
            const uint32_t cid = tier3[idx].cell_id;
            surv_cids.push_back(cid);
            const float * fp = st.fingerprints.data() + static_cast<size_t>(cid) * FINGERPRINT_DIM;
            surv_keys.insert(surv_keys.end(), fp, fp + FINGERPRINT_DIM);
        }
        const uint32_t n_buckets = std::min<uint32_t>(cfg.num_buckets, next_pow2_floor(static_cast<uint32_t>(surv_cids.size())));
        const auto perm = llama_tea_balanced_pca_tree(surv_keys.data(), surv_cids.size(), FINGERPRINT_DIM, n_buckets);
        st.envelopes = llama_tea_build_ellipsoids(surv_keys.data(), surv_cids, perm, FINGERPRINT_DIM, n_buckets);
        st.tokens_since_repack = 0;
        n_repacks++;
    }

    n_evictions += evicted;
    LLAMA_LOG_DEBUG("%s: TEA O(1) evicted %u Tier-3 cells (used=%u/%u, kept=%u, repacks=%llu)\n",
            __func__, evicted, cells.get_used(), n_size, keep_budget, (unsigned long long) n_repacks);
    return evicted;
}
