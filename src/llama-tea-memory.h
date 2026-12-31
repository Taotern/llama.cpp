#pragma once

#include "llama-hparams.h"
#include "llama-kv-cells.h"

#include <cstdint>
#include <vector>

//
// Taotern Engram Attention (TEA) — Strictly O(1) Set-Associative Envelope KV Memory
//
// Implements the core TEA algorithms in portable C++17 for llama.cpp (CPU, CUDA, Metal, Vulkan):
//   1. Three-tier strictly O(1) memory hierarchy:
//        Tier 1: Pinned BF16/F16/Q4 Attention Sinks (pos < n_sink)
//        Tier 2: Exact Deduplicated Local Window (pos > max_pos - w_local)
//        Tier 3: Elastic Set-Associative Bank (C = num_buckets * way_size)
//   2. Decoupled Admission with Virtual Diversity Floor (b_res * w_res) + Strict Global Dominance:
//        Guarantees Top_{C - b_res*w_res}(S_t) <= M_t alongside per-region anti-monopolization.
//   3. Unified Balanced PCA-Tree Indexing (O(C log B), deterministic 2-step power iteration):
//        Packs all Tier-3 survivors into B exact-size W-way micro-buckets (100% occupancy).
//   4. L2 Ellipsoidal Quantile Routing:
//        s_ellip(q, b) = <q, mu_b> + lambda * sqrt(<q^2, var_b>), eliminating Theta(sqrt(D)) L_inf inflation.
//   5. Periodic Online PCA-Tree Re-packing every repack_interval decode tokens (O(1) amortized).
//   6. Embedded GGUF TEA-Natural Salience Head evaluation (2-layer RMSNorm -> FC1+SiLU -> FC2).
//

struct llama_tea_config {
    bool     enabled          = false;
    uint32_t num_buckets      = 512;   // B (power of 2)
    uint32_t way_size         = 16;    // W (slots per micro-bucket; C = B * W = 8192)
    uint32_t n_probes         = 64;    // Top-P buckets routed per query
    uint32_t w_local          = 2048;  // Tier-2 exact local window
    uint32_t n_sink           = 8;     // Tier-1 pinned attention sinks
    uint32_t b_res            = 64;    // Coarse semantic regions for Virtual Diversity Floor
    uint32_t w_res            = 16;    // Protected slots per coarse region
    uint32_t repack_interval  = 1024;  // Online PCA-Tree re-pack interval
    uint32_t nope_start       = 64;    // Start of position-invariant subspace (0 for 100% RoPE)
    float    ellipsoid_lambda = 1.5f;  // Quantile multiplier lambda

    uint32_t capacity() const { return num_buckets * way_size; }

    // Strictly O(1) physical KV cell budget independent of logical context length (up to 1M+)
    uint32_t physical_kv_size(uint32_t n_batch_margin = 2048) const {
        const uint32_t raw = n_sink + w_local + capacity() + n_batch_margin;
        return (raw + 255u) & ~255u;
    }
};

// Resolve effective TEA config from GGUF hparams + optional environment variable overrides:
//   LLAMA_TEA_ENABLED=0|1
//   LLAMA_TEA_CAPACITY=<C>
//   LLAMA_TEA_W_LOCAL=<W_local>
//   LLAMA_TEA_N_PROBES=<P>
//   LLAMA_TEA_N_SINK=<N_sink>
//   LLAMA_TEA_REPACK_INTERVAL=<R>
llama_tea_config llama_tea_resolve_config(const llama_hparams & hparams);

// Per-bucket L2 Ellipsoidal Quantile Envelope statistics over routing dimension D_r
struct llama_tea_bucket_envelope {
    std::vector<uint32_t> cell_ids; // physical KV cell indices in this bucket (up to W)
    std::vector<float>    mean;     // mu_b  [D_r]
    std::vector<float>    var;      // var_b [D_r]
};

// Candidate entry for Decoupled Admission & Balanced PCA-Tree
struct llama_tea_candidate {
    uint32_t cell_id = 0;
    int32_t  pos     = 0;
    float    salience = 0.0f;
    uint32_t region   = 0; // coarse semantic region r in [0, b_res)
};

// Standalone algorithmic primitives (also directly unit-tested in tests/test-tea-memory.cpp)

// 1. Decoupled Admission with Virtual Diversity Floor + Strict Global Dominance
//    Returns indices into `candidates` of the `keep_budget` survivors.
std::vector<size_t> llama_tea_decoupled_admit(
        const std::vector<llama_tea_candidate> & candidates,
        uint32_t keep_budget,
        uint32_t b_res,
        uint32_t w_res);

// 2. Unified Balanced PCA-Tree: partitions N vectors of dim D_r into B equal-size buckets
//    via log2(B) levels of deterministic 2-step power-iteration principal-axis bisection.
//    Returns permutation of [0..N-1] grouped contiguously into B buckets.
std::vector<size_t> llama_tea_balanced_pca_tree(
        const float * keys, // [N, D_r] row-major
        size_t        n_items,
        size_t        dim,
        uint32_t      num_buckets);

// 3. Compute per-bucket L2 Ellipsoidal Envelopes (mean, variance)
std::vector<llama_tea_bucket_envelope> llama_tea_build_ellipsoids(
        const float *                 keys, // [N, D_r]
        const std::vector<uint32_t> & cell_ids,
        const std::vector<size_t>   & perm,
        size_t                        dim,
        uint32_t                      num_buckets);

// 4. L2 Ellipsoidal Quantile Routing: select Top-P bucket indices for query q [D_r]
std::vector<uint32_t> llama_tea_route_ellipsoid(
        const float *                                  q, // [D_r]
        const std::vector<llama_tea_bucket_envelope> & envelopes,
        size_t                                         dim,
        uint32_t                                       n_probes,
        float                                          lambda);

// 5. Evaluate embedded TEA-Natural Salience Head (RMSNorm -> FC1 + SiLU -> FC2 -> max_head)
float llama_tea_eval_natural_salience(
        const float * h,       // [hidden_dim]
        const float * norm_w,  // [hidden_dim]
        const float * fc1_w,   // [mlp_dim, hidden_dim] row-major
        const float * fc1_b,   // [mlp_dim]
        const float * fc2_w,   // [n_kv_heads, mlp_dim] row-major
        const float * fc2_b,   // [n_kv_heads]
        size_t        hidden_dim,
        size_t        mlp_dim,
        size_t        n_kv_heads,
        float         rms_eps = 1e-6f);

// Per-stream O(1) TEA eviction & PCA-Tree envelope manager attached to llama_kv_cache
class llama_tea_manager {
public:
    explicit llama_tea_manager(const llama_tea_config & cfg, uint32_t kv_size, uint32_t n_stream);

    bool enabled() const { return cfg.enabled; }
    const llama_tea_config & config() const { return cfg; }

    // Record token salience & lightweight routing fingerprint when a cell is written
    void record_cell(uint32_t stream_id, uint32_t cell_id, int32_t pos, llama_token tok, float salience_override = -1.0f);

    // Clear metadata on cell removal / cache clear
    void clear_stream(uint32_t stream_id);
    void clear_cell(uint32_t stream_id, uint32_t cell_id);

    // Ensure at least `needed_free` empty cells exist in `cells` by running TEA
    // Decoupled Admission (protecting Tier-1 Sinks & Tier-2 Local Window) +
    // periodic Balanced PCA-Tree re-packing. Returns number of evicted cells.
    uint32_t evict_if_needed(
            uint32_t         stream_id,
            llama_kv_cells & cells,
            uint32_t &       head,
            uint32_t         needed_free,
            llama_pos        incoming_max_pos);

    uint64_t total_evictions() const { return n_evictions; }
    uint64_t total_repacks()   const { return n_repacks; }

private:
    static constexpr size_t FINGERPRINT_DIM = 16;

    struct stream_state {
        std::vector<float>    salience;     // [kv_size]
        std::vector<uint32_t> region;       // [kv_size]
        std::vector<float>    fingerprints; // [kv_size * FINGERPRINT_DIM]
        std::vector<llama_tea_bucket_envelope> envelopes;
        std::vector<uint16_t> freq_sketch; // [65536] O(1) streaming token-novelty sketch
        uint32_t              tokens_since_repack = 0;
        float                 prev_salience       = 0.0f;
    };

    llama_tea_config          cfg;
    uint32_t                  kv_size  = 0;
    std::vector<stream_state> streams;
    uint64_t                  n_evictions = 0;
    uint64_t                  n_repacks   = 0;
};
