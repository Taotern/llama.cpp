# Taotern/llama.cpp — Native Taotern Engram Attention (TEA) $O(1)$ Million-Token KV Backend

This fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) adds native support for **Taotern Engram Attention (TEA)** and **`Taollite-T1`** GGUF models (`Taotern/Taollite-T1-GGUF`), enabling **1,048,576-token context horizons with strictly $O(1)$ KV memory** across CUDA, Metal, Vulkan, and CPU backends.

## Key Capabilities

- **Strictly $O(1)$ Physical KV Allocation at `-c 1048576`:**
  - Automatically caps physical KV cache allocation to $N_{\text{phys}} = \text{pad}_{256}(N_{\text{sink}} + W_{\text{local}} + C_{\text{bank}} + N_{\text{batch}})$ regardless of logical context length (`16K` $\to$ `1,048,576` tokens), preventing 20 GiB OOM blowup on single consumer GPUs.
  - On `qwen4exp` / **Taollite T1 (35B-A3B)**, bypasses the $O(T)$ QSA indexer cache when TEA is active and executes native FlashAttention over the TEA-curated $O(1)$ bank.
- **Core TEA C++17 Engine (`src/llama-tea-memory.{h,cpp}`):**
  - **Three-Tier Hierarchy:** Pinned Tier-1 Attention Sinks (`pos < N_sink`), exact deduplicated Tier-2 Local Window (`W_local`), and elastic Tier-3 Set-Associative Bank ($C = B\cdot W$).
  - **Decoupled Diversity-Floor Admission:** Protects Top-$W_{\text{res}}$ per coarse semantic region alongside global Top-$K$ dominance (anti-monopolization guarantee).
  - **Unified Balanced PCA-Tree + $L_2$ Ellipsoidal Quantile Routing:** Deterministic 2-step power-iteration principal-axis bisection (`100%` bucket occupancy) + periodic online re-packing every `R = 1,024` tokens.
  - **Embedded GGUF TEA-Natural Salience Tensors:** Loads all 50 `blk.{L}.tea_sal_{norm,fc1,fc2}.{weight,bias}` tensors and `taotern.engram.*` metadata directly from `Taollite-T1-35B-A3B-Q4_K_M-00001-of-00003.gguf`.

## Build & Quick Start

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-cli llama-server test-tea-memory -j

# 1. Run TEA C++ unit tests (anti-monopolization, PCA-Tree, L2 ellipsoid, 100K O(1) invariance)
./build/bin/test-tea-memory

# 2. Serve Taollite T1 at 1,048,576-token context on a single 32 GiB GPU
./build/bin/llama-cli \
  -m /path/to/Taollite-T1-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  -c 1048576 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 \
  -p "Explain how Balanced PCA-Tree eliminates hash hot-bucket overflow."
```

### Environment Variable Overrides

| Variable | Default | Description |
| :--- | :---: | :--- |
| `LLAMA_TEA_ENABLED` | GGUF metadata (`1` for Taollite-T1) | Force enable (`1`) or disable (`0`) TEA $O(1)$ mode on any GGUF |
| `LLAMA_TEA_CAPACITY` | `8192` | Tier-3 set-associative bank slots $C = B\cdot W$ |
| `LLAMA_TEA_W_LOCAL` | `2048` | Tier-2 exact local window $W_{\text{local}}$ |
| `LLAMA_TEA_N_PROBES` | `64` | Top-$P$ ellipsoid-routed buckets |
| `LLAMA_TEA_N_SINK` | `8` | Tier-1 pinned attention sinks |
| `LLAMA_TEA_REPACK_INTERVAL` | `1024` | Periodic online PCA-Tree re-packing interval |

## Live RTX 5090 Verification (`Taollite-T1-35B-A3B-Q4_K_M`, CUDA 13.0 SM120)

| Test Configuration | Logical `-c` | Physical KV Cells | TEA KV VRAM | Total Context (KV+GDN) | Free VRAM (32 GiB) | Prefill Speed | Decode Speed | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Default Production (`C=8192, W_local=2048`)** | **`1,048,576`** | `12,544` | **`68.91 MiB`** | `134 MiB` | `11,196 MiB` | `209.8 tok/s` (46 tok) | **`212.0 tok/s`** | Clean |
| **Live 38K Eviction Stress (`C=2048, W_local=512`, 69 repacks)** | **`1,048,576`** | `3,328` (`11.4×` evict) | **`18.28 MiB`** | `84 MiB` | `11,224 MiB` | **`12,580.5 tok/s`** | **`216.1 tok/s`** | **PASS (`TAOTERN-73915`)** |

## Author

Felix Thian Zhi Xiang — Taotern ML Department (2026)
