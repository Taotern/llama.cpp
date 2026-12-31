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
  - **Embedded GGUF TEA-Natural Salience Tensors:** Loads all 50 `blk.{L}.tea_sal_{norm,fc1,fc2}.{weight,bias}` tensors and `taotern.engram.*` metadata directly from the single self-contained `31 GB` file `Taollite-T1-35B-A3B-Q4_K_M.gguf`.

- **FP16 Gated DeltaNet Recurrent State CUDA Upgrade (`ggml/src/ggml-cuda/gated_delta_net.{cuh,cu}`):**
  - Templated `gated_delta_net_cuda` over `(S_in, S_out) ∈ {FP32, FP16}` with FP32 register accumulation, cutting 30-layer GDN state VRAM in half (`5,047.5 MiB` $\to$ `2,647.5 MiB` at `B = 80`, freeing `2.40 GiB`) and halving HBM state bandwidth — unlocking **`B = 80` (`3,132.2 tok/s`)** and up to **`B = 112` (`3,245.6 tok/s`)** on a single 32 GiB RTX 5090!

## Build & Quick Start

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="120a" -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-cli llama-server llama-batched-bench test-tea-memory -j

# 1. Run TEA C++ unit tests (anti-monopolization, PCA-Tree, L2 ellipsoid, 100K O(1) invariance)
./build/bin/test-tea-memory

# 2. Serve Taollite T1 (35B-A3B) at 1,048,576-token context on a single 32 GiB GPU
GGML_CUDA_FORCE_CUBLAS=1 ./build/bin/llama-cli \
  -m /path/to/Taollite-T1-35B-A3B-Q4_K_M.gguf \
  -c 1048576 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 \
  -p "Explain how Balanced PCA-Tree eliminates hash hot-bucket overflow."

# 3. High-concurrency HTTP server (B=80 @ 2,292 tok/s in llama-throughput-lab, 83.88M total ctx on 1× RTX 5090!)
GGML_CUDA_FORCE_CUBLAS=1 LLAMA_TEA_CAPACITY=2048 LLAMA_TEA_W_LOCAL=128 \
  ./build/bin/llama-server \
  -m /path/to/Taollite-T1-35B-A3B-Q4_K_M.gguf \
  -ngl 99 -fa on -kvu --ctx-size 83886080 --parallel 80 \
  --batch-size 2048 --ubatch-size 512 \
  --cache-ram 0 --no-cache-prompt --ctx-checkpoints 0 --no-cache-idle-slots --threads-http 80

# 4. Raw engine benchmark via llama-batched-bench (B=80 @ 3,132 tok/s!)
GGML_CUDA_FORCE_CUBLAS=1 LLAMA_TEA_CAPACITY=2048 LLAMA_TEA_W_LOCAL=128 \
  ./build/bin/llama-batched-bench \
  -m /path/to/Taollite-T1-35B-A3B-Q4_K_M.gguf \
  -c 83886080 -ngl 99 -fa on -np 80 -npp 128 -ntg 128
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

## Live RTX 5090 Verification (`Taollite-T1-35B-A3B-Q4_K_M`, CUDA 13.0 `sm_120a`, FP16 GDN + TEA)

| Benchmark Configuration | Concurrency | Logical Context | TEA KV / User | Pure Decode | Combined PP+TG | Recall / Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **Single-User (`B = 1`, Bare, zero SpecDec!)** | **`B = 1`** | **`1,048,576`** | `4K F16` | **`223.20 tok/s`** HTTP (`245.3` CLI) | — | `llama-throughput-lab` (`17 × 23 = 391`) |
| **High-Concurrency (`B = 64`, 1M/user)** | **`B = 64`** | `67,108,864` total | `4K F16` | **`2,140.82 tok/s`** HTTP (`2,890.7` bench) | `4,724.1 tok/s` | `35.0 tok/s` HTTP / `45.2` bench per user |
| **Flagship Concurrency (`B = 80`, 1M/user)** | **`B = 80`** | **`83,886,080` total** | `4K F16` | **`2,291.88 tok/s`** HTTP (`3,132.2` bench) | **`5,008.65 tok/s`** | `29.2 tok/s` HTTP / `39.2` bench per user |
| **Max Concurrency (`B = 112`, `Q4_0` KV)** | **`B = 112`** | **`117,440,512` total** | `4K Q4_0` | **`2,491.34 tok/s`** HTTP (`3,245.6` bench) | — | `112` concurrent 1M streams in 32 GiB |
| **Live 37.9K Eviction Stress (`69` PCA repacks)** | `B = 1` | **`1,048,576`** | **`18.28 MiB`** | **`216.10 tok/s`** | **`12,580.5 tok/s`** PP | **100% Exact Needle PASS (`TAOTERN-73915`)** |

## Author

Felix Thian Zhi Xiang — Taotern ML Department (2026)
