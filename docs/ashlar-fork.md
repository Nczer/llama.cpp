# Ashlar Fork (`ashlar-v3`) Changes & Flags

This document summarizes the custom features, performance optimizations, CLI flags, environment variables, scripts, and server endpoints added on top of upstream `llama.cpp` in the `ashlar-v3` branch.

---

## 1. Multimodal Projector (`mmproj`) Offloading & VRAM Swap

Instead of keeping `mmproj` permanently resident in VRAM (which reduces available KV cache / MoE cache), `ashlar-v3` supports lazy loading, automatic VRAM reclamation, and an in-RAM vision embedding cache (`server_vision_cache`) so multi-turn image resends skip `mmproj` completely.

### CLI / `config.ini` Flags

| Flag / `config.ini` key | Values | Default | Description |
|---|---|---|---|
| `--mmproj-offload` (`mmproj-offload`) | `on`, `off`, `on-demand`, `swap` | `on` | **`on`**: always resident on GPU.<br>**`off`**: CPU only.<br>**`on-demand`**: lazy-load on first media request (shrinking MoE cache if active), keep resident for `--mmproj-idle-timeout` seconds, then unload & restore.<br>**`swap`**: lazy-load on GPU, reclaim VRAM (**MoE**: shrink expert cache; **Dense**: release `ctx_tgt`/`ctx_dft` compute schedulers → evict `model_dft` weights → evict `model_tgt` tail layer weights), encode all media chunks in the prompt into `vision_cache`, and **immediately unload `mmproj` & restore VRAM** before `llama_decode()`. |
| `--no-mmproj-offload` | flag | — | Equivalent to `--mmproj-offload off`. |
| `--mmproj-on-demand` | flag | disabled | Compatibility alias for `--mmproj-offload on-demand`. |
| `--mmproj-idle-timeout` (`mmproj-idle-timeout`) | `SECONDS` | `120` | Idle seconds before unloading `mmproj` in `on-demand` mode (`0` = never unload). Unused in `swap` mode (which unloads immediately after encoding). |
| `--mmproj-vram-reserve` (`mmproj-vram-reserve`) | `MIB` | `0` | Target free VRAM (MiB) required before loading `mmproj` on GPU (`0` = auto-size from `mtmd_get_memory_usage()` + 512 MiB safety margin). If post-eviction free VRAM is still below minimum required, falls back to CPU `mmproj` automatically instead of OOM-aborting. |

### How `swap` Works Internally
- **MoE models (active `moe_cache`):** shrinks the MoE expert VRAM arena via `llama_moe_cache_vram_resize()`, encodes media into `vision_cache`, then immediately unloads `mmproj` and restores the full MoE cache.
- **Dense models (and models with external draft models):**
  1. Releases `ctx_tgt` and `ctx_dft` compute schedulers (`llama_context_release_sched`, zero data copy).
  2. If still short of target free VRAM, evicts external draft model (`model_dft`) GPU weight chunks (`llama_model_vram_evict`).
  3. If still short, evicts tail layer weight chunks (4-layer groups) of `model_tgt`.
  - Weight eviction is **zero-D2H** when mmap is active (weights are read-only and reloaded via H2D from the OS page cache on `llama_model_vram_restore()`; falls back to host RAM backup if `--no-mmap`).
  - Both `on-demand` and `swap` skip the permanent `--fit` reservation for `mmproj`, giving all freed VRAM to KV cache or concurrent GPU apps.

---

## 2. Ashlar 1-DMA MoE Blobs, Expert Permutation & Partial-Pin MoE Cache

Builds on upstream [`docs/moe-cache.md`](moe-cache.md) with Ashlar-packed expert blobs, hot-expert permutation, partial-RAM in-graph pinning, and dynamic VRAM control:

- **Exclusive 1-DMA blob loader (`ashlar_pack.py --exclusive-blobs`):** packs 2-matrix and 3-matrix MoE experts into contiguous interleaved `model.experts.blobs` + `model.experts.layout` files so each expert upload is a single DMA transfer (`blob_bank` in `llama_moe_cache`), with UVA mapped host pinning, `MADV_DONTFORK`, D2D cache-hit copies, and a pinned staging ring for unpinned strided prefill.
- **Hot-expert permutation (`ashlar.experts_permuted` / `permuted=1`):** reorders router rows (`ffn_gate_inp.{weight,bias}`, `exp_probs_b*.bias`) and routed FFN expert weights (`ffn_*_exps.*`) identically per layer so the most frequently routed experts sit at indices `0..K-1`. This is mathematically bit-exact (top-k routing is permutation-invariant) and works for any MoE architecture with standard expert/router tensors (Qwen, DeepSeek, Mixtral, GLM, Llama 4, GPT-OSS, Gemma 4, Ling, NemoChonk/Mistral 5, etc.).
- **Partial-pin in-graph MoE cache (`--moe-cache-pin-mib N`):**
  - **Permuted prefix pinning:** when a bundle is marked `permuted=1` / `ashlar.experts_permuted` (or `LLAMA_MOE_CACHE_PREFIX_PIN=1`), `llama_moe_cache` pins the hot prefix `[0..n_pinned)` of **every** layer within the `--moe-cache-pin-mib` budget (e.g. half RAM). All layers remain 100% in-graph (CUDA lookup/fill, CUDA graphs, MoE overlap, balanced per-layer prefix VRAM warmup), while cold unpinned misses (`e >= n_pinned`) are routed to the host CPU pool instead of GPU `cache_fill`.
  - **Unpermuted partial-pin splitting:** for unpermuted models under a partial pin budget, pinned and unpinned layers are split into separate cache groups so all pinned layers keep in-graph execution.
  - **AVX-512 VNNI multi-token MXFP4 CPU pool:** accelerates host `serve()` execution for CPU-share and unpinned cold misses.
  - **Automatic Linux host pinning:** preserves mmap + automatic `cudaHostRegister` pinning under `--moe-cache-fit`, sized from `MemAvailable - 6 GiB` by default, or overridden with `--moe-cache-pin-mib N` (`0` = automatic default).
- **Dynamic VRAM resize:** `llama_moe_cache_vram_resize()` shrinks/grows the MoE VRAM arena at runtime (used by `mmproj` on-demand/swap, coarse tiered KV sharing, and the `/vram` API).
- **Coarse tiered KV ↔ MoE VRAM sharing (`--kv-tier-init N` / `kv-tier-init`):** starts physical KV (and indexer KV for hybrid-idx models like NemoChonk) at `N` cells instead of full `--ctx-size` (default `0` = disabled), giving the freed VRAM to the GPU MoE cache at startup. As active KV cells grow, the server automatically shrinks the MoE cache, doubles physical KV (`N → 2N → ... → n_ctx_slot`) via GPU D2D copy, and shrinks back down to reclaim MoE cache VRAM once large conversations clear. With `--kv-unified` (`kvu = true`), `N` is the shared pool across all `np` slots; without `kvu`, `N` is per-stream (`n_stream = np`).
- **Draft-aware MoE fit:** handles fitting MoE cache when a draft context cannot be measured directly.

### Profiling & Packing Workflow (Any MoE Model)

`scripts/ashlar_pack.py` **requires `--profile`** for MoE models by default so unpermuted bundles are not shipped by mistake (dense models pack without a profile; pass `--allow-unpermuted` to opt out). Both `ashlar_pack.py` and `ashlar_permute.py` accept one or more **`MCWP1`** profiles or raw **`MCT1`** routing traces recorded by `LLAMA_MOE_CACHE_TRACE` (requiring at least `--min-profile-tokens` routed tokens per layer, default `1024`):

```bash
# 1. Record a representative routing trace on the unpermuted GGUF (or .ashlar bundle)
LLAMA_MOE_CACHE_TRACE=model.mct1 ./build/bin/llama-server -m /path/to/model.gguf -cmoe --moe-cache-fit ...
# (Run a broad mix of prompts — code, reasoning, chat, long-context — then stop the server)

# 2a. Pack directly from GGUF into a permuted 1-DMA Ashlar bundle
./scripts/ashlar_pack.py /path/to/model-00001-of-0000N.gguf \
    -o /path/to/model.ashlar \
    --exclusive-blobs \
    --profile model.mct1 \
    --mmproj /path/to/mmproj.gguf \
    --drafter /path/to/drafter.gguf

# 2b. Or permute an already-packed unpermuted .ashlar bundle in a separate step
./scripts/ashlar_permute.py \
    --src /path/to/model.ashlar \
    --dst /path/to/model.ashlar.permuted \
    --profile model.mct1
```

> **Note:** `ashlar_permute.py` refuses to re-permute a bundle already marked `permuted=1` unless `--force` is passed (to prevent scrambling expert indices with a trace recorded on the unpermuted model). Multiple traces can be merged in one command: `--profile run1.mct1 run2.mct1`.

---

## 3. CUDA Kernel, Model & Graph Optimizations

- **NemoChonk / Mistral 5 Nano:** lossless chunked indexer, MoE CPU/GPU compute overlap, MTP early crop, MTP KV-only fast path, sparse FlashAttention `kv_rows`, and compact causal metadata for lower compute VRAM at 256K–512K context.
- **Muse Glimmer & DFlash2:**
  - Fused dynamic grouped convolution into a single CUDA kernel in DFlash2 draft models.
  - 4-way `Q+K+V+Gate` MMVQ grouping in `muse-glimmer.cpp`.
  - Folded `f_logit_scale` into CUDA `softcap` (`scale + tanh + scale`) in `muse-glimmer.cpp` and `dflash.cpp`.
- **SWA KV cache quantization:** `--cache-type-k-swa` / `--cache-type-v-swa` (`cache-type-k-swa` / `cache-type-v-swa`) to set sliding-window attention KV types independently (e.g. `f16` SWA with `q8_0` full-attention KV).
- **Basalt 3-pass radix top-k (`reg8k` + `stage`):** faster GPU top-k sampling on Volta+ / Ada GPUs.
- **CUDA graph key includes `n_nodes`:** prevents graph cache collisions when node count changes at the same token count.
- **Strided host weight & view weight fixes:** skips compute-buffer padding clears for view weights and copies strided host weights as compact device tensors.

---

## 4. Server Features, Concurrency & Monitoring Endpoints

- **Mixed prefill + decode batch fairness (`LLAMA_SERVER_MIXED_UBATCH`, default on):** when at least one slot is actively decoding (`np > 1`), prompt tokens added to a mixed batch are capped to `min(n_batch, n_ubatch)` instead of filling the entire `n_batch`, preventing multi-second decode stalls while another slot prefills a long prompt.
- **Probabilistic speculative draft sampling (`--spec-draft-sampling probabilistic`):** aligns draft token sampling with stochastic target sampling (e.g. `temp=1.0`), significantly increasing speculative acceptance and decode throughput for both MTP (NemoChonk) and DFlash2 (Muse Glimmer).
- **External MTP `output.weight` deduplication & lightweight screening head (`--spec-draft-share-output`, default on):** for external `-md` MTP drafters (`nemochonk`, `qwen35`, `qwen35moe`, `qwen4exp`, `glm5_next`), automatically keeps duplicate `output.weight` off GPU and shares the target model's `output.weight` (and `tok_embd`) via `ctx_parent`, saving ~816 MiB VRAM with zero acceptance loss. If the drafter GGUF contains a strictly smaller quantized `output.weight` (`< 75%` of target bytes, e.g. `Q2_K`), it is automatically kept on GPU and used as a fast lightweight draft screening head.
- **Opt-in external MTP routed-expert MoE offload (`--spec-draft-moe-cache-mib N`, default `0`):** optionally offloads an external MoE MTP drafter's routed experts (`ffn_*_exps.weight`) to pinned RAM with an `N`-MiB GPU MoE cache (`-1` = auto `256 MiB` when target uses MoE cache; `0` = keep draft experts on GPU, recommended on `>= 24 GiB` GPUs).
- **Session affinity via `prompt_cache_key`:** pins requests with the same `prompt_cache_key` to their owned slot and protects owned slots from premature eviction.
- **`server_vision_cache`:** caches both tokenized vision layouts and encoded vision embeddings in RAM keyed by media content ID, so multi-turn conversations that re-send images skip `mmproj` entirely.
- **Monitoring & dynamic VRAM endpoints:**
  - `GET /monitor` — live web monitoring dashboard.
  - `GET /v1/status` — JSON status including KV, TPS, MoE cache tier map, and `mmproj` (`on_demand`, `vram_swap`, `dense_swapped`, `loaded`, `on_gpu`, `vram_held_mib`).
  - `GET /api/state/stream` — SSE stream of live server state.
  - `GET /vram` / `POST /vram` — inspect or dynamically adjust MoE cache VRAM reserve (`reserve_mib`, `device_idx`) at runtime.

---

## 5. Fork Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_PREFIX_PIN` | auto (`1` if `permuted=1`, else `0`) | Override per-layer prefix pinning on Ashlar 1-DMA blob groups (`1` force on, `0` force off). |
| `LLAMA_SERVER_MIXED_UBATCH` | `1` (on) | `0`: disable capping prompt tokens to `n_ubatch` during mixed prefill+decode batches. |
| `LLAMA_MOE_CACHE_TRACE` | unset | (Upstream) `<file>`: write `MCT1` routing trace usable with `scripts/moe-cache-tune.py`, `scripts/ashlar_pack.py --profile`, and `scripts/ashlar_permute.py --profile`. |

---

## 6. Fork Scripts

- `scripts/ashlar_pack.py` — packs GGUF models into 3-tier / 1-DMA `.ashlar/` bundles (supports dense models and 2-matrix / 3-matrix MoEs; requires `--profile <MCWP1|MCT1>` for MoE unless `--allow-unpermuted`).
- `scripts/ashlar_permute.py` — permutes routed experts and router weights in an existing exclusive-blobs `.ashlar/` bundle from `MCWP1` or `MCT1` routing profiles without needing original GGUF shards.
- `scripts/ashlar_bench.py` — benchmarking & KLD harness for Ashlar/MoE cache configurations.
