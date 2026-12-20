# Ashlar Fork (`ashlar-v3`) Changes & Flags

This document summarizes the custom features, performance optimizations, CLI flags, and server endpoints added on top of upstream `llama.cpp` in the `ashlar-v3` branch.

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

## 2. Ashlar 1-DMA MoE Blobs & MoE Cache Enhancements

Builds on upstream [`docs/moe-cache.md`](moe-cache.md) with Ashlar-packed expert blobs and dynamic VRAM control:

- **Exclusive 1-DMA blob loader (`ashlar_pack.py`):** packs 2-matrix and 3-matrix MoE experts into contiguous interleaved `model.experts.blobs` files so each expert upload is a single DMA transfer (`blob_bank` in `llama_moe_cache`), with UVA mapped host pinning and `MADV_DONTFORK` on Linux.
- **Automatic Linux host pinning:** preserves mmap + automatic `cudaHostRegister` pinning under `--moe-cache-fit`, sized from `MemAvailable - 6 GiB` by default.
- **`--moe-cache-pin-mib N` (`moe-cache-pin-mib`):** explicit absolute pin budget in MiB for mmap'd host experts (`0` = automatic default).
- **Dynamic VRAM resize:** `llama_moe_cache_vram_resize()` shrinks/grows the MoE VRAM arena at runtime (used by `mmproj` on-demand/swap and the `/vram` API).
- **Draft-aware MoE fit:** handles fitting MoE cache when a draft context cannot be measured directly.

---

## 3. CUDA Kernel & Graph Optimizations

- **DFlash2 fused dynamic grouped conv:** fuses the dynamic grouped convolution in DFlash2 draft models into a single CUDA kernel.
- **Basalt 3-pass radix top-k (`reg8k` + `stage`):** faster GPU top-k sampling on Volta+ / Ada GPUs.
- **CUDA graph key includes `n_nodes`:** prevents graph cache collisions when node count changes at the same token count.
- **Strided host weight & view weight fixes:** skips compute-buffer padding clears for view weights and copies strided host weights as compact device tensors.

---

## 4. Server Features & Monitoring Endpoints

- **Session affinity via `prompt_cache_key`:** pins requests with the same `prompt_cache_key` to their owned slot and protects owned slots from premature eviction.
- **`server_vision_cache`:** caches both tokenized vision layouts and encoded vision embeddings in RAM keyed by media content ID, so multi-turn conversations that re-send images skip `mmproj` entirely.
- **Monitoring & dynamic VRAM endpoints:**
  - `GET /monitor` — live web monitoring dashboard.
  - `GET /v1/status` — JSON status including KV, TPS, MoE cache tier map, and `mmproj` (`on_demand`, `vram_swap`, `dense_swapped`, `loaded`, `on_gpu`, `vram_held_mib`).
  - `GET /api/state/stream` — SSE stream of live server state.
  - `GET /vram` / `POST /vram` — inspect or dynamically adjust MoE cache VRAM reserve (`reserve_mib`, `device_idx`) at runtime.

---

## 5. Fork Scripts

- `scripts/ashlar_pack.py` — packs GGUF MoE expert tensors into 1-DMA Ashlar blob format (supports 2-matrix and 3-matrix MoEs).
- `scripts/ashlar_bench.py` — benchmarking & KLD harness for Ashlar/MoE cache configurations.
