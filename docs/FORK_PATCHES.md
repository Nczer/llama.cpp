# Custom Patches on Top of Upstream `llama.cpp`

- **Upstream rebase base:** `origin/master` @ `4066b9d40`
- **Scope:** Elastic VRAM & auto-sized MoE expert cache, prefill arena borrowing, Ashlar exclusive 1-DMA expert blobs & host auto-pinning, built-in MTP VRAM budgeting & windowing, on-demand `mmproj`, live `/monitor` dashboard, and dense/expert GGUF splitting.

---

## 1. Patch Summary by Feature

### A. Elastic VRAM & Auto-Sized MoE Expert Cache (`--moe-cache-mib auto`, `--vram-elastic`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `common/arg.cpp`, `common/common.h`, `common/common.cpp`, `tools/server/server-context.cpp`
- **What it adds:**
  - `--moe-cache-mib auto`: Sizes the GPU MoE expert cache after weights + KV allocation by subtracting `--vram-reserve-mib`, the target compute graph margin (calibrated curves for standard MoE and `qwen4exp`), and startup reserves for draft/MTP/mmproj.
  - `--vram-reserve-mib N` (default `0`): Enforces an internal **320 MiB** CUDA VMM scratch floor (`ggml_cuda_pool_vmm::alloc` needs ~236 MiB dynamically during first large prefill), so default `0` claims maximum VRAM without OOMing.
  - `--vram-elastic` / `--no-vram-elastic` & `--vram-segment-mib N` (default `64`, min `64`): Auto-enabled by `--moe-cache-mib auto`, `--prefill-borrow`, or `--mmproj-on-demand`. Segments the MoE cache arena so `POST /v1/vram` (`{"reserve_mib": N}` or `{"reserve_mib": null}`) can shrink/grow GPU VRAM at runtime (including growing past the startup cap when VRAM frees up under `--moe-cache-mib auto`) while preserving the hottest experts and invalidating cached graph results.
  - Post-load rebalance runs after `common_speculative_init()` allocates `h_nextn_dev`, keeping `>= 320 MiB` free VRAM right after load.
  - `--moe-cache-profile-load FILE` / `--moe-cache-profile-save FILE`: Saves/replays top hot expert IDs in `MCWP1` binary format (~100–250 KB).
  - `--moe-cache-max-batch N`, `--prefill-auto-ubatch`, `--prefill-max-ubatch N`.

### B. Prefill Arena Borrowing (`--prefill-borrow`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-moe-cache.cpp`, `tools/server/server-context.cpp`, `common/arg.cpp`
- **What it adds:**
  - `--prefill-borrow`, `--decode-ubatch N`, `--prefill-borrow-min-tokens N`, `--prefill-borrow-floor-mib N`, `--prefill-borrow-sync-warm N`.
  - Temporarily shrinks the elastic MoE cache during long prompts (`>= prefill-borrow-min-tokens`) to allocate a larger prefill compute graph, restores the arena at the prompt→decode handoff with prompt-seeded `warm_group_experts()` (recording routing heat only while `borrow_active` is true, blending prompt frequencies with decayed prior LRFU heat), overlaps post-borrow `trickle_warm()` PCIe traffic with decode compute via the async copy stream / transfer queue, and preserves the borrowed graph if `sched_reserve()` re-runs mid-prompt.

### C. Ashlar Exclusive 1-DMA Expert Blobs, Auto-Pinning & Async Overlap
- **Files:** `scripts/ashlar_pack.py`, `src/llama-model-loader.h`, `src/llama-model-loader.cpp`, `src/llama-mmap.h`, `src/llama-mmap.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp`, `src/models/qwen35moe.cpp`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/{common.cuh,graph.cuh,ggml-cuda.cu}`, `ggml/src/ggml-vulkan/{ggml-vulkan-types.h,ggml-vulkan.cpp}`
- **What it adds:**
  - `scripts/ashlar_pack.py` packs MoE GGUFs into `.ashlar/` bundles (`ashlar.exclusive_blobs = true`) storing routed FFN expert weights once in `model.experts.blobs` with contiguous per-expert `[gate|up|down]` (or `[gate_up|down]`) layout (`nb[2] = blob_bytes`).
  - Auto-detects strided blob groups in `llama_moe_cache`, allocates one contiguous VRAM `blob_bank` with `ggml_view_3d` projection views, and uploads each missing expert in **1 async DMA** instead of 3.
  - Automatically applies `MADV_NOHUGEPAGE`, `PROT_READ|PROT_WRITE` `MAP_PRIVATE` mapping on blob files, and registers up to `MemAvailable - 6 GiB` (override via `LLAMA_ASHLAR_PIN_MIB`) of per-layer hot experts via `ggml_backend_register_host_buffer` (`cudaHostRegisterPortable`) in up to 8 page-aligned chunks per layer (pinned round-robin from chunk 0 upward so partial RAM covers all layers while keeping `[0, pinned_bytes)` contiguous). `llama_moe_cache_rebalance_host_pins()` dynamically unpins tail chunks (`unreg_fn` + `madvise(MADV_DONTNEED)`) when `MemAvailable` drops under KV / `prompt_cache` / checkpoint growth and re-pins when RAM frees up, safely splitting any copy across partial-pin boundaries (`emit_pin_safe_2d` / `emit_pin_safe_slice` across all prefill upload and fallback paths).
  - Strided-to-compact copy paths in `llama_moe_cache::copy_experts()`, `llama_context::sched_copy_experts()`, and `ggml-backend.cpp` for large-batch prefill, coalesced on **both CUDA and Vulkan** via unified tensor-based `ggml_backend_ashlar_copy_2d_async` (`cudaMemcpy2DAsync` on CUDA; `ggml_backend_vk_set_tensor_2d_async` H2D and batched `vkCmdCopyBuffer` regions D2D on Vulkan).
  - **Async copy stream / transfer queue overlap (`LLAMA_ASHLAR_COPY_STREAM`, default `1`):** Schedules dense shared experts (`ffn_*_shexp` + gate) in `build_overlap` between `moe_cache->build_lookup()` and `MUL_MAT_ID` (on `qwen4exp` and `qwen35moe` incl. MTP), overlapping GPU compute with 1-DMA H2D on a dedicated CUDA `ashlar_copy_stream` (splitting CUDA graph capture before `MUL_MAT_ID` and draining on `ggml_backend_cuda_synchronize`) or Vulkan's `transfer_queue` + deferred `transfer_semaphore` wait.
  - **Spin-then-yield D2H sync & pinned host metadata (`LLAMA_ASHLAR_SPIN_US`, default `250` µs):** Polls `cudaEventQuery` with `pause`/`yield` before sleeping and pins both the 4 KiB router IDs D2H buffer and the per-layer host `slot_map` buffer (~80 KiB) for zero-staging async H2D transfers.

### D. Built-in MTP GPU Cache Sharing, Adaptive Draft Vocab & Windowing (`--mtp-window`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-graph.h`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`, `src/models/qwen35moe.cpp`, `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`
- **What it adds:**
  - **Shared target `moe_cache` for MTP `ctx_dft`:** Shares `llama_moe_cache` via `std::shared_ptr` so built-in MTP layers (e.g. `blk.40` on Qwen4) run on the GPU expert cache instead of CPU, using zero-host-stall GPU-side `ggml_backend_ashlar_stream_handoff` (`cudaEventRecord` + `cudaStreamWaitEvent`) on target ↔ MTP transitions and automatic graph invalidation across elastic resizes.
  - **3-tier adaptive MTP draft-vocab head (`llama_set_mtp_draft_vocab`, `LLAMA_MTP_DRAFT_VOCAB`):** Slices `graph_mtp`'s LM-head `model.output` view along a `32768 ↔ 65536 ↔ full` hysteresis ladder (up to 7.6× smaller read on 248K vocab, 0 extra VRAM, lossless under target verification), resetting to full vocab at `begin()` so short CJK prompts never inherit a stale English cap and deferring to upstream `model.d2t` when present.
  - Accounts for built-in MTP KV/indexer, compute buffer (`spec-draft-n-ubatch`), and `h_nextn` (`n_batch`) during `moe-cache-mib = auto` startup reserve, logging measured `[spec-mtp]` VRAM and warnings when oversized.
  - `--mtp-window N` / `--spec-draft-n-ctx N`: Caps built-in MTP KV + indexer cache to an SWA sliding window (`LLAMA_SWA_TYPE_STANDARD`, 0 KLD).

### E. Adaptive Speculative Decoding, Bounded Short N-Gram Replay, Periodic Checkpoints & Unified KV (`-kvu`) Reuse
- **Files:** `common/speculative.cpp`, `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`
- **What it adds:**
  - `--spec-adaptive`, `--spec-adaptive-min-rate F`, `--checkpoint-interval N`, and `need_n_rs_seq()` support for short `ngram-simple`/`ngram-mod` drafts (`<= 16` tokens) so suffix speculation reuses `rs_replay` instead of triggering full GDN checkpoints.
  - **Unified KV (`-kvu`) LRU save-before-purge & cross-slot zero-copy prefix sharing:** `try_clear_idle_slots()` picks the LRU idle slot and saves it to RAM `prompt_cache` before clearing (and `update_prompt_cache()` evicts idle LRU slots one-by-one to retry `prompt_load()` when `--no-cache-idle-slots` is set). `try_share_prefix_from_other_slot()` lets staggered concurrent `-kvu` requests zero-copy share a live slot's matching prefix via `seq_cp` (checkpoint-restoring recurrent/GDN + MTP speculative state on hybrid models like Qwen4) instead of re-prefilling and duplicating attention KV cells.
  - **Session affinity headers (`server-slot-sched.{h,cpp}`, `server-task.h`):** Extracts `x-claude-code-session-id`, `x-opencode-session-id`, `x-llm-flow-id`, `x-session-id`, `x-session-affinity`, and `x-grok-conv-id` to keep each session on its preferred slot (even across prompt compaction/rewrites and `-kvu` idle-slot offload) while fanning out parallel subagents to empty/unowned slots.
  - **KV-preserving sleep & wake (`POST /sleep`, `POST /wake`, `--sleep-idle-seconds`):** Saves live slot KV/GDN/QSA/MTP state to RAM `prompt_cache`, discards the model & frees VRAM (`destroy()`), preserves `prompt_cache` across `load_model()` on resume, returns `503` during manual sleep (`auto_wake=false`), and keeps `/v1/status` & `/monitor` live without waking.

### F. On-Demand Multimodal Projector (`--mmproj-on-demand`) & KV-Pruned Vision Cache
- **Files:** `common/arg.cpp`, `common/common.h`, `tools/server/server-common.{h,cpp}`, `tools/server/server-context.cpp`, `tools/server/server-task.h`, `tools/server/server-task.cpp`
- **What it adds:** `--mmproj-on-demand`, `--mmproj-idle-timeout SECONDS`, `--mmproj-vram-reserve MIB`. Lazy-loads GPU `mmproj` on first multimodal request across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/infill`, and `/tokenize` / `count_tokens`, shrinking the elastic MoE cache when needed and unloading after idle timeout. Includes a content-hashed (SHA-256) vision layout & embedding cache (`server_vision_cache`) so multi-turn image resends and prefix divergences reuse cached embeddings without reloading `mmproj` or re-encoding, and automatically prunes any cached entry as soon as its media ID is no longer referenced in any live slot or RAM `prompt_cache`.

### G. Live Telemetry Dashboard (`/monitor`, `/v1/status`, `/api/state/stream`, `/v1/vram`) & WebUI Integration
- **Files:** `include/llama.h`, `common/log.{h,cpp}`, `src/llama-moe-cache.{h,cpp}`, `src/llama-context.{h,cpp}`, `tools/server/server-monitor.hpp`, `tools/server/server-monitor-store.hpp`, `tools/server/server.cpp`, `tools/server/server-context.h`, `tools/server/server-context.cpp`, `tools/server/server-models.h`, `tools/server/server-models.cpp`, `ui/apps/chat/...`, `scripts/ui-assets.cmake`
- **What it adds:** `GET /v1/vram`, `POST /v1/vram`, `POST /sleep`, `POST /wake`, `GET /v1/status` (including 3-tier `VRAM / RAM / mmap` sampled `experts_map` with `pinned_mib`/`total_blob_mib`, live `kv_cache` pool / RAM prompt-cache / checkpoint telemetry, extended NVML clocks/PCIe RX+TX/throttle reasons/driver+CUDA, RAM breakdown, per-core CPU, disk read/write MB/s, per-slot phase/session/checkpoints/MTP `accept_per_pos`/`accept_hist`, `vision_cache`, and `sleep` state), single-publisher SSE `GET /api/state/stream` (`state_stream_hub`, up to 8 subscribers, zero idle overhead), `GET /v1/monitor/requests` (64-request in-RAM API transcript ring), `GET /v1/monitor/logs` (1,000-line in-RAM `common_log` ring), standalone `/monitor` dashboard styled in a neutral dark/light palette with adaptive dark-mode favicon, an open 3-column hero (Decode + Prefill + 3-tier Expert Honeycomb), and tabbed **Slots** (per-slot MTP, context & checkpoints + KV Pool / RAM Prompt Cache / Context Checkpoints summary), **Hardware** (NVML 60s sparklines + RAM/CPU/Disk), **Requests** transcript & tool inspector, and **Logs** + persistent footer ticker.

### H. Dense / Expert GGUF Splitter (`gguf-split`) & Benchmark/Calibration Harness
- **Files:** `tools/gguf-split/gguf-split.cpp`, `scripts/ashlar_bench.py`
- **What it adds:**
  - `llama-gguf-split --split-dense-experts [--dense-expert-align N]`.
  - `scripts/ashlar_bench.py`: Reusable speed, speculative-acceptance, and greedy-parity harness (`--config`/`--preset`, `--url`, `--quick`, `--save`/`--compare`, and `--calibrate [spec|full]` to auto-tune speculative/borrow knobs and emit a `config.ini` snippet).
