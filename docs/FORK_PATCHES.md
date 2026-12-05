# Custom Patches on Top of Upstream `llama.cpp`

- **Upstream merge base:** `origin/master` @ `df636cd87` (tag `b12981`)
- **Scope:** Elastic VRAM & auto-sized MoE expert cache, prefill arena borrowing, Ashlar exclusive 1-DMA expert blobs & host auto-pinning, built-in MTP VRAM budgeting & windowing, on-demand `mmproj`, live `/monitor` dashboard, and dense/expert GGUF splitting.

---

## 1. Patch Summary by Feature

### A. Elastic VRAM & Auto-Sized MoE Expert Cache (`--moe-cache-mib auto`, `--vram-elastic`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, `common/arg.cpp`, `common/common.h`, `common/common.cpp`, `tools/server/server-context.cpp`
- **What it adds:**
  - `--moe-cache-mib auto`: Sizes the GPU MoE expert cache after weights + KV allocation by subtracting `--vram-reserve-mib`, the target compute graph margin (calibrated curves for standard MoE and `qwen4exp`), and startup reserves for draft/MTP/mmproj.
  - `--vram-reserve-mib N` (default `700`; `0` is safe): Enforces an internal **320 MiB** CUDA VMM scratch floor (`ggml_cuda_pool_vmm::alloc` needs ~236 MiB dynamically during first large prefill), so `--vram-reserve-mib 0` claims maximum VRAM without OOMing.
  - `--vram-elastic` & `--vram-segment-mib N` (min `64`, default `512`): Segments the MoE cache arena so `POST /v1/vram` (`{"reserve_mib": N}` or `{"reserve_mib": null}`) can shrink/grow GPU VRAM at runtime (including growing past the startup cap when VRAM frees up under `--moe-cache-mib auto`) while preserving the hottest experts and invalidating cached graph results.
  - Post-load rebalance runs after `common_speculative_init()` allocates `h_nextn_dev`, keeping `>= 320 MiB` free VRAM right after load.
  - `--moe-cache-profile-load FILE` / `--moe-cache-profile-save FILE`: Saves/replays top hot expert IDs in `MCWP1` binary format (~100–250 KB).
  - `--moe-cache-max-batch N`, `--prefill-auto-ubatch`, `--prefill-max-ubatch N`.

### B. Prefill Arena Borrowing (`--prefill-borrow`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-moe-cache.cpp`, `tools/server/server-context.cpp`, `common/arg.cpp`
- **What it adds:**
  - `--prefill-borrow`, `--decode-ubatch N`, `--prefill-borrow-min-tokens N`, `--prefill-borrow-floor-mib N`, `--prefill-borrow-sync-warm N`.
  - Temporarily shrinks the elastic MoE cache during long prompts (`>= prefill-borrow-min-tokens`) to allocate a larger prefill compute graph, restores the arena at the prompt→decode handoff with `warm_group_experts()` restoring the hottest experts, and preserves the borrowed graph if `sched_reserve()` re-runs mid-prompt.

### C. Ashlar Exclusive 1-DMA Expert Blobs & Auto-Pinning
- **Files:** `src/llama-model-loader.h`, `src/llama-model-loader.cpp`, `src/llama-moe-cache.cpp`, `src/llama-context.cpp`
- **What it adds:**
  - Loads `.ashlar/` bundles (`ashlar.exclusive_blobs = true`) storing routed FFN expert weights once in `model.experts.blobs` with contiguous per-expert `[gate|up|down]` (or `[gate_up|down]`) layout (`nb[2] = blob_bytes`), zero changes to `ggml`.
  - Auto-detects strided blob groups in `llama_moe_cache`, allocates one contiguous VRAM `blob_bank` with `ggml_view_3d` projection views, and uploads each missing expert in **1 async DMA** instead of 3.
  - Automatically applies `MADV_NOHUGEPAGE` and registers up to `MemAvailable - 6 GiB` (override via `LLAMA_ASHLAR_PIN_MIB`) of per-layer hot experts via `ggml_backend_register_host_buffer` (`cudaHostRegister`) for zero-copy pinned 1-DMA under `mmap`.
  - Safe strided-to-compact copy paths in `llama_moe_cache::copy_experts()` and `llama_context::sched_copy_experts()` for large-batch prefill.

### D. Built-in MTP VRAM Accounting, Warnings & Windowing (`--mtp-window`)
- **Files:** `include/llama.h`, `src/llama-cparams.h`, `src/llama-context.cpp`, `src/llama-model.cpp`, `common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`
- **What it adds:**
  - Accounts for built-in MTP KV/indexer, compute buffer (`spec-draft-n-ubatch`), and `h_nextn` (`n_batch`) during `moe-cache-mib = auto` startup reserve, logging measured `[spec-mtp]` VRAM and warnings when oversized.
  - `--mtp-window N` / `--spec-draft-n-ctx N`: Caps built-in MTP KV + indexer cache to an SWA sliding window (`LLAMA_SWA_TYPE_STANDARD`, 0 KLD).

### E. Adaptive Speculative Decoding & Periodic Checkpoints
- **Files:** `common/speculative.cpp`, `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`
- **What it adds:** `--spec-adaptive`, `--spec-adaptive-min-rate F`, `--checkpoint-interval N`.

### F. On-Demand Multimodal Projector (`--mmproj-on-demand`)
- **Files:** `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`, `tools/server/server-task.h`, `tools/server/server-task.cpp`
- **What it adds:** `--mmproj-on-demand`, `--mmproj-idle-timeout SECONDS`, `--mmproj-vram-reserve MIB`. Lazy-loads GPU `mmproj` on first multimodal request across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/infill`, and `/tokenize` / `count_tokens`, shrinking the elastic MoE cache when needed and unloading after idle timeout.

### G. Live Telemetry Dashboard (`/monitor`, `/v1/status`, `/v1/vram`) & WebUI Integration
- **Files:** `tools/server/server-monitor.hpp`, `tools/server/server.cpp`, `tools/server/server-context.h`, `tools/server/server-context.cpp`, `tools/server/server-models.h`, `tools/server/server-models.cpp`, `ui/apps/chat/...`, `scripts/ui-assets.cmake`
- **What it adds:** `GET /v1/vram`, `POST /v1/vram`, `GET /v1/status`, standalone Mountain Fuji `/monitor` dashboard (including router mode), and **Monitor** shortcut in WebUI sidebar.

### H. Dense / Expert GGUF Splitter (`gguf-split`)
- **Files:** `tools/gguf-split/gguf-split.cpp`
- **What it adds:** `llama-gguf-split --split-dense-experts [--dense-expert-align N]`.
