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
  - **CRF 2-hit admission gate (`LLAMA_MOE_CACHE_ADMIT_CRF`, default `1.25`):** once the VRAM cache is full and `cpu_share > 0`, cold misses with post-use `CRF < 1.25` (1-hit wonders not seen within the last ~256 tokens) are routed to CPU `serve()` instead of spending a PCIe DMA fill and evicting a warmer VRAM slot (`-8%` decode PCIe traffic and `+2.3%` hit rate on multi-turn chat).
  - **Top-of-buffer HWM borrow preservation (`LLAMA_MOE_CACHE_BORROW_PRESERVE`, default `1`):** places compute-buffer borrowed MoE banks at the high-address end of chunk 0 via `ggml_gallocr_set_tail_leafs()` (filling hot experts from high slots downward), evicts only slots below each prefill graph's actual high-water mark (`ggml_backend_sched_get_used_size`), and enables VRAM D2D prefill hits on surviving borrowed slots (`-14.6%` decode PCIe + `+7.5 GiB` prefill D2D hits across 4 multi-turn prompts; **`-22.9%` decode PCIe combined with CRF admission** and **+15–26% faster short/medium-turn prefill**).
  - **AVX-512 VNNI multi-token MXFP4 CPU pool:** accelerates host `serve()` execution for CPU-share and unpinned cold misses.
  - **Automatic Linux host pinning:** preserves mmap + automatic `cudaHostRegister` pinning under `--moe-cache-fit`, sized from `MemAvailable - 6 GiB` by default, or overridden with `--moe-cache-pin-mib N` (`0` = automatic default).
- **Dynamic VRAM resize:** `llama_moe_cache_vram_resize()` shrinks/grows the MoE VRAM arena at runtime (used by `mmproj` on-demand/swap, coarse tiered KV sharing, and the `/vram` API).
- **Coarse tiered KV ↔ MoE VRAM sharing (`--kv-tier-init N` / `kv-tier-init`) & `--fit-target` (`fitt = 128`):** starts physical KV (including full-attention `llama_kv_cache`, hybrid/indexer KV for NemoChonk, and ISWA / hybrid-ISWA full-attention layers for Muse-Glimmer while keeping SWA layers at their fixed window size) at `N` cells instead of full `--ctx-size` (default `0` = disabled), giving the freed VRAM to the GPU MoE cache (or leaving headroom for `mmproj` swap on dense ISWA models) at startup. As active KV cells grow (including when restoring a larger cached prompt from RAM/disk prompt cache), the server automatically pre-shrinks the MoE cache (with a two-step overlap check when free VRAM is tight), doubles physical KV (`N → 2N → ... → n_ctx_slot`) via GPU D2D copy, and shrinks back down after a 15s idle grace window (while protecting RAM-cached prompts used within the last 60s) once large conversations clear. Pairing `--moe-cache-fit` with `fitt = 128` (instead of the `1024 MiB` default) reclaims ~`1.1 GiB` extra VRAM for the permanent MoE cache while staying OOM-safe across 64K→512K KV tier transitions. With `--kv-unified` (`kvu = true`), `N` is the shared pool across all `np` slots; without `kvu`, `N` is per-stream (`n_stream = np`).
- **Timed idle-slot spill (`--cache-idle-slots-seconds N`) & weighted RAM prompt cache pruning:** when `N > 0` (requires `--cache-ram`), idle slots stay hot in VRAM across alternating turns (e.g. main agent on Slot 0 + short judge/subagent on Slot 1 with zero PCIe copy), and automatically spill to the RAM prompt cache after `N` seconds idle (freeing unified KV cells so `--kv-tier-init` can shrink VRAM back to the MoE cache). When paired with `--kv-tier-init`, idle spilling is tier-gated and only triggers while physical KV is expanded above `kv-tier-init` (sessions already fitting in the base tier stay hot in VRAM with zero RAM churn). For fixed-KV models without `--kv-tier-init`, prefer `--no-cache-idle-slots` (`cache-idle-slots = false`) so idle slots spill to RAM only on demand. Whenever the RAM prompt cache reaches its size/token cap, eviction uses a time- and length-weighted retention score (`log2(tokens) - age_s / 600`, 10-minute half-life) instead of pure FIFO, keeping recent long conversations over short judge/one-off prompts while letting stale long prompts expire cleanly.
- **Draft-aware & CUDA-overhead-aware MoE fit:** handles fitting MoE cache alongside draft/MTP contexts and explicitly budgets two CUDA VRAM overheads that dry-run `no_alloc` measurements cannot see: (1) GPU page tables for `cudaHostRegisterMapped` / pinned host weights (~`2 MiB` per `1 GiB` pinned, e.g. ~`92 MiB` for 45 GiB full pin), and (2) peak lazy `ggml_cuda_pool_vmm` scratch (`src1_q8_1` for dense/MoE `mul_mat_q` at `--ubatch-size` / `LLAMA_MOE_PREFILL_CHUNK` + cuBLAS/graph workspace, e.g. ~`252 MiB` for `NemoChonk` at `ub=32768` + MTP drafter). Keeps tight margins like `fitt = 128` OOM-safe even under full host pinning and full-ubatch prefills.

### Profiling, Packing & Calibration Workflow (Any MoE or Dense Model)

For a new model or quant (plain GGUF or `.ashlar/` bundle), run **`scripts/ashlar_calibrate.py`** to automate routing-trace collection, Pin-RAM coverage analysis, optional Ashlar packing/permutation, hardware micro-sweeps (`ub`, `moe-cache-cpu-share`, `spec-draft-n-max`), and ready-to-paste `config.ini` generation:

```bash
# Inspect hardware + model regime without starting llama-server
./scripts/ashlar_calibrate.py -m /path/to/model-00001-of-0000N.gguf --dry-run

# End-to-end: profile routing, pack+permute into 1-DMA .ashlar/, sweep hardware knobs, emit config.ini
./scripts/ashlar_calibrate.py -m /path/to/model-00001-of-0000N.gguf \
    -mm /path/to/mmproj.gguf -md /path/to/drafter.gguf \
    --pack-out /path/to/model.ashlar --ctx-size 524288

# Calibrate a plain GGUF directly (no repacking) or re-sweep an existing .ashlar/ bundle
./scripts/ashlar_calibrate.py -m /path/to/model.ashlar --skip-profile --quick
```

For manual packing/permutation, `scripts/ashlar_pack.py` **requires `--profile`** for MoE models by default so unpermuted bundles are not shipped by mistake (dense models pack without a profile; pass `--allow-unpermuted` to opt out). Both `ashlar_pack.py` and `ashlar_permute.py` accept one or more **`MCWP1`** profiles or raw **`MCT1`** routing traces recorded by `LLAMA_MOE_CACHE_TRACE` (requiring at least `--min-profile-tokens` routed tokens per layer, default `1024`):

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

- **NemoChonk / Mistral 5 Nano:**
  - Lossless chunked indexer, MoE CPU/GPU compute overlap, MTP early crop, MTP KV-only fast path, sparse FlashAttention `kv_rows` (decode `n_q ≤ 32`), and compact causal metadata for lower compute VRAM at 256K–512K context.
  - **Wide-sparse chunked MQA prefill (`ggml_internal_causal_topk_mask`):** for `n_q > 32` (`n_kv ≤ 262,144`), builds bounded `≤ 256 MiB` F16 causal+top-k chunk masks so FlashAttention dispatches the `ncols1=8, ncols2=8` wide-sparse MMA kernel (~4.2× faster MQA prefill than single-query `kv_rows`).
  - **Fused 3-stream Hyper-Connections (`ggml_internal_hc_read` / in-place `ggml_internal_hc_write`):** replaces 3-stream `MUL_MAT:f32` + `ADD` + buffer copies with single-pass CUDA/ROCm kernels (CPU fallback included), saving ~1.15 GiB peak compute VRAM and ~400 ms on 27.5K prompts.
  - **Fused `softcap_relu_sqr` CUDA kernel** (`ggml/src/ggml-cuda/softcap.{cu,cuh}`, `fusion.cu`): fuses 5-op `scale → tanh → scale → relu → sqr` into one vectorized `float4` pass (hitting ~90% HBM bandwidth).
  - **Chunked GDP (`> 4096`) and dense/shared FFN (`> 8192`)** for bounded compute VRAM during 16K–32K layer-major prefill.
- **General MoE & Hybrid-SSM Prefill Optimizations:**
  - **Layer-major chunked MoE prefill (`build_moe_ffn` + paired host-weight splits in `ggml_backend_sched`):** keeps `up_exps` / `gate_exps` / `down_exps` resident in a single scheduler split across `LLAMA_MOE_PREFILL_CHUNK`-sized token slices (default `4096`), sweeping host experts once per `ub` (16K–32K tokens) instead of per 4K–8K ubatch.
  - **Async copy-stream PCIe overlap (`ggml_backend_sched` + `ggml_internal_noop` weight pin):** when a model uses `moe_overlap` on host-offloaded MoE prefill (`n_tokens > 1024`), uploads layer `L`'s expert weights on a dedicated secondary CUDA copy stream in parallel with layer `L`'s GDP/MQA + shared FFN compute, hiding ~90% of PCIe/stager latency (~1.75 s on 27.5K prompts) with zero extra ping-pong VRAM.
  - **Hybrid CPU–GPU prefill tail offload (`LLAMA_MOE_PREFILL_TAIL_CPU`, default `1`):** for host-offloaded MoE prefills (`n_tokens > 32`) — supporting both 2-matrix MXFP4 (AVX-512 VNNI fast path) and 3-matrix / fused `gate_up` SwiGLU/GeGLU/ReGLU MoEs in any K-quant/I-quant/MXFP4 (`Q4_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `MXFP4`, etc. via `ggml-cpu` SIMD `vec_dot`) — counts per-expert token hits inside `sched_copy_experts`, keeps VRAM-cached experts on GPU, and routes low-token uncached tail experts (`<= 64` tokens unpinned / `<= 12` tokens pinned) asynchronously to `llama_moe_mxfp4_pool::run_weighted()` via sparse CUDA row gather (`ggml_backend_ashlar_gather_rows_f32_async`) and in-place scatter-add (`ggml_internal_prefill_tail_add`). Cuts prefill PCIe by **34–91%** (`-79%` unpinned staging) and speeds up short/medium prefills by **+26% to 2.24×** (`pp=193: 300 → 673 t/s`, `pp=2.4K: 1,540 → 2,654 t/s`, `pp=7.9K: 3,419 → 4,298 t/s`, `pp=28K: 4,673 → 4,732 t/s`) with 100% greedy parity and zero extra VRAM.
  - **Async host-weight copy bypass + prefix-pinned range split + 4×16 MiB / 8-worker `moe_cache_stager`:** skips redundant stream syncs before host-weight copy callbacks, splits ranges crossing `pinned_expert_limit()` so pinned prefixes take direct 1-call `cudaMemcpy2DAsync`, and packs ~9 experts per staging slot so all 8 CPU copy workers stay active.
  - **GDN chunkwise Tensor Core MMA for arbitrary `H % H_k == 0`** (`ggml/src/ggml-cuda/gated-delta-net-mma.cu`): relaxes the hardcoded `H_k == 16 && H ∈ {16,32,48,64}` gate, unlocking 2.25× faster chunkwise MMA for NemoChonk (`H = H_k = 24`) and any other non-16-multiple GDN model (MoE or dense, CUDA & ROCm).
  - **Sparse FA `to_fp16_rows` cap** (`ggml/src/ggml-cuda/fattn-common.cuh`): switches from scattered `to_fp16_rows` to linear `to_fp16` when `n_rows >= K->ne[1]*K->ne[3]/2`, avoiding hundreds of millions of redundant Q8_0 row conversions during sparse prefill.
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

- **Auto-clamped `ngram-mod` draft length on MoE-cached models (`LLAMA_SERVER_MOE_NGRAM_CAP`, default on):** when `moe_cache` is active, automatically clamps `ngram-mod` to `n_max ≤ 7, n_min ≤ 4` so verification stays inside the `max_in_graph = 8` CUDA graph window instead of spilling past `max_batch = 32` and triggering full PCIe sweeps (eliminates 250–700 ms decode stutters and nearly doubles repetitive-code decode throughput).
- **Mixed prefill + decode batch fairness (`LLAMA_SERVER_MIXED_UBATCH`, default on):** when at least one slot is actively decoding (`np > 1`), caps prompt tokens added to a mixed batch to `min(n_batch, n_ubatch, 8192)` when `moe_cache` is active (keeping ~91% of peak prefill throughput while bounding decode pauses during huge prefills to ~1.8s instead of 6–8s; solo prefills still run full `n_ubatch`) and `512` on dense models (or an exact token cap if set `> 1`).
- **Probabilistic speculative draft sampling (`--spec-draft-sampling probabilistic`):** aligns draft token sampling with stochastic target sampling (e.g. `temp=1.0`), significantly increasing speculative acceptance and decode throughput for both MTP (NemoChonk) and DFlash2 (Muse Glimmer).
- **External MTP `output.weight` deduplication & lightweight screening head (`--spec-draft-share-output`, default on):** for external `-md` MTP drafters (`nemochonk`, `qwen35`, `qwen35moe`, `qwen4exp`, `glm5_next`), automatically keeps duplicate `output.weight` off GPU and shares the target model's `output.weight` (and `tok_embd`) via `ctx_parent`, saving ~816 MiB VRAM with zero acceptance loss. If the drafter GGUF contains a strictly smaller quantized `output.weight` (`< 75%` of target bytes, e.g. `Q2_K`), it is automatically kept on GPU and used as a fast lightweight draft screening head.
- **Opt-in external MTP routed-expert MoE offload (`--spec-draft-moe-cache-mib N`, default `0`):** optionally offloads an external MoE MTP drafter's routed experts (`ffn_*_exps.weight`) to pinned RAM with an `N`-MiB GPU MoE cache (`-1` = auto `256 MiB` when target uses MoE cache; `0` = keep draft experts on GPU, recommended on `>= 24 GiB` GPUs).
- **Session affinity via `prompt_cache_key`, busy-slot match deferral & cold-start system-prompt sharing:** pins requests with the same `prompt_cache_key` to their owned slot and protects owned slots from premature eviction. When no idle slot matches an incoming cacheable prompt, both idle-slot eviction (`get_free_slot_infos` / unified KV `try_clear_idle_slots`) and RAM prompt-cache pruning use the same length+recency retention score (`log2(tokens) - age_s / 600`) so short judges are evicted before active long conversations. In addition, if a busy slot is already running a matching prompt (`session_id` match or LCP similarity `> --slot-prompt-similarity`) and the only idle slot holds an unrelated hot context (always when cross-slot prompt donation is unavailable, or when the idle slot is session-owned / holds `>= max(2048, 2 * prompt_tokens)` tokens), the scheduler defers the incoming request to wait for the matching busy slot rather than evicting the unrelated idle slot to RAM — preventing bursty subagent/judge queues from spilling a main agent's KV cache. On hybrid/recurrent/SWA models with `-kvu` where live prompt donation is disabled, simultaneous cold-start chat requests sharing a system prompt wait one decode step for the first slot to checkpoint the system-prompt boundary, then zero-copy share it via `try_share_prefix_from_other_slot()` (which checks `n_media() > 0` rather than server-wide `has_mtmd` so text prompts share prefixes even with `--mmproj` loaded; `ministral3.cpp` also registers `[SYSTEM_PROMPT]`/`[INST]`/`[/INST]`/`[TOOL_RESULTS]` delimiters so NemoChonk/Mistral-5 checkpoints at every user-message boundary).
- **`server_vision_cache`:** caches both tokenized vision layouts and encoded vision embeddings in RAM keyed by media content ID, so multi-turn conversations that re-send images skip `mmproj` entirely.
- **Monitoring & dynamic VRAM endpoints:**
  - `GET /monitor` — live web monitoring dashboard with permanent Hardware telemetry bar (GPU util/power/temp, System RAM breakdown, single-row CPU cores, Disk I/O), per-slot live speed & per-position Spec/MTP acceptance histograms (`tok/step` + recent accept ticks), physical KV tier badge & bar marker (`tier 64K / 512K`), and RAM Prompt Cache rows with session affinity badges.
  - `GET /v1/status` — JSON status including KV (`tier_init_cells`, `tier_cur_cells`, `tier_max_cells`), per-slot Spec/MTP (`draft_verif_steps`, `accept_per_pos`, `accept_hist`), TPS, MoE cache tier map, and `mmproj` (`on_demand`, `vram_swap`, `dense_swapped`, `loaded`, `on_gpu`, `vram_held_mib`).
  - `GET /api/state/stream` — SSE stream of live server state.
  - `GET /vram` / `POST /vram` — inspect or dynamically adjust MoE cache VRAM reserve (`reserve_mib`, `device_idx`) at runtime.

---

## 5. Fork Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_PREFIX_PIN` | auto (`1` if `permuted=1`, else `0`) | Override per-layer prefix pinning on Ashlar 1-DMA blob groups (`1` force on, `0` force off). |
| `LLAMA_MOE_CACHE_ADMIT_CRF` | `1.25` | Minimum post-use CRF required to promote a miss over PCIe when the VRAM cache is full (`0` disables the gate; cold misses stay on CPU `serve()`). |
| `LLAMA_MOE_CACHE_BORROW_PRESERVE` | `1` (on) | `0`: revert borrowed compute-buffer banks to offset-0 full-wipe behavior instead of top-of-buffer HWM partial preservation + prefill D2D hits. |
| `LLAMA_SERVER_MOE_NGRAM_CAP` | `1` (on) | `0`: disable auto-clamping `ngram-mod` to `n_max ≤ 7` when `moe_cache` is active. |
| `LLAMA_SERVER_MIXED_UBATCH` | `1` (auto) | `0`: disable mixed-batch prompt cap; `1`: `min(n_batch, n_ubatch, 8192)` for MoE-cached models, `512` for dense models; `> 1`: exact prompt token cap. |
| `LLAMA_MOE_PREFILL_CHUNK` | `4096` | Token slice size for layer-major chunked MoE prefill (`0` disables chunking). |
| `LLAMA_MOE_PREFILL_TAIL_CPU` | `1` (on) | `0`: disable hybrid CPU–GPU prefill offload for low-token uncached experts (2-matrix MXFP4 fast path + 3-matrix/fused K-quant & MXFP4 `vec_dot`). |
| `LLAMA_MOE_PREFILL_TAIL_MAX_UNPINNED` | `64` | Max tokens per uncached unpinned expert routed to AVX-512 CPU pool during prefill. |
| `LLAMA_MOE_PREFILL_TAIL_MAX_PINNED` | `12` | Max tokens per uncached pinned expert routed to AVX-512 CPU pool during prefill. |
| `LLAMA_MOE_PREFILL_TAIL_MAX_EXPERTS` | `128` | Max CPU-offloaded tail experts per layer during prefill. |
| `LLAMA_MOE_PREFILL_TAIL_MAX_TOKENS` | `2048` | Max token-expert pairs per layer offloaded to CPU during prefill (bounds pinned gather buffer). |
| `LLAMA_MOE_COPY_SYNC_RATIO` | `0` (off) | Opt-in ratio to skip per-layer `ids` D2H readback when `total_sel >= ratio * n_expert` (keep `0` for partial-pin models to avoid uploading cold unpinned experts). |
| `LLAMA_PREFILL_PROFILE` | `0` (off) | `1`: log per-batch `[prefill-prof]` breakdown (`total`, `copy_cb`, `ids_sync`, `flush_stage`, `d2d`/`pinned`/`staged` counts). |
| `GGML_CUDA_OP_PROFILE` | `0` (off) | `1`: log top-6 CUDA ops per split (≥ 50 ms GPU time) via `cudaEventElapsedTime`. |
| `LLAMA_MOE_CACHE_TRACE` | unset | (Upstream) `<file>`: write `MCT1` routing trace usable with `scripts/moe-cache-tune.py`, `scripts/ashlar_pack.py --profile`, and `scripts/ashlar_permute.py --profile`. |

---

## 6. Fork Scripts

- `scripts/ashlar_calibrate.py` — end-to-end model/quant calibration workflow for plain GGUF and `.ashlar/` bundles (MoE-cached, MoE full-VRAM, and dense): records/analyzes routing traces for Pin-RAM coverage curves, optionally invokes `ashlar_pack.py`/`ashlar_permute.py`, sweeps `ub`, `moe-cache-cpu-share`, and `spec-draft-n-max`, and emits a ready-to-paste `config.ini` snippet + `calibration_report.json`.
- `scripts/ashlar_pack.py` — packs GGUF models into 3-tier / 1-DMA `.ashlar/` bundles (supports dense models and 2-matrix / 3-matrix MoEs; requires `--profile <MCWP1|MCT1>` for MoE unless `--allow-unpermuted`).
- `scripts/ashlar_permute.py` — permutes routed experts and router weights in an existing exclusive-blobs `.ashlar/` bundle from `MCWP1` or `MCT1` routing profiles without needing original GGUF shards.
- `scripts/ashlar_bench.py` — benchmarking & KLD harness for Ashlar/MoE cache configurations.

---

## 7. Upstream Rebase & Maintenance Guide

Reference for future upstream rebases (e.g. `v3 → v4`) so high-value changes are preserved quickly and upstream-superseded patches can be dropped cleanly.

### Priority Tiers & Measured Impact (RTX 4090 24 GiB + 61 GiB RAM, NemoChonk-95B-A7B Q4_K_XL)

| Tier | Feature | Key Files | Measured Impact | Rebase Action |
|---|---|---|---|---|
| **P0 — Must Keep** | Ashlar 1-DMA blobs + hot-expert permutation + partial-pin prefix pinning + CRF admission gate + HWM borrow preservation + AVX-512 MXFP4 pool | `src/llama-moe-cache.{h,cpp}`, `ggml/src/{ggml-alloc.c,ggml-backend.cpp,ggml-cuda/internal-ops.cu}`, `scripts/ashlar_{pack,permute}.py` | Full in-graph CUDA graphs at partial-RAM pin, `-22.9%` multi-turn decode PCIe, `+15–26%` short/medium-turn prefill, `+40–80%` decode tg vs naive offload | Keep; `scripts/` are standalone (zero conflicts) |
| **P0 — Must Keep** | Coarse tiered KV ↔ MoE VRAM sharing (`--kv-tier-init`) + dynamic VRAM resize (`/vram`) | `src/llama-kv-cache.{h,cpp}`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-moe-cache.{h,cpp}`, `tools/server/` | Saves `~2.9 GiB` VRAM at startup (`512K` ctx / `np=2` / `kvu`) for MoE cache | Keep unless upstream adds dynamic KV tiering |
| **P0 — Must Keep** | `mmproj` `swap` / `on-demand` offload + `server_vision_cache` | `tools/server/server-context.cpp`, `src/llama-context.cpp`, `src/llama-model.cpp` | Saves `1–2 GiB` permanent VRAM on both MoE & dense models | Keep unless upstream adds `mmproj` VRAM swap |
| **P0 — Must Keep** | Layer-major chunked MoE prefill + paired host-weight splits + async copy-stream PCIe overlap + hybrid CPU–GPU prefill tail offload | `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/{ggml-cuda.cu,internal-ops.cu}`, `src/llama-{graph,context,moe-cpu-mxfp4}.cpp` | **2.11–2.24× faster prefill** (`27.5K: 2,158 → 4,732 t/s`, `2.4K: 1,540 → 2,654 t/s`, `193t: 300 → 673 t/s`, `-34–91%` prefill PCIe) | Keep; isolated scheduler & context hooks |
| **P0 — Must Keep** | `ngram-mod` MoE auto-clamp (`n_max ≤ 7`) + smart `LLAMA_SERVER_MIXED_UBATCH` | `tools/server/server-context.cpp` | Repetitive-code decode `+96%` (`66.8 → 131.2 t/s`), `p99 635 → 79 ms`, `0` stalls ≥ 250 ms | Keep (small ~30-line hook) |
| **P0 — Must Keep** | External MTP `output.weight` sharing & quantized screening head + probabilistic draft sampling | `common/speculative.{h,cpp}`, `src/llama-context.cpp`, `tools/server/` | Saves `~816 MiB` VRAM; much higher stochastic draft acceptance | Drop individual pieces only if upstream merges equivalent |
| **P1 — Drop if Upstreamed** | GDN chunkwise Tensor Core MMA for arbitrary `H % H_k == 0` | `ggml/src/ggml-cuda/gated-delta-net-mma.cu` (1 line) | **2.25× faster `GATED_DELTA_NET`** (`1,440 → 640 ms` on 27.5K) | Drop immediately if upstream relaxes `H_k != 16` |
| **P1 — Drop if Upstreamed** | Sparse FA `to_fp16_rows` row-count cap | `ggml/src/ggml-cuda/fattn-common.cuh` (2 lines) | Avoids redundant Q8_0 row conversions on long sparse prefill | Drop immediately if upstream adds threshold |
| **P1 — Drop if Upstreamed** | Prefix-pinned range split + 4×16 MiB / 8-worker `moe_cache_stager` + async host-weight copy bypass | `src/llama-context.cpp`, `src/llama-moe-cache.cpp`, `ggml/src/ggml-backend.cpp` | Eliminates pinned experts falling into CPU stager; `+20–30%` unpinned upload throughput | Drop if upstream upgrades `moe_cache_stager` |
| **P1 — Drop if Upstreamed** | Fused `softcap_relu_sqr` CUDA kernel | `ggml/src/ggml-cuda/softcap.{cu,cuh}`, `fusion.cu` | Runs MoE activation at ~90% HBM peak (`10.4 ms/layer` on 27.5K) | Drop if upstream fuses `softcap + relu + sqr` |
| **P2 — Arch-Specific** | NemoChonk wide-sparse chunked MQA (`causal_topk_mask`), fused 3-stream HC (`hc_read`/`hc_write`), chunked GDP/dense FFN, MTP early crop | `src/models/nemochonk.cpp`, `ggml/src/ggml-cuda/internal-ops.cu`, `ggml/src/ggml-cpu/ops.cpp` | MQA **4.2× faster** (`186 → 44 ms/layer`), HC `-400 ms` & `-1.15 GiB` VRAM | Keep while using NemoChonk / Mistral-5; check if upstream updates `nemochonk.cpp` |
| **P2 — Arch-Specific** | Muse Glimmer & DFlash2 fused conv + 4-way QKVG + SWA KV quant (`--cache-type-*-swa`) | `src/models/muse-glimmer.cpp`, `src/models/dflash.cpp`, `src/llama-kv-cache-iswa.cpp` | Higher Muse decode tg & flexible SWA/full KV types | Keep while using Muse Glimmer / DFlash2 |
| **P3 — Nice-to-Have / UI** | `/monitor`, `/v1/status`, `/api/state/stream`, `prompt_cache_key` affinity, `LLAMA_PREFILL_PROFILE` / `GGML_CUDA_OP_PROFILE` | `tools/server/`, `src/llama-context.cpp`, `ggml-cuda.cu` | Observability & multi-session slot stability (zero runtime cost when off) | Keep as needed |

### Porting Checklist for a New Model Architecture

1. **Standard MoE (Qwen, DeepSeek, Mixtral, GLM, Llama 4, etc.):**
   - **Automatic (0 code changes):** Ashlar 1-DMA packing + hot-expert permutation (`ashlar_pack.py --profile`), partial-pin prefix pinning, `ngram-mod` auto-clamp, mixed-batch fairness, layer-major chunked MoE prefill (`build_moe_ffn`), paired host-weight splits, prefix-pinned range split, and `moe_cache_stager`.
   - **To verify:** Check tensor names in `scripts/ashlar_pack.py` / `ashlar_permute.py` if the new arch uses non-standard router or expert tensor names. If its MoE activation is not `silu`/`gelu`/`relu_sqr`, check `build_moe_ffn` chunking guards (`!weight_before_ffn && !post_exp_norm && !down_exps_b`).
2. **New Hybrid / Recurrent (GDN / Mamba) or Sparse-Attention MoE:**
   - **To get `ub=16384–32768` without VRAM blowup:** Chunk the attention/SSM time axis (like `build_gdp` / `build_mqa` in `nemochonk.cpp`) and dense FFN layers (`> 8192`) so non-MoE intermediates stay `< 1 GiB`.
   - **To get async copy-stream PCIe overlap:** If the architecture has a pre-attention MoE shortcut (or router independent of attention), pass the attention + shared FFN body into `build_moe_ffn`'s `moe_overlap` callback for `n_tokens > 1024`; the scheduler (`ggml_backend_sched`) handles the `ggml_internal_noop` pin and secondary copy stream automatically.
   - **To get `--kv-tier-init`:** Standard KV-cache architectures work automatically via `llama_kv_cache`; custom indexer/hybrid memories need `resize()` wired in their memory class (see `llama-memory-hybrid-idx.cpp`).
3. **New External MTP / Draft Model:**
   - Add the architecture enum to the `output.weight` sharing check in `src/llama-model.cpp` / `tools/server/server-context.cpp` (only if the drafter shares the target LM head) and verify MTP KV-only / early-crop if it is a single-layer drafter.
4. **New Dense Model:**
   - **Automatic:** `mmproj` `swap`/`on-demand`, `LLAMA_SERVER_MIXED_UBATCH=512` fairness, probabilistic draft sampling, SWA KV quantization, and GDN Tensor Core MMA (`H % H_k == 0`). No Ashlar packing needed.
