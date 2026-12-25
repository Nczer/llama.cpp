#!/usr/bin/env python3
"""
ashlar_calibrate.py — End-to-end calibration workflow for new models & quants
on Nczer/llama.cpp (ashlar-v3).

Works on BOTH plain GGUF files (single or multi-shard) and .ashlar/ bundles,
and supports all three regimes:
  1. MoE-cached (routed experts exceed VRAM):
       Phase 1 — Record/load MCT1 routing trace, compute Pin-RAM vs Route-Coverage
                 curve, recommend --moe-cache-pin-mib, and optionally pack/permute
                 into a 1-DMA .ashlar/ bundle (--pack-out DIR).
       Phase 2 — Hardware micro-sweep over ub, --moe-cache-cpu-share, and
                 (if drafter present) --spec-draft-n-max.
       Phase 3 — Emit summary tables, calibration_report.json, and a minimal
                 ready-to-paste config.ini section.
  2. MoE full-VRAM (all experts fit in GPU VRAM):
       Skips MoE cache; validates full GPU offload + optional drafter sweep.
  3. Dense models (expert_count == 0):
       Detects SWA layers, mmproj swap, and drafter type (MTP / DFlash2), runs
       baseline + optional drafter sweep, and emits a ready-to-paste config.ini.

All fork-level optimizations (PREFIX_PIN, ADMIT_CRF, BORROW_PRESERVE,
PREFILL_TAIL_CPU, MOE_NGRAM_CAP, MIXED_UBATCH, PREFILL_CHUNK) have always-on
smart defaults and are intentionally kept out of config.ini.

Examples:
  # Inspect a model & hardware and print the calibration plan without running:
  ./scripts/ashlar_calibrate.py -m /path/to/model.gguf --dry-run

  # Calibrate a plain GGUF directly (no repacking):
  ./scripts/ashlar_calibrate.py -m /path/to/model-00001-of-00004.gguf --ctx-size 262144

  # Profile, pack+permute into an .ashlar/ bundle, then calibrate the packed bundle:
  ./scripts/ashlar_calibrate.py -m /path/to/model-00001-of-00004.gguf \\
      -mm /path/to/mmproj.gguf -md /path/to/drafter.gguf \\
      --pack-out /path/to/model.ashlar --ctx-size 524288

  # Quick hardware sweep on an already-permuted .ashlar/ bundle:
  ./scripts/ashlar_calibrate.py -m /path/to/model.ashlar --skip-profile --quick
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
_GGUF_PY = REPO_ROOT / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402

SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

STOP_SIGNAL = signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT
NEW_GROUP = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0


# ---------------------------------------------------------------------------
# Representative calibration prompts (diverse domains: systems, code, math, chat)
# ---------------------------------------------------------------------------

DOC_PARA = (
    "In modern heterogeneous inference engines, minimizing host-to-device PCIe traffic across "
    "mixture-of-experts layers requires balancing VRAM slot retention, speculative verification "
    "width, compute-buffer high-water marks, and frequency-gated cache admission policies. "
    "When multi-turn conversations alternate between medium prompt prefills and token generation, "
    "evicting hot resident experts forces cold-start DMA storms that degrade tail latency. "
)

CODE_BLOCK = """
template <typename T>
class LockFreeRing {
    std::vector<T> buf_;
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
    size_t mask_;
public:
    explicit LockFreeRing(size_t pow2_cap) : buf_(pow2_cap), mask_(pow2_cap - 1) {}
    bool try_push(const T & item) {
        size_t h = head_.load(std::memory_order_relaxed);
        size_t n = (h + 1) & mask_;
        if (n == tail_.load(std::memory_order_acquire)) return false;
        buf_[h] = item;
        head_.store(n, std::memory_order_release);
        return true;
    }
    bool try_pop(T & out) {
        size_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire)) return false;
        out = buf_[t];
        tail_.store((t + 1) & mask_, std::memory_order_release);
        return true;
    }
};
"""

PROFILE_PROMPTS = [
    (
        "code",
        "Review this C++ SPSC ring buffer implementation, point out memory-ordering subtleties, "
        "and provide a batched push/pop extension with zero false sharing:\n\n" + (CODE_BLOCK * 8),
        192,
    ),
    (
        "systems",
        "Summarize the core bottlenecks and design a concise verification plan for the following "
        "heterogeneous GPU/CPU serving architecture note:\n\n" + (DOC_PARA * 24),
        192,
    ),
    (
        "reasoning",
        "Suppose a 28-layer Mixture-of-Experts model has 512 experts per layer with top-8 routing. "
        "Each expert occupies 3.1875 MiB. PCIe 4.0 x16 delivers 22 GB/s for pinned transfers and "
        "12 GB/s for staged unpinned transfers. Derive the break-even token count per expert where "
        "evaluating an uncached expert on an AVX-512 host CPU at 65 GB/s DDR5 bandwidth beats "
        "uploading it over PCIe, and explain how hot-expert prefix permutation changes the expected "
        "staged bytes per 4096-token prefill batch. Show every step clearly.",
        256,
    ),
    (
        "chat",
        "Write a practical troubleshooting checklist for diagnosing sudden decode latency spikes "
        "(p99 > 250ms) on a multi-slot LLM server running speculative decoding alongside long-context "
        "prefills, covering KV cache fragmentation, CUDA graph invalidation, and PCIe contention.",
        192,
    ),
]


# ---------------------------------------------------------------------------
# Hardware & Model Inspection
# ---------------------------------------------------------------------------

@dataclass
class HardwareInfo:
    ram_total_mib: int = 0
    ram_avail_mib: int = 0
    cpu_cores: int = 0
    has_avx512: bool = False
    has_avx512_vnni: bool = False
    gpu_name: str = "unknown"
    gpu_vram_total_mib: int = 0
    gpu_vram_free_mib: int = 0


@dataclass
class DrafterInfo:
    path: str
    arch: str
    spec_type: str  # "draft-mtp" or "draft-dflash2"
    size_mib: float
    has_output_weight: bool
    output_weight_bytes: int
    is_screening_head: bool


@dataclass
class ModelInfo:
    input_path: str
    entry_gguf: str
    bundle_dir: Optional[str]
    arch: str
    block_count: int
    context_length: int
    expert_count: int
    expert_used_count: int
    n_moe_layers: int
    has_swa: bool
    swa_window: int
    is_ashlar: bool
    exclusive_blobs: bool
    experts_permuted: bool
    dense_mib: float
    expert_mib: float
    expert_qtype: str
    is_2mat_moe: bool
    output_weight_bytes: int
    mmproj_path: Optional[str] = None
    drafter: Optional[DrafterInfo] = None
    regime: str = "dense"  # "dense", "moe-full-vram", "moe-cached"


def detect_hardware() -> HardwareInfo:
    hw = HardwareInfo()
    # RAM from /proc/meminfo
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    hw.ram_total_mib = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    hw.ram_avail_mib = int(line.split()[1]) // 1024
    except OSError:
        pass

    # CPU cores & AVX-512 from /proc/cpuinfo
    hw.cpu_cores = os.cpu_count() or 1
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    hw.has_avx512 = "avx512f" in flags
                    hw.has_avx512_vnni = "avx512_vnni" in flags
                    break
    except OSError:
        pass

    # GPU info via nvidia-smi (best-effort)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            if len(first) >= 3:
                hw.gpu_name = first[0].strip()
                hw.gpu_vram_total_mib = int(float(first[1].strip()))
                hw.gpu_vram_free_mib = int(float(first[2].strip()))
    except Exception:
        pass

    return hw


def expand_shards(first_path: Path) -> List[Path]:
    m = SPLIT_RE.match(first_path.name)
    if not m:
        return [first_path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    paths = [first_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    return [p for p in paths if p.exists()]


def get_kv(reader: GGUFReader, key: str, default: Any = None) -> Any:
    fld = reader.fields.get(key)
    return default if fld is None else fld.contents()


def is_routed_ffn_expert(name: str) -> bool:
    m = BLK_RE.match(name)
    if not m:
        return False
    suf = m.group(2)
    return suf.startswith("ffn_") and ("_exps." in suf or "_exps_" in suf)


def resolve_model_entry(path_str: str) -> Tuple[Path, Optional[Path], Optional[dict]]:
    """Resolve a GGUF file or .ashlar/ directory to (entry_gguf, bundle_dir, manifest)."""
    p = Path(path_str).expanduser().resolve()
    if not p.exists():
        sys.exit(f"Model path not found: {p}")

    if p.is_dir():
        manifest_path = p / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
        if manifest and manifest.get("entry_model"):
            entry = p / manifest["entry_model"]
            if entry.is_file():
                return entry, p, manifest
        for cand in [p / "model.gguf", p / "model-00001-of-00002.gguf", p / "model-00001-of-00003.gguf"]:
            if cand.is_file():
                return cand, p, manifest
        ggufs = sorted(p.glob("model*.gguf"))
        if ggufs:
            return ggufs[0], p, manifest
        sys.exit(f"No entry GGUF found inside directory: {p}")

    # File path: check if inside an .ashlar bundle directory
    parent = p.parent
    manifest_path = parent / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format", "").startswith("ashlar"):
                return p, parent, manifest
        except Exception:
            pass
    if (parent / "model.experts.layout").is_file() and (parent / "model.experts.blobs").is_file():
        return p, parent, None
    return p, None, None


def inspect_drafter(path_str: str, target_output_bytes: int) -> DrafterInfo:
    p = Path(path_str).expanduser().resolve()
    if not p.is_file():
        sys.exit(f"Drafter GGUF not found: {p}")
    r = GGUFReader(str(p), mode="r")
    arch = str(get_kv(r, "general.architecture", "unknown"))
    spec_type = "draft-dflash2" if "dflash" in arch.lower() else "draft-mtp"
    out_bytes = 0
    has_out = False
    for t in r.tensors:
        if t.name == "output.weight":
            has_out = True
            out_bytes = int(t.n_bytes)
            break
    is_screen = bool(has_out and target_output_bytes > 0 and out_bytes < int(0.75 * target_output_bytes))
    return DrafterInfo(
        path=str(p),
        arch=arch,
        spec_type=spec_type,
        size_mib=p.stat().st_size / (1024 * 1024),
        has_output_weight=has_out,
        output_weight_bytes=out_bytes,
        is_screening_head=is_screen,
    )


def inspect_model(
    model_arg: str,
    mmproj_arg: Optional[str],
    drafter_arg: Optional[str],
    hw: HardwareInfo,
) -> ModelInfo:
    entry, bundle_dir, manifest = resolve_model_entry(model_arg)
    shards = expand_shards(entry)
    r0 = GGUFReader(str(shards[0]), mode="r")

    arch = str(get_kv(r0, "general.architecture", "unknown"))
    block_count = int(get_kv(r0, f"{arch}.block_count", 0) or 0)
    context_length = int(get_kv(r0, f"{arch}.context_length", 32768) or 32768)
    expert_count = int(get_kv(r0, f"{arch}.expert_count", 0) or 0)
    expert_used_count = int(get_kv(r0, f"{arch}.expert_used_count", 0) or 0)
    swa_window = int(get_kv(r0, f"{arch}.attention.sliding_window", 0) or 0)
    has_swa = swa_window > 0

    exclusive_blobs = bool(get_kv(r0, "ashlar.exclusive_blobs", False))
    experts_permuted = bool(get_kv(r0, "ashlar.experts_permuted", False))
    is_ashlar = bundle_dir is not None or exclusive_blobs

    if manifest:
        exclusive_blobs = exclusive_blobs or bool(manifest.get("exclusive_blobs", False))
        experts_permuted = experts_permuted or bool(manifest.get("experts_permuted", False))

    dense_bytes = 0
    expert_bytes = 0
    output_weight_bytes = 0
    moe_layers: set[int] = set()
    qtypes: Dict[str, int] = defaultdict(int)
    proj_names: set[str] = set()

    for sp in shards:
        r = r0 if sp == shards[0] else GGUFReader(str(sp), mode="r")
        for t in r.tensors:
            nb = int(t.n_bytes)
            if t.name == "output.weight":
                output_weight_bytes = nb
            if is_routed_ffn_expert(t.name):
                expert_bytes += nb
                m = BLK_RE.match(t.name)
                if m:
                    moe_layers.add(int(m.group(1)))
                    proj_names.add(m.group(2))
                qtypes[t.tensor_type.name] += nb
            else:
                dense_bytes += nb

    # If Ashlar exclusive blobs, read expert_bytes & layout metadata from model.experts.{blobs,layout}
    if exclusive_blobs and bundle_dir is not None:
        blobs_name = str(get_kv(r0, "ashlar.blobs_file", "model.experts.blobs"))
        layout_name = str(get_kv(r0, "ashlar.layout_file", "model.experts.layout"))
        blobs_path = bundle_dir / blobs_name
        layout_path = bundle_dir / layout_name
        if blobs_path.is_file():
            expert_bytes = blobs_path.stat().st_size
        if layout_path.is_file():
            layout_projs: set[str] = set()
            for raw_line in layout_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if "permuted=1" in line:
                        experts_permuted = True
                    continue
                parts = line.split()
                # Format: layer blob_bytes layer_offset n_projs [name type_id ne0 ne1 sub_offset proj_bytes]...
                if len(parts) >= 4 and parts[0].isdigit():
                    moe_layers.add(int(parts[0]))
                    n_projs = int(parts[3])
                    idx = 4
                    for _ in range(n_projs):
                        if idx + 6 > len(parts):
                            break
                        pname = parts[idx]
                        type_id = int(parts[idx + 1])
                        pbytes = int(parts[idx + 5])
                        m_p = BLK_RE.match(pname)
                        layout_projs.add(m_p.group(2) if m_p else pname)
                        try:
                            qt = gguf.GGMLQuantizationType(type_id).name
                        except Exception:
                            qt = f"type_{type_id}"
                        qtypes[qt] += pbytes
                        idx += 6
            if layout_projs:
                proj_names = layout_projs

    expert_qtype = max(qtypes.items(), key=lambda kv: kv[1])[0] if qtypes else "none"
    has_gate = any("gate_exps" in p for p in proj_names)
    has_up = any("up_exps" in p or "gate_up_exps" in p for p in proj_names)
    has_down = any("down_exps" in p for p in proj_names)
    is_2mat_moe = bool(expert_count > 0 and has_up and has_down and not has_gate)

    # Auto-detect companion mmproj / drafter inside .ashlar bundle if not explicitly specified
    mmproj_path = str(Path(mmproj_arg).expanduser().resolve()) if mmproj_arg else None
    if mmproj_path is None and bundle_dir is not None and (bundle_dir / "mmproj.gguf").exists():
        mmproj_path = str((bundle_dir / "mmproj.gguf").resolve())

    drafter_path = str(Path(drafter_arg).expanduser().resolve()) if drafter_arg else None
    if drafter_path is None and bundle_dir is not None and (bundle_dir / "drafter.gguf").exists():
        drafter_path = str((bundle_dir / "drafter.gguf").resolve())

    drafter = inspect_drafter(drafter_path, output_weight_bytes) if drafter_path else None

    dense_mib = dense_bytes / (1024 * 1024)
    expert_mib = expert_bytes / (1024 * 1024)

    # Classify regime
    if expert_count == 0 or expert_mib < 1.0:
        regime = "dense"
    elif hw.gpu_vram_total_mib > 0 and (dense_mib + expert_mib + 3072.0) < hw.gpu_vram_total_mib:
        regime = "moe-full-vram"
    else:
        regime = "moe-cached"

    return ModelInfo(
        input_path=str(Path(model_arg).expanduser().resolve()),
        entry_gguf=str(entry),
        bundle_dir=str(bundle_dir) if bundle_dir else None,
        arch=arch,
        block_count=block_count,
        context_length=context_length,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        n_moe_layers=len(moe_layers),
        has_swa=has_swa,
        swa_window=swa_window,
        is_ashlar=is_ashlar,
        exclusive_blobs=exclusive_blobs,
        experts_permuted=experts_permuted,
        dense_mib=dense_mib,
        expert_mib=expert_mib,
        expert_qtype=expert_qtype,
        is_2mat_moe=is_2mat_moe,
        output_weight_bytes=output_weight_bytes,
        mmproj_path=mmproj_path,
        drafter=drafter,
        regime=regime,
    )


# ---------------------------------------------------------------------------
# Routing Trace Parsing & Coverage Curve (MCT1 / MCWP1)
# ---------------------------------------------------------------------------

def load_routing_scores(paths: Sequence[Path]) -> Tuple[int, int, Dict[int, Dict[int, float]], int]:
    """Load one or more MCT1/MCWP1 files -> (n_expert, n_used, scores[il][e], min_tokens_per_layer)."""
    scores: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    toks_by_layer: Dict[int, int] = defaultdict(int)
    n_expert_ref = 0
    n_used_ref = 0

    for p in paths:
        data = p.read_bytes()
        if len(data) >= 21 and data[:5] == b"MCWP1":
            _, ne, nu, count = struct.unpack_from("<IIII", data, 5)
            n_expert_ref = n_expert_ref or ne
            n_used_ref = n_used_ref or nu
            off = 21
            for _ in range(count):
                il, exp_id, crf = struct.unpack_from("<iif", data, off)
                off += 12
                if 0 <= exp_id < ne:
                    scores[il][exp_id] += float(crf)
            for il in scores:
                toks_by_layer[il] = max(toks_by_layer[il], 1024)
        elif len(data) >= 16 and data[:4] == b"MCT1":
            pos = 4

            def take(fmt: str):
                nonlocal pos
                sz = struct.calcsize("<" + fmt)
                v = struct.unpack_from("<" + fmt, data, pos)
                pos += sz
                return v

            _, nu, n_group = take("3I")
            ne = 0
            for _ in range(n_group):
                _, g_ne, n_layers = take("3I")
                ne = ne or g_ne
                take(f"{n_layers}I")
                take("2d")
                take("3Q")
                (n_tensors,) = take("I")
                take(f"{n_tensors}Q")
            n_expert_ref = n_expert_ref or ne
            n_used_ref = n_used_ref or nu
            while pos + 12 <= len(data):
                il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
                pos += 12
                if n_ids < 0 or pos + 4 * n_ids > len(data):
                    break
                ids = struct.unpack_from(f"<{n_ids}i", data, pos)
                pos += 4 * n_ids
                layer_sc = scores[il]
                for e in ids:
                    if 0 <= e < ne:
                        layer_sc[e] += 1.0
                if n_used > 0:
                    toks_by_layer[il] += n_ids // n_used
        else:
            raise ValueError(f"{p}: unsupported routing profile (expected MCT1 or MCWP1)")

    min_toks = min(toks_by_layer.values()) if toks_by_layer else 0
    return n_expert_ref, n_used_ref, scores, min_toks


def compute_pin_curve(
    scores: Dict[int, Dict[int, float]],
    n_expert: int,
    expert_mib: float,
    ram_total_mib: int,
    max_pin_mib: int,
) -> Tuple[List[dict], int]:
    """Compute Pin-RAM vs Route-Coverage curve and recommend an optimal --moe-cache-pin-mib."""
    if not scores or n_expert <= 0 or expert_mib <= 0:
        rec = min(int(math.ceil(expert_mib)), max_pin_mib)
        return [], max(1024, (rec // 1024) * 1024)

    fracs = [0.25, 0.33, 0.50, 0.67, 0.75, 0.85, 0.92, 1.00]
    cap_frac = min(1.0, max_pin_mib / expert_mib)
    if 0.10 < cap_frac < 0.99 and all(abs(cap_frac - f) > 0.03 for f in fracs):
        fracs.append(cap_frac)
    fracs = sorted(set(fracs))

    sorted_layers: List[Tuple[List[float], List[float], float]] = []
    for il in sorted(scores.keys()):
        d = scores[il]
        tot = sum(d.values())
        if tot <= 0:
            continue
        by_freq = sorted(d.values(), reverse=True)
        by_idx = [d.get(e, 0.0) for e in range(n_expert)]
        sorted_layers.append((by_freq, by_idx, tot))

    rows: List[dict] = []
    for f in fracs:
        k = max(1, min(n_expert, int(round(f * n_expert))))
        pin_mib = int(math.ceil(expert_mib * (k / n_expert) / 1024.0) * 1024)
        pin_mib = min(pin_mib, int(math.ceil(expert_mib / 256.0) * 256))
        perm_covs = [sum(bf[:k]) / tot for bf, _, tot in sorted_layers]
        raw_covs = [sum(bi[:k]) / tot for _, bi, tot in sorted_layers]
        perm_pct = 100.0 * sum(perm_covs) / len(perm_covs)
        raw_pct = 100.0 * sum(raw_covs) / len(raw_covs)
        rows.append({
            "frac": round(k / n_expert, 3),
            "k_pinned": k,
            "n_expert": n_expert,
            "pin_mib": pin_mib,
            "ram_pct": round(100.0 * pin_mib / ram_total_mib, 1) if ram_total_mib > 0 else 0.0,
            "perm_cov_pct": round(perm_pct, 2),
            "raw_cov_pct": round(raw_pct, 2),
            "within_cap": pin_mib <= max_pin_mib + 512,
        })

    # Choose knee within max_pin_mib: smallest pin bucket within 1.5% coverage of the best allowed bucket
    eligible = [r for r in rows if r["within_cap"]]
    if not eligible:
        rec_pin = max(1024, (max_pin_mib // 1024) * 1024)
    else:
        best_cov = max(r["perm_cov_pct"] for r in eligible)
        # Prefer full experts if it fits within cap and coverage gain > 1.5%
        knee = next((r for r in eligible if r["perm_cov_pct"] >= best_cov - 1.5), eligible[-1])
        rec_pin = min(knee["pin_mib"], max_pin_mib)
        rec_pin = max(1024, int(round(rec_pin / 1024.0)) * 1024)
    return rows, rec_pin


# ---------------------------------------------------------------------------
# Server Runner & Log Parser
# ---------------------------------------------------------------------------

def find_server_bin(explicit: Optional[str]) -> str:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            sys.exit(f"llama-server binary not found: {p}")
        return str(p)
    default_bin = REPO_ROOT / "build" / "bin" / "llama-server"
    if default_bin.is_file():
        return str(default_bin)
    import shutil
    found = shutil.which("llama-server")
    if found:
        return found
    sys.exit(f"llama-server not found at {default_bin} or in PATH; pass --server")


def pick_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = ""
            if log_path.is_file():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-25:])
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}); tail of {log_path}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy within {timeout}s (see {log_path})")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(STOP_SIGNAL)
        proc.wait(timeout=60)
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait()


def stream_chat(
    port: int,
    messages: List[dict],
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    cache_prompt: bool = True,
    timeout: int = 360,
) -> dict:
    payload = {
        "model": "calibrate",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    text: List[str] = []
    timings: dict = {}
    t_last: Optional[float] = None
    chunk_gaps_ms: List[float] = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "timings" in obj:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                tok = delta.get("content") or delta.get("reasoning_content") or ""
                if tok:
                    now = time.perf_counter()
                    if t_last is not None:
                        chunk_gaps_ms.append((now - t_last) * 1000.0)
                    t_last = now
                    text.append(tok)

    # Filter sub-0.5ms same-step speculative burst flushes when computing step p99
    step_gaps = [g for g in chunk_gaps_ms if g >= 0.5]
    step_gaps.sort()
    p50 = step_gaps[len(step_gaps) // 2] if step_gaps else 0.0
    p99 = step_gaps[min(len(step_gaps) - 1, int(0.99 * len(step_gaps)))] if step_gaps else 0.0
    stalls_250 = sum(1 for g in step_gaps if g >= 250.0)

    return {
        "text": "".join(text),
        "pp_n": int(timings.get("prompt_n", 0)),
        "pp_tps": float(timings.get("prompt_per_second", 0.0)),
        "pp_ms": float(timings.get("prompt_ms", 0.0)),
        "tg_n": int(timings.get("predicted_n", 0)),
        "tg_tps": float(timings.get("predicted_per_second", 0.0)),
        "tg_ms": float(timings.get("predicted_ms", 0.0)),
        "p50_ms": round(p50, 2),
        "p99_ms": round(p99, 2),
        "stalls_250ms": stalls_250,
    }


def parse_server_log(log_text: str) -> dict:
    info: Dict[str, Any] = {
        "moe_cache_mib": 0.0,
        "host_experts_mib": 0.0,
        "compute_buf_mib": 0.0,
        "kv_buf_mib": 0.0,
        "prefix_pinned_k": 0,
        "prefix_pinned_n": 0,
        "decode_hits": 0,
        "decode_misses": 0,
        "decode_cpu": 0,
        "decode_hit_rate": 0.0,
        "decode_up_mib": 0.0,
        "prefill_d2d_experts": 0,
        "prefill_d2d_mib": 0.0,
        "staged_mib": 0.0,
        "borrow_layers": 0,
        "borrow_slots": 0,
        "borrow_clobbers": 0,
        "borrow_kept": 0,
        "borrow_evicted": 0,
        "tail_cpu_experts": 0,
    }

    for m in re.finditer(r"MoE cache size =\s+([0-9.]+) MiB for ([0-9.]+) MiB of host experts", log_text):
        info["moe_cache_mib"] += float(m.group(1))
        info["host_experts_mib"] += float(m.group(2))

    m = re.search(r"CUDA0\s+compute buffer size =\s+([0-9.]+) MiB", log_text)
    if m:
        info["compute_buf_mib"] = float(m.group(1))

    kv_matches = re.findall(r"CUDA0\s+KV buffer size =\s+([0-9.]+) MiB", log_text)
    if kv_matches:
        info["kv_buf_mib"] = sum(float(x) for x in kv_matches)

    m = re.search(r"prefix-pinned (\d+)/(\d+) experts per layer", log_text)
    if m:
        info["prefix_pinned_k"] = int(m.group(1))
        info["prefix_pinned_n"] = int(m.group(2))

    for m in re.finditer(
        r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), "
        r"hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB",
        log_text,
    ):
        info["decode_hits"] += int(m.group(1))
        info["decode_misses"] += int(m.group(2))
        info["decode_cpu"] += int(m.group(3))
        info["decode_up_mib"] += float(m.group(5))
    tot = info["decode_hits"] + info["decode_misses"]
    if tot > 0:
        info["decode_hit_rate"] = round(100.0 * info["decode_hits"] / tot, 2)

    m = re.search(r"llama_moe_cache: large batches: (\d+) experts copied from the cache, ([0-9.]+) MiB", log_text)
    if m:
        info["prefill_d2d_experts"] = int(m.group(1))
        info["prefill_d2d_mib"] = float(m.group(2))

    m = re.search(r"llama_moe_cache: staged uploads: ([0-9.]+) MiB", log_text)
    if m:
        info["staged_mib"] = float(m.group(1))

    m = re.search(
        r"llama_moe_cache: \S+ compute buffer: (\d+) layers, (\d+) slots, filled \d+ times "
        r"\(preserve full=\d+ partial=\d+ clobber=(\d+), slots kept=(\d+) evicted=(\d+)\)",
        log_text,
    )
    if m:
        info["borrow_layers"] = int(m.group(1))
        info["borrow_slots"] = int(m.group(2))
        info["borrow_clobbers"] = int(m.group(3))
        info["borrow_kept"] = int(m.group(4))
        info["borrow_evicted"] = int(m.group(5))

    for m in re.finditer(r"tail=(\d+)exp/", log_text):
        info["tail_cpu_experts"] += int(m.group(1))

    return info


def build_server_args(
    server_bin: str,
    model: ModelInfo,
    port: int,
    ctx_size: int,
    np_slots: int,
    kvu: bool,
    ctk: str,
    ctv: str,
    ub: int,
    pin_mib: Optional[int],
    cpu_share: Optional[float],
    kv_tier_init: int,
    draft_n_max: Optional[int],
    extra_args: Sequence[str],
    include_mmproj: bool = False,
    fit_target_mib: int = 128,
) -> List[str]:
    args = [
        server_bin,
        "-m", model.entry_gguf,
        "-c", str(ctx_size),
        "-b", str(ub),
        "-ub", str(ub),
        "-ctk", ctk,
        "-ctv", ctv,
        "-np", str(np_slots),
        "--flash-attn", "on",
        "--fit", "off",
        "--cache-ram", "4096",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ]
    if kvu and np_slots > 1:
        args.append("-kvu")
    if model.has_swa:
        args += ["--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16"]
    if include_mmproj and model.mmproj_path:
        args += ["-mm", model.mmproj_path, "--mmproj-offload", "swap"]
    if model.regime == "moe-cached":
        args.append("--moe-cache-fit")
        if fit_target_mib > 0:
            args += ["--fit-target", str(fit_target_mib)]
        if cpu_share is not None:
            args += ["--moe-cache-cpu-share", f"{cpu_share:g}"]
        if pin_mib is not None and pin_mib > 0:
            args += ["--moe-cache-pin-mib", str(pin_mib)]
        if kv_tier_init > 0 and kv_tier_init < ctx_size:
            args += ["--kv-tier-init", str(kv_tier_init)]
    if model.drafter is not None:
        n_max = draft_n_max if draft_n_max is not None else (7 if model.drafter.spec_type == "draft-dflash2" else 2)
        args += [
            "-md", model.drafter.path,
            "--spec-type", f"{model.drafter.spec_type},ngram-mod",
            "--spec-draft-n-max", str(n_max),
            "--spec-draft-sampling", "probabilistic",
        ]
        if model.regime == "moe-cached":
            args += ["--spec-draft-n-ubatch", "512", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "7"]
    else:
        args += ["--spec-type", "ngram-mod"]
        if model.regime == "moe-cached":
            args += ["--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "7"]

    args += list(extra_args)
    return args


# ---------------------------------------------------------------------------
# Phase 1: Routing Profile Collection + Optional Pack/Permute
# ---------------------------------------------------------------------------

def collect_routing_trace(
    server_bin: str,
    model: ModelInfo,
    out_dir: Path,
    ctx_size: int,
    np_slots: int,
    kvu: bool,
    ctk: str,
    ctv: str,
    bootstrap_pin_mib: int,
    kv_tier_init: int,
    extra_args: Sequence[str],
    quick: bool,
    fit_target_mib: int = 128,
) -> Path:
    trace_path = out_dir / "profile.mct1"
    log_path = out_dir / "phase1_profile.log"
    if trace_path.is_file() and trace_path.stat().st_size > 1024:
        print(f"[phase1] Reusing existing routing trace: {trace_path}")
        return trace_path

    port = pick_free_port()
    ub = min(8192, ctx_size)
    args = build_server_args(
        server_bin=server_bin,
        model=model,
        port=port,
        ctx_size=ctx_size,
        np_slots=np_slots,
        kvu=kvu,
        ctk=ctk,
        ctv=ctv,
        ub=ub,
        pin_mib=bootstrap_pin_mib,
        cpu_share=0.75,
        kv_tier_init=kv_tier_init,
        draft_n_max=None,
        extra_args=extra_args,
        fit_target_mib=fit_target_mib,
    )
    env = os.environ.copy()
    env["LLAMA_MOE_CACHE_TRACE"] = str(trace_path)

    print(f"[phase1] Collecting MCT1 routing trace ({'quick' if quick else 'standard'} 4-domain workload)...")
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=NEW_GROUP)
    try:
        wait_health(port, proc, log_path)
        for domain, prompt, n_gen in PROFILE_PROMPTS:
            tok_target = max(64, n_gen // 2) if quick else n_gen
            r = stream_chat(
                port,
                [{"role": "user", "content": prompt}],
                max_tokens=tok_target,
                temperature=0.7,
                seed=101,
                cache_prompt=False,
            )
            print(
                f"  [trace:{domain:9s}] pp={r['pp_n']:5d} ({r['pp_tps']:6.0f} t/s) | "
                f"tg={r['tg_n']:3d} ({r['tg_tps']:5.1f} t/s)",
                flush=True,
            )
    finally:
        stop_server(proc)

    if not trace_path.is_file() or trace_path.stat().st_size < 64:
        raise RuntimeError(f"MCT1 trace was not written to {trace_path} (check {log_path})")
    return trace_path


def run_pack_or_permute(
    model: ModelInfo,
    trace_paths: Sequence[Path],
    pack_out: Path,
) -> Path:
    if model.is_ashlar and model.exclusive_blobs and not model.experts_permuted and model.bundle_dir:
        script = REPO_ROOT / "scripts" / "ashlar_permute.py"
        cmd = [
            sys.executable, str(script),
            "--src", model.bundle_dir,
            "--dst", str(pack_out),
            "--profile", *[str(p) for p in trace_paths],
        ]
    else:
        script = REPO_ROOT / "scripts" / "ashlar_pack.py"
        cmd = [
            sys.executable, str(script),
            model.entry_gguf,
            "-o", str(pack_out),
            "--exclusive-blobs",
            "--profile", *[str(p) for p in trace_paths],
        ]
        if model.mmproj_path:
            cmd += ["--mmproj", model.mmproj_path]
        if model.drafter:
            cmd += ["--drafter", model.drafter.path]

    print(f"[phase1] Running: {shlex.join(cmd)}")
    subprocess.run(cmd, check=True)
    return pack_out


# ---------------------------------------------------------------------------
# Phase 2: Hardware Micro-Sweep
# ---------------------------------------------------------------------------

def run_sweep_point(
    tag: str,
    server_bin: str,
    model: ModelInfo,
    out_dir: Path,
    ctx_size: int,
    np_slots: int,
    kvu: bool,
    ctk: str,
    ctv: str,
    ub: int,
    pin_mib: Optional[int],
    cpu_share: Optional[float],
    kv_tier_init: int,
    draft_n_max: Optional[int],
    extra_args: Sequence[str],
    quick: bool,
    stochastic_decode: bool = False,
    fit_target_mib: int = 128,
) -> dict:
    json_path = out_dir / f"sweep_{tag}.json"
    log_path = out_dir / f"sweep_{tag}.log"
    if json_path.is_file():
        res = json.loads(json_path.read_text(encoding="utf-8"))
        print(
            f"  [cached {tag}] pp_short={res['pp_short_tps']:.0f} pp_med={res['pp_med_tps']:.0f} "
            f"pp_long={res['pp_long_tps']:.0f} | tg={res['tg_tps']:.1f} t/s (p99={res['tg_p99_ms']:.0f}ms)"
        )
        return res

    port = pick_free_port()
    args = build_server_args(
        server_bin=server_bin,
        model=model,
        port=port,
        ctx_size=ctx_size,
        np_slots=np_slots,
        kvu=kvu,
        ctk=ctk,
        ctv=ctv,
        ub=ub,
        pin_mib=pin_mib,
        cpu_share=cpu_share,
        kv_tier_init=kv_tier_init,
        draft_n_max=draft_n_max,
        extra_args=extra_args,
        fit_target_mib=fit_target_mib,
    )
    env = os.environ.copy()
    env["LLAMA_PREFILL_PROFILE"] = "1"

    temp = 1.0 if stochastic_decode else 0.0
    n_gen_med = 80 if quick else 144
    n_gen_short = 96 if quick else 160
    long_reps = 110 if quick else 220  # ~8K vs ~16K tokens

    print(
        f"  [run {tag}] ub={ub} pin={pin_mib or 0} share={cpu_share if cpu_share is not None else '-'} "
        f"draft_n={draft_n_max if draft_n_max is not None else '-'} temp={temp:g} ...",
        flush=True,
    )
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=NEW_GROUP)
    try:
        wait_health(port, proc, log_path)
        messages: List[dict] = []

        # Turn 1: medium ~2.5K prompt + decode warmup
        messages.append({
            "role": "user",
            "content": "Summarize the key points and write a short C++ design checklist:\n\n" + (DOC_PARA * 32),
        })
        r_t1 = stream_chat(port, messages, max_tokens=n_gen_med, temperature=temp, seed=42, cache_prompt=True)
        messages.append({"role": "assistant", "content": r_t1["text"]})

        # Turn 2: short ~200t chat turn + primary decode tg / p99 measurement
        messages.append({
            "role": "user",
            "content": (
                "Now list 5 concrete edge cases when two concurrent requests interleave short prefill "
                "turns with speculative decoding, and explain how each impacts p99 latency."
            ),
        })
        r_t2 = stream_chat(port, messages, max_tokens=n_gen_short, temperature=temp, seed=43, cache_prompt=True)
        messages.append({"role": "assistant", "content": r_t2["text"]})

        # Turn 3: medium ~2K code paste + decode
        messages.append({
            "role": "user",
            "content": "Refactor this lock-free ring buffer to support batched push/pop cleanly:\n\n" + (CODE_BLOCK * 10),
        })
        r_t3 = stream_chat(port, messages, max_tokens=n_gen_med, temperature=temp, seed=44, cache_prompt=True)

        # Turn 4: fresh long prompt (~8K quick / ~16K standard) without prompt cache
        r_long = stream_chat(
            port,
            [{"role": "user", "content": "Extract the top 5 engineering risks from this specification:\n\n" + (DOC_PARA * long_reps)}],
            max_tokens=32,
            temperature=0.0,
            seed=45,
            cache_prompt=False,
        )
    finally:
        stop_server(proc)

    log_stats = parse_server_log(log_path.read_text(encoding="utf-8", errors="replace"))
    tot_tg_n = r_t1["tg_n"] + r_t2["tg_n"] + r_t3["tg_n"]
    tot_tg_ms = r_t1["tg_ms"] + r_t2["tg_ms"] + r_t3["tg_ms"]
    avg_tg_tps = (1000.0 * tot_tg_n / tot_tg_ms) if tot_tg_ms > 0 else r_t2["tg_tps"]
    # Measure warm-cache decode tail latency on turns 2 & 3 (turn 1 warms CUDA graphs & cache)
    max_p99 = max(r_t2["p99_ms"], r_t3["p99_ms"])
    tot_stalls = r_t2["stalls_250ms"] + r_t3["stalls_250ms"]

    res = {
        "tag": tag,
        "ub": ub,
        "pin_mib": pin_mib,
        "cpu_share": cpu_share,
        "draft_n_max": draft_n_max,
        "temp": temp,
        "pp_short_n": r_t2["pp_n"],
        "pp_short_tps": round(r_t2["pp_tps"], 1),
        "pp_med_n": r_t3["pp_n"],
        "pp_med_tps": round(r_t3["pp_tps"], 1),
        "pp_long_n": r_long["pp_n"],
        "pp_long_tps": round(r_long["pp_tps"], 1),
        "tg_n": tot_tg_n,
        "tg_tps": round(avg_tg_tps, 2),
        "tg_turn2_tps": round(r_t2["tg_tps"], 2),
        "tg_p99_ms": round(max_p99, 1),
        "stalls_250ms": tot_stalls,
        "log": log_stats,
    }
    json_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"    -> pp_short={res['pp_short_tps']:.0f} pp_med={res['pp_med_tps']:.0f} "
        f"pp_long={res['pp_long_tps']:.0f} t/s | tg={res['tg_tps']:.1f} t/s "
        f"(p99={res['tg_p99_ms']:.0f}ms, stalls={tot_stalls}) | "
        f"moe_vram={log_stats['moe_cache_mib']:.0f} MiB hit={log_stats['decode_hit_rate']:.1f}%",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Formatting & Config Generation
# ---------------------------------------------------------------------------

def render_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    srows = [[str(c) for c in r] for r in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in srows)) for i, h in enumerate(headers)]
    lines = [
        "  " + "  ".join(str(h).rjust(w) for h, w in zip(headers, widths)),
        "  " + "  ".join("-" * w for w in widths),
    ]
    for r in srows:
        lines.append("  " + "  ".join(c.rjust(w) for c, w in zip(r, widths)))
    return "\n".join(lines)


def build_config_snippet(
    section_name: str,
    model: ModelInfo,
    ctx_size: int,
    np_slots: int,
    kvu: bool,
    ctk: str,
    ctv: str,
    best_ub: int,
    rec_pin_mib: Optional[int],
    best_share: Optional[float],
    kv_tier_init: int,
    best_draft_n: Optional[int],
    best_metrics: Optional[dict],
    fit_target_mib: int = 128,
) -> str:
    lines = [f"[{section_name}]"]
    if best_metrics:
        lg = best_metrics.get("log", {})
        lines.append(
            f"; Calibrated: pp_short={best_metrics['pp_short_tps']:.0f} t/s, "
            f"pp_med={best_metrics['pp_med_tps']:.0f} t/s, pp_long={best_metrics['pp_long_tps']:.0f} t/s, "
            f"tg={best_metrics['tg_tps']:.1f} t/s (p99={best_metrics['tg_p99_ms']:.0f} ms)"
            + (f", moe_vram={lg.get('moe_cache_mib', 0):.0f} MiB, hit={lg.get('decode_hit_rate', 0):.1f}%"
               if model.regime == "moe-cached" else "")
        )
    lines.append(f"a = {section_name}")
    lines.append(f"m = {model.entry_gguf}")
    if model.mmproj_path:
        lines.append(f"mm = {model.mmproj_path}")
    if model.drafter:
        lines.append(f"md = {model.drafter.path}")

    lines.append(f"ctx-size = {ctx_size}")
    if model.regime == "moe-cached":
        lines.append(f"b = {best_ub}")
        lines.append(f"ub = {best_ub}")
    lines.append(f"ctk = {ctk}")
    lines.append(f"ctv = {ctv}")
    if model.has_swa:
        lines.append("cache-type-k-swa = f16")
        lines.append("cache-type-v-swa = f16")
    lines.append(f"np = {np_slots}")
    if kvu and np_slots > 1:
        lines.append("kvu = true")
    if model.regime == "moe-cached":
        if kv_tier_init > 0 and kv_tier_init < ctx_size:
            lines.append(f"kv-tier-init = {kv_tier_init}")
        lines.append("fit = off")
        lines.append("moe-cache-fit = true")
        if fit_target_mib > 0:
            lines.append(f"fitt = {fit_target_mib}")
        if best_share is not None:
            lines.append(f"moe-cache-cpu-share = {best_share:g}")
        if rec_pin_mib is not None and rec_pin_mib > 0:
            note = "permuted prefix-pin" if model.experts_permuted else "partial RAM pin"
            lines.append(f"moe-cache-pin-mib = {rec_pin_mib} ; {note}")
        lines.append("cache-ram = 4096")
    else:
        lines.append("fit = off")

    if model.mmproj_path:
        lines.append("mmproj-offload = swap")

    if model.drafter:
        lines.append(f"spec-type = {model.drafter.spec_type},ngram-mod")
        n_max = best_draft_n if best_draft_n is not None else (7 if model.drafter.spec_type == "draft-dflash2" else 2)
        lines.append(f"spec-draft-n-max = {n_max}")
        if model.regime == "moe-cached":
            lines.append("spec-draft-n-ubatch = 512")
            lines.append("spec-ngram-mod-n-min = 4")
            lines.append("spec-ngram-mod-n-max = 7")
        lines.append("spec-draft-sampling = probabilistic")
    elif model.regime == "moe-cached":
        lines.append("spec-type = ngram-mod")
        lines.append("spec-ngram-mod-n-min = 4")
        lines.append("spec-ngram-mod-n-max = 7")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Calibration Orchestrator
# ---------------------------------------------------------------------------

def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Calibrate new models/quants (GGUF or .ashlar) and emit a tuned config.ini section",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-m", "--model", required=True, help="Model GGUF (first shard or single file) or .ashlar/ directory")
    ap.add_argument("-mm", "--mmproj", default=None, help="Optional mmproj GGUF (auto-detected inside .ashlar/)")
    ap.add_argument("-md", "--drafter", default=None, help="Optional external MTP / DFlash2 drafter GGUF (auto-detected inside .ashlar/)")
    ap.add_argument("--server", default=None, help="Path to llama-server binary (default: build/bin/llama-server)")
    ap.add_argument("--ctx-size", type=int, default=None, help="Target ctx-size (default: min(262144, model context_length))")
    ap.add_argument("--np", type=int, default=2, help="Parallel slots -np (default: 2)")
    ap.add_argument("--no-kvu", action="store_true", help="Disable unified KV pool (-kvu)")
    ap.add_argument("--ctk", default="q8_0", help="KV cache K type (default: q8_0)")
    ap.add_argument("--ctv", default="q8_0", help="KV cache V type (default: q8_0)")
    ap.add_argument("--kv-tier-init", type=int, default=-1, help="Initial KV tier cells (-1 = auto: 65536 if MoE & ctx>=131072, 0 = off)")
    ap.add_argument("--fit-target", type=int, default=128, help="Free VRAM headroom MiB for --moe-cache-fit (default: 128)")
    ap.add_argument("--max-pin-mib", type=int, default=0, help="Max host RAM MiB to pin for MoE experts (0 = auto ~65%% RAM)")
    ap.add_argument("--pack-out", default=None, help="Optional output .ashlar/ directory to pack+permute after Phase 1 before running Phase 2")
    ap.add_argument("--profile", nargs="+", default=None, help="Reuse existing MCT1/MCWP1 routing profile(s) instead of running Phase 1 trace")
    ap.add_argument("--skip-profile", action="store_true", help="Skip Phase 1 routing trace collection (useful for already-permuted bundles)")
    ap.add_argument("--skip-sweep", action="store_true", help="Stop after Phase 1 (inspection + coverage curve + optional pack)")
    ap.add_argument("--ub-grid", default="8192,16384,32768", help="Comma-separated ubatch sizes to sweep on MoE models (default: 8192,16384,32768)")
    ap.add_argument("--share-grid", default="0.5,0.75,0.85", help="Comma-separated --moe-cache-cpu-share values to sweep (default: 0.5,0.75,0.85)")
    ap.add_argument("--draft-n-grid", default=None, help="Comma-separated --spec-draft-n-max values to sweep when -md is present")
    ap.add_argument("--out", default=None, help="Calibration output directory (default: ./ashlar-calibrate-<model>)")
    ap.add_argument("--name", default=None, help="Section name for config.ini snippet (default: derived from model)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra argument forwarded to llama-server (repeatable)")
    ap.add_argument("--quick", action="store_true", help="Faster smoke calibration with shorter prompts and fewer tokens")
    ap.add_argument("--dry-run", action="store_true", help="Inspect hardware + model and print calibration plan without starting llama-server")
    args = ap.parse_args()

    hw = detect_hardware()
    model = inspect_model(args.model, args.mmproj, args.drafter, hw)

    ctx_size = args.ctx_size if args.ctx_size is not None else min(262144, max(32768, model.context_length))
    kvu = not args.no_kvu
    kv_tier_init = args.kv_tier_init
    if kv_tier_init < 0:
        kv_tier_init = 65536 if (model.regime == "moe-cached" and ctx_size >= 131072) else 0

    default_ram_cap = max(4096, int(0.65 * hw.ram_total_mib)) if hw.ram_total_mib > 0 else 32768
    # Keep at least 12 GiB free for OS/apps/KV unless user overrides --max-pin-mib
    if hw.ram_total_mib > 16384:
        default_ram_cap = min(default_ram_cap, hw.ram_total_mib - 12288)
    max_pin_mib = args.max_pin_mib if args.max_pin_mib > 0 else min(int(math.ceil(model.expert_mib / 1024.0) * 1024) or default_ram_cap, default_ram_cap)
    max_pin_mib = max(2048, (max_pin_mib // 1024) * 1024)

    stem = (Path(model.bundle_dir).name if model.bundle_dir else Path(model.entry_gguf).stem)
    stem = re.sub(r"\.ashlar$", "", stem)
    stem = re.sub(r"-00001-of-\d+$", "", stem)
    section_name = args.name or stem
    out_dir = Path(args.out).expanduser().resolve() if args.out else Path.cwd() / f"ashlar-calibrate-{stem}"

    ub_grid = sorted({u for u in parse_int_list(args.ub_grid) if 512 <= u <= ctx_size}) or [min(8192, ctx_size)]
    share_grid = parse_float_list(args.share_grid)
    if not hw.has_avx512 and 0.0 not in share_grid and not args.share_grid:
        share_grid = [0.0, 0.5, 0.75]

    if args.draft_n_grid:
        draft_n_grid = parse_int_list(args.draft_n_grid)
    elif model.drafter:
        draft_n_grid = [5, 7, 9] if model.drafter.spec_type == "draft-dflash2" else [2, 3, 4]
    else:
        draft_n_grid = []

    # --- Header Summary ---
    print("=== Ashlar Calibration Plan ===")
    print(f"Hardware : GPU={hw.gpu_name} ({hw.gpu_vram_free_mib}/{hw.gpu_vram_total_mib} MiB free) | "
          f"RAM={hw.ram_avail_mib}/{hw.ram_total_mib} MiB avail | "
          f"CPU={hw.cpu_cores}t AVX-512={'VNNI' if hw.has_avx512_vnni else ('yes' if hw.has_avx512 else 'no')}")
    print(f"Model    : {section_name} | arch={model.arch} layers={model.block_count} ctx_max={model.context_length}")
    print(f"Format   : {'ashlar' if model.is_ashlar else 'plain-gguf'}"
          f"{' (1-DMA blobs)' if model.exclusive_blobs else ''}"
          f"{' (permuted=1)' if model.experts_permuted else ''}"
          f" | regime={model.regime}")
    if model.expert_count > 0:
        tail_ok = model.is_2mat_moe and model.expert_qtype == "MXFP4" and hw.has_avx512_vnni
        print(f"MoE      : {model.n_moe_layers} MoE layers x {model.expert_count} experts (top-{model.expert_used_count}), "
              f"qtype={model.expert_qtype} ({'2-mat' if model.is_2mat_moe else '3-mat'}), "
              f"dense={model.dense_mib / 1024:.2f} GiB, experts={model.expert_mib / 1024:.2f} GiB")
        print(f"Auto-On  : CRF admission=1.25, HWM borrow preserve=on, ngram clamp=on, "
              f"hybrid prefill tail={'ACTIVE (unpin=64, pin=12)' if tail_ok else 'off (non-MXFP4/2-mat or no AVX-512)'}")
    else:
        print(f"Dense    : weights={model.dense_mib / 1024:.2f} GiB"
              + (f", SWA window={model.swa_window} (recommend f16 SWA KV)" if model.has_swa else ""))
    if model.mmproj_path:
        print(f"mmproj   : {model.mmproj_path} (recommended: mmproj-offload = swap)")
    if model.drafter:
        print(f"Drafter  : {model.drafter.path} ({model.drafter.spec_type}, {model.drafter.size_mib:.0f} MiB, "
              f"{'lightweight screening head' if model.drafter.is_screening_head else 'shared target output.weight'})")
    print(f"Target   : ctx={ctx_size} np={args.np} kvu={kvu} kv={args.ctk}/{args.ctv} "
          f"kv-tier-init={kv_tier_init} max-pin-mib={max_pin_mib if model.regime == 'moe-cached' else 0}")

    if args.dry_run:
        print("\n[dry-run] Phases that would execute:")
        if model.regime == "moe-cached":
            if args.profile:
                print(f"  Phase 1: Load existing profile(s): {', '.join(args.profile)} -> compute Pin-RAM coverage curve")
            elif args.skip_profile:
                print(f"  Phase 1: Skipped (--skip-profile); using pin_mib={max_pin_mib}")
            else:
                print(f"  Phase 1: Collect MCT1 trace (4 domains) -> compute Pin-RAM coverage curve")
            if args.pack_out:
                print(f"  Pack   : Build permuted 1-DMA .ashlar bundle at {args.pack_out}")
            if not args.skip_sweep:
                print(f"  Phase 2A: ub sweep = {ub_grid}")
                print(f"  Phase 2B: moe-cache-cpu-share sweep = {share_grid}")
        else:
            if not args.skip_sweep:
                print("  Phase 2A: Baseline multi-turn + long-prompt benchmark")
        if draft_n_grid and not args.skip_sweep:
            print(f"  Phase 2C: spec-draft-n-max sweep = {draft_n_grid} (stochastic temp=1.0)")
        print(f"  Phase 3 : Write report + config_snippet.ini into {out_dir}")
        return

    server_bin = find_server_bin(args.server)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: Profile & Coverage Curve (MoE-cached only) ---
    pin_curve: List[dict] = []
    rec_pin_mib: Optional[int] = None
    trace_paths: List[Path] = []

    if model.regime == "moe-cached":
        rec_pin_mib = max_pin_mib
        if args.profile:
            trace_paths = [Path(p).expanduser().resolve() for p in args.profile]
        elif not args.skip_profile:
            tp = collect_routing_trace(
                server_bin=server_bin,
                model=model,
                out_dir=out_dir,
                ctx_size=ctx_size,
                np_slots=args.np,
                kvu=kvu,
                ctk=args.ctk,
                ctv=args.ctv,
                bootstrap_pin_mib=max_pin_mib,
                kv_tier_init=kv_tier_init,
                extra_args=args.extra_arg,
                quick=args.quick,
                fit_target_mib=args.fit_target,
            )
            trace_paths = [tp]

        if trace_paths:
            ne, nu, scores, min_toks = load_routing_scores(trace_paths)
            pin_curve, rec_pin_mib = compute_pin_curve(
                scores=scores,
                n_expert=ne or model.expert_count,
                expert_mib=model.expert_mib,
                ram_total_mib=hw.ram_total_mib,
                max_pin_mib=max_pin_mib,
            )
            print(f"\n=== Phase 1: Pin-RAM vs Route Coverage ({min_toks} min routed tokens/layer) ===")
            if pin_curve:
                print(render_table(
                    ["Pin MiB", "% RAM", "Pinned/L", "Permuted Cov", "Unpermuted Cov", "Fits Cap"],
                    [
                        [
                            r["pin_mib"],
                            f"{r['ram_pct']:.1f}%",
                            f"{r['k_pinned']}/{r['n_expert']}",
                            f"{r['perm_cov_pct']:.1f}%",
                            f"{r['raw_cov_pct']:.1f}%",
                            "yes" if r["within_cap"] else "no",
                        ]
                        for r in pin_curve
                    ],
                ))
            print(f"Recommended --moe-cache-pin-mib = {rec_pin_mib} (cap={max_pin_mib})")

            if args.pack_out:
                pack_dir = Path(args.pack_out).expanduser().resolve()
                run_pack_or_permute(model, trace_paths, pack_dir)
                model = inspect_model(str(pack_dir), args.mmproj, args.drafter, hw)
            elif not model.experts_permuted and rec_pin_mib < int(model.expert_mib * 0.95):
                pack_hint = (
                    f"{REPO_ROOT / 'scripts' / 'ashlar_pack.py'} {shlex.quote(model.entry_gguf)} "
                    f"-o {shlex.quote(str(Path(model.entry_gguf).with_suffix('.ashlar')))} "
                    f"--exclusive-blobs --profile {shlex.quote(str(trace_paths[0]))}"
                )
                print(f"[tip] Partial-RAM pinning benefits strongly from hot-expert permutation + 1-DMA blobs:")
                print(f"      {pack_hint}")

    if args.skip_sweep:
        snippet = build_config_snippet(
            section_name=section_name,
            model=model,
            ctx_size=ctx_size,
            np_slots=args.np,
            kvu=kvu,
            ctk=args.ctk,
            ctv=args.ctv,
            best_ub=ub_grid[-1],
            rec_pin_mib=rec_pin_mib,
            best_share=0.75 if model.regime == "moe-cached" else None,
            kv_tier_init=kv_tier_init,
            best_draft_n=draft_n_grid[0] if draft_n_grid else None,
            best_metrics=None,
            fit_target_mib=args.fit_target,
        )
        (out_dir / "config_snippet.ini").write_text(snippet, encoding="utf-8")
        print("\n=== Recommended config.ini (Phase 1 only) ===\n" + snippet)
        return

    # --- Phase 2: Hardware Sweeps ---
    print("\n=== Phase 2: Hardware Micro-Sweep ===")
    sweep_results: Dict[str, List[dict]] = {"ub": [], "share": [], "draft_n": []}
    best_ub = ub_grid[-1] if model.regime == "moe-cached" else 2048
    best_share: Optional[float] = (0.75 if 0.75 in share_grid else share_grid[0]) if model.regime == "moe-cached" else None
    best_draft_n: Optional[int] = (7 if model.drafter.spec_type == "draft-dflash2" else 2) if model.drafter else None
    best_metrics: Optional[dict] = None

    if model.regime == "moe-cached":
        # 2A: ubatch sweep
        print(f"\n[phase2A] Sweeping ub = {ub_grid} (pin={rec_pin_mib}, share={best_share:g})")
        ub_runs: List[dict] = []
        for ub in ub_grid:
            try:
                r = run_sweep_point(
                    tag=f"ub{ub}_s{best_share:g}",
                    server_bin=server_bin,
                    model=model,
                    out_dir=out_dir,
                    ctx_size=ctx_size,
                    np_slots=args.np,
                    kvu=kvu,
                    ctk=args.ctk,
                    ctv=args.ctv,
                    ub=ub,
                    pin_mib=rec_pin_mib,
                    cpu_share=best_share,
                    kv_tier_init=kv_tier_init,
                    draft_n_max=best_draft_n,
                    extra_args=args.extra_arg,
                    quick=args.quick,
                    fit_target_mib=args.fit_target,
                )
                ub_runs.append(r)
            except Exception as e:
                print(f"  [warn] ub={ub} failed (likely VRAM OOM): {e}")
        if not ub_runs:
            sys.exit("All ub sweep runs failed; check logs in " + str(out_dir))
        sweep_results["ub"] = ub_runs

        # Pick best ub: maximize geomean(pp_med, pp_long) among runs within 4% of best decode tg
        best_tg_ub = max(r["tg_tps"] for r in ub_runs)
        viable_ub = [r for r in ub_runs if r["tg_tps"] >= 0.96 * best_tg_ub] or ub_runs
        winner_ub = max(viable_ub, key=lambda r: math.sqrt(max(1.0, r["pp_med_tps"]) * max(1.0, r["pp_long_tps"])))
        best_ub = int(winner_ub["ub"])
        best_metrics = winner_ub

        # 2B: cpu-share sweep (reuse winning ub's run if share already tested)
        print(f"\n[phase2B] Sweeping moe-cache-cpu-share = {share_grid} (ub={best_ub}, pin={rec_pin_mib})")
        share_runs: List[dict] = []
        for sh in share_grid:
            if abs(sh - (best_share or 0.0)) < 1e-6:
                share_runs.append(winner_ub)
                continue
            r = run_sweep_point(
                tag=f"ub{best_ub}_s{sh:g}",
                server_bin=server_bin,
                model=model,
                out_dir=out_dir,
                ctx_size=ctx_size,
                np_slots=args.np,
                kvu=kvu,
                ctk=args.ctk,
                ctv=args.ctv,
                ub=best_ub,
                pin_mib=rec_pin_mib,
                cpu_share=sh,
                kv_tier_init=kv_tier_init,
                draft_n_max=best_draft_n,
                extra_args=args.extra_arg,
                quick=args.quick,
                fit_target_mib=args.fit_target,
            )
            share_runs.append(r)
        sweep_results["share"] = share_runs
        # Pick highest decode tg (tie-break: lower p99)
        winner_sh = max(share_runs, key=lambda r: (r["tg_tps"], -r["tg_p99_ms"]))
        best_share = float(winner_sh["cpu_share"])
        best_metrics = winner_sh
    else:
        # Dense or full-VRAM MoE baseline
        print("\n[phase2A] Running baseline benchmark")
        base_r = run_sweep_point(
            tag="baseline",
            server_bin=server_bin,
            model=model,
            out_dir=out_dir,
            ctx_size=ctx_size,
            np_slots=args.np,
            kvu=kvu,
            ctk=args.ctk,
            ctv=args.ctv,
            ub=best_ub,
            pin_mib=None,
            cpu_share=None,
            kv_tier_init=0,
            draft_n_max=best_draft_n,
            extra_args=args.extra_arg,
            quick=args.quick,
        )
        sweep_results["ub"] = [base_r]
        best_metrics = base_r

    # 2C: drafter spec-draft-n-max sweep (stochastic temp=1.0 so probabilistic draft sampling is tested realistically)
    if model.drafter and len(draft_n_grid) > 1:
        print(f"\n[phase2C] Sweeping spec-draft-n-max = {draft_n_grid} (stochastic temp=1.0, probabilistic draft)")
        draft_runs: List[dict] = []
        for dn in draft_n_grid:
            r = run_sweep_point(
                tag=f"draft_n{dn}",
                server_bin=server_bin,
                model=model,
                out_dir=out_dir,
                ctx_size=ctx_size,
                np_slots=args.np,
                kvu=kvu,
                ctk=args.ctk,
                ctv=args.ctv,
                ub=best_ub,
                pin_mib=rec_pin_mib,
                cpu_share=best_share,
                kv_tier_init=kv_tier_init,
                draft_n_max=dn,
                extra_args=args.extra_arg,
                quick=args.quick,
                stochastic_decode=True,
                fit_target_mib=args.fit_target,
            )
            draft_runs.append(r)
        sweep_results["draft_n"] = draft_runs
        winner_dn = max(draft_runs, key=lambda r: (r["tg_tps"], -r["tg_p99_ms"]))
        best_draft_n = int(winner_dn["draft_n_max"])

    # --- Phase 3: Summary Report & config.ini ---
    print("\n=== Phase 3: Calibration Summary ===")
    if sweep_results["ub"] and model.regime == "moe-cached":
        print("\n[ub sweep]")
        print(render_table(
            ["ub", "pp_short", "pp_med", "pp_long", "tg t/s", "p99 ms", "MoE VRAM", "Borrow", "Clobber"],
            [
                [
                    f"{r['ub']}{'*' if r['ub'] == best_ub else ''}",
                    f"{r['pp_short_tps']:.0f}",
                    f"{r['pp_med_tps']:.0f}",
                    f"{r['pp_long_tps']:.0f}",
                    f"{r['tg_tps']:.1f}",
                    f"{r['tg_p99_ms']:.0f}",
                    f"{r['log']['moe_cache_mib']:.0f} MiB",
                    f"{r['log']['borrow_layers']}L/{r['log']['borrow_slots']}s",
                    r["log"]["borrow_clobbers"],
                ]
                for r in sweep_results["ub"]
            ],
        ))

    if sweep_results["share"]:
        print("\n[moe-cache-cpu-share sweep]")
        print(render_table(
            ["share", "tg t/s", "p99 ms", "stalls", "hit %", "dec up MiB", "prefill D2D"],
            [
                [
                    f"{r['cpu_share']:g}{'*' if best_share is not None and abs(r['cpu_share'] - best_share) < 1e-6 else ''}",
                    f"{r['tg_tps']:.1f}",
                    f"{r['tg_p99_ms']:.0f}",
                    r["stalls_250ms"],
                    f"{r['log']['decode_hit_rate']:.1f}%",
                    f"{r['log']['decode_up_mib']:.0f}",
                    f"{r['log']['prefill_d2d_mib']:.0f} MiB",
                ]
                for r in sweep_results["share"]
            ],
        ))

    if sweep_results["draft_n"]:
        print("\n[spec-draft-n-max sweep (temp=1.0)]")
        print(render_table(
            ["draft-n-max", "tg t/s", "p99 ms", "stalls"],
            [
                [
                    f"{r['draft_n_max']}{'*' if r['draft_n_max'] == best_draft_n else ''}",
                    f"{r['tg_tps']:.1f}",
                    f"{r['tg_p99_ms']:.0f}",
                    r["stalls_250ms"],
                ]
                for r in sweep_results["draft_n"]
            ],
        ))

    snippet = build_config_snippet(
        section_name=section_name,
        model=model,
        ctx_size=ctx_size,
        np_slots=args.np,
        kvu=kvu,
        ctk=args.ctk,
        ctv=args.ctv,
        best_ub=best_ub,
        rec_pin_mib=rec_pin_mib,
        best_share=best_share,
        kv_tier_init=kv_tier_init,
        best_draft_n=best_draft_n,
        best_metrics=best_metrics,
        fit_target_mib=args.fit_target,
    )

    report = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": asdict(hw),
        "model": asdict(model),
        "recommended": {
            "section": section_name,
            "ctx_size": ctx_size,
            "np": args.np,
            "kvu": kvu,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "ub": best_ub,
            "moe_cache_pin_mib": rec_pin_mib,
            "moe_cache_cpu_share": best_share,
            "fit_target_mib": args.fit_target if model.regime == "moe-cached" else None,
            "kv_tier_init": kv_tier_init,
            "spec_draft_n_max": best_draft_n,
        },
        "pin_curve": pin_curve,
        "sweeps": sweep_results,
        "config_ini": snippet,
    }
    report_path = out_dir / "calibration_report.json"
    snippet_path = out_dir / "config_snippet.ini"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    snippet_path.write_text(snippet, encoding="utf-8")

    print("\n=== Ready-to-Paste config.ini Section ===\n")
    print(snippet)
    print(f"[saved] {snippet_path}")
    print(f"[saved] {report_path}")


if __name__ == "__main__":
    main()
