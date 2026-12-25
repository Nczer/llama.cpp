#!/usr/bin/env python3
"""
ashlar_pack.py — Build versatile .ashlar/ GGUF bundles for llama.cpp (MoE + dense).

Creates a self-contained <name>.ashlar/ folder:
  Standard mode (default, 100% compatible with stock llama.cpp & Nczer/llama.cpp):
    - model-00001-of-0000N.gguf : Tier 1 — Hot dense trunk (VRAM), forward-pass ordered
    - model-00002-of-0000N.gguf : Tier 2 — Routed FFN experts (optional MCWP1-permuted)
    - model-00003-of-0000N.gguf : Tier 3 — Cold streaming tables (per_layer_token_embd / unstripped nextn)

  Exclusive-blob mode (--exclusive-blobs, 1x disk space, requires Ashlar-patched Nczer/llama.cpp):
    - model-00001-of-0000N.gguf : Tier 1 — Hot dense trunk + GGUF metadata (no routed expert payloads)
    - model-00002-of-0000N.gguf : Tier 3 — Cold streaming tables (only if present)
    - model.experts.blobs       : Tier 2 — Contiguous [gate|up|down] (or [gate_up|down]) 1-DMA blobs
    - model.experts.layout      : Layer/projection byte offsets & types (# ashlar experts v1)

  Dense models (expert_count == 0, e.g. Qwen3.8-27B):
    - Automatically emit a single forward-pass-ordered, page/hugepage-aligned model.gguf.
"""

import argparse
import datetime as dt
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_GGUF_PY = Path(__file__).resolve().parent.parent / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType


SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def lcm_int(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if a and b else max(a, b)


def pad_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def ggml_block_bytes(qtype: GGMLQuantizationType) -> int:
    _, type_size = gguf.GGML_QUANT_SIZES[qtype]
    return int(type_size)


def expand_shards(first_path: Path) -> List[Path]:
    m = SPLIT_RE.match(first_path.name)
    if not m:
        return [first_path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    paths = [first_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing shard: {p}")
    return paths


def load_mcwp1_profile(path: Path) -> Tuple[int, int, int, Dict[int, Dict[int, float]]]:
    """Parse Nczer/llama.cpp MCWP1 binary profile: 5sIIII + count * <iif (il, expert, crf)."""
    data = path.read_bytes()
    if len(data) < 21 or data[:5] != b"MCWP1":
        raise ValueError(f"{path}: not a valid MCWP1 profile")
    n_layers, n_expert, n_used, count = struct.unpack_from("<IIII", data, 5)
    expected = 21 + count * 12
    if len(data) < expected:
        raise ValueError(f"{path}: truncated MCWP1 ({len(data)} < {expected} bytes)")
    scores: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    off = 21
    for _ in range(count):
        il, exp_id, crf = struct.unpack_from("<iif", data, off)
        off += 12
        if 0 <= exp_id < n_expert:
            scores[il][exp_id] += float(crf)
    return n_layers, n_expert, n_used, scores


def load_mct1_trace(path: Path) -> Tuple[int, int, int, Dict[int, Dict[int, float]], Dict[int, int]]:
    """Parse LLAMA_MOE_CACHE_TRACE MCT1 binary trace into per-layer expert hit counts."""
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"{path}: not a valid MCT1 trace")
    pos = 4

    def take(fmt: str):
        nonlocal pos
        sz = struct.calcsize("<" + fmt)
        if pos + sz > len(data):
            raise ValueError(f"{path}: truncated MCT1 header at byte {pos}")
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += sz
        return v

    n_layer, n_expert_used, n_group = take("3I")
    n_expert = 0
    for _ in range(n_group):
        _, g_n_expert, n_layers = take("3I")
        if n_expert == 0:
            n_expert = g_n_expert
        elif g_n_expert != n_expert:
            raise ValueError(f"{path}: mixed n_expert across groups ({n_expert} vs {g_n_expert})")
        take(f"{n_layers}I")
        take("2d")
        take("3Q")
        (n_tensors,) = take("I")
        take(f"{n_tensors}Q")

    scores: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    toks_by_layer: Dict[int, int] = defaultdict(int)
    while pos + 12 <= len(data):
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        if n_ids < 0 or pos + 4 * n_ids > len(data):
            break
        ids = struct.unpack_from(f"<{n_ids}i", data, pos)
        pos += 4 * n_ids
        layer_scores = scores[il]
        for exp_id in ids:
            if 0 <= exp_id < n_expert:
                layer_scores[exp_id] += 1.0
        if n_used > 0:
            toks_by_layer[il] += n_ids // n_used
    return n_layer, n_expert, n_expert_used, scores, toks_by_layer


def load_routing_profiles(
    paths: List[Path], min_mct1_tokens: int = 1024
) -> Tuple[int, int, int, Dict[int, List[Tuple[int, float]]], str]:
    """Load and merge one or more MCWP1 profiles or MCT1 (LLAMA_MOE_CACHE_TRACE) traces."""
    merged: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
    toks_by_layer: Dict[int, int] = defaultdict(int)
    n_layers_ref = 0
    n_expert_ref = 0
    n_used_ref = 0
    saw_mct1 = False
    formats: List[str] = []

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Profile not found: {p}")
        magic = p.read_bytes()[:5]
        if magic == b"MCWP1":
            nl, ne, nu, sc = load_mcwp1_profile(p)
            fmt = "MCWP1"
        elif magic[:4] == b"MCT1":
            nl, ne, nu, sc, tk = load_mct1_trace(p)
            saw_mct1 = True
            for il, cnt in tk.items():
                toks_by_layer[il] += cnt
            fmt = "MCT1"
        else:
            raise ValueError(f"{p}: unsupported profile format (expected MCWP1 or MCT1 magic)")
        if n_expert_ref == 0:
            n_layers_ref, n_expert_ref, n_used_ref = nl, ne, nu
        elif ne != n_expert_ref:
            raise ValueError(f"{p}: n_expert={ne} != earlier profile n_expert={n_expert_ref}")
        for il, d in sc.items():
            dst = merged[il]
            for exp_id, val in d.items():
                dst[exp_id] += val
        if fmt not in formats:
            formats.append(fmt)

    if saw_mct1:
        if not toks_by_layer:
            raise ValueError("MCT1 trace contains 0 routed token records")
        min_toks = min(toks_by_layer.values())
        if min_toks < min_mct1_tokens:
            raise ValueError(
                f"MCT1 trace has only {min_toks} routed tokens/layer (< --min-profile-tokens={min_mct1_tokens}); "
                "collect a broader trace with LLAMA_MOE_CACHE_TRACE or lower --min-profile-tokens explicitly"
            )

    hot_by_layer: Dict[int, List[Tuple[int, float]]] = {}
    for il, d in merged.items():
        hot_by_layer[il] = sorted(d.items(), key=lambda x: x[1], reverse=True)

    fmt_desc = "+".join(formats)
    if saw_mct1:
        min_toks = min(toks_by_layer.values())
        fmt_desc += f" ({min_toks} min tokens/layer)"
    return n_layers_ref, n_expert_ref, n_used_ref, hot_by_layer, fmt_desc


def summarize_profile_coverage(hot_by_layer: Dict[int, List[Tuple[int, float]]], n_expert: int) -> str:
    """Report average route coverage of the top 50% and 67% experts across profiled layers."""
    if not hot_by_layer or n_expert <= 0:
        return ""
    k50 = max(1, n_expert // 2)
    k67 = max(1, (n_expert * 2) // 3)
    c50s, c67s = [], []
    for entries in hot_by_layer.values():
        tot = sum(w for _, w in entries)
        if tot <= 0:
            continue
        c50s.append(sum(w for _, w in entries[:k50]) / tot)
        c67s.append(sum(w for _, w in entries[:k67]) / tot)
    if not c50s:
        return ""
    return f"top-50%({k50})={100.0 * sum(c50s) / len(c50s):.1f}%, top-67%({k67})={100.0 * sum(c67s) / len(c67s):.1f}%"


def build_layer_permutations(
    n_expert: int, hot_by_layer: Dict[int, List[Tuple[int, float]]]
) -> Dict[int, np.ndarray]:
    """Build perm[new_idx] = old_idx placing hottest profiled experts at 0..K-1."""
    perms: Dict[int, np.ndarray] = {}
    for il, entries in hot_by_layer.items():
        seen = set()
        order: List[int] = []
        for exp_id, _ in entries:
            if 0 <= exp_id < n_expert and exp_id not in seen:
                seen.add(exp_id)
                order.append(exp_id)
        for exp_id in range(n_expert):
            if exp_id not in seen:
                order.append(exp_id)
        perms[il] = np.array(order, dtype=np.int64)
    return perms


def is_routed_ffn_expert(name: str) -> bool:
    """Match routed FFN expert tensors only (excludes shared experts *_shexp and attn_v_exps)."""
    m = BLK_RE.match(name)
    if not m:
        return False
    suf = m.group(2)
    return suf.startswith("ffn_") and ("_exps." in suf or "_exps_" in suf)


def is_blob_packable_weight(name: str) -> bool:
    """Only routed FFN expert weight tensors go into model.experts.blobs (biases/norms/scales stay in GGUF)."""
    m = BLK_RE.match(name)
    if not m:
        return False
    return m.group(2) in (
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_up_exps.weight",
    )


def is_cold_table(name: str) -> bool:
    """Match giant CPU/NVMe-streamed tables (excludes small per-layer blk.*.engram_* projections)."""
    return name.startswith("per_layer_token_embd.")


def tensor_sort_key(name: str) -> Tuple[int, int, str]:
    """Forward-pass execution order: embeddings -> blk.0..N -> output_norm -> output."""
    if name.startswith("token_embd"):
        return (0, 0, name)
    m = BLK_RE.match(name)
    if m:
        return (1, int(m.group(1)), m.group(2))
    if name.startswith("output_norm"):
        return (2, 0, name)
    if name.startswith("output"):
        return (3, 0, name)
    return (4, 0, name)


def get_kv_scalar(reader: GGUFReader, key: str, default=None):
    field = reader.fields.get(key)
    return default if field is None else field.contents()


def copy_metadata(writer: GGUFWriter, reader: GGUFReader, alignment: int) -> None:
    """Copy all GGUF KV fields from shard 0 with exact value/sub types, overriding alignment."""
    skip_exact = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.alignment", "general.architecture"}
    for key, field in reader.fields.items():
        if key in skip_exact or key.startswith("split.") or key.startswith("ashlar."):
            continue
        vtype = field.types[0]
        val = field.contents()
        if vtype == GGUFValueType.ARRAY:
            if len(val) == 0:
                continue
            sub_type = field.types[-1] if len(field.types) > 1 else None
            writer.add_key_value(key, val, GGUFValueType.ARRAY, sub_type=sub_type)
        else:
            writer.add_key_value(key, val, vtype)
    writer.add_custom_alignment(alignment)


def is_permutable_expert_tensor(name: str, shape: Tuple[int, ...], n_expert: int) -> bool:
    """
    True iff the tensor's outermost non-unit GGML dimension is the FFN expert axis.
    Covers Qwen/DeepSeek/Mixtral/GLM/Llama4/GPT-OSS/Gemma4/Ling/NemoChonk:
      - blk.L.ffn_*_exps.{weight,bias,scale} (including ffn_gate_up_exps, ffn_norm_exps)
      - blk.L.ffn_gate_inp.{weight,bias}     (skips ffn_gate_inp.scale of size d_model)
      - blk.L.exp_probs_b.bias, blk.L.exp_probs_b_vl.bias
    """
    m = BLK_RE.match(name)
    eff = [int(d) for d in shape if int(d) != 1]
    if not m or len(eff) == 0 or eff[-1] != n_expert:
        return False
    suf = m.group(2)
    if suf.startswith("ffn_") and ("_exps." in suf or "_exps_" in suf):
        return True
    if suf in ("ffn_gate_inp.weight", "ffn_gate_inp.bias", "exp_probs_b.bias", "exp_probs_b_vl.bias"):
        return True
    return False


def validate_permutable_layers(
    tensor_map: Dict[str, Tuple[gguf.ReaderTensor, GGUFReader]],
    perms: Dict[int, np.ndarray],
    n_expert: int,
) -> Dict[int, np.ndarray]:
    """Safety check: only permute layers where router + every FFN expert tensor divide cleanly."""
    safe_perms: Dict[int, np.ndarray] = {}
    layer_tensors: Dict[int, List[Tuple[str, gguf.ReaderTensor]]] = defaultdict(list)
    for name, (t, _) in tensor_map.items():
        m = BLK_RE.match(name)
        if m:
            layer_tensors[int(m.group(1))].append((name, t))

    for il, perm in perms.items():
        has_router = False
        has_exps = False
        ok = True
        for name, t in layer_tensors.get(il, []):
            shape = tuple(int(x) for x in t.shape)
            if is_permutable_expert_tensor(name, shape, n_expert):
                if t.n_bytes % n_expert != 0:
                    print(f"[warn] Layer {il}: {name} ({t.n_bytes} B) not divisible by {n_expert}; skipping layer permute")
                    ok = False
                    break
                if name.endswith("ffn_gate_inp.weight"):
                    has_router = True
                if is_routed_ffn_expert(name):
                    has_exps = True
            elif is_routed_ffn_expert(name):
                print(f"[warn] Layer {il}: unexpected expert shape {shape} for {name}; skipping layer permute")
                ok = False
                break
        if ok and has_router and has_exps:
            safe_perms[il] = perm
    return safe_perms


def tensor_uint8_view(t: gguf.ReaderTensor) -> np.ndarray:
    """Zero-copy uint8 flat view over mmap-backed GGUF tensor data."""
    arr = t.data if t.data.flags.c_contiguous else np.ascontiguousarray(t.data)
    return arr.view(np.uint8).reshape(-1)


def maybe_permute_bytes(
    name: str,
    raw: np.ndarray,
    shape: Tuple[int, ...],
    perms: Dict[int, np.ndarray],
    n_expert: int,
) -> np.ndarray:
    m = BLK_RE.match(name)
    if not m:
        return raw
    perm = perms.get(int(m.group(1)))
    if perm is None or not is_permutable_expert_tensor(name, shape, n_expert):
        return raw
    view = raw.reshape(n_expert, raw.size // n_expert)
    return np.ascontiguousarray(view[perm]).reshape(-1)


def emit_ashlar_expert_blobs(
    bundle_dir: Path,
    tensor_map: Dict[str, Tuple[gguf.ReaderTensor, GGUFReader]],
    perms: Dict[int, np.ndarray],
    n_expert: int,
    layer_align: int = 4096,
    max_layer: Optional[int] = None,
) -> Tuple[Optional[str], set]:
    """
    Emit Ashlar v1 contiguous per-expert [gate|up|down] (or [gate_up|down]) blobs + layout.

    Each projection starts at a sub_offset aligned to max(32, ggml_type_size(type)).
    Each layer's blob_bytes stride is padded to lcm(ggml_type_size(type_0), ..., 32) so
    ggml-cuda's `s02 = src0->nb[2] / ts_src0` is always exact even with mixed quant types.
    """
    layers = sorted({
        int(BLK_RE.match(n).group(1))
        for n in tensor_map
        if BLK_RE.match(n) and (n.endswith("ffn_gate_exps.weight") or n.endswith("ffn_gate_up_exps.weight") or n.endswith("ffn_up_exps.weight"))
        and (max_layer is None or int(BLK_RE.match(n).group(1)) < max_layer)
    })
    if not layers:
        return None, set()

    blob_path = bundle_dir / "model.experts.blobs"
    layout_path = bundle_dir / "model.experts.layout"
    layout_records = []
    packed_names = set()
    offset = 0

    with open(blob_path, "wb") as fb:
        for il in layers:
            # Match llama_moe_cache_layer_experts order: gate_up, gate, up, down
            candidates = [
                f"blk.{il}.ffn_gate_up_exps.weight",
                f"blk.{il}.ffn_gate_exps.weight",
                f"blk.{il}.ffn_up_exps.weight",
                f"blk.{il}.ffn_down_exps.weight",
            ]
            names = [n for n in candidates if n in tensor_map]
            if len(names) < 2:
                continue

            ts = [tensor_map[n][0] for n in names]
            # Compute sub_offsets and LCM-aligned blob_bytes
            sub_offs: List[int] = []
            proj_bytes_list: List[int] = []
            stride_lcm = 32
            cur = 0
            for t in ts:
                tsize = ggml_block_bytes(t.tensor_type)
                stride_lcm = lcm_int(stride_lcm, tsize)
                cur = pad_up(cur, max(32, tsize))
                sub_offs.append(cur)
                pbytes = t.n_bytes // n_expert
                proj_bytes_list.append(pbytes)
                cur += pbytes
            blob_bytes = pad_up(cur, stride_lcm)

            # Align layer start offset in blob file
            pad_layer = pad_up(offset, layer_align) - offset
            if pad_layer > 0:
                fb.write(b"\x00" * pad_layer)
                offset += pad_layer
            layer_offset = offset

            slices = []
            for n, t in zip(names, ts):
                raw = maybe_permute_bytes(n, tensor_uint8_view(t), tuple(int(x) for x in t.shape), perms, n_expert)
                slices.append(raw.reshape(n_expert, -1))
                packed_names.add(n)

            # Stream in 32-expert chunks into padded [blob_bytes] rows
            for s in range(0, n_expert, 32):
                cnt = min(32, n_expert - s)
                buf = np.zeros((cnt, blob_bytes), dtype=np.uint8)
                for arr, soff, pbytes in zip(slices, sub_offs, proj_bytes_list):
                    buf[:, soff:soff + pbytes] = arr[s:s + cnt]
                fb.write(buf.tobytes())

            offset += blob_bytes * n_expert
            proj_meta = []
            for n, t, soff, pbytes in zip(names, ts, sub_offs, proj_bytes_list):
                ne0, ne1 = int(t.shape[0]), int(t.shape[1])
                proj_meta.append((n, int(t.tensor_type), ne0, ne1, soff, pbytes))
            layout_records.append((il, blob_bytes, layer_offset, proj_meta))

    with open(layout_path, "w", encoding="utf-8") as fl:
        perm_tag = " permuted=1" if perms else ""
        fl.write(f"# ashlar experts v1: n_expert={n_expert} total={offset}{perm_tag}\n")
        fl.write("# layer blob_bytes layer_offset n_projs [name type_id ne0 ne1 sub_offset proj_bytes]...\n")
        for il, blob_bytes, layer_offset, proj_meta in layout_records:
            parts = [str(il), str(blob_bytes), str(layer_offset), str(len(proj_meta))]
            for n, tid, ne0, ne1, soff, pbytes in proj_meta:
                parts.extend([n, str(tid), str(ne0), str(ne1), str(soff), str(pbytes)])
            fl.write(" ".join(parts) + "\n")

    print(f"[blobs] Wrote {blob_path.name} ({offset / (1 << 30):.3f} GiB, {len(layout_records)} layers) + {layout_path.name}")
    return blob_path.name, packed_names


def link_companion(bundle_dir: Path, src: Optional[Path], dest_name: str) -> Optional[str]:
    if src is None:
        return None
    src_res = src.resolve()
    if not src_res.exists():
        raise FileNotFoundError(f"Companion file not found: {src}")
    dst = bundle_dir / dest_name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src_res, dst)
    print(f"[link]  {dest_name} -> {src_res}")
    return str(src_res)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build an .ashlar/ 3-tier GGUF bundle for llama.cpp")
    ap.add_argument("input", type=Path, help="Input GGUF (or shard 00001 of a split GGUF)")
    ap.add_argument("-o", "--out-dir", type=Path, required=True, help="Output bundle dir (e.g. Qwen3.8-FN.ashlar)")
    ap.add_argument("--align", type=int, default=4096, help="GGUF tensor alignment in bytes (4096 or 2097152)")
    ap.add_argument("--profile", type=Path, nargs="+", default=None, help="Routing profile(s) for MoE expert permutation (MCWP1 or LLAMA_MOE_CACHE_TRACE MCT1; required for MoE unless --allow-unpermuted)")
    ap.add_argument("--allow-unpermuted", action="store_true", help="Allow packing a MoE model without --profile (disables prefix-pinning until permuted with ashlar_permute.py)")
    ap.add_argument("--min-profile-tokens", type=int, default=1024, help="Minimum routed tokens/layer required when loading MCT1 traces (default: 1024)")
    ap.add_argument("--mmproj", type=Path, default=None, help="Optional vision projector GGUF to symlink into bundle")
    ap.add_argument("--drafter", type=Path, default=None, help="Optional MTP/DFlash2 drafter GGUF to symlink into bundle")
    ap.add_argument("--strip-nextn", action="store_true", help="Drop trailing nextn/MTP layers (for external drafter)")
    ap.add_argument("--emit-blobs", action="store_true", help="Also emit model.experts.blobs alongside standard GGUF expert shard")
    ap.add_argument("--exclusive-blobs", action="store_true", help="Store routed FFN expert weights ONLY in model.experts.blobs (1x disk space; requires Ashlar-patched llama.cpp)")
    args = ap.parse_args()

    if args.align < 32 or (args.align & (args.align - 1)) != 0:
        raise SystemExit("--align must be a power of 2 >= 32 (e.g. 4096 or 2097152)")

    shards = expand_shards(args.input)
    readers = [GGUFReader(str(p), "r") for p in shards]
    r0 = readers[0]
    arch = str(get_kv_scalar(r0, "general.architecture", "unknown"))
    n_expert = int(get_kv_scalar(r0, f"{arch}.expert_count", 0) or 0)
    n_blocks = int(get_kv_scalar(r0, f"{arch}.block_count", 0) or 0)
    n_nextn = int(get_kv_scalar(r0, f"{arch}.nextn_predict_layers", 0) or 0)
    n_trunk = n_blocks - n_nextn if (n_nextn > 0 and n_blocks > n_nextn) else n_blocks

    tensor_map: Dict[str, Tuple[gguf.ReaderTensor, GGUFReader]] = {}
    for r in readers:
        for t in r.tensors:
            tensor_map[t.name] = (t, r)

    perms: Dict[int, np.ndarray] = {}
    if args.profile is not None:
        if n_expert <= 0:
            print("[warn] Dense model detected (expert_count=0); ignoring --profile")
        else:
            try:
                _, prof_n_exp, _, hot_by_layer, fmt_desc = load_routing_profiles(
                    args.profile, min_mct1_tokens=args.min_profile_tokens
                )
            except (OSError, ValueError) as exc:
                raise SystemExit(f"[error] {exc}")
            if prof_n_exp != n_expert:
                raise SystemExit(f"Profile n_expert={prof_n_exp} != model n_expert={n_expert}")
            raw_perms = build_layer_permutations(n_expert, hot_by_layer)
            perms = validate_permutable_layers(tensor_map, raw_perms, n_expert)
            if not perms:
                raise SystemExit("[error] Profile matched 0 permutable MoE layers in this model")
            cov = summarize_profile_coverage(hot_by_layer, n_expert)
            cov_s = f" | coverage: {cov}" if cov else ""
            print(f"[profile] Verified bit-exact {fmt_desc} permutation for {len(perms)} layers (n_expert={n_expert}){cov_s}")
    elif n_expert > 0:
        if not args.allow_unpermuted:
            raise SystemExit(
                "[error] MoE model detected (expert_count="
                f"{n_expert}) without --profile.\n"
                "  To build a hot-expert-permuted bundle (recommended for partial-RAM prefix pinning):\n"
                "    1) Record a routing trace: LLAMA_MOE_CACHE_TRACE=model.mct1 llama-server -m <gguf> ...\n"
                "    2) Re-run ashlar_pack.py with --profile model.mct1 (or an MCWP1 profile).\n"
                "  Or pass --allow-unpermuted to pack without permutation now (you can permute later with scripts/ashlar_permute.py)."
            )
        print("[warn] Packing MoE model UNPERMUTED (--allow-unpermuted); Ashlar prefix-pinning will remain disabled until permuted with scripts/ashlar_permute.py")

    bundle_dir = args.out_dir
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Emit blobs first if requested so we know exact set of packed expert weights
    blobs_file: Optional[str] = None
    packed_blob_names: set = set()
    want_blobs = (args.emit_blobs or args.exclusive_blobs) and n_expert > 0
    if want_blobs:
        max_l = n_trunk if (args.strip_nextn and n_nextn > 0) else None
        blobs_file, packed_blob_names = emit_ashlar_expert_blobs(
            bundle_dir, tensor_map, perms, n_expert, layer_align=args.align, max_layer=max_l
        )

    use_exclusive = bool(args.exclusive_blobs and blobs_file is not None and len(packed_blob_names) > 0)

    tier_dense: List[str] = []
    tier_experts: List[str] = []
    tier_cold: List[str] = []

    for name in sorted(tensor_map.keys(), key=tensor_sort_key):
        m = BLK_RE.match(name)
        if m and n_nextn > 0 and int(m.group(1)) >= n_trunk:
            if args.strip_nextn:
                continue
            if use_exclusive and name in packed_blob_names:
                continue  # Stored exclusively in model.experts.blobs
            tier_cold.append(name)
        elif is_cold_table(name):
            tier_cold.append(name)
        elif is_routed_ffn_expert(name):
            if use_exclusive and name in packed_blob_names:
                continue  # Stored exclusively in model.experts.blobs
            if is_blob_packable_weight(name):
                tier_experts.append(name)
            else:
                # Tiny per-expert biases / norms / scales stay with dense or experts
                (tier_dense if use_exclusive else tier_experts).append(name)
        else:
            tier_dense.append(name)

    active_tiers = [(lbl, ns) for lbl, ns in [
        ("dense", tier_dense),
        ("experts", tier_experts),
        ("cold", tier_cold),
    ] if ns]

    n_out = len(active_tiers)
    total_tensors = sum(len(ns) for _, ns in active_tiers)
    print(f"[plan] {bundle_dir} | arch={arch} n_expert={n_expert} align={args.align} exclusive_blobs={use_exclusive} -> {n_out} shard(s): "
          + ", ".join(f"{lbl}={len(ns)}" for lbl, ns in active_tiers))

    written_shards = []
    for idx, (label, names) in enumerate(active_tiers):
        fname = "model.gguf" if n_out == 1 else f"model-{idx + 1:05d}-of-{n_out:05d}.gguf"
        out_path = bundle_dir / fname

        writer = GGUFWriter(str(out_path), arch=arch, endianess=gguf.GGUFEndian.LITTLE)
        if idx == 0:
            copy_metadata(writer, r0, alignment=args.align)
            if args.strip_nextn and n_nextn > 0:
                writer.add_uint32(f"{arch}.block_count", n_trunk)
                writer.add_uint32(f"{arch}.nextn_predict_layers", 0)
            if use_exclusive:
                writer.add_bool("ashlar.exclusive_blobs", True)
                writer.add_string("ashlar.blobs_file", "model.experts.blobs")
                writer.add_string("ashlar.layout_file", "model.experts.layout")
            if perms:
                writer.add_bool("ashlar.experts_permuted", True)
        else:
            writer.add_custom_alignment(args.align)

        if n_out > 1:
            writer.add_uint16("split.no", idx)
            writer.add_uint16("split.count", n_out)
            writer.add_int32("split.tensors.count", total_tensors)

        prepared = []
        for name in names:
            t, _ = tensor_map[name]
            shape = tuple(int(x) for x in t.shape)
            writer.add_tensor_info(
                name=name,
                tensor_shape=t.data.shape,
                tensor_dtype=t.data.dtype,
                tensor_nbytes=t.n_bytes,
                raw_dtype=t.tensor_type,
            )
            prepared.append((name, t, shape))

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        for name, t, shape in prepared:
            raw = tensor_uint8_view(t)
            if perms:
                raw = maybe_permute_bytes(name, raw, shape, perms, n_expert)
            writer.write_tensor_data(raw)

        writer.close()
        written_shards.append({"file": fname, "tier": label, "tensors": len(names), "bytes": out_path.stat().st_size})
        print(f"[wrote] {fname} ({label}, {len(names)} tensors, {out_path.stat().st_size / (1 << 30):.3f} GiB)")

    mmproj_src = link_companion(bundle_dir, args.mmproj, "mmproj.gguf")
    drafter_src = link_companion(bundle_dir, args.drafter, "drafter.gguf")

    manifest = {
        "format": "ashlar-v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_shards": [str(p.resolve()) for p in shards],
        "architecture": arch,
        "expert_count": n_expert,
        "alignment": args.align,
        "exclusive_blobs": use_exclusive,
        "stripped_nextn": bool(args.strip_nextn and n_nextn > 0),
        "experts_permuted": bool(perms),
        "permuted_layers": sorted(perms.keys()),
        "profile_source": [str(p.resolve()) for p in args.profile] if (args.profile and perms) else None,
        "entry_model": written_shards[0]["file"],
        "shards": written_shards,
        "experts_blobs": blobs_file,
        "experts_layout": "model.experts.layout" if blobs_file else None,
        "mmproj_target": mmproj_src,
        "drafter_target": drafter_src,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done]  Ashlar bundle ready: {bundle_dir}/ (entry: {bundle_dir / written_shards[0]['file']})")


if __name__ == "__main__":
    main()
