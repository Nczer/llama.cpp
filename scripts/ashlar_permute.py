#!/usr/bin/env python3
"""
ashlar_permute.py — Permute routed experts in an existing .ashlar/ exclusive-blobs bundle
using an MCWP1 routing profile (places hottest experts at indices 0..K-1 per layer so
Ashlar prefix pinning + balanced VRAM warmup cover ~90%+ of routes at <=half-RAM pin).

Usage:
  ./scripts/ashlar_permute.py \
      --src /path/to/model.ashlar \
      --dst /path/to/model.ashlar.permuted \
      --profile /path/to/profile.mcwp1
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def load_mcwp1(path: Path) -> tuple[int, int, int, dict[int, list[tuple[int, float]]]]:
    data = path.read_bytes()
    if len(data) < 21 or data[:5] != b"MCWP1":
        raise ValueError(f"{path}: not a valid MCWP1 profile")
    n_layers, n_expert, n_used, count = struct.unpack_from("<IIII", data, 5)
    by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
    off = 21
    for _ in range(count):
        il, exp_id, crf = struct.unpack_from("<iif", data, off)
        off += 12
        by_layer[il].append((exp_id, crf))
    for il in by_layer:
        by_layer[il].sort(key=lambda x: x[1], reverse=True)
    return n_layers, n_expert, n_used, by_layer


def build_perms(n_expert: int, hot_by_layer: dict[int, list[tuple[int, float]]]) -> dict[int, np.ndarray]:
    perms: dict[int, np.ndarray] = {}
    for il, entries in hot_by_layer.items():
        seen = set()
        order: list[int] = []
        for exp_id, _ in entries:
            if 0 <= exp_id < n_expert and exp_id not in seen:
                seen.add(exp_id)
                order.append(exp_id)
        for exp_id in range(n_expert):
            if exp_id not in seen:
                order.append(exp_id)
        perms[il] = np.array(order, dtype=np.int64)
    return perms


def is_permutable_router_tensor(name: str, data_shape: tuple[int, ...], n_expert: int) -> bool:
    m = BLK_RE.match(name)
    eff = [int(d) for d in data_shape if int(d) != 1]
    if not m or len(eff) == 0 or eff[0] != n_expert:
        return False
    suf = m.group(2)
    if suf.startswith("ffn_") and ("_exps." in suf or "_exps_" in suf):
        return True
    if suf in ("ffn_gate_inp.weight", "ffn_gate_inp.bias", "exp_probs_b.bias", "exp_probs_b_vl.bias"):
        return True
    return False


def copy_metadata(writer: GGUFWriter, reader: GGUFReader, alignment: int) -> None:
    skip_exact = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.alignment", "general.architecture"}
    for key, field in reader.fields.items():
        if key in skip_exact or key == "ashlar.experts_permuted":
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Permute an existing .ashlar/ exclusive-blobs bundle with an MCWP1 profile.")
    ap.add_argument("--src", type=Path, required=True, help="Source .ashlar directory")
    ap.add_argument("--dst", type=Path, required=True, help="Destination .ashlar directory")
    ap.add_argument("--profile", type=Path, required=True, help="MCWP1 routing profile")
    ap.add_argument("--skip-blobs", action="store_true", help="Skip rewriting model.experts.blobs if already permuted")
    args = ap.parse_args()

    src_dir = args.src.resolve()
    dst_dir = args.dst.resolve()
    if src_dir == dst_dir:
        raise ValueError("--dst must be different from --src")

    layout_src = src_dir / "model.experts.layout"
    blobs_src = src_dir / "model.experts.blobs"
    gguf_src = src_dir / "model.gguf"
    for p in (layout_src, blobs_src, gguf_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing required bundle file: {p}")

    # Parse layout
    lines = layout_src.read_text(encoding="utf-8").splitlines()
    hdr = lines[0]
    m_ne = re.search(r"n_expert=(\d+)", hdr)
    if not m_ne:
        raise ValueError(f"Invalid layout header: {hdr}")
    n_expert = int(m_ne.group(1))

    layout_layers: list[tuple[int, int, int, str]] = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        il = int(parts[0])
        blob_bytes = int(parts[1])
        layer_off = int(parts[2])
        layout_layers.append((il, blob_bytes, layer_off, ln))

    _, prof_ne, _, hot_by_layer = load_mcwp1(args.profile)
    if prof_ne != n_expert:
        raise ValueError(f"Profile n_expert={prof_ne} != bundle n_expert={n_expert}")
    perms = build_perms(n_expert, hot_by_layer)
    # Only keep perms for layers present in the bundle
    bundle_ils = {il for il, _, _, _ in layout_layers}
    perms = {il: p for il, p in perms.items() if il in bundle_ils}
    if not perms:
        raise ValueError("Profile has no layers matching model.experts.layout")

    dst_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rewrite model.gguf with permuted router weights + ashlar.experts_permuted=true
    r = GGUFReader(str(gguf_src))
    arch = r.fields["general.architecture"].contents()
    align_field = r.fields.get("general.alignment")
    alignment = int(align_field.contents()) if align_field is not None else 4096

    writer = GGUFWriter(str(dst_dir / "model.gguf"), arch=arch, endianess=gguf.GGUFEndian.LITTLE)
    copy_metadata(writer, r, alignment=alignment)
    writer.add_bool("ashlar.experts_permuted", True)

    permuted_tensors = 0
    for t in r.tensors:
        writer.add_tensor_info(
            name=t.name,
            tensor_shape=t.data.shape,
            tensor_dtype=t.data.dtype,
            tensor_nbytes=t.n_bytes,
            raw_dtype=t.tensor_type,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for t in r.tensors:
        arr = t.data if t.data.flags.c_contiguous else np.ascontiguousarray(t.data)
        raw = arr.view(np.uint8).reshape(-1)
        m = BLK_RE.match(t.name)
        if m and int(m.group(1)) in perms and is_permutable_router_tensor(t.name, tuple(int(x) for x in t.data.shape), n_expert):
            perm = perms[int(m.group(1))]
            view = raw.reshape(n_expert, raw.size // n_expert)
            raw = np.ascontiguousarray(view[perm]).reshape(-1)
            permuted_tensors += 1
        writer.write_tensor_data(raw)
    writer.close()
    if permuted_tensors < len(perms):
        raise RuntimeError(f"Expected at least {len(perms)} permuted router tensors in model.gguf, got {permuted_tensors}")
    print(f"[gguf]  Wrote {dst_dir / 'model.gguf'} ({permuted_tensors} router/expert tensors permuted across {len(perms)} layers)", flush=True)

    # 2. Stream-permute model.experts.blobs layer by layer (one ~1.6 GiB layer in RAM at a time)
    blobs_dst = dst_dir / "model.experts.blobs"
    if not args.skip_blobs:
        total_size = blobs_src.stat().st_size
        with open(blobs_src, "rb") as fin, open(blobs_dst, "wb") as fout:
            cur_pos = 0
            for idx, (il, blob_bytes, layer_off, _) in enumerate(layout_layers):
                if layer_off > cur_pos:
                    gap = layer_off - cur_pos
                    fin.seek(cur_pos)
                    fout.write(fin.read(gap))
                    cur_pos = layer_off
                fin.seek(layer_off)
                layer_size = n_expert * blob_bytes
                buf = np.frombuffer(fin.read(layer_size), dtype=np.uint8).reshape(n_expert, blob_bytes)
                perm = perms.get(il)
                if perm is not None:
                    for new_e in range(n_expert):
                        fout.write(buf[int(perm[new_e])].tobytes())
                else:
                    fout.write(buf.tobytes())
                cur_pos = layer_off + layer_size
                if (idx + 1) % 7 == 0 or idx + 1 == len(layout_layers):
                    print(f"[blobs] Permuted {idx + 1}/{len(layout_layers)} layers ({cur_pos / (1 << 30):.2f} GiB)", flush=True)
            if cur_pos < total_size:
                fin.seek(cur_pos)
                fout.write(fin.read(total_size - cur_pos))

    # 3. Write updated model.experts.layout with permuted=1
    new_hdr = hdr if "permuted=1" in hdr else (hdr + " permuted=1")
    (dst_dir / "model.experts.layout").write_text("\n".join([new_hdr] + lines[1:]) + "\n", encoding="utf-8")

    # 4. Symlink companion files (mmproj.gguf, drafter.gguf) to avoid duplicating 6.5 GiB
    for comp in ("mmproj.gguf", "drafter.gguf"):
        csrc = src_dir / comp
        cdst = dst_dir / comp
        if csrc.exists():
            if cdst.exists() or cdst.is_symlink():
                cdst.unlink()
            os.symlink(csrc, cdst)

    # 5. Copy/update manifest.json
    msrc = src_dir / "manifest.json"
    if msrc.exists():
        mf = json.loads(msrc.read_text(encoding="utf-8"))
        mf["experts_permuted"] = True
        mf["permuted_layers"] = sorted(perms.keys())
        mf["profile_source"] = str(args.profile.resolve())
        (dst_dir / "manifest.json").write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    print(f"[done]  Permuted Ashlar bundle ready: {dst_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
