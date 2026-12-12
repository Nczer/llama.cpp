#!/usr/bin/env python3
"""
ashlar_kld_baseline.py — Quality, tok0 top-k logprob, greedy-hash, and KLD
baseline harness for llama-server (ashlar vs ashlar-v2).

Examples:
  # 1. Record a quality baseline against a running llama-server (v2+fix)
  python3 scripts/ashlar_kld_baseline.py \
      --url http://127.0.0.1:8080 \
      --label ashlar-v2-aeb9cc6 \
      --save kld_baseline_v2.json

  # 2. Record optional llama-perplexity over a fixed slice into the same JSON
  python3 scripts/ashlar_kld_baseline.py \
      --url http://127.0.0.1:8080 \
      --label ashlar-v2-aeb9cc6 \
      --ppl-bin ./build/bin/llama-perplexity \
      --ppl-model /path/to/model.gguf \
      --ppl-file /path/to/wikitext-2-raw/wiki.test.raw \
      --ppl-chunks 20 \
      --save kld_baseline_v2.json

  # 3. Compare old (e5a534c) vs new (aeb9cc6) JSON baselines and print Markdown table
  python3 scripts/ashlar_kld_baseline.py --compare kld_baseline_old.json kld_baseline_v2.json
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Mirror scripts/ashlar_bench.py deterministic prompt set (3 quick + 3 extended/long-ctx)
_PARA = (
    "In modern heterogeneous GPU inference engines, managing mixture-of-experts weights across PCIe Gen4 "
    "requires balancing resident VRAM expert caches, page-locked host DMA buffers, and dynamic compute "
    "graph scratch arenas. When long-context prefill exceeds the steady-state decode microbatch, temporarily "
    "shrinking the expert cache frees contiguous device memory for wider GEMM tiles before restoring the "
    "hottest frequency-weighted experts prior to autoregressive decoding. "
)
_SHORT_PROMPT = (
    "Summarize the three main engineering tradeoffs described in the passage below in 4 bullet points.\n\n"
    + (_PARA * 24)
)
_WARM_FOLLOWUP = _SHORT_PROMPT + "\n\nNow rewrite those bullet points as a concise single paragraph."
_STRUCT_PROMPT = (
    "Output a valid JSON array of 12 objects representing GPU server nodes named node-01 through node-12. "
    "Each object must have keys: id (string), gpu (string, 'RTX 4090'), vram_gib (24), pcie_gen (4), "
    "status ('online'), and temperature_c (integer starting at 42 and incrementing by 2). Output ONLY raw JSON."
)
_CJK_PROMPT = (
    "请用中文详细解释混合专家模型（MoE）在单张24GB显存GPU上运行时，如何通过PCIe专家缓存、"
    "预填充借用机制和MTP投机解码来提升吞吐量。请分四点简明阐述。"
)
_LONG_PROMPT = (
    "Analyze the following technical corpus and provide a structured 5-point architectural critique:\n\n"
    + "\n".join(f"Section {i}: {_PARA}" for i in range(1, 275))
)
_LONG_FOLLOWUP = (
    _LONG_PROMPT
    + "\n\n"
    + "\n".join(f"Appendix {i}: {_PARA}" for i in range(1, 95))
    + "\n\nNow produce a concise 3-bullet action plan."
)

CASES = [
    ("short2k", _SHORT_PROMPT,  200, "ashlar_bench quick #1 (~2K cold)"),
    ("warm_fu", _WARM_FOLLOWUP, 200, "ashlar_bench quick #2 (warm prefix)"),
    ("struct",  _STRUCT_PROMPT, 300, "ashlar_bench quick #3 (structured JSON)"),
    ("cjk",     _CJK_PROMPT,    200, "Multilingual/CJK (adaptive draft vocab)"),
    ("long24k", _LONG_PROMPT,   160, "Long-context ~24K (prefill borrow)"),
    ("long_fu", _LONG_FOLLOWUP, 160, "Long-context ~32K follow-up"),
]


def post_json_retry_503(url: str, payload: dict, timeout: int = 600, max_wait_503: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 503 and (time.monotonic() - t0) < max_wait_503:
                time.sleep(2.0)
                continue
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} from {url}: {body[:400]}") from e


def run_case(base_url: str, name: str, prompt: str, n_predict: int, top_k: int, model: str = "") -> dict:
    url = base_url.rstrip("/") + "/completion"
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "n_probs": top_k,
        "cache_prompt": True,
        "stream": False,
    }
    if model:
        payload["model"] = model  # required by `llama serve --models-preset` router mode
    t0 = time.monotonic()
    res = post_json_retry_503(url, payload)
    dt = time.monotonic() - t0

    content = res.get("content", "")
    greedy_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()

    probs = res.get("completion_probabilities") or []
    tok0_top_k = []
    if probs:
        first = probs[0]
        candidates = first.get("top_logprobs") or first.get("probs") or []
        for item in candidates[:top_k]:
            tok_id = item.get("id")
            tok_str = item.get("token") if "token" in item else item.get("tok_str", "")
            if "logprob" in item:
                lp = float(item["logprob"])
            else:
                p = max(float(item.get("prob", 1e-30)), 1e-30)
                lp = math.log(p)
            tok0_top_k.append({"id": tok_id, "token": tok_str, "logprob": lp})

    chosen_lps = []
    for step in probs:
        if "logprob" in step:
            chosen_lps.append(float(step["logprob"]))
        elif step.get("top_logprobs"):
            chosen_lps.append(float(step["top_logprobs"][0]["logprob"]))
        elif step.get("probs"):
            p = max(float(step["probs"][0].get("prob", 1e-30)), 1e-30)
            chosen_lps.append(math.log(p))

    mean_lp = sum(chosen_lps) / len(chosen_lps) if chosen_lps else None
    timings = res.get("timings") or {}

    return {
        "name": name,
        "n_predict": n_predict,
        "tokens_evaluated": res.get("tokens_evaluated"),
        "tokens_predicted": res.get("tokens_predicted"),
        "elapsed_s": round(dt, 3),
        "prompt_per_s": timings.get("prompt_per_second"),
        "predicted_per_s": timings.get("predicted_per_second"),
        "greedy_sha256": greedy_sha256,
        "greedy_preview": content[:120],
        "mean_chosen_logprob": round(mean_lp, 6) if mean_lp is not None else None,
        "tok0_top_k": tok0_top_k,
    }


def run_perplexity(ppl_bin: str, model: str, ppl_file: str, chunks: int, extra_args: list[str]) -> dict:
    cmd = [ppl_bin, "-m", model, "-f", ppl_file, "--chunks", str(chunks)] + extra_args
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
    return {
        "cmd": cmd,
        "exit_code": proc.returncode,
        "ppl": float(m.group(1)) if m else None,
        "ppl_stderr": float(m.group(2)) if m else None,
        "tail": combined.strip().splitlines()[-8:],
    }


def kl_topk(old_list: list[dict], new_list: list[dict]) -> dict:
    if not old_list or not new_list:
        return {"kl": None, "max_abs_dlp": None, "top1_match": None, "overlap": 0}

    def to_map(lst: list[dict]) -> dict[str, float]:
        out = {}
        for item in lst:
            key = str(item["id"]) if item.get("id") is not None else item.get("token", "")
            out[key] = float(item["logprob"])
        return out

    m_old = to_map(old_list)
    m_new = to_map(new_list)
    keys = sorted(set(m_old) | set(m_new))
    floor_old = min(m_old.values()) - 2.0
    floor_new = min(m_new.values()) - 2.0

    # Renormalize log-probabilities over the union support
    def norm_probs(m: dict[str, float], floor: float) -> dict[str, float]:
        lps = {k: m.get(k, floor) for k in keys}
        mx = max(lps.values())
        exps = {k: math.exp(v - mx) for k, v in exps.items()}
        z = sum(exps.values())
        return {k: v / z for k, v in exps.items()}

    p = norm_probs(m_old, floor_old)
    q = norm_probs(m_new, floor_new)
    kl = sum(p[k] * math.log(max(p[k], 1e-30) / max(q[k], 1e-30)) for k in keys)

    common = set(m_old) & set(m_new)
    max_abs_dlp = max((abs(m_old[k] - m_new[k]) for k in common), default=None)
    top1_old = str(old_list[0].get("id", old_list[0].get("token")))
    top1_new = str(new_list[0].get("id", new_list[0].get("token")))
    return {
        "kl": kl,
        "max_abs_dlp": max_abs_dlp,
        "top1_match": top1_old == top1_new,
        "overlap": len(common),
    }


def compare_baselines(old_path: Path, new_path: Path) -> None:
    old_data = json.loads(old_path.read_text(encoding="utf-8"))
    new_data = json.loads(new_path.read_text(encoding="utf-8"))
    old_cases = {c["name"]: c for c in old_data["cases"]}
    new_cases = {c["name"]: c for c in new_data["cases"]}

    print(f"### KLD & Quality Comparison: `{old_data.get('label', old_path.name)}` vs `{new_data.get('label', new_path.name)}`\n")
    print("| Case | Greedy Hash Match | tok0 Top-1 Match | tok0 Top-K Overlap | KL(old‖new) | max |Δlogp| | Δtg (tok/s) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name in old_cases:
        if name not in new_cases:
            continue
        o, n = old_cases[name], new_cases[name]
        h_ok = "PASS" if o["greedy_sha256"] == n["greedy_sha256"] else "DIFF"
        k = kl_topk(o.get("tok0_top_k", []), n.get("tok0_top_k", []))
        t1 = "PASS" if k["top1_match"] else "DIFF"
        kl_s = f"{k['kl']:.3e}" if k["kl"] is not None else "n/a"
        dlp_s = f"{k['max_abs_dlp']:.4f}" if k["max_abs_dlp"] is not None else "n/a"
        if o.get("predicted_per_s") and n.get("predicted_per_s"):
            dtg = f"{n['predicted_per_s'] - o['predicted_per_s']:+.2f}"
        else:
            dtg = "n/a"
        print(f"| `{name}` | {h_ok} | {t1} | {k['overlap']}/{len(o.get('tok0_top_k', []))} | {kl_s} | {dlp_s} | {dtg} |")

    if old_data.get("perplexity") or new_data.get("perplexity"):
        op = (old_data.get("perplexity") or {}).get("ppl")
        np = (new_data.get("perplexity") or {}).get("ppl")
        print(f"\nPerplexity: old = `{op}`, new = `{np}`")


def main() -> int:
    ap = argparse.ArgumentParser(description="Ashlar KLD & quality baseline harness")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Running llama-server URL")
    ap.add_argument("--model", default="", help="Model alias (required in router/--models-preset mode)")
    ap.add_argument("--label", default="", help="Label / git commit for this run")
    ap.add_argument("--cases", default="", help="Comma-separated subset of cases (default: all 6)")
    ap.add_argument("--top-k", type=int, default=20, help="Number of tok0 top-k logprobs to record")
    ap.add_argument("--save", type=Path, help="Output JSON path")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("OLD_JSON", "NEW_JSON"), help="Compare two saved JSON baselines")
    ap.add_argument("--ppl-bin", default="", help="Optional path to llama-perplexity")
    ap.add_argument("--ppl-model", default="", help="Model path for llama-perplexity")
    ap.add_argument("--ppl-file", default="", help="Text corpus file for llama-perplexity")
    ap.add_argument("--ppl-chunks", type=int, default=20, help="Number of chunks for llama-perplexity")
    ap.add_argument("ppl_extra", nargs="*", help="Extra flags passed after -- to llama-perplexity")
    args = ap.parse_args()

    if args.compare:
        compare_baselines(args.compare[0], args.compare[1])
        return 0

    selected = [c for c in CASES if not args.cases or c[0] in set(args.cases.split(","))]
    results = []
    for name, prompt, n_pred, desc in selected:
        print(f"[{name}] {desc} (n_predict={n_pred})...", file=sys.stderr, flush=True)
        r = run_case(args.url, name, prompt, n_pred, args.top_k, args.model)
        top1_tok = r["tok0_top_k"][0]["token"] if r["tok0_top_k"] else ""
        top1_lp = r["tok0_top_k"][0]["logprob"] if r["tok0_top_k"] else None
        print(
            f"  sha256={r['greedy_sha256'][:12]} tok0={top1_tok!r} lp={top1_lp} "
            f"tg={r['predicted_per_s']} t/s",
            file=sys.stderr, flush=True,
        )
        results.append(r)

    ppl_res = None
    if args.ppl_bin and args.ppl_model and args.ppl_file:
        print("[perplexity] running llama-perplexity...", file=sys.stderr, flush=True)
        ppl_res = run_perplexity(args.ppl_bin, args.ppl_model, args.ppl_file, args.ppl_chunks, args.ppl_extra)

    out = {
        "schema": "ashlar_kld_baseline_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "url": args.url,
        "top_k": args.top_k,
        "cases": results,
        "perplexity": ppl_res,
    }
    if args.save:
        args.save.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved baseline to {args.save}", file=sys.stderr)
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
