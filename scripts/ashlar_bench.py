#!/usr/bin/env python3
"""
ashlar_bench.py — Reusable speed, speculative-acceptance, and greedy-parity
benchmark harness for llama-server (MoE cache, Ashlar, MTP, n-gram, CUDA/Vulkan).

Examples:
  # Benchmark a preset directly from config.ini (inherits [*] + [Preset])
  ./scripts/ashlar_bench.py --config /path/to/config.ini --preset Qwen4-35B-A3B-Q4_K_XL

  # Quick 3-case smoke test (~25s) and save baseline JSON
  ./scripts/ashlar_bench.py --config /path/to/config.ini --preset Qwen4-35B-A3B-Q4_K_XL --quick --save baseline.json

  # Compare a new build or flag tweak against a saved baseline (checks speed + greedy hash parity)
  ./scripts/ashlar_bench.py --config /path/to/config.ini --preset Qwen4-35B-A3B-Q4_K_XL --quick --compare baseline.json

  # Benchmark an already-running llama-server (no new process spawned)
  ./scripts/ashlar_bench.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B --quick

  # Compare custom flags on top of a preset (use -- before raw llama-server flags)
  ./scripts/ashlar_bench.py --config /path/to/config.ini --preset Qwen4-35B-A3B-Q4_K_XL --quick -- --spec-type draft-mtp --spec-draft-n-max 3

  # Calibrate optimal speculative / borrow knobs for a new model or hardware and print config.ini snippet
  ./scripts/ashlar_bench.py --config /path/to/config.ini --preset Qwen4-35B-A3B-Q4_K_XL --calibrate
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO_ROOT / "build" / "bin" / "llama"

# ---------------------------------------------------------------------------
# Deterministic prompt suite covering cold/warm decode, structured/n-gram,
# multilingual/CJK adaptive draft vocab, and long-context prefill borrow.
# ---------------------------------------------------------------------------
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

ALL_CASES = [
    ("short2k", _SHORT_PROMPT, 200, "Cold ~2K prompt + prose decode"),
    ("warm_fu", _WARM_FOLLOWUP, 200, "Warm prefix follow-up + prose decode"),
    ("struct",  _STRUCT_PROMPT, 300, "Structured JSON (MTP + n-gram burst)"),
    ("cjk",     _CJK_PROMPT,    200, "Chinese prose (adaptive draft vocab)"),
    ("long24k", _LONG_PROMPT,   160, "Long ~24K prompt (prefill borrow)"),
    ("long_fu", _LONG_FOLLOWUP, 160, "Long ~32K follow-up decode"),
]
QUICK_CASES = ["short2k", "warm_fu", "struct"]

# Short llama-server flags that take a single dash in CLI form
_SINGLE_DASH_KEYS = {
    "a", "m", "mm", "md", "c", "b", "ub", "np", "fa", "ctk", "ctv", "ctkd", "ctvd",
    "ngl", "t", "tb", "dev", "sm", "ts", "hf", "lv", "v", "kvu",
}
# Keys that are router-only or benchmark-managed and should not be forwarded verbatim
_SKIP_INI_KEYS = {
    "a", "alias", "host", "port", "sleep-idle-seconds",
    "temp", "top-p", "top-k", "min-p", "presence-penalty", "repeat-penalty",
}


def strip_ini_comment(val: str) -> str:
    """Strip inline `;` or `#` comments outside quotes."""
    in_quote = None
    out = []
    for ch in val:
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch in (";", "#") and in_quote is None:
            break
        out.append(ch)
    return "".join(out).strip()


def parse_llama_config_ini(path: Path, preset: str) -> tuple[list[str], str]:
    """Parse llama-server's models preset INI file (`[*]` defaults + `[preset]`)."""
    sections: dict[str, dict[str, str]] = {}
    current = None
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(";") or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip()
                sections.setdefault(current, {})
                continue
            if current is None or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = strip_ini_comment(v)
            sections[current][k] = v

    if preset not in sections:
        avail = [s for s in sections if s != "*"]
        raise ValueError(f"Preset '{preset}' not found in {path}. Available: {', '.join(avail)}")

    merged: dict[str, str] = {}
    merged.update(sections.get("*", {}))
    merged.update(sections[preset])

    alias = merged.get("a") or merged.get("alias") or preset
    flags: list[str] = []
    for k, v in merged.items():
        if k in _SKIP_INI_KEYS:
            continue
        prefix = "-" if k in _SINGLE_DASH_KEYS else "--"
        low = v.lower()
        if low in ("true", "1") and k in {
            "jinja", "cpu-moe", "vram-elastic", "mmproj-on-demand",
            "prefill-borrow", "kvu", "kv-unified", "no-mmap", "mlock",
            "backend-sampling", "spec-adaptive", "moe-cache-fit",
        }:
            flags.append(f"{prefix}{k}")
        elif low in ("false", "0") and k in {
            "jinja", "cpu-moe", "vram-elastic", "mmproj-on-demand",
            "prefill-borrow", "mmproj-offload", "backend-sampling", "spec-adaptive",
            "moe-cache-fit",
        }:
            if k == "mmproj-offload":
                flags.append("--no-mmproj-offload")
            elif k == "jinja":
                flags.append("--no-jinja")
            # Otherwise omit false opt-in boolean flags
        else:
            flags.extend([f"{prefix}{k}", v])
    return flags, alias


def check_gpu_idle(min_mib: int = 512) -> list[str]:
    """Return active heavy GPU compute processes (ignoring tiny desktop compositors < min_mib)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        busy = []
        for ln in out.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = [p.strip() for p in ln.split(",")]
            name = parts[1].lower() if len(parts) > 1 else ""
            mib = 0
            if len(parts) > 2:
                m = re.search(r"(\d+)", parts[2])
                if m:
                    mib = int(m.group(1))
            if mib >= min_mib or "llama" in name:
                busy.append(ln)
        return busy
    except Exception:
        return []


def get_git_info() -> dict[str, str]:
    info = {}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        info["dirty"] = "yes" if dirty else "no"
    except Exception:
        pass
    return info


def wait_server_ready(base_url: str, proc: subprocess.Popen | None, timeout_s: int = 180) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        for ep in ("/v1/status", "/health"):
            try:
                with urllib.request.urlopen(base_url + ep, timeout=3) as r:
                    if r.status == 200:
                        body = r.read().decode(errors="replace")
                        if ep == "/health":
                            return time.monotonic() - t0
                        d = json.loads(body)
                        if d.get("model") or "vram" in d:
                            return time.monotonic() - t0
            except Exception:
                pass
        time.sleep(0.25)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")


def run_chat_case(base_url: str, model: str, prompt: str, max_tokens: int,
                  enable_thinking: bool, timeout_s: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        d = json.loads(r.read().decode("utf-8"))
    wall_s = time.monotonic() - t0

    tm = d.get("timings", {})
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    full_text = reasoning + "\n" + content if reasoning else content
    digest = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:12]

    return {
        "prompt_n": int(tm.get("prompt_n", 0)),
        "cache_n": int(tm.get("cache_n", 0)),
        "predicted_n": int(tm.get("predicted_n", 0)),
        "prompt_ms": round(float(tm.get("prompt_ms", 0.0)), 1),
        "predicted_ms": round(float(tm.get("predicted_ms", 0.0)), 1),
        "pp_tps": round(float(tm.get("prompt_per_second", 0.0)), 2),
        "tg_tps": round(float(tm.get("predicted_per_second", 0.0)), 2),
        "draft_n": int(tm.get("draft_n", 0)),
        "draft_n_accepted": int(tm.get("draft_n_accepted", 0)),
        "wall_s": round(wall_s, 2),
        "sha256": digest,
    }


def parse_server_log(log_path: Path) -> dict:
    """Extract draft acceptance, mean len, and MoE cache summary from server log."""
    stats: dict = {"per_task_draft": [], "moe_cache": {}, "elastic_mib": None, "mtp_shared": False}
    if not log_path.exists():
        return stats
    re_draft = re.compile(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)")
    re_ub_le = re.compile(r"ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([0-9.]+)%, uploaded = ([0-9.]+) MiB")
    re_elastic = re.compile(r"elastic resize on [^ ]+ -> ([0-9.]+) /")
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            if "sharing target MoE cache with MTP draft context" in line:
                stats["mtp_shared"] = True
            m = re_draft.search(line)
            if m:
                stats["per_task_draft"].append({
                    "acc": round(float(m.group(1)) * 100.0, 1),
                    "accepted": int(m.group(2)),
                    "generated": int(m.group(3)),
                    "mean_len": round(float(m.group(4)), 2),
                })
            m = re_ub_le.search(line)
            if m:
                stats["moe_cache"] = {
                    "hits": int(m.group(1)),
                    "misses": int(m.group(2)),
                    "cpu_misses": int(m.group(3)),
                    "hit_rate_pct": float(m.group(4)),
                    "uploaded_mib": float(m.group(5)),
                }
            m = re_elastic.search(line)
            if m:
                stats["elastic_mib"] = float(m.group(1))
    return stats


def fmt_delta(cur: float, ref: float) -> str:
    if ref <= 0:
        return "   n/a"
    pct = (cur - ref) / ref * 100.0
    return f"{pct:+6.1f}%"


def print_summary(result: dict, baseline: dict | None) -> int:
    """Print formatted results table (with optional baseline delta + parity check). Returns # parity diffs."""
    cases = result["cases"]
    base_cases = baseline.get("cases", {}) if baseline else {}

    print("\n" + "=" * 96)
    meta = result["meta"]
    git_str = f"{meta.get('git', {}).get('branch', '?')}@{meta.get('git', {}).get('commit', '?')}"
    if meta.get("git", {}).get("dirty") == "yes":
        git_str += "*"
    print(f"ashlar_bench | {meta['label']} | {git_str} | load={meta.get('load_s', 0):.1f}s")
    if baseline:
        bmeta = baseline.get("meta", {})
        bgit = f"{bmeta.get('git', {}).get('branch', '?')}@{bmeta.get('git', {}).get('commit', '?')}"
        print(f"vs baseline  | {bmeta.get('label', '?')} | {bgit} | {bmeta.get('timestamp', '')}")
    print("-" * 96)

    if baseline:
        print(f"{'Case':<8} {'Prompt':>7} {'PP t/s':>8} {'dPP':>7} {'TG t/s':>8} {'dTG':>7} {'Acc%':>6} {'Len':>5} {'Hash':<12} {'Parity'}")
    else:
        print(f"{'Case':<8} {'Prompt':>7} {'PP t/s':>8} {'TG t/s':>8} {'Acc%':>6} {'Len':>5} {'Wall':>6} {'Hash':<12}")

    parity_diffs = 0
    for name, c in cases.items():
        acc_str = f"{c['draft_acc_pct']:5.1f}%" if c.get("draft_acc_pct") is not None else "    -"
        len_str = f"{c['mean_len']:5.2f}" if c.get("mean_len") is not None else "    -"
        ptok = c["prompt_n"]
        if baseline and name in base_cases:
            bc = base_cases[name]
            same = (c["sha256"] == bc["sha256"])
            if not same:
                parity_diffs += 1
            p_str = "EXACT" if same else f"DIFF({bc['sha256'][:6]})"
            print(
                f"{name:<8} {ptok:>7d} {c['pp_tps']:>8.1f} {fmt_delta(c['pp_tps'], bc['pp_tps']):>7} "
                f"{c['tg_tps']:>8.1f} {fmt_delta(c['tg_tps'], bc['tg_tps']):>7} "
                f"{acc_str:>6} {len_str:>5} {c['sha256']:<12} {p_str}"
            )
        else:
            print(
                f"{name:<8} {ptok:>7d} {c['pp_tps']:>8.1f} {c['tg_tps']:>8.1f} "
                f"{acc_str:>6} {len_str:>5} {c['wall_s']:>5.1f}s {c['sha256']:<12}"
            )

    log_info = result.get("log_stats", {})
    mc = log_info.get("moe_cache") or {}
    if mc:
        print("-" * 96)
        extras = []
        if log_info.get("elastic_mib"):
            extras.append(f"elastic={log_info['elastic_mib']:.0f} MiB")
        if log_info.get("mtp_shared"):
            extras.append("MTP=shared-GPU-cache")
        extra_s = (" | " + " | ".join(extras)) if extras else ""
        print(
            f"MoE cache (decode): hit={mc['hit_rate_pct']:.2f}% "
            f"(hits={mc['hits']}, misses={mc['misses']}, cpu={mc['cpu_misses']}, "
            f"uploaded={mc['uploaded_mib']:.1f} MiB){extra_s}"
        )
    print("=" * 96)
    return parity_diffs


def strip_flag_group(flags: list[str], remove_keys: set[str]) -> list[str]:
    """Remove specified CLI flags (and their values if non-boolean) from a flag list."""
    bool_flags = {
        "--jinja", "--no-jinja", "--cpu-moe", "--vram-elastic", "--mmproj-on-demand",
        "--prefill-borrow", "--no-mmproj-offload", "--kvu", "--kv-unified", "--spec-adaptive",
        "--moe-cache-fit",
    }
    out: list[str] = []
    i = 0
    while i < len(flags):
        tok = flags[i]
        if tok in remove_keys:
            i += 1 if tok in bool_flags else 2
            continue
        out.append(tok)
        i += 1
    return out


def run_single_benchmark(
    args: argparse.Namespace,
    base_flags: list[str],
    model_alias: str,
    label: str,
    selected_cases: list[tuple[str, str, int, str]],
    extra_env: dict[str, str],
    log_path: Path | None,
) -> dict:
    """Spawn llama-server once (or hit --url), execute selected_cases, and return structured results."""
    proc: subprocess.Popen | None = None
    tmp_log_file = None
    load_s = 0.0
    server_cmd: list[str] = []

    if args.url:
        base_url = args.url.rstrip("/")
    else:
        base_url = f"http://127.0.0.1:{args.port}"
        cmd_prefix = [str(args.bin), "serve"] if args.bin.name == "llama" else [str(args.bin)]
        server_cmd = cmd_prefix + ["--host", "127.0.0.1", "--port", str(args.port), "-lv", "4"] + base_flags
        env = os.environ.copy()
        env.update(extra_env)

        if log_path is None:
            tmp_log_file = tempfile.NamedTemporaryFile(prefix="ashlar_bench_", suffix=".log", delete=False)
            log_path = Path(tmp_log_file.name)
            tmp_log_file.close()
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nStarting {' '.join(cmd_prefix)} ({label}) on {base_url} ...", flush=True)
        lf = open(log_path, "wb")
        proc = subprocess.Popen(server_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            load_s = wait_server_ready(base_url, proc)
            print(f"Ready in {load_s:.1f}s. Running {len(selected_cases)} case(s)...", flush=True)
        except Exception as e:
            proc.kill()
            proc.wait()
            lf.close()
            raise RuntimeError(f"{e} (see server log: {log_path})") from e

    cases_out: dict[str, dict] = {}
    try:
        for name, prompt, ntok, desc in selected_cases:
            print(f"  -> {name:<8} ({desc}) ...", end="", flush=True)
            # /v1/status can answer 200 while the model is still loading; tolerate 503s here
            deadline = time.monotonic() + 300
            while True:
                try:
                    res = run_chat_case(base_url, model_alias, prompt, ntok, args.thinking, args.timeout)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 503 and time.monotonic() < deadline:
                        time.sleep(2.0)
                        continue
                    raise
            cases_out[name] = res
            print(f" pp={res['pp_tps']:6.1f} t/s | tg={res['tg_tps']:5.1f} t/s | {res['sha256']}", flush=True)
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            lf.close()
            time.sleep(1.0)

    log_stats = parse_server_log(log_path) if log_path is not None else {}
    drafts = log_stats.get("per_task_draft", [])
    if len(drafts) == len(selected_cases):
        for (name, _, _, _), dr in zip(selected_cases, drafts):
            cases_out[name]["draft_acc_pct"] = dr["acc"]
            cases_out[name]["mean_len"] = dr["mean_len"]
    else:
        for c in cases_out.values():
            if c.get("draft_n", 0) > 0:
                c["draft_acc_pct"] = round(c["draft_n_accepted"] / c["draft_n"] * 100.0, 1)

    if tmp_log_file is not None and log_path is not None:
        try:
            log_path.unlink()
        except OSError:
            pass

    return {
        "meta": {
            "label": label,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": get_git_info(),
            "load_s": round(load_s, 2),
            "command": server_cmd,
            "cases": [c[0] for c in selected_cases],
            "thinking": args.thinking,
        },
        "cases": cases_out,
        "log_stats": {
            "moe_cache": log_stats.get("moe_cache", {}),
            "elastic_mib": log_stats.get("elastic_mib"),
            "mtp_shared": log_stats.get("mtp_shared", False),
        },
    }


def run_calibrate(
    args: argparse.Namespace,
    base_flags: list[str],
    model_alias: str,
    label: str,
    extra_env: dict[str, str],
) -> int:
    """Sweep model/hardware-sensitive speculative (& optionally borrow) knobs and emit config.ini."""
    case_map = {c[0]: c for c in ALL_CASES}
    spec_keys = {
        "--spec-type", "--spec-draft-n-max", "--spec-draft-n-min",
        "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max",
        "--spec-ngram-size-n", "--spec-ngram-size-m",
    }
    clean_flags = strip_flag_group(base_flags, spec_keys)

    spec_candidates = [
        (
            "mtp_n2",
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
            {"spec-type": "draft-mtp", "spec-draft-n-max": "2"},
        ),
        (
            "mtp_n3",
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
            {"spec-type": "draft-mtp", "spec-draft-n-max": "3"},
        ),
        (
            "mtp_n2+ngram_mod_12",
            [
                "--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "2",
                "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-min", "6", "--spec-ngram-mod-n-max", "12",
            ],
            {
                "spec-type": "draft-mtp,ngram-mod", "spec-draft-n-max": "2",
                "spec-ngram-mod-n-match": "8", "spec-ngram-mod-n-min": "6", "spec-ngram-mod-n-max": "12",
            },
        ),
        (
            "mtp_n2+ngram_simple_12",
            [
                "--spec-type", "draft-mtp,ngram-simple", "--spec-draft-n-max", "2",
                "--spec-ngram-size-n", "8", "--spec-ngram-size-m", "12",
            ],
            {
                "spec-type": "draft-mtp,ngram-simple", "spec-draft-n-max": "2",
                "spec-ngram-size-n": "8", "spec-ngram-size-m": "12",
            },
        ),
    ]

    cal_cases = [case_map["short2k"], case_map["warm_fu"], case_map["struct"]]
    if args.calibrate == "full":
        cal_cases.append(case_map["long24k"])

    print(f"=== Ashlar Calibration ({args.calibrate}) for {label} ===")
    rows = []
    ref_hashes: dict[str, str] = {}
    for cname, cflags, cini in spec_candidates:
        try:
            res = run_single_benchmark(
                args, clean_flags + cflags, model_alias, f"{label}:{cname}", cal_cases, extra_env, None,
            )
        except Exception as e:
            print(f"  [SKIP] {cname} failed: {e}", file=sys.stderr)
            continue
        cases = res["cases"]
        if not ref_hashes:
            ref_hashes = {k: v["sha256"] for k, v in cases.items()}
        parity_ok = all(cases[k]["sha256"] == ref_hashes[k] for k in cases if k in ref_hashes)
        # Weighted score: warm prose (0.45) + structured/code (0.35) + cold/long (0.20)
        warm = cases["warm_fu"]["tg_tps"]
        struc = cases["struct"]["tg_tps"]
        other = cases["long24k"]["tg_tps"] if "long24k" in cases else cases["short2k"]["tg_tps"]
        score = 0.45 * warm + 0.35 * struc + 0.20 * other
        rows.append((score, cname, cflags, cini, res, parity_ok))

    if not rows:
        print("ERROR: No calibration candidates succeeded.", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: r[0], reverse=True)
    print("\n" + "=" * 98)
    print(f"Calibration Ranking | {label} ({args.calibrate})")
    print("-" * 98)
    hdr_extra = f"{'long24k':>8}" if args.calibrate == "full" else f"{'short2k':>8}"
    print(f"{'Rank':<5} {'Candidate':<24} {'Score':>7} {'warm_fu':>8} {'struct':>8} {hdr_extra} {'Hit%':>7} {'Parity'}")
    for idx, (score, cname, _, _, res, parity_ok) in enumerate(rows, 1):
        cs = res["cases"]
        extra_v = cs["long24k"]["tg_tps"] if "long24k" in cs else cs["short2k"]["tg_tps"]
        hit = res.get("log_stats", {}).get("moe_cache", {}).get("hit_rate_pct")
        hit_s = f"{hit:6.2f}%" if hit is not None else "    n/a"
        print(
            f"#{idx:<4} {cname:<24} {score:>7.1f} {cs['warm_fu']['tg_tps']:>8.1f} "
            f"{cs['struct']['tg_tps']:>8.1f} {extra_v:>8.1f} {hit_s:>7} {'EXACT' if parity_ok else 'DIFF'}"
        )

    best_score, best_name, best_flags, best_ini, best_res, _ = rows[0]

    # Optional Stage 2 in --calibrate full: sweep prefill-borrow-sync-warm on long24k
    best_sync_warm = None
    if args.calibrate == "full" and "--prefill-borrow" in clean_flags:
        print(f"\n--- Stage 2: Calibrating --prefill-borrow-sync-warm on long24k (with {best_name}) ---")
        base2 = strip_flag_group(clean_flags + best_flags, {"--prefill-borrow-sync-warm"})
        warm_rows = []
        for sw in (128, 256, 512):
            try:
                r2 = run_single_benchmark(
                    args, base2 + ["--prefill-borrow-sync-warm", str(sw)],
                    model_alias, f"{label}:sync_warm={sw}", [case_map["long24k"]], extra_env, None,
                )
                tg = r2["cases"]["long24k"]["tg_tps"]
                pp = r2["cases"]["long24k"]["pp_tps"]
                warm_rows.append((tg, pp, sw))
            except Exception as e:
                print(f"  [SKIP] sync_warm={sw} failed: {e}", file=sys.stderr)
        if warm_rows:
            warm_rows.sort(key=lambda x: x[0], reverse=True)
            best_sync_warm = warm_rows[0][2]
            print("  sync-warm ranking: " + ", ".join(f"{sw} -> tg={tg:.1f} t/s (pp={pp:.0f})" for tg, pp, sw in warm_rows))

    print("\n--- Recommended config.ini snippet ---")
    print(f"[{args.preset or label}]")
    for k, v in best_ini.items():
        print(f"{k} = {v}")
    if best_sync_warm is not None:
        print(f"prefill-borrow-sync-warm = {best_sync_warm}")
    print("=" * 98)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        out_doc = {
            "meta": {"label": label, "mode": args.calibrate, "winner": best_name, "recommended_ini": best_ini},
            "winner_result": best_res,
            "candidates": [{"name": r[1], "score": round(r[0], 2), "parity": r[5], "cases": r[4]["cases"]} for r in rows],
        }
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(out_doc, f, indent=2)
        print(f"Saved calibration report to {args.save}")
    return 0


def main() -> int:
    # Split optional `-- <extra llama-server flags>` before argparse
    argv = sys.argv[1:]
    extra_server_flags: list[str] = []
    if "--" in argv:
        idx = argv.index("--")
        extra_server_flags = argv[idx + 1:]
        argv = argv[:idx]

    ap = argparse.ArgumentParser(description="Benchmark & calibrate llama-server speed, MTP acceptance, and greedy parity.")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help=f"Path to llama or llama-server binary (default: {DEFAULT_BIN})")
    ap.add_argument("--config", type=Path, help="Path to llama-server models config.ini")
    ap.add_argument("--preset", type=str, help="Preset section name inside --config (e.g. Qwen4-35B-A3B-Q4_K_XL)")
    ap.add_argument("--model", "-m", type=str, help="Model path (standalone mode) or model alias (with --url)")
    ap.add_argument("--url", type=str, help="Benchmark an already-running server URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--port", type=int, default=18199, help="Local port for spawned llama-server (default: 18199)")
    ap.add_argument("--cases", type=str, help="Comma-separated subset of cases: " + ",".join(c[0] for c in ALL_CASES))
    ap.add_argument("--quick", action="store_true", help="Run quick 3-case suite: " + ",".join(QUICK_CASES))
    ap.add_argument(
        "--calibrate", nargs="?", const="spec", choices=["spec", "full"],
        help="Auto-calibrate speculative decoding knobs ('spec', ~90s) or spec + borrow sync-warm ('full', ~3m) and print recommended config.ini snippet",
    )
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode in chat_template_kwargs")
    ap.add_argument("--save", type=Path, help="Save structured JSON result to this file")
    ap.add_argument("--compare", type=Path, help="Compare against a previously saved JSON baseline")
    ap.add_argument("--log", type=Path, help="Keep llama-server log at this path (default: temporary file)")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env var for llama-server (repeatable)")
    ap.add_argument("--timeout", type=int, default=300, help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument("--force", action="store_true", help="Spawn server even if another GPU compute process is active")
    ap.add_argument("--label", type=str, help="Custom label for this run")
    args = ap.parse_args(argv)

    if args.quick and args.cases:
        ap.error("Specify either --quick or --cases, not both.")
    if args.calibrate and args.url:
        ap.error("--calibrate requires spawning llama-server (use --config + --preset or --model, not --url).")

    extra_env: dict[str, str] = {}
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"Invalid --env '{kv}', expected KEY=VAL")
        ek, ev = kv.split("=", 1)
        extra_env[ek] = ev

    base_flags: list[str] = []
    if args.url:
        model_alias = args.model or args.preset or "model"
        label = args.label or f"live:{model_alias}"
    else:
        if not args.bin.exists():
            ap.error(f"server binary not found: {args.bin}")
        if not args.force:
            gpu_procs = check_gpu_idle()
            if gpu_procs:
                print("ERROR: Active GPU compute process(es) detected (pass --force or use --url):", file=sys.stderr)
                for p in gpu_procs:
                    print(f"  {p}", file=sys.stderr)
                return 2
        if args.config:
            if not args.preset:
                ap.error("--preset is required when using --config")
            ini_flags, model_alias = parse_llama_config_ini(args.config, args.preset)
            base_flags.extend(ini_flags)
            label = args.label or args.preset
        elif args.model:
            base_flags.extend(["-m", args.model])
            model_alias = Path(args.model).stem
            label = args.label or model_alias
        else:
            ap.error("Provide --url, (--config + --preset), or --model")
        base_flags.extend(extra_server_flags)

    if args.calibrate:
        return run_calibrate(args, base_flags, model_alias, label, extra_env)

    if args.cases:
        wanted = [s.strip() for s in args.cases.split(",") if s.strip()]
    elif args.quick:
        wanted = list(QUICK_CASES)
    else:
        wanted = [c[0] for c in ALL_CASES]

    case_map = {c[0]: c for c in ALL_CASES}
    for w in wanted:
        if w not in case_map:
            ap.error(f"Unknown case '{w}'. Valid: {', '.join(case_map)}")
    selected_cases = [case_map[w] for w in wanted]

    baseline = None
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            baseline = json.load(f)

    try:
        result = run_single_benchmark(args, base_flags, model_alias, label, selected_cases, extra_env, args.log)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    parity_diffs = print_summary(result, baseline)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved baseline JSON to {args.save}")

    return 0 if parity_diffs == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
