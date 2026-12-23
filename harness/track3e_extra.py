#!/usr/bin/env python3
"""Track 3E supplemental checks for BAKI:
  1. multihop_qa: 3 deterministic 3-hop long-context QA probes (~32K-48K tokens).
  2. mmap_mlock: verify --load-mode mmap+mlock behavior, mlock warnings, RSS, VRAM, swap delta.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402
import quality_screen as qs  # noqa: E402

HOST = "127.0.0.1"
PORT = 8092
BASE_URL = f"http://{HOST}:{PORT}"

FILLER_SEGS = [
    (
        "Section note: Distributed telemetry collectors batch histogram snapshots across storage nodes "
        "to bound coordinator CPU overhead while retaining percentile accuracy over rolling windows. "
    ),
    (
        "Architecture note: Deterministic batching and explicit memory reservations prevent transient "
        "allocation jitter during mixed prefill and speculative verification workloads. "
    ),
    (
        "Operations note: Routine checksum verification across immutable release artifacts guards "
        "against accidental drift between certified binaries and production launchers. "
    ),
]


def chat(prompt: str, max_tokens: int = 1024, budget: int = 1024, timeout_s: float = 300.0) -> dict[str, Any]:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
        "reasoning_budget": budget,
        "reasoning_budget_tokens": budget,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        ev = json.loads(r.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    msg = ev["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = ev.get("timings") or {}
    return {
        "wall_s": wall_s,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(timings.get("prompt_ms") or 0.0, 2),
        "pp_tps": round(timings.get("prompt_per_second") or 0.0, 2),
        "predicted_n": timings.get("predicted_n"),
        "tg_tps": round(timings.get("predicted_per_second") or 0.0, 2),
        "finish_reason": ev["choices"][0].get("finish_reason"),
        "content": content,
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
    }


def build_multihop_prompt(repeats: int, clue1: str, clue2: str, clue3: str, question: str, filler_idx: int) -> str:
    filler = FILLER_SEGS[filler_idx % len(FILLER_SEGS)]
    p1 = int(repeats * 0.15)
    p2 = int(repeats * 0.50)
    p3 = int(repeats * 0.85)
    chunks = [
        filler * p1,
        f"\n\n[AUDIT RECORD 1]\n{clue1}\n[/AUDIT RECORD 1]\n\n",
        filler * (p2 - p1),
        f"\n\n[AUDIT RECORD 2]\n{clue2}\n[/AUDIT RECORD 2]\n\n",
        filler * (p3 - p2),
        f"\n\n[AUDIT RECORD 3]\n{clue3}\n[/AUDIT RECORD 3]\n\n",
        filler * (repeats - p3),
        f"\n\nQuestion (use all three audit records): {question}\n"
        "Output ONLY the final answer token with no extra commentary.",
    ]
    return "".join(chunks)


def start_guarded(binary: str, ld_path: str, server_args: list[str], log_path: str):
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = ld_path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [binary, "--host", HOST, "--port", str(PORT)] + list(server_args)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

    def on_abort(reason: str) -> None:
        print(f"[GUARD ABORT] {reason}", file=sys.stderr, flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass

    mon = guard.GuardMonitor(pid=proc.pid, interval_s=0.5, on_abort=on_abort).start()
    load_s = qs.wait_health(timeout_s=240.0, proc=proc)
    return proc, log_f, mon, cmd, load_s


def run_multihop(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))
    preflight = guard.check_idle_preflight()

    probes = [
        {
            "id": "mh_32k_arithmetic_chain",
            "repeats": 1150,  # ~32K tokens
            "clue1": "Project ORION is assigned to Lead Engineer MARCUS_VALE.",
            "clue2": "MARCUS_VALE manages Warehouse Cluster KESTREL-7 with base allocation 340 units.",
            "clue3": "Warehouse Cluster KESTREL-7 applies a seasonal multiplier of 3 and subtracts 47 reserved units.",
            "question": "Compute the final net allocation for Project ORION.",
            "expected": "973",
            "check": lambda s: bool(re.search(r"\b973\b", s)),
        },
        {
            "id": "mh_40k_codename_chain",
            "repeats": 1450,  # ~40K tokens
            "clue1": "Backup Vault NORTHSTAR mirrors Primary Region EUROPA-WEST.",
            "clue2": "Primary Region EUROPA-WEST rotates its key schedule using Algorithm CYPRESS-9.",
            "clue3": "Algorithm CYPRESS-9 produces the recovery tag VERDANT-8421-SIGMA.",
            "question": "What is the exact recovery tag required for Backup Vault NORTHSTAR?",
            "expected": "VERDANT-8421-SIGMA",
            "check": lambda s: "VERDANT-8421-SIGMA" in s.upper(),
        },
        {
            "id": "mh_48k_port_chain",
            "repeats": 1750,  # ~48K tokens
            "clue1": "Service HERMES_GATE routes audit traffic to Proxy Tier AMBER-4.",
            "clue2": "Proxy Tier AMBER-4 forwards packets to Collector Host BOREAL-12.",
            "clue3": "Collector Host BOREAL-12 accepts telemetry on TCP port 19473.",
            "question": "Which TCP port receives audit traffic from Service HERMES_GATE?",
            "expected": "19473",
            "check": lambda s: bool(re.search(r"\b19473\b", s)),
        },
    ]

    result: dict[str, Any] = {"mode": "multihop_qa", "preflight": asdict(preflight), "probes": []}
    proc = log_f = mon = None
    try:
        proc, log_f, mon, cmd, load_s = start_guarded(args.binary, args.ld_library_path, args.server_arg, log_path)
        result["cmd"] = cmd
        result["load_s"] = load_s
        result["loaded_snapshot"] = asdict(guard.snapshot(proc.pid))

        passed = 0
        for idx, p in enumerate(probes):
            prompt = build_multihop_prompt(p["repeats"], p["clue1"], p["clue2"], p["clue3"], p["question"], idx)
            r = chat(prompt, max_tokens=1024, budget=1024, timeout_s=360.0)
            ok = p["check"](r["content"])
            passed += int(ok)
            result["probes"].append({
                "id": p["id"],
                "expected": p["expected"],
                "pass": ok,
                "prompt_n": r["prompt_n"],
                "prompt_ms": r["prompt_ms"],
                "pp_tps": r["pp_tps"],
                "predicted_n": r["predicted_n"],
                "tg_tps": r["tg_tps"],
                "finish_reason": r["finish_reason"],
                "reasoning_chars": r["reasoning_chars"],
                "content_preview": r["content"][:200],
            })
            print(f"[{p['id']}] prompt_n={r['prompt_n']} pp={r['pp_tps']} tg={r['tg_tps']} pass={ok} out={r['content'][:60]!r}", flush=True)
        result["passed"] = passed
        result["total"] = len(probes)
        result["pass"] = passed == len(probes)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["pass"] = False
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = qs.stop_server(proc, log_f)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path} pass={result.get('pass')} passed={result.get('passed')}/{result.get('total')}", flush=True)
    return 0 if result.get("pass") else 1


def run_mmap_mlock(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))
    preflight = guard.check_idle_preflight()

    def get_swap_mib() -> float:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("SwapTotal:"):
                st = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                sf = int(line.split()[1])
        return round((st - sf) / 1024.0, 2)

    swap_before = get_swap_mib()
    # Read live llama-swap memlock limit (read-only) for provenance
    swap_proc_limits = None
    try:
        pid_out = subprocess.check_output(["pgrep", "-x", "llama-swap"], text=True).strip().splitlines()
        if pid_out:
            for line in Path(f"/proc/{pid_out[0]}/limits").read_text().splitlines():
                if "Max locked memory" in line:
                    swap_proc_limits = line.strip()
    except Exception:
        pass

    result: dict[str, Any] = {
        "mode": "mmap_mlock",
        "preflight": asdict(preflight),
        "swap_before_mib": swap_before,
        "shell_rlimit_memlock": list(__import__("resource").getrlimit(__import__("resource").RLIMIT_MEMLOCK)),
        "live_llama_swap_memlock_limit": swap_proc_limits,
        "runs": [],
    }
    proc = log_f = mon = None
    try:
        proc, log_f, mon, cmd, load_s = start_guarded(args.binary, args.ld_library_path, args.server_arg, log_path)
        result["cmd"] = cmd
        result["load_s"] = load_s
        snap_loaded = guard.snapshot(proc.pid)
        result["loaded_snapshot"] = asdict(snap_loaded)
        result["swap_after_load_mib"] = get_swap_mib()
        result["proc_rlimit_memlock"] = [
            line.strip()
            for line in Path(f"/proc/{proc.pid}/limits").read_text().splitlines()
            if "Max locked memory" in line
        ]

        prompts = [
            ("warmup", "Reply with OK."),
            ("coding", "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumerics."),
            ("reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?"),
            ("json", 'Return ONLY valid JSON: {"service":"glimmer","quant":"IQ3_S","ctx_slots":2,"kv_type":"q8_0"}'),
        ]
        for tag, prompt in prompts:
            r = chat(prompt, max_tokens=512, budget=512, timeout_s=180.0)
            result["runs"].append({
                "tag": tag,
                "prompt_n": r["prompt_n"],
                "predicted_n": r["predicted_n"],
                "tg_tps": r["tg_tps"],
                "finish_reason": r["finish_reason"],
            })
            print(f"[mmap+mlock:{tag}] pred={r['predicted_n']} tg={r['tg_tps']} finish={r['finish_reason']}", flush=True)

        swap_after = get_swap_mib()
        result["swap_after_mib"] = swap_after
        result["swap_delta_mib"] = round(swap_after - swap_before, 2)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = qs.stop_server(proc, log_f)
        log_text = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
        mlock_lines = [ln for ln in log_text.splitlines() if re.search(r"mlock|mmap|lock", ln, re.I) and "block" not in ln.lower()]
        mlock_warnings = [ln for ln in mlock_lines if re.search(r"warn|fail|error|cannot|unable", ln, re.I)]
        result["mlock_log_lines"] = mlock_lines[:40]
        result["mlock_warning_count"] = len(mlock_warnings)
        result["mlock_warnings"] = mlock_warnings[:20]
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            f"WROTE {out_path} swap_delta={result.get('swap_delta_mib')} mlock_warnings={result['mlock_warning_count']}",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multihop_qa", "mmap_mlock"], required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "multihop_qa":
        return run_multihop(args)
    return run_mmap_mlock(args)


if __name__ == "__main__":
    raise SystemExit(main())
