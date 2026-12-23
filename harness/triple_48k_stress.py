#!/usr/bin/env python3
"""Worst-case triple-slot ~45K-token concurrent VRAM margin stress test for BAKI (3x64K).

Fills ALL 3 slots concurrently to ~45,000 tokens inside 3x64K (196,608, q8_0/q8_0)
with active DFlash-2 checkpoints, verifies 3/3 passkeys, 0 OOM/errors,
vram_free_min >= 1200 MiB, gtt_used_max < 100 MiB, and clean idle return.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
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

FILLERS = [
    (
        "In distributed GPU serving, predictable memory reservation prevents sudden out-of-memory failures "
        "during bursty concurrent prompt ingestion and speculative verification windows. "
    ),
    (
        "Layered KV cache quantization reduces resident footprint per token while preserving long-range "
        "retrieval accuracy across multi-document analytical workflows and code reviews. "
    ),
    (
        "Cooperative scheduling interleaves short decode verification steps between bounded prefill chunks "
        "to protect interactive tail latency across parallel tenant requests. "
    ),
]


def make_prompt(slot_tag: str, needle_key: str, needle_val: str, filler: str, repeats: int) -> str:
    half = repeats // 2
    before = f"Document {slot_tag} part 1:\n" + (filler * half)
    needle = f"\n\n[VERIFIED RECORD] {needle_key} = {needle_val} [END RECORD]\n\n"
    after = f"Document {slot_tag} part 2:\n" + (filler * (repeats - half))
    q = (
        f"\n\nTask: First output the exact value of `{needle_key}` from the verified record above. "
        "Then write a concise 120-word technical summary discussing memory planning for concurrent LLM inference."
    )
    return before + needle + after + q


def send_slot(prompt: str, max_tokens: int, budget: int) -> dict[str, Any]:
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
    with urllib.request.urlopen(req, timeout=900.0) as r:
        ev = json.loads(r.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    msg = ev["choices"][0]["message"]
    content = msg.get("content") or ""
    timings = ev.get("timings") or {}
    return {
        "wall_s": wall_s,
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "prompt_ms": round(timings.get("prompt_ms") or 0.0, 2),
        "pp_tps": round(timings.get("prompt_per_second") or 0.0, 2),
        "predicted_n": timings.get("predicted_n"),
        "tg_tps": round(timings.get("predicted_per_second") or 0.0, 2),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "finish_reason": ev["choices"][0].get("finish_reason"),
        "content_preview": content[:260],
        "content_len": len(content),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=1800, help="Filler repeats (~25 tok each; 1800 ~ 45K tokens)")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--min-vram-free-mib", type=float, default=1200.0)
    ap.add_argument("--max-gtt-mib", type=float, default=100.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    preflight = guard.check_idle_preflight()
    cmd = [args.binary, "--host", HOST, "--port", str(PORT)] + list(args.server_arg)

    result: dict[str, Any] = {
        "mode": "triple_48k_stress",
        "repeats": args.repeats,
        "cmd": cmd,
        "preflight": asdict(preflight),
    }

    proc = None
    log_f = None
    mon = None
    try:
        log_f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

        def on_abort(reason: str) -> None:
            print(f"[GUARD ABORT] {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        mon = guard.GuardMonitor(pid=proc.pid, interval_s=0.5, on_abort=on_abort).start()
        result["load_s"] = qs.wait_health(timeout_s=240.0, proc=proc)
        result["loaded_snapshot"] = asdict(guard.snapshot(proc.pid))

        specs = [
            ("slot_a", "ALPHA", "SLOT_A_45K", "KRYPTON-301", FILLERS[0]),
            ("slot_b", "BETA", "SLOT_B_45K", "TITAN-302", FILLERS[1]),
            ("slot_c", "GAMMA", "SLOT_C_45K", "HYPERION-303", FILLERS[2]),
        ]
        prompts = [(s[0], s[3], make_prompt(s[1], s[2], s[3], s[4], args.repeats)) for s in specs]

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = {name: (val, ex.submit(send_slot, p, args.max_tokens, args.budget)) for name, val, p in prompts}
            n_hit = 0
            for name, (val, fut) in futs.items():
                r = fut.result()
                r["hit"] = val in r["content_preview"]
                n_hit += int(r["hit"])
                result[name] = r
        result["wall_s"] = round(time.monotonic() - t0, 3)
        result["hits"] = f"{n_hit}/3"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = qs.stop_server(proc, log_f)
        tel = result.get("telemetry") or {}
        gates = {
            "no_error": "error" not in result and tel.get("abort_reason") is None,
            "hits_3_of_3": result.get("hits") == "3/3",
            "vram_free_ge_1200": (tel.get("vram_free_min_mib") or 0.0) >= args.min_vram_free_mib,
            "gtt_lt_100": (tel.get("gtt_used_max_mib") or 9999.0) < args.max_gtt_mib,
            "junction_lt_98": (tel.get("junction_max_c") or 0.0) < 98.0,
        }
        result["gates"] = gates
        result["pass"] = all(gates.values())
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path} pass={result['pass']} gates={gates}", flush=True)

    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
