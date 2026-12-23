#!/usr/bin/env python3
"""Track 4A-1: Single-request 96K / 112K / 128K burst needle test under --kv-unified.

Runs strictly against 127.0.0.1:8092 under baki_guard.py preflight + GuardMonitor.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402
import phase0_bench as pb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--ctx", type=int, default=196608)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--n-max", type=int, default=15)
    ap.add_argument("--depths", default="96000,112000", help="Comma-separated approx haystack token targets")
    ap.add_argument("--extra-server-arg", action="append", default=["--kv-unified"])
    ap.add_argument("--min-vram-free-mib", type=float, default=1200.0)
    ap.add_argument("--max-gtt-mib", type=float, default=100.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    preflight = guard.check_idle_preflight()
    result: dict[str, Any] = {
        "mode": "unified_burst_needle",
        "config": {
            "ctx": args.ctx, "parallel": args.parallel,
            "ctk": args.ctk, "ctv": args.ctv,
            "extra_server_arg": list(args.extra_server_arg),
            "depths": [int(x) for x in args.depths.split(",") if x.strip()],
        },
        "preflight": asdict(preflight),
        "tests": [],
    }

    proc = None
    log_f = None
    mon = None
    try:
        proc, log_f = pb.start_server(
            args.binary, args.model, args.draft, args.n_max,
            args.ctx, args.parallel, args.ctk, args.ctv, args.ub, args.batch,
            "ROCm0", env, log_path,
            reasoning_budget=512,
            extra_server_args=list(args.extra_server_arg),
        )

        def on_abort(reason: str) -> None:
            print(f"[GUARD ABORT] {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        mon = guard.GuardMonitor(pid=proc.pid, interval_s=0.5, on_abort=on_abort).start()
        result["load_s"] = pb.wait_health(timeout_s=240.0, proc=proc)
        result["loaded_snapshot"] = asdict(guard.snapshot(proc.pid))

        for depth in result["config"]["depths"]:
            tag = f"{depth // 1000}k"
            needles = [
                (0.10, f"NORTH_{tag}", f"OPAL-{depth // 100}-A"),
                (0.50, f"CENTER_{tag}", f"BERYL-{depth // 100}-B"),
                (0.90, f"SOUTH_{tag}", f"ONYX-{depth // 100}-C"),
            ]
            hay = pb.make_haystack(depth, needles)
            prompt = (
                hay
                + f"\n\nList the exact secret passkeys for NORTH_{tag}, CENTER_{tag}, and SOUTH_{tag} only."
            )
            t0 = time.monotonic()
            r = pb.chat_request(
                [{"role": "user", "content": prompt}],
                max_tokens=192, temperature=0.0, reasoning_effort="low",
                reasoning_budget=128, seed=42, timeout_s=900.0,
            )
            hits = {k: (v in r["content_preview"]) for _, k, v in needles}
            snap = guard.snapshot(proc.pid)
            item = {
                "target_tokens": depth,
                "prompt_n": r["prompt_n"],
                "pp_tps": r["pp_tps"],
                "tg_tps": r["tg_tps"],
                "ttft_ms": r["ttft_ms"],
                "wall_s": round(time.monotonic() - t0, 3),
                "draft_accept_rate": r["draft_accept_rate"],
                "needles": hits,
                "needles_passed": sum(1 for ok in hits.values() if ok),
                "needles_total": len(needles),
                "pass": all(hits.values()),
                "vram_free_mib": snap.vram_free_mib,
                "gtt_used_mib": snap.gtt_used_mib,
                "content_preview": r["content_preview"],
            }
            result["tests"].append(item)
            print(
                f"[needle {tag}] prompt_n={item['prompt_n']} pp={item['pp_tps']} tg={item['tg_tps']} "
                f"hits={item['needles_passed']}/{item['needles_total']} free={snap.vram_free_mib:.1f}MiB",
                flush=True,
            )
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = pb.stop_server(proc, log_f)
        if Path(log_path).exists():
            txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
            kv_lines = [
                ln.strip()[:220] for ln in txt.splitlines()
                if any(k in ln for k in ("kv_unified", "fused_kv_rows", "kv_rows", "creating", "KV buffer", "compute buffer", "SWA"))
            ]
            result["kv_log_lines"] = kv_lines[:30]
        tel = result.get("telemetry") or {}
        gates = {
            "no_error": "error" not in result and tel.get("abort_reason") is None,
            "all_needles_pass": bool(result["tests"]) and all(t["pass"] for t in result["tests"]),
            "vram_free_ge_min": (tel.get("vram_free_min_mib") or 0.0) >= args.min_vram_free_mib,
            "gtt_lt_max": (tel.get("gtt_used_max_mib") or 9999.0) < args.max_gtt_mib,
            "junction_lt_98": (tel.get("junction_max_c") or 0.0) < 98.0,
        }
        result["gates"] = gates
        result["pass"] = all(gates.values())
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path} pass={result['pass']} gates={gates}", flush=True)

    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
