#!/usr/bin/env python3
"""Gate 4: 30-minute guarded mixed-concurrency soak for Muse-Glimmer-1.5-30B on BAKI.

Binds strictly to 127.0.0.1:8092 under baki_guard.py preflight and GuardMonitor
(abort at junction >= 98C or free VRAM < 512 MiB). Cycles:
  - Single-slot deterministic greedy code_edit + json_structured (exact SHA parity every cycle)
  - Single-slot reason_low (temp=0.6, reasoning_budget=1536, max_tokens=3072)
  - Concurrent 2-slot 8K+8K dual decode with passkey checks (SOAK-A-101, SOAK-B-202) & ITL
  - Every 3rd cycle: 24K needle recall (SOAK-N-909)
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
    ap.add_argument("--duration-s", type=int, default=1800)
    ap.add_argument("--device", default="ROCm0")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--n-max", type=int, default=15)
    ap.add_argument("--extra-server-arg", action="append", default=[])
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
        "duration_target_s": args.duration_s,
        "preflight": asdict(preflight),
        "extra_server_args": list(args.extra_server_arg),
        "cycles": [],
    }

    code_edit_p = next(w for w in pb.WORKLOAD_PROMPTS if w["id"] == "code_edit")
    json_p = next(w for w in pb.WORKLOAD_PROMPTS if w["id"] == "json_structured")
    reason_p = next(w for w in pb.WORKLOAD_PROMPTS if w["id"] == "reason_low")

    hay_a = pb.make_haystack(8000, [(0.3, "SOAK_A", "SOAK-A-101")])
    hay_b = pb.make_haystack(8000, [(0.7, "SOAK_B", "SOAK-B-202")])
    hay_n = pb.make_haystack(24000, [(0.5, "SOAK_N", "SOAK-N-909")])

    msg_a = [{"role": "user", "content": hay_a + "\n\nState the exact passkey for SOAK_A, then write a concise 150-word explanation of how KV cache quantization saves VRAM."}]
    msg_b = [{"role": "user", "content": hay_b + "\n\nState the exact passkey for SOAK_B, then write a concise 150-word explanation of how speculative decoding verifies draft blocks."}]
    msg_n = [{"role": "user", "content": hay_n + "\n\nReturn ONLY the exact secret passkey for SOAK_N."}]

    proc = None
    log_f = None
    mon = None
    errors = 0
    parity_mismatches = 0
    passkey_ok = 0
    passkey_total = 0
    ref_code_sha: str | None = None
    ref_json_sha: str | None = None

    try:
        proc, log_f = pb.start_server(
            args.binary, args.model, args.draft, args.n_max,
            args.ctx, args.parallel, args.ctk, args.ctv, args.ub, args.batch,
            args.device, env, log_path,
            reasoning_budget=1536,
            extra_server_args=args.extra_server_arg,
        )

        def on_abort(reason: str) -> None:
            print(f"[GUARD ABORT] {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        mon = guard.GuardMonitor(pid=proc.pid, interval_s=1.0, on_abort=on_abort).start()
        result["load_s"] = pb.wait_health(timeout_s=240.0, proc=proc)
        result["loaded_snapshot"] = asdict(guard.snapshot(proc.pid))

        # Warmup
        pb.chat_request([{"role": "user", "content": "Reply OK."}], max_tokens=16, temperature=0.0, reasoning_effort="low", seed=42)

        t0 = time.monotonic()
        cycle_idx = 0
        while time.monotonic() - t0 < args.duration_s:
            cycle_idx += 1
            ct0 = time.monotonic()
            cyc: dict[str, Any] = {"cycle": cycle_idx, "t_elapsed_s": round(ct0 - t0, 1)}
            try:
                r_ce = pb.chat_request(
                    code_edit_p["messages"], max_tokens=code_edit_p["max_tokens"],
                    temperature=0.0, reasoning_effort="low", reasoning_budget=1536, seed=42,
                )
                if ref_code_sha is None:
                    ref_code_sha = r_ce["content_sha16"]
                ce_eq = r_ce["content_sha16"] == ref_code_sha
                if not ce_eq:
                    parity_mismatches += 1

                r_js = pb.chat_request(
                    json_p["messages"], max_tokens=json_p["max_tokens"],
                    temperature=0.0, reasoning_effort="low", reasoning_budget=1536, seed=42,
                )
                if ref_json_sha is None:
                    ref_json_sha = r_js["content_sha16"]
                js_eq = r_js["content_sha16"] == ref_json_sha
                if not js_eq:
                    parity_mismatches += 1

                r_re = pb.chat_request(
                    reason_p["messages"], max_tokens=3072,
                    temperature=0.6, reasoning_effort="low", reasoning_budget=1536, seed=42 + cycle_idx,
                )

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fa = ex.submit(pb.chat_request, msg_a, 1024, 0.0, "low", 512, 100 + cycle_idx, True, 300.0)
                    fb = ex.submit(pb.chat_request, msg_b, 1024, 0.0, "low", 512, 200 + cycle_idx, True, 300.0)
                    ra, rb = fa.result(), fb.result()

                ha = "SOAK-A-101" in ra["content_preview"]
                hb = "SOAK-B-202" in rb["content_preview"]
                passkey_total += 2
                passkey_ok += int(ha) + int(hb)

                snap = guard.snapshot(proc.pid)
                cyc.update({
                    "code_edit_tg": r_ce["tg_tps"],
                    "code_edit_parity": ce_eq,
                    "json_tg": r_js["tg_tps"],
                    "json_parity": js_eq,
                    "reason_tg": r_re["tg_tps"],
                    "dual_sum_tg": round((ra["tg_tps"] or 0.0) + (rb["tg_tps"] or 0.0), 2),
                    "dual_hits": [ha, hb],
                    "dual_itl_max_ms": max(ra["itl_max_ms"] or 0.0, rb["itl_max_ms"] or 0.0),
                    "vram_free_mib": snap.vram_free_mib,
                    "junction_c": snap.junction_c,
                    "swap_used_mib": snap.swap_used_mib,
                })

                if cycle_idx % 3 == 0:
                    rn = pb.chat_request(
                        msg_n, max_tokens=256, temperature=0.0,
                        reasoning_effort="low", reasoning_budget=128, seed=300 + cycle_idx,
                    )
                    hn = "SOAK-N-909" in rn["content_preview"]
                    passkey_total += 1
                    passkey_ok += int(hn)
                    cyc["needle_24k_hit"] = hn
                    cyc["needle_24k_pp"] = rn["pp_tps"]
                    cyc["needle_24k_tg"] = rn["tg_tps"]

                cyc["cycle_wall_s"] = round(time.monotonic() - ct0, 2)
                result["cycles"].append(cyc)
                print(
                    f"[soak c{cycle_idx:02d} t={cyc['t_elapsed_s']:6.1f}s] "
                    f"ce={cyc['code_edit_tg']:.1f} js={cyc['json_tg']:.1f} re={cyc['reason_tg']:.1f} "
                    f"dual={cyc['dual_sum_tg']:.1f} hits={cyc['dual_hits']} par={ce_eq and js_eq} "
                    f"free={snap.vram_free_mib:.0f}MiB junc={snap.junction_c}C",
                    flush=True,
                )
            except Exception as e:
                errors += 1
                cyc["error"] = f"{type(e).__name__}: {e}"
                result["cycles"].append(cyc)
                print(f"[soak c{cycle_idx:02d}] ERROR: {cyc['error']}", file=sys.stderr, flush=True)
                if errors >= 2:
                    break

        elapsed = round(time.monotonic() - t0, 2)
        valid = [c for c in result["cycles"] if "error" not in c]
        n = len(valid)
        drift: dict[str, Any] = {}
        if n >= 3:
            k = max(1, n // 3)
            for key in ("code_edit_tg", "json_tg", "reason_tg", "dual_sum_tg"):
                first = sum(c[key] for c in valid[:k] if c.get(key)) / k
                last = sum(c[key] for c in valid[-k:] if c.get(key)) / k
                drift[key] = {
                    "first_third": round(first, 2),
                    "last_third": round(last, 2),
                    "delta_pct": round(((last / first) - 1.0) * 100.0, 2) if first else None,
                }
        vram_free_vals = [c["vram_free_mib"] for c in valid]
        result["summary"] = {
            "elapsed_s": elapsed,
            "n_cycles": n,
            "errors": errors,
            "parity_mismatches": parity_mismatches,
            "passkey_ok": passkey_ok,
            "passkey_total": passkey_total,
            "ref_code_edit_sha16": ref_code_sha,
            "ref_json_sha16": ref_json_sha,
            "drift": drift,
            "vram_free_first_mib": vram_free_vals[0] if vram_free_vals else None,
            "vram_free_last_mib": vram_free_vals[-1] if vram_free_vals else None,
            "vram_free_drift_mib": round(vram_free_vals[-1] - vram_free_vals[0], 2) if len(vram_free_vals) >= 2 else 0.0,
        }
    except Exception as e:
        errors += 1
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = pb.stop_server(proc, log_f)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)

    return 1 if (errors > 0 or parity_mismatches > 0 or passkey_ok != passkey_total) else 0


if __name__ == "__main__":
    raise SystemExit(main())
