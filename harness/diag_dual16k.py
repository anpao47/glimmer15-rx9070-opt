#!/usr/bin/env python3
"""Track 4B diagnostic: separate prompt-specific DFlash-2 acceptance from
concurrent co-batching / verify-batch-size effects on dual_16k.

Runs strictly against 127.0.0.1:8092 under baki_guard.py preflight + GuardMonitor.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402
import phase0_bench as pb  # noqa: E402


def chat_request_slot(
    messages: list[dict],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    reasoning_budget: int | None = 512,
    seed: int = 42,
    stream: bool = True,
    id_slot: int | None = None,
    cache_prompt: bool = False,
    timeout_s: float = 420.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    if reasoning_budget is not None:
        payload["reasoning_budget"] = reasoning_budget
        payload["reasoning_budget_tokens"] = reasoning_budget

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{pb.BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    t_first: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if stream:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    rc = delta.get("reasoning_content") or ""
                    if c or rc:
                        if t_first is None:
                            t_first = now
                        chunk_times.append(now)
                    if c:
                        content_parts.append(c)
                    if rc:
                        reasoning_parts.append(rc)
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                if ev.get("timings"):
                    timings = ev["timings"]
                if ev.get("usage"):
                    usage = ev["usage"]
        else:
            ev = json.loads(resp.read().decode("utf-8"))
            t_first = time.monotonic()
            msg = ev["choices"][0]["message"]
            content_parts.append(msg.get("content") or "")
            reasoning_parts.append(msg.get("reasoning_content") or "")
            finish_reason = ev["choices"][0].get("finish_reason")
            timings = ev.get("timings") or {}
            usage = ev.get("usage") or {}

    t_end = time.monotonic()
    itls_ms = [round((chunk_times[i] - chunk_times[i - 1]) * 1000.0, 2) for i in range(1, len(chunk_times))]
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    draft_n = timings.get("draft_n") or 0
    draft_acc = timings.get("draft_n_accepted") or 0
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    return {
        "wall_s": round(t_end - t_start, 3),
        "ttft_ms": round((t_first - t_start) * 1000.0, 2) if t_first else None,
        "t_first_abs": t_first,
        "t_end_abs": t_end,
        "prompt_n": timings.get("prompt_n") or usage.get("prompt_tokens"),
        "cache_n": timings.get("cache_n"),
        "predicted_n": pred_n,
        "pp_tps": round(timings["prompt_per_second"], 2) if timings.get("prompt_per_second") else None,
        "tg_tps": round(timings["predicted_per_second"], 2) if timings.get("predicted_per_second") else None,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": round(draft_acc / draft_n, 4) if draft_n else None,
        "itl_max_ms": max(itls_ms) if itls_ms else None,
        "itl_p95_ms": sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))] if itls_ms else None,
        "finish_reason": finish_reason,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "content_preview": content[:220],
        "reasoning_preview": reasoning[:220],
    }


def strip_abs(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    out.pop("t_first_abs", None)
    out.pop("t_end_abs", None)
    return out


def parse_server_log_stats(log_path: str) -> dict[str, Any]:
    txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    warnings = []
    for line in txt.splitlines():
        if any(k in line for k in ("ctx_dft pos_max", "Drafts may degrade", "draft_n", "llama_process returned", "WRN", "ERR")):
            warnings.append(line.strip()[:240])
    # Parse batch / speculative lines if verbose logging emitted them
    n_batch_hist: dict[int, int] = {}
    accept_hist: dict[str, int] = {}
    for m in re.finditer(r"accepted\s+(\d+)/\s*(\d+)\s+draft tokens", txt):
        key = f"{int(m.group(1))}/{int(m.group(2))}"
        accept_hist[key] = accept_hist.get(key, 0) + 1
    for m in re.finditer(r"n_tokens\s*=\s*(\d+)", txt):
        nt = int(m.group(1))
        if 1 <= nt <= 64:
            n_batch_hist[nt] = n_batch_hist.get(nt, 0) + 1
    # Also look for custom diag lines if enabled
    verify_hist: dict[int, int] = {}
    for m in re.finditer(r"DIAG_VERIFY\s+n_decode=(\d+)\s+n_prompt=(\d+)\s+active=(\d+)", txt):
        nd = int(m.group(1))
        verify_hist[nd] = verify_hist.get(nd, 0) + 1
    return {
        "warning_count": len(warnings),
        "warnings_sample": warnings[:25],
        "accept_hist_top": dict(sorted(accept_hist.items(), key=lambda kv: -kv[1])[:20]),
        "verify_batch_hist": dict(sorted(verify_hist.items())),
        "n_tokens_hist": dict(sorted(n_batch_hist.items())) if n_batch_hist else {},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--n-max", type=int, default=15)
    ap.add_argument("--extra-server-arg", action="append", default=[])
    ap.add_argument("--modes", default="solo,dual16k,sync16k,soak8k,itl_freeze")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))

    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["ROCR_VISIBLE_DEVICES"] = "0"
    env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    preflight = guard.check_idle_preflight()
    extra = list(args.extra_server_arg)
    result: dict[str, Any] = {
        "mode": "diag_dual16k",
        "model": Path(args.model).name,
        "config": {
            "ctx": args.ctx, "parallel": args.parallel,
            "ctk": args.ctk, "ctv": args.ctv,
            "batch": args.batch, "ub": args.ub,
            "n_max": args.n_max, "extra_server_arg": extra,
        },
        "preflight": asdict(preflight),
    }

    # Exact dual_16k prompts from phase0_bench.py
    hay_a = pb.make_haystack(15000, [(0.3, "SLOT_A", "LUMEN-1102")])
    hay_b = pb.make_haystack(15000, [(0.7, "SLOT_B", "PRISM-2204")])
    msg_a = [{"role": "user", "content": hay_a + "\n\nState the passkey for SLOT_A, then write a detailed 300-word explanation of how GQA sliding-window KV caching saves memory."}]
    msg_b = [{"role": "user", "content": hay_b + "\n\nState the passkey for SLOT_B, then write a detailed 300-word explanation of how speculative decoding verifies drafted tokens in parallel."}]

    # Exact 8K soak prompts from phase1_soak.py
    hay_sa = pb.make_haystack(8000, [(0.3, "SOAK_A", "SOAK-A-101")])
    hay_sb = pb.make_haystack(8000, [(0.7, "SOAK_B", "SOAK-B-202")])
    msg_sa = [{"role": "user", "content": hay_sa + "\n\nState the exact passkey for SOAK_A, then write a concise 150-word explanation of how KV cache quantization saves VRAM."}]
    msg_sb = [{"role": "user", "content": hay_sb + "\n\nState the exact passkey for SOAK_B, then write a concise 150-word explanation of how speculative decoding verifies draft blocks."}]

    proc = None
    log_f = None
    mon = None
    try:
        proc, log_f = pb.start_server(
            args.binary, args.model, args.draft, args.n_max,
            args.ctx, args.parallel, args.ctk, args.ctv, args.ub, args.batch,
            "ROCm0", env, log_path,
            reasoning_budget=512,
            extra_server_args=extra,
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

        # Warmup
        chat_request_slot([{"role": "user", "content": "Reply OK."}], max_tokens=16, cache_prompt=False)

        if "solo" in modes:
            ra = chat_request_slot(msg_a, max_tokens=1024, reasoning_budget=512, seed=42, id_slot=0, cache_prompt=False)
            rb = chat_request_slot(msg_b, max_tokens=1024, reasoning_budget=512, seed=43, id_slot=0, cache_prompt=False)
            result["solo_16k"] = {
                "sum_tg_tps": round((ra["tg_tps"] or 0) + (rb["tg_tps"] or 0), 2),
                "slot_a": {**strip_abs(ra), "hit": "LUMEN-1102" in ra["content_preview"]},
                "slot_b": {**strip_abs(rb), "hit": "PRISM-2204" in rb["content_preview"]},
            }

        if "dual16k" in modes:
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(chat_request_slot, msg_a, 1024, 0.0, "low", 512, 42, True, 0, False, 420.0)
                fb = ex.submit(chat_request_slot, msg_b, 1024, 0.0, "low", 512, 43, True, 1, False, 420.0)
                ra, rb = fa.result(), fb.result()
            wall = round(time.monotonic() - t0, 3)
            # Compute overlap window
            ov_start = max(ra["t_first_abs"] or 0, rb["t_first_abs"] or 0)
            ov_end = min(ra["t_end_abs"] or 0, rb["t_end_abs"] or 0)
            ov_s = round(max(0.0, ov_end - ov_start), 3)
            result["dual_16k"] = {
                "wall_s": wall,
                "decode_overlap_s": ov_s,
                "sum_tg_tps": round((ra["tg_tps"] or 0) + (rb["tg_tps"] or 0), 2),
                "slot_a": {**strip_abs(ra), "hit": "LUMEN-1102" in ra["content_preview"]},
                "slot_b": {**strip_abs(rb), "hit": "PRISM-2204" in rb["content_preview"]},
            }

        if "sync16k" in modes:
            # Warm both slots with exact prompt prefix using max_tokens=1, cache_prompt=True
            chat_request_slot(msg_a, max_tokens=1, reasoning_budget=512, seed=42, id_slot=0, cache_prompt=True, stream=False)
            chat_request_slot(msg_b, max_tokens=1, reasoning_budget=512, seed=43, id_slot=1, cache_prompt=True, stream=False)
            # Now launch BOTH decodes in lockstep with cache_prompt=True (zero prefill interference!)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(chat_request_slot, msg_a, 1024, 0.0, "low", 512, 42, True, 0, True, 420.0)
                fb = ex.submit(chat_request_slot, msg_b, 1024, 0.0, "low", 512, 43, True, 1, True, 420.0)
                ra, rb = fa.result(), fb.result()
            wall = round(time.monotonic() - t0, 3)
            ov_start = max(ra["t_first_abs"] or 0, rb["t_first_abs"] or 0)
            ov_end = min(ra["t_end_abs"] or 0, rb["t_end_abs"] or 0)
            result["sync_16k_decode_only"] = {
                "wall_s": wall,
                "decode_overlap_s": round(max(0.0, ov_end - ov_start), 3),
                "sum_tg_tps": round((ra["tg_tps"] or 0) + (rb["tg_tps"] or 0), 2),
                "total_predicted_tokens": (ra["predicted_n"] or 0) + (rb["predicted_n"] or 0),
                "true_agg_tps": round(((ra["predicted_n"] or 0) + (rb["predicted_n"] or 0)) / wall, 2) if wall > 0 else None,
                "slot_a": {**strip_abs(ra), "hit": "LUMEN-1102" in ra["content_preview"]},
                "slot_b": {**strip_abs(rb), "hit": "PRISM-2204" in rb["content_preview"]},
            }

        if "soak8k" in modes:
            # Cold & cached 8K+8K soak prompts
            chat_request_slot(msg_sa, max_tokens=1, reasoning_budget=512, seed=101, id_slot=0, cache_prompt=True, stream=False)
            chat_request_slot(msg_sb, max_tokens=1, reasoning_budget=512, seed=201, id_slot=1, cache_prompt=True, stream=False)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(chat_request_slot, msg_sa, 1024, 0.0, "low", 512, 101, True, 0, True, 300.0)
                fb = ex.submit(chat_request_slot, msg_sb, 1024, 0.0, "low", 512, 201, True, 1, True, 300.0)
                ra, rb = fa.result(), fb.result()
            wall = round(time.monotonic() - t0, 3)
            result["soak_8k_sync"] = {
                "wall_s": wall,
                "sum_tg_tps": round((ra["tg_tps"] or 0) + (rb["tg_tps"] or 0), 2),
                "total_predicted_tokens": (ra["predicted_n"] or 0) + (rb["predicted_n"] or 0),
                "true_agg_tps": round(((ra["predicted_n"] or 0) + (rb["predicted_n"] or 0)) / wall, 2) if wall > 0 else None,
                "slot_a": {**strip_abs(ra), "hit": "SOAK-A-101" in ra["content_preview"]},
                "slot_b": {**strip_abs(rb), "hit": "SOAK-B-202" in rb["content_preview"]},
            }

        if "itl_freeze" in modes:
            hay_stall = pb.make_haystack(16000, [(0.5, "STALL_KEY", "NOVA-7788")])
            stall_holder: dict[str, Any] = {}

            def launch_slot2() -> None:
                time.sleep(1.5)
                r2 = chat_request_slot(
                    [{"role": "user", "content": hay_stall + "\n\nReturn only the passkey for STALL_KEY."}],
                    max_tokens=256, reasoning_budget=128, seed=99, id_slot=1, cache_prompt=False, timeout_s=300.0,
                )
                r2["hit"] = "NOVA-7788" in r2["content_preview"]
                stall_holder["slot2"] = strip_abs(r2)

            t2 = threading.Thread(target=launch_slot2)
            t2.start()
            s1 = chat_request_slot(
                [{"role": "user", "content": "Write a detailed 500-word essay comparing sparse MoE and dense transformer inference bottlenecks on consumer GPUs."}],
                max_tokens=640, reasoning_budget=512, seed=77, id_slot=0, cache_prompt=False, timeout_s=300.0,
            )
            t2.join()
            result["itl_freeze_16k"] = {
                "slot1_streaming": strip_abs(s1),
                "slot2_prefill_16k": stall_holder.get("slot2"),
            }
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = pb.stop_server(proc, log_f)
        if Path(log_path).exists():
            result["log_stats"] = parse_server_log_stats(log_path)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)

    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
