#!/usr/bin/env python3
"""Phase 0 guarded server benchmark suite for Muse-Glimmer-1.5-30B on BAKI.

Runs strictly against 127.0.0.1:8092 with card1 idle preflight, thermal/VRAM
guards, D3cold idle observation, cross-backend greedy parity prompts, DFlash-2
sweep (coding, code-edit, reasoning low/medium, JSON tool-call, 16K/48K + 56K
3-depth needle recall), and dual-slot concurrent decode + ITL freeze tests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402

HOST = "127.0.0.1"
PORT = 8092
BASE_URL = f"http://{HOST}:{PORT}"

PARITY_PROMPTS = [
    {
        "id": "coding",
        "messages": [{"role": "user", "content": "Write a concise, bug-free Python function `merge_intervals(intervals)` that merges overlapping [start, end] integer intervals and handles empty input. Return only code."}],
        "reasoning_effort": "low",
        "max_tokens": 256,
    },
    {
        "id": "math",
        "messages": [{"role": "user", "content": "Compute the exact value of sum_{k=1}^{100} k^2. Show the closed-form formula briefly and give the final integer."}],
        "reasoning_effort": "low",
        "max_tokens": 256,
    },
    {
        "id": "json_tool",
        "messages": [{"role": "user", "content": 'Respond ONLY with valid JSON matching {"tool":"read_file","args":{"path":"src/server.cpp","start_line":120,"end_line":180},"reason":"inspect dflash verify"} with no markdown fences.'}],
        "reasoning_effort": "low",
        "max_tokens": 128,
    },
    {
        "id": "reasoning_low",
        "messages": [{"role": "user", "content": "A server has 2 concurrent slots sharing 16 GiB VRAM. Weights take 10.8 GiB, compute takes 1.0 GiB, and each token of KV cache uses 8 KiB. What is the maximum total tokens if 2.0 GiB must stay free?"}],
        "reasoning_effort": "low",
        "max_tokens": 384,
    },
]

CODE_SOURCE = '''"""Async task scheduler with bounded retries and priority queues."""
import asyncio
import heapq
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional


@dataclass(order=True)
class ScheduledTask:
    priority: int
    run_at: float
    seq: int
    task_id: str = field(compare=False)
    fn: Callable[[], Awaitable[Any]] = field(compare=False)
    retries_left: int = field(default=3, compare=False)
    backoff_s: float = field(default=0.25, compare=False)
    timeout_s: float = field(default=30.0, compare=False)


class RetryScheduler:
    def __init__(self, concurrency: int = 4) -> None:
        self._concurrency = concurrency
        self._queue: List[ScheduledTask] = []
        self._seq = 0
        self._results: Dict[str, Any] = {}
        self._errors: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._stopped = False

    async def submit(
        self,
        task_id: str,
        fn: Callable[[], Awaitable[Any]],
        priority: int = 10,
        delay_s: float = 0.0,
        retries: int = 3,
    ) -> None:
        async with self._lock:
            self._seq += 1
            heapq.heappush(
                self._queue,
                ScheduledTask(
                    priority=priority,
                    run_at=time.monotonic() + delay_s,
                    seq=self._seq,
                    task_id=task_id,
                    fn=fn,
                    retries_left=retries,
                ),
            )
'''

WORKLOAD_PROMPTS = [
    {
        "id": "code_gen",
        "messages": [{"role": "user", "content": "Implement a complete, production-ready LRU cache in C++20 with O(1) get/put, optional TTL expiration per entry, and thread safety using std::shared_mutex. Include brief inline comments."}],
        "reasoning_effort": "low",
        "max_tokens": 512,
        "temp": 0.0,
    },
    {
        "id": "code_edit",
        "messages": [{"role": "user", "content": f"Reproduce the following Python file verbatim, adding a `cancel(self, task_id: str) -> bool` method and a `run_forever(self)` worker loop that enforces `self._concurrency` and exponential backoff retries:\n\n```python\n{CODE_SOURCE}\n```"}],
        "reasoning_effort": "low",
        "max_tokens": 640,
        "temp": 0.0,
    },
    {
        "id": "reason_low",
        "messages": [{"role": "user", "content": "Find all positive integers n such that n^2 + 12n + 35 is divisible by n + 4. Prove your answer is complete."}],
        "reasoning_effort": "low",
        "max_tokens": 640,
        "temp": 0.6,
    },
    {
        "id": "reason_med",
        "messages": [{"role": "user", "content": "How many ways can you tile a 2x8 rectangle using 1x2 dominoes and 2x2 squares? Derive the recurrence and compute the exact answer."}],
        "reasoning_effort": "medium",
        "max_tokens": 1024,
        "temp": 0.6,
    },
    {
        "id": "json_structured",
        "messages": [{"role": "user", "content": 'Generate a valid JSON array of 10 synthetic API endpoint specs, each with keys "method", "path", "auth_required" (bool), "rate_limit_rpm" (int), "request_fields" (array of strings), and "response_code" (int). Output ONLY raw JSON.'}],
        "reasoning_effort": "low",
        "max_tokens": 512,
        "temp": 0.0,
    },
]

FILLER_PARA = (
    "In distributed storage engines, compaction schedules balance write amplification against "
    "read latency by grouping immutable SSTables into leveled tiers. Checksum verification occurs "
    "at block boundaries during streaming reads, while bloom filters skip irrelevant segments before "
    "issuing NVMe I/O requests. Telemetry histograms track p50, p95, and p99 tail latencies across "
    "foreground client traffic and background merge workers. "
)


def make_haystack(approx_tokens: int, needles: list[tuple[float, str, str]]) -> str:
    # Rough ~1.18 tokens per word -> ~88 tokens per FILLER_PARA
    est_paras = max(10, int(approx_tokens / 88))
    paras = [f"[Block {i:04d}] {FILLER_PARA}" for i in range(est_paras)]
    for frac, key, val in needles:
        idx = min(len(paras) - 1, max(1, int(len(paras) * frac)))
        paras[idx] = (
            f"[Block {idx:04d}] CRITICAL ARCHIVE RECORD: The secret passkey for {key} is {val}. "
            f"Remember {key}={val}. {FILLER_PARA}"
        )
    return "\n\n".join(paras)


def wait_health(timeout_s: float = 180.0, proc: subprocess.Popen | None = None) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server not healthy within {timeout_s}s")


def chat_request(
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    reasoning_budget: int | None = None,
    seed: int = 42,
    stream: bool = True,
    timeout_s: float = 300.0,
) -> dict:
    payload: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if temperature > 0:
        payload["top_p"] = 0.95
        payload["top_k"] = 64
    if reasoning_budget is not None:
        payload["reasoning_budget"] = reasoning_budget
        payload["reasoning_budget_tokens"] = reasoning_budget

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.monotonic()
    t_first: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings: dict = {}
    usage: dict = {}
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
    full_text = content if content else reasoning
    ttft_ms = round((t_first - t_start) * 1000.0, 2) if t_first else None
    wall_s = round(t_end - t_start, 3)

    prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens")
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens")
    pp_tps = timings.get("prompt_per_second")
    tg_tps = timings.get("predicted_per_second")
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    acc_rate = round(draft_acc / draft_n, 4) if draft_n else None

    return {
        "wall_s": wall_s,
        "ttft_ms": ttft_ms,
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "pp_tps": round(pp_tps, 2) if pp_tps else None,
        "tg_tps": round(tg_tps, 2) if tg_tps else None,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": acc_rate,
        "itl_max_ms": max(itls_ms) if itls_ms else None,
        "itl_p95_ms": sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))] if itls_ms else None,
        "n_stream_chunks": len(chunk_times),
        "finish_reason": finish_reason,
        "content_sha16": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
        "full_sha16": hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()[:16],
        "content_preview": content[:400],
        "reasoning_chars": len(reasoning),
        "timings_raw": timings,
    }


def start_server(
    binary: str,
    model: str,
    draft: str | None,
    n_max: int,
    ctx: int,
    parallel: int,
    ctk: str,
    ctv: str,
    ub: int,
    batch: int,
    device: str | None,
    env: dict[str, str],
    log_path: str,
    reasoning_budget: int | None = None,
    extra_server_args: list[str] | None = None,
) -> tuple[subprocess.Popen, object]:
    cmd = [
        binary,
        "-m", model,
        "-ngl", "99",
        "--ctx-size", str(ctx),
        "--parallel", str(parallel),
        "-ctk", ctk,
        "-ctv", ctv,
        "-fa", "on",
        "-b", str(batch),
        "-ub", str(ub),
        "--jinja",
        "--no-webui",
        "--host", HOST,
        "--port", str(PORT),
    ]
    if device:
        cmd += ["--device", device]
    if draft and n_max > 0:
        cmd += [
            "--model-draft", draft,
            "-ngld", "99",
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", str(n_max),
        ]
        if device:
            cmd += ["--spec-draft-device", device]
    if reasoning_budget is not None:
        cmd += ["--reasoning-budget", str(reasoning_budget)]
    if extra_server_args:
        cmd += list(extra_server_args)

    log_f = open(log_path, "w", encoding="utf-8")
    log_f.write("CMD: " + " ".join(cmd) + "\n\n")
    log_f.flush()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, log_f


def stop_server(proc: subprocess.Popen | None, log_f=None) -> dict:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass
    # Wait briefly for VRAM release
    for _ in range(20):
        s = guard.snapshot()
        if s.vram_used_mib <= guard.IDLE_MAX_USED_VRAM_MIB:
            break
        time.sleep(0.5)
    return asdict(guard.snapshot())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["footprint", "parity", "dflash_sweep", "longctx", "dual"], required=True)
    ap.add_argument("--backend", choices=["hip", "vk"], required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--ld-library-path", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--n-max", type=int, default=15)
    ap.add_argument("--d3cold-wait", type=int, default=25)
    ap.add_argument("--reasoning-budget", type=int, default=2048)
    ap.add_argument("--dual-reasoning-budget", type=int, default=512)
    ap.add_argument("--dual-max-tokens", type=int, default=1024)
    ap.add_argument("--extra-server-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = str(out_path.with_suffix(".server.log"))

    env = os.environ.copy()
    if args.ld_library_path:
        env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if args.backend == "hip":
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["ROCR_VISIBLE_DEVICES"] = "0"

    preflight = guard.check_idle_preflight()
    result: dict = {
        "mode": args.mode,
        "backend": args.backend,
        "config": {
            "ctx": args.ctx,
            "parallel": args.parallel,
            "ctk": args.ctk,
            "ctv": args.ctv,
            "batch": args.batch,
            "ub": args.ub,
            "n_max": args.n_max,
            "draft": bool(args.draft and args.n_max > 0),
            "device": args.device,
        },
        "preflight": asdict(preflight),
    }

    proc = None
    log_f = None
    mon = None
    try:
        t0 = time.monotonic()
        proc, log_f = start_server(
            args.binary, args.model, args.draft, args.n_max,
            args.ctx, args.parallel, args.ctk, args.ctv, args.ub, args.batch,
            args.device, env, log_path,
            reasoning_budget=(
                args.dual_reasoning_budget if args.mode == "dual"
                else (args.reasoning_budget if args.mode in ("dflash_sweep", "longctx") else None)
            ),
            extra_server_args=args.extra_server_arg,
        )

        def on_abort(reason: str) -> None:
            print(f"[GUARD ABORT] {reason}", file=sys.stderr, flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        mon = guard.GuardMonitor(pid=proc.pid, interval_s=0.5, on_abort=on_abort).start()
        load_s = wait_health(timeout_s=240.0, proc=proc)
        loaded_snap = guard.snapshot(proc.pid)
        result["load_s"] = load_s
        result["loaded_snapshot"] = asdict(loaded_snap)

        if args.mode == "footprint":
            # Warm one tiny request so compute buffers allocate cleanly
            warm = chat_request([{"role": "user", "content": "Reply with OK."}], max_tokens=16, temperature=0.0, reasoning_effort="low")
            post_warm_snap = guard.snapshot(proc.pid)
            result["warmup"] = warm
            result["post_warm_snapshot"] = asdict(post_warm_snap)
            # Observe D3cold idle behavior
            idle_snaps = []
            for i in range(args.d3cold_wait):
                time.sleep(1.0)
                if i in (0, 5, 10, 15, 20, args.d3cold_wait - 1):
                    idle_snaps.append({"sec": i + 1, **asdict(guard.snapshot(proc.pid))})
            result["idle_d3cold"] = idle_snaps
            wake = chat_request([{"role": "user", "content": "Reply with AWAKE."}], max_tokens=16, temperature=0.0, reasoning_effort="low")
            result["wake_request"] = wake

        elif args.mode == "parity":
            items = []
            for p in PARITY_PROMPTS:
                r = chat_request(p["messages"], max_tokens=p["max_tokens"], temperature=0.0, reasoning_effort=p["reasoning_effort"], seed=42)
                items.append({"id": p["id"], **r})
            result["parity"] = items

        elif args.mode == "dflash_sweep":
            items = []
            # Brief warmup
            chat_request([{"role": "user", "content": "Say hi."}], max_tokens=16, temperature=0.0, reasoning_effort="low")
            for p in WORKLOAD_PROMPTS:
                r = chat_request(
                    p["messages"],
                    max_tokens=p["max_tokens"],
                    temperature=p["temp"],
                    reasoning_effort=p["reasoning_effort"],
                    reasoning_budget=args.reasoning_budget,
                    seed=42,
                )
                items.append({"id": p["id"], **r})
            result["workloads"] = items

        elif args.mode == "longctx":
            lc = []
            # 16K prefill + decode
            hay16 = make_haystack(16000, [(0.5, "SECTOR_ALPHA", "ORCHID-4821")])
            r16 = chat_request(
                [{"role": "user", "content": hay16 + "\n\nWhat is the secret passkey for SECTOR_ALPHA? Reply concisely with the passkey and a 2-sentence summary of the text."}],
                max_tokens=192, temperature=0.0, reasoning_effort="low", seed=42, timeout_s=300.0,
            )
            r16["needle_hit"] = "ORCHID-4821" in r16["content_preview"]
            lc.append({"id": "ctx_16k", **r16})

            # 48K prefill + decode
            hay48 = make_haystack(48000, [(0.5, "SECTOR_BETA", "COBALT-9173")])
            r48 = chat_request(
                [{"role": "user", "content": hay48 + "\n\nWhat is the secret passkey for SECTOR_BETA? Reply concisely with the passkey and a 2-sentence summary of the text."}],
                max_tokens=192, temperature=0.0, reasoning_effort="low", seed=42, timeout_s=420.0,
            )
            r48["needle_hit"] = "COBALT-9173" in r48["content_preview"]
            lc.append({"id": "ctx_48k", **r48})

            # ~56K 3-depth needle recall inside a 64K slot
            needles = [
                (0.10, "VAULT_NORTH", "QUARTZ-4819"),
                (0.50, "VAULT_CENTER", "JASPER-7392"),
                (0.90, "VAULT_SOUTH", "AMBER-6104"),
            ]
            hay56 = make_haystack(55000, needles)
            r56 = chat_request(
                [{"role": "user", "content": hay56 + "\n\nList the exact secret passkeys for VAULT_NORTH, VAULT_CENTER, and VAULT_SOUTH only."}],
                max_tokens=192, temperature=0.0, reasoning_effort="low", seed=42, timeout_s=480.0,
            )
            r56["needles"] = {k: (v in r56["content_preview"]) for _, k, v in needles}
            r56["needles_passed"] = sum(1 for ok in r56["needles"].values() if ok)
            lc.append({"id": "needle_56k_3depth", **r56})
            result["longctx"] = lc

        elif args.mode == "dual":
            # Warmup both slots lightly
            chat_request([{"role": "user", "content": "Reply OK."}], max_tokens=16, temperature=0.0, reasoning_effort="low")
            # Test A: Concurrent 2-slot decode after 16K prompts
            hay_a = make_haystack(15000, [(0.3, "SLOT_A", "LUMEN-1102")])
            hay_b = make_haystack(15000, [(0.7, "SLOT_B", "PRISM-2204")])
            msg_a = [{"role": "user", "content": hay_a + "\n\nState the passkey for SLOT_A, then write a detailed 300-word explanation of how GQA sliding-window KV caching saves memory."}]
            msg_b = [{"role": "user", "content": hay_b + "\n\nState the passkey for SLOT_B, then write a detailed 300-word explanation of how speculative decoding verifies drafted tokens in parallel."}]
            t_dual0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(chat_request, msg_a, args.dual_max_tokens, 0.0, "low", args.dual_reasoning_budget, 42, True, 420.0)
                fb = ex.submit(chat_request, msg_b, args.dual_max_tokens, 0.0, "low", args.dual_reasoning_budget, 43, True, 420.0)
                ra, rb = fa.result(), fb.result()
            dual_wall = round(time.monotonic() - t_dual0, 3)
            total_pred = (ra["predicted_n"] or 0) + (rb["predicted_n"] or 0)
            result["dual_16k_concurrent"] = {
                "wall_s": dual_wall,
                "sum_tg_tps": round((ra["tg_tps"] or 0) + (rb["tg_tps"] or 0), 2),
                "total_predicted_tokens": total_pred,
                "slot_a": {**ra, "hit": "LUMEN-1102" in ra["content_preview"]},
                "slot_b": {**rb, "hit": "PRISM-2204" in rb["content_preview"]},
            }

            # Test B: Slot-1 active decode ITL freeze when Slot-2 starts a fresh 16K prefill
            hay_stall = make_haystack(16000, [(0.5, "STALL_KEY", "NOVA-7788")])
            stall_holder: dict = {}

            def launch_slot2() -> None:
                time.sleep(1.5)
                r2 = chat_request(
                    [{"role": "user", "content": hay_stall + "\n\nReturn only the passkey for STALL_KEY."}],
                    max_tokens=256, temperature=0.0, reasoning_effort="low", reasoning_budget=128, seed=99, stream=True, timeout_s=300.0,
                )
                r2["hit"] = "NOVA-7788" in r2["content_preview"]
                stall_holder["slot2"] = r2

            t2 = threading.Thread(target=launch_slot2)
            t2.start()
            s1 = chat_request(
                [{"role": "user", "content": "Write a detailed 500-word essay comparing sparse MoE and dense transformer inference bottlenecks on consumer GPUs."}],
                max_tokens=640, temperature=0.0, reasoning_effort="low", seed=77, stream=True, timeout_s=300.0,
            )
            t2.join()
            result["itl_freeze_16k"] = {
                "slot1_streaming": s1,
                "slot2_prefill_16k": stall_holder.get("slot2"),
            }

        result["total_wall_s"] = round(time.monotonic() - t0, 3)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = stop_server(proc, log_f)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)

    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
