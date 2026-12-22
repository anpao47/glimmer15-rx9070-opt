#!/usr/bin/env python3
"""Expanded 36-item paired quality screen for Muse-Glimmer-1.5-30B vs Inkling-2-Mini V21.

Reuses all 18 tasks from quality_screen.py plus 18 harder deterministic tasks:
- 12 coding: executable Python unit tests in restricted namespace
- 12 reasoning: exact integer/numeric/symbolic answer grading
- 12 tool_call: strict BFCL-style JSON function + argument schema grading

Strictly binds test servers to 127.0.0.1:8092 under baki_guard.py preflight and
GuardMonitor. Never modifies live inkling-2-mini files or locks.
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
import quality_screen as qs  # noqa: E402

HOST = "127.0.0.1"
PORT = 8092

EXTRA_CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_topo_sort",
        "prompt": (
            "Write a Python function `topo_sort(n, edges)` where nodes are `0..n-1` and `edges` is a list of "
            "`[u, v]` meaning `u` must come before `v`. Return a valid topological ordering using Kahn's algorithm "
            "breaking ties by smallest node id first (min-heap). If a cycle exists, return `[]`. Return only Python code."
        ),
        "test": (
            "assert topo_sort(4, [[0,1],[0,2],[1,3],[2,3]]) == [0,1,2,3]\n"
            "assert topo_sort(3, [[0,1],[1,2],[2,0]]) == []\n"
            "assert topo_sort(5, [[2,3],[3,1],[4,0],[4,1],[0,1]]) == [2,3,4,0,1]\n"
            "assert topo_sort(3, []) == [0,1,2]\n"
        ),
    },
    {
        "id": "code_edit_distance",
        "prompt": (
            "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein "
            "edit distance (insert, delete, replace each cost 1). Return only Python code."
        ),
        "test": (
            "assert edit_distance('', '') == 0\n"
            "assert edit_distance('abc', '') == 3\n"
            "assert edit_distance('kitten', 'sitting') == 3\n"
            "assert edit_distance('intention', 'execution') == 5\n"
            "assert edit_distance('same', 'same') == 0\n"
        ),
    },
    {
        "id": "code_coin_change",
        "prompt": (
            "Write a Python function `coin_change(coins, amount) -> int` returning the fewest number of coins "
            "needed to make `amount` (infinite supply), or `-1` if impossible. Handle `amount == 0 -> 0`. Return only Python code."
        ),
        "test": (
            "assert coin_change([1,2,5], 11) == 3\n"
            "assert coin_change([2], 3) == -1\n"
            "assert coin_change([1], 0) == 0\n"
            "assert coin_change([1,3,4], 6) == 2\n"
            "assert coin_change([2,5,10,1], 27) == 4\n"
        ),
    },
    {
        "id": "code_bst_kth",
        "prompt": (
            "Write a Python function `kth_smallest_bst(values, k)` where `values` is a list of unique integers "
            "inserted in order into a binary search tree, and return the `k`-th smallest value (1-indexed). "
            "Build the BST explicitly or use in-order traversal; return `None` if `k < 1` or `k > len(values)`. Return only Python code."
        ),
        "test": (
            "assert kth_smallest_bst([5,3,6,2,4,1], 1) == 1\n"
            "assert kth_smallest_bst([5,3,6,2,4,1], 3) == 3\n"
            "assert kth_smallest_bst([3,1,4,2], 4) == 4\n"
            "assert kth_smallest_bst([10], 2) is None\n"
            "assert kth_smallest_bst([], 1) is None\n"
        ),
    },
    {
        "id": "code_sliding_max",
        "prompt": (
            "Write a Python function `max_sliding_window(nums, k)` returning a list of the maximum in every "
            "contiguous subarray of size `k` in O(n) time using a deque. Return `[]` if `not nums` or `k <= 0`. Return only Python code."
        ),
        "test": (
            "assert max_sliding_window([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\n"
            "assert max_sliding_window([1], 1) == [1]\n"
            "assert max_sliding_window([9,8,7,6], 2) == [9,8,7]\n"
            "assert max_sliding_window([], 3) == []\n"
            "assert max_sliding_window([4,-2], 2) == [4]\n"
        ),
    },
    {
        "id": "code_wildcard_match",
        "prompt": (
            "Write a Python function `is_match(s: str, p: str) -> bool` implementing full-string wildcard matching "
            "where `?` matches any single char and `*` matches any sequence of chars (including empty). Return only Python code."
        ),
        "test": (
            "assert is_match('aa', 'a') is False\n"
            "assert is_match('aa', '*') is True\n"
            "assert is_match('cb', '?a') is False\n"
            "assert is_match('adceb', '*a*b') is True\n"
            "assert is_match('acdcb', 'a*c?b') is False\n"
            "assert is_match('', '***') is True\n"
        ),
    },
]

# Double-checked exact arithmetic:
# 1) sum of squares 1..20 = 20*21*41/6 = 2870
# 2) derangements D(5) = 44
# 3) 2^100 mod 13: by Fermat 2^12 ≡ 1 (mod 13), 100 = 8*12 + 4 => 2^4 = 16 ≡ 3 (mod 13)
# 4) C(10,3) - C(5,3) = 120 - 10 = 110 (Wait: make it cleaner: ways to choose 3 from 10 with >=1 vowel from 4 vowels = C(10,3) - C(6,3) = 120 - 20 = 100)
# 5) trailing zeros of 100! = 20 + 4 = 24
# 6) 3x + 5y = 47, positive ints: y=1 -> 42/3=14; y=4 -> 27/3=9; y=7 -> 12/3=4. Sum of x = 14+9+4 = 27.
EXTRA_REASONING_TASKS: list[dict[str, Any]] = [
    {
        "id": "math_sum_squares_20",
        "prompt": "Compute the exact value of 1^2 + 2^2 + 3^2 + ... + 20^2. Give only the final integer on the last line.",
        "expected": "2870",
    },
    {
        "id": "math_derangements_5",
        "prompt": "In how many ways can 5 distinct letters be placed into 5 distinct envelopes so that NO letter is in its matching envelope (derangements D_5)? Give only the final integer on the last line.",
        "expected": "44",
    },
    {
        "id": "math_mod_pow",
        "prompt": "What is the remainder when 2^100 is divided by 13? Give only the final integer on the last line.",
        "expected": "3",
    },
    {
        "id": "math_combos_vowel",
        "prompt": "From a set of 10 distinct letters consisting of 4 vowels and 6 consonants, how many 3-letter subsets contain at least one vowel? Give only the final integer on the last line.",
        "expected": "100",
    },
    {
        "id": "math_trailing_zeros_100",
        "prompt": "How many trailing zeros are in 100! (100 factorial) in base 10? Give only the final integer on the last line.",
        "expected": "24",
    },
    {
        "id": "math_diophantine_sum",
        "prompt": "Find all pairs of positive integers (x, y) such that 3x + 5y = 47. What is the sum of all valid values of x? Give only the final integer on the last line.",
        "expected": "27",
    },
]

EXTRA_TOOL_TASKS: list[dict[str, Any]] = [
    {
        "id": "tool_db_migrate",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `run_migration(env: str, target_version: int, dry_run: bool, backup: bool)`.\n'
            "Request: Perform a dry-run migration on staging to schema version 42 with a backup enabled."
        ),
        "name": "run_migration",
        "args": {"env": "staging", "target_version": 42, "dry_run": True, "backup": True},
    },
    {
        "id": "tool_filter_nested",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `query_metrics(service: str, window_minutes: int, tags: list[str], agg: str)`.\n'
            'Request: Query p99 latency for service "auth-api" over the last 15 minutes filtered by tags "prod" and "us-east".'
        ),
        "name": "query_metrics",
        "args": {"service": "auth-api", "window_minutes": 15, "tags": ["prod", "us-east"], "agg": "p99"},
    },
    {
        "id": "tool_schedule_cron",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `create_schedule(job_id: str, cron: str, timezone: str, retries: int)`.\n'
            'Request: Schedule job "nightly-sync" every day at 02:30 UTC with 3 retries.'
        ),
        "name": "create_schedule",
        "args": {"job_id": "nightly-sync", "cron": "30 2 * * *", "timezone": "UTC", "retries": 3},
    },
    {
        "id": "tool_firewall_rule",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `add_firewall_rule(action: str, protocol: str, port: int, cidr: str)`.\n'
            "Request: Allow inbound TCP traffic on port 443 from 10.0.0.0/8."
        ),
        "name": "add_firewall_rule",
        "args": {"action": "allow", "protocol": "tcp", "port": 443, "cidr": "10.0.0.0/8"},
    },
    {
        "id": "tool_email_multi",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `send_email(to: list[str], subject: str, body: str, urgent: bool)`.\n'
            'Request: Send an urgent email to alice@example.com and bob@example.com with subject "Outage" and body "Checking logs".'
        ),
        "name": "send_email",
        "args": {"to": ["alice@example.com", "bob@example.com"], "subject": "Outage", "body": "Checking logs", "urgent": True},
    },
    {
        "id": "tool_k8s_scale",
        "prompt": (
            'Call the tool using ONLY a JSON object {"name": "...", "arguments": {...}}.\n'
            'Available tool: `scale_deployment(namespace: str, deployment: str, replicas: int, wait: bool)`.\n'
            'Request: Scale deployment "worker" in namespace "ml" to 6 replicas and do not wait.'
        ),
        "name": "scale_deployment",
        "args": {"namespace": "ml", "deployment": "worker", "replicas": 6, "wait": False},
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=2048)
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
        "label": args.label,
        "suite": "quality_v2_36",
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

        # Warmup
        qs.chat_once("Reply OK.", max_tokens=16, temp=0.0, effort="low", budget=64, seed=42)

        coding_tasks = list(qs.CODING_TASKS) + EXTRA_CODING_TASKS
        reasoning_tasks = list(qs.REASONING_TASKS) + EXTRA_REASONING_TASKS
        tool_tasks = list(qs.TOOL_TASKS) + EXTRA_TOOL_TASKS

        items: list[dict[str, Any]] = []
        for t in coding_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            ok, detail = qs.grade_coding(r["content"], t["test"])
            items.append({"category": "coding", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] coding/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in reasoning_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.6, effort="medium", budget=args.budget, seed=42)
            ok, detail = qs.grade_reasoning(r["content"], t["expected"])
            items.append({"category": "reasoning", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] reasoning/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in tool_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            ok, detail = qs.grade_tool(r["content"], t["name"], t["args"])
            items.append({"category": "tool_call", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] tool_call/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        summary: dict[str, Any] = {}
        for cat in ("coding", "reasoning", "tool_call"):
            sub = [x for x in items if x["category"] == cat]
            summary[cat] = {
                "passed": sum(1 for x in sub if x["pass"]),
                "total": len(sub),
                "mean_tg_tps": round(sum(x["tg_tps"] for x in sub) / len(sub), 2),
            }
        # Also record original 18-item subset score!
        orig_ids = {t["id"] for t in qs.CODING_TASKS + qs.REASONING_TASKS + qs.TOOL_TASKS}
        orig_sub = [x for x in items if x["id"] in orig_ids]
        summary["orig18_passed"] = sum(1 for x in orig_sub if x["pass"])
        summary["orig18_total"] = len(orig_sub)
        summary["overall_passed"] = sum(1 for x in items if x["pass"])
        summary["overall_total"] = len(items)
        summary["overall_mean_tg_tps"] = round(sum(x["tg_tps"] for x in items) / len(items), 2)
        result["summary"] = summary
        result["items"] = items
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"[ERROR] {result['error']}", file=sys.stderr, flush=True)
    finally:
        if mon is not None:
            mon.stop()
            result["telemetry"] = mon.summary()
        result["post_idle"] = qs.stop_server(proc, log_f)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)

    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
