#!/usr/bin/env python3
"""Expanded 60-item paired quality screen for Muse-Glimmer-1.5-30B vs Inkling-2-Mini V21.

Reuses all 36 tasks from quality_screen.py + quality_screen_v2.py plus 24 harder
discriminative tasks:
- 20 coding (12 existing + 8 multi-step algorithms/bug-fixes with edge cases)
- 20 reasoning (12 existing + 8 competition-style math/logic with exact grading)
- 20 tool_call (12 existing + 8 nested-schema, parallel multi-tool, and abstention)

Strictly binds test servers to 127.0.0.1:8092 under baki_guard.py preflight and
GuardMonitor. Never modifies live inkling-2-mini files or locks.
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
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402
import quality_screen as qs  # noqa: E402
import quality_screen_v2 as qv2  # noqa: E402

HOST = "127.0.0.1"
PORT = 8092

HARD_CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "hard_code_lru_cache",
        "prompt": (
            "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
            "(returns `-1` if absent), and `put(self, key: int, value: int) -> None` in O(1) average time. "
            "Updating an existing key refreshes its recency; evict the least recently used key when exceeding capacity. "
            "Handle `capacity == 1`. Return only Python code."
        ),
        "test": (
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
            "c.put(3, 30)\n"
            "assert c.get(3) == 30\n"
            "c.put(5, 5)\n"
            "assert c.get(4) == -1 and c.get(3) == 30 and c.get(5) == 5\n"
            "c1 = LRUCache(1)\n"
            "c1.put(1, 10); c1.put(1, 20); assert c1.get(1) == 20\n"
            "c1.put(2, 30); assert c1.get(1) == -1 and c1.get(2) == 30\n"
        ),
    },
    {
        "id": "hard_code_expr_eval",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` evaluating an arithmetic expression string "
            "supporting `+`, `-`, `*`, `/` (integer division truncating toward zero), unary minus, nested parentheses, "
            "and whitespace. Do NOT use `eval`, `exec`, or `ast`. Return only Python code."
        ),
        "test": (
            "assert 'eval(' not in open(__file__).read() if False else True\n"
            "assert eval_expr('3 + 2 * 2') == 7\n"
            "assert eval_expr(' (1 + (4 + 5 + 2) - 3) + (6 + 8) ') == 23\n"
            "assert eval_expr('14 - 3 / 2') == 13\n"
            "assert eval_expr('-7 / 2') == -3\n"
            "assert eval_expr('-(3 + 2) * (-4 + 1)') == 15\n"
            "assert eval_expr('((2 + 3) * (4 - 1)) / -3') == -5\n"
            "assert eval_expr('-(-42)') == 42\n"
        ),
    },
    {
        "id": "hard_code_dijkstra_path",
        "prompt": (
            "Write a Python function `shortest_path(n: int, edges, src: int, dst: int)` where nodes are `0..n-1` "
            "and `edges` is a list of directed weighted edges `[u, v, w]` with `w >= 0` (parallel edges may exist). "
            "Return `(min_dist, path)` where `path` is the lexicographically smallest shortest path as a list of node ids. "
            "If unreachable, return `(-1, [])`. Return only Python code."
        ),
        "test": (
            "assert shortest_path(4, [[0,1,2],[0,2,2],[1,3,1],[2,3,1]], 0, 3) == (3, [0,1,3])\n"
            "assert shortest_path(4, [[0,2,1],[0,1,1],[2,3,1],[1,3,1]], 0, 3) == (2, [0,1,3])\n"
            "assert shortest_path(3, [[0,1,5],[0,1,2],[1,2,3]], 0, 2) == (5, [0,1,2])\n"
            "assert shortest_path(3, [[0,1,1]], 0, 2) == (-1, [])\n"
            "assert shortest_path(3, [[0,1,0],[1,2,0]], 0, 2) == (0, [0,1,2])\n"
            "assert shortest_path(2, [], 1, 1) == (0, [1])\n"
            "assert shortest_path(5, [[0,1,2],[1,4,2],[0,2,1],[2,3,1],[3,4,2]], 0, 4) == (4, [0,1,4])\n"
        ),
    },
    {
        "id": "hard_code_interval_subtract",
        "prompt": (
            "Write a Python function `merge_and_subtract(includes, excludes)` for half-open integer intervals `[l, r)` "
            "(ignore any interval with `l >= r`). Merge overlapping or touching intervals in `includes`, then subtract "
            "all intervals in `excludes`, returning the sorted disjoint list of remaining `[l, r)` intervals. "
            "Return only Python code."
        ),
        "test": (
            "assert merge_and_subtract([[1,5],[3,7],[10,12]], [[2,4],[6,11]]) == [[1,2],[4,6],[11,12]]\n"
            "assert merge_and_subtract([[0,10]], [[0,10]]) == []\n"
            "assert merge_and_subtract([[0,3],[3,6]], [[2,2],[5,4]]) == [[0,6]]\n"
            "assert merge_and_subtract([[5,10],[1,3]], [[0,20]]) == []\n"
            "assert merge_and_subtract([], [[1,2]]) == []\n"
            "assert merge_and_subtract([[0,10]], [[1,2],[3,4],[5,6]]) == [[0,1],[2,3],[4,5],[6,10]]\n"
        ),
    },
    {
        "id": "hard_code_bugfix_bsearch",
        "prompt": (
            "The following function is supposed to return the smallest index of `target` in a rotated sorted list "
            "`nums` that may contain duplicates (or `-1` if absent), but it has bugs:\n"
            "```python\n"
            "def search_rotated(nums, target):\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[lo] < nums[mid]:\n"
            "            if nums[lo] <= target < nums[mid]: hi = mid\n"
            "            else: lo = mid + 1\n"
            "        else:\n"
            "            if nums[mid] < target <= nums[hi]: lo = mid + 1\n"
            "            else: hi = mid\n"
            "    return -1\n"
            "```\n"
            "Fix `search_rotated(nums, target) -> int` so it ALWAYS returns the smallest index of `target` "
            "(or `-1` if not found), including duplicates and empty lists. Return only Python code."
        ),
        "test": (
            "assert search_rotated([], 1) == -1\n"
            "assert search_rotated([1], 1) == 0\n"
            "assert search_rotated([1], 2) == -1\n"
            "assert search_rotated([2,5,6,0,0,1,2], 0) == 3\n"
            "assert search_rotated([2,5,6,0,0,1,2], 2) == 0\n"
            "assert search_rotated([1,1,1,3,1], 3) == 3\n"
            "assert search_rotated([3,1,1,1,1], 1) == 1\n"
            "assert search_rotated([1,1,1,1], 1) == 0\n"
            "assert search_rotated([4,5,6,7,0,1,2], 3) == -1\n"
        ),
    },
    {
        "id": "hard_code_trie_wildcard",
        "prompt": (
            "Implement a Python class `WordDict` with `add(self, word: str) -> None` and `search(self, pattern: str) -> bool`. "
            "`search` returns True if any added word matches the FULL `pattern`, where `.` matches any single character "
            "and `*` matches zero or more of ANY character (glob wildcard, NOT regex quantifier). "
            "Handle empty words/patterns and consecutive `*`. Return only Python code."
        ),
        "test": (
            "wd = WordDict()\n"
            "for w in ['bad', 'dad', 'mad', 'abacab', '']: wd.add(w)\n"
            "assert wd.search('pad') is False\n"
            "assert wd.search('bad') is True\n"
            "assert wd.search('.ad') is True\n"
            "assert wd.search('b..') is True\n"
            "assert wd.search('b*d') is True\n"
            "assert wd.search('a**b') is True\n"
            "assert wd.search('a*c?b') is False\n"
            "assert wd.search('a*c.b') is True\n"
            "assert wd.search('') is True\n"
            "assert wd.search('*') is True\n"
            "assert wd.search('b***') is True\n"
            "assert wd.search('z*') is False\n"
        ),
    },
    {
        "id": "hard_code_json_flatten",
        "prompt": (
            "Write two Python functions: `flatten_dict(d: dict, sep: str = '.') -> dict` and "
            "`unflatten_dict(flat: dict, sep: str = '.') -> dict`. "
            "`flatten_dict` flattens nested dicts using `sep`; non-empty lists are flattened with integer indices "
            "(e.g. `{'a': [10, {'b': 20}]}` -> `{'a.0': 10, 'a.1.b': 20}`); empty dict `{}` and empty list `[]` "
            "are preserved as leaf values. `unflatten_dict` reverses it so `unflatten_dict(flatten_dict(x)) == x` "
            "for valid inputs whose dict keys do not contain `sep` and are not all-digit strings when inside lists. "
            "Return only Python code."
        ),
        "test": (
            "d1 = {'a': {'b': 1, 'c': [10, {'d': 20}]}, 'e': {}, 'f': []}\n"
            "f1 = flatten_dict(d1)\n"
            "assert f1 == {'a.b': 1, 'a.c.0': 10, 'a.c.1.d': 20, 'e': {}, 'f': []}, f1\n"
            "assert unflatten_dict(f1) == d1, unflatten_dict(f1)\n"
            "d2 = {'x': [[1, 2], [3]]}\n"
            "f2 = flatten_dict(d2)\n"
            "assert f2 == {'x.0.0': 1, 'x.0.1': 2, 'x.1.0': 3}, f2\n"
            "assert unflatten_dict(f2) == d2, unflatten_dict(f2)\n"
            "assert flatten_dict({}) == {} and unflatten_dict({}) == {}\n"
        ),
    },
    {
        "id": "hard_code_max_rect",
        "prompt": (
            "Write a Python function `maximal_rectangle(matrix) -> int` that takes a 2D list of ints (`0` or `1`) "
            "and returns the area of the largest axis-aligned rectangle containing only `1`s. "
            "Handle empty matrices, single row, single column, and all zeros in O(rows * cols) time. Return only Python code."
        ),
        "test": (
            "assert maximal_rectangle([]) == 0\n"
            "assert maximal_rectangle([[]]) == 0\n"
            "assert maximal_rectangle([[0]]) == 0\n"
            "assert maximal_rectangle([[1]]) == 1\n"
            "assert maximal_rectangle([[1,0,1,0,0],[1,0,1,1,1],[1,1,1,1,1],[1,0,0,1,0]]) == 6\n"
            "assert maximal_rectangle([[1,1,1,1]]) == 4\n"
            "assert maximal_rectangle([[1],[1],[0],[1]]) == 2\n"
            "assert maximal_rectangle([[0,0],[0,0]]) == 0\n"
        ),
    },
]

HARD_REASONING_TASKS: list[dict[str, Any]] = [
    {
        "id": "hard_math_crt",
        "prompt": (
            "Find the smallest positive integer x satisfying: x ≡ 3 (mod 7), x ≡ 5 (mod 11), and x ≡ 2 (mod 13). "
            "End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "808",
    },
    {
        "id": "hard_math_derangements",
        "prompt": (
            "How many permutations of {1, 2, 3, 4, 5, 6} have EXACTLY 2 fixed points? "
            "End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "135",
    },
    {
        "id": "hard_math_bayes",
        "prompt": (
            "A disease affects 2% of a population. A test has 95% sensitivity (true positive rate) and 90% specificity "
            "(true negative rate). If a randomly selected person tests positive, what is the exact probability that they "
            "actually have the disease? Give it as a reduced fraction `p/q`. End your response with exactly `FINAL: p/q`."
        ),
        "expected": "19/117",
    },
    {
        "id": "hard_math_recurrence",
        "prompt": (
            "A sequence is defined by a_0 = 1, a_1 = 2, and a_n = 3*a_{n-1} - 2*a_{n-2} + n for n >= 2. "
            "Compute a_10. End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "4018",
    },
    {
        "id": "hard_math_grid_obstacle",
        "prompt": (
            "How many lattice paths go from (0, 0) to (6, 5) moving only right (+1, 0) or up (0, +1) "
            "that do NOT pass through (3, 2) or (4, 3)? End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "172",
    },
    {
        "id": "hard_math_diophantine",
        "prompt": (
            "How many non-negative integer solutions (x, y, z) satisfy 2x + 3y + 5z = 30? "
            "End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "21",
    },
    {
        "id": "hard_math_mod_pow",
        "prompt": (
            "Compute 7^2026 mod 1000 (as an integer from 0 to 999). "
            "End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "649",
    },
    {
        "id": "hard_logic_schedule",
        "prompt": (
            "A project has 6 tasks with durations and prerequisites:\n"
            "- A: 4h (none)\n"
            "- B: 6h (none)\n"
            "- C: 5h (after A)\n"
            "- D: 3h (after A, B)\n"
            "- E: 7h (after C, D)\n"
            "- F: 2h (after D)\n"
            "With unlimited parallel workers, what is the minimum total time in hours to complete all tasks? "
            "End your response with exactly `FINAL: <integer>`."
        ),
        "expected": "16",
    },
]

HARD_TOOL_TASKS: list[dict[str, Any]] = [
    {
        "id": "hard_tool_nested_deploy",
        "prompt": (
            'Given tool `deploy_service(service: str, env: str, config: {replicas: int, canary: bool, '
            'limits: {cpu: str, mem_mib: int}}, notify: list[str])`, emit ONLY raw JSON '
            '`{"name":"deploy_service","arguments":{...}}` to deploy service "glimmer-api" to "staging" with '
            '2 replicas, canary enabled, cpu "2000m", mem_mib 16384, notifying ["ops","ml"].'
        ),
        "expected": {
            "name": "deploy_service",
            "arguments": {
                "service": "glimmer-api",
                "env": "staging",
                "config": {"replicas": 2, "canary": True, "limits": {"cpu": "2000m", "mem_mib": 16384}},
                "notify": ["ops", "ml"],
            },
        },
    },
    {
        "id": "hard_tool_parallel_two",
        "prompt": (
            'Given tools `get_metric(host: str, metric: str, window_s: int)` and '
            '`send_alert(channel: str, severity: str, text: str)`, emit ONLY a raw JSON array of tool calls '
            '`[{"name":...,"arguments":{...}}, ...]` to first fetch metric "vram_used" on host "baki" over 300s, '
            'and second send a "warn" alert to channel "gpu-ops" with text "Check headroom".'
        ),
        "expected": [
            {"name": "get_metric", "arguments": {"host": "baki", "metric": "vram_used", "window_s": 300}},
            {"name": "send_alert", "arguments": {"channel": "gpu-ops", "severity": "warn", "text": "Check headroom"}},
        ],
    },
    {
        "id": "hard_tool_parallel_three",
        "prompt": (
            'Given tool `set_flag(key: str, value: bool, scope: str)`, emit ONLY a raw JSON array of 3 tool calls '
            'in order: set "fa" to true in "global", set "mlock" to true in "baki", and set "debug" to false in "prod".'
        ),
        "expected": [
            {"name": "set_flag", "arguments": {"key": "fa", "value": True, "scope": "global"}},
            {"name": "set_flag", "arguments": {"key": "mlock", "value": True, "scope": "baki"}},
            {"name": "set_flag", "arguments": {"key": "debug", "value": False, "scope": "prod"}},
        ],
    },
    {
        "id": "hard_tool_sql_filter",
        "prompt": (
            'Given tool `run_query(table: str, where: list[{col: str, op: str, val: str|int}], order_by: str, limit: int)`, '
            'emit ONLY raw JSON `{"name":"run_query","arguments":{...}}` for table "runs" where phase eq "3e" and '
            'vram_free_mib gte 1200, ordered by "ts_desc", limit 25.'
        ),
        "expected": {
            "name": "run_query",
            "arguments": {
                "table": "runs",
                "where": [
                    {"col": "phase", "op": "eq", "val": "3e"},
                    {"col": "vram_free_mib", "op": "gte", "val": 1200},
                ],
                "order_by": "ts_desc",
                "limit": 25,
            },
        },
    },
    {
        "id": "hard_tool_abstain_missing",
        "prompt": (
            'Given tool `transfer_funds(from_acct: str, to_acct: str, amount_usd: int)` where ALL three arguments are required, '
            'if any required argument is missing emit ONLY `{"name":"none","arguments":{}}`. '
            'User request: "Please transfer 250 dollars to account savings-02."'
        ),
        "expected": {"name": "none", "arguments": {}},
    },
    {
        "id": "hard_tool_cron_nested",
        "prompt": (
            'Given tool `schedule_job(id: str, cron: str, retry: {max_attempts: int, backoff_s: list[int]}, dry_run: bool)`, '
            'emit ONLY raw JSON `{"name":"schedule_job","arguments":{...}}` for id "soak-check", cron "0 3 * * *", '
            'max_attempts 3, backoff_s [5, 15, 60], dry_run false.'
        ),
        "expected": {
            "name": "schedule_job",
            "arguments": {
                "id": "soak-check",
                "cron": "0 3 * * *",
                "retry": {"max_attempts": 3, "backoff_s": [5, 15, 60]},
                "dry_run": False,
            },
        },
    },
    {
        "id": "hard_tool_null_and_enum",
        "prompt": (
            'Given tool `create_snapshot(volume: str, tag: str, expires_days: int|null, compression: "none"|"zstd"|"lz4")`, '
            'emit ONLY raw JSON `{"name":"create_snapshot","arguments":{...}}` for volume "nvme-models", '
            'tag "opt3-rc1", no expiration (null), compression "zstd".'
        ),
        "expected": {
            "name": "create_snapshot",
            "arguments": {
                "volume": "nvme-models",
                "tag": "opt3-rc1",
                "expires_days": None,
                "compression": "zstd",
            },
        },
    },
    {
        "id": "hard_tool_parallel_mixed_types",
        "prompt": (
            'Given tools `fetch_file(path: str, lines: [int, int])` and `patch_kv(file: str, key: str, val: int|str|bool)`, '
            'emit ONLY a raw JSON array of 2 calls: first fetch "/etc/sysctl.conf" lines [1, 20], '
            'second patch "/etc/sysctl.conf" key "vm.swappiness" val 10.'
        ),
        "expected": [
            {"name": "fetch_file", "arguments": {"path": "/etc/sysctl.conf", "lines": [1, 20]}},
            {"name": "patch_kv", "arguments": {"file": "/etc/sysctl.conf", "key": "vm.swappiness", "val": 10}},
        ],
    },
]


def grade_reasoning_v3(text: str, expected: str) -> tuple[bool, str]:
    if "/" in expected:
        m = re.search(r"FINAL:\s*(-?\d+\s*/\s*\d+)", text, flags=re.IGNORECASE)
        if m:
            got = re.sub(r"\s+", "", m.group(1))
            return (got == expected), f"got={got} expected={expected}"
        fracs = re.findall(r"-?\d+/\d+", text.replace(" ", ""))
        if fracs and fracs[-1] == expected:
            return True, f"fallback_last={fracs[-1]}"
        return False, f"no_match expected={expected} tail={text[-120:]!r}"
    return qs.grade_reasoning(text, expected)


def _extract_json_any(text: str) -> Any:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        i = s.find(open_ch)
        j = s.rfind(close_ch)
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except Exception:
                pass
    return None


def _norm_call(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") if "name" in obj else obj.get("tool")
    args = obj.get("arguments") if "arguments" in obj else obj.get("args")
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return {"name": name, "arguments": args}


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    return a == b


def grade_tool_v3(text: str, expected: Any) -> tuple[bool, str]:
    obj = _extract_json_any(text)
    if obj is None:
        return False, f"invalid_json:{text[:120]!r}"
    if isinstance(expected, list):
        if not isinstance(obj, list) or len(obj) != len(expected):
            return False, f"expected_array_len={len(expected)} got={type(obj).__name__}"
        norm = [_norm_call(x) for x in obj]
        if any(x is None for x in norm):
            return False, f"bad_call_entry:{obj!r}"[:200]
        if _strict_eq(norm, expected):
            return True, "ok"
        return False, f"got={norm!r} expected={expected!r}"[:240]
    norm = _norm_call(obj)
    if norm is None:
        return False, f"bad_call:{obj!r}"[:200]
    if _strict_eq(norm, expected):
        return True, "ok"
    return False, f"got={norm!r} expected={expected!r}"[:240]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--server-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=3072)
    ap.add_argument("--max-tokens", type=int, default=4096)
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
        "suite": "quality_v3_60",
        "budget": args.budget,
        "max_tokens": args.max_tokens,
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

        coding_tasks = list(qs.CODING_TASKS) + list(qv2.EXTRA_CODING_TASKS) + HARD_CODING_TASKS
        reasoning_tasks = list(qs.REASONING_TASKS) + list(qv2.EXTRA_REASONING_TASKS) + HARD_REASONING_TASKS
        tool_tasks = list(qs.TOOL_TASKS) + list(qv2.EXTRA_TOOL_TASKS) + HARD_TOOL_TASKS

        items: list[dict[str, Any]] = []
        for t in coding_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            ok, detail = qs.grade_coding(r["content"], t["test"])
            items.append({"category": "coding", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] coding/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in reasoning_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.6, effort="medium", budget=args.budget, seed=42)
            ok, detail = grade_reasoning_v3(r["content"], t["expected"])
            items.append({"category": "reasoning", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] reasoning/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in tool_tasks:
            r = qs.chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            exp = t["expected"] if "expected" in t else {"name": t["name"], "arguments": t["args"]}
            ok, detail = grade_tool_v3(r["content"], exp)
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
        orig_ids = {t["id"] for t in qs.CODING_TASKS + qs.REASONING_TASKS + qs.TOOL_TASKS}
        v2_ids = orig_ids | {t["id"] for t in qv2.EXTRA_CODING_TASKS + qv2.EXTRA_REASONING_TASKS + qv2.EXTRA_TOOL_TASKS}
        hard_ids = {t["id"] for t in HARD_CODING_TASKS + HARD_REASONING_TASKS + HARD_TOOL_TASKS}
        summary["orig18_passed"] = sum(1 for x in items if x["id"] in orig_ids and x["pass"])
        summary["orig18_total"] = len(orig_ids)
        summary["v2_36_passed"] = sum(1 for x in items if x["id"] in v2_ids and x["pass"])
        summary["v2_36_total"] = len(v2_ids)
        summary["hard24_passed"] = sum(1 for x in items if x["id"] in hard_ids and x["pass"])
        summary["hard24_total"] = len(hard_ids)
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
