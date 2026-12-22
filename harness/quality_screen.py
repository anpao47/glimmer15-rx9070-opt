#!/usr/bin/env python3
"""Paired 18-item quality screen for Muse-Glimmer-1.5-30B vs Inkling-2-Mini V21.

Categories (6 each):
- coding: executable Python unit tests run inside a restricted namespace
- reasoning: exact integer/numeric/symbolic answer grading
- tool_call: strict BFCL-style JSON function + argument schema grading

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
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baki_guard as guard  # noqa: E402

HOST = "127.0.0.1"
PORT = 8092
BASE_URL = f"http://{HOST}:{PORT}"

CODING_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals)` that merges overlapping "
            "[start, end] integer intervals and returns them sorted by start. Handle empty input "
            "and touching intervals like [1,3] and [3,5]. Return only Python code."
        ),
        "test": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
            "assert merge_intervals([[3,3],[1,1],[3,4]]) == [[1,1],[3,4]]\n"
        ),
    },
    {
        "id": "code_lru_cache",
        "prompt": (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None`. "
            "Must be O(1) per op and evict least-recently-used key when exceeding capacity. Return only Python code."
        ),
        "test": (
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1\n"
            "assert c.get(3) == 3 and c.get(4) == 4\n"
            "c.put(3, 30); assert c.get(3) == 30\n"
            "c.put(5, 5); assert c.get(4) == -1 and c.get(3) == 30\n"
        ),
    },
    {
        "id": "code_rpn_eval",
        "prompt": (
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation "
            "with operators '+', '-', '*', '/' (division truncates toward zero). Return only Python code."
        ),
        "test": (
            "assert eval_rpn(['2','1','+','3','*']) == 9\n"
            "assert eval_rpn(['4','13','5','/','+']) == 6\n"
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
            "assert eval_rpn(['-7','2','/']) == -3\n"
            "assert eval_rpn(['7','-2','/']) == -3\n"
        ),
    },
    {
        "id": "code_topo_sort",
        "prompt": (
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "returning a topological ordering of nodes `0..n-1` where `(u, v)` means `u` before `v`, "
            "or `[]` if a cycle exists. Return only Python code."
        ),
        "test": (
            "res = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\n"
            "assert len(res) == 4 and set(res) == {0,1,2,3}\n"
            "pos = {v: i for i, v in enumerate(res)}\n"
            "assert all(pos[u] < pos[v] for u, v in [(0,1),(0,2),(1,3),(2,3)])\n"
            "assert topo_sort(2, [(0,1),(1,0)]) == []\n"
            "assert topo_sort(3, []) in ([0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0])\n"
        ),
    },
    {
        "id": "code_valid_brackets",
        "prompt": (
            "Write a Python function `is_valid_brackets(s: str) -> bool` checking whether brackets "
            "'()', '[]', '{}' are balanced and properly nested (ignore non-bracket characters). "
            "Return only Python code."
        ),
        "test": (
            "assert is_valid_brackets('') is True\n"
            "assert is_valid_brackets('({[]})') is True\n"
            "assert is_valid_brackets('a+(b*[c]-{d})') is True\n"
            "assert is_valid_brackets('([)]') is False\n"
            "assert is_valid_brackets('(((') is False\n"
            "assert is_valid_brackets('}') is False\n"
        ),
    },
    {
        "id": "code_semver_compare",
        "prompt": (
            "Write a Python function `compare_versions(a: str, b: str) -> int` comparing dotted numeric "
            "version strings (e.g. '1.0' == '1.0.0', '1.2' < '1.10'). Return -1 if a < b, 0 if equal, "
            "1 if a > b. Return only Python code."
        ),
        "test": (
            "assert compare_versions('1.0', '1.0.0') == 0\n"
            "assert compare_versions('1.2', '1.10') == -1\n"
            "assert compare_versions('2.0.1', '2.0.0') == 1\n"
            "assert compare_versions('0.0.0', '0') == 0\n"
            "assert compare_versions('1.0.0.1', '1.0.0') == 1\n"
        ),
    },
]

REASONING_TASKS: list[dict[str, Any]] = [
    {
        "id": "math_sum_squares",
        "prompt": "Compute the exact value of sum_{k=1}^{100} k^2. End your reply with `FINAL: <integer>`.",
        "expected": "338350",
    },
    {
        "id": "math_tiling_2x8",
        "prompt": "How many ways can you tile a 2x8 rectangle using 1x2 dominoes and 2x2 squares? End your reply with `FINAL: <integer>`.",
        "expected": "171",
    },
    {
        "id": "math_divisibility",
        # n^2 + 12n + 35 = (n + 4)(n + 8) + 3; for positive n, n + 4 >= 5 cannot divide 3.
        "prompt": "How many positive integers n satisfy that n^2 + 12n + 35 is divisible by n + 4? End your reply with `FINAL: <integer>`.",
        "expected": "0",
    },
    {
        "id": "math_mod_pow",
        "prompt": "What is the remainder when 7^{100} is divided by 13? End your reply with `FINAL: <integer>`.",
        "expected": "9",
    },
    {
        "id": "math_vram_slots",
        "prompt": (
            "A server has 16304 MiB VRAM. Weights take 10800 MiB, draft takes 1700 MiB, compute takes 804 MiB, "
            "and 2000 MiB must stay free. How many MiB remain for KV cache? End your reply with `FINAL: <integer>`."
        ),
        "expected": "1000",
    },
    {
        "id": "math_comb_choose",
        "prompt": "Compute C(12, 4) (12 choose 4). End your reply with `FINAL: <integer>`.",
        "expected": "495",
    },
]

TOOL_TASKS: list[dict[str, Any]] = [
    {
        "id": "tool_read_file",
        "prompt": (
            'Given tool `read_file(path: str, start_line: int, end_line: int)`, emit ONLY raw JSON '
            '{"name":"read_file","arguments":{...}} to read lines 120 through 180 of "src/server.cpp".'
        ),
        "name": "read_file",
        "args": {"path": "src/server.cpp", "start_line": 120, "end_line": 180},
    },
    {
        "id": "tool_grep_search",
        "prompt": (
            'Given tool `grep_search(query: str, path: str, case_sensitive: bool)`, emit ONLY raw JSON '
            '{"name":"grep_search","arguments":{...}} to search case-insensitively for "fwht_set_rows" inside "ggml/src".'
        ),
        "name": "grep_search",
        "args": {"query": "fwht_set_rows", "path": "ggml/src", "case_sensitive": False},
    },
    {
        "id": "tool_http_get",
        "prompt": (
            'Given tool `http_get(url: str, timeout_s: int, headers: dict)`, emit ONLY raw JSON '
            '{"name":"http_get","arguments":{...}} to fetch "http://127.0.0.1:8092/health" with timeout 5 seconds and header Accept="application/json".'
        ),
        "name": "http_get",
        "args": {"url": "http://127.0.0.1:8092/health", "timeout_s": 5, "headers": {"Accept": "application/json"}},
    },
    {
        "id": "tool_create_issue",
        "prompt": (
            'Given tool `create_issue(repo: str, title: str, labels: list[str], priority: int)`, emit ONLY raw JSON '
            '{"name":"create_issue","arguments":{...}} for repo "anpao47/glimmer15-baki-opt", title "Fix ITL freeze", labels ["perf","server"], priority 1.'
        ),
        "name": "create_issue",
        "args": {"repo": "anpao47/glimmer15-baki-opt", "title": "Fix ITL freeze", "labels": ["perf", "server"], "priority": 1},
    },
    {
        "id": "tool_run_bench",
        "prompt": (
            'Given tool `run_bench(model: str, n_max: int, ctx_size: int, kv_type: str)`, emit ONLY raw JSON '
            '{"name":"run_bench","arguments":{...}} for model "glimmer-1.5-30b", n_max 15, ctx_size 131072, kv_type "q8_0".'
        ),
        "name": "run_bench",
        "args": {"model": "glimmer-1.5-30b", "n_max": 15, "ctx_size": 131072, "kv_type": "q8_0"},
    },
    {
        "id": "tool_nested_filter",
        "prompt": (
            'Given tool `query_logs(service: str, min_level: str, limit: int, tags: list[str])`, emit ONLY raw JSON '
            '{"name":"query_logs","arguments":{...}} for service "llama-server", min_level "WARN", limit 50, tags ["rocm","hip"].'
        ),
        "name": "query_logs",
        "args": {"service": "llama-server", "min_level": "WARN", "limit": 50, "tags": ["rocm", "hip"]},
    },
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def extract_json_obj(text: str) -> dict[str, Any] | None:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    i = s.find("{")
    j = s.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def grade_coding(text: str, test_code: str) -> tuple[bool, str]:
    code = extract_code(text)
    if not code:
        return False, "empty_code"
    runner = code + "\n\n" + test_code + "\nprint('__PASS__')\n"
    try:
        cp = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True, text=True, timeout=5.0,
        )
        if cp.returncode == 0 and "__PASS__" in cp.stdout:
            return True, "ok"
        return False, (cp.stderr or cp.stdout).strip()[:240]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def grade_reasoning(text: str, expected: str) -> tuple[bool, str]:
    m = re.search(r"FINAL:\s*(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        got = m.group(1)
        return (got == expected), f"got={got} expected={expected}"
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    if nums and nums[-1] == expected:
        return True, f"fallback_last={nums[-1]}"
    return False, f"no_match expected={expected} tail={text[-120:]!r}"


def grade_tool(text: str, exp_name: str, exp_args: dict[str, Any]) -> tuple[bool, str]:
    obj = extract_json_obj(text)
    if obj is None:
        return False, f"invalid_json:{text[:120]!r}"
    got_name = obj.get("name") or obj.get("tool")
    got_args = obj.get("arguments") if "arguments" in obj else obj.get("args")
    if got_name != exp_name:
        return False, f"name={got_name!r} expected={exp_name!r}"
    if got_args != exp_args:
        return False, f"args={got_args!r} expected={exp_args!r}"
    return True, "ok"


def wait_health(timeout_s: float = 240.0, proc: subprocess.Popen | None = None) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server not healthy in {timeout_s}s")


def chat_once(prompt: str, *, max_tokens: int, temp: float, effort: str, budget: int, seed: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "stream": False,
        "reasoning_budget": budget,
        "reasoning_budget_tokens": budget,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    if temp > 0:
        payload["top_p"] = 0.95
        payload["top_k"] = 64
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=240.0) as r:
        ev = json.loads(r.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    msg = ev["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = ev.get("timings") or {}
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "finish_reason": ev["choices"][0].get("finish_reason"),
        "predicted_n": timings.get("predicted_n"),
        "tg_tps": round(timings.get("predicted_per_second") or 0.0, 2),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "wall_s": wall_s,
    }


def stop_server(proc: subprocess.Popen | None, log_f: object | None) -> dict[str, Any]:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=10)
            except Exception:
                pass
    if log_f is not None:
        try:
            log_f.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    for _ in range(20):
        s = guard.snapshot()
        if s.vram_used_mib <= guard.IDLE_MAX_USED_VRAM_MIB:
            break
        time.sleep(0.5)
    return asdict(guard.snapshot())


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
        result["load_s"] = wait_health(timeout_s=240.0, proc=proc)

        # Warmup
        chat_once("Reply OK.", max_tokens=16, temp=0.0, effort="low", budget=64, seed=42)

        items: list[dict[str, Any]] = []
        for t in CODING_TASKS:
            r = chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            ok, detail = grade_coding(r["content"], t["test"])
            items.append({"category": "coding", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] coding/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in REASONING_TASKS:
            r = chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.6, effort="medium", budget=args.budget, seed=42)
            ok, detail = grade_reasoning(r["content"], t["expected"])
            items.append({"category": "reasoning", "id": t["id"], "pass": ok, "detail": detail, **{k: v for k, v in r.items() if k != "content"}, "content_preview": r["content"][:200]})
            print(f"  [{args.label}] reasoning/{t['id']}: {'PASS' if ok else 'FAIL'} ({r['tg_tps']:.1f} tok/s) {detail[:80]}", flush=True)

        for t in TOOL_TASKS:
            r = chat_once(t["prompt"], max_tokens=args.max_tokens, temp=0.0, effort="low", budget=args.budget, seed=42)
            ok, detail = grade_tool(r["content"], t["name"], t["args"])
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
        result["post_idle"] = stop_server(proc, log_f)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"WROTE {out_path}", flush=True)

    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
