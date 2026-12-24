#!/usr/bin/env python3
"""Unit tests for plugins/baki-glimmer-budget middleware."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PLUGIN_PATH = Path(__file__).resolve().parent.parent / "plugins" / "baki-glimmer-budget" / "__init__.py"
spec = importlib.util.spec_from_file_location("baki_glimmer_budget", PLUGIN_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["baki_glimmer_budget"] = mod
spec.loader.exec_module(mod)


DEFAULT_SETTINGS = {
    "enabled": True,
    "low_budget_tokens": 1536,
    "medium_budget_tokens": 3072,
    "high_budget_tokens": 6144,
    "xhigh_budget_tokens": 8192,
    "high_tool_budget_tokens": 3072,
    "answer_reserve_tokens": 1536,
    "guard_greedy_temperature": True,
    "reasoning_budget_message": mod.DEFAULT_BUDGET_MESSAGE,
    "coding_step_nudge_mode": "auto",
    "coding_step_budget": 40,
    "coding_step_nudge_after": 16,
    "coding_step_urgent_after": 26,
    "auto_escalate_coding_effort": False,
    "auto_escalate_after_step": 20,
}


class TestGlimmerBudgetPlugin(unittest.TestCase):
    def test_ignores_non_glimmer_model_and_bad_port(self) -> None:
        self.assertIsNone(
            mod.apply_glimmer_budget_policy(
                {"messages": [{"role": "user", "content": "hi"}]},
                model="inkling-2-mini",
                base_url="http://127.0.0.1:8092/v1",
                settings=DEFAULT_SETTINGS,
            )
        )
        self.assertIsNone(
            mod.apply_glimmer_budget_policy(
                {"messages": [{"role": "user", "content": "hi"}]},
                model="muse-glimmer-1.5-30b",
                base_url="http://127.0.0.1:9999/v1",
                settings=DEFAULT_SETTINGS,
            )
        )

    def test_effort_tiers_and_reserve(self) -> None:
        for eff, expected_b, expected_max in [
            ("low", 1536, 3072),
            ("medium", 3072, 4608),
            ("high", 6144, 7680),
            ("xhigh", 8192, 9728),
        ]:
            out = mod.apply_glimmer_budget_policy(
                {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": eff, "max_tokens": 512},
                model="muse-glimmer-1.5-30b",
                base_url="http://127.0.0.1:8092/v1",
                settings=DEFAULT_SETTINGS,
            )
            assert out is not None
            req = out["request"]
            self.assertEqual(req["extra_body"]["reasoning_budget_tokens"], expected_b)
            self.assertEqual(req["max_tokens"], expected_max)

    def test_high_tool_budget_and_temp_guard(self) -> None:
        out = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "fix bug"}],
                "reasoning_effort": "high",
                "temperature": 0.0,
                "max_tokens": 1000,
                "tools": [{"type": "function", "function": {"name": "edit_file"}}],
            },
            model="glimmer-1.5-30b",
            base_url="http://localhost:9119/v1",
            settings=DEFAULT_SETTINGS,
        )
        assert out is not None
        req = out["request"]
        self.assertEqual(req["extra_body"]["reasoning_budget_tokens"], 3072)
        self.assertEqual(req["max_tokens"], 4608)
        self.assertEqual(req["temperature"], 0.6)
        self.assertEqual(req["top_p"], 0.95)

    def test_low_keeps_temp_zero(self) -> None:
        out = mod.apply_glimmer_budget_policy(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low", "temperature": 0.0},
            model="glimmer15-opt1",
            base_url="http://127.0.0.1:8092/v1",
            settings=DEFAULT_SETTINGS,
        )
        assert out is not None
        self.assertEqual(out["request"]["temperature"], 0.0)

    def test_coding_step_nudge_and_shell_edit_detection(self) -> None:
        msgs = [{"role": "user", "content": "fix"}]
        for k in range(1, 17):
            msgs.append({"role": "assistant", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "content": f"out {k}"})
        out = mod.apply_glimmer_budget_policy(
            {"messages": msgs, "tools": [{"function": {"name": "read_file"}}, {"function": {"name": "terminal"}}]},
            model="muse-glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            settings=DEFAULT_SETTINGS,
        )
        assert out is not None
        last_tool = out["request"]["messages"][-1]["content"]
        self.assertIn("[Step 16/40 | remaining: 24]", last_tool)
        self.assertIn("not edited any file yet", last_tool)
        # Original caller list untouched
        self.assertNotIn("[Step ", msgs[-1]["content"])

        # Shell in-place sed suppresses unedited nudge
        msgs2 = list(msgs)
        msgs2[1] = {"role": "assistant", "tool_calls": [{"function": {"name": "terminal", "arguments": '{"command":"sed -i s/a/b/ foo.py"}'}}]}
        out2 = mod.apply_glimmer_budget_policy(
            {"messages": msgs2, "tools": [{"function": {"name": "read_file"}}, {"function": {"name": "terminal"}}]},
            model="muse-glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            settings=DEFAULT_SETTINGS,
        )
        assert out2 is not None
        self.assertIn("[Step 16/40 | remaining: 24]", out2["request"]["messages"][-1]["content"])
        self.assertNotIn("not edited any file yet", out2["request"]["messages"][-1]["content"])

    def test_auto_escalate_opt_in(self) -> None:
        msgs = [{"role": "user", "content": "fix"}]
        for k in range(1, 21):
            msgs.append({"role": "assistant", "tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "content": f"out {k}"})
        s_esc = dict(DEFAULT_SETTINGS, auto_escalate_coding_effort=True, auto_escalate_after_step=20)
        out = mod.apply_glimmer_budget_policy(
            {
                "messages": msgs,
                "reasoning_effort": "low",
                "temperature": 0.0,
                "tools": [{"function": {"name": "edit_file"}}],
            },
            model="muse-glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            settings=s_esc,
        )
        assert out is not None
        self.assertEqual(out["request"]["reasoning_effort"], "high")
        self.assertEqual(out["request"]["temperature"], 0.6)
        self.assertEqual(out["request"]["extra_body"]["reasoning_budget_tokens"], 3072)

    def test_coding_turn_min_effort_standalone_prompt(self) -> None:
        s_med = dict(DEFAULT_SETTINGS, coding_turn_min_effort="medium")
        out = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "Write a Python function `eval_expr(s: str) -> int` supporting `+`, `-`, `*`, `/`."}],
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 2048,
            },
            model="glimmer-1.5-30b",
            base_url="http://127.0.0.1:8000/v1",
            settings=s_med,
        )
        assert out is not None
        req = out["request"]
        self.assertEqual(req["reasoning_effort"], "medium")
        self.assertEqual(req["extra_body"]["reasoning_effort"], "medium")
        self.assertEqual(req["extra_body"]["reasoning_budget_tokens"], 3072)
        self.assertEqual(req["temperature"], 0.6)
        self.assertEqual(req["top_p"], 0.95)
        self.assertEqual(req["max_tokens"], 4608)

    def test_coding_turn_min_effort_skips_non_coding_and_off(self) -> None:
        s_med = dict(DEFAULT_SETTINGS, coding_turn_min_effort="medium")
        # Non-coding question stays low / temp=0
        out = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "reasoning_effort": "low",
                "temperature": 0.0,
            },
            model="glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            settings=s_med,
        )
        assert out is not None
        self.assertEqual(out["request"]["temperature"], 0.0)
        self.assertEqual(out["request"]["extra_body"]["reasoning_budget_tokens"], 1536)
        # Explicitly disabled coding_turn_min_effort keeps coding prompt at low
        s_off = dict(DEFAULT_SETTINGS, coding_turn_min_effort="off")
        out2 = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "Write a Python function `foo()`."}],
                "reasoning_effort": "low",
                "temperature": 0.0,
            },
            model="glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            settings=s_off,
        )
        assert out2 is not None
        self.assertEqual(out2["request"]["temperature"], 0.0)
        self.assertEqual(out2["request"]["extra_body"]["reasoning_budget_tokens"], 1536)

    def test_coding_turn_min_effort_respects_tools_and_higher_effort(self) -> None:
        s_med = dict(DEFAULT_SETTINGS, coding_turn_min_effort="medium")
        # Coding tools attached promotes even generic prompt
        out = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "Help with this repo"}],
                "reasoning_effort": "low",
                "temperature": 0.0,
                "tools": [{"type": "function", "function": {"name": "edit_file"}}],
            },
            model="glimmer-1.5-30b",
            base_url="http://127.0.0.1:8000/v1",
            settings=s_med,
        )
        assert out is not None
        self.assertEqual(out["request"]["reasoning_effort"], "medium")
        self.assertEqual(out["request"]["temperature"], 0.6)
        # Explicit high effort is never downgraded
        out_hi = mod.apply_glimmer_budget_policy(
            {
                "messages": [{"role": "user", "content": "Write a Python function `bar()`."}],
                "reasoning_effort": "high",
                "temperature": 0.6,
            },
            model="glimmer-1.5-30b",
            base_url="http://127.0.0.1:8000/v1",
            settings=s_med,
        )
        assert out_hi is not None
        self.assertEqual(out_hi["request"]["extra_body"]["reasoning_budget_tokens"], 6144)
        self.assertNotIn("coding_min_effort", out_hi["reason"])

    def test_register_hook(self) -> None:
        registered = {}

        class FakeCtx:
            def get_config(self, k, default=None):
                return DEFAULT_SETTINGS.get(k, default)

            def register_middleware(self, name, fn):
                registered[name] = fn

        mod.register(FakeCtx())
        self.assertIn("llm_request", registered)
        res = registered["llm_request"](
            request={"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"},
            model="muse-glimmer-1.5-30b",
            base_url="http://127.0.0.1:8092/v1",
            api_mode="chat_completions",
        )
        assert res is not None
        self.assertEqual(res["source"], "baki-glimmer-budget")


if __name__ == "__main__":
    unittest.main(verbosity=2)
