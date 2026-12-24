"""BAKI Muse-Glimmer-1.5-30B reasoning-budget, sampling, and coding-step guardrail plugin (v0.1.0).

Adapted from BAKI-inkling2-mini's `baki-inkling-budget` middleware for Glimmer's
effort tiers:
- low / minimal / unset: 1536 thinking tokens
- medium: 3072 thinking tokens
- high: 6144 thinking tokens (3072 when OpenAI tools are attached)
- xhigh / max / ultra: 8192 thinking tokens (3072 when OpenAI tools are attached)
- answer_reserve_tokens: 1536 tokens headroom guaranteed in max_tokens
- greedy loop guard: lifts temperature=0 -> 0.6 (top_p=0.95) on medium/high/xhigh/max
- prefix-cache-safe two-stage coding step-budget footer & nudges (40/16/26) with
  shell/terminal in-place file-edit detection
- opt-in adaptive coding effort escalation (off by default)
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse

DEFAULT_BUDGET_MESSAGE = (
    "\nOkay, I have thought enough. Let me give my final answer clearly now."
)

XHIGH_EFFORTS = frozenset({"xhigh", "max", "ultra"})
HIGH_EFFORTS = frozenset({"high"})
MEDIUM_EFFORTS = frozenset({"medium"})
LOW_EFFORTS = frozenset({"minimal", "low"})
DISABLED_EFFORTS = frozenset({"none", "off", "false"})

VALID_CODING_NUDGE_MODES = frozenset({"auto", "on", "off"})
VALID_MIN_EFFORTS = frozenset({"off", "none", "low", "medium", "high"})
_EFFORT_RANK = {"minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 4, "ultra": 4}
_CODING_PROMPT_RE = re.compile(
    r"\b(?:python|typescript|javascript|rust|golang|c\+\+|java|sql|bash|shell)\b"
    r"|```(?:python|py|js|ts|rs|go|cpp|c|sh|bash|sql|json)?\b"
    r"|\b(?:write|implement|fix|debug|refactor)\s+(?:a\s+|an\s+|the\s+|two\s+)?(?:python\s+)?(?:function|class|method|script|program|algorithm|parser|cache|bug)\b"
    r"|\breturn\s+only\s+(?:python|code)\b"
    r"|\bdef\s+[a-z_][a-z0-9_]*\s*\(",
    re.IGNORECASE,
)

APPROVED_GLIMMER_HOSTS = frozenset({"127.0.0.1", "localhost"})
APPROVED_GLIMMER_PORTS = frozenset({8000, 8092, 8091, 18180, 9119})
APPROVED_GLIMMER_MODELS = frozenset(
    {
        "muse-glimmer-1.5-30b",
        "glimmer-1.5",
        "glimmer-1.5-30b",
        "glimmer15-opt1",
        "local-glimmer15",
    }
)

DIRECT_EDIT_TOOL_NAMES = frozenset(
    {
        "patch",
        "apply_patch",
        "apply_diff",
        "edit_file",
        "write_file",
        "create_file",
        "patch_file",
        "replace_file",
        "replace_file_content",
        "multi_replace_file_content",
        "write_to_file",
        "str_replace",
        "str_replace_editor",
        "file_edit",
        "file_write",
        "code_edit",
        "edit_code",
        "write_code",
        "multi_edit",
        "modify_file",
        "update_file",
        "save_file",
        "insert_lines",
    }
)
SHELL_TOOL_NAMES = frozenset(
    {
        "terminal",
        "run_shell",
        "shell",
        "bash",
        "sh",
        "zsh",
        "exec",
        "run_command",
        "execute_command",
        "execute_code",
    }
)
FILE_INSPECT_TOOL_NAMES = frozenset(
    {
        "read_file",
        "view_file",
        "open_file",
        "cat_file",
        "file_read",
        "search_files",
        "search_code",
        "code_search",
        "grep",
        "grep_search",
        "ripgrep",
        "find_files",
        "find_by_name",
        "list_dir",
        "list_files",
        "glob",
    }
)

_EDIT_VERBS = frozenset({"edit", "write", "replace", "create", "modify", "insert", "update", "apply"})
_READONLY_TOOL_VERBS = frozenset({"read", "view", "show", "get", "inspect", "list", "search", "review", "compare", "check"})
_CODE_FILE_NOUNS = frozenset({"file", "files", "code", "source", "line", "lines", "content", "editor", "str"})
_INSPECT_VERBS = frozenset({"read", "view", "search", "find", "list", "open", "grep"})
_INSPECT_NOUNS = frozenset({"file", "files", "code", "dir", "directory", "repo", "symbol", "symbols"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_SHELL_SED_INPLACE_RE = re.compile(r"(?:^|[;&|(\s])sed\s+(?:[^\n;&|]*\s)?(?:-[a-zA-Z]*i|--in-place)\b")
_SHELL_PERL_INPLACE_RE = re.compile(r"(?:^|[;&|(\s])perl\s+(?:[^\n;&|]*\s)?-[a-zA-Z]*i")
_SHELL_GIT_APPLY_RE = re.compile(r"(?:^|[;&|(\s])git\s+apply\b")
_SHELL_GIT_APPLY_DRY_RE = re.compile(r"--(?:check|stat|numstat|summary)\b")
_SHELL_PATCH_RE = re.compile(r"(?:^|[;&|(\s])patch\s+(?:[^\n;&|]*\s)?-p\d*")
_SHELL_PATCH_DRY_RE = re.compile(r"--dry-run\b")
_SHELL_TEE_RE = re.compile(r"(?:^|[;&|(\s])tee\s+(?:-[a-zA-Z]+\s+)*([^\s;&|<>]+)")
_SHELL_PY_WRITE_RE = re.compile(
    r"(?:open\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][waxr+]*[wa+][waxr+b]*['\"]|\.write_text\s*\(|\.write_bytes\s*\()"
)
_SHELL_PY_OPEN_PATH_RE = re.compile(r"(?:open|Path)\s*\(\s*[rRbBuUfF]*['\"]([^'\"]+)['\"]")
_SHELL_REDIR_RE = re.compile(r"(?<![0-9&])>>?\s*['\"]?([^\s;&|'\"<>]+)")


def _is_scratch_or_null_path(path: str) -> bool:
    p = (path or "").strip().strip("'\"")
    if not p:
        return True
    return p in ("/dev/null", "/dev/stdout", "/dev/stderr", "-") or p.startswith("/tmp/") or p.startswith("&")


def _extract_shell_command_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except Exception:
            return arguments
        arguments = parsed
    if isinstance(arguments, dict):
        for k in ("command", "cmd", "script", "code", "CommandLine"):
            v = arguments.get(k)
            if isinstance(v, str) and v.strip():
                return v
    return ""


def _is_shell_file_edit_command(cmd: str) -> bool:
    if not cmd:
        return False
    if _SHELL_SED_INPLACE_RE.search(cmd) or _SHELL_PERL_INPLACE_RE.search(cmd):
        return True
    if _SHELL_GIT_APPLY_RE.search(cmd) and not _SHELL_GIT_APPLY_DRY_RE.search(cmd):
        return True
    if _SHELL_PATCH_RE.search(cmd) and not _SHELL_PATCH_DRY_RE.search(cmd):
        return True
    for m in _SHELL_TEE_RE.finditer(cmd):
        if not _is_scratch_or_null_path(m.group(1)):
            return True
    if _SHELL_PY_WRITE_RE.search(cmd):
        paths = _SHELL_PY_OPEN_PATH_RE.findall(cmd)
        if not paths or any(not _is_scratch_or_null_path(p) for p in paths):
            return True
    for m in _SHELL_REDIR_RE.finditer(cmd):
        if not _is_scratch_or_null_path(m.group(1)):
            return True
    return False


def _tool_tokens(name: str) -> set[str]:
    return {t for t in _TOKEN_SPLIT_RE.split((name or "").lower()) if t}


def _is_edit_tool_name(name: str) -> bool:
    nl = (name or "").strip().lower()
    if not nl:
        return False
    if nl in DIRECT_EDIT_TOOL_NAMES:
        return True
    toks = _tool_tokens(nl)
    if toks & _READONLY_TOOL_VERBS:
        return False
    return bool((toks & _EDIT_VERBS) and (toks & _CODE_FILE_NOUNS))


def _is_shell_tool_name(name: str) -> bool:
    nl = (name or "").strip().lower()
    return nl in SHELL_TOOL_NAMES or bool(_tool_tokens(nl) & {"shell", "bash", "terminal"})


def _is_file_inspect_tool_name(name: str) -> bool:
    nl = (name or "").strip().lower()
    if nl in FILE_INSPECT_TOOL_NAMES:
        return True
    toks = _tool_tokens(nl)
    return bool((toks & _INSPECT_VERBS) and (toks & _INSPECT_NOUNS))


def _extract_tool_names(tools: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(tools, list):
        return names
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        nm = fn.get("name") if isinstance(fn, dict) else t.get("name")
        if isinstance(nm, str) and nm.strip():
            names.append(nm.strip())
    return names


def _has_coding_tools(tools: Any) -> bool:
    names = _extract_tool_names(tools)
    if any(_is_edit_tool_name(n) for n in names):
        return True
    return any(_is_shell_tool_name(n) for n in names) and any(_is_file_inspect_tool_name(n) for n in names)


def _tool_call_edits_file(tc: Any) -> bool:
    if not isinstance(tc, dict):
        return False
    fn = tc.get("function")
    name = (fn.get("name") if isinstance(fn, dict) else tc.get("name")) or ""
    args = fn.get("arguments") if isinstance(fn, dict) else tc.get("arguments")
    if _is_edit_tool_name(str(name)):
        return True
    if _is_shell_tool_name(str(name)):
        return _is_shell_file_edit_command(_extract_shell_command_text(args))
    return False


def _count_current_turn_tool_steps(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    steps = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            steps = 0
        elif role == "assistant" and m.get("tool_calls"):
            steps += 1
    return steps


def _normalize_coding_nudge_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    return val if val in VALID_CODING_NUDGE_MODES else None


def _normalize_min_effort(raw: Any) -> str:
    if raw is None:
        return "off"
    val = str(raw).strip().lower()
    if val in ("none", "false", ""):
        return "off"
    return val if val in VALID_MIN_EFFORTS else "off"


def _looks_like_coding_prompt(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str) and content.strip():
            return bool(_CODING_PROMPT_RE.search(content))
        if isinstance(content, list):
            parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            joined = "\n".join(parts)
            if joined.strip():
                return bool(_CODING_PROMPT_RE.search(joined))
        break
    return False


def _is_glimmer_route(model: str, base_url: str, *, settings: dict[str, Any] | None = None) -> bool:
    m = (model or "").strip().lower()
    if not m:
        return False
    cfg_models = (settings or {}).get("approved_models")
    allowed_models = (
        frozenset(str(x).strip().lower() for x in cfg_models if str(x).strip())
        if isinstance(cfg_models, (list, tuple, set, frozenset)) and cfg_models
        else APPROVED_GLIMMER_MODELS
    )
    if m not in allowed_models:
        return False

    u = (base_url or "").strip()
    if not u:
        return True

    parsed = urlparse(u if "://" in u else f"http://{u}")
    host = (parsed.hostname or "").strip().lower()
    try:
        port = parsed.port
    except ValueError:
        return False

    cfg_ports = (settings or {}).get("approved_ports")
    allowed_ports = (
        frozenset(int(x) for x in cfg_ports)
        if isinstance(cfg_ports, (list, tuple, set, frozenset)) and cfg_ports
        else APPROVED_GLIMMER_PORTS
    )
    return host in APPROVED_GLIMMER_HOSTS and port in allowed_ports


def _extract_effort(request: dict[str, Any]) -> str:
    extra = request.get("extra_body")
    if not isinstance(extra, dict):
        extra = {}
    for candidate in (request.get("reasoning_effort"), extra.get("reasoning_effort")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip().lower()
    reasoning_obj = extra.get("reasoning")
    if isinstance(reasoning_obj, dict):
        if reasoning_obj.get("enabled") is False:
            return "none"
        eff = reasoning_obj.get("effort")
        if isinstance(eff, str) and eff.strip():
            return eff.strip().lower()
    return "low"


def _has_explicit_budget(request: dict[str, Any]) -> bool:
    if request.get("reasoning_budget_tokens") is not None:
        return True
    extra = request.get("extra_body")
    return isinstance(extra, dict) and extra.get("reasoning_budget_tokens") is not None


def _read_settings(ctx: Any) -> dict[str, Any]:
    norm_mode = _normalize_coding_nudge_mode(ctx.get_config("coding_step_nudge_mode", None))
    return {
        "enabled": bool(ctx.get_config("enabled", True)),
        "low_budget_tokens": int(ctx.get_config("low_budget_tokens", 1536)),
        "medium_budget_tokens": int(ctx.get_config("medium_budget_tokens", 3072)),
        "high_budget_tokens": int(ctx.get_config("high_budget_tokens", 6144)),
        "xhigh_budget_tokens": int(ctx.get_config("xhigh_budget_tokens", 8192)),
        "high_tool_budget_tokens": int(ctx.get_config("high_tool_budget_tokens", 3072)),
        "answer_reserve_tokens": int(ctx.get_config("answer_reserve_tokens", 1536)),
        "guard_greedy_temperature": bool(ctx.get_config("guard_greedy_temperature", True)),
        "reasoning_budget_message": str(ctx.get_config("reasoning_budget_message", DEFAULT_BUDGET_MESSAGE)),
        "coding_step_nudge_mode": norm_mode or "auto",
        "coding_step_budget": int(ctx.get_config("coding_step_budget", 40)),
        "coding_step_nudge_after": int(ctx.get_config("coding_step_nudge_after", 16)),
        "coding_step_urgent_after": int(ctx.get_config("coding_step_urgent_after", 26)),
        "auto_escalate_coding_effort": bool(ctx.get_config("auto_escalate_coding_effort", False)),
        "auto_escalate_after_step": int(ctx.get_config("auto_escalate_after_step", 20)),
        "coding_turn_min_effort": _normalize_min_effort(ctx.get_config("coding_turn_min_effort", "off")),
    }


def _apply_coding_step_nudge(
    messages: Any,
    *,
    step_budget: int = 40,
    nudge_after: int = 16,
    urgent_after: int = 26,
) -> tuple[list[dict[str, Any]], str] | None:
    if not isinstance(messages, list) or not messages:
        return None
    budget = max(1, int(step_budget))
    eff_nudge = int(nudge_after)
    eff_urgent = int(urgent_after)

    new_messages: list[dict[str, Any]] | None = None
    step_idx = 0
    has_edited = False
    latest_tag: str | None = None
    any_modified = False

    n = len(messages)
    i = 0
    while i < n:
        m = messages[i]
        if not isinstance(m, dict):
            i += 1
            continue
        role = m.get("role")
        if role == "user":
            step_idx = 0
            has_edited = False
            i += 1
            continue
        if role == "assistant" and m.get("tool_calls"):
            step_idx += 1
            for tc in m.get("tool_calls") or []:
                if _tool_call_edits_file(tc):
                    has_edited = True
            j = i + 1
            last_tool_idx = -1
            while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
                last_tool_idx = j
                j += 1
            if last_tool_idx >= 0:
                tmsg = messages[last_tool_idx]
                tcontent = tmsg.get("content")
                if isinstance(tcontent, str) and not ("[Step " in tcontent and "remaining:" in tcontent):
                    remaining = max(0, budget - step_idx)
                    footer = f"\n[Step {step_idx}/{budget} | remaining: {remaining}]"
                    tag = f"coding_step={step_idx}/{budget}"
                    if (not has_edited) and remaining > 0:
                        if eff_urgent > 0 and step_idx >= eff_urgent:
                            footer += (
                                f"\nURGENT: Only {remaining} steps remain and you still have NOT edited any file. "
                                "Apply your best minimal fix right now and run targeted tests."
                            )
                            tag += ",urgent_edit_nudge"
                        elif eff_nudge > 0 and step_idx >= eff_nudge:
                            footer += (
                                f"\nYou have not edited any file yet and have {remaining} steps remaining — "
                                "pinpoint the root cause, apply a minimal edit, and run tests."
                            )
                            tag += ",edit_nudge"
                    if new_messages is None:
                        new_messages = list(messages)
                    updated_tool = dict(tmsg)
                    updated_tool["content"] = tcontent + footer
                    new_messages[last_tool_idx] = updated_tool
                    any_modified = True
                    if last_tool_idx == n - 1:
                        latest_tag = tag
            i = j
            continue
        i += 1

    if not any_modified or new_messages is None:
        return None
    return new_messages, (latest_tag or "coding_step_prefix_sync")


def apply_glimmer_budget_policy(
    request: dict[str, Any],
    *,
    model: str = "",
    base_url: str = "",
    api_mode: str = "",
    settings: dict[str, Any],
) -> dict[str, Any] | None:
    """Pure policy transform returning updated request dict, or None when no change applies."""
    if not settings.get("enabled", True):
        return None
    if api_mode and api_mode != "chat_completions":
        return None
    eff_model = str(model or request.get("model") or "")
    if not _is_glimmer_route(eff_model, str(base_url or ""), settings=settings):
        return None

    effort = _extract_effort(request)
    if effort in DISABLED_EFFORTS:
        return None

    updated = dict(request)
    extra = dict(updated.get("extra_body") or {}) if isinstance(updated.get("extra_body"), dict) else {}
    changed = False
    reasons: list[str] = []

    tools = updated.get("tools")
    has_tools = bool(tools)
    nudge_mode = _normalize_coding_nudge_mode(settings.get("coding_step_nudge_mode", "auto")) or "auto"
    should_nudge = (nudge_mode == "on" and has_tools) or (nudge_mode == "auto" and _has_coding_tools(tools))

    if bool(settings.get("auto_escalate_coding_effort", False)) and should_nudge and effort in LOW_EFFORTS:
        esc_after = max(1, int(settings.get("auto_escalate_after_step", 20)))
        cur_steps = _count_current_turn_tool_steps(updated.get("messages"))
        if cur_steps >= esc_after:
            prev_effort = effort
            effort = "high"
            updated["reasoning_effort"] = "high"
            extra["reasoning_effort"] = "high"
            changed = True
            reasons.append(f"auto_escalate={prev_effort}->high@step{cur_steps}")

    min_coding_effort = _normalize_min_effort(settings.get("coding_turn_min_effort", "off"))
    if min_coding_effort != "off" and min_coding_effort in _EFFORT_RANK and effort in _EFFORT_RANK:
        if _EFFORT_RANK[effort] < _EFFORT_RANK[min_coding_effort]:
            is_coding_turn = should_nudge or _looks_like_coding_prompt(updated.get("messages"))
            if is_coding_turn:
                prev_effort = effort
                effort = min_coding_effort
                updated["reasoning_effort"] = min_coding_effort
                extra["reasoning_effort"] = min_coding_effort
                changed = True
                reasons.append(f"coding_min_effort={prev_effort}->{min_coding_effort}")

    if not _has_explicit_budget(updated):
        if effort in XHIGH_EFFORTS:
            budget = settings.get("high_tool_budget_tokens", 3072) if has_tools else settings.get("xhigh_budget_tokens", 8192)
        elif effort in HIGH_EFFORTS:
            budget = settings.get("high_tool_budget_tokens", 3072) if has_tools else settings.get("high_budget_tokens", 6144)
        elif effort in MEDIUM_EFFORTS:
            budget = settings.get("medium_budget_tokens", 3072)
        else:
            budget = settings.get("low_budget_tokens", 1536)

        if budget >= 0:
            extra["reasoning_budget_tokens"] = budget
            if not extra.get("reasoning_budget_message"):
                extra["reasoning_budget_message"] = settings.get("reasoning_budget_message", DEFAULT_BUDGET_MESSAGE)
            changed = True
            reasons.append(f"effort={effort},budget={budget}")
    else:
        raw_b = updated.get("reasoning_budget_tokens", extra.get("reasoning_budget_tokens"))
        budget = int(raw_b) if isinstance(raw_b, int) else -1

    if settings.get("guard_greedy_temperature", True) and (effort in MEDIUM_EFFORTS or effort in HIGH_EFFORTS or effort in XHIGH_EFFORTS):
        temp = updated.get("temperature")
        if temp is not None and float(temp) == 0.0:
            updated["temperature"] = 0.6
            if updated.get("top_p") is None or float(updated["top_p"]) >= 1.0:
                updated["top_p"] = 0.95
            changed = True
            reasons.append("temp=0->0.6")

    reserve = max(256, int(settings.get("answer_reserve_tokens", 1536)))
    if budget > 0:
        min_total = budget + reserve
        for tok_key in ("max_completion_tokens", "max_tokens"):
            cur_max = updated.get(tok_key)
            if isinstance(cur_max, int) and cur_max > 0 and cur_max < min_total:
                updated[tok_key] = min_total
                changed = True
                reasons.append(f"{tok_key}={cur_max}->{min_total}")
                break

    if should_nudge:
        nudge_res = _apply_coding_step_nudge(
            updated.get("messages"),
            step_budget=int(settings.get("coding_step_budget", 40)),
            nudge_after=int(settings.get("coding_step_nudge_after", 16)),
            urgent_after=int(settings.get("coding_step_urgent_after", 26)),
        )
        if nudge_res is not None:
            updated["messages"], nudge_tag = nudge_res
            changed = True
            reasons.append(nudge_tag)

    if not changed:
        return None
    if extra:
        updated["extra_body"] = extra
    return {
        "request": updated,
        "source": "baki-glimmer-budget",
        "reason": ";".join(reasons),
    }


def register(ctx: Any) -> None:
    """Register the Muse-Glimmer-1.5-30B reasoning-budget middleware with Hermes."""

    def _middleware(**kw: Any) -> dict[str, Any] | None:
        request = kw.get("request")
        if not isinstance(request, dict):
            return None
        return apply_glimmer_budget_policy(
            request,
            model=str(kw.get("model") or ""),
            base_url=str(kw.get("base_url") or ""),
            api_mode=str(kw.get("api_mode") or ""),
            settings=_read_settings(ctx),
        )

    ctx.register_middleware("llm_request", _middleware)
