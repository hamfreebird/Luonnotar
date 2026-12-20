"""Muse Glimmer 1.5 chat-template rendering and message normalization.

The template itself is data embedded in the GGUF (and published in the official model
repository). Jinja2 is used only as a generic template engine.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from typing import Any

import jinja2


class ChatTemplateError(ValueError):
    pass


def _raise_exception(message: str) -> None:
    raise ChatTemplateError(str(message))


def _strip_generation_blocks(template: str) -> str:
    """Turn Transformers-only ``{% generation %}`` markers into whitespace-equivalent comments."""

    import re

    def repl(match: re.Match[str]) -> str:
        tag = match.group(0)
        return "{#" + tag[2:-2] + "#}"

    return re.sub(r"{%-?\s*(?:end)?generation\s*-?%}", repl, template)


def _normalize_tool_calls(message: dict[str, Any]) -> dict[str, Any]:
    out = dict(message)
    if out.get("reasoning") is not None and out.get("reasoning_content") is None:
        out["reasoning_content"] = out["reasoning"]
    tcs = out.get("tool_calls")
    if tcs:
        normalized = []
        for tc in tcs:
            tc = dict(tc)
            fn = dict(tc.get("function", {}))
            args = fn.get("arguments", {})
            if isinstance(args, str):
                if not args.strip():
                    args = {}
                else:
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError as exc:
                        raise ChatTemplateError(
                            "tool_call.function.arguments must be a JSON object or mapping"
                        ) from exc
            if not isinstance(args, dict):
                raise ChatTemplateError("tool_call.function.arguments must decode to a mapping")
            fn["arguments"] = args
            tc["function"] = fn
            normalized.append(tc)
        out["tool_calls"] = normalized
    return out


def normalize_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy messages and apply the input conventions required by the official template."""

    prepared = [deepcopy(m) for m in messages]
    # Resolve OpenAI tool_call_id -> tool name because the template's tool branch wants a name.
    call_names: dict[str, str] = {}
    for m in prepared:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if tc.get("id") is not None and fn.get("name"):
                call_names[str(tc["id"])] = str(fn["name"])
    out: list[dict[str, Any]] = []
    for m in prepared:
        if m.get("role") == "assistant":
            m = _normalize_tool_calls(m)
        if m.get("role") == "tool" and not m.get("name"):
            cid = m.get("tool_call_id")
            if cid is not None and str(cid) in call_names:
                m["name"] = call_names[str(cid)]
        out.append(m)
    return out


class ChatTemplate:
    def __init__(self, template: str) -> None:
        if not template.strip():
            raise ChatTemplateError("chat template is empty")
        self.raw_template = template
        self._cleaned_template = _strip_generation_blocks(template)
        self._env = jinja2.Environment(
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
            autoescape=False,
            keep_trailing_newline=True,
        )
        self._env.globals["raise_exception"] = _raise_exception
        self._env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self._template = self._env.from_string(self._cleaned_template)

    def render(
        self,
        messages: list[dict[str, Any]],
        *,
        bos_token: str,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "xhigh",
        current_date: str | None = None,
        cutoff_date: str = "2026-02-28",
        response_format: dict[str, Any] | None = None,
        deferred_render_mode: str = "tool_name_and_description",
    ) -> str:
        prepared = normalize_messages_for_template(messages)
        ctx: dict[str, Any] = {
            "messages": prepared,
            "bos_token": bos_token,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "reasoning_effort": reasoning_effort,
            "cutoff_date": cutoff_date,
            "current_date": current_date or datetime.now().strftime("%Y-%m-%d"),
            "deferred_render_mode": deferred_render_mode,
        }
        if response_format is not None:
            ctx["response_format"] = response_format
        try:
            return self._template.render(**ctx)
        except ChatTemplateError:
            raise
        except Exception as exc:  # pragma: no cover - error context is for the caller
            raise ChatTemplateError(f"failed to render chat template: {exc}") from exc
