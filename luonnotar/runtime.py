"""Luonnotar runtime: chat rendering, generation, sampling, and KV-prefix reuse."""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .chat import ChatTemplate, ChatTemplateError, normalize_messages_for_template
from .core import CoreEngine, CoreSession, CoreError, ensure_prepared
from .generation import ChatStreamParser, GenerationResult, RawStreamParser
from .sampling import SamplingParams, sample_token
from .tokenizer import MuseTokenizer


@dataclass
class RuntimeOptions:
    gguf_path: str
    cache_dir: str | None = None
    context_size: int = 131072
    threads: int = 0
    force_prepare: bool = False
    cpu_only: bool = False
    gpu_budget_mb: int | None = None
    gpu_policy: str | None = None


class LuonnotarRuntime:
    def __init__(self, options: RuntimeOptions):
        self.options = options
        gguf = Path(options.gguf_path).resolve()
        if not gguf.is_file():
            raise FileNotFoundError(f"GGUF model not found: {gguf}")
        self.gguf_path = gguf
        self.tokenizer = MuseTokenizer.from_gguf(gguf)
        self.chat_template = ChatTemplate(self.tokenizer.config.chat_template)
        if options.cpu_only:
            os.environ["LUONNOTAR_GPU"] = "0"
        elif "LUONNOTAR_GPU" not in os.environ:
            os.environ["LUONNOTAR_GPU"] = "1"
        if options.gpu_budget_mb is not None:
            os.environ["LUONNOTAR_GPU_BUDGET_MB"] = str(int(options.gpu_budget_mb))
        if options.gpu_policy:
            os.environ["LUONNOTAR_GPU_POLICY"] = options.gpu_policy
        self.lnf_path = ensure_prepared(gguf, options.cache_dir, force=options.force_prepare)
        self.engine = CoreEngine.open(self.lnf_path, threads=options.threads)
        self.engine_info = self.engine.info()
        self.context_size = int(options.context_size)
        if self.context_size < 2:
            raise ValueError("context_size must be at least 2")
        self.session = self.engine.session(self.context_size)
        self._lock = threading.Lock()

    def close(self) -> None:
        if getattr(self, "session", None) is not None:
            self.session.close()
            self.session = None
        if getattr(self, "engine", None) is not None:
            self.engine.close()
            self.engine = None

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str = "xhigh",
        current_date: str | None = None,
        response_format: dict[str, Any] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        text = self.chat_template.render(
            messages,
            bos_token=self.tokenizer.bos_token,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            current_date=current_date,
            response_format=response_format,
        )
        return text

    def encode_chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        rendered = self.render_chat(messages, **kwargs)
        return self.tokenizer.encode(rendered, add_bos=False)

    def _sync_prefix(self, prompt_ids: list[int]) -> tuple[int, float]:
        """Find the longest reusable KV prefix and evaluate only the suffix.

        At least the final prompt token is always re-evaluated: this makes the
        session's retained logits correspond to the end of the new prompt even
        when the whole prompt already exists in the cache.
        """

        if not prompt_ids:
            raise ValueError("prompt is empty")
        cached = self.session.tokens()
        common = 0
        limit = min(len(cached), len(prompt_ids))
        while common < limit and cached[common] == prompt_ids[common]:
            common += 1
        keep = min(common, len(prompt_ids) - 1)
        self.session.rewind(keep)
        t0 = time.perf_counter()
        self.session.eval(prompt_ids[keep:])
        elapsed = time.perf_counter() - t0
        return keep, elapsed

    def generate(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        *,
        stop: list[str] | None = None,
        tool_mode: bool = False,
        raw: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield reasoning/content/tool_call delta events followed by one done event.

        The caller must hold ``self._lock`` or be the only thread using the runtime.
        """

        if params is None:
            params = SamplingParams()
        if params.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if len(prompt_ids) >= self.context_size:
            raise ValueError(
                f"prompt needs {len(prompt_ids)} tokens and context is {self.context_size}"
            )
        max_new = min(params.max_tokens, self.context_size - len(prompt_ids))
        started = time.perf_counter()
        reused, prefill_seconds = self._sync_prefix(prompt_ids)
        rng = random.Random(int(params.seed) if params.seed is not None else 0)
        parser = RawStreamParser(self.tokenizer) if raw else ChatStreamParser(self.tokenizer)
        stop_list = [s for s in (stop or []) if s]
        max_stop = max((len(s) for s in stop_list), default=0)
        stop_pending = ""
        stop_hit = False
        generated = 0
        first_token_time: float | None = None
        decode_started: float | None = None
        decode_elapsed = 0.0
        too_long = False

        def filter_content_text(text: str) -> Iterator[dict[str, Any]]:
            nonlocal stop_pending, stop_hit
            if not text:
                return
            if not stop_list:
                yield {"type": "content", "text": text}
                return
            stop_pending += text
            while True:
                best_pos = None
                best_stop = None
                for s in stop_list:
                    p = stop_pending.find(s)
                    if p >= 0 and (best_pos is None or p < best_pos):
                        best_pos, best_stop = p, s
                if best_pos is not None:
                    if best_pos > 0:
                        yield {"type": "content", "text": stop_pending[:best_pos]}
                    stop_pending = ""
                    stop_hit = True
                    return
                keep = max(0, len(stop_pending) - max_stop + 1)
                if keep > 0:
                    yield {"type": "content", "text": stop_pending[:keep]}
                    stop_pending = stop_pending[keep:]
                return

        # max_tokens == 0: finish without consuming a token.
        for step in range(max_new):
            if step > 0:
                # logits were refreshed at the end of the previous iteration
                pass
            logits = self.session.last_logits()
            next_id = sample_token(
                logits,
                temperature=params.temperature,
                top_k=params.top_k,
                top_p=params.top_p,
                rng=rng,
            )
            if first_token_time is None:
                first_token_time = time.perf_counter() - started
                decode_started = time.perf_counter()
            generated += 1
            events = parser.push(next_id)
            for event in events:
                if event["type"] == "content":
                    for out in filter_content_text(event["text"]):
                        yield out
                else:
                    yield event
            # Store the generated token's KV. This keeps the cache canonical for
            # a following chat turn and produces logits for the next step.
            t_before_eval = time.perf_counter()
            self.session.eval([next_id])
            decode_elapsed += time.perf_counter() - t_before_eval
            if stop_hit or parser.finished:
                break
            if generated >= max_new:
                too_long = True
                break

        if not stop_hit and not parser.finished:
            for event in parser.finish():
                if event["type"] == "content":
                    for out in filter_content_text(event["text"]):
                        yield out
                else:
                    yield event
            too_long = generated >= max_new
        if stop_pending and not stop_hit:
            yield {"type": "content", "text": stop_pending}
            stop_pending = ""

        if stop_hit:
            finish_reason = "stop"
        elif too_long or generated >= max_new and not parser.finished:
            finish_reason = "length"
        elif parser.tool_calls:
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop"
        # If a stop hit on the final(max_tokens) token, completion length wins.
        if generated >= max_new and not parser.finished and max_new > 0:
            finish_reason = "length"
        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": generated,
            "reused_tokens": reused,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_elapsed,
            "time_to_first_token": first_token_time,
        }

    def collect_result(self, events: Iterable[dict[str, Any]]) -> GenerationResult:
        result = GenerationResult()
        for event in events:
            if event["type"] == "content":
                result.content += event["text"]
            elif event["type"] == "reasoning":
                result.reasoning_content += event["text"]
            elif event["type"] == "tool_call":
                result.tool_calls.append(
                    {
                        "id": event["id"],
                        "type": "function",
                        "function": {"name": event["name"], "arguments": event["arguments"]},
                    }
                )
            elif event["type"] == "done":
                result.finish_reason = event["finish_reason"]
                result.prompt_tokens = event["prompt_tokens"]
                result.completion_tokens = event["completion_tokens"]
                result.reused_tokens = event["reused_tokens"]
                result.prefill_seconds = event["prefill_seconds"]
                result.decode_seconds = event["decode_seconds"]
                result.time_to_first_token = event["time_to_first_token"]
        return result

    def generate_chat(
        self,
        messages: list[dict[str, Any]],
        params: SamplingParams | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str = "xhigh",
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        prompt_ids = self.encode_chat(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
        )
        yield from self.generate(prompt_ids, params, stop=stop, tool_mode=bool(tools))
