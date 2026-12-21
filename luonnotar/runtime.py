"""Luonnotar runtime: chat rendering, generation, sampling, and KV-prefix reuse."""

from __future__ import annotations

import os
import random
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .chat import ChatTemplate, ChatTemplateError, normalize_messages_for_template
from .core import CoreEngine, CoreSession, CoreError, ensure_prepared
from .generation import ChatStreamParser, GenerationResult, RawStreamParser
from .sampling import SamplingParams, sample_token, token_logprob_entry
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
    mmproj_path: str | None = None
    max_image_tokens: int = 4096
    dflash_path: str | None = None
    use_dflash: bool = False
    dflash_draft_tokens: int = 3


class LuonnotarRuntime:
    def __init__(self, options: RuntimeOptions):
        self.options = options
        gguf = Path(options.gguf_path).resolve()
        if not gguf.is_file() and not Path(str(gguf) + ".meta.json").is_file():
            raise FileNotFoundError(
                f"GGUF model or metadata sidecar not found: {gguf} "
                f"(expected the .gguf or {gguf.name}.meta.json)"
            )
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
        self._vision = None
        self._dflash = None
        self._dflash_enabled = False
        if self.options.use_dflash:
            try:
                self._get_dflash()
                self._dflash_enabled = True
            except RuntimeError:
                if self.options.dflash_path:
                    raise
                self._dflash_enabled = False
        # DFlash sliding-window target-feature cache. Only the last window is
        # needed to rebuild the drafter context after a KV prefix rewind.
        self._spec_features = np.zeros((0, 5 * int(self.engine_info.get("n_embd", 0) or 0)), dtype=np.float32)
        self._spec_feat_start = 0
        self._spec_feat_end = 0
        self._spec_logits_prompt: list[int] | None = None
        self._spec_logits_cache: np.ndarray | None = None
        self._spec_logits_valid = False

    def close(self) -> None:
        if getattr(self, "_vision", None) is not None:
            self._vision.close()
            self._vision = None
        if getattr(self, "_dflash", None) is not None:
            try:
                self._dflash.close()
            except Exception:
                pass
            self._dflash = None
        if getattr(self, "session", None) is not None:
            self.session.close()
            self.session = None
        if getattr(self, "engine", None) is not None:
            self.engine.close()
            self.engine = None

    def load_warm_state(self, prefix: str | os.PathLike[str]) -> None:
        """Restore a saved warm KV, DFlash feature ring, and prompt-end logits.

        The state is produced by ``scripts/bench_long_context.py --state-prefix``
        or an equivalent warm-up workflow. It is intended for long-context
        incremental serving where rebuilding the prompt KV would be expensive.
        """
        import json

        p = Path(prefix)
        meta = json.loads(Path(str(p) + ".state.json").read_text(encoding="utf-8"))
        logits_path = Path(str(p) + ".logits.npy")
        if not logits_path.is_file():
            raise RuntimeError(f"warm state has no prompt-end logits: {logits_path}")
        if not self._dflash_enabled:
            raise RuntimeError("warm state requires DFlash-enabled runtime")
        self.session.load(str(p) + ".lnrs")
        feats = np.asarray(np.load(str(p) + ".features.npy"), dtype=np.float32)
        self._spec_features = np.ascontiguousarray(feats)
        self._spec_feat_start = int(meta["start"])
        self._spec_feat_end = int(meta["end"])
        service = self._get_dflash()
        service.reset()
        w = service.sliding_window
        take = min(self._spec_feat_end, w)
        rows = self._spec_features[-take:]
        service.update_context(rows, base_pos=self._spec_feat_end - take)
        tokens = list(self.session.tokens())
        self._spec_logits_prompt = tokens
        self._spec_logits_cache = np.asarray(np.load(str(logits_path)), dtype=np.float32)
        self._spec_logits_valid = True
        if len(tokens) != int(meta.get("n_past", len(tokens))):
            raise RuntimeError("warm state token length mismatch")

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

    def _get_vision(self):
        if self._vision is not None:
            return self._vision
        from .vision import find_mmproj_path

        path = Path(self.options.mmproj_path).expanduser() if self.options.mmproj_path else find_mmproj_path(self.gguf_path)
        if path is None or not path.is_file():
            raise RuntimeError(
                "image input requires an mmproj GGUF; pass --mmproj or set LUONNOTAR_MMPROJ "
                "(place mmproj-*.gguf next to the main GGUF)"
            )
        from .muse_vision_ref import MuseVisionReference

        self._vision = MuseVisionReference(path)
        return self._vision

    def _get_dflash(self):
        if self._dflash is not None:
            return self._dflash
        from .dflash_runtime import DFlashService, find_dflash_path

        path = Path(self.options.dflash_path).expanduser() if self.options.dflash_path else find_dflash_path(self.gguf_path)
        if path is None or not path.is_file():
            raise RuntimeError(
                "DFlash is enabled but no drafter GGUF was found; pass --dflash-path or set LUONNOTAR_DFLASH"
            )
        self._dflash = DFlashService(path, self.engine, self.session)
        return self._dflash

    def prepare_chat_input(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str = "xhigh",
        response_format: dict[str, Any] | None = None,
        max_image_tokens: int | None = None,
        continue_final_message: bool = False,
    ) -> tuple[list[int], np.ndarray | None, np.ndarray | None, list[dict[str, Any]]]:
        """Prepare a text or static-image chat prompt.

        Returns (prompt_ids, embeddings_or_None, use_embedding_or_None, layouts).
        Text-only prompts use the ordinary encoder and return None for the mixed
        arrays; image prompts expand <|patch|> and run the lazy vision projector.
        """
        from .vision import expand_image_prompt, extract_image_sources

        sources = extract_image_sources(messages)
        if continue_final_message:
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError("continue_final_message requires the last message to be assistant")
            if not isinstance(messages[-1].get("content"), str):
                raise ValueError("continue_final_message requires string assistant content")
            if sources:
                raise ValueError("continue_final_message is not supported with image messages")
            prior = messages[:-1]
            rendered = self.render_chat(
                prior, tools=tools, reasoning_effort=reasoning_effort,
                response_format=response_format, add_generation_prompt=True,
            )
            # The Muse template's generation prompt is "<|start|>assistant".
            # Prefill the user-recipient channel and the assistant prefix so the
            # model continues content directly (no private reasoning segment).
            rendered += " to=user<|message|>" + messages[-1]["content"]
            return self.tokenizer.encode(rendered, add_bos=False), None, None, []
        if not sources:
            return self.encode_chat(
                messages, tools=tools, reasoning_effort=reasoning_effort, response_format=response_format
            ), None, None, []
        rendered = self.render_chat(
            messages, tools=tools, reasoning_effort=reasoning_effort, response_format=response_format
        )
        base_ids = self.tokenizer.encode(rendered, add_bos=False)
        limit = int(max_image_tokens if max_image_tokens is not None else self.options.max_image_tokens)
        return expand_image_prompt(
            base_ids,
            sources,
            self._get_vision(),
            int(self.engine_info["n_embd"]),
            max_image_tokens=limit,
        )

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

    def _spec_window(self) -> int:
        if self._dflash is None:
            return 0
        return max(1, int(getattr(self._dflash, "sliding_window", 0) or 512))

    def _spec_remember(self, features: np.ndarray, start_pos: int) -> None:
        """Maintain target feature rows for DFlash's last sliding window."""
        f = np.asarray(features, dtype=np.float32)
        flat = f.reshape(f.shape[0], -1)
        if flat.shape[0] == 0:
            return
        w = self._spec_window()
        cur = self._spec_features
        start = int(start_pos)
        if cur.shape[0] == 0 or start < self._spec_feat_start or start > self._spec_feat_end:
            cur = flat
            self._spec_feat_start = start
        elif start < self._spec_feat_end:
            cur = cur[: start - self._spec_feat_start]
            cur = np.concatenate((cur, flat), axis=0) if cur.shape[0] else flat
        elif start == self._spec_feat_end:
            cur = np.concatenate((cur, flat), axis=0)
        else:
            # A gap means the cache is stale; retain only the new tail.
            cur = flat
            self._spec_feat_start = start
        # Keep one extra row so "re-evaluate the last prompt token" prefix
        # reuse can rebuild a full W-position drafter window at end-1.
        drop = max(0, cur.shape[0] - (w + 1))
        if drop:
            cur = cur[drop:]
            self._spec_feat_start += drop
        self._spec_features = np.ascontiguousarray(cur, dtype=np.float32)
        self._spec_feat_end = start + flat.shape[0]

    def _spec_rebuild_to(self, pos: int) -> bool:
        """Rewind the DFlash context to ``pos`` using the cached target-feature window."""
        pos = int(pos)
        service = self._dflash
        if service is None:
            return False
        if pos == 0:
            service.reset()
            self._spec_features = self._spec_features[:0]
            self._spec_feat_start = 0
            self._spec_feat_end = 0
            return True
        if pos < self._spec_feat_start or pos > self._spec_feat_end:
            return False
        # When rebuilding at end-1 we may only have W+1 rows ending at end;
        # clamp to the available ring rows (up to W) instead of falling back
        # to a full prompt prefill. Loaded warm states can have exactly W rows.
        take = min(pos, self._spec_window(), pos - self._spec_feat_start)
        if take <= 0:
            return False
        base = pos - take
        if base < self._spec_feat_start:
            return False
        rows = self._spec_features[base - self._spec_feat_start: pos - self._spec_feat_start]
        if rows.shape[0] != take:
            return False
        service.reset()
        try:
            service.update_context(rows, base_pos=base)
        except Exception:
            return False
        self._spec_features = np.ascontiguousarray(rows, dtype=np.float32)
        self._spec_feat_start = base
        self._spec_feat_end = pos
        return True

    def _spec_eval_suffix(self, suffix: list[int], base_pos: int) -> np.ndarray:
        """Evaluate a suffix and append only the tail features DFlash needs."""
        w = self._spec_window()
        tail = max(1, min(len(suffix), w + 1))
        t0 = time.perf_counter()
        feats = self.session.eval_capture_tail(suffix, tail)
        elapsed = time.perf_counter() - t0
        flat = feats.reshape(feats.shape[0], -1)
        tail_start = base_pos + len(suffix) - tail
        service = self._dflash
        if service is not None:
            if len(suffix) > w or service.frontier != base_pos:
                service.reset()
                service.update_context(flat, base_pos=tail_start)
            else:
                service.update_context(flat, base_pos=base_pos)
            self._spec_remember(flat, tail_start)
        return elapsed

    def _configure_sparse_global(self, prompt_ids: list[int], enable: bool) -> None:
        """Retrieval-aware global KV mask for long incremental requests.

        Keeps the recent dense tail plus small windows around occurrences of
        rare tokens from the final query. It is an approximation; the dense
        path remains available by disabling this helper.
        """
        # Benchmark-only retrieval sparsity is opt-in. Real multi-turn serving
        # uses the full dense global KV unless explicitly requested.
        if os.environ.get("LUONNOTAR_NO_SPARSE_GLOBAL"):
            self.session.clear_sparse_global()
            return
        if os.environ.get("LUONNOTAR_SPARSE_GLOBAL", "").strip().lower() not in ("1", "true", "yes", "on"):
            self.session.clear_sparse_global()
            return
        if not enable or len(prompt_ids) < 3072:
            self.session.clear_sparse_global()
            return
        dense_tail = max(128, int(os.environ.get("LUONNOTAR_SPARSE_TAIL", "128")))
        tail_start = len(prompt_ids) - dense_tail
        query = prompt_ids[-min(256, len(prompt_ids)):]
        history = prompt_ids[:tail_start]
        counts = Counter(history)
        rare = []
        for tok in set(query):
            if tok >= 200000:  # special/template control tokens
                continue
            c = counts.get(tok, 0)
            if 0 < c <= 6:
                rare.append((c, tok))
        rare.sort()
        rare_ids = {tok for _, tok in rare[:12]}
        if not rare_ids:
            self.session.clear_sparse_global()
            return
        positions: set[int] = set()
        window = max(2, int(os.environ.get("LUONNOTAR_SPARSE_WINDOW", "4")))
        for j, tok in enumerate(history):
            if tok in rare_ids:
                lo = max(0, j - window)
                hi = min(tail_start, j + window + 1)
                positions.update(range(lo, hi))
                if len(positions) > 8192:
                    break
        if not positions:
            self.session.clear_sparse_global()
            return
        self.session.set_sparse_global(sorted(positions), tail_start)

    def _spec_canonicalize_anchor(self, anchor: int) -> None:
        """Store the final emitted token's KV and target feature for prefix reuse."""
        pos = int(self.session.n_past)
        feats = self.session.eval_capture_tail([int(anchor)], 1)
        flat = feats.reshape(1, -1)
        service = self._dflash
        if service is not None and service.frontier == pos:
            service.update_context(flat)
            self._spec_remember(flat, pos)

    def _logprob_event(self, logits: np.ndarray, token_id: int, params: SamplingParams):
        if not params.logprobs:
            return None
        raw = token_logprob_entry(logits, int(token_id), top_n=max(0, int(params.top_logprobs)))

        def row(token: int, logprob: float) -> dict[str, Any]:
            text = self.tokenizer.decode([int(token)])
            return {
                "token": text,
                "bytes": list(text.encode("utf-8")),
                "logprob": float(logprob),
                "token_id": int(token),
            }

        entry = row(raw["token_id"], raw["logprob"])
        entry["top_logprobs"] = [row(i, lp) for i, lp in raw["top"]]
        return {"type": "token_logprob", "entry": entry}

    def generate(
        self,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        *,
        stop: list[str] | None = None,
        tool_mode: bool = False,
        raw: bool = False,
        mixed_embeddings: np.ndarray | None = None,
        use_embedding: np.ndarray | None = None,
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
        if self._dflash_enabled and mixed_embeddings is None:
            yield from self._generate_spec(
                prompt_ids, params, stop=stop, tool_mode=tool_mode, raw=raw
            )
            return
        started = time.perf_counter()
        if mixed_embeddings is not None:
            # Multimodal prompt: rebuild the mixed sequence from scratch so that
            # placeholder alignment cannot be polluted by a previous text KV.
            self.session.reset()
            t_prefill = time.perf_counter()
            self.session.eval_mixed(prompt_ids, mixed_embeddings, use_embedding)
            prefill_seconds = time.perf_counter() - t_prefill
            reused = 0
        else:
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
            lp_event = self._logprob_event(logits, next_id, params)
            if lp_event is not None:
                yield lp_event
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

    def _generate_spec(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        *,
        stop: list[str] | None = None,
        tool_mode: bool = False,
        raw: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """DFlash reference speculative generation (greedy or coupled sampling).

        Every committed token is a draw/argmax from the same target verification
        logits. For temperature > 0 the coupled scheme keeps a draft while it
        equals the target's own decode draw; the first difference commits that
        target draw, so the target distribution is preserved. The reference
        NumPy drafter is slow; this path is for correctness and future porting.
        """
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if len(prompt_ids) >= self.context_size:
            raise ValueError(f"prompt needs {len(prompt_ids)} tokens and context is {self.context_size}")
        max_new = min(params.max_tokens, self.context_size - len(prompt_ids))
        started = time.perf_counter()
        service = self._get_dflash()
        cached = list(self.session.tokens())
        cached_logits = (
            self._spec_logits_cache
            if self._spec_logits_valid and self._spec_logits_prompt == list(prompt_ids)
            else None
        )
        common = 0
        limit = min(len(cached), len(prompt_ids))
        while common < limit and cached[common] == prompt_ids[common]:
            common += 1
        # Like ordinary generation, re-evaluate at least the last prompt token
        # so session.last_logits() corresponds to the new prompt end.
        if cached_logits is None and common == len(prompt_ids) and common > 0:
            common -= 1
        reuse_ok = False
        if common > 0 and service.frontier == self._spec_feat_end:
            if common == service.frontier and common == len(cached):
                reuse_ok = True
            else:
                reuse_ok = self._spec_rebuild_to(common)
        if not reuse_ok:
            common = 0
            self.session.reset()
            service.reset()
            self._spec_features = self._spec_features[:0]
            self._spec_feat_start = 0
            self._spec_feat_end = 0
            cached_logits = None
            self._spec_logits_valid = False
        elif common < len(cached):
            self.session.rewind(common)
        reused = common
        suffix = prompt_ids[common:]
        # Keep the prompt/suffix prefill dense so its target features align with
        # the dense warm context (and with the drafter's feature ring). Enable
        # the approximate sparse mask only for the generated block, after the
        # suffix prompt has been committed.
        self._configure_sparse_global(prompt_ids, False)
        prefill_seconds = self._spec_eval_suffix(suffix, common) if suffix else 0.0
        self._configure_sparse_global(
            prompt_ids,
            reuse_ok and len(prompt_ids) >= 3072 and len(suffix) <= 2048,
        )
        rng = random.Random(int(params.seed) if params.seed is not None else 0)
        parser = RawStreamParser(self.tokenizer) if raw else ChatStreamParser(self.tokenizer)
        stop_list = [s for s in (stop or []) if s]
        max_stop = max((len(s) for s in stop_list), default=0)
        stop_pending = ""
        stop_hit = False
        generated = 0
        first_token_time: float | None = None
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

        def emit_token(next_id: int, lp_event: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
            nonlocal generated
            generated += 1
            if lp_event is not None:
                yield lp_event
            for event in parser.push(int(next_id)):
                if event["type"] == "content":
                    for out in filter_content_text(event["text"]):
                        yield out
                else:
                    yield event

        if max_new > 0:
            first_logits = cached_logits if (cached_logits is not None and not suffix) else self.session.last_logits()
            anchor = int(
                sample_token(
                    first_logits,
                    temperature=params.temperature,
                    top_k=params.top_k,
                    top_p=params.top_p,
                    rng=rng,
                )
            )
            first_token_time = time.perf_counter() - started
            for event in emit_token(anchor, self._logprob_event(first_logits, anchor, params)):
                yield event
            if stop_hit or parser.finished or generated >= max_new:
                # The pending last token's KV is computed lazily if the session
                # is reused. Skipping this extra single-token forward pass saves
                # a full model+attention pass at the end of each request.
                pass
            else:
                base_k = max(1, min(15, int(self.options.dflash_draft_tokens)))
                next_k = base_k
                fixed_k = os.environ.get("LUONNOTAR_DFLASH_FIXED_K", "1").strip().lower() not in ("0", "false", "no", "off")
                while not stop_hit and not parser.finished and generated < max_new:
                    old_n = self.session.n_past
                    remaining = max_new - generated
                    k = max(1, min(int(next_k), remaining))
                    t_round = time.perf_counter()
                    drafts = service.propose(anchor, k)
                    t_draft_done = time.perf_counter()
                    block = [anchor] + list(drafts)
                    logits_all, feats_block = self.session.eval_all(block, return_features=True)
                    t_verify_done = time.perf_counter()
                    outputs: list[int] = []
                    if params.temperature <= 0:
                        for i in range(k):
                            target_token = int(np.argmax(logits_all[i]))
                            if target_token == int(drafts[i]):
                                outputs.append(target_token)
                            else:
                                outputs.append(target_token)
                                break
                        else:
                            outputs.append(int(np.argmax(logits_all[k])))
                    else:
                        for i in range(k):
                            draw = int(
                                sample_token(
                                    logits_all[i],
                                    temperature=params.temperature,
                                    top_k=params.top_k,
                                    top_p=params.top_p,
                                    rng=rng,
                                )
                            )
                            if draw == int(drafts[i]):
                                outputs.append(draw)
                            else:
                                outputs.append(draw)
                                break
                        else:
                            outputs.append(
                                int(
                                    sample_token(
                                        logits_all[k],
                                        temperature=params.temperature,
                                        top_k=params.top_k,
                                        top_p=params.top_p,
                                        rng=rng,
                                    )
                                )
                            )
                    published = 0
                    round_stop = False
                    for out_idx, token in enumerate(outputs):
                        lp_event = (self._logprob_event(logits_all[out_idx], int(token), params)
                                    if out_idx < len(logits_all) else None)
                        for event in emit_token(int(token), lp_event):
                            yield event
                        published += 1
                        if stop_hit or parser.finished or generated >= max_new:
                            round_stop = True
                            break
                    if published > 0:
                        new_n = old_n + published
                        if new_n < self.session.n_past:
                            self.session.rewind(new_n)
                        # Committed inputs are anchor + the first published-1 outputs;
                        # the last published output becomes the next pending anchor.
                        service.update_context(feats_block[:published])
                        self._spec_remember(np.asarray(feats_block[:published]), old_n)
                        anchor = int(outputs[published - 1])
                    decode_elapsed += time.perf_counter() - t_round
                    if not round_stop:
                        accepted = len(outputs) - 1
                        if fixed_k:
                            next_k = base_k
                        elif accepted == k:
                            next_k = min(15, k + 4)
                        elif accepted * 2 < k:
                            next_k = base_k
                    if os.environ.get("LUONNOTAR_DSPEC_DEBUG"):
                        print(
                            f"[dspec] k={k} draft={t_draft_done-t_round:.3f}s "
                            f"verify={t_verify_done-t_draft_done:.3f}s "
                            f"accepted={len(outputs)-1} published={published}",
                            file=sys.stderr, flush=True,
                        )
                    if round_stop:
                        break
                    if published == 0:
                        break
        else:
            # A max_tokens=0 prefill leaves logits at the prompt end; remember
            # them so an immediately repeated request needs no suffix forward.
            self._spec_logits_prompt = list(prompt_ids)
            self._spec_logits_cache = np.asarray(self.session.last_logits(), dtype=np.float32).copy()
            self._spec_logits_valid = True
        if max_new > 0:
            self._spec_logits_valid = False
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
            elif event["type"] == "token_logprob":
                result.logprobs.append(event["entry"])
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
