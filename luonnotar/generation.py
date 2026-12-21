"""Incremental parser for Muse Glimmer's ``<|start|>assistant to=...`` channel format."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .tokenizer import IncrementalDetokenizer, MuseTokenizer


_INVOKE_RE = re.compile(r"<atem:invoke\b[^>]*?\bname=\"([^\"]+)\"[^>]*?>(.*?)</atem:invoke>", re.S)
_PARAM_RE = re.compile(r"<atem:parameter\b[^>]*?\bname=\"([^\"]+)\"[^>]*?>(.*?)</atem:parameter>", re.S)
_RECIPIENT_RE = re.compile(r"(?:^|\s)to=([^\s<]+)")


def _parse_argument_value(text: str) -> Any:
    # Official response_template: value_parser json, allow_non_json=true, strip=false.
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def parse_atem_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse the template's atem function-call block into OpenAI-style calls."""

    calls: list[dict[str, Any]] = []
    for invoke in _INVOKE_RE.finditer(text):
        name = html.unescape(invoke.group(1))
        body = invoke.group(2)
        args: dict[str, Any] = {}
        for param in _PARAM_RE.finditer(body):
            key = html.unescape(param.group(1))
            args[key] = _parse_argument_value(param.group(2))
        calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))})
    return calls


@dataclass
class GenerationResult:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reused_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    time_to_first_token: float | None = None
    logprobs: list[dict[str, Any]] = field(default_factory=list)

    def assistant_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning_content:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg

    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class ChatStreamParser:
    """Token-by-token parser for the native assistant channel framing.

    The prompt ends with ``<|start|>assistant``. The model then writes
    `` to=<recipient><|message|>...<|eom|>`` and may continue another
    ``<|start|>assistant ...`` segment until ``<|eot|>`` / EOS.

    Event dictionaries:
      {"type":"reasoning","text":str,"recipient":"self"}
      {"type":"content","text":str,"recipient":"user"|"commentary"}
      {"type":"tool_call","index":int,"id":str,"name":str,"arguments":str}
    """

    def __init__(self, tokenizer: MuseTokenizer) -> None:
        self.tokenizer = tokenizer
        t = tokenizer.config
        self._start_id = 200022 if t.vocab_size == 202048 else None
        self._message_id = 200023 if t.vocab_size == 202048 else None
        self._eom_id = t.eom_id
        self._eot_id = t.eot_id
        self._eos_id = t.eos_id
        self.state = "header"  # header -> content -> header ... ; finished
        self.header_text = ""
        self.recipient = "user"
        self.finished = False
        self.segment_text = ""
        self._detok = IncrementalDetokenizer(tokenizer, skip_special_tokens=True)
        self.tool_calls: list[dict[str, Any]] = []
        self._next_tool_index = 0
        self._sequence_tool_counter = 0

    def _decode_header_piece(self, token_id: int) -> str:
        return self.tokenizer.token_bytes(token_id).decode("utf-8", errors="replace")

    def _finalize_segment(self, terminal: int | None) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        tail = self._detok.finish()
        if tail:
            if self.recipient not in ("self", "user", "commentary"):
                self.segment_text += tail
            else:
                events.extend(self._content_events(tail))
        if self.recipient not in ("self", "user", "commentary"):
            parsed = parse_atem_tool_calls(self.segment_text)
            if parsed:
                for call in parsed:
                    idx = self._next_tool_index
                    self._next_tool_index += 1
                    call_id = f"call_{self._sequence_tool_counter}_{idx}"
                    self._sequence_tool_counter += 1
                    record = {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    self.tool_calls.append(record)
                    events.append(
                        {
                            "type": "tool_call",
                            "index": idx,
                            "id": call_id,
                            "name": call["name"],
                            "arguments": call["arguments"],
                        }
                    )
            elif self.segment_text.strip():
                # A malformed tool block is not silently dropped: expose it as content.
                events.append(
                    {"type": "content", "text": self.segment_text, "recipient": "commentary"}
                )
        self.segment_text = ""
        if terminal in (self._eot_id, self._eos_id):
            self.finished = True
            self.state = "finished"
        else:
            self.state = "header"
            self.header_text = ""
        return events

    def _content_events(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        if self.recipient == "self":
            return [{"type": "reasoning", "text": text, "recipient": "self"}]
        if self.recipient in ("user", "commentary"):
            return [{"type": "content", "text": text, "recipient": self.recipient}]
        return []

    def push(self, token_id: int) -> list[dict[str, Any]]:
        if self.finished:
            return []
        tok = self.tokenizer
        if self.state == "header":
            if token_id == self._message_id:
                match = _RECIPIENT_RE.search(self.header_text)
                self.recipient = match.group(1).rstrip(". ") if match else "user"
                self.header_text = ""
                self.state = "content"
                self.segment_text = ""
                self._detok = IncrementalDetokenizer(tok, skip_special_tokens=True)
                return []
            if token_id in (self._eom_id, self._eot_id, self._eos_id):
                self.finished = True
                self.state = "finished"
                return []
            if token_id in (self._start_id,):
                self.header_text = ""
                return []
            if tok.is_special(token_id):
                return []
            self.header_text += self._decode_header_piece(token_id)
            return []

        # content state
        if token_id in (self._eom_id, self._eot_id, self._eos_id):
            return self._finalize_segment(token_id)
        if tok.is_special(token_id):
            return []
        piece = self._detok.push(token_id)
        if not piece:
            return []
        if self.recipient not in ("self", "user", "commentary"):
            self.segment_text += piece
            return []
        self.segment_text += piece
        return self._content_events(piece)

    def finish(self) -> list[dict[str, Any]]:
        """Flush an unfinished stream (for example when max_tokens cut a segment)."""

        if self.finished:
            return []
        events: list[dict[str, Any]] = []
        if self.state == "content":
            tail = self._detok.finish()
            if tail:
                if self.recipient in ("self", "user", "commentary"):
                    events.extend(self._content_events(tail))
                    self.segment_text += tail
                else:
                    self.segment_text += tail
            if self.recipient not in ("self", "user", "commentary"):
                parsed = parse_atem_tool_calls(self.segment_text)
                for call in parsed:
                    idx = self._next_tool_index
                    self._next_tool_index += 1
                    call_id = f"call_{self._sequence_tool_counter}_{idx}"
                    self._sequence_tool_counter += 1
                    record = {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    self.tool_calls.append(record)
                    events.append({"type": "tool_call", "index": idx, "id": call_id,
                                   "name": call["name"], "arguments": call["arguments"]})
                if not parsed and self.segment_text.strip():
                    events.append({"type": "content", "text": self.segment_text, "recipient": "commentary"})
        self.state = "finished"
        self.finished = True
        return events


class RawStreamParser:
    """Plain completion mode: all ordinary tokens are visible content."""

    def __init__(self, tokenizer: MuseTokenizer) -> None:
        self.tokenizer = tokenizer
        self._detok = IncrementalDetokenizer(tokenizer, skip_special_tokens=True)
        self.finished = False
        self.tool_calls: list[dict[str, Any]] = []
        self._stop_ids = {tokenizer.eos_id, tokenizer.config.eot_id, tokenizer.config.eom_id}

    def push(self, token_id: int) -> list[dict[str, Any]]:
        if self.finished:
            return []
        if token_id in self._stop_ids:
            if token_id != self.tokenizer.config.eom_id:
                self.finished = True
            return []
        if self.tokenizer.is_special(token_id):
            return []
        text = self._detok.push(token_id)
        return [{"type": "content", "text": text, "recipient": "raw"}] if text else []

    def finish(self) -> list[dict[str, Any]]:
        self.finished = True
        text = self._detok.finish()
        return [{"type": "content", "text": text, "recipient": "raw"}] if text else []
