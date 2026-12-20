from __future__ import annotations

from pathlib import Path

import pytest

from luonnotar.generation import (
    ChatStreamParser,
    RawStreamParser,
    parse_atem_tool_calls,
)
from luonnotar.tokenizer import MuseTokenizer


@pytest.fixture(scope="module")
def tokenizer(gguf_path: Path) -> MuseTokenizer:
    return MuseTokenizer.from_gguf(gguf_path)


def _drive(parser: ChatStreamParser, tokenizer: MuseTokenizer, text: str) -> list[dict]:
    events: list[dict] = []
    for token_id in tokenizer.encode(text, add_bos=False):
        events.extend(parser.push(token_id))
    events.extend(parser.finish())
    return events


def test_chat_stream_reasoning_then_user(tokenizer: MuseTokenizer) -> None:
    parser = ChatStreamParser(tokenizer)
    raw = " to=self<|message|>We need output exactly OK.<|eom|><|start|>assistant to=user<|message|>OK<|eot|>"
    events = _drive(parser, tokenizer, raw)
    assert parser.finished is True
    assert parser.recipient == "user"
    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    content = "".join(e["text"] for e in events if e["type"] == "content")
    assert reasoning == "We need output exactly OK."
    assert content == "OK"
    assert all("to=" not in e.get("text", "") for e in events)


def test_chat_stream_tool_call(tokenizer: MuseTokenizer) -> None:
    parser = ChatStreamParser(tokenizer)
    block = (
        " to=get_weather<|message|>"
        '<atem:function_calls>\n'
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        '<atem:parameter name="opts">{"unit": "c"}</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls>'
        "<|eot|>"
    )
    events = _drive(parser, tokenizer, block)
    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert len(tool_events) == 1
    te = tool_events[0]
    assert te["name"] == "get_weather"
    assert te["index"] == 0
    assert te["arguments"] == '{"city":"Paris","days":3,"opts":{"unit":"c"}}'
    assert not [e for e in events if e["type"] == "content"]
    assert parser.tool_calls[0]["function"]["name"] == "get_weather"


def test_parse_atem_multiple_invocations() -> None:
    text = (
        '<atem:function_calls>\n'
        '<atem:invoke name="a"><atem:parameter name="x">true</atem:parameter></atem:invoke>\n'
        '<atem:invoke name="b"><atem:parameter name="y">not-json</atem:parameter></atem:invoke>\n'
        "</atem:function_calls>"
    )
    calls = parse_atem_tool_calls(text)
    assert [c["name"] for c in calls] == ["a", "b"]
    assert calls[0]["arguments"] == '{"x":true}'
    assert calls[1]["arguments"] == '{"y":"not-json"}'


def test_raw_stream(tokenizer: MuseTokenizer) -> None:
    parser = RawStreamParser(tokenizer)
    events = []
    ids = tokenizer.encode(" Paris. The capital", add_bos=False) + [tokenizer.eos_id]
    for token_id in ids:
        events.extend(parser.push(token_id))
    events.extend(parser.finish())
    assert parser.finished
    text = "".join(e["text"] for e in events)
    assert text == " Paris. The capital"


def test_incomplete_tool_call_is_flushed_as_tool_call(tokenizer: MuseTokenizer) -> None:
    parser = ChatStreamParser(tokenizer)
    # No closing <atem:function_calls>; parse_atem only needs the invoke block.
    block = (
        " to=ping<|message|>"
        '<atem:invoke name="ping"><atem:parameter name="x">1</atem:parameter></atem:invoke>'
    )
    events = _drive(parser, tokenizer, block)
    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "ping"
    assert tool_events[0]["arguments"] == '{"x":1}'
