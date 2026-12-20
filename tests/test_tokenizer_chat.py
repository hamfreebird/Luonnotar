from __future__ import annotations

import hashlib
from pathlib import Path
import random

import pytest

from luonnotar.chat import ChatTemplate, ChatTemplateError
from luonnotar.tokenizer import IncrementalDetokenizer, MuseTokenizer


@pytest.fixture(scope="module")
def tokenizer(gguf_path: Path) -> MuseTokenizer:
    return MuseTokenizer.from_gguf(gguf_path)


def test_config(tokenizer: MuseTokenizer) -> None:
    c = tokenizer.config
    assert c.vocab_size == 202048
    assert c.base_vocab_size == 200000
    assert c.bos_id == 200000 and c.eos_id == 200001
    assert c.eot_id == 200008 and c.eom_id == 200007
    assert tokenizer.token_text(200000) == "<|begin_of_text|>"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello world!", [200000, 19873, 3817, 13]),
        ("Café naïve résumé", [200000, 47, 1959, 397, 1181, 164301, 143987]),
        (
            "你好，世界！Muse Glimmer 1.5",
            [200000, 5098, 4219, 586, 14287, 7346, 57, 965, 5342, 36886, 220, 29, 26, 33],
        ),
        ("I'm we're they've it'll don't", [200000, 23752, 21594, 87152, 107478, 5863]),
        ("camelCaseXMLHttpRequest", [200000, 199440, 7508, 17004, 7063, 2843]),
        (
            "  multiple   spaces\n\nnext\tline",
            [200000, 220, 6146, 256, 15174, 368, 4011, 58098],
        ),
        ("<|begin_of_text|>Hello<|eot|>", [200000, 200000, 19873, 200008]),
    ],
)
def test_encode_golden(tokenizer: MuseTokenizer, text: str, expected: list[int]) -> None:
    assert tokenizer.encode(text, add_bos=True) == expected
    assert tokenizer.encode(text, add_bos=False) == expected[1:]
    if "<|" not in text:
        assert tokenizer.decode(expected[1:], skip_special_tokens=True) == text


def test_decode_specials(tokenizer: MuseTokenizer) -> None:
    ids = [200000, 19873, 3817, 13, 200008]
    assert tokenizer.decode(ids) == "<|begin_of_text|>Hello world!<|eot|>"
    assert tokenizer.decode(ids, skip_special_tokens=True) == "Hello world!"


def test_incremental_detokenizer(tokenizer: MuseTokenizer) -> None:
    ids = tokenizer.encode("你好，世界！😀 Hello", add_bos=False)
    inc = IncrementalDetokenizer(tokenizer)
    pieces = [inc.push(i) for i in ids]
    pieces.append(inc.finish())
    assert "".join(pieces) == "你好，世界！😀 Hello"
    # A multibyte character can be completed only after all of its bytes arrived.
    assert all("\ufffd" not in piece for piece in pieces)


def test_official_tokenizer_comparator(tokenizer: MuseTokenizer, official_tokenizer_path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    if not hasattr(tokenizers.Tokenizer, "encode"):
        pytest.skip("installed tokenizers version has no legacy encode() API")
    off = tokenizers.Tokenizer.from_file(str(official_tokenizer_path))
    samples = [
        "Hello world!",
        "Café naïve résumé",
        "你好，世界！Muse Glimmer 1.5",
        "def foo_bar(x):\n    return x*2 + 1\n",
        "I'm we're they've it'll don't",
        "camelCaseXMLHttpRequest",
        "😀🚀👨‍👩‍👧‍👦",
        "  multiple   spaces\n\nnext\tline",
        "<|begin_of_text|>Hello<|eot|>",
        "<|reserved_special_token_999|> abc",
        "日本語のテストです。1234567890",
        "foo\r\nbar\r\nbaz",
    ]
    for s in samples:
        assert tokenizer.encode(s, add_bos=True) == off.encode(s).ids
        assert tokenizer.encode(s, add_bos=False) == off.encode(s, add_special_tokens=False).ids
        assert tokenizer.decode(tokenizer.encode(s)) == off.decode(off.encode(s).ids)


def test_official_chat_template_golden(tokenizer: MuseTokenizer) -> None:
    tpl = ChatTemplate(tokenizer.config.chat_template)
    msgs = [{"role": "user", "content": "Reply with exactly: OK"}]
    out = tpl.render(
        msgs,
        bos_token=tokenizer.bos_token,
        add_generation_prompt=True,
        reasoning_effort="high",
        current_date="2026-12-21",
    )
    assert len(out) == 784
    assert hashlib.sha256(out.encode()).hexdigest() == (
        "f438f3f358377c41f603f6891322880fb516a61e97274bc2d26fc9376f0d8044"
    )
    assert out.endswith("<|start|>user<|message|>Reply with exactly: OK<|eot|><|start|>assistant")
    assert "Reasoning strength: 256." in out
    ids = tokenizer.encode(out, add_bos=False)
    assert len(ids) == 157
    assert ids[:4] == [200000, 200022, 15651, 200023]
    assert ids[-4:] == [18223, 200008, 200022, 140680]  # ' OK', <|eot|>, <|start|>, 'assistant'


def test_multiturn_and_reasoning_render(tokenizer: MuseTokenizer) -> None:
    tpl = ChatTemplate(tokenizer.config.chat_template)
    msgs = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "think"},
        {"role": "user", "content": "Again"},
    ]
    out = tpl.render(
        msgs, bos_token=tokenizer.bos_token, add_generation_prompt=True,
        reasoning_effort="low", current_date="2026-12-21",
    )
    assert len(out) == 913
    assert "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>" in out
    assert "Reasoning strength: 8." in out
    assert out.endswith("<|eot|><|start|>assistant")


def test_tool_call_and_tool_result_render(tokenizer: MuseTokenizer) -> None:
    tpl = ChatTemplate(tokenizer.config.chat_template)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    msgs = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20C"},
    ]
    out = tpl.render(
        msgs, bos_token=tokenizer.bos_token, tools=tools,
        add_generation_prompt=True, reasoning_effort="xhigh", current_date="2026-12-21",
    )
    assert "get_weather" in out and "Get weather for a city" in out
    assert '<atem:invoke name="get_weather">' in out
    assert '<atem:parameter name="city">Paris</atem:parameter>' in out
    assert '<|start|>tool get_weather<|message|><tool_output name="get_weather">\nSunny, 20C\n</tool_output><|eot|>' in out
    assert out.endswith("<|start|>assistant")


def test_template_raises_on_string_arguments(tokenizer: MuseTokenizer) -> None:
    tpl = ChatTemplate(tokenizer.config.chat_template)
    # normalize_messages_for_template JSON-decodes OpenAI arguments strings.
    msgs = [{
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "x", "type": "function", "function": {"name": "f", "arguments": "not-json"}}],
    }]
    with pytest.raises(ChatTemplateError):
        tpl.render(msgs, bos_token=tokenizer.bos_token)
