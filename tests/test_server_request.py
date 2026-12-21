"""Lightweight tests for OpenAI request normalization (no model required)."""

import pytest

from luonnotar.server import RequestError, prepare_chat_request


class FakeRuntime:
    context_size = 131072

    def __init__(self):
        self.calls = []

    def prepare_chat_input(self, messages, *, tools=None, reasoning_effort="xhigh",
                           response_format=None, max_image_tokens=None,
                           continue_final_message=False):
        self.calls.append({
            "messages": messages, "tools": tools, "reasoning_effort": reasoning_effort,
            "response_format": response_format, "continue_final_message": continue_final_message,
        })
        return [1, 2, 3], None, None, []


def test_basic_sampling_and_include_usage():
    rt = FakeRuntime()
    req = prepare_chat_request(rt, {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 12, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True, "top_logprobs": 4,
    })
    assert req["prompt_ids"] == [1, 2, 3]
    assert req["params"].max_tokens == 12 and req["params"].logprobs
    assert req["params"].top_logprobs == 4
    assert req["include_usage"] is True


def test_top_logprobs_requires_logprobs():
    rt = FakeRuntime()
    with pytest.raises(RequestError, match="top_logprobs requires"):
        prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 2})


def test_tool_choice_supported_and_rejected():
    rt = FakeRuntime()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    req = prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "tools": tools})
    assert req["tools"] == tools
    req = prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": "none"})
    assert req["tools"] is None
    with pytest.raises(RequestError, match="not supported"):
        prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "tool_choice": "required"})


def test_response_format_validation_request():
    rt = FakeRuntime()
    rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    req = prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "response_format": rf})
    assert req["response_format"] == rf
    with pytest.raises(RequestError, match="json_schema"):
        prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}],
                                  "response_format": {"type": "json_schema"}})


def test_continue_final_message_constraints():
    rt = FakeRuntime()
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "I say "}]
    req = prepare_chat_request(rt, {"messages": msgs, "continue_final_message": True})
    assert req["continue_final_message"] and req["raw_parser"]
    assert rt.calls[-1]["continue_final_message"] is True
    with pytest.raises(RequestError, match="last message"):
        prepare_chat_request(rt, {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": True})
    with pytest.raises(RequestError, match="cannot be combined with tools"):
        prepare_chat_request(rt, {"messages": msgs, "continue_final_message": True,
                                  "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]})
    with pytest.raises(RequestError, match="cannot be combined with JSON"):
        prepare_chat_request(rt, {"messages": msgs, "continue_final_message": True,
                                  "response_format": {"type": "json_object"}})
