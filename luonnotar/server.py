"""Minimal OpenAI-compatible local HTTP server for Luonnotar."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .chat import ChatTemplateError
from .core import CoreError
from .response_format import (
    response_format_error_feedback,
    validate_response_format,
)
from .runtime import LuonnotarRuntime
from .sampling import SamplingParams


class RequestError(ValueError):
    pass


DIRECT_ANSWER_HINT = (
    "你是本服务运行的 Muse Glimmer 本地 AI 助手，不是 ChatGPT 或 OpenAI 的产品。"
    "请直接回答用户，不要进行冗长的内部推理或在推理中反复斟酌。"
)


def _log(message: str) -> None:
    print(f"[luonnotar][{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _content_logging_enabled() -> bool:
    return os.environ.get("LUONNOTAR_LOG_CONTENT", "").strip().lower() in ("1", "true", "yes", "on")


def _normalize_content_for_chat(content: Any) -> Any:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        parts: list[dict[str, Any]] = []
        has_media = False
        for part in content:
            if not isinstance(part, dict):
                raise RequestError("message content list entries must be objects")
            ptype = part.get("type", "")
            if ptype in ("text", "input_text", "output_text"):
                text = str(part.get("text", ""))
                texts.append(text)
                parts.append({"type": "text", "text": text})
            elif ptype in ("image", "input_image", "image_url"):
                has_media = True
                parts.append(dict(part))
            elif ptype in ("video", "input_video", "video_url"):
                raise RequestError("video input is not supported in this build; static images only")
            else:
                raise RequestError(f"unsupported content part type: {ptype!r}")
        return parts if has_media else "".join(texts)
    raise RequestError("message content must be a string, list, or null")


def prepare_chat_request(runtime: LuonnotarRuntime, body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty array")
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise RequestError("each message must be an object")
        role = msg.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise RequestError(f"unsupported message role: {role!r}")
        m = dict(msg)
        if "content" in m:
            m["content"] = _normalize_content_for_chat(m.get("content"))
        if role == "assistant" and not m.get("content") and not m.get("tool_calls") and not m.get("reasoning_content"):
            m["content"] = ""
        normalized.append(m)

    # Real-chat default: avoid the model spending most of its budget in hidden
    # deliberation. This is a prompt-level hint (reasoning_effort remains a
    # client-controlled API field); explicit system/developer messages win.
    if (not any(m.get("role") in ("system", "developer") for m in normalized)
            and os.environ.get("LUONNOTAR_NO_DIRECT_HINT", "").strip().lower()
            not in ("1", "true", "yes", "on")):
        normalized.insert(0, {"role": "system", "content": DIRECT_ANSWER_HINT})

    continue_final_message = bool(body.get("continue_final_message", False))
    if continue_final_message and (not normalized or normalized[-1].get("role") != "assistant"):
        raise RequestError("continue_final_message requires the last message to have role assistant")

    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise RequestError("tools must be an array")
    tool_choice = body.get("tool_choice")
    if tool_choice not in (None, "auto", "none"):
        raise RequestError(
            f"tool_choice={tool_choice!r} is not supported by this local service; "
            "use 'auto' or 'none' (forced tool selection is not implemented)"
        )
    if tool_choice == "none":
        tools = None
    n_choices = int(body.get("n", 1) or 1)
    if n_choices != 1:
        raise RequestError("n > 1 is not supported by this local service")
    response_format = body.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict):
            raise RequestError("response_format must be an object")
        rf_type = response_format.get("type", "text")
        if rf_type not in ("text", "json_object", "json_schema"):
            raise RequestError("response_format.type must be text, json_object, or json_schema")
        if rf_type == "json_schema" and not isinstance(response_format.get("json_schema"), dict):
            raise RequestError("json_schema response_format requires a json_schema object")
    if continue_final_message and tools is not None:
        raise RequestError("continue_final_message cannot be combined with tools in this build")
    if continue_final_message and response_format is not None and response_format.get("type") not in (None, "text"):
        raise RequestError("continue_final_message cannot be combined with JSON response_format in this build")

    # Real-chat default: open the assistant's visible user-recipient channel
    # directly. This avoids spending decode tokens in the private reasoning
    # segment while preserving the standard chat history. Opt out with
    # LUONNOTAR_NO_DIRECT_CHANNEL=1 (or explicit continue_final_message/tools/
    # JSON/image requests, which keep their normal semantics).
    direct_channel = False
    if (not continue_final_message and not tools
            and (response_format is None or response_format.get("type") in (None, "text"))
            and normalized and normalized[-1].get("role") == "user"
            and all(isinstance(m.get("content", ""), str) for m in normalized)
            and os.environ.get("LUONNOTAR_NO_DIRECT_CHANNEL", "").strip().lower()
            not in ("1", "true", "yes", "on")):
        normalized.append({"role": "assistant", "content": ""})
        continue_final_message = True
        direct_channel = True

    reasoning_effort = str(body.get("reasoning_effort", "low"))
    if reasoning_effort not in ("low", "medium", "high", "xhigh"):
        raise RequestError("reasoning_effort must be low, medium, high, or xhigh")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 2048))
    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError) as exc:
        raise RequestError("max_tokens must be an integer") from exc
    if max_tokens < 0:
        raise RequestError("max_tokens must be non-negative")
    temperature = float(body.get("temperature", 1.0))
    top_p = float(body.get("top_p", 0.95))
    top_k = int(body.get("top_k", 64))
    seed = int(body.get("seed", 0) or 0)
    if not (0.0 <= top_p <= 1.0):
        raise RequestError("top_p must be in [0, 1]")
    logprobs = bool(body.get("logprobs", False))
    try:
        top_logprobs = int(body.get("top_logprobs", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise RequestError("top_logprobs must be an integer") from exc
    if top_logprobs < 0 or top_logprobs > 20:
        raise RequestError("top_logprobs must be between 0 and 20")
    if top_logprobs > 0 and not logprobs:
        raise RequestError("top_logprobs requires logprobs=true")
    stop = body.get("stop")
    if isinstance(stop, str):
        stop_list = [stop]
    elif isinstance(stop, list):
        stop_list = [str(s) for s in stop]
    elif stop is None:
        stop_list = []
    else:
        raise RequestError("stop must be a string or array of strings")

    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
    )
    render_kwargs = {
        "tools": tools,
        "reasoning_effort": reasoning_effort,
        "response_format": response_format,
        "continue_final_message": continue_final_message,
    }
    prompt_ids, mixed_embeddings, use_embedding, image_layouts = runtime.prepare_chat_input(
        normalized, **render_kwargs
    )
    if len(prompt_ids) >= runtime.context_size:
        raise RequestError(
            f"prompt has {len(prompt_ids)} tokens but context size is {runtime.context_size}"
        )
    return {
        "prompt_ids": prompt_ids,
        "mixed_embeddings": mixed_embeddings,
        "use_embedding": use_embedding,
        "image_layouts": image_layouts,
        "params": params,
        "stop": stop_list,
        "stream": bool(body.get("stream", False)),
        "include_usage": bool((body.get("stream_options") or {}).get("include_usage", False))
        if isinstance(body.get("stream_options"), dict) else False,
        "tools_requested": tools is not None,
        "messages": normalized,
        "tools": tools,
        "reasoning_effort": reasoning_effort,
        "response_format": response_format,
        "logprobs_requested": logprobs,
        "top_logprobs": top_logprobs,
        "continue_final_message": continue_final_message,
        "direct_channel": direct_channel,
        "raw_parser": continue_final_message,
    }


def _format_logprobs(result: Any) -> dict[str, Any] | None:
    if not getattr(result, "logprobs", None):
        return None
    content = []
    for e in result.logprobs:
        content.append({
            "token": e["token"],
            "bytes": e["bytes"],
            "logprob": e["logprob"],
            "top_logprobs": [
                {"token": t["token"], "bytes": t["bytes"], "logprob": t["logprob"]}
                for t in e.get("top_logprobs", [])
            ],
        })
    return {"content": content}


def _generate_checked(state: "ServerState", request: dict[str, Any]) -> Any:
    """Run generation, enforcing response_format via validation + retry."""
    rf = request.get("response_format")
    text_only = rf is not None and rf.get("type") not in (None, "text")
    prompt_ids = request["prompt_ids"]
    prompt_tokens_total = 0
    completion_tokens_total = 0
    attempts = 0
    while True:
        gen_kwargs: dict[str, Any] = {}
        if request.get("mixed_embeddings") is not None:
            gen_kwargs = {
                "mixed_embeddings": request["mixed_embeddings"],
                "use_embedding": request["use_embedding"],
            }
        events = state.runtime.generate(
            prompt_ids, request["params"], stop=request["stop"],
            raw=bool(request.get("raw_parser", False)), **gen_kwargs
        )
        result = state.runtime.collect_result(events)
        prompt_tokens_total += result.prompt_tokens
        completion_tokens_total += result.completion_tokens
        if not text_only:
            return result
        ok, normalized, error = validate_response_format(result.content, rf)
        if ok:
            result.content = normalized
            return result
        # Retry at most twice with explicit corrective feedback.
        if request.get("mixed_embeddings") is not None:
            raise RequestError(f"response_format validation failed for image request: {error}")
        if attempts >= 2:
            raise RequestError(f"response_format validation failed: {error}")
        attempts += 1
        retry_messages = [dict(m) for m in request["messages"]]
        retry_messages.append({"role": "assistant", "content": result.content})
        retry_messages.append({
            "role": "user",
            "content": response_format_error_feedback(rf, error),
        })
        prompt_ids, _, _, _ = state.runtime.prepare_chat_input(
            retry_messages,
            tools=request.get("tools"),
            reasoning_effort=request["reasoning_effort"],
            response_format=rf,
        )
        if len(prompt_ids) >= state.runtime.context_size:
            raise RequestError("prompt exceeds context after response_format retry")


class ServerState:
    def __init__(self, runtime: LuonnotarRuntime, model_id: str = "muse-glimmer-1.5:latest"):
        self.runtime = runtime
        self.model_id = model_id
        self.lock = threading.Lock()
        self.created = int(time.time())


def _sse_payload(obj: Any) -> bytes:
    return ("data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n").encode("utf-8")


def make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep stdout/stderr clean for library-style use; errors are logged by the caller.
            return

        def _send_json(self, code: int, obj: Any) -> None:
            payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            _log(f"http {self.command} {self.path} status={code} response_bytes={len(payload)}")
            self.close_connection = True

        def _send_error(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
            _log(f"error status={code} type={err_type} message={message}")
            self._send_json(code, {"error": {"message": message, "type": err_type, "code": code}})

        def _log_chat(self, status: int, *, result: Any = None, usage: dict[str, Any] | None = None,
                      timings: dict[str, Any] | None = None, finish_reason: str | None = None,
                      error: str | None = None, content_parts: list[str] | None = None) -> None:
            prompt_tokens = completion_tokens = reused_tokens = 0
            prefill = decode = 0.0
            ttft = None
            if result is not None:
                prompt_tokens = int(result.prompt_tokens)
                completion_tokens = int(result.completion_tokens)
                reused_tokens = int(result.reused_tokens)
                prefill = float(result.prefill_seconds)
                decode = float(result.decode_seconds)
                ttft = result.time_to_first_token
                finish_reason = finish_reason or result.finish_reason
                if _content_logging_enabled():
                    _log("response content=" + json.dumps({
                        "content": result.content, "reasoning_content": result.reasoning_content,
                        "tool_calls": result.tool_calls,
                    }, ensure_ascii=False))
            elif usage is not None:
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                if timings:
                    prefill = float(timings.get("prefill_seconds", 0.0))
                    decode = float(timings.get("decode_seconds", 0.0))
                    reused_tokens = int(timings.get("reused_tokens", 0))
                    ttft = timings.get("time_to_first_token")
            elapsed = time.perf_counter() - getattr(self, "_request_started", time.perf_counter())
            e2e = (completion_tokens / elapsed) if elapsed > 0 and completion_tokens else 0.0
            _log(
                f"chat status={status} elapsed_s={elapsed:.3f} prompt_tokens={prompt_tokens} "
                f"completion_tokens={completion_tokens} reused_tokens={reused_tokens} "
                f"prefill_s={prefill:.4f} decode_s={decode:.4f} "
                f"ttft_s={ttft if ttft is not None else 'n/a'} e2e_tok_s={e2e:.3f} "
                f"finish={finish_reason or 'n/a'}"
                + (f" error={error}" if error else "")
            )
            if content_parts and _content_logging_enabled():
                _log("response stream content=" + json.dumps("".join(content_parts), ensure_ascii=False))

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "content-type, authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": state.model_id,
                    "context": state.runtime.context_size,
                    "engine": state.runtime.engine_info,
                })
                return
            if path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{
                    "id": state.model_id,
                    "object": "model",
                    "created": state.created,
                    "owned_by": "luonnotar",
                }]})
                return
            model_prefix = "/v1/models/"
            if path.startswith(model_prefix):
                requested = path[len(model_prefix):]
                if requested == state.model_id:
                    self._send_json(200, {
                        "id": state.model_id, "object": "model", "created": state.created,
                        "owned_by": "luonnotar",
                    })
                else:
                    self._send_error(404, f"unknown model: {requested}", "not_found")
                return
            self._send_error(404, f"unknown path: {path}", "not_found")

        def do_POST(self) -> None:  # noqa: N802
            self._request_started = time.perf_counter()
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_error(404, f"unknown path: {path}", "not_found")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024 * 1024:
                    raise RequestError("missing or oversized JSON request body")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise RequestError("request body must be a JSON object")
                if _content_logging_enabled():
                    _log("request content=" + json.dumps(body, ensure_ascii=False))
                request = prepare_chat_request(state.runtime, body)
            except (RequestError, ChatTemplateError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                self._log_chat(400, error=str(exc))
                self._send_error(400, str(exc))
                return
            except Exception as exc:
                self._log_chat(500, error=str(exc))
                self._send_error(500, f"internal error: {exc}", "server_error")
                return

            if request["stream"]:
                self._stream_chat(request)
            else:
                self._nonstream_chat(request)

        def _nonstream_chat(self, request: dict[str, Any]) -> None:
            completion_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            try:
                with state.lock:
                    result = _generate_checked(state, request)
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": result.content if result.content else None,
                }
                if result.reasoning_content:
                    msg["reasoning_content"] = result.reasoning_content
                    msg["reasoning"] = result.reasoning_content
                if result.tool_calls:
                    msg["tool_calls"] = result.tool_calls
                choice: dict[str, Any] = {
                    "index": 0,
                    "message": msg,
                    "finish_reason": result.finish_reason,
                }
                lp = _format_logprobs(result)
                if lp is not None:
                    choice["logprobs"] = lp
                self._send_json(200, {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": state.model_id,
                    "choices": [choice],
                    "usage": result.usage(),
                    "timings": {
                        "prefill_seconds": result.prefill_seconds,
                        "decode_seconds": result.decode_seconds,
                        "time_to_first_token": result.time_to_first_token,
                        "reused_tokens": result.reused_tokens,
                    },
                })
                self._log_chat(200, result=result)
            except (RequestError, ValueError, ChatTemplateError, CoreError) as exc:
                self._log_chat(400, error=str(exc))
                self._send_error(400, str(exc))
            except Exception as exc:
                self._log_chat(500, error=str(exc))
                self._send_error(500, f"generation failed: {exc}", "server_error")

        def _stream_chat(self, request: dict[str, Any]) -> None:
            completion_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

            def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": state.model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }

            usage = None
            timings = None
            finish_reason = None
            content_parts: list[str] = []
            pending_lp: list[dict[str, Any]] = []
            finished = False
            try:
                self.wfile.write(_sse_payload(chunk({"role": "assistant", "content": ""})))
                self.wfile.flush()
                rf = request.get("response_format")
                if rf is not None and rf.get("type") not in (None, "text"):
                    with state.lock:
                        result = _generate_checked(state, request)
                    if result.reasoning_content:
                        self.wfile.write(_sse_payload(chunk({"reasoning_content": result.reasoning_content})))
                    if result.content:
                        delta: dict[str, Any] = {"content": result.content}
                        lp = _format_logprobs(result)
                        if lp is not None:
                            delta["logprobs"] = lp
                        self.wfile.write(_sse_payload(chunk(delta)))
                    for tc in result.tool_calls:
                        fn = tc.get("function") or {}
                        self.wfile.write(_sse_payload(chunk({"tool_calls": [{
                            "index": 0, "id": tc.get("id"), "type": "function",
                            "function": {"name": fn.get("name"), "arguments": fn.get("arguments")},
                        }]})))
                    timings = {
                        "prefill_seconds": result.prefill_seconds,
                        "decode_seconds": result.decode_seconds,
                        "time_to_first_token": result.time_to_first_token,
                        "reused_tokens": result.reused_tokens,
                    }
                    fin = chunk({}, result.finish_reason)
                    fin["timings"] = timings
                    self.wfile.write(_sse_payload(fin))
                    if request["include_usage"]:
                        usage = result.usage()
                    if usage is not None:
                        self.wfile.write(_sse_payload({
                            "id": completion_id, "object": "chat.completion.chunk", "created": created,
                            "model": state.model_id, "choices": [], "usage": usage, "timings": timings,
                        }))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self._log_chat(200, result=result)
                    return
                with state.lock:
                    gen_kwargs = {}
                    if request.get("mixed_embeddings") is not None:
                        gen_kwargs = {
                            "mixed_embeddings": request["mixed_embeddings"],
                            "use_embedding": request["use_embedding"],
                        }
                    for event in state.runtime.generate(
                        request["prompt_ids"], request["params"], stop=request["stop"],
                        raw=bool(request.get("raw_parser", False)), **gen_kwargs
                    ):
                        etype = event["type"]
                        if etype == "token_logprob":
                            pending_lp.append(event["entry"])
                        elif etype == "content" and event.get("text"):
                            content_parts.append(event["text"])
                            delta = {"content": event["text"]}
                            if pending_lp:
                                content_lp = []
                                for e in pending_lp:
                                    content_lp.append({
                                        "token": e["token"], "bytes": e["bytes"],
                                        "logprob": e["logprob"],
                                        "top_logprobs": [
                                            {"token": t["token"], "bytes": t["bytes"], "logprob": t["logprob"]}
                                            for t in e.get("top_logprobs", [])
                                        ],
                                    })
                                delta["logprobs"] = {"content": content_lp}
                                pending_lp = []
                            self.wfile.write(_sse_payload(chunk(delta)))
                            self.wfile.flush()
                        elif etype == "reasoning" and event.get("text"):
                            content_parts.append(event["text"])
                            rdelta: dict[str, Any] = {"reasoning_content": event["text"]}
                            if pending_lp:
                                rdelta["logprobs"] = {"content": [{
                                    "token": e["token"], "bytes": e["bytes"],
                                    "logprob": e["logprob"],
                                    "top_logprobs": [
                                        {"token": t["token"], "bytes": t["bytes"], "logprob": t["logprob"]}
                                        for t in e.get("top_logprobs", [])
                                    ],
                                } for e in pending_lp]}
                                pending_lp = []
                            self.wfile.write(_sse_payload(chunk(rdelta)))
                            self.wfile.flush()
                        elif etype == "tool_call":
                            self.wfile.write(_sse_payload(chunk({"tool_calls": [{
                                "index": event["index"],
                                "id": event["id"],
                                "type": "function",
                                "function": {"name": event["name"], "arguments": event["arguments"]},
                            }]})))
                            self.wfile.flush()
                        elif etype == "done":
                            finish_reason = event["finish_reason"]
                            timings = {
                                "prefill_seconds": event.get("prefill_seconds", 0.0),
                                "decode_seconds": event.get("decode_seconds", 0.0),
                                "time_to_first_token": event.get("time_to_first_token"),
                                "reused_tokens": event.get("reused_tokens", 0),
                            }
                            fin = chunk({}, event["finish_reason"])
                            fin["timings"] = timings
                            self.wfile.write(_sse_payload(fin))
                            self.wfile.flush()
                            finished = True
                            usage = {
                                "prompt_tokens": event["prompt_tokens"],
                                "completion_tokens": event["completion_tokens"],
                                "total_tokens": event["prompt_tokens"] + event["completion_tokens"],
                            }
                if request["include_usage"] and usage is not None:
                    self.wfile.write(_sse_payload({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_id,
                        "choices": [],
                        "usage": usage,
                        "timings": timings,
                    }))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self._log_chat(200, usage=usage, timings=timings, finish_reason=finish_reason,
                               content_parts=content_parts)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self._log_chat(499, error="client disconnected")
                return
            except Exception as exc:
                self._log_chat(500, error=str(exc))
                try:
                    self.wfile.write(_sse_payload({"error": {"message": str(exc), "type": "server_error"}}))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                _ = finished

    return Handler


def create_server(runtime: LuonnotarRuntime, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    state = ServerState(runtime)
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    httpd.daemon_threads = True
    httpd.state = state  # type: ignore[attr-defined]
    return httpd


def serve(runtime: LuonnotarRuntime, host: str = "127.0.0.1", port: int = 8080) -> None:
    httpd = create_server(runtime, host, port)
    print(f"Luonnotar OpenAI-compatible server: http://{host}:{port}/v1 (model={httpd.state.model_id})", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.25)
    finally:
        httpd.server_close()
