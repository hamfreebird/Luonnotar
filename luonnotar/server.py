"""Minimal OpenAI-compatible local HTTP server for Luonnotar."""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .chat import ChatTemplateError
from .core import CoreError
from .runtime import LuonnotarRuntime
from .sampling import SamplingParams


class RequestError(ValueError):
    pass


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

    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise RequestError("tools must be an array")
    if tools is not None and body.get("tool_choice") == "none":
        tools = None
    elif body.get("tool_choice") in ("required", "any"):
        # The template has no hard-constraint decoding switch; do not pretend it does.
        pass

    reasoning_effort = str(body.get("reasoning_effort", "xhigh"))
    if reasoning_effort not in ("low", "medium", "high", "xhigh"):
        raise RequestError("reasoning_effort must be low, medium, high, or xhigh")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 512))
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
    )
    render_kwargs = {
        "tools": tools,
        "reasoning_effort": reasoning_effort,
        "response_format": body.get("response_format"),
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
    }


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
            self.close_connection = True

        def _send_error(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(code, {"error": {"message": message, "type": err_type, "code": code}})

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
            self._send_error(404, f"unknown path: {path}", "not_found")

        def do_POST(self) -> None:  # noqa: N802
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
                request = prepare_chat_request(state.runtime, body)
            except (RequestError, ChatTemplateError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                self._send_error(400, str(exc))
                return
            except Exception as exc:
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
                    gen_kwargs = {}
                    if request.get("mixed_embeddings") is not None:
                        gen_kwargs = {
                            "mixed_embeddings": request["mixed_embeddings"],
                            "use_embedding": request["use_embedding"],
                        }
                    events = state.runtime.generate(
                        request["prompt_ids"], request["params"], stop=request["stop"], **gen_kwargs
                    )
                    result = state.runtime.collect_result(events)
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": result.content if result.content else None,
                }
                if result.reasoning_content:
                    msg["reasoning_content"] = result.reasoning_content
                    msg["reasoning"] = result.reasoning_content
                if result.tool_calls:
                    msg["tool_calls"] = result.tool_calls
                self._send_json(200, {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": state.model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": result.finish_reason}],
                    "usage": result.usage(),
                    "timings": {
                        "prefill_seconds": result.prefill_seconds,
                        "decode_seconds": result.decode_seconds,
                        "time_to_first_token": result.time_to_first_token,
                        "reused_tokens": result.reused_tokens,
                    },
                })
            except (RequestError, ValueError, ChatTemplateError, CoreError) as exc:
                self._send_error(400, str(exc))
            except Exception as exc:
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
            finished = False
            try:
                self.wfile.write(_sse_payload(chunk({"role": "assistant", "content": ""})))
                self.wfile.flush()
                with state.lock:
                    gen_kwargs = {}
                    if request.get("mixed_embeddings") is not None:
                        gen_kwargs = {
                            "mixed_embeddings": request["mixed_embeddings"],
                            "use_embedding": request["use_embedding"],
                        }
                    for event in state.runtime.generate(
                        request["prompt_ids"], request["params"], stop=request["stop"], **gen_kwargs
                    ):
                        etype = event["type"]
                        if etype == "content" and event.get("text"):
                            self.wfile.write(_sse_payload(chunk({"content": event["text"]})))
                            self.wfile.flush()
                        elif etype == "reasoning" and event.get("text"):
                            self.wfile.write(_sse_payload(chunk({"reasoning_content": event["text"]})))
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
                            self.wfile.write(_sse_payload(chunk({}, event["finish_reason"])))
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
                    }))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except Exception as exc:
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
