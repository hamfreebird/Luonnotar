#!/usr/bin/env python3
"""Strict real multi-turn chat benchmark for a running llama-compatible server.

The protocol mirrors the old Luonnotar strict benchmark: a real prior assistant
turn is generated and appended, no WARM_STATE or max_tokens=0 prefills are
used, visible assistant content is tokenized by the served model, and wall
clock starts before the HTTP request and ends when the stream finishes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


class _NoProxy(urllib.request.ProxyHandler):
    def __init__(self) -> None:
        super().__init__({})


_opener = urllib.request.build_opener(_NoProxy())


def _post_json(url: str, body: dict, timeout: float) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with _opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8")), time.perf_counter() - t0


def _post_stream(url: str, body: dict, timeout: float) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_content = None
    first_reasoning = None
    content: list[str] = []
    reasoning: list[str] = []
    usage = None
    timings = None
    finish = None
    with _opener.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage") is not None:
                usage = obj["usage"]
            if obj.get("timings") is not None:
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if first_content is None:
                        first_content = time.perf_counter() - t0
                    content.append(txt)
                rt = delta.get("reasoning_content") or delta.get("reasoning")
                if rt:
                    if first_reasoning is None:
                        first_reasoning = time.perf_counter() - t0
                    reasoning.append(rt)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    wall = time.perf_counter() - t0
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "usage": usage,
        "timings": timings,
        "finish_reason": finish,
        "first_content_s": first_content,
        "first_reasoning_s": first_reasoning,
    }, wall


def _get_models(base: str) -> list[str]:
    with _opener.open(base + "/v1/models", timeout=30) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    return [x.get("id") for x in obj.get("data", []) if x.get("id")]


def _count_tokens(base: str, text: str) -> int:
    if not text:
        return 0
    obj, _ = _post_json(base + "/tokenize", {"content": text, "add_special": False}, 120)
    return len(obj.get("tokens", []))


def run(args: argparse.Namespace) -> int:
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    base = f"http://{args.host}:{args.port}"
    models = _get_models(base)
    if not models:
        raise RuntimeError("server has no listed model")
    model = args.model or models[0]
    chat_url = base + "/v1/chat/completions"
    transcript = list(fixture["history"])
    common = {
        "model": model,
        "temperature": 0,
    }
    if args.reasoning_effort:
        common["reasoning_effort"] = args.reasoning_effort
    if args.chat_template_kwargs:
        common["chat_template_kwargs"] = json.loads(args.chat_template_kwargs)

    warm_body = dict(common)
    warm_body.update(
        {
            "messages": transcript + [{"role": "user", "content": fixture["warm_prompt"]}],
            "max_tokens": args.warm_max_tokens,
            "stream": bool(args.warm_stream),
        }
    )
    if args.warm_stream:
        warm_body["stream_options"] = {"include_usage": True}
        warm, warm_wall = _post_stream(chat_url, warm_body, args.timeout)
        warm_usage = warm.get("usage")
        warm_finish = warm.get("finish_reason")
        warm_text = warm.get("content") or ""
        warm_reason = warm.get("reasoning_content") or ""
    else:
        warm, warm_wall = _post_json(chat_url, warm_body, args.timeout)
        wm = warm["choices"][0]["message"]
        warm_usage = warm.get("usage")
        warm_finish = warm["choices"][0].get("finish_reason")
        warm_text = wm.get("content") or ""
        warm_reason = wm.get("reasoning_content") or wm.get("reasoning") or ""
    print(
        json.dumps(
            {
                "phase": "real_prior_turn",
                "wall_s": warm_wall,
                "usage": warm_usage,
                "finish": warm_finish,
                "visible_chars": len(warm_text),
                "reasoning_chars": len(warm_reason),
                "prompt_tokens": (warm_usage or {}).get("prompt_tokens"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not warm_text.strip():
        raise RuntimeError("prior real turn produced no visible content; benchmark aborted")
    transcript.append({"role": "assistant", "content": warm_text})

    results = []
    for qi, question in enumerate(fixture["questions"][: args.questions]):
        body = dict(common)
        body.update(
            {
                "messages": transcript + [{"role": "user", "content": question}],
                "max_tokens": args.max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
        resp, wall = _post_stream(chat_url, body, args.timeout)
        content = resp["content"]
        reasoning = resp["reasoning_content"]
        visible = _count_tokens(base, content)
        reasoning_tokens = _count_tokens(base, reasoning) if reasoning else 0
        usage = resp.get("usage") or {}
        completion = int(usage.get("completion_tokens", 0) or 0)
        row = {
            "phase": "final_turn",
            "context": fixture["context"],
            "question_index": qi,
            "question": question,
            "wall_s": wall,
            "visible_tokens": visible,
            "reasoning_tokens_est": reasoning_tokens,
            "usage_completion_tokens": completion,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "visible_tok_s": visible / wall if wall > 0 else 0.0,
            "usage_tok_s": completion / wall if wall > 0 else 0.0,
            "timings": resp.get("timings"),
            "finish_reason": resp.get("finish_reason"),
            "first_content_s": resp.get("first_content_s"),
            "first_reasoning_s": resp.get("first_reasoning_s"),
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "content": content,
            "reasoning_content": reasoning,
        }
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("content", "reasoning_content")}, ensure_ascii=False), flush=True)
        if not content.strip():
            raise RuntimeError(f"question {qi} produced no visible content")
        transcript.append({"role": "user", "content": question})
        transcript.append({"role": "assistant", "content": content})

    per_question_pass = None
    all_questions_pass = None
    if args.target_tok_s and args.target_tok_s > 0:
        per_question_pass = [
            bool(r["visible_tok_s"] >= args.target_tok_s) for r in results
        ]
        all_questions_pass = all(per_question_pass)
    summary = {
        "model": model,
        "context": fixture["context"],
        "mode": "stream",
        "fixture": str(Path(args.fixture).resolve()),
        "fixture_sha256": hashlib.sha256(Path(args.fixture).read_bytes()).hexdigest(),
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "warm_prompt_tokens": int((warm_usage or {}).get("prompt_tokens", 0)),
        "warm_wall_s": warm_wall,
        "warm_content": warm_text,
        "warm_reasoning_chars": len(warm_reason),
        "results": results,
        "mean_visible_tok_s": sum(r["visible_tok_s"] for r in results) / max(1, len(results)),
        "mean_usage_tok_s": sum(r["usage_tok_s"] for r in results) / max(1, len(results)),
        "min_question_visible_tok_s": min((r["visible_tok_s"] for r in results), default=None),
        "target_visible_tok_s": args.target_tok_s if args.target_tok_s > 0 else None,
        "per_question_pass": per_question_pass,
        "all_questions_pass": all_questions_pass,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": {k: v for k, v in summary.items() if k != "results"}}, ensure_ascii=False), flush=True)
    if args.require_pass and all_questions_pass is not True:
        return 2
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--chat-template-kwargs", default="")
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--warm-max-tokens", type=int, default=512)
    ap.add_argument("--warm-stream", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=14400.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--target-tok-s", type=float, default=0.0,
                    help="optional per-question visible tok/s gate; 0 disables pass/fail bookkeeping")
    ap.add_argument("--require-pass", action="store_true",
                    help="exit 2 when the target is set and any fixed question fails")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
