#!/usr/bin/env python3
"""Strict 128K SSE protocol runner for the fixed fixture-128k.json.

Q1 is the cold request: the full fixture prompt (long document + 290-message
real history + Q1) is sent as the first request of a fresh server. Q2/Q3 append
the actually generated assistant content and use normal prompt caching.
Every question uses the fixture max_tokens and protocol.reasoning_effort
(default low), temperature=0, stream=true, include_usage=true. No context
shift is requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path


def post_stream(url: str, body: dict, timeout: float) -> tuple[dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    content: list[str] = []
    reasoning: list[str] = []
    usage = None
    finish = None
    timings = None
    first = None
    last_content = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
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
                    if first is None:
                        first = time.perf_counter() - t0
                    last_content = time.perf_counter() - t0
                    content.append(txt)
                rt = delta.get("reasoning_content") or delta.get("reasoning")
                if rt:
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
        "first_content_s": first,
        "last_content_s": last_content,
    }, wall


def post_json(url: str, body: dict, timeout: float) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_text_tokens(base: str, text: str, timeout: float) -> int:
    if not text:
        return 0
    r = post_json(base + "/tokenize", {"content": text, "add_special": False}, timeout)
    return len(r.get("tokens", []))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=str(Path(__file__).parent / "fixtures" / "fixture-128k.json"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=200000.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--reasoning-effort", default="",
                    help="empty: use fixture protocol.reasoning_effort, else low")
    ap.add_argument("--target-tok-s", type=float, default=0.0,
                    help="optional per-question visible tok/s gate; 0 disables pass/fail bookkeeping")
    ap.add_argument("--require-pass", action="store_true",
                    help="exit 2 when the target is set and any fixed question fails")
    args = ap.parse_args()
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    reasoning_effort = (
        args.reasoning_effort
        or (fixture.get("protocol") or {}).get("reasoning_effort")
        or "low"
    )
    base = f"http://{args.host}:{args.port}"
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as resp:
        models = json.loads(resp.read().decode("utf-8"))
    model_id = args.model
    if not model_id:
        data = models.get("data") or []
        if not data:
            raise RuntimeError("server has no listed model")
        model_id = data[0]["id"]
    transcript = [
        {"role": "user", "content": fixture["document_prefix"] + fixture["context_document"]},
        {"role": "assistant", "content": "已了解参考资料。"},
    ] + list(fixture["history"])
    chat_url = base + "/v1/chat/completions"
    common = {
        "model": model_id,
        "temperature": 0,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    rows = []
    for qi, question in enumerate(fixture["questions"][: args.questions]):
        body = dict(common)
        body["messages"] = transcript + [{"role": "user", "content": question}]
        body["max_tokens"] = int(fixture.get("max_tokens", 256))
        resp, wall = post_stream(chat_url, body, args.timeout)
        content = resp["content"]
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        visible = count_text_tokens(base, content, 120)
        prefill_s = resp["first_content_s"]
        decode_span = None
        if resp.get("last_content_s") is not None and prefill_s is not None:
            decode_span = resp["last_content_s"] - prefill_s
        decode_n = max(ct - 1, 0)
        row = {
            "phase": "final_turn",
            "question_index": qi,
            "cold_start": qi == 0,
            "wall_s": wall,
            "first_content_s": resp["first_content_s"],
            "last_content_s": resp.get("last_content_s"),
            "prefill_s_request_to_first_token": prefill_s,
            "prefill_tok_s": (pt / prefill_s) if prefill_s and prefill_s > 0 else None,
            "decode_span_s": decode_span,
            "decode_tok_s": (decode_n / decode_span) if decode_span and decode_span > 0 else None,
            "usage": usage,
            "finish_reason": resp["finish_reason"],
            "timings": resp["timings"],
            "content_chars": len(content),
            "visible_tokens": visible,
            "total_tokens": pt + ct,
            "total_tok_s": (pt + ct) / wall if wall > 0 else None,
            "visible_tok_s": visible / wall if wall > 0 else None,
            "content": content,
        }
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "content"}, ensure_ascii=False), flush=True)
        if not content.strip():
            raise RuntimeError(f"Q{qi + 1} produced no visible content")
        # Keep the actual question in the real multi-turn transcript too, so
        # Q2/Q3 are true conversation continuations and their prompts share the
        # complete preceding prompt+answer prefix (normal prompt caching).
        transcript.append({"role": "user", "content": question})
        transcript.append({"role": "assistant", "content": content})
    result = {
        "fixture": args.fixture,
        "fixture_sha256": hashlib.sha256(Path(args.fixture).read_bytes()).hexdigest(),
        "context": fixture.get("context"),
        "model": model_id,
        "reasoning_effort": reasoning_effort,
        "protocol": fixture.get("protocol"),
        "turns": rows,
        "q1_total_tok_s": rows[0]["total_tok_s"] if rows else None,
        "q1_visible_tok_s": rows[0]["visible_tok_s"] if rows else None,
        "q1_prefill_tok_s": rows[0]["prefill_tok_s"] if rows else None,
        "q1_decode_tok_s": rows[0]["decode_tok_s"] if rows else None,
        "mean_visible_tok_s": (sum(r["visible_tok_s"] for r in rows) / len(rows)) if rows else None,
        "min_question_visible_tok_s": min((r["visible_tok_s"] for r in rows), default=None),
        "target_visible_tok_s": args.target_tok_s if args.target_tok_s > 0 else None,
        "per_question_pass": (
            [bool(r["visible_tok_s"] >= args.target_tok_s) for r in rows]
            if args.target_tok_s > 0
            else None
        ),
        "all_questions_pass": (
            all(r["visible_tok_s"] >= args.target_tok_s for r in rows)
            if args.target_tok_s > 0 and rows
            else None
        ),
        "q1_prefill_pass_221_1": bool(rows and rows[0].get("prefill_tok_s") is not None
                                      and rows[0]["prefill_tok_s"] >= 221.1),
        "q1_decode_pass_15_4": bool(rows and rows[0].get("decode_tok_s") is not None
                                    and rows[0]["decode_tok_s"] >= 15.4),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.require_pass and result["all_questions_pass"] is not True:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
