#!/usr/bin/env python3
"""Prototype of the Luonnotar token-id-level chat session.

Uses the baseline llama-server only as a token executor: the chat template is
rendered and tokenized explicitly, and the next turn is constructed from the
exact generated token ids (plus only the new template suffix). This avoids
detokenize/retokenize drift that loses the previous answer from the prompt
cache. It is a benchmark/session prototype; the user-facing SSE server is the
next layer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.request


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(base: str, path: str, obj: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def messages_to_tokens(base: str, messages: list[dict], reasoning_effort: str) -> tuple[list[int], str]:
    prompt = _post(base, "/apply-template", {"messages": messages, "reasoning_effort": reasoning_effort})["prompt"]
    ids = _post(base, "/tokenize", {"content": prompt, "add_special": False})["tokens"]
    return ids, prompt


def stream_completion(base: str, prompt: list[int], max_tokens: int, timeout: float) -> tuple[dict, float]:
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.05,
        "repeat_penalty": 1.0,
        "seed": 1,
        "stream": True,
        "cache_prompt": True,
        "return_tokens": True,
    }
    req = urllib.request.Request(
        base + "/completion",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    tokens: list[int] = []
    content: list[str] = []
    last: dict = {}
    first_content = None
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
            if obj.get("tokens"):
                tokens.extend(int(x) for x in obj["tokens"])
            if obj.get("content"):
                if first_content is None:
                    first_content = time.perf_counter() - t0
                content.append(obj["content"])
            last = obj
    wall = time.perf_counter() - t0
    return {
        "tokens": tokens,
        "content": "".join(content),
        "last": last,
        "timings": last.get("timings"),
        "first_content_s": first_content,
    }, wall


def suffix_after_assistant(base: str, messages_before: list[dict], question: str, reasoning_effort: str) -> list[int]:
    placeholder = "LUONNOTAR_SESSION_PLACEHOLDER_9f27b1c0"
    probe_messages = list(messages_before) + [
        {"role": "assistant", "content": placeholder},
        {"role": "user", "content": question},
    ]
    ids, _ = messages_to_tokens(base, probe_messages, reasoning_effort)
    ph_ids = _post(base, "/tokenize", {"content": placeholder, "add_special": False})["tokens"]
    if not ph_ids:
        raise RuntimeError("placeholder tokenization is empty")
    at = -1
    for i in range(len(ids) - len(ph_ids), -1, -1):
        if ids[i:i + len(ph_ids)] == ph_ids:
            at = i
            break
    if at < 0:
        raise RuntimeError("placeholder not found in rendered prompt")
    return ids[at + len(ph_ids):]


def run(args: argparse.Namespace) -> int:
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    base = f"http://{args.host}:{args.port}"
    eos = int(args.eos_id)
    messages = list(fixture["history"])
    # initial warm prompt
    messages_before = messages + [{"role": "user", "content": fixture["warm_prompt"]}]
    prompt, _ = messages_to_tokens(base, messages_before, "off")
    warm, warm_wall = stream_completion(base, prompt, args.warm_max_tokens, args.timeout)
    gen = list(warm["tokens"])
    had_eos = bool(gen and gen[-1] == eos)
    gen_clean = gen[:-1] if had_eos else gen
    print(json.dumps({
        "phase": "raw_prior_turn", "wall_s": warm_wall, "prompt_len": len(prompt),
        "gen_tokens": len(gen), "has_eos": had_eos, "timings": warm["timings"],
    }, ensure_ascii=False), flush=True)
    if not warm["content"].strip():
        raise RuntimeError("empty warm content")
    previous_prompt = prompt + gen_clean
    messages_after = messages_before + [{"role": "assistant", "content": warm["content"]}]
    results = []
    for qi, question in enumerate(fixture["questions"][:args.questions]):
        suffix = suffix_after_assistant(base, messages_after, question, "off")
        prompt2 = previous_prompt + suffix
        out, wall = stream_completion(base, prompt2, args.max_tokens, args.timeout)
        gen = list(out["tokens"])
        had_eos = bool(gen and gen[-1] == eos)
        clean = gen[:-1] if had_eos else gen
        visible = len(clean)
        timings = out["timings"] or {}
        row = {
            "phase": "final_turn", "question_index": qi, "question": question,
            "wall_s": wall, "visible_tokens": visible, "visible_tok_s": visible / wall if wall else 0,
            "prompt_tokens": len(prompt2), "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"), "predicted_n": timings.get("predicted_n"),
            "predicted_per_second": timings.get("predicted_per_second"),
            "finish": "stop" if had_eos else "length", "first_content_s": out["first_content_s"],
            "content_chars": len(out["content"]), "content": out["content"],
        }
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "content"}, ensure_ascii=False), flush=True)
        previous_prompt = prompt2 + clean
        messages_after = messages_after + [{"role": "user", "content": question},
                                            {"role": "assistant", "content": out["content"]}]
    summary = {
        "context": fixture["context"], "mode": "raw_completion_token_session",
        "warm_wall_s": warm_wall, "results": results,
        "mean_visible_tok_s": sum(x["visible_tok_s"] for x in results) / max(1, len(results)),
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": {k: v for k, v in summary.items() if k != "results"}}, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--eos-id", type=int, required=True)
    ap.add_argument("--questions", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--warm-max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default="")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
