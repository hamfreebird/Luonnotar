#!/usr/bin/env python
"""Fixed synthetic long-chat-history fixture and warm-prefix acceptance benchmark.

The protocol:
  * build a deterministic multi-turn transcript of exactly ``context - output``
    prompt tokens (including the chat template/BOS) with a needle fact;
  * send progressively longer history prefixes (ending at user messages) with
    max_tokens=0, then the complete final prompt with max_tokens=0, so the
    server/engine builds and caches the long KV;
  * send the same final messages again with max_tokens=output and measure the
    *final request wall* from client send to complete response;
  * e2e tok/s = completion_tokens / final_request_wall.

The warm-up phase is reported separately and is NOT included in the final-turn
throughput, per the project's long-context acceptance definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luonnotar.chat import ChatTemplate  # noqa: E402
from luonnotar.tokenizer import MuseTokenizer  # noqa: E402

SYSTEM_BASE = (
    "你是一个可靠的对话助手。请认真阅读全部历史对话，记住用户提供的关键信息，"
    "在最后被询问时只给出所问的答案。"
)
QUESTION = (
    "请根据以上全部对话回答：最终记忆编号是多少？请写一份编号列表，每行格式为"
    "“序号. 最终记忆编号是 六位数字。”，连续写 80 行，不要输出其他内容。"
)
ASSISTANT_PREFIX = "好的，下面按要求连续输出编号列表：\n1. 最终记忆编号是 "
NEEDLE_CODE = "742619"
NEEDLE_TEXT = "重要记录：最终记忆编号为 742619。"
REASONING_EFFORT = "low"

WORDS = (
    "harbor meadow lantern quartz cedar willow copper amber ribbon glacier orchard "
    "silver violet canyon ember marble tapestry cinder pebble summit archive ledger "
    "compass beacon cedarwood thistle raven brook emerald cypress horizon atrium "
    "cobalt fresco grove juniper marble mosaic oasis parchment quiver reverie sparrow "
    "timber umber vessel willow zephyr acorn bridge candle dune feather garden heron "
    "island journey kettle lemon mist nectar owl prism quartz river stone thyme "
    "valley window yarrow zinnia anchor blossom cloud dawn echo forest glimmer"
).split()


def _turn_text(rng: random.Random, role: str, turn: int, long: bool) -> str:
    n = rng.randint(16, 26) if long else rng.randint(9, 15)
    lead = (
        f"第 {turn + 1} 轮，{role}继续整理这段对话的记录。"
        if role == "user"
        else f"收到。以下是第 {turn + 1} 轮的确认与补充。"
    )
    pieces = [lead]
    for j in range(n):
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(10, 16)))
        pieces.append(f"{words} [{rng.randrange(10, 99999)}].")
    return " ".join(pieces)


def build_messages(turns: int, seed: int, *, needle_depth: float = 0.37) -> list[dict[str, str]]:
    rng = random.Random(seed)
    needle_turn = max(0, min(turns - 1, int(turns * needle_depth)))
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_BASE}]
    for turn in range(turns):
        user = _turn_text(rng, "user", turn, True)
        assistant = _turn_text(rng, "assistant", turn, False)
        if turn == needle_turn:
            assistant = NEEDLE_TEXT + " " + assistant
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": QUESTION})
    messages.append({"role": "assistant", "content": ASSISTANT_PREFIX})
    return messages


class FixtureCodec:
    def __init__(self, gguf: Path, reasoning_effort: str = REASONING_EFFORT):
        self.tokenizer = MuseTokenizer.from_gguf(gguf)
        self.chat_template = ChatTemplate(self.tokenizer.config.chat_template)
        self.reasoning_effort = reasoning_effort

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        if messages and messages[-1].get("role") == "assistant":
            prior = messages[:-1]
            text = self.chat_template.render(
                prior,
                bos_token=self.tokenizer.bos_token,
                add_generation_prompt=True,
                reasoning_effort=self.reasoning_effort,
                current_date=None,
            )
            text += " to=user<|message|>" + str(messages[-1].get("content", ""))
            return self.tokenizer.encode(text, add_bos=False)
        text = self.chat_template.render(
            messages,
            bos_token=self.tokenizer.bos_token,
            add_generation_prompt=True,
            reasoning_effort=self.reasoning_effort,
            current_date=None,
        )
        return self.tokenizer.encode(text, add_bos=False)

    def build_exact(self, target_prompt_tokens: int, output_tokens: int, seed: int) -> dict:
        target = int(target_prompt_tokens)
        if target < 200:
            raise ValueError("target prompt is too small for the synthetic fixture")
        # Turn-count search (broad upper bound; content length varies with seed).
        lo, hi = 1, max(8, target // 80)
        best_n, best_len, best_msgs = 1, 0, None
        while lo <= hi:
            mid = (lo + hi) // 2
            msgs = build_messages(mid, seed)
            n_tok = len(self.encode(msgs))
            if n_tok <= target:
                best_n, best_len, best_msgs = mid, n_tok, msgs
                lo = mid + 1
            else:
                hi = mid - 1
        if best_msgs is None:
            best_msgs = build_messages(best_n, seed)
        # Tune the system message with a 1-token-per-copy filler until exact.
        base_system = best_msgs[0]["content"]
        diff = target - best_len
        best_k = 0
        for k in range(0, max(8, diff * 2 + 20)):
            candidate = [dict(m) for m in best_msgs]
            candidate[0]["content"] = base_system + (" filler" * k)
            n_tok = len(self.encode(candidate))
            if n_tok == target:
                best_k = k
                best_msgs = candidate
                best_len = n_tok
                break
            if n_tok > target:
                break
            best_k, best_len, best_msgs = k, n_tok, candidate
        if best_len != target:
            raise RuntimeError(f"could not build exact prompt length: got {best_len}, wanted {target}")
        n = len(best_msgs)
        # Warm-up checkpoints end at earlier user messages; the last warm-up
        # uses the complete final messages including the final question.
        user_indices = [i for i, m in enumerate(best_msgs[:-1]) if m["role"] == "user"]
        checkpoints = sorted({user_indices[int((len(user_indices) - 1) * f)] + 1
                              for f in (0.25, 0.5, 0.75)})
        return {
            "version": 1,
            "seed": seed,
            "context": target + output_tokens,
            "output_tokens": output_tokens,
            "prompt_tokens_target": target,
            "prompt_tokens_actual": best_len,
            "turns": best_n,
            "filler_copies": best_k,
            "reasoning_effort": self.reasoning_effort,
            "question": QUESTION,
            "expected": NEEDLE_CODE,
            "needle_depth": 0.37,
            "continue_final_message": True,
            "assistant_prefix": ASSISTANT_PREFIX,
            "warmup_message_lengths": [i for i in checkpoints],
            "messages": best_msgs,
        }


def _csv(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def extend_64k_fixture(codec: FixtureCodec, base: dict, context: int,
                       output_tokens: int, seed: int) -> dict:
    """Extend the 64K fixture before its final question with more turns.

    The shared prefix can reuse a saved 64K warm state, avoiding a fresh
    prefill of the first ~65K tokens. Exact token padding is tuned in the
    first inserted user message.
    """
    msgs = [dict(m) for m in base["messages"]]
    tail = msgs[-2:]
    head = msgs[:-2]
    extra_turns = int(base.get("turns", 85))
    rng = random.Random(seed ^ 0x5A17C0DE)
    extra: list[dict[str, str]] = []
    for j in range(extra_turns):
        turn = int(base.get("turns", 85)) + j
        extra.append({"role": "user", "content": _turn_text(rng, "user", turn, True)})
        extra.append({"role": "assistant", "content": _turn_text(rng, "assistant", turn, False)})
    insert_at = len(head)
    combined = head + extra + tail
    target = context - output_tokens
    base_insert = combined[insert_at]["content"]
    n0 = len(codec.encode(combined))
    if n0 > target:
        raise RuntimeError(f"extended fixture is already too long: {n0} > {target}")
    lo, hi = 0, max(16, (target - n0) * 2 + 256)
    best_k, best_len = 0, n0
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = list(combined)
        cand[insert_at] = {"role": "user", "content": base_insert + (" filler" * mid)}
        n_tok = len(codec.encode(cand))
        if n_tok == target:
            best_k, best_len, combined = mid, n_tok, cand
            break
        if n_tok < target:
            best_k, best_len = mid, n_tok
            lo = mid + 1
        else:
            hi = mid - 1
    if best_len != target:
        raise RuntimeError(f"could not exact-pad extended fixture: got {best_len}, want {target}")
    out = dict(base)
    out.update({
        "context": context,
        "output_tokens": output_tokens,
        "prompt_tokens_target": target,
        "prompt_tokens_actual": target,
        "turns": int(base.get("turns", 85)) + extra_turns,
        "filler_copies": best_k,
        "warmup_message_lengths": [],
        "extended_from_64k": True,
        "messages": combined,
    })
    return out


def _send_http(url: str, payload: dict, timeout: float | None = None) -> tuple[int, dict]:
    import urllib.request

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return int(resp.status), json.loads(raw.decode("utf-8"))


def run_in_process(args, fixture: dict) -> int:
    from luonnotar.runtime import LuonnotarRuntime, RuntimeOptions
    from luonnotar.sampling import SamplingParams

    messages = fixture["messages"]
    rt = LuonnotarRuntime(RuntimeOptions(
        gguf_path=args.gguf, context_size=args.context_size or fixture["context"],
        threads=args.threads, gpu_budget_mb=args.gpu_budget_mb, gpu_policy=args.gpu_policy,
        dflash_draft_tokens=args.draft_tokens,
        use_dflash=True,
    ))
    try:
        ids, _, _, _ = rt.prepare_chat_input(
            messages, reasoning_effort=fixture["reasoning_effort"],
            continue_final_message=bool(fixture.get("continue_final_message")),
        )
        if len(ids) != fixture["prompt_tokens_actual"]:
            raise RuntimeError(f"fixture template mismatch: runtime={len(ids)} fixture={fixture['prompt_tokens_actual']}")
        print(f"fixture prompt_tokens={len(ids)} context={rt.context_size} expected={fixture['expected']}", flush=True)
        if args.load_state:
            prefix = Path(args.load_state)
            rt.session.load(str(prefix) + ".lnrs")
            meta = json.loads((Path(str(prefix) + ".state.json")).read_text(encoding="utf-8"))
            feats = np.load(str(prefix) + ".features.npy")
            rt._spec_features = np.ascontiguousarray(feats, dtype=np.float32)
            rt._spec_feat_start = int(meta["start"])
            rt._spec_feat_end = int(meta["end"])
            service = rt._get_dflash()
            service.reset()
            w = service.sliding_window
            take = min(rt._spec_feat_end, w)
            rows = rt._spec_features[-take:]
            service.update_context(rows, base_pos=rt._spec_feat_end - take)
            logits_path = Path(str(prefix) + ".logits.npy")
            if not logits_path.is_file():
                # Complete an older warm state with the prompt-end logits. This
                # is part of state warm-up, before the measured final request.
                rt._configure_sparse_global(ids, False)
                rt.session.rewind(len(ids) - 1)
                if not rt._spec_rebuild_to(len(ids) - 1):
                    raise RuntimeError("could not rebuild drafter context for state logits")
                rt._spec_eval_suffix([ids[-1]], len(ids) - 1)
                np.save(str(logits_path), np.asarray(rt.session.last_logits(), dtype=np.float32).copy())
            rt._spec_logits_prompt = list(ids)
            rt._spec_logits_cache = np.asarray(np.load(str(logits_path)), dtype=np.float32)
            rt._spec_logits_valid = True
            print("loaded_state", {"n_past": rt.session.n_past, "feat_start": rt._spec_feat_start,
                                    "feat_end": rt._spec_feat_end, "logits_cached": True}, flush=True)
            t0 = time.time()
            r = rt.collect_result(rt.generate(ids, SamplingParams(max_tokens=fixture["output_tokens"], temperature=0), raw=True))
            wall = time.time() - t0
            ok = fixture["expected"] in r.content
            print(json.dumps({"phase": "final", "from_state": True, "prompt_tokens": len(ids),
                              "completion_tokens": r.completion_tokens, "wall_s": wall,
                              "prefill_s": r.prefill_seconds, "decode_s": r.decode_seconds,
                              "decode_tps": r.completion_tokens / max(r.decode_seconds, 1e-9),
                              "e2e_tps": r.completion_tokens / max(wall, 1e-9),
                              "reused_tokens": r.reused_tokens, "expected": fixture["expected"],
                              "answer_ok": ok, "content": r.content[:200]}, ensure_ascii=False), flush=True)
            return 0 if ok else 2
        warm_times = []
        for length in fixture.get("warmup_message_lengths", []):
            msgs = messages[:int(length)]
            t0 = time.time()
            wr = rt.collect_result(rt.generate(rt.encode_chat(msgs, reasoning_effort=fixture["reasoning_effort"]),
                                               SamplingParams(max_tokens=0, temperature=0), raw=False))
            warm_times.append({"messages": int(length), "wall": time.time() - t0,
                               "prefill": wr.prefill_seconds, "reused": wr.reused_tokens})
            print("warm_partial", json.dumps(warm_times[-1]), flush=True)
        # Last warm-up: the exact final prompt, max_tokens=0.
        t0 = time.time()
        wr = rt.collect_result(rt.generate(ids, SamplingParams(max_tokens=0, temperature=0), raw=True))
        warm_full = {"wall": time.time() - t0, "prefill": wr.prefill_seconds,
                     "reused": wr.reused_tokens, "n_past": rt.session.n_past}
        print("warm_full", json.dumps(warm_full), flush=True)
        if args.state_prefix:
            prefix = Path(args.state_prefix)
            rt.session.save(str(prefix) + ".lnrs")
            np.save(str(prefix) + ".features.npy", rt._spec_features)
            logits_now = (rt._spec_logits_cache if rt._spec_logits_valid and rt._spec_logits_cache is not None
                          else np.asarray(rt.session.last_logits(), dtype=np.float32).copy())
            np.save(str(prefix) + ".logits.npy", logits_now)
            (Path(str(prefix) + ".state.json")).write_text(json.dumps({
                "start": rt._spec_feat_start, "end": rt._spec_feat_end,
                "n_past": rt.session.n_past, "prompt_tokens": len(ids),
            }), encoding="utf-8")
            print("saved_state", str(prefix), flush=True)
        # Measured final turn: same final messages, generation begins with warm KV.
        t0 = time.time()
        r = rt.collect_result(rt.generate(ids, SamplingParams(max_tokens=fixture["output_tokens"], temperature=0), raw=True))
        wall = time.time() - t0
        ok = fixture["expected"] in r.content
        print(json.dumps({"phase": "final", "prompt_tokens": len(ids), "completion_tokens": r.completion_tokens,
                          "wall_s": wall, "prefill_s": r.prefill_seconds, "decode_s": r.decode_seconds,
                          "decode_tps": r.completion_tokens / max(r.decode_seconds, 1e-9),
                          "e2e_tps": r.completion_tokens / max(wall, 1e-9), "reused_tokens": r.reused_tokens,
                          "expected": fixture["expected"], "answer_ok": ok, "content": r.content[:200],
                          "warm_times": warm_times, "warm_full": warm_full}, ensure_ascii=False), flush=True)
        return 0 if ok else 2
    finally:
        rt.close()


def run_http(args, fixture: dict) -> int:
    messages = fixture["messages"]
    url = args.url
    model = args.model
    warm_times = []
    for length in fixture.get("warmup_message_lengths", []):
        payload = {"model": model, "messages": messages[:int(length)], "max_tokens": 0,
                   "temperature": 0, "reasoning_effort": fixture["reasoning_effort"], "stream": False}
        t0 = time.time()
        status, obj = _send_http(url, payload, timeout=args.timeout)
        warm_times.append({"messages": int(length), "status": status, "wall": time.time() - t0,
                           "usage": obj.get("usage"), "timings": obj.get("timings")})
        print("warm_partial", json.dumps(warm_times[-1], ensure_ascii=False), flush=True)
    payload = {"model": model, "messages": messages, "max_tokens": 0, "temperature": 0,
               "reasoning_effort": fixture["reasoning_effort"], "stream": False,
               "continue_final_message": bool(fixture.get("continue_final_message"))}
    t0 = time.time()
    status, obj = _send_http(url, payload, timeout=args.timeout)
    warm_full = {"status": status, "wall": time.time() - t0, "usage": obj.get("usage"),
                 "timings": obj.get("timings")}
    print("warm_full", json.dumps(warm_full, ensure_ascii=False), flush=True)
    payload = {"model": model, "messages": messages, "max_tokens": fixture["output_tokens"],
               "temperature": 0, "reasoning_effort": fixture["reasoning_effort"], "stream": False,
               "continue_final_message": bool(fixture.get("continue_final_message"))}
    t0 = time.time()
    status, obj = _send_http(url, payload, timeout=args.timeout)
    wall = time.time() - t0
    choices = obj.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    content = msg.get("content") or ""
    usage = obj.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0))
    ok = fixture["expected"] in content
    print(json.dumps({"phase": "final_http", "status": status, "wall_s": wall,
                      "usage": usage, "timings": obj.get("timings"),
                      "decode_tps": (comp / max(float((obj.get("timings") or {}).get("decode_seconds", 0)), 1e-9)) if comp else 0,
                      "e2e_tps": comp / max(wall, 1e-9), "expected": fixture["expected"],
                      "answer_ok": ok, "content": content[:200], "warm_times": warm_times,
                      "warm_full": warm_full}, ensure_ascii=False), flush=True)
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(next((ROOT / "..").glob("model-*.gguf"), "")))
    ap.add_argument("--context", type=int, default=65536, help="total context incl. output (65536/131072)")
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--context-size", type=int, default=0, help="override runtime context size")
    ap.add_argument("--mode", choices=("inprocess", "http", "build"), default="inprocess")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5:latest")
    ap.add_argument("--timeout", type=float, default=24 * 3600)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gpu-budget-mb", type=int, default=3072)
    ap.add_argument("--gpu-policy", default="layers")
    ap.add_argument("--draft-tokens", type=int, default=15,
                    help="DFlash baseline K for the long-context benchmark (default 15)")
    ap.add_argument("--state-prefix", default="")
    ap.add_argument("--load-state", default="")
    ap.add_argument("--fixture-out", default="")
    ap.add_argument("--fixture-in", default="")
    ap.add_argument("--extend-base-fixture", default="",
                    help="build a 128K fixture by extending an existing 64K fixture before its final question")
    args = ap.parse_args()
    if args.fixture_in:
        fixture = json.loads(Path(args.fixture_in).read_text(encoding="utf-8"))
    elif args.extend_base_fixture:
        gguf = Path(args.gguf)
        codec = FixtureCodec(gguf)
        base = json.loads(Path(args.extend_base_fixture).read_text(encoding="utf-8"))
        t0 = time.time()
        fixture = extend_64k_fixture(codec, base, args.context, args.output_tokens, args.seed)
        print(f"extended fixture turns={fixture['turns']} prompt_tokens={fixture['prompt_tokens_actual']} "
              f"time={time.time()-t0:.1f}s", flush=True)
    else:
        gguf = Path(args.gguf)
        if not gguf.is_file():
            raise SystemExit(f"GGUF not found: {gguf}; pass --gguf or --fixture-in")
        codec = FixtureCodec(gguf)
        t0 = time.time()
        fixture = codec.build_exact(args.context - args.output_tokens, args.output_tokens, args.seed)
        print(f"built fixture turns={fixture['turns']} prompt_tokens={fixture['prompt_tokens_actual']} "
              f"time={time.time()-t0:.1f}s", flush=True)
    if args.fixture_out:
        Path(args.fixture_out).write_text(json.dumps(fixture, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote fixture: {args.fixture_out}")
    digest = hashlib.sha256(json.dumps(fixture["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    print("fixture_messages_sha256", digest, flush=True)
    if args.mode == "build":
        return 0
    if args.mode == "http":
        return run_http(args, fixture)
    return run_in_process(args, fixture)


if __name__ == "__main__":
    raise SystemExit(main())
