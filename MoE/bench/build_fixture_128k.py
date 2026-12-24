#!/usr/bin/env python3
"""Deterministically assemble the fixed 128K Mistral fixture.

The long context document is compiled from Chinese technical docs/reports that
already exist in this repository (Chinese-heavy documents first, then the
remaining repository md/txt appendices until the 131072-token window budget is
full).  The old 16K fixture's real multi-turn history and its three fixed
questions are preserved.  The first question is the cold request; Q2/Q3 are
asked after appending the real generated Q1/Q2 answers by the strict harness.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "MoE" / "vendor"
TOK = VENDOR / "luonnotar-runtime-build" / "luonnotar_tokenizer_encode.exe"
MODEL = Path(r"D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf")
OUT = ROOT / "MoE" / "bench" / "fixtures" / "fixture-128k.json"
TMP = VENDOR / "fixture128k_count.txt"
CONTEXT = 131072
MAX_TOKENS = 256
HEADROOM = 1024
PREFIX = (
    "下面是一份固定的中文技术参考资料汇编。请将其作为本次会话的背景资料阅读，"
    "并在后续回答中保持上下文一致。\n\n"
)


def cjk_count(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def gather_sources() -> tuple[list[dict], list[dict]]:
    primary: list[dict] = []
    secondary: list[dict] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".md", ".txt"):
            continue
        if "vendor" in p.parts or ".git" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if len(text) < 200:
            continue
        rel = p.relative_to(ROOT).as_posix()
        block = f"<!-- SOURCE: {rel} -->\n\n{text}\n\n"
        item = {
            "path": rel,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "chars": len(text),
            "cjk": cjk_count(text),
            "block": block,
        }
        (primary if item["cjk"] >= 200 else secondary).append(item)
    return primary, secondary


def render(messages: list[dict]) -> str:
    s = "<s>"
    first = True
    for m in messages:
        if m["role"] == "system":
            s += "[SYSTEM_PROMPT]" + m["content"] + "[/SYSTEM_PROMPT]"
        elif m["role"] == "user":
            if first:
                s += '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                first = False
            s += "[INST]" + m["content"] + "[/INST]"
        elif m["role"] == "assistant":
            s += m["content"] + "</s>"
    return s


def token_count(text: str) -> int:
    TMP.write_text(text, encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = (
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;"
        r"C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin;"
        + env.get("PATH", "")
    )
    p = subprocess.run([str(TOK), str(MODEL), str(TMP), "--count"],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return int(p.stdout.strip())


def main() -> None:
    old = json.loads((ROOT / "MoE" / "bench" / "fixtures" / "fixture-16k.json").read_text(encoding="utf-8"))
    primary, secondary = gather_sources()
    ordered = primary + secondary
    full_document = "".join(x["block"] for x in ordered)
    base_msgs = [
        {"role": "user", "content": PREFIX},
        {"role": "assistant", "content": "已了解参考资料。"},
    ]
    tail = list(old["history"]) + [{"role": "user", "content": old["questions"][0]}]
    # Leave 1024 tokens for Q1/Q2/Q3 max outputs and the two follow-up
    # questions (three answers alone are 768 tokens); this lets Q2/Q3 run
    # with normal prompt caching and no context shift inside 131072.
    budget = CONTEXT - HEADROOM
    # Find the largest UTF-8 character prefix whose fully rendered Q1 prompt
    # (with placeholder empty-header wrapper) fits the 131072 window budget.
    lo, hi = 0, len(full_document)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        messages = [{"role": "user", "content": PREFIX + full_document[:mid]},
                    {"role": "assistant", "content": "已了解参考资料。"}] + tail
        if token_count(render(messages)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    document = full_document[:lo]
    messages = [{"role": "user", "content": PREFIX + document},
                {"role": "assistant", "content": "已了解参考资料。"}] + tail
    prompt_text = render(messages)
    n = token_count(prompt_text)
    assert n <= budget and n + MAX_TOKENS <= CONTEXT
    remaining = lo
    included_sources = []
    for x in ordered:
        take = min(len(x["block"]), remaining)
        if take <= 0:
            break
        included_sources.append({
            "path": x["path"], "sha256": x["sha256"], "chars": x["chars"],
            "cjk": x["cjk"], "included_chars_in_block": take,
            "fully_included": take == len(x["block"]),
        })
        remaining -= take
    fixture = {
        "seed": old["seed"],
        "context": CONTEXT,
        "max_tokens": MAX_TOKENS,
        "protocol": {
            "cold_question": 0,
            "warm_turn": False,
            "context_is_total_window": True,
            "document_source": "repository Chinese docs/reports, then remaining repository md/txt appendices",
        },
        "document_prefix": PREFIX,
        "context_document": document,
        "document_tokens_rendered_with_prompt": n - token_count(render(
            [{"role": "user", "content": PREFIX},
             {"role": "assistant", "content": "已了解参考资料。"}] + tail)),
        "initial_prompt_tokens_before_generation": n,
        "remaining_output_budget_after_prompt": CONTEXT - n,
        "headroom_tokens": CONTEXT - n,
        "history": old["history"],
        "questions": old["questions"],
        "source_files_in_order": [
            {k: x[k] for k in ("path", "sha256", "chars", "cjk")} for x in ordered
        ],
        "included_sources": included_sources,
        "document_chars": lo,
        "document_sha256": hashlib.sha256(document.encode("utf-8")).hexdigest(),
    }
    OUT.write_text(json.dumps(fixture, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT, "document_chars", lo, "prompt_tokens", n,
          "prompt_plus_output", n + MAX_TOKENS, "context", CONTEXT)
    print("document_sha256", fixture["document_sha256"])


if __name__ == "__main__":
    main()
