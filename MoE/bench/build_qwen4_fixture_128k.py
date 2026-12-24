#!/usr/bin/env python3
"""Build the frozen Qwen4 128K fixture from the existing 128K document.

The text source is the already-frozen Mistral 128K fixture: same long Chinese
document, same 290-message real history and same three fixed questions.  The
document is re-cut with the Qwen4 tokenizer and its chat template so that a
cold Q1 prompt leaves 2048 tokens of headroom in the 131072 window.  That
headroom covers three 512-token answers plus Q2/Q3 questions and template
tokens.  No new or easier questions are invented.

The tokenizer count is performed by llama.cpp's offline `llama-tokenize`
helper only as fixture-construction instrumentation; final acceptance still
uses the self-developed Luonnotar tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    import jinja2
except ImportError as exc:  # pragma: no cover - construction-only helper
    raise SystemExit("jinja2 is required to render the Qwen4 chat template") from exc

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GGUF = Path(r"D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf")
DEFAULT_TOKENIZE = ROOT / "MoE" / "vendor" / "llama-build-vulkan" / "bin" / "llama-tokenize.exe"
BASE_FIXTURE = ROOT / "MoE" / "bench" / "fixtures" / "fixture-128k.json"
OUT = ROOT / "MoE" / "bench" / "fixtures" / "fixture-128k-qwen4.json"
CONTEXT = 131072
MAX_TOKENS = 512
HEADROOM = 2048


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Qwen4TokenCounter:
    """Render the Qwen4 chat template and count with llama.cpp's tokenizer."""

    def __init__(self, model: Path, tokenize_exe: Path, gguf_index) -> None:
        self.model = str(model)
        self.tokenize_exe = str(tokenize_exe)
        self.vocab_size = gguf_index.get("tokenizer.ggml.tokens", {}).get("count")
        tmpl = gguf_index.get("tokenizer.chat_template")
        if not isinstance(tmpl, str):
            raise RuntimeError("model has no tokenizer.chat_template")
        # llama.cpp's 'generation' tags are a template-extension block used for
        # token masking; they do not affect the rendered text.
        tmpl = tmpl.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
        env = jinja2.Environment()

        def raise_exception(msg: str):
            raise RuntimeError(str(msg))

        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(tmpl)
        self.template_sha256 = sha256_bytes(tmpl.encode("utf-8"))
        self.calls = 0

    def render(self, messages: list[dict], reasoning_effort: str = "off") -> str:
        return self.template.render(
            messages=messages,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=True,
        )

    def count_ids(self, prompt: str) -> list[int]:
        self.calls += 1
        proc = subprocess.run(
            # Read stdin as raw stdin bytes. --no-escape is essential: the model
            # prompt genuinely contains Windows paths with backslashes, while
            # llama-tokenize's default escape mode would collapse doubled
            # backslashes before tokenization.
            [self.tokenize_exe, "-m", self.model, "--stdin", "--ids", "--no-escape"],
            input=prompt.encode("utf-8"),
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-tokenize failed ({proc.returncode}): "
                f"{proc.stderr.decode('utf-8', 'replace')[-1000:]}"
            )
        out = proc.stdout.decode("utf-8", "replace")
        match = re.search(r"\[([\d,\s]+)\]", out)
        if not match:
            raise RuntimeError(f"could not parse token ids from llama-tokenize: {out[:500]!r}")
        return [int(x) for x in match.group(1).replace("\n", " ").split(",") if x.strip()]

    def count(self, messages: list[dict], reasoning_effort: str = "off") -> int:
        return len(self.count_ids(self.render(messages, reasoning_effort)))


def q1_messages(base: dict, document: str, q_index: int = 0) -> list[dict]:
    return [
        {"role": "user", "content": base["document_prefix"] + document},
        {"role": "assistant", "content": "已了解参考资料。"},
    ] + list(base["history"]) + [{"role": "user", "content": base["questions"][q_index]}]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF))
    ap.add_argument("--tokenize", default=str(DEFAULT_TOKENIZE))
    ap.add_argument("--base-fixture", default=str(BASE_FIXTURE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--context", type=int, default=CONTEXT)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--headroom", type=int, default=HEADROOM)
    args = ap.parse_args()

    model = Path(args.gguf)
    tokenize_exe = Path(args.tokenize)
    base_path = Path(args.base_fixture)
    base = json.loads(base_path.read_text(encoding="utf-8"))
    base_doc = base["context_document"]
    if base.get("context") != args.context:
        raise RuntimeError("base fixture context differs from requested context")

    sys.path.insert(0, str(ROOT / "MoE"))
    from moe_research.gguf_index import read_gguf_index

    idx = read_gguf_index(model)
    counter = Qwen4TokenCounter(model, tokenize_exe, idx)
    budget = args.context - args.headroom

    # Sanity: the old 16K fixture must reproduce the previously observed
    # Qwen4 prompt count (14903 for the old strict chat path) after the real
    # warm turn.  This catches template/version drift before freezing 128K.
    f16_path = ROOT / "MoE" / "bench" / "fixtures" / "fixture-16k.json"
    f16 = json.loads(f16_path.read_text(encoding="utf-8"))
    old16 = json.loads(
        (
            ROOT
            / "MoE"
            / "reports"
            / "strict-baseline-2026-12-23"
            / "raw"
            / "qwen4-16k-prfix-midckpt-cache3072-share95-max512.json"
        ).read_text(encoding="utf-8")
    )
    msgs16 = list(f16["history"]) + [
        {"role": "assistant", "content": old16["warm_content"]},
        {"role": "user", "content": f16["questions"][0]},
    ]
    got16 = counter.count(msgs16)
    if got16 != old16["results"][0]["prompt_tokens"]:
        raise RuntimeError(
            f"Qwen4 template/tokenizer sanity count mismatch for 16K: "
            f"{got16} != {old16['results'][0]['prompt_tokens']}"
        )

    # Largest character prefix whose fully rendered Q1 prompt fits budget.
    lo, hi = 0, len(base_doc)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n = counter.count(q1_messages(base, base_doc[:mid]))
        if n <= budget:
            lo = mid
        else:
            hi = mid - 1
    document = base_doc[:lo]
    q1 = q1_messages(base, document)
    prompt_tokens = counter.count_ids(counter.render(q1))
    if len(prompt_tokens) > budget:
        raise RuntimeError("binary search exceeded the Q1 token budget")

    # Independent check that the Q2/Q3 prompt worst case fits: use the actual
    # question tokenization plus a deliberately conservative 512 tokens per
    # answer and 16 extra template tokens per appended turn.
    total_worst = len(prompt_tokens) + 3 * args.max_tokens
    for q in base["questions"][1:]:
        qn = counter.count_ids(q)
        total_worst += len(qn) + 16
    if total_worst > args.context:
        raise RuntimeError(
            f"worst-case 3-answer transcript would need {total_worst} > {args.context} tokens"
        )

    fixture = {
        "seed": base["seed"],
        "context": args.context,
        "max_tokens": args.max_tokens,
        "protocol": {
            "model": "qwen4-35b-a3b-q4_K_M",
            "question_tokens_total_after_prompt": 3 * args.max_tokens,
            "cold_question": 0,
            "warm_turn": False,
            "context_is_total_window": True,
            "reasoning_effort": "off",
            "preserve_thinking": True,
            "derived_from": base_path.name,
            "text_choice": "largest character prefix of the frozen base context_document fitting Qwen4 Q1 prompt <= context - headroom",
        },
        "document_prefix": base["document_prefix"],
        "context_document": document,
        "initial_prompt_tokens_before_generation": len(prompt_tokens),
        "remaining_output_budget_after_prompt": args.context - len(prompt_tokens),
        "headroom_tokens": args.context - len(prompt_tokens),
        "headroom_policy": {
            "reserved": args.headroom,
            "max_tokens": args.max_tokens,
            "questions": base["questions"],
            "worst_case_total_tokens_estimate": total_worst,
        },
        "document_chars": len(document),
        "document_sha256": hashlib.sha256(document.encode("utf-8")).hexdigest(),
        "base_context_document_chars": len(base_doc),
        "base_context_document_sha256": hashlib.sha256(base_doc.encode("utf-8")).hexdigest(),
        "base_fixture_sha256": sha256_bytes(base_path.read_bytes()),
        "qwen4_tokenizer": {
            "source": "llama.cpp offline llama-tokenize (fixture construction only)",
            "vocab_size": counter.vocab_size,
            "chat_template_sha256_without_generation_tags": counter.template_sha256,
            "counting_calls": counter.calls,
        },
        "history": base["history"],
        "questions": base["questions"],
        "source_files_in_order": base.get("source_files_in_order", []),
        "included_sources": base.get("included_sources", []),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "context": args.context,
                "max_tokens": args.max_tokens,
                "headroom_reserved": args.headroom,
                "document_chars": len(document),
                "document_sha256": fixture["document_sha256"],
                "q1_prompt_tokens": len(prompt_tokens),
                "q1_headroom_actual": args.context - len(prompt_tokens),
                "worst_case_total_tokens_estimate": total_worst,
                "qwen4_tokenize_calls": counter.calls,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
