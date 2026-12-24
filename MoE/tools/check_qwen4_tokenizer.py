#!/usr/bin/env python3
"""Re-run the frozen Qwen4 tokenizer parity vectors.

The reference side always uses a binary file and --no-escape: llama-tokenize's
default escape mode rewrites doubled backslashes in Windows paths and would
silently compare a different prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

DEFAULT_VECTORS = Path(__file__).resolve().parents[1] / "reports" / "qwen4-tokenizer-2026-12-25.json"


def run_tool(cmd: list[str], text: str) -> list[int] | None:
    fd, path = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    try:
        Path(path).write_bytes(text.encode("utf-8"))
        proc = subprocess.run(cmd + [path], capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-1000:])
        out = proc.stdout.decode("utf-8", "replace")
        if "--ids" in cmd:
            match = re.search(r"\[([\d,\s]+)\]", out)
            return [int(x) for x in match.group(1).replace("\n", " ").split(",") if x.strip()] if match else []
        return [int(x) for x in out.strip().split(",") if x]
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--self-exe", required=True)
    ap.add_argument("--llama-tokenize", default="")
    ap.add_argument("--vectors", default=str(DEFAULT_VECTORS))
    args = ap.parse_args()
    vectors = json.loads(Path(args.vectors).read_text(encoding="utf-8"))
    bad = 0
    for i, case in enumerate(vectors["cases"]):
        got = run_tool([args.self_exe, args.model], case["text"])
        if got != case["ids"]:
            bad += 1
            print(f"case {i}: MISMATCH self={len(got or [])} expected={len(case['ids'])}")
        if args.llama_tokenize:
            ref = run_tool(
                [args.llama_tokenize, "-m", args.model, "--ids", "--no-escape", "-f"],
                case["text"],
            )
            if got != ref:
                bad += 1
                print(f"case {i}: MISMATCH self={len(got or [])} llama={len(ref or [])}")
    print(f"cases={len(vectors['cases'])} mismatches={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
