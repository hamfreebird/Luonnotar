"""Small reproducible check for the compact session snapshot C ABI.

Runs CPU-only so the equality check does not depend on GPU scheduling. The
snapshot is written to a temporary directory and never enters the repository.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Save/load a Luonnotar session snapshot and check logits continuity")
    parser.add_argument("--lnf", required=True, help="path to weights.lnf")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--context", type=int, default=64)
    args = parser.parse_args()
    os.environ.setdefault("LUONNOTAR_GPU", "0")

    from luonnotar.core import CoreEngine

    ids = [1, 954, 7963, 323, 11698, 373]
    engine = CoreEngine.open(args.lnf, threads=args.threads)
    original = engine.session(args.context)
    restored = engine.session(args.context)
    try:
        original.eval(ids)
        with tempfile.TemporaryDirectory() as tmp:
            snap = os.path.join(tmp, "session.lnrs")
            original.save(snap)
            restored.load(snap)
            print(f"snapshot_bytes={os.path.getsize(snap)} n_past={restored.n_past} tokens_equal={original.tokens() == restored.tokens()}")
        original.eval([13796])
        restored.eval([13796])
        a = original.last_logits()
        b = restored.last_logits()
        same = bool((a == b).all())
        print(f"next_token_logits_equal={same} max_abs_diff={float(abs(a - b).max()):.3g}")
        return 0 if same else 1
    finally:
        original.close()
        restored.close()
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
