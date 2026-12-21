#!/usr/bin/env python
"""Extend a saved 64K warm state into a 128K warm state using prefix reuse.

The 128K fixture is built by extending the 64K fixture before its final
question; this tool loads the 64K state, reuses its KV for the shared prefix,
evaluates only the inserted suffix, and saves the 128K state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luonnotar.runtime import LuonnotarRuntime, RuntimeOptions  # noqa: E402
from luonnotar.sampling import SamplingParams  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--state-in", required=True)
    ap.add_argument("--state-out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gpu-budget-mb", type=int, default=3072)
    ap.add_argument("--gpu-policy", default="layers")
    args = ap.parse_args()
    fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    rt = LuonnotarRuntime(RuntimeOptions(
        gguf_path=args.gguf, context_size=int(fixture["context"]), threads=args.threads,
        gpu_budget_mb=args.gpu_budget_mb, gpu_policy=args.gpu_policy,
        dflash_draft_tokens=15,
        use_dflash=True,
    ))
    try:
        rt.load_warm_state(args.state_in)
        ids, _, _, _ = rt.prepare_chat_input(
            fixture["messages"], reasoning_effort=fixture["reasoning_effort"],
            continue_final_message=bool(fixture.get("continue_final_message")),
        )
        if len(ids) != int(fixture["prompt_tokens_actual"]):
            raise RuntimeError(f"fixture prompt mismatch: {len(ids)} != {fixture['prompt_tokens_actual']}")
        print(f"extend: old_n_past={rt.session.n_past} new_prompt={len(ids)}", flush=True)
        t0 = time.time()
        wr = rt.collect_result(rt.generate(ids, SamplingParams(max_tokens=0, temperature=0), raw=True))
        wall = time.time() - t0
        print(json.dumps({"phase": "extend_warm_full", "old_n_past": 65408,
                          "new_n_past": rt.session.n_past, "wall_s": wall,
                          "prefill_s": wr.prefill_seconds, "reused_tokens": wr.reused_tokens}),
              flush=True)
        prefix = Path(args.state_out)
        rt.session.save(str(prefix) + ".lnrs")
        np.save(str(prefix) + ".features.npy", rt._spec_features)
        logits = (rt._spec_logits_cache if rt._spec_logits_valid and rt._spec_logits_cache is not None
                  else np.asarray(rt.session.last_logits(), dtype=np.float32).copy())
        np.save(str(prefix) + ".logits.npy", logits)
        (Path(str(prefix) + ".state.json")).write_text(json.dumps({
            "start": rt._spec_feat_start, "end": rt._spec_feat_end,
            "n_past": rt.session.n_past, "prompt_tokens": len(ids),
        }), encoding="utf-8")
        print("saved_state", str(prefix), flush=True)
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
