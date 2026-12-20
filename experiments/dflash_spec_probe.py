"""Probe DFlash reference proposals against the real target verifier.

Uses the NumPy reference for the drafter and the C++ target engine for
capture/verification.  This is a correctness probe, not a speed path.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
REPO = r"D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar"
sys.path.insert(0, REPO)
os.environ.setdefault("LUONNOTAR_GPU", "1")
os.environ.setdefault("LUONNOTAR_GPU_BUDGET_MB", "3072")
os.environ.setdefault("LUONNOTAR_GPU_POLICY", "layers")
os.environ.setdefault("LUONNOTAR_XMX_PREFILL", "1")

from luonnotar.core import CoreEngine
from luonnotar.tokenizer import MuseTokenizer
from experiments.dflash_ref import MuseDFlashDraft

ROOT = r"D:\Dev\library-muse-glimmer-1.5-latest"
GGUF = ROOT + r"\model-ded20b3bb3e9.gguf"
LNF = ROOT + r"\luonnotar-cache\model-ded20b3bb3e9\weights.lnf"
DFLASH = ROOT + r"\dflash-f60ab6dee108.gguf"


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    prompt = sys.argv[3] if len(sys.argv) > 3 else "The capital of France is Paris. The capital of Germany is"
    tok = MuseTokenizer.from_gguf(GGUF)
    ids = tok.encode(prompt, add_bos=True)
    print("prompt tokens", len(ids), flush=True)
    e = CoreEngine.open(LNF, threads=8)
    s = e.session(256)
    baseline_s = e.session(256)
    try:
        cache = {}

        def embedding_fn(tokens):
            rows = []
            for t in tokens:
                t = int(t)
                if t not in cache:
                    cache[t] = e.embedding_row(t).copy()
                rows.append(cache[t])
            return np.stack(rows).astype(np.float32)

        def lm_head_fn(mask_hidden):
            rows = [s.lm_head_hidden(np.asarray(h, dtype=np.float32)) for h in mask_hidden]
            return np.stack(rows).astype(np.float32)

        t0 = time.time()
        draft = MuseDFlashDraft(DFLASH)
        print("draft loaded", round(time.time() - t0, 2), "s", flush=True)

        # Greedy reference generation by ordinary one-token-at-a-time target evaluation.
        baseline_s.eval(ids)
        baseline_out = []
        for _ in range(n):
            nxt = int(np.argmax(baseline_s.last_logits()))
            baseline_out.append(nxt)
            baseline_s.eval([nxt])
        print("baseline", repr(tok.decode(baseline_out)), flush=True)

        # Target prompt capture + draft context materialization.
        t0 = time.time()
        features = s.eval_capture(ids)  # [T,5,H]
        ctx = features.reshape(features.shape[0], -1)
        t1 = time.time()
        draft.update_context(ctx, base_pos=0)
        print("prompt capture", round(t1 - t0, 2), "s; draft ctx update", round(time.time() - t1, 2), "s", flush=True)

        # First generated token is the anchor (target draw from prompt logits).
        anchor = int(np.argmax(s.last_logits()))
        outputs = [anchor]
        stats = []
        t_round = time.time()
        while len(outputs) < n:
            old_n = s.n_past
            t0 = time.time()
            pr = draft.propose(anchor, K=k, lm_head_fn=lm_head_fn, embedding_fn=embedding_fn)
            draft_sec = time.time() - t0
            proposals = list(pr)
            assert len(proposals) == k, (proposals, k)
            t1 = time.time()
            logits, f = s.eval_all([anchor] + proposals, return_features=True)
            verify_sec = time.time() - t1
            # Greedy verification: committed tokens are the target argmax draws.
            accepted = 0
            emitted = []
            for i in range(k):
                target_token = int(np.argmax(logits[i]))
                if target_token == proposals[i]:
                    accepted += 1
                    emitted.append(proposals[i])
                else:
                    emitted.append(target_token)
                    break
            else:
                emitted.append(int(np.argmax(logits[k])))
            commit_inputs = 1 + accepted
            new_n = old_n + commit_inputs
            s.rewind(new_n)
            # Committed target input rows: anchor + accepted proposals.
            committed_feats = f[:commit_inputs]
            draft.update_context(committed_feats.reshape(commit_inputs, -1), base_pos=old_n)
            outputs.extend(emitted[: max(0, n - len(outputs))])
            anchor = emitted[-1]
            stats.append((k, accepted, draft_sec, verify_sec))
            print("round: K", k, "accepted", accepted, "emitted", emitted, "draft_s", round(draft_sec, 2), "verify_s", round(verify_sec, 2), "n_past", s.n_past, flush=True)
        print("spec output", repr(tok.decode(outputs)), flush=True)
        print("match", outputs[:n] == baseline_out[:n], "outputs", outputs[:n], "baseline", baseline_out)
        print("stats", stats, "total rounds sec", round(time.time() - t_round, 2))
    finally:
        baseline_s.close()
        s.close()
        e.close()


if __name__ == "__main__":
    main()
