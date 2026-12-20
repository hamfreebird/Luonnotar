"""Compare DFlash unary-score conventions by real target acceptance."""
from __future__ import annotations
import os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
REPO = r"D:\Dev\library-muse-glimmer-1.5-latest\Luonnotar"
sys.path.insert(0, REPO)
os.environ.setdefault("LUONNOTAR_GPU", "1")
os.environ.setdefault("LUONNOTAR_GPU_BUDGET_MB", "3072")
os.environ.setdefault("LUONNOTAR_GPU_POLICY", "layers")
from luonnotar.core import CoreEngine
from luonnotar.tokenizer import MuseTokenizer
from experiments.dflash_ref import MuseDFlashDraft
ROOT = r"D:\Dev\library-muse-glimmer-1.5-latest"
tok = MuseTokenizer.from_gguf(ROOT + r"\model-ded20b3bb3e9.gguf")
ids = tok.encode("The capital of France is Paris. The capital of Germany is", add_bos=True)
e = CoreEngine.open(ROOT + r"\luonnotar-cache\model-ded20b3bb3e9\weights.lnf", threads=8)
embcache = {}
def embedding_fn(tokens):
    rows=[]
    for t in tokens:
        t=int(t)
        if t not in embcache: embcache[t]=e.embedding_row(t).copy()
        rows.append(embcache[t])
    return np.stack(rows).astype(np.float32)

# prompt features shared across modes
prep = e.session(256)
try:
    feats = prep.eval_capture(ids)
    ctx = feats.reshape(feats.shape[0], -1)
finally:
    prep.close()
print("prompt features ready", ctx.shape, flush=True)

draft = MuseDFlashDraft(ROOT + r"\dflash-f60ab6dee108.gguf")
mul = 0.1961161345243454
modes = ["final", "raw", "scaled", "softcap"]
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
K = int(sys.argv[2]) if len(sys.argv) > 2 else 15
for mode in modes:
    s = e.session(256)
    try:
        s.eval_capture(ids)
        # callback returns raw pre-multiplier logits (invert target final logits)
        def lm_head_fn(mask_hidden):
            rows=[]
            for h in mask_hidden:
                y = s.lm_head_hidden(np.asarray(h, dtype=np.float32))
                raw = (20.0 / mul) * np.arctanh(np.clip(y / 20.0, -0.9999999, 0.9999999))
                rows.append(raw.astype(np.float32))
            return np.stack(rows)
        if mode == "final":
            us, uc = mul, 20.0
        elif mode == "raw":
            us, uc = 1.0, None
        elif mode == "scaled":
            us, uc = mul, None
        else:
            us, uc = 1.0, 20.0
        draft.reset()
        draft.unary_scale = us
        draft.unary_softcap = uc
        t0=time.time(); draft.update_context(ctx, base_pos=0); print("mode", mode, "ctx_update", round(time.time()-t0,2), flush=True)
        anchor = int(np.argmax(s.last_logits()))
        outputs=[anchor]; accept=0; proposed=0; rounds_done=0
        for _ in range(rounds):
            old_n = s.n_past
            pr = draft.propose(anchor, K=K, lm_head_fn=lm_head_fn, embedding_fn=embedding_fn)
            props=list(pr); t0=time.time()
            lg, f = s.eval_all([anchor]+props, return_features=True)
            verify_s=time.time()-t0
            a=0; emitted=[]
            for i in range(K):
                tgt=int(np.argmax(lg[i]))
                if tgt==props[i]:
                    a+=1; emitted.append(tgt)
                else:
                    emitted.append(tgt); break
            else:
                emitted.append(int(np.argmax(lg[K])))
            s.rewind(old_n+1+a)
            draft.update_context(f[:1+a].reshape(1+a,-1), base_pos=old_n)
            accept+=a; proposed+=K; rounds_done+=1; outputs.extend(emitted); anchor=emitted[-1]
            print(" ", mode, "round", rounds_done, "accepted", a, "emitted", len(emitted), "verify_s", round(verify_s,2), flush=True)
        print("MODE_RESULT", mode, "accepted", accept, "/", proposed, "accept_avg", round(accept/rounds_done,2), "outputs", len(outputs), flush=True)
    finally:
        s.close()
e.close()
