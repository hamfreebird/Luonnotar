# Strict real-chat end-to-end fixtures

`scripts/bench_real_chat.py` measures the user-perceived final-turn latency for a
new short user turn after a genuine multi-turn chat history. It does **not** use
`WARM_STATE`, `max_tokens=0`, or the benchmark-only retrieval-sparse attention.
The server is started normally with the default dense global KV path.

## Fixtures

Generated deterministically with seed 2026-12-22 from a Chinese multi-turn
question/answer bank. Every fixture starts inside the default chat template with
no user-supplied system message; `bench_real_chat.py` sends a normal prior turn
("请确认你已了解以上对话...") with real generated visible text, appends that
reply, and then sends three fixed user questions in sequence.

| File | Context | History turns | Initial prompt tokens (with Q1) | SHA256 |
|---|---:|---:|---:|---|
| `fixture-8k.json` | 8192 | 67 | 7157 | `35f7784648ebe5c93e7b66fc17d07aa10d5a7f4c0614e01d788f4377276a35a4` |
| `fixture-16k.json` | 16384 | 145 | 15351 | `6d8e4d3557e805e3cf0402aedce4b5fc867346b55592c52b46a266ce164add19` |
| `fixture-32k.json` | 32768 | 272 | 28601 | `3d2d56ab960c1488f694b13a8a2e27c85c413907d82c883b0029f0f62f177cc4` |
| `fixture-64k.json` | 65536 | 585 | 61332 | `8ef5b9d1a2b707d01163c3ca622b9ff0f3a6ce3a3e002dfc28a07298daa0fe56` |
| `fixture-128k.json` | 131072 | 1210 | 126912 | `da592e8cfb68f2c20ce3211b959843f22f6e3313e0f035177a178cb5baee0b13` |

User lowered the goal on 2026-12-22: **only 16K has a hard end-to-end target of
5 visible tok/s**; 8K is a new shortcut/config for reporting, and 32K/64K/128K
are legacy contexts without a hard requirement. 8K/16K fixtures reserve
`headroom_tokens=1024` (initial prompt 7157/15351 tokens); the older 32K/64K/128K
fixtures use headroom 4096.

The first question is “介绍一下你自己…”. The other fixed questions ask about
capabilities with examples and usage caveats, each requesting roughly 400
Chinese characters. `HEADROOM_TOKENS=4096` leaves room for prior-turn output,
three visible answers and reasoning; prompt tokens grow with each measured turn.

## Metrics

- Hard metric: `visible_tokens / wall_s`; visible tokens are counted by encoding
  the complete assistant `content` with the Muse tokenizer (no BOS).
- Reported separately: `usage.completion_tokens / wall_s` (includes hidden
  reasoning tokens) and estimated reasoning tokens.
- `wall_s` starts before the client sends the new user question and ends after
  the full response (or SSE `[DONE]` for streaming).
- `temperature=0`; the mode's request does not set `reasoning_effort` or
  `max_tokens`, so the final strategy defaults apply (`low`, default max 2048).
- The server-side default direct-answer system hint is part of the final
  defaults (explicit client system/developer messages suppress it).

## Initial strict baseline (2026-12-22)

32K non-stream, before the final direct-answer system hint was added:

- prior real turn: prompt 28593 tokens, prior wall 1076.5 s, reused 0, answer
  visible 4 Chinese characters; this warms the real history without WARM_STATE.
- Q1: prompt 28610, reused 28569, prefill 5.84 s, decode 188.96 s, wall
  **196.81 s**, usage completion 539,
  visible **212 tokens**, reasoning estimate 317 → **1.08 visible tok/s**.
- Target for 32K is 6 visible tok/s: the measured gap is ~5.6×.

Short-context original complaint reproduction (default old xhigh/max512 before
changes): wall **156.2 s**, completion 512, visible content **0 chars**. With
max_tokens=1024 stream: wall 411.2 s, first reasoning at 1.28 s, first visible
content at 287.0 s, completion 943, visible content 332 chars.

New defaults (low, system direct-answer hint, max 2048, fixed DFlash K=3, batch
threads 8) on the same short “介绍一下你自己” request: wall **50.1 s**, usage
completion 161, visible content 131 chars / **80 tokens** (~1.6 visible tok/s);
the response now completes with visible content instead of timing out in hidden
reasoning. This is still well below the strict targets.

These are baselines while optimization continues; `docs/BENCHMARKS.md` is the
authoritative current record.

## Latest 16K non-stream strict baseline (2026-12-22, new default)

Direct-channel default, DFlash off, full dense global KV, no WARM_STATE:

- genuine prior turn: prompt15388, prefill513.88 s, 3 visible chars (excluded).
- Q1: prompt15404, reused15361, wall72.44 s, visible165 tokens →2.278 tok/s.
- Q2: prompt15601, reused15570, wall71.65 s, visible162 tokens →2.261 tok/s.
- Q3: prompt15796, reused15764, wall73.70 s, visible165 tokens →2.239 tok/s.
- mean visible **2.259 tok/s**, usage-token 2.273 tok/s; target 5 tok/s.
- reasoning tokens 0 (direct user-recipient channel); answers ~260–298 Chinese chars.

## Latest 16K stream strict baseline (2026-12-22, new default)

Same single server warm flow (prior turn wall511.81s excluded). Q1/Q2/Q3:
walls 71.21/70.53/70.75s, visible tokens165/162/165, first visible content
4.79/4.24/4.40s, visible e2e **2.317/2.297/2.332 tok/s**, mean **2.315 tok/s**
(usage 2.329), reasoning=0. Saved in `results-16k-stream.json`.

## Latest 8K non-stream strict report (2026-12-22, report-only)

Same new default; prior turn222.09s excluded. Q1/Q2/Q3 walls69.85/96.04/71.18s,
visible tokens170/236/172, visible e2e2.434/2.457/2.416 tok/s, **mean2.436 tok/s**
(usage2.449), reasoning=0. Saved in `results-8k-nonstream.json`. 8K stream was
not run; 8K has no hard target.
