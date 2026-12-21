# Fixed long-context fixtures

These fixtures are generated deterministically by `scripts/bench_long_context.py`
(seed 20261222). They contain a synthetic multi-turn user/assistant history, a
needle (`最终记忆编号为 742619`) and a final question requesting an 80-line
numbered list. The final assistant prefix is continued with
`continue_final_message=true`.

| File | Context | Prompt tokens | Expected retrieval code | SHA256 |
|---|---:|---:|---|---|
| `fixture-65536.json` | 65536 | 65408 | `742619` | `d741ff3744d7cc1314eb18faf2bbf48de89a8dbb03280b5f0b5005d6fa00d908` |
| `fixture-131072.json` | 131072 | 130944 | `742619` | `a623bad9497fa71a01236bfa3f02dfed21f8a06b0b0fad9189e4209aadd0e87d` |

The 128K fixture is the 64K fixture extended before its final question with
additional deterministic turns (170 turns total; 64K has 85). Their tokenized
prompts share a 65341-token prefix, which is used for warm-state prefix
extension.

Acceptance protocol (see `docs/BENCHMARKS.md` for full details):

1. Warm from zero with multi-turn incremental prefill requests (`max_tokens=0`),
   save the LNRS KV, DFlash feature ring and prompt-end logits.
2. For 128K, load the 64K warm state, rewind to the shared prefix, evaluate only
   the inserted suffix and save the 128K state.
3. Start `start_server.bat --context ... --warm-state ... --draft-tokens 15`
   and issue one HTTP `/v1/chat/completions` request for the fixture with
   `max_tokens=128`, `temperature=0`, `continue_final_message=true`.
4. Measure client wall time of that final request only (warmup/state loading is
   excluded). The HTTP results were: 64K **11.911 s → 10.75 tok/s**, 128K
   **12.391 s → 10.33 tok/s**, both with `742619` present.

The approximate sparse global attention used for the final generation is
controlled by `LUONNOTAR_SPARSE_TAIL`/`LUONNOTAR_SPARSE_WINDOW` (defaults
128/4); `LUONNOTAR_NO_SPARSE_GLOBAL=1` restores dense global attention. This is
a targeted retrieval workload, not a claim of lossless quality on arbitrary
long documents.
