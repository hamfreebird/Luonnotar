"""Command line interface for Luonnotar."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .chat import ChatTemplateError
from .core import CoreError, core_version, default_cache_dir, ensure_prepared, find_core_dll
from .generation import GenerationResult
from .gguf_meta import read_gguf_metadata
from .runtime import LuonnotarRuntime, RuntimeOptions
from .sampling import SamplingParams
from .tokenizer import MuseTokenizer


def _find_default_gguf() -> Path | None:
    env = os.environ.get("LUONNOTAR_GGUF")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for base in (Path.cwd(), here.parent.parent.parent):
        try:
            candidates = [
                p for p in sorted(base.glob("*.gguf"))
                if "mmproj" not in p.name.lower() and "dflash" not in p.name.lower()
            ]
            if not candidates:
                # A GGUF-less warm start keeps only the metadata sidecar next
                # to the LNF1 cache (the large original GGUF may be removed).
                candidates = [
                    p.with_name(p.name[:-len(".meta.json")])
                    for p in sorted(base.glob("*.gguf.meta.json"))
                    if "mmproj" not in p.name.lower() and "dflash" not in p.name.lower()
                ]
        except OSError:
            candidates = []
        if len(candidates) == 1:
            return candidates[0]
    return None


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gguf", help="Muse Glimmer 1.5 30B INT4 Q4_K GGUF path (default: auto-detect in cwd/model dir, or LUONNOTAR_GGUF)")
    p.add_argument("--cache-dir", help="LNF1 cache directory (default: <gguf dir>/luonnotar-cache/<stem>)")
    p.add_argument("--context", type=int, default=131072, help="context size (tokens), default 131072 (128K)")
    p.add_argument("--threads", type=int, default=0, help="CPU worker threads (0 = auto: 8 on this 6C/12T machine)")
    p.add_argument("--force-prepare", action="store_true", help="rebuild the LNF1 cache even if it already exists")
    p.add_argument("--cpu-only", action="store_true", help="disable the SYCL GPU backend")
    p.add_argument("--gpu-budget-mb", type=int, default=None, help="VRAM budget for resident weights (default: 5600; falls back safely)")
    p.add_argument("--gpu-policy", choices=["layers", "rows"], default=None, help="GPU placement policy: whole layers/tensors (default) or row split")
    p.add_argument("--mmproj", help="vision projector GGUF (default: auto-detect mmproj-*.gguf next to the main GGUF)")
    p.add_argument("--image-max-tokens", type=int, default=4096, help="maximum merged visual tokens per image (default: 4096)")
    _dflash_env = os.environ.get("LUONNOTAR_DFLASH", "").strip().lower()
    p.add_argument("--dflash", action="store_true", default=bool(_dflash_env and _dflash_env not in ("0", "false", "no", "off")),
                   help="enable the optional DFlash-2 external drafter (default: off)")
    p.add_argument("--no-dflash", dest="dflash", action="store_false", help="disable DFlash and use ordinary decode")
    p.add_argument("--dflash-path", help="DFlash drafter GGUF (default: auto-detect dflash-*.gguf next to the main GGUF)")
    p.add_argument("--draft-tokens", type=int, default=3, help="DFlash draft proposals per round (1..15, default 3)")
    p.add_argument("--warm-state", help="restore a saved long-context warm state prefix (.lnrs/.features.npy/.logits.npy/.state.json)")


def _make_runtime(args: argparse.Namespace) -> LuonnotarRuntime:
    gguf = Path(args.gguf) if args.gguf else _find_default_gguf()
    if not gguf:
        raise SystemExit("no GGUF model found; pass --gguf or set LUONNOTAR_GGUF")
    t0 = time.perf_counter()
    runtime = LuonnotarRuntime(RuntimeOptions(
        gguf_path=str(gguf),
        cache_dir=args.cache_dir,
        context_size=args.context,
        threads=args.threads,
        force_prepare=args.force_prepare,
        cpu_only=args.cpu_only,
        gpu_budget_mb=args.gpu_budget_mb,
        gpu_policy=args.gpu_policy,
        mmproj_path=getattr(args, "mmproj", None),
        max_image_tokens=getattr(args, "image_max_tokens", 4096),
        dflash_path=getattr(args, "dflash_path", None),
        use_dflash=bool(getattr(args, "dflash", False)),
        dflash_draft_tokens=int(getattr(args, "draft_tokens", 7)),
    ))
    if getattr(args, "warm_state", None):
        runtime.load_warm_state(args.warm_state)
        print(f"[luonnotar] restored warm state: {args.warm_state} (n_past={runtime.session.n_past})",
              file=sys.stderr, flush=True)
    print(
        f"[luonnotar] loaded in {time.perf_counter()-t0:.2f}s; "
        f"ctx={runtime.context_size}; gpu={runtime.engine_info.get('gpu','') or 'disabled (CPU)'}",
        file=sys.stderr,
        flush=True,
    )
    return runtime


def _sampling_from_args(args: argparse.Namespace) -> SamplingParams:
    return SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop", action="append", default=[], help="stop string (repeatable)")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="low")
    p.add_argument("--show-reasoning", action="store_true", help="print reasoning_content deltas to stderr")


def _consume_stream(runtime: LuonnotarRuntime, events: Any, args: argparse.Namespace) -> GenerationResult:
    collected: list[dict[str, Any]] = []
    reasoning_started = False
    for event in events:
        collected.append(event)
        etype = event["type"]
        if etype == "content":
            sys.stdout.write(event["text"])
            sys.stdout.flush()
        elif etype == "reasoning" and getattr(args, "show_reasoning", False):
            if not reasoning_started:
                sys.stderr.write("\n[reasoning] ")
                reasoning_started = True
            sys.stderr.write(event["text"])
            sys.stderr.flush()
        elif etype == "tool_call":
            sys.stderr.write("\n[tool_call] " + json.dumps({
                "name": event["name"], "arguments": event["arguments"],
            }, ensure_ascii=False) + "\n")
            sys.stderr.flush()
    if reasoning_started:
        sys.stderr.write("\n[/reasoning]\n")
        sys.stderr.flush()
    result = runtime.collect_result(collected)
    sys.stdout.write("\n")
    sys.stdout.flush()
    tps = (result.completion_tokens / result.decode_seconds) if result.decode_seconds > 0 else 0.0
    sys.stderr.write(
        f"[luonnotar] prompt={result.prompt_tokens} reused={result.reused_tokens} "
        f"new={result.prompt_tokens - result.reused_tokens} completion={result.completion_tokens} "
        f"prefill={result.prefill_seconds:.2f}s decode={tps:.2f} tok/s "
        f"ttft={result.time_to_first_token if result.time_to_first_token is not None else 0:.2f}s "
        f"finish={result.finish_reason}\n"
    )
    sys.stderr.flush()
    return result


def cmd_prepare(args: argparse.Namespace) -> int:
    gguf = Path(args.gguf) if args.gguf else _find_default_gguf()
    if not gguf:
        print("no GGUF model found; pass --gguf", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    lnf = ensure_prepared(gguf, args.cache_dir, force=args.force)
    cache = lnf.parent
    print(f"prepared: {lnf} ({lnf.stat().st_size} bytes) in {time.perf_counter()-t0:.2f}s")
    print(f"cache dir: {cache}")
    if gguf.is_file():
        sidecar = Path(str(gguf) + ".meta.json")
        if not sidecar.is_file() or sidecar.stat().st_mtime < gguf.stat().st_mtime:
            sidecar.write_text(json.dumps(read_gguf_metadata(gguf), ensure_ascii=False), encoding="utf-8")
        print(f"metadata sidecar: {sidecar} ({sidecar.stat().st_size} bytes)")
        print("  keep this sidecar if you remove the original main GGUF; the LNF1 cache is still required")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    print(f"luonnotar {__version__}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    try:
        print(f"core DLL: {find_core_dll()}")
        print(f"core version: {core_version()}")
    except Exception as exc:
        print(f"core DLL: ERROR: {exc}")
    print(f"LUONNOTAR_GPU={os.environ.get('LUONNOTAR_GPU','<auto>')} "
          f"LUONNOTAR_GPU_BUDGET_MB={os.environ.get('LUONNOTAR_GPU_BUDGET_MB','<default>')} "
          f"LUONNOTAR_GPU_POLICY={os.environ.get('LUONNOTAR_GPU_POLICY','<default>')}")
    gguf = Path(args.gguf) if args.gguf else _find_default_gguf()
    if not gguf:
        print("GGUF: not found (pass --gguf)")
        return 0
    gguf = gguf.resolve()
    sidecar = Path(str(gguf) + ".meta.json")
    if gguf.is_file():
        print(f"GGUF: {gguf} ({gguf.stat().st_size} bytes)")
    else:
        print(f"GGUF: {gguf} (missing; expected for GGUF-less warm start)")
    if sidecar.is_file():
        print(f"metadata sidecar: {sidecar} ({sidecar.stat().st_size} bytes)")
    if not gguf.is_file() and not sidecar.is_file():
        print("GGUF metadata missing: restore the GGUF or its .gguf.meta.json sidecar", file=sys.stderr)
        return 1
    lnf = (Path(args.cache_dir).resolve() if args.cache_dir else default_cache_dir(gguf)) / "weights.lnf"
    print(f"LNF1 cache: {lnf} ({'present' if lnf.is_file() else 'not built yet'})")
    if lnf.is_file() and not args.no_load:
        try:
            t0 = time.perf_counter()
            rt = LuonnotarRuntime(RuntimeOptions(
                gguf_path=str(gguf), cache_dir=str(lnf.parent), context_size=16,
                cpu_only=args.cpu_only, gpu_budget_mb=args.gpu_budget_mb,
                gpu_policy=args.gpu_policy,
            ))
            print(f"engine: {json.dumps(rt.engine_info, ensure_ascii=False)}")
            print(f"engine probe: {time.perf_counter()-t0:.2f}s (context 16)")
            rt.close()
        except Exception as exc:
            print(f"engine probe failed: {exc}")
    return 0


def cmd_tokens(args: argparse.Namespace) -> int:
    gguf = Path(args.gguf) if args.gguf else _find_default_gguf()
    if not gguf:
        print("no GGUF model found; pass --gguf", file=sys.stderr)
        return 2
    tok = MuseTokenizer.from_gguf(gguf)
    text = args.text if args.text is not None else sys.stdin.read()
    ids = tok.encode(text, add_bos=not args.no_bos)
    print("ids:", ids)
    if args.tokens:
        print("tokens:", [tok.token_text(i) for i in ids])
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    runtime = _make_runtime(args)
    try:
        prompt = args.prompt if args.prompt is not None else sys.stdin.read()
        if not prompt:
            print("empty prompt", file=sys.stderr)
            return 2
        params = _sampling_from_args(args)
        if args.raw:
            prompt_ids = runtime.tokenizer.encode(prompt, add_bos=True)
        elif getattr(args, "image", None):
            images = [Path(x).expanduser().resolve() for x in args.image]
            for image in images:
                if not image.is_file():
                    print(f"image not found: {image}", file=sys.stderr)
                    return 2
            content = [{"type": "text", "text": prompt}]
            content.extend({"type": "image", "image_path": str(image)} for image in images)
            prompt_ids, emb, mask, layouts = runtime.prepare_chat_input(
                [{"role": "user", "content": content}], reasoning_effort=args.reasoning_effort
            )
            events = runtime.generate(
                prompt_ids, params, stop=args.stop, raw=False, mixed_embeddings=emb, use_embedding=mask
            )
            _consume_stream(runtime, events, args)
            return 0
        else:
            prompt_ids = runtime.encode_chat(
                [{"role": "user", "content": prompt}], reasoning_effort=args.reasoning_effort
            )
        events = runtime.generate(prompt_ids, params, stop=args.stop, raw=args.raw)
        _consume_stream(runtime, events, args)
        return 0
    finally:
        runtime.close()


def cmd_chat(args: argparse.Namespace) -> int:
    runtime = _make_runtime(args)
    messages: list[dict[str, Any]] = []
    session_base = Path(args.session).expanduser() if getattr(args, "session", None) else None
    messages_file = Path(str(session_base) + ".messages.json") if session_base else None
    kv_file = Path(str(session_base) + ".lnrs") if session_base else None
    if messages_file and messages_file.is_file():
        try:
            loaded = json.loads(messages_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                messages = loaded
                print(f"[luonnotar] loaded {len(messages)} messages from {messages_file}", file=sys.stderr)
        except Exception as exc:
            print(f"[luonnotar] warning: cannot read {messages_file}: {exc}", file=sys.stderr)
    if kv_file and kv_file.is_file():
        try:
            runtime.session.load(kv_file)
            print(f"[luonnotar] restored KV snapshot: n_past={runtime.session.n_past} ({kv_file})", file=sys.stderr)
        except Exception as exc:
            print(f"[luonnotar] warning: cannot restore KV snapshot ({exc}); will prefill from messages", file=sys.stderr)
            runtime.session.reset()

    def persist_session() -> None:
        if not session_base:
            return
        try:
            assert messages_file is not None and kv_file is not None
            messages_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = messages_file.with_name(messages_file.name + ".tmp")
            tmp.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, messages_file)
            runtime.session.save(kv_file)
            print(f"[luonnotar] session saved: {kv_file} ({kv_file.stat().st_size} bytes)", file=sys.stderr)
        except Exception as exc:
            print(f"[luonnotar] warning: session save failed: {exc}", file=sys.stderr)

    print(f"Luonnotar chat (ctx={runtime.context_size}). Commands: /exit /reset /effort <low|medium|high|xhigh>",
          file=sys.stderr)
    effort = args.reasoning_effort
    try:
        while True:
            try:
                text = input("\nyou> ")
            except EOFError:
                break
            if not text.strip():
                continue
            if text.strip() in ("/exit", "/quit"):
                break
            if text.strip() == "/reset":
                runtime.session.reset()
                messages.clear()
                if messages_file and messages_file.exists():
                    messages_file.unlink()
                if kv_file and kv_file.exists():
                    kv_file.unlink()
                print("[luonnotar] session reset", file=sys.stderr)
                continue
            if text.strip().startswith("/effort "):
                val = text.strip().split(None, 1)[1]
                if val in ("low", "medium", "high", "xhigh"):
                    effort = val
                    print(f"[luonnotar] reasoning_effort={effort}", file=sys.stderr)
                else:
                    print("[luonnotar] invalid effort", file=sys.stderr)
                continue
            messages.append({"role": "user", "content": text})
            print("assistant> ", end="", flush=True)
            params = _sampling_from_args(args)
            collected: list[dict[str, Any]] = []
            reasoning_started = False
            try:
                for event in runtime.generate_chat(
                    messages, params, reasoning_effort=effort, stop=args.stop
                ):
                    collected.append(event)
                    etype = event["type"]
                    if etype == "content":
                        sys.stdout.write(event["text"]); sys.stdout.flush()
                    elif etype == "reasoning" and args.show_reasoning:
                        if not reasoning_started:
                            sys.stderr.write("\n[reasoning] "); reasoning_started = True
                        sys.stderr.write(event["text"]); sys.stderr.flush()
                    elif etype == "tool_call":
                        sys.stderr.write("\n[tool_call] " + json.dumps({
                            "name": event["name"], "arguments": event["arguments"],
                        }, ensure_ascii=False) + "\n")
                if reasoning_started:
                    sys.stderr.write("\n[/reasoning]\n")
                result = runtime.collect_result(collected)
                print()
                tps = result.completion_tokens / result.decode_seconds if result.decode_seconds > 0 else 0.0
                print(
                    f"[luonnotar] prompt={result.prompt_tokens} reused={result.reused_tokens} "
                    f"new={result.prompt_tokens-result.reused_tokens} completion={result.completion_tokens} "
                    f"prefill={result.prefill_seconds:.2f}s decode={tps:.2f} tok/s finish={result.finish_reason}",
                    file=sys.stderr,
                )
                messages.append(result.assistant_message())
                persist_session()
            except (ChatTemplateError, CoreError, ValueError) as exc:
                print(f"\n[luonnotar error] {exc}", file=sys.stderr)
                if messages and messages[-1].get("role") == "user":
                    messages.pop()
        return 0
    finally:
        runtime.close()


def cmd_bench(args: argparse.Namespace) -> int:
    runtime = _make_runtime(args)
    try:
        prompt = args.prompt
        params = _sampling_from_args(args)
        if args.raw:
            prompt_ids = runtime.tokenizer.encode(prompt, add_bos=True)
        else:
            prompt_ids = runtime.encode_chat([{"role": "user", "content": prompt}],
                                              reasoning_effort=args.reasoning_effort)
        t0 = time.perf_counter()
        events = runtime.generate(prompt_ids, params, stop=args.stop, raw=args.raw)
        result = runtime.collect_result(events)
        wall = time.perf_counter() - t0
        print(json.dumps({
            "engine": runtime.engine_info,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "reused_tokens": result.reused_tokens,
            "prefill_seconds": result.prefill_seconds,
            "prefill_tok_s": (result.prompt_tokens - result.reused_tokens) / result.prefill_seconds
            if result.prefill_seconds > 0 else 0.0,
            "decode_seconds": result.decode_seconds,
            "decode_tok_s": result.completion_tokens / result.decode_seconds
            if result.decode_seconds > 0 else 0.0,
            "time_to_first_token": result.time_to_first_token,
            "wall_seconds": wall,
            "finish_reason": result.finish_reason,
            "content": result.content,
            "reasoning_content": result.reasoning_content,
            "tool_calls": result.tool_calls,
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        runtime.close()


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve
    runtime = _make_runtime(args)
    try:
        serve(runtime, host=args.host, port=args.port)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        runtime.close()


def cmd_serve_xestrata(args) -> int:
    """Launch the embedded XeStrata OpenAI-compatible text service."""
    from .xestrata_backend import find_source, prepare, run_prepared

    _cfg, cfg_path, cmd, env, state = prepare(
        gguf=args.gguf,
        source=args.source,
        runtime=args.runtime,
        python=args.python,
        state_dir=args.state_dir,
        tokenizer_dir=args.tokenizer_dir,
        model_name=args.model_name,
        context=args.context,
        host=args.host,
        port=args.port,
        resident_budget_gib=args.resident_budget_gib,
        kv_resident=args.kv_resident,
        kv=args.kv,
        prefill=args.prefill,
        spec=args.spec,
        qsa_indexer=args.qsa_indexer,
        draft=args.draft,
        pcie_frac=args.pcie_frac,
        prefill_cpu_share=args.prefill_cpu_share,
        family=args.family,
        extra_args=args.extra_engine_arg,
        mock=args.mock,
    )
    if args.dry_run:
        if cfg_path is not None:
            print(f"[luonnotar] XeStrata config: {cfg_path}")
        print("[luonnotar] " + " ".join(cmd))
        return 0
    print(
        f"[luonnotar] starting XeStrata OpenAI server on http://{args.host}:{args.port} "
        f"(state: {state})",
        flush=True,
    )
    return run_prepared(cmd, env, find_source(args.source))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="luonnotar", description="Arc A750-specialized Muse Glimmer 1.5 inference runtime")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="show runtime/GPU/model environment status")
    p.add_argument("--gguf")
    p.add_argument("--cache-dir")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--gpu-budget-mb", type=int)
    p.add_argument("--gpu-policy", choices=["layers", "rows"])
    p.add_argument("--no-load", action="store_true", help="do not instantiate the engine")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("prepare", help="build the lossless LNF1 weights cache (GGUF -> weights.lnf)")
    p.add_argument("--gguf")
    p.add_argument("--cache-dir")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("tokens", help="tokenize text and show ids/tokens")
    p.add_argument("--gguf")
    p.add_argument("--text")
    p.add_argument("--no-bos", action="store_true")
    p.add_argument("--tokens", action="store_true")
    p.set_defaults(func=cmd_tokens)

    for name, func, help_text in [
        ("run", cmd_run, "single prompt in -> streamed answer"),
        ("chat", cmd_chat, "interactive multi-turn chat with prefix-cache reuse"),
        ("bench", cmd_bench, "run a prompt and print timings/usage as JSON"),
    ]:
        p = sub.add_parser(name, help=help_text)
        _add_model_args(p)
        _add_sampling_args(p)
        if name in ("run", "bench"):
            if name == "bench":
                p.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is")
                p.add_argument("--raw", action="store_true", default=True, help="do not apply the chat template")
            else:
                p.add_argument("--prompt", help="prompt text (default: read stdin)")
                p.add_argument("--raw", action="store_true", help="do not apply the chat template")
        if name == "bench":
            p.set_defaults(raw=True)
        if name == "run":
            p.add_argument("--image", action="append", default=[], help="local image path for image QA (repeatable; chat mode)")
        if name == "chat":
            p.add_argument("--session", help="session file prefix; saves <prefix>.messages.json and <prefix>.lnrs after each turn")
        p.set_defaults(func=func)

    p = sub.add_parser("serve", help="minimal OpenAI-compatible local HTTP server")
    _add_model_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser(
        "serve-xestrata",
        help="OpenAI-compatible text service using the embedded XeStrata xe0.2.23-4 backend",
    )
    p.add_argument("--gguf", help="local GGUF model path (Inkling-2-mini)")
    p.add_argument("--name", dest="model_name", default="inkling-2-mini")
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--state-dir", help="config/tokenizer/log directory (default: .xestrata)")
    p.add_argument("--source", help="pinned XeStrata source tree")
    p.add_argument("--runtime", help="extracted XeStrata xe0.2.23-4 Windows runtime directory")
    p.add_argument("--python", help="Python interpreter for XeStrata's serve.server")
    p.add_argument("--tokenizer", dest="tokenizer_dir", help="prepared tokenizer directory")
    p.add_argument("--resident-budget-gib", type=float,
                   help="GiB of non-VRAM expert weights pinned in RAM (must cover all non-VRAM weights)")
    p.add_argument("--kv-resident", default="auto",
                   help="XeStrata --kv-resident value (auto, off, or a cell count)")
    p.add_argument("--kv", default="q4_0", help="XeStrata KV format override (default q4_0; Inkling loop uses FP16 KV)")
    p.add_argument("--qsa-indexer", help="external Inkling QSA indexer sidecar")
    p.add_argument("--draft", default="off", help="XeStrata drafting mode (default off for first service)")
    p.add_argument("--prefill", type=int, default=None,
                   help="XeStrata prompt chunk size (qwen4exp only; omit for Inkling)")
    p.add_argument("--spec", type=int, default=0, help="XeStrata speculative window size (default 0: off)")
    p.add_argument("--pcie-frac", type=float, default=1.0,
                   help="share of VRAM-tier expert misses moved over PCIe (default 1: no CPU expert compute)")
    p.add_argument("--prefill-cpu-share", type=float, default=0.0,
                   help="CPU pool share of prompt expert misses (default 0: all on GPU)")
    p.add_argument("--family", default="inkling", help="XeStrata family tag for config")
    p.add_argument("--extra-engine-arg", action="append", default=[],
                   help="additional literal XeStrata engine argument (repeatable)")
    p.add_argument("--dry-run", action="store_true",
                   help="prepare tokenizer/config and print the server command without starting")
    p.add_argument("--mock", action="store_true",
                   help="run XeStrata's scripted mock server to test the front end")
    p.set_defaults(func=cmd_serve_xestrata)
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[luonnotar] interrupted", file=sys.stderr)
        return 130
    except (CoreError, ChatTemplateError, ValueError, FileNotFoundError) as exc:
        print(f"[luonnotar error] {exc}", file=sys.stderr)
        return 1
