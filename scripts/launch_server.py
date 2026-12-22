#!/usr/bin/env python
"""Config-file + CLI launcher for `python -m luonnotar serve`.

The workspace-root `start_server.bat` (kept outside the repo) calls this helper. Values from server.conf are converted to
`serve` arguments, then a --preset (32k/64k/128k) is applied, then the user's
original command-line arguments are appended so they win over both.

Detailed startup diagnostics are printed before the server process starts.
Prompt/response contents are never logged by default; set
LUONNOTAR_LOG_CONTENT=1 to opt in to content logging in the HTTP service.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESETS = {"8k": "8192", "16k": "16384", "32k": "32768", "64k": "65536", "128k": "131072"}


def _bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on", "enabled")


def _fmt_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{n} B"


def _arg_value(args: list[str], flag: str) -> str:
    value = ""
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            value = args[i + 1]
    return value


def _last_switch(args: list[str], enabled: str, disabled: str) -> bool:
    enabled_pos = max((i for i, t in enumerate(args) if t == enabled), default=-1)
    disabled_pos = max((i for i, t in enumerate(args) if t == disabled), default=-1)
    return enabled_pos > disabled_pos


def load_config(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not path.is_file():
        return cfg
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if "=" not in line:
            raise SystemExit(f"{path}:{lineno}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip().upper()
        value = value.strip().strip('"')
        cfg[key] = value
    return cfg


def config_args(cfg: dict[str, str]) -> list[str]:
    args: list[str] = []
    mapping = {
        "GGUF": "--gguf",
        "CACHE_DIR": "--cache-dir",
        "MMPROJ": "--mmproj",
        "DFLASH_PATH": "--dflash-path",
        "HOST": "--host",
        "PORT": "--port",
        "CONTEXT": "--context",
        "THREADS": "--threads",
        "GPU_BUDGET_MB": "--gpu-budget-mb",
        "GPU_POLICY": "--gpu-policy",
        "DRAFT_TOKENS": "--draft-tokens",
        "IMAGE_MAX_TOKENS": "--image-max-tokens",
        "WARM_STATE": "--warm-state",
    }
    for key, flag in mapping.items():
        value = cfg.get(key, "")
        if value:
            args.extend([flag, value])
    dflash = cfg.get("DFLASH_ENABLED", "auto").strip().lower()
    if dflash in ("0", "false", "no", "off", "disabled"):
        args.append("--no-dflash")
    elif dflash in ("1", "true", "yes", "on", "enabled"):
        args.append("--dflash")
    if _bool(cfg.get("CPU_ONLY", "0")):
        args.append("--cpu-only")
    if _bool(cfg.get("FORCE_PREPARE", "0")):
        args.append("--force-prepare")
    return args


def _resolve_path_args(args: list[str]) -> None:
    for flag in ("--gguf", "--cache-dir", "--mmproj", "--dflash-path", "--warm-state"):
        for i, tok in enumerate(args):
            if tok == flag and i + 1 < len(args):
                raw = args[i + 1]
                if not raw:
                    continue
                p = Path(raw)
                if not p.is_absolute():
                    p = (ROOT / p).resolve()
                args[i + 1] = str(p)


def _print_file(label: str, path: Path, *, missing: str = "missing") -> bool:
    if path.is_file():
        print(f"[Luonnotar] {label}: {path} ({_fmt_bytes(path.stat().st_size)})", flush=True)
        return True
    print(f"[Luonnotar] {label}: {path} ({missing})", flush=True)
    return False


def _print_effective_config(args: list[str]) -> None:
    gguf = _arg_value(args, "--gguf")
    context = _arg_value(args, "--context") or "default"
    print("[Luonnotar] ---------------- effective configuration ----------------", flush=True)
    print(f"[Luonnotar] context={context} host={_arg_value(args, '--host') or 'default'} "
          f"port={_arg_value(args, '--port') or 'default'} "
          f"threads={_arg_value(args, '--threads') or 'auto'} "
          f"draft_tokens={_arg_value(args, '--draft-tokens') or 'default'} "
          f"gpu_budget_mb={_arg_value(args, '--gpu-budget-mb') or 'default'} "
          f"gpu_policy={_arg_value(args, '--gpu-policy') or 'default'} "
          f"cpu_only={_last_switch(args, '--cpu-only', '--never')}", flush=True)
    for key in ("LUONNOTAR_GPU", "LUONNOTAR_GPU_BUDGET_MB", "LUONNOTAR_GPU_POLICY",
                "LUONNOTAR_SPARSE_TAIL", "LUONNOTAR_SPARSE_WINDOW",
                "LUONNOTAR_NO_SPARSE_GLOBAL", "LUONNOTAR_LOG_CONTENT"):
        if key in os.environ:
            print(f"[Luonnotar] env {key}={os.environ[key]}", flush=True)
    if gguf:
        gp = Path(gguf)
        meta = Path(str(gp) + ".meta.json")
        print(f"[Luonnotar] main model path: {gp}", flush=True)
        has_gguf = _print_file("  original GGUF", gp)
        has_meta = _print_file("  metadata sidecar", meta)
        cache_raw = _arg_value(args, "--cache-dir")
        cache = Path(cache_raw) if cache_raw else gp.parent / "luonnotar-cache" / gp.stem
        lnf = cache / "weights.lnf"
        has_lnf = _print_file("  LNF1 weights", lnf)
        if not has_gguf and not has_meta:
            print("[Luonnotar] ERROR: neither the main GGUF nor its .gguf.meta.json sidecar exists.", file=sys.stderr)
        elif not has_gguf and not has_lnf:
            print("[Luonnotar] ERROR: main GGUF is absent and the LNF1 cache is missing; cannot prefill weights.", file=sys.stderr)
        elif has_gguf and not has_lnf:
            print("[Luonnotar] NOTE: LNF1 cache is missing; first startup will run GGUF -> LNF1 preparation.", flush=True)
        elif not has_gguf and has_meta and has_lnf:
            print("[Luonnotar] weight mode: GGUF-less warm start (metadata sidecar + existing LNF1).", flush=True)
    dflash_enabled = _last_switch(args, "--dflash", "--no-dflash")
    # Without an explicit --dflash switch the CLI auto-enables DFlash.
    if "--dflash" not in args and "--no-dflash" not in args:
        dflash_enabled = True
    dpath_raw = _arg_value(args, "--dflash-path")
    dpath = Path(dpath_raw) if dpath_raw else None
    if dpath is None and gguf:
        cands = sorted(p for p in Path(gguf).parent.glob("*.gguf") if "dflash" in p.name.lower())
        dpath = cands[0] if cands else None
    if dflash_enabled:
        if dpath is not None:
            _print_file("DFlash drafter GGUF", dpath)
        else:
            print("[Luonnotar] DFlash drafter GGUF: not found (auto mode may disable DFlash).", flush=True)
    else:
        print("[Luonnotar] DFlash drafter: disabled (--no-dflash).", flush=True)
    mpath_raw = _arg_value(args, "--mmproj")
    mpath = Path(mpath_raw) if mpath_raw else None
    if mpath is None and gguf:
        cands = sorted(p for p in Path(gguf).parent.glob("mmproj*.gguf"))
        mpath = cands[0] if cands else None
    if mpath is not None:
        _print_file("vision projector (mmproj) GGUF", mpath)
    else:
        print("[Luonnotar] vision projector GGUF: not found (text-only; image input unavailable).", flush=True)
    warm = _arg_value(args, "--warm-state")
    if warm:
        print(f"[Luonnotar] warm state prefix: {warm}", flush=True)
        missing = []
        for suffix in (".lnrs", ".features.npy", ".logits.npy", ".state.json"):
            if not _print_file(f"  warm file{suffix}", Path(warm + suffix)):
                missing.append(suffix)
        if missing:
            print(f"[Luonnotar] ERROR: warm state is missing files: {', '.join(missing)}", file=sys.stderr)
    else:
        print("[Luonnotar] warm state: not configured (cold prefill will be used).", flush=True)
    print("[Luonnotar] effective serve arguments: " + subprocess.list2cmdline(args), flush=True)
    print("[Luonnotar] content logging: " +
          ("ENABLED via LUONNOTAR_LOG_CONTENT (prompts/responses will be written to stderr)"
           if _bool(os.environ.get("LUONNOTAR_LOG_CONTENT", "")) else "disabled (metadata/usage only)"),
          flush=True)
    print("[Luonnotar] ---------------------------------------------------------", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", default=str(ROOT / "server.conf"))
    ap.add_argument("--preset", choices=("8k", "16k", "32k", "64k", "128k", ""), default=None)
    ns, passthrough = ap.parse_known_args(sys.argv[1:])
    help_requested = "-h" in passthrough or "--help" in passthrough
    if help_requested:
        print("start_server.bat [--config FILE] [--preset 8k|16k|32k|64k|128k] [serve options ...]")
        print("  Launchers live in the workspace root (parent of the Luonnotar repository).")
        print("  Values from server.conf are the defaults; --preset overrides CONTEXT;")
        print("  all extra options are passed to `python -m luonnotar serve` and override both.")
        print("  Shortcut entry points: start_8k.bat, start_16k.bat, start_32k.bat, start_64k.bat, start_128k.bat.")
        print("  Set LUONNOTAR_LOG_CONTENT=1 only when you explicitly want prompt/response text in logs.")
        print()
    cfg_path = Path(ns.config)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    cfg = load_config(cfg_path)
    args = config_args(cfg)
    preset = ns.preset if ns.preset is not None else cfg.get("PRESET", "").strip().lower()
    if preset in PRESETS:
        args.extend(["--context", PRESETS[preset]])
    elif preset and preset != "auto":
        raise SystemExit(f"invalid PRESET={preset!r}; use 8k, 16k, 32k, 64k, 128k, or auto")
    args.extend(passthrough)
    if help_requested:
        print("Effective config:", cfg_path)
        cmd = [sys.executable, "-m", "luonnotar", "serve", *args]
        return subprocess.call(cmd, cwd=str(ROOT))

    _resolve_path_args(args)
    print(f"[Luonnotar] launcher: python={sys.executable} ({sys.version.split()[0]}) "
          f"cwd={ROOT} config={cfg_path} preset={preset or 'auto'}", flush=True)
    _print_effective_config(args)

    # Immediate, explicit validation before spawning the long-running child.
    gguf = _arg_value(args, "--gguf")
    if not gguf:
        print("[Luonnotar] ERROR: no main model configured. Set GGUF=... in server.conf or pass --gguf PATH.",
              file=sys.stderr)
        return 1
    gp = Path(gguf)
    meta = Path(str(gp) + ".meta.json")
    cache_raw = _arg_value(args, "--cache-dir")
    cache = Path(cache_raw) if cache_raw else gp.parent / "luonnotar-cache" / gp.stem
    lnf = cache / "weights.lnf"
    if not gp.is_file() and not meta.is_file():
        print("[Luonnotar] ERROR: main GGUF and metadata sidecar not found; edit server.conf GGUF=... or pass --gguf PATH.",
              file=sys.stderr)
        return 1
    if not gp.is_file() and not lnf.is_file():
        print("[Luonnotar] ERROR: main GGUF is absent and the LNF1 cache is missing; restore the GGUF once to rebuild the cache.",
              file=sys.stderr)
        return 1
    warm = _arg_value(args, "--warm-state")
    if warm:
        miss = [s for s in (".lnrs", ".features.npy", ".logits.npy", ".state.json") if not Path(warm + s).is_file()]
        if miss:
            print(f"[Luonnotar] ERROR: warm state prefix {warm!r} is missing {', '.join(miss)}.", file=sys.stderr)
            return 1
    if "--cpu-only" not in args:
        dll = os.environ.get("LUONNOTAR_CORE_DLL", str(ROOT / "core" / "build" / "bin" / "luonnotar_core.dll"))
        if not Path(dll).is_file():
            print(f"[Luonnotar] ERROR: core DLL not found: {dll}", file=sys.stderr)
            print("[Luonnotar] run scripts\\build_core.bat first or set LUONNOTAR_CORE_DLL", file=sys.stderr)
            return 1
        print(f"[Luonnotar] core DLL: {dll} ({_fmt_bytes(Path(dll).stat().st_size)})", flush=True)

    cmd = [sys.executable, "-m", "luonnotar", "serve", *args]
    print("[Luonnotar] launching server; Ctrl+C to stop...", flush=True)
    t0 = time.perf_counter()
    try:
        rc = subprocess.call(cmd, cwd=str(ROOT))
    except KeyboardInterrupt:
        rc = 130
    print(f"[Luonnotar] server process exited rc={rc} after {time.perf_counter() - t0:.2f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
