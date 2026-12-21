#!/usr/bin/env python
"""Config-file + CLI launcher for `python -m luonnotar serve`.

`start_server.bat` calls this helper. Values from server.conf are converted to
`serve` arguments, then a --preset (64k/128k) is applied, then the user's
original command-line arguments are appended so they win over both.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on", "enabled")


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


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--config", default=str(ROOT / "server.conf"))
    ap.add_argument("--preset", choices=("64k", "128k", ""), default=None)
    ns, passthrough = ap.parse_known_args(sys.argv[1:])
    help_requested = "-h" in passthrough or "--help" in passthrough
    if help_requested:
        print("start_server.bat [--config FILE] [--preset 64k|128k] [serve options ...]")
        print("  Values from server.conf are the defaults; --preset overrides CONTEXT;")
        print("  all extra options are passed to `python -m luonnotar serve` and override both.")
        print()
    cfg_path = Path(ns.config)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    cfg = load_config(cfg_path)
    args = config_args(cfg)
    preset = ns.preset if ns.preset is not None else cfg.get("PRESET", "").strip().lower()
    if preset == "64k":
        args.extend(["--context", "65536"])
    elif preset == "128k":
        args.extend(["--context", "131072"])
    elif preset and preset != "auto":
        raise SystemExit(f"invalid PRESET={preset!r}; use 64k, 128k, or auto")
    args.extend(passthrough)
    if help_requested:
        print("Effective config:", cfg_path)
        cmd = [sys.executable, "-m", "luonnotar", "serve", *args]
        return subprocess.call(cmd, cwd=str(ROOT))

    # Resolve model path relative to the repository root for clear diagnostics.
    gguf = ""
    for i, tok in enumerate(args):
        if tok == "--gguf" and i + 1 < len(args):
            gguf = args[i + 1]
    if gguf:
        gp = Path(gguf)
        if not gp.is_absolute():
            gp = (ROOT / gp).resolve()
            # Update the argument so the child does not resolve relative to a
            # different working directory.
            for i, tok in enumerate(args):
                if tok == "--gguf" and i + 1 < len(args):
                    args[i + 1] = str(gp)
        if not gp.is_file():
            print(f"[Luonnotar] main GGUF not found: {gp}", file=sys.stderr)
            print("[Luonnotar] edit server.conf GGUF=... or pass --gguf PATH", file=sys.stderr)
            return 1
    if "--cpu-only" not in args:
        dll = os.environ.get("LUONNOTAR_CORE_DLL", str(ROOT / "core" / "build" / "bin" / "luonnotar_core.dll"))
        if not Path(dll).is_file():
            print(f"[Luonnotar] core DLL not found: {dll}", file=sys.stderr)
            print("[Luonnotar] run scripts\\build_core.bat first or set LUONNOTAR_CORE_DLL", file=sys.stderr)
            return 1

    cmd = [sys.executable, "-m", "luonnotar", "serve", *args]
    try:
        return subprocess.call(cmd, cwd=str(ROOT))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
