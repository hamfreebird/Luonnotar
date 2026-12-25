"""XeStrata backend bridge for Luonnotar.

Luonnotar's 2026-12-25 direction reuses the pinned XeStrata xe0.2.23-4 engine
as the default backend.  This module builds a XeStrata run config for a local
GGUF, prepares its tokenizer with XeStrata's own tools, and launches the
upstream OpenAI-compatible text server (`serve.server`) with the pinned
source tree.  It does not import the legacy Luonnotar C++ runtime.

The runtime engine binaries are not committed.  Point the launcher at a
matching XeStrata release directory with ``--runtime DIR`` or
``LUONNOTAR_XESTRATA_RUNTIME``.  The directory must contain
``app/engine/xestrata-engine.exe`` and optionally ``python/python.exe`` (the
packaged Python is used when present).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

XESTRATA_VERSION = "xe0.2.23-4"
RELEASE_DIRNAME = "XeStrata-0.2.23-4-windows-x64"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _first_existing(candidates: Iterable[Path], marker: str) -> Path | None:
    for cand in candidates:
        if not cand:
            continue
        try:
            p = Path(cand).expanduser()
        except (TypeError, ValueError):
            continue
        if not p.is_absolute():
            p = (Path.cwd() / p)
        if (p / marker).exists():
            return p.resolve()
    return None


def find_source(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate the pinned XeStrata source tree."""
    vals: list[Path] = []
    if explicit:
        vals.append(Path(explicit))
    env = os.environ.get("LUONNOTAR_XESTRATA_SOURCE")
    if env:
        vals.append(Path(env))
    repo = _repo_root()
    vals += [
        repo / "third_party" / "XeStrata-xe0.2.23-4",
        repo / "MoE" / "vendor" / "XeStrata" / "XeStrata-xe0.2.23-4",
        repo.parent / "XeStrata-xe0.2.23-4",
        Path(r"D:\Dev\Luonnotar\XeStrata-xe0.2.23-4"),
    ]
    found = _first_existing(vals, "serve/server.py")
    if found is None:
        raise FileNotFoundError(
            "XeStrata source not found (need serve/server.py); pass --source DIR"
        )
    return found


def find_runtime(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Locate the extracted xe0.2.23-4 Windows runtime release."""
    vals: list[Path] = []
    if explicit:
        vals.append(Path(explicit))
    env = os.environ.get("LUONNOTAR_XESTRATA_RUNTIME")
    if env:
        vals.append(Path(env))
    repo = _repo_root()
    vals += [
        repo / "MoE" / "vendor" / "xestrata-runtime" / RELEASE_DIRNAME,
        repo / "MoE" / "vendor" / "xestrata-win" / RELEASE_DIRNAME,
        repo / "MoE" / "vendor" / "XeStrata" / RELEASE_DIRNAME,
        repo.parent / "external" / "XeStrata-win" / "extracted" / RELEASE_DIRNAME,
        Path(r"D:\Dev\Luonnotar\external\XeStrata-win\extracted") / RELEASE_DIRNAME,
    ]
    found = _first_existing(vals, Path("app") / "engine" / "xestrata-engine.exe")
    if found is None:
        raise FileNotFoundError(
            "XeStrata runtime not found (need app/engine/xestrata-engine.exe); pass --runtime DIR"
        )
    return found


def engine_exe(runtime: str | os.PathLike[str] | None = None) -> Path:
    override = os.environ.get("LUONNOTAR_XESTRATA_ENGINE")
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"LUONNOTAR_XESTRATA_ENGINE is not a file: {p}")
    return find_runtime(runtime) / "app" / "engine" / "xestrata-engine.exe"


def runtime_python(runtime: str | os.PathLike[str] | None = None) -> Path:
    override = os.environ.get("LUONNOTAR_XESTRATA_PYTHON")
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"LUONNOTAR_XESTRATA_PYTHON is not a file: {p}")
    p = find_runtime(runtime) / "python" / "python.exe"
    if not p.is_file():
        raise FileNotFoundError(
            f"XeStrata packaged Python not found at {p}; pass --python EXE or use --mock"
        )
    return p


def build_engine_args(
    gguf: str | os.PathLike[str],
    *,
    context: int = 262144,
    resident_experts: bool = True,
    resident_budget_gib: float | None = None,
    kv_resident: str | None = "auto",
    kv: str | None = "q4_0",
    prefill: int | None = None,
    spec: int | None = 0,
    qsa_indexer: str | os.PathLike[str] | None = None,
    draft: str = "off",
    pcie_frac: float | None = 1.0,
    prefill_cpu_share: float | None = 0.0,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the native engine arguments for an Inkling GGUF.

    ``--resident-experts`` / ``--resident-budget-gib`` plus no
    ``--mmap-experts`` are the configuration needed to keep non-VRAM weights
    in RAM instead of reading them from disk.  ``--kv-resident auto`` keeps
    the attention cells that do not fit VRAM in RAM; it never streams them
    from SSD.
    """
    gguf = Path(gguf).expanduser().resolve()
    args = ["--native", str(gguf), "--max-context", str(int(context))]
    if resident_experts:
        args += ["--resident-experts"]
        if resident_budget_gib is not None:
            args += ["--resident-budget-gib", f"{float(resident_budget_gib):g}"]
    if kv_resident is not None:
        args += ["--kv-resident", str(kv_resident)]
    if kv:
        args += ["--kv", str(kv)]
    if prefill is not None:
        args += ["--prefill", str(int(prefill))]
    if spec is not None:
        args += ["--spec", str(int(spec))]
    if qsa_indexer:
        args += ["--qsa-indexer", str(Path(qsa_indexer).expanduser().resolve()), "--qsa", "on"]
    if draft:
        args += ["--draft", str(draft)]
    # The user's requirement is that per-token active experts and dense head
    # weights run in VRAM while the inactive experts stay in RAM.  These two
    # upstream switches keep expert work on the GPU: --pcie-frac 1 moves every
    # VRAM-tier miss over PCIe instead of letting the CPU pool compute it, and
    # --prefill-cpu-share 0 does the same for prompt chunks.  They do not make
    # the inactive experts read from SSD; --resident-experts handles that.
    if pcie_frac is not None:
        args += ["--pcie-frac", f"{float(pcie_frac):g}"]
    if prefill_cpu_share is not None:
        args += ["--prefill-cpu-share", f"{float(prefill_cpu_share):g}"]
    # Inkling-2-mini's loop engine stores its global KV in FP16 and does not
    # implement the generic --kv-resident path.  The 256K working set on this
    # 8GB/32GB machine therefore uses the opt-in Elastic KV planner and keeps
    # only its hot prefix in VRAM; the rest goes to host RAM.  The planner
    # reports Tier2 (NVMe SSD) = 0 tok with the settings below.
    #   --prompt-chunk 128 limits the optional prompt lend region to 35 slots
    #   (0.18 GiB, all backed in RAM), --adapt-every 0 removes the ~0.76 GiB exchange
    #   buffer when RAM is needed for the KV host tier, and the 0 MiB
    #   conversation cache leaves RAM for weights/KV.
    args += [
        "--conversation-cache-mib", "0",
        "--prompt-chunk", "128",
        "--adapt-every", "0",
        "--adapt-swaps", "0",
    ]
    args += [str(a) for a in extra_args]
    return args


def ensure_tokenizer(
    source: Path,
    python: Path,
    gguf: Path,
    state_dir: Path,
    tokenizer_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Return the directory holding XeStrata's tokenizer files.

    XeStrata's server expects a directory containing ``vocab.json`` or
    ``tokenizer.json``.  Its own ``tools/strata_tokenizer.py`` extracts that
    from a GGUF.  The output is cached under the state directory.
    """
    if tokenizer_dir:
        p = Path(tokenizer_dir).expanduser().resolve()
        if not ((p / "vocab.json").exists() or (p / "tokenizer.json").exists()):
            raise FileNotFoundError(f"tokenizer directory has no vocab.json/tokenizer.json: {p}")
        return p
    tok = state_dir / "tokenizer"
    if (tok / "vocab.json").exists() or (tok / "tokenizer.json").exists():
        return tok
    out_parent = state_dir / "tokenizer-build"
    out_parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(python),
        str(source / "tools" / "strata_tokenizer.py"),
        "--gguf", str(gguf),
        "--out", str(out_parent),
    ]
    subprocess.run(cmd, cwd=str(source), check=True)
    if (out_parent / "tokenizer" / "vocab.json").exists() or (out_parent / "tokenizer" / "tokenizer.json").exists():
        return out_parent / "tokenizer"
    if (out_parent / "vocab.json").exists() or (out_parent / "tokenizer.json").exists():
        return out_parent
    raise FileNotFoundError(f"XeStrata tokenizer extraction produced no vocabulary under {out_parent}")


def build_config(
    *,
    gguf: Path,
    tokenizer_dir: Path,
    engine: Path,
    model_name: str = "inkling-2-mini",
    context: int = 262144,
    host: str = "127.0.0.1",
    port: int = 8095,
    state_dir: Path,
    resident_budget_gib: float | None = None,
    kv_resident: str | None = "auto",
    kv: str | None = None,
    prefill: int | None = None,
    spec: int | None = 0,
    qsa_indexer: str | os.PathLike[str] | None = None,
    draft: str = "off",
    pcie_frac: float | None = 1.0,
    prefill_cpu_share: float | None = 0.0,
    extra_args: Sequence[str] = (),
    family: str = "inkling",
) -> dict:
    args = build_engine_args(
        gguf,
        context=context,
        resident_budget_gib=resident_budget_gib,
        kv_resident=kv_resident,
        kv=kv,
        prefill=prefill,
        spec=spec,
        qsa_indexer=qsa_indexer,
        draft=draft,
        pcie_frac=pcie_frac,
        prefill_cpu_share=prefill_cpu_share,
        extra_args=extra_args,
    )
    return {
        "exe": str(engine),
        "args": args,
        "cwd": str(engine.parent),
        "tokenizer": str(tokenizer_dir),
        "model_name": model_name,
        "family": family,
        "host": host,
        "port": int(port),
        "log": str(state_dir / f"xestrata-{_slug(model_name)}.log"),
    }


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-").lower()
    return s or "model"


def server_command(
    source: Path,
    python: Path,
    config_path: Path | None,
    *,
    host: str,
    port: int,
    mock: bool = False,
) -> list[str]:
    base = [str(python), "-m", "serve.server"]
    if mock:
        return base + ["--engine", "mock", "--host", host, "--port", str(int(port))]
    if config_path is None:
        raise ValueError("config_path is required for the real XeStrata engine")
    return base + [
        "--engine", "xestrata", "--config", str(config_path),
        "--host", host, "--port", str(int(port)),
    ]


def server_environment(state_dir: Path) -> dict[str, str]:
    """Environment for XeStrata's server.

    XeStrata's server checks a writable temp directory at startup.  Keep it
    inside the state directory so no other temp cleanup can remove it, and do
    not change the caller's environment in-process.
    """
    tmp = state_dir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    env["PYTHONUTF8"] = "1"
    # oneAPI's persistent kernel cache must be on a writable path.  The
    # default under LocalAppData is not writable from this sandboxed child
    # process; SYCL then loops in OSUtil::makeDir (observed via DbgHelp
    # stackwalk on xe0.2.23-4, 2026-12-26).  Keep the cache with the state.
    cache = state_dir / "sycl-cache"
    cache.mkdir(parents=True, exist_ok=True)
    env.setdefault("SYCL_CACHE_DIR", str(cache))
    # The A750 recipe that reached a working OpenAI service (2026-12-17):
    # Level Zero v2 avoids a Windows adapter crash; the two tune switches avoid
    # IGC/MmvqRow2Kernel stalls and prefill device_lost.
    env.setdefault("SYCL_UR_USE_LEVEL_ZERO_V2", "1")
    env.setdefault("XESTRATA_MMVQ_TUNE", "0")
    env.setdefault("XESTRATA_PREFILL_MMQ", "0")
    # With the IQ4_NL gate/up support, the timed auto path can select the int8
    # (XMX SG8) prompt products for small prompts and produce non-finite logits
    # before the first token.  Force the FP16 prompt path; speed is not the
    # first deliverable, and this is the path the successful smoke tests used.
    env.setdefault("XESTRATA_PLAIN_MMQ", "0")
    # Intel Arcs on Windows must be able to answer the free-VRAM query and
    # allocate buffers larger than 4 GiB.
    env.setdefault("ZES_ENABLE_SYSMAN", "1")
    env.setdefault("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1")
    # The long-context Inkling loop's KV is FP16 per visit.  Elastic KV keeps
    # the hot 10240-token prefix in VRAM and the remaining 251904 tokens in
    # host RAM.  With the 11.2 GiB expert budget below, its plan reports
    # Tier2(NVMe SSD)=0; no SSD backing is created.
    env.setdefault("XESTRATA_ELASTIC_KV_SSD", "1")
    # ElasticKV grows Tier1 in powers of two.  On the loop path a growth at
    # 10,240 + 65,536 = 75,776 tokens reproducibly lost the GPU device
    # (device_lost); first-use preallocation avoids every intermediate growth.
    env.setdefault("XESTRATA_ELASTIC_KV_PREGROW", "1")
    # 7 GiB headroom lets the 11.2 GiB expert budget stay above the measured
    # 11.07 GiB complement + 29-slot lend region even when Windows reports a
    # few hundred MiB less available RAM.  All of that complement is required;
    # with 8 GiB the engine clamped the budget to 10.94 GiB and left 0.02 GiB
    # on the model file, which would break the "no model reads" requirement.
    env.setdefault("XESTRATA_RAM_HEADROOM_MIB", "7168")
    env.setdefault("XESTRATA_EXCHANGE_ROTATE", "0")
    return env


def prepare(
    *,
    gguf: str | os.PathLike[str] | None,
    source: str | os.PathLike[str] | None = None,
    runtime: str | os.PathLike[str] | None = None,
    python: str | os.PathLike[str] | None = None,
    state_dir: str | os.PathLike[str] | None = None,
    tokenizer_dir: str | os.PathLike[str] | None = None,
    model_name: str = "inkling-2-mini",
    context: int = 262144,
    host: str = "127.0.0.1",
    port: int = 8095,
    resident_budget_gib: float | None = None,
    kv_resident: str | None = "auto",
    kv: str | None = "q4_0",
    prefill: int | None = None,
    spec: int | None = 0,
    qsa_indexer: str | os.PathLike[str] | None = None,
    draft: str = "off",
    pcie_frac: float | None = 1.0,
    prefill_cpu_share: float | None = 0.0,
    family: str = "inkling",
    extra_args: Sequence[str] = (),
    mock: bool = False,
) -> tuple[dict | None, Path | None, list[str], dict[str, str], Path]:
    """Prepare config/tokenizer and return (config, config_path, command, env, state_dir)."""
    src = find_source(source)
    state = Path(state_dir).expanduser().resolve() if state_dir else (_repo_root() / ".xestrata")
    state.mkdir(parents=True, exist_ok=True)
    if mock:
        py = Path(python).expanduser().resolve() if python else runtime_python(runtime)
        cmd = server_command(src, py, None, host=host, port=port, mock=True)
        return None, None, cmd, server_environment(state), state
    if not gguf:
        raise ValueError("--gguf is required unless --mock is used")
    gguf_p = Path(gguf).expanduser().resolve()
    if not gguf_p.is_file():
        raise FileNotFoundError(f"GGUF not found: {gguf_p}")
    if resident_budget_gib is None:
        # Inkling-2-mini on 8GB VRAM: the tier holds 33 of 128 experts per
        # layer at 256K.  The complement plus the 29-slot prompt lend region
        # measured 11.07 GiB; 11.2 GiB keeps all of it in RAM (the engine
        # still clamps to the free-RAM room).  Do not fall back to the file.
        resident_budget_gib = 11.2
    py = Path(python).expanduser().resolve() if python else runtime_python(runtime)
    tok = ensure_tokenizer(src, py, gguf_p, state, tokenizer_dir)
    eng = engine_exe(runtime)
    cfg = build_config(
        gguf=gguf_p,
        tokenizer_dir=tok,
        engine=eng,
        model_name=model_name,
        context=context,
        host=host,
        port=port,
        state_dir=state,
        resident_budget_gib=resident_budget_gib,
        kv_resident=kv_resident,
        kv=kv,
        prefill=prefill,
        spec=spec,
        qsa_indexer=qsa_indexer,
        draft=draft,
        pcie_frac=pcie_frac,
        prefill_cpu_share=prefill_cpu_share,
        extra_args=extra_args,
        family=family,
    )
    cfg_path = state / f"xestrata-{_slug(model_name)}.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cmd = server_command(src, py, cfg_path, host=host, port=port, mock=False)
    return cfg, cfg_path, cmd, server_environment(state), state


def run_prepared(
    cmd: Sequence[str],
    env: dict[str, str],
    source: Path,
    *,
    cwd: Path | None = None,
) -> int:
    return subprocess.call(list(cmd), cwd=str(cwd or source), env=env)
