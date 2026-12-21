"""ctypes binding for the native Luonnotar core DLL."""

from __future__ import annotations

import ctypes
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np


class CoreError(RuntimeError):
    pass


_load_lock = threading.Lock()
_dll: ctypes.CDLL | None = None
_dll_dir_handles: list[Any] = []


def find_core_dll() -> Path:
    override = os.environ.get("LUONNOTAR_CORE_DLL")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override))
    root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            root / "core" / "build" / "bin" / "luonnotar_core.dll",
            Path(__file__).resolve().parent / "luonnotar_core.dll",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise CoreError(
        "luonnotar_core.dll not found; build it with scripts/build_core.bat "
        "or set LUONNOTAR_CORE_DLL"
    )


def _load_dll() -> ctypes.CDLL:
    global _dll
    with _load_lock:
        if _dll is not None:
            return _dll
        path = find_core_dll()
        search_dirs = [str(path.parent)]
        oneapi_bin = Path(r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin")
        if oneapi_bin.is_dir():
            search_dirs.append(str(oneapi_bin))
            # ctypes DLL dependency resolution follows PATH for transitive loads
            # (sycl9.dll -> UR proxy loader -> Level Zero adapter).
            os.environ["PATH"] = str(oneapi_bin) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for d in search_dirs:
                try:
                    _dll_dir_handles.append(os.add_dll_directory(d))
                except OSError:
                    pass
        lib = ctypes.CDLL(str(path))
        lib.lnr_version.argtypes = []
        lib.lnr_version.restype = ctypes.c_char_p
        lib.lnr_prepare.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lnr_prepare.restype = ctypes.c_int
        lib.lnr_engine_create.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_engine_create.restype = ctypes.c_int
        lib.lnr_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.lnr_engine_destroy.restype = None
        lib.lnr_engine_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lnr_engine_info.restype = ctypes.c_int
        lib.lnr_engine_embedding_row.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_engine_embedding_row.restype = ctypes.c_int
        lib.lnr_session_create.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_create.restype = ctypes.c_int
        lib.lnr_session_destroy.argtypes = [ctypes.c_void_p]
        lib.lnr_session_destroy.restype = None
        lib.lnr_session_reset.argtypes = [ctypes.c_void_p]
        lib.lnr_session_reset.restype = ctypes.c_int
        lib.lnr_session_n_past.argtypes = [ctypes.c_void_p]
        lib.lnr_session_n_past.restype = ctypes.c_uint32
        lib.lnr_session_tokens.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.lnr_session_tokens.restype = ctypes.c_int
        lib.lnr_session_rewind.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.lnr_session_rewind.restype = ctypes.c_int
        lib.lnr_session_eval.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_eval.restype = ctypes.c_int
        lib.lnr_session_eval_mixed.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_eval_mixed.restype = ctypes.c_int
        lib.lnr_session_eval_capture.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_eval_capture.restype = ctypes.c_int
        lib.lnr_session_eval_capture_tail.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_eval_capture_tail.restype = ctypes.c_int
        lib.lnr_session_set_sparse_global.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_set_sparse_global.restype = ctypes.c_int
        lib.lnr_session_clear_sparse_global.argtypes = [ctypes.c_void_p]
        lib.lnr_session_clear_sparse_global.restype = ctypes.c_int
        lib.lnr_session_eval_all.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_eval_all.restype = ctypes.c_int
        lib.lnr_session_last_logits.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.lnr_session_last_logits.restype = ctypes.c_int
        lib.lnr_session_lm_head_hidden.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_lm_head_hidden.restype = ctypes.c_int
        lib.lnr_session_linear_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.lnr_session_linear_batch.restype = ctypes.c_int
        lib.lnr_session_stats.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lnr_session_stats.restype = ctypes.c_int
        lib.lnr_session_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lnr_session_save.restype = ctypes.c_int
        lib.lnr_session_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lnr_session_load.restype = ctypes.c_int
        _dll = lib
        return lib


def core_version() -> str:
    lib = _load_dll()
    value = lib.lnr_version()
    return value.decode("utf-8") if value else ""


def _error_text(lib: ctypes.CDLL, buf: ctypes.Array[ctypes.c_char], code: int) -> str:
    msg = bytes(buf.value).decode("utf-8", errors="replace").strip()
    if not msg:
        msg = "unknown Luonnotar core error"
    return f"{msg} (code {code})"


def prepare_model(gguf_path: str | os.PathLike[str], cache_dir: str | os.PathLike[str]) -> Path:
    """Run the native lossless GGUF -> LNF1 prepacker."""

    lib = _load_dll()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    err = ctypes.create_string_buffer(4096)
    code = lib.lnr_prepare(
        os.fsencode(str(Path(gguf_path).resolve())),
        os.fsencode(str(cache.resolve())),
        err,
        len(err),
    )
    if code != 0:
        raise CoreError(_error_text(lib, err, code))
    return cache / "weights.lnf"


def default_cache_dir(gguf_path: str | os.PathLike[str]) -> Path:
    gguf = Path(gguf_path).resolve()
    return gguf.parent / "luonnotar-cache" / gguf.stem


def ensure_prepared(
    gguf_path: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
) -> Path:
    gguf = Path(gguf_path).resolve()
    cache = Path(cache_dir).resolve() if cache_dir else default_cache_dir(gguf)
    lnf = cache / "weights.lnf"
    if not force and lnf.is_file():
        if not gguf.is_file() or lnf.stat().st_mtime >= gguf.stat().st_mtime:
            return lnf
    if not gguf.is_file():
        raise CoreError(
            f"GGUF file not found and no prepared LNF1 cache at {lnf}; "
            f"restore the GGUF to rebuild the cache"
        )
    return prepare_model(gguf, cache)


class CoreEngine:
    def __init__(self, handle: int | ctypes.c_void_p, lib: ctypes.CDLL):
        self._handle = ctypes.c_void_p(handle) if isinstance(handle, int) else handle
        self._lib = lib
        self._closed = False

    @classmethod
    def open(cls, lnf_path: str | os.PathLike[str], threads: int = 0) -> "CoreEngine":
        lib = _load_dll()
        err = ctypes.create_string_buffer(4096)
        handle = ctypes.c_void_p()
        code = lib.lnr_engine_create(
            os.fsencode(str(Path(lnf_path).resolve())), int(threads), ctypes.byref(handle), err, len(err)
        )
        if code != 0:
            raise CoreError(_error_text(lib, err, code))
        return cls(handle, lib)

    def info(self) -> dict[str, Any]:
        buf = ctypes.create_string_buffer(8192)
        code = self._lib.lnr_engine_info(self._handle, buf, len(buf))
        if code != 0:
            raise CoreError("failed to query engine info")
        return json.loads(buf.value.decode("utf-8"))

    def embedding_row(self, token: int) -> np.ndarray:
        """Dequantize one raw token_embd row (used by the DFlash drafter)."""
        info = self.info()
        out = np.empty(int(info["n_embd"]), dtype=np.float32)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_engine_embedding_row(
            self._handle, int(token), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err, len(err)
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return out

    def session(self, ctx_size: int) -> "CoreSession":
        if self._closed:
            raise CoreError("engine is closed")
        lib = self._lib
        err = ctypes.create_string_buffer(4096)
        handle = ctypes.c_void_p()
        code = lib.lnr_session_create(self._handle, int(ctx_size), ctypes.byref(handle), err, len(err))
        if code != 0:
            raise CoreError(_error_text(lib, err, code))
        info = self.info()
        return CoreSession(handle, lib, n_embd=int(info["n_embd"]), n_vocab=int(info["n_vocab"]))

    def close(self) -> None:
        if not self._closed:
            self._lib.lnr_engine_destroy(self._handle)
            self._closed = True

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


class CoreSession:
    def __init__(self, handle: ctypes.c_void_p, lib: ctypes.CDLL,
                 n_embd: int | None = None, n_vocab: int | None = None):
        self._handle = handle
        self._lib = lib
        self.n_embd = n_embd
        self.n_vocab = n_vocab
        self._closed = False

    @property
    def n_past(self) -> int:
        return int(self._lib.lnr_session_n_past(self._handle))

    def tokens(self) -> list[int]:
        lib = self._lib
        count = ctypes.c_uint32(0)
        code = lib.lnr_session_tokens(self._handle, None, 0, ctypes.byref(count))
        if code != 0:
            raise CoreError("failed to query token count")
        n = int(count.value)
        if n == 0:
            return []
        arr = (ctypes.c_uint32 * n)()
        code = lib.lnr_session_tokens(self._handle, arr, n, ctypes.byref(count))
        if code != 0:
            raise CoreError("failed to read token history")
        return [int(arr[i]) for i in range(n)]

    def rewind(self, keep: int) -> None:
        code = self._lib.lnr_session_rewind(self._handle, int(keep))
        if code != 0:
            raise CoreError(f"rewind({keep}) failed")

    def reset(self) -> None:
        code = self._lib.lnr_session_reset(self._handle)
        if code != 0:
            raise CoreError("session reset failed")

    def eval(self, tokens: list[int] | tuple[int, ...]) -> None:
        if not tokens:
            raise CoreError("eval requires at least one token")
        arr = (ctypes.c_uint32 * len(tokens))(*[int(t) for t in tokens])
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_eval(self._handle, arr, len(tokens), err, len(err))
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))

    def eval_capture(self, tokens: list[int] | tuple[int, ...]) -> np.ndarray:
        """Evaluate tokens and return the five DFlash target residual taps per token."""
        if not tokens:
            raise CoreError("eval_capture requires at least one token")
        if self.n_embd is None:
            raise CoreError("session was created without model dimensions")
        arr = (ctypes.c_uint32 * len(tokens))(*[int(t) for t in tokens])
        feats = np.empty((len(tokens), 5, int(self.n_embd)), dtype=np.float32)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_eval_capture(
            self._handle, arr, len(tokens),
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return feats

    def eval_capture_tail(self, tokens: list[int] | tuple[int, ...], tail_count: int) -> np.ndarray:
        """Evaluate tokens and return only the last ``tail_count`` target feature rows."""
        if not tokens:
            raise CoreError("eval_capture_tail requires at least one token")
        if self.n_embd is None:
            raise CoreError("session was created without model dimensions")
        tail = max(1, min(len(tokens), int(tail_count)))
        arr = (ctypes.c_uint32 * len(tokens))(*[int(t) for t in tokens])
        feats = np.empty((tail, 5, int(self.n_embd)), dtype=np.float32)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_eval_capture_tail(
            self._handle, arr, len(tokens), tail,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return feats

    def set_sparse_global(self, positions: list[int], tail_start: int) -> None:
        arr_items = [int(p) for p in positions]
        arr = (ctypes.c_uint32 * len(arr_items))(*arr_items) if arr_items else None
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_set_sparse_global(
            self._handle, arr, len(arr_items), int(tail_start), err, len(err)
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))

    def clear_sparse_global(self) -> None:
        code = self._lib.lnr_session_clear_sparse_global(self._handle)
        if code != 0:
            raise CoreError("failed to clear sparse global KV mask")

    def eval_mixed(self, tokens: list[int] | tuple[int, ...], embeddings: np.ndarray,
                   use_embedding: np.ndarray | None = None) -> None:
        """Evaluate tokens with optional per-position embedding overrides."""
        if not tokens:
            raise CoreError("eval_mixed requires at least one token")
        if self.n_embd is None:
            raise CoreError("session was created without model dimensions")
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        if emb.shape != (len(tokens), int(self.n_embd)):
            raise CoreError(f"eval_mixed embeddings must have shape {(len(tokens), int(self.n_embd))}")
        arr = (ctypes.c_uint32 * len(tokens))(*[int(t) for t in tokens])
        if use_embedding is None:
            mask_arg = None
        else:
            mask = np.ascontiguousarray(use_embedding, dtype=np.uint8).reshape(-1)
            if mask.shape[0] != len(tokens):
                raise CoreError("eval_mixed use_embedding length mismatch")
            mask_arg = mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_eval_mixed(
            self._handle, arr, len(tokens),
            emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mask_arg, err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))

    def eval_all(self, tokens: list[int] | tuple[int, ...], return_features: bool = True):
        """Evaluate a block and return (logits [T,vocab], features [T,5,n_embd] or None)."""
        if not tokens:
            raise CoreError("eval_all requires at least one token")
        if self.n_embd is None or self.n_vocab is None:
            raise CoreError("session was created without model dimensions")
        arr = (ctypes.c_uint32 * len(tokens))(*[int(t) for t in tokens])
        logits = np.empty((len(tokens), int(self.n_vocab)), dtype=np.float32)
        feats = np.empty((len(tokens), 5, int(self.n_embd)), dtype=np.float32) if return_features else None
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_eval_all(
            self._handle, arr, len(tokens),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if feats is not None else None,
            err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return logits, feats

    def last_logits(self) -> np.ndarray:
        lib = self._lib
        count = ctypes.c_uint32(0)
        code = lib.lnr_session_last_logits(self._handle, None, 0, ctypes.byref(count))
        if code != 0 or count.value == 0:
            raise CoreError("no logits available; evaluate at least one token first")
        out = np.empty(int(count.value), dtype=np.float32)
        code = lib.lnr_session_last_logits(
            self._handle,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(out),
            ctypes.byref(count),
        )
        if code != 0:
            raise CoreError("failed to copy logits from core")
        return out

    def lm_head_hidden(self, hidden: np.ndarray) -> np.ndarray:
        """Apply only the target LM head (multiplier+softcap) to a normalized hidden row."""
        if self.n_vocab is None:
            raise CoreError("session was created without model dimensions")
        h = np.ascontiguousarray(hidden, dtype=np.float32)
        out = np.empty(int(self.n_vocab), dtype=np.float32)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_lm_head_hidden(
            self._handle,
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return out

    def linear_batch(self, tensor_name: str, x: np.ndarray, out_rows: int) -> np.ndarray:
        """CPU W4A8 batch linear on an arbitrary LNF tensor (draft helper)."""
        xa = np.ascontiguousarray(x, dtype=np.float32)
        if xa.ndim == 1:
            x2 = xa.reshape(1, -1)
            squeeze = True
        elif xa.ndim == 2:
            x2 = xa
            squeeze = False
        else:
            raise CoreError("linear_batch expects a 1-D or 2-D array")
        out = np.empty((xa.shape[0] if xa.ndim == 1 else xa.shape[0], int(out_rows)), dtype=np.float32)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_linear_batch(
            self._handle, tensor_name.encode("utf-8"),
            x2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(x2.shape[0]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err, len(err),
        )
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))
        return out.reshape(-1) if squeeze else out

    def stats(self) -> dict[str, Any]:
        buf = ctypes.create_string_buffer(8192)
        code = self._lib.lnr_session_stats(self._handle, buf, len(buf))
        if code != 0:
            raise CoreError("failed to query session stats")
        return json.loads(buf.value.decode("utf-8"))

    def save(self, path: str | os.PathLike[str]) -> None:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_save(self._handle, os.fsencode(str(p)), err, len(err))
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))

    def load(self, path: str | os.PathLike[str]) -> None:
        p = Path(path).expanduser().resolve()
        err = ctypes.create_string_buffer(4096)
        code = self._lib.lnr_session_load(self._handle, os.fsencode(str(p)), err, len(err))
        if code != 0:
            raise CoreError(_error_text(self._lib, err, code))

    def close(self) -> None:
        if not self._closed:
            self._lib.lnr_session_destroy(self._handle)
            self._closed = True

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass
