"""Bounded parallel range reader for routed-expert slices on SSD."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Iterable, Sequence

from .model_layout import NemoChonkLayout


class RangeReader:
    """Read exact byte ranges from one file using a bounded worker pool."""

    def __init__(self, path: str | Path, *, workers: int = 4) -> None:
        if workers <= 0:
            raise ValueError("workers must be positive")
        self.path = Path(path)
        self.workers = workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="moe-range")
        self._closed = False
        self._lock = threading.Lock()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("RangeReader is closed")

    def read_at(self, offset: int, length: int) -> bytes:
        """Read exactly one range in the calling thread."""
        self._check_open()
        if offset < 0 or length < 0:
            raise ValueError("offset and length must be non-negative")
        if length == 0:
            return b""
        # A private file object per call avoids shared seek-position races on
        # Windows, where Python's os.pread is unavailable.
        chunks: list[bytes] = []
        got = 0
        with self.path.open("rb") as f:
            f.seek(offset)
            while got < length:
                chunk = f.read(length - got)
                if not chunk:
                    raise EOFError(f"short read at {offset}: wanted {length}, got {got}")
                chunks.append(chunk)
                got += len(chunk)
        return b"".join(chunks)

    def submit(self, offset: int, length: int) -> Future[bytes]:
        self._check_open()
        return self._pool.submit(self.read_at, offset, length)

    def read_many(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        self._check_open()
        futs = [self.submit(o, n) for o, n in ranges]
        return [f.result() for f in futs]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "RangeReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ExpertStreamer:
    """Turn expert ids into exact file reads with bounded in-flight requests."""

    def __init__(
        self,
        layout: NemoChonkLayout,
        path: str | Path,
        *,
        workers: int = 4,
        max_inflight: int = 16,
    ) -> None:
        if max_inflight <= 0:
            raise ValueError("max_inflight must be positive")
        self.layout = layout
        self.reader = RangeReader(path, workers=workers)
        self._slots = threading.BoundedSemaphore(max_inflight)

    def read_expert_sync(self, layer: int, expert: int) -> tuple[bytes, bytes]:
        """Read the up and down slices for one expert in this thread."""
        up, down = self.layout.expert_range(layer, expert)
        return self.reader.read_at(*up), self.reader.read_at(*down)

    def submit_expert(self, layer: int, expert: int) -> tuple[Future[bytes], Future[bytes]]:
        """Submit up/down reads for one expert, bounded by max_inflight."""
        up, down = self.layout.expert_range(layer, expert)
        self._slots.acquire()
        try:
            uf = self.reader.submit(*up)
        except Exception:
            self._slots.release()
            raise
        try:
            df = self.reader.submit(*down)
        except Exception:
            self._slots.release()
            uf.cancel()
            raise
        # Release one slot only after both directions have completed.
        remaining = {"n": 2}
        lock = threading.Lock()

        def _done(_: Future[bytes]) -> None:
            release = False
            with lock:
                remaining["n"] -= 1
                if remaining["n"] == 0:
                    release = True
            if release:
                self._slots.release()

        uf.add_done_callback(_done)
        df.add_done_callback(_done)
        return uf, df

    def prefetch(self, layer: int, experts: Iterable[int]) -> list[tuple[Future[bytes], Future[bytes]]]:
        return [self.submit_expert(layer, int(e)) for e in experts]

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "ExpertStreamer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
