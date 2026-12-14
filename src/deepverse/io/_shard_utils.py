"""Shared internal helpers for HDF5/NPZ sharded storage, atomic JSON I/O, and progress bars."""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import threading
from typing import Any, Literal
import weakref

import numpy as np

ShardFormat = Literal["auto", "h5", "npz"]


def has_h5py() -> bool:
    """Return True if ``h5py`` is importable in the current environment."""
    try:
        import h5py  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_shard_format(fmt: ShardFormat) -> Literal["h5", "npz"]:
    """Resolve ``'auto'`` / ``'h5'`` / ``'npz'`` with an actionable error if ``h5py`` is absent."""
    if fmt == "auto":
        return "h5" if has_h5py() else "npz"
    if fmt == "h5":
        if not has_h5py():
            raise ImportError(
                "HDF5 sharded storage requires 'h5py'. Install it via `pip install DeepVerse[io]` "
                "or pass format='npz'."
            )
        return "h5"
    if fmt == "npz":
        return "npz"
    raise ValueError(f"Unsupported shard format {fmt!r}; expected 'auto', 'h5', or 'npz'.")


def unique_tmp_path(target: Path) -> Path:
    """Return a per-process, per-thread unique temp path alongside ``target``."""
    return target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` atomically via a unique temp file and ``os.replace``, cleaning up on failure."""
    tmp = unique_tmp_path(path)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Serialize ``payload`` as indented JSON and atomically replace ``path``."""
    atomic_write_text(path, json.dumps(payload, indent=2), encoding="utf-8")


def remove_stale_shards(out_dir: Path) -> None:
    """Delete any existing ``shard_*.h5`` or ``shard_*.npz`` files when overwriting a store."""
    if not out_dir.is_dir():
        return
    for pattern in ("shard_*.h5", "shard_*.npz"):
        for stale in out_dir.glob(pattern):
            stale.unlink(missing_ok=True)


def optional_tqdm(total: int, desc: str, unit: str = "scene") -> Any:
    """Return a ``tqdm`` progress bar if installed, otherwise ``None``."""
    try:
        from tqdm.auto import tqdm

        return tqdm(total=total, desc=desc, unit=unit)
    except ImportError:
        return None


def _close_handle_dict(cache: OrderedDict[str, Any], fmt: str) -> None:
    if fmt == "h5":
        for handle in list(cache.values()):
            try:
                handle.close()
            except Exception:
                pass
    cache.clear()


class ShardHandleCache:
    """Thread-safe, fork-safe, GC-finalized LRU cache for HDF5 file handles or NPZ shard dicts."""

    def __init__(self, fmt: Literal["h5", "npz"], maxsize: int) -> None:
        self.fmt: Literal["h5", "npz"] = fmt
        self.maxsize: int = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._pid: int = os.getpid()
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._finalizer = weakref.finalize(self, _close_handle_dict, self._cache, self.fmt)

    def _ensure_pid_locked(self) -> None:
        cur = os.getpid()
        if cur != self._pid:
            # Never call H5Fclose on parent-inherited HDF5 handles inside a forked child;
            # detach the old dict without closing to avoid libhdf5 UB, and start fresh.
            self._finalizer.detach()
            self._cache = OrderedDict()
            self._pid = cur
            self._finalizer = weakref.finalize(self, _close_handle_dict, self._cache, self.fmt)

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    def get_locked(self, shard_path: Path) -> Any:
        """Open or retrieve a shard handle/dict while caller holds ``self.lock``."""
        self._ensure_pid_locked()
        key = str(shard_path)
        obj = self._cache.get(key)
        if obj is not None:
            self._cache.move_to_end(key)
            return obj

        if self.fmt == "h5":
            import h5py

            obj = h5py.File(shard_path, "r")
        else:
            with np.load(shard_path, allow_pickle=False) as data:
                obj = {k: data[k] for k in data.files}

        self._cache[key] = obj
        while len(self._cache) > self.maxsize:
            _, evicted = self._cache.popitem(last=False)
            if self.fmt == "h5":
                try:
                    evicted.close()
                except Exception:
                    pass
        return obj

    def close(self) -> None:
        """Close all cached HDF5 handles and clear the cache."""
        with self._lock:
            cur = os.getpid()
            if cur != self._pid:
                self._finalizer.detach()
                self._cache = OrderedDict()
                self._pid = cur
                self._finalizer = weakref.finalize(
                    self, _close_handle_dict, self._cache, self.fmt
                )
                return
            _close_handle_dict(self._cache, self.fmt)

    def __getstate__(self) -> dict[str, Any]:
        return {"fmt": self.fmt, "maxsize": self.maxsize}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.fmt = state["fmt"]
        self.maxsize = state["maxsize"]
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._cache = OrderedDict()
        self._finalizer = weakref.finalize(self, _close_handle_dict, self._cache, self.fmt)
