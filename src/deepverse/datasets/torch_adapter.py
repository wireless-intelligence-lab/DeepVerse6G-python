"""Leak-free temporal/sequence splitting, gap-aware windowing, and PyTorch Dataset adapter."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
import math
from threading import Lock
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np

from ..physics.backend import require_torch

if TYPE_CHECKING:
    from .core import Dataset


def _validate_ratios(ratios: tuple[float, ...]) -> None:
    if len(ratios) < 2 or any((not math.isfinite(r)) or r <= 0 for r in ratios):
        raise ValueError(f"ratios must contain >= 2 positive finite weights, got {ratios}.")


def _stack_or_list(frames: list[Any]) -> Any:
    if not frames:
        return frames
    first = frames[0]
    if isinstance(first, np.ndarray) and all(
        isinstance(x, np.ndarray) and x.shape == first.shape for x in frames
    ):
        return np.stack(frames, axis=0)
    if isinstance(first, (int, float, np.number, bool, np.bool_)) and all(
        isinstance(x, (int, float, np.number, bool, np.bool_)) for x in frames
    ):
        return np.asarray(frames)
    return frames


def compute_leak_free_splits(
    n_samples: int,
    ratios: tuple[float, ...] = (0.7, 0.15, 0.15),
    *,
    gap: int = 0,
) -> list[list[int]]:
    """Partition ``range(n_samples)`` into contiguous non-overlapping splits with a buffer ``gap``.

    Prevents adjacent correlated frames from leaking across train/val/test boundaries.
    Guarantees every split has count >= 1 and exact total ``n_samples - gap * (len(ratios) - 1)``.
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}.")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}.")
    _validate_ratios(ratios)

    total_gap = gap * (len(ratios) - 1)
    usable = n_samples - total_gap
    if usable < len(ratios):
        raise ValueError(
            f"Not enough samples ({n_samples}) for {len(ratios)} splits with gap={gap}."
        )

    weight_sum = float(sum(ratios))
    exact = [usable * (r / weight_sum) for r in ratios]
    counts = [max(1, int(np.floor(x))) for x in exact]

    # Balance rounding deficit/surplus while strictly preserving counts[i] >= 1
    diff = usable - sum(counts)
    if diff > 0:
        # Largest-remainder allocation (ties favor earlier splits like train)
        remainders = [(exact[i] - np.floor(exact[i]), -i, i) for i in range(len(counts))]
        remainders.sort(reverse=True)
        for k in range(diff):
            counts[remainders[k % len(counts)][2]] += 1
    elif diff < 0:
        # Subtract 1 at a time from the largest split with count > 1
        for _ in range(-diff):
            best_i = max((i for i, c in enumerate(counts) if c > 1), key=lambda i: (counts[i], -i))
            counts[best_i] -= 1

    splits: list[list[int]] = []
    cursor = 0
    for i, count in enumerate(counts):
        splits.append(list(range(cursor, cursor + count)))
        cursor += count + (gap if i < len(counts) - 1 else 0)
    return splits


def compute_episode_splits(
    scene_ids: Sequence[int],
    ratios: tuple[float, ...] = (0.7, 0.15, 0.15),
    *,
    max_scene_step: int = 1,
) -> list[list[int]]:
    """Partition positional indices into splits along contiguous episode boundaries.

    Detects episodes wherever ``scene_ids[k+1] - scene_ids[k] > max_scene_step`` (or <= 0)
    and assigns whole episodes to splits in order without breaking an episode across splits.
    """
    n = len(scene_ids)
    _validate_ratios(ratios)
    if int(max_scene_step) < 1:
        raise ValueError(f"max_scene_step must be >= 1, got {max_scene_step}.")
    if n == 0:
        raise ValueError("Cannot split an empty dataset.")

    episodes: list[list[int]] = []
    cur: list[int] = [0]
    for i in range(1, n):
        diff = int(scene_ids[i]) - int(scene_ids[i - 1])
        if diff <= 0 or diff > max_scene_step:
            episodes.append(cur)
            cur = [i]
        else:
            cur.append(i)
    episodes.append(cur)

    if len(episodes) < len(ratios):
        raise ValueError(
            f"Found only {len(episodes)} contiguous episode(s), fewer than {len(ratios)} requested splits. "
            "Use strategy='temporal' with a gap buffer to split within a single continuous sequence."
        )

    ep_groups = compute_leak_free_splits(len(episodes), ratios=ratios, gap=0)
    return [[idx for ep_i in grp for idx in episodes[ep_i]] for grp in ep_groups]


class WindowedDataset:
    """Lazy, gap-aware sequence window view over a ``Dataset`` with bounded frame caching.

    For each valid starting index ``t``:
    - ``inputs`` are stacked over ``[t, t+1, ..., t+history-1]`` -> shape ``(history, ...)``
    - ``targets`` are taken at ``t + history - 1 + horizon`` (when ``horizon >= 1``) or
      at ``t + history - 1`` (when ``horizon == 0``, current-frame prediction).
    - Automatically skips windows that would cross missing scene IDs / episode gaps
      when ``require_contiguous=True``.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        history: int = 5,
        horizon: int = 1,
        stride: int = 1,
        inputs: Sequence[str] = ("range_angle",),
        targets: Sequence[str] = ("best_beam",),
        require_contiguous: bool = True,
        max_scene_step: int = 1,
        transform: Callable[[dict[str, Any]], Any] | None = None,
        cache_size: int | None = None,
    ) -> None:
        if history < 1:
            raise ValueError(f"history must be >= 1, got {history}.")
        if horizon < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")
        if int(max_scene_step) < 1:
            raise ValueError(f"max_scene_step must be >= 1, got {max_scene_step}.")

        self.dataset = dataset
        self.history = int(history)
        self.horizon = int(horizon)
        self.stride = int(stride)
        self.inputs = tuple(inputs)
        self.targets = tuple(targets)
        self.require_contiguous = bool(require_contiguous)
        self.max_scene_step = int(max_scene_step)
        self.transform = transform
        self._cache_size = (
            max(16, 4 * self.history) if cache_size is None else max(0, int(cache_size))
        )
        self._frame_cache: OrderedDict[tuple[str, int], Any] = OrderedDict()
        self._cache_lock = Lock()

        span = self.history - 1 + self.horizon
        scene_ids = dataset.scene_ids
        valid_starts: list[int] = []
        for start in range(0, len(scene_ids) - span, self.stride):
            end = start + span
            if self.require_contiguous:
                ok = True
                for k in range(start, end):
                    diff = scene_ids[k + 1] - scene_ids[k]
                    if diff <= 0 or diff > self.max_scene_step:
                        ok = False
                        break
                if not ok:
                    continue
            valid_starts.append(start)

        self._valid_starts: list[int] = valid_starts

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_frame_cache"] = OrderedDict()
        state.pop("_cache_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._frame_cache = OrderedDict()
        self._cache_lock = Lock()

    def _get_cached_frame(self, mod: str, pos_idx: int) -> Any:
        if self._cache_size <= 0:
            return self.dataset.get_modality_item(mod, pos_idx)
        key = (mod, pos_idx)
        with self._cache_lock:
            cached = self._frame_cache.get(key)
            if cached is not None:
                self._frame_cache.move_to_end(key)
                return cached
        val = self.dataset.get_modality_item(mod, pos_idx)
        with self._cache_lock:
            self._frame_cache[key] = val
            self._frame_cache.move_to_end(key)
            while len(self._frame_cache) > self._cache_size:
                self._frame_cache.popitem(last=False)
        return val

    def __len__(self) -> int:
        return len(self._valid_starts)

    def __repr__(self) -> str:
        return (
            f"WindowedDataset(windows={len(self)}, history={self.history}, "
            f"horizon={self.horizon}, stride={self.stride}, "
            f"inputs={self.inputs}, targets={self.targets})"
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < 0:
            idx += len(self._valid_starts)
        if idx < 0 or idx >= len(self._valid_starts):
            raise IndexError(f"Window index {idx} out of range [0, {len(self._valid_starts)}).")

        start = self._valid_starts[idx]
        hist_indices = range(start, start + self.history)
        target_idx = start + self.history - 1 + self.horizon

        sample: dict[str, Any] = {}
        for mod in self.inputs:
            frames = [self._get_cached_frame(mod, i) for i in hist_indices]
            sample[mod] = _stack_or_list(frames)
        for mod in self.targets:
            key = mod if mod not in sample else f"target_{mod}"
            t_val = self._get_cached_frame(mod, target_idx)
            # Copy cached arrays so in-place user transforms never corrupt _frame_cache
            sample[key] = t_val.copy() if isinstance(t_val, np.ndarray) else t_val

        sample["scene_ids"] = np.array(
            [self.dataset.scene_ids[i] for i in hist_indices], dtype=np.int64
        )
        sample["target_scene_id"] = int(self.dataset.scene_ids[target_idx])

        if self.transform is not None:
            return self.transform(sample)
        return sample

    def to_torch(
        self,
        *,
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Wrap this ``WindowedDataset`` as a native ``torch.utils.data.Dataset``."""
        return _build_torch_wrapper(self, modalities=None, transform=transform)

    def dataloader(
        self,
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        transform: Callable[[dict[str, Any]], Any] | None = None,
        use_cuda_in_workers: bool = False,
        **dataloader_kwargs: Any,
    ) -> Any:
        """Return a ready-to-iterate ``torch.utils.data.DataLoader`` over sequence windows.

        When ``num_workers > 0`` and the underlying dataset targets CUDA, worker synthesis is
        automatically switched to CPU (preventing Linux ``fork`` CUDA crashes and multi-context
        VRAM blowup on Windows ``spawn``) unless ``use_cuda_in_workers=True``.
        """
        torch = require_torch()
        source: WindowedDataset = self
        if num_workers > 0 and not use_cuda_in_workers and self.dataset.device.startswith("cuda"):
            warnings.warn(
                "DataLoader(num_workers > 0) with a CUDA Dataset automatically switches worker "
                "synthesis to device='cpu' to avoid CUDA fork crashes and multi-context VRAM overhead. "
                "Export shards once with ds.export() for fast multi-worker GPU training, or pass "
                "use_cuda_in_workers=True to override.",
                UserWarning,
                stacklevel=2,
            )
            cpu_ds = self.dataset._clone(device="cpu", backend="numpy")
            source = WindowedDataset(
                cpu_ds,
                history=self.history,
                horizon=self.horizon,
                stride=self.stride,
                inputs=self.inputs,
                targets=self.targets,
                require_contiguous=self.require_contiguous,
                max_scene_step=self.max_scene_step,
                transform=self.transform,
                cache_size=self._cache_size,
            )
        torch_ds = source.to_torch(transform=transform)
        return torch.utils.data.DataLoader(
            torch_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=collate_fn,
            **dataloader_kwargs,
        )


def _convert_sample_to_torch(sample: dict[str, Any], torch: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sample.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(np.ascontiguousarray(v))
        elif isinstance(v, (bool, np.bool_)):
            out[k] = torch.tensor(bool(v), dtype=torch.bool)
        elif isinstance(v, (int, np.integer)):
            out[k] = torch.tensor(int(v), dtype=torch.long)
        elif isinstance(v, (float, np.floating)):
            out[k] = torch.tensor(float(v), dtype=torch.float32)
        else:
            out[k] = v
    return out


_TORCH_DATASET_CLS: type | None = None


def _reconstruct_torch_dataset(
    source: Any,
    modalities: tuple[str, ...] | None,
    transform: Callable[[dict[str, Any]], Any] | None,
) -> Any:
    return _build_torch_wrapper(source, modalities=modalities, transform=transform)


def _get_torch_dataset_cls() -> type:
    """Lazily create a picklable ``torch.utils.data.Dataset`` subclass without top-level torch import."""
    global _TORCH_DATASET_CLS
    if _TORCH_DATASET_CLS is not None:
        return _TORCH_DATASET_CLS

    torch = require_torch()

    class DeepVerseTorchDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            source: Any,
            modalities: Sequence[str] | None,
            transform: Callable[[dict[str, Any]], Any] | None = None,
        ) -> None:
            self._source = source
            self._modalities = None if modalities is None else tuple(modalities)
            self._transform = transform

        def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
            return (_reconstruct_torch_dataset, (self._source, self._modalities, self._transform))

        def __len__(self) -> int:
            return len(self._source)

        def __getitem__(self, idx: int) -> Any:
            if self._modalities is None:
                raw = self._source[idx]
            else:
                raw = {
                    mod: self._source.get_modality_item(mod, idx)
                    for mod in self._modalities
                }
                raw["scene_id"] = int(self._source.scene_ids[idx])
            item = _convert_sample_to_torch(raw, torch)
            if self._transform is not None:
                return self._transform(item)
            return item

    _TORCH_DATASET_CLS = DeepVerseTorchDataset
    return _TORCH_DATASET_CLS


def _build_torch_wrapper(
    source: Any,
    *,
    modalities: Sequence[str] | None,
    transform: Callable[[dict[str, Any]], Any] | None = None,
) -> Any:
    """Instantiate a picklable ``torch.utils.data.Dataset`` wrapper (spawn & fork safe)."""
    cls = _get_torch_dataset_cls()
    return cls(source, modalities, transform)


def make_torch_dataset(
    dataset: Dataset,
    modalities: Sequence[str],
    *,
    transform: Callable[[dict[str, Any]], Any] | None = None,
) -> Any:
    """Create a ``torch.utils.data.Dataset`` yielding selected modalities as PyTorch tensors."""
    return _build_torch_wrapper(dataset, modalities=modalities, transform=transform)
