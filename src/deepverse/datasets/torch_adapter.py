"""Leak-free temporal/sequence splitting, gap-aware windowing, and PyTorch Dataset adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

import numpy as np

from ..physics.backend import require_torch

if TYPE_CHECKING:
    from .core import Dataset


def compute_leak_free_splits(
    n_samples: int,
    ratios: tuple[float, ...] = (0.7, 0.15, 0.15),
    *,
    gap: int = 0,
) -> list[list[int]]:
    """Partition ``range(n_samples)`` into contiguous non-overlapping splits with a buffer ``gap``.

    Prevents adjacent correlated frames from leaking across train/val/test boundaries.
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}.")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}.")
    if len(ratios) < 2 or any(r <= 0 for r in ratios):
        raise ValueError(f"ratios must contain >= 2 positive weights, got {ratios}.")

    total_gap = gap * (len(ratios) - 1)
    usable = n_samples - total_gap
    if usable < len(ratios):
        raise ValueError(
            f"Not enough samples ({n_samples}) for {len(ratios)} splits with gap={gap}."
        )

    weight_sum = float(sum(ratios))
    norm_ratios = [r / weight_sum for r in ratios]

    counts = [max(1, int(np.floor(usable * r))) for r in norm_ratios]
    # Distribute remainder to the first split (typically train)
    remainder = usable - sum(counts)
    counts[0] += remainder

    splits: list[list[int]] = []
    cursor = 0
    for i, count in enumerate(counts):
        splits.append(list(range(cursor, cursor + count)))
        cursor += count + (gap if i < len(counts) - 1 else 0)
    return splits


class WindowedDataset:
    """Lazy, gap-aware sequence window view over a ``Dataset``.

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
    ) -> None:
        if history < 1:
            raise ValueError(f"history must be >= 1, got {history}.")
        if horizon < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        self.dataset = dataset
        self.history = int(history)
        self.horizon = int(horizon)
        self.stride = int(stride)
        self.inputs = tuple(inputs)
        self.targets = tuple(targets)
        self.require_contiguous = bool(require_contiguous)
        self.max_scene_step = int(max_scene_step)
        self.transform = transform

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

    def __len__(self) -> int:
        return len(self._valid_starts)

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
            frames = [self.dataset.get_modality_item(mod, i) for i in hist_indices]
            sample[mod] = np.stack(frames, axis=0)
        for mod in self.targets:
            key = mod if mod not in sample else f"target_{mod}"
            sample[key] = self.dataset.get_modality_item(mod, target_idx)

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
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Return a ready-to-iterate ``torch.utils.data.DataLoader`` over sequence windows."""
        torch = require_torch()
        torch_ds = self.to_torch(transform=transform)
        return torch.utils.data.DataLoader(
            torch_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )


def _convert_sample_to_torch(sample: dict[str, Any], torch: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sample.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(np.ascontiguousarray(v))
        elif isinstance(v, (int, np.integer)):
            out[k] = torch.tensor(int(v), dtype=torch.long)
        elif isinstance(v, (float, np.floating)):
            out[k] = torch.tensor(float(v), dtype=torch.float32)
        else:
            out[k] = v
    return out


def _build_torch_wrapper(
    source: Any,
    *,
    modalities: Sequence[str] | None,
    transform: Callable[[dict[str, Any]], Any] | None = None,
) -> Any:
    """Dynamically subclass ``torch.utils.data.Dataset`` without importing torch at module import."""
    torch = require_torch()

    class _DeepVerseTorchDataset(torch.utils.data.Dataset):
        def __init__(self) -> None:
            self._source = source
            self._modalities = None if modalities is None else tuple(modalities)
            self._transform = transform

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

    return _DeepVerseTorchDataset()


def make_torch_dataset(
    dataset: Dataset,
    modalities: Sequence[str],
    *,
    transform: Callable[[dict[str, Any]], Any] | None = None,
) -> Any:
    """Create a ``torch.utils.data.Dataset`` yielding selected modalities as PyTorch tensors."""
    return _build_torch_wrapper(dataset, modalities=modalities, transform=transform)
