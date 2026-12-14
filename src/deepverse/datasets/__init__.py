"""Unified lazy multi-modal Dataset, sequence windowing, and PyTorch adapter for DeepVerse."""

from .core import Dataset, ModalityView, SceneView, open_dataset
from .torch_adapter import (
    WindowedDataset,
    compute_episode_splits,
    compute_leak_free_splits,
    make_torch_dataset,
)

__all__ = [
    "Dataset",
    "ModalityView",
    "SceneView",
    "WindowedDataset",
    "compute_episode_splits",
    "compute_leak_free_splits",
    "make_torch_dataset",
    "open_dataset",
]
