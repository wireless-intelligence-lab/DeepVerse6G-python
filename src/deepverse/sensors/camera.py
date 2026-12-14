"""Lazy camera image loader with intrinsics/extrinsics metadata for DeepVerse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..io.catalog import ScenarioCatalog
from ._base import _BaseSensorLoader


def _load_rgb_image(path: Path) -> np.ndarray:
    """Load an image file as a ``uint8`` ``(H, W, 3)`` RGB NumPy array using Pillow or matplotlib."""
    if not path.is_file():
        raise FileNotFoundError(f"Camera image file not found: {path}")
    try:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass

    try:
        import matplotlib.image as mpimg

        arr = np.asarray(mpimg.imread(path))
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8, copy=False)
        return arr
    except ImportError as exc:
        raise ImportError(
            f"Loading RGB images requires Pillow or matplotlib (failed to load {path}). "
            "Install with `pip install pillow` or `pip install DeepVerse[vis]`, "
            "or call `get_path()` to access the raw image file path directly."
        ) from exc


class CameraLoader(_BaseSensorLoader):
    """Lazy per-scene RGB camera loader backed by ``ScenarioCatalog``."""

    _label = "camera"

    def __init__(self, catalog: ScenarioCatalog) -> None:
        super().__init__(catalog, catalog.cameras)

    def load(self, scene_idx: int, sensor: int | str = 0) -> np.ndarray:
        """Lazily load the RGB image for ``scene_idx`` as a ``uint8`` ``(H, W, 3)`` NumPy array."""
        return _load_rgb_image(self.get_path(scene_idx, sensor=sensor))
