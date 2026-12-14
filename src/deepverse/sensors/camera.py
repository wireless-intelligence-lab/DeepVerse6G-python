"""Lazy camera image loader with intrinsics/extrinsics metadata for DeepVerse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..io.catalog import ScenarioCatalog, SensorEntry


def _load_rgb_image(path: Path) -> np.ndarray:
    """Load an image file as an ``(H, W, C)`` NumPy array using Pillow or matplotlib."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"))
    except ImportError:
        pass

    try:
        import matplotlib.image as mpimg

        arr = np.asarray(mpimg.imread(path))
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return arr
    except ImportError as exc:
        raise ImportError(
            f"Loading RGB images requires Pillow or matplotlib (failed to load {path}). "
            "Install with `pip install pillow` or `pip install DeepVerse[vis]`, "
            "or call `get_path()` to access the raw image file path directly."
        ) from exc


class CameraLoader:
    """Lazy per-scene RGB camera loader backed by ``ScenarioCatalog``."""

    def __init__(self, catalog: ScenarioCatalog) -> None:
        self.catalog = catalog
        self._entries: list[SensorEntry] = list(catalog.cameras)
        self._id_to_idx: dict[str, int] = {e.sensor_id: i for i, e in enumerate(self._entries)}
        self._files_cache: dict[int, list[Path]] = {}

    @property
    def num_sensors(self) -> int:
        return len(self._entries)

    @property
    def sensor_ids(self) -> list[str]:
        return [e.sensor_id for e in self._entries]

    def _resolve_idx(self, sensor: int | str) -> int:
        if isinstance(sensor, str):
            if sensor not in self._id_to_idx:
                raise KeyError(
                    f"Unknown camera sensor {sensor!r}. Available: {self.sensor_ids}."
                )
            return self._id_to_idx[sensor]
        idx = int(sensor)
        if idx < 0 or idx >= self.num_sensors:
            raise IndexError(
                f"Camera sensor index {idx} out of range [0, {self.num_sensors})."
            )
        return idx

    def _files_for(self, idx: int) -> list[Path]:
        if idx not in self._files_cache:
            self._files_cache[idx] = self.catalog.list_sensor_files(self._entries[idx])
        return self._files_cache[idx]

    def properties(self, sensor: int | str = 0) -> dict[str, Any]:
        """Return camera intrinsics / extrinsics properties from ``scenario.yaml``."""
        return dict(self._entries[self._resolve_idx(sensor)].properties)

    def get_path(self, scene_idx: int, sensor: int | str = 0) -> Path:
        """Return the image file path for ``scene_idx`` without reading pixels into RAM."""
        files = self._files_for(self._resolve_idx(sensor))
        if scene_idx < 0 or scene_idx >= len(files):
            raise IndexError(
                f"Camera scene index {scene_idx} out of range [0, {len(files)})."
            )
        return files[scene_idx]

    def load(self, scene_idx: int, sensor: int | str = 0) -> np.ndarray:
        """Lazily load the RGB image for ``scene_idx`` as an ``(H, W, 3)`` NumPy array."""
        return _load_rgb_image(self.get_path(scene_idx, sensor=sensor))
