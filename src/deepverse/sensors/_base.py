"""Shared base class for lazy per-frame sensor loaders (camera, LiDAR)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..io.catalog import ScenarioCatalog, SensorEntry


class _BaseSensorLoader:
    """Common indexing, sensor-ID resolution, and lazy file listing for camera/LiDAR loaders."""

    _label: str = "sensor"

    def __init__(self, catalog: ScenarioCatalog, entries: Sequence[SensorEntry]) -> None:
        self.catalog = catalog
        self._entries: list[SensorEntry] = list(entries)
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
                    f"Unknown {self._label} sensor {sensor!r}. Available: {self.sensor_ids}."
                )
            return self._id_to_idx[sensor]
        idx = int(sensor)
        if idx < 0 or idx >= self.num_sensors:
            raise IndexError(
                f"{self._label.capitalize()} sensor index {idx} out of range [0, {self.num_sensors})."
            )
        return idx

    def _files_for(self, idx: int) -> list[Path]:
        if idx not in self._files_cache:
            self._files_cache[idx] = self.catalog.list_sensor_files(self._entries[idx])
        return self._files_cache[idx]

    def properties(self, sensor: int | str = 0) -> dict[str, Any]:
        """Return sensor metadata/extrinsics from ``scenario.yaml``."""
        return dict(self._entries[self._resolve_idx(sensor)].properties)

    def get_path(self, scene_idx: int, sensor: int | str = 0) -> Path:
        """Return the file path for ``scene_idx`` without reading file contents into RAM."""
        files = self._files_for(self._resolve_idx(sensor))
        if scene_idx < 0 or scene_idx >= len(files):
            raise IndexError(
                f"{self._label.capitalize()} scene index {scene_idx} out of range [0, {len(files)})."
            )
        return files[scene_idx]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(num_sensors={self.num_sensors}, ids={self.sensor_ids!r})"
