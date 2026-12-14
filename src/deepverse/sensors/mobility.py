"""Lazy moving-object trajectory, velocity, and bounding-box loader for DeepVerse."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from ..io.catalog import ScenarioCatalog


@dataclass(frozen=True)
class ObjectState:
    """State of a dynamic object at a single scene timestamp."""

    object_id: int
    scene_idx: int
    object_type: str
    position: np.ndarray  # (3,) meters
    velocity: np.ndarray  # (3,) m/s
    rotation: np.ndarray  # (3,) degrees/rad as stored in mobility.mat
    dimensions: np.ndarray  # (3,) bounding-box (length, width, height) meters
    extra: dict[str, Any] = field(default_factory=dict)


def _as_vec3(val: Any, default: float = 0.0) -> np.ndarray:
    if val is None:
        return np.full(3, default, dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.size == 3:
        return arr.copy()
    if arr.size == 1:
        return np.full(3, float(arr[0]), dtype=np.float64)
    out = np.full(3, default, dtype=np.float64)
    out[: min(3, arr.size)] = arr[: min(3, arr.size)]
    return out


class MobilityLoader:
    """Lazy loader for DeepVerse ``mobility.mat`` dynamic object trajectories."""

    def __init__(self, catalog: ScenarioCatalog) -> None:
        self.catalog = catalog
        self._mat_path: Path | None = (
            None
            if catalog.mobility_file is None
            else (catalog.scenario_root / catalog.mobility_file)
        )
        self._loaded: bool = False
        self._by_scene: dict[int, list[ObjectState]] = {}
        self._by_object: dict[int, dict[int, ObjectState]] = {}

    @property
    def available(self) -> bool:
        return self._mat_path is not None and self._mat_path.is_file()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.available or self._mat_path is None:
            return

        mat = scipy.io.loadmat(self._mat_path, simplify_cells=True)
        raw_types = mat.get("object_info", [])
        if isinstance(raw_types, dict):
            raw_types = [raw_types]
        type_map: dict[Any, dict[str, Any]] = {}
        for item in raw_types:
            if isinstance(item, dict) and "id" in item:
                type_map[item["id"]] = item

        raw_scenes = mat.get("scene", [])
        if isinstance(raw_scenes, dict):
            raw_scenes = [raw_scenes]

        for t, sample in enumerate(raw_scenes):
            if not isinstance(sample, dict):
                continue
            objs = sample.get("objects", [])
            if isinstance(objs, dict):
                objs = [objs]
            elif objs is None:
                objs = []

            states: list[ObjectState] = []
            for obj in objs:
                if not isinstance(obj, dict) or "id" not in obj:
                    continue
                oid = int(obj["id"])
                type_info = type_map.get(obj.get("type"), {})
                type_name = str(type_info.get("name", obj.get("type", "unknown")))
                dims = _as_vec3(
                    obj.get("dimensions", type_info.get("dimensions")),
                    default=0.0,
                )
                pos = _as_vec3(obj.get("location", obj.get("position")))
                vel = _as_vec3(obj.get("velocity"))
                rot = _as_vec3(obj.get("rotation"))

                known = {"id", "type", "location", "position", "velocity", "rotation", "dimensions"}
                extra = {k: v for k, v in obj.items() if k not in known}
                st = ObjectState(
                    object_id=oid,
                    scene_idx=t,
                    object_type=type_name,
                    position=pos,
                    velocity=vel,
                    rotation=rot,
                    dimensions=dims,
                    extra=extra,
                )
                states.append(st)
                self._by_object.setdefault(oid, {})[t] = st

            self._by_scene[t] = states

    @property
    def object_ids(self) -> list[int]:
        """Sorted list of all moving object IDs in the scenario."""
        self._ensure_loaded()
        return sorted(self._by_object.keys())

    def get_scene(self, scene_idx: int) -> list[ObjectState]:
        """Return states of all moving objects present at ``scene_idx``."""
        self._ensure_loaded()
        return list(self._by_scene.get(int(scene_idx), []))

    def get_object(self, object_id: int, scene_idx: int) -> ObjectState:
        """Return the ``ObjectState`` for ``object_id`` at ``scene_idx``."""
        self._ensure_loaded()
        oid = int(object_id)
        if oid not in self._by_object:
            raise KeyError(f"Unknown object_id {oid}. Available: {self.object_ids}.")
        sidx = int(scene_idx)
        if sidx not in self._by_object[oid]:
            raise KeyError(f"Object {oid} is not present at scene_idx={sidx}.")
        return self._by_object[oid][sidx]

    def trajectory(self, object_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scene_indices, positions_xyz)`` for ``object_id`` across all visible scenes."""
        self._ensure_loaded()
        oid = int(object_id)
        if oid not in self._by_object:
            raise KeyError(f"Unknown object_id {oid}. Available: {self.object_ids}.")
        items = sorted(self._by_object[oid].items(), key=lambda kv: kv[0])
        scenes = np.array([k for k, _ in items], dtype=np.int64)
        positions = np.stack([v.position for _, v in items], axis=0)
        return scenes, positions
