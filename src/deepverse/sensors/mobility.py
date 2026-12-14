"""Lazy moving-object trajectory, velocity, and bounding-box loader for DeepVerse.

Uses compact Struct-of-Arrays (SoA) NumPy storage internally (~20x lower RAM than
per-frame Python object dicts) with thread-safe lazy loading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
import warnings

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
    """Thread-safe lazy SoA loader for DeepVerse ``mobility.mat`` dynamic object trajectories."""

    def __init__(self, catalog: ScenarioCatalog) -> None:
        self.catalog = catalog
        self._mat_path: Path | None = (
            None
            if catalog.mobility_file is None
            else (catalog.scenario_root / catalog.mobility_file)
        )
        self._lock = Lock()
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._loaded: bool = False
        # Compact Struct-of-Arrays (SoA) buffers
        self._object_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._scene_indices: np.ndarray = np.empty(0, dtype=np.int64)
        self._type_indices: np.ndarray = np.empty(0, dtype=np.int32)
        self._type_names: list[str] = []
        self._positions: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._velocities: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._rotations: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._dimensions: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._extras: dict[int, dict[str, Any]] = {}
        self._scene_slices: dict[int, tuple[int, int]] = {}
        self._object_rows: dict[int, np.ndarray] = {}
        self._obj_scene_row: dict[tuple[int, int], int] = {}

    @property
    def available(self) -> bool:
        return self._mat_path is not None and self._mat_path.is_file()

    def __getstate__(self) -> dict[str, Any]:
        return {"catalog": self.catalog, "_mat_path": self._mat_path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.catalog = state["catalog"]
        self._mat_path = state["_mat_path"]
        self._lock = Lock()
        self._reset_buffers()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.available or self._mat_path is None:
                self._loaded = True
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

            known = {"id", "type", "location", "position", "velocity", "rotation", "dimensions"}
            oids: list[int] = []
            sidxs: list[int] = []
            tidxs: list[int] = []
            type_name_to_idx: dict[str, int] = {}
            type_names: list[str] = []
            positions: list[np.ndarray] = []
            velocities: list[np.ndarray] = []
            rotations: list[np.ndarray] = []
            dimensions: list[np.ndarray] = []
            extras: dict[int, dict[str, Any]] = {}
            scene_slices: dict[int, tuple[int, int]] = {}
            obj_rows_list: dict[int, list[int]] = {}
            obj_scene_row: dict[tuple[int, int], int] = {}

            # Align scene keys with catalog.scene_ids when lengths match (e.g. non-0-based scene IDs)
            cat_sids = self.catalog.scene_ids
            if len(cat_sids) > 0 and len(raw_scenes) > 0 and len(cat_sids) != len(raw_scenes):
                warnings.warn(
                    f"Mobility file {self._mat_path.name} has {len(raw_scenes)} scenes while "
                    f"catalog discovered {len(cat_sids)} scenes; falling back to 0-based mobility indexing.",
                    UserWarning,
                    stacklevel=2,
                )
            use_cat_sids = len(cat_sids) == len(raw_scenes) and len(cat_sids) > 0

            for t, sample in enumerate(raw_scenes):
                if not isinstance(sample, dict):
                    continue
                sid = int(cat_sids[t]) if use_cat_sids else t
                objs = sample.get("objects", [])
                if isinstance(objs, dict):
                    objs = [objs]
                elif objs is None:
                    objs = []
                elif isinstance(objs, np.ndarray):
                    objs = [objs.item()] if objs.ndim == 0 else list(objs.ravel())

                start_row = len(oids)
                for obj in objs:
                    if not isinstance(obj, dict) or "id" not in obj:
                        continue
                    row = len(oids)
                    oid = int(obj["id"])
                    raw_type = obj.get("type")
                    if isinstance(raw_type, np.ndarray):
                        raw_type = raw_type.item() if raw_type.size == 1 else tuple(raw_type.ravel().tolist())
                    type_info = type_map.get(raw_type, {}) if not isinstance(raw_type, (list, dict)) else {}
                    type_name = str(type_info.get("name", raw_type if raw_type is not None else "unknown"))
                    t_i = type_name_to_idx.get(type_name)
                    if t_i is None:
                        t_i = len(type_names)
                        type_name_to_idx[type_name] = t_i
                        type_names.append(type_name)

                    oids.append(oid)
                    sidxs.append(sid)
                    tidxs.append(t_i)
                    positions.append(_as_vec3(obj.get("location", obj.get("position"))))
                    velocities.append(_as_vec3(obj.get("velocity")))
                    rotations.append(_as_vec3(obj.get("rotation")))
                    dimensions.append(
                        _as_vec3(obj.get("dimensions", type_info.get("dimensions")), default=0.0)
                    )
                    extra = {k: v for k, v in obj.items() if k not in known}
                    if extra:
                        extras[row] = extra

                    obj_rows_list.setdefault(oid, []).append(row)
                    obj_scene_row[(oid, sid)] = row

                scene_slices[sid] = (start_row, len(oids))

            if oids:
                self._object_ids = np.asarray(oids, dtype=np.int64)
                self._scene_indices = np.asarray(sidxs, dtype=np.int64)
                self._type_indices = np.asarray(tidxs, dtype=np.int32)
                self._type_names = type_names
                self._positions = np.stack(positions, axis=0)
                self._velocities = np.stack(velocities, axis=0)
                self._rotations = np.stack(rotations, axis=0)
                self._dimensions = np.stack(dimensions, axis=0)
                self._extras = extras
                self._scene_slices = scene_slices
                self._object_rows = {
                    oid: np.asarray(rows, dtype=np.int64) for oid, rows in obj_rows_list.items()
                }
                self._obj_scene_row = obj_scene_row

            self._loaded = True

    def _row_to_state(self, row: int) -> ObjectState:
        return ObjectState(
            object_id=int(self._object_ids[row]),
            scene_idx=int(self._scene_indices[row]),
            object_type=self._type_names[int(self._type_indices[row])],
            position=self._positions[row].copy(),
            velocity=self._velocities[row].copy(),
            rotation=self._rotations[row].copy(),
            dimensions=self._dimensions[row].copy(),
            extra=dict(self._extras.get(row, {})),
        )

    @property
    def object_ids(self) -> list[int]:
        """Sorted list of all moving object IDs in the scenario."""
        self._ensure_loaded()
        return sorted(self._object_rows.keys())

    def get_scene(self, scene_idx: int) -> list[ObjectState]:
        """Return states of all moving objects present at ``scene_idx``."""
        self._ensure_loaded()
        bounds = self._scene_slices.get(int(scene_idx))
        if bounds is None:
            return []
        start, end = bounds
        return [self._row_to_state(r) for r in range(start, end)]

    def get_object(self, object_id: int, scene_idx: int) -> ObjectState:
        """Return the ``ObjectState`` for ``object_id`` at ``scene_idx``."""
        self._ensure_loaded()
        oid = int(object_id)
        if oid not in self._object_rows:
            raise KeyError(f"Unknown object_id {oid}. Available: {self.object_ids}.")
        sidx = int(scene_idx)
        row = self._obj_scene_row.get((oid, sidx))
        if row is None:
            raise KeyError(f"Object {oid} is not present at scene_idx={sidx}.")
        return self._row_to_state(row)

    def trajectory(self, object_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scene_indices, positions_xyz)`` for ``object_id`` across all visible scenes."""
        self._ensure_loaded()
        oid = int(object_id)
        rows = self._object_rows.get(oid)
        if rows is None:
            raise KeyError(f"Unknown object_id {oid}. Available: {self.object_ids}.")
        scenes = self._scene_indices[rows].copy()
        positions = self._positions[rows].copy()
        if scenes.size > 1 and np.any(scenes[1:] < scenes[:-1]):
            order = np.argsort(scenes)
            scenes = scenes[order]
            positions = positions[order]
        return scenes, positions

    def __repr__(self) -> str:
        return (
            f"MobilityLoader(available={self.available}, "
            f"loaded={self._loaded}, file={self._mat_path.name if self._mat_path else None!r})"
        )
