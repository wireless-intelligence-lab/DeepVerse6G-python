"""Lazy LiDAR point-cloud loader (pure-NumPy .ply/.npy/.bin + optional Open3D fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..io.catalog import ScenarioCatalog, SensorEntry

_PLY_TYPE_MAP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _read_ply_numpy(path: Path) -> np.ndarray:
    """Read ASCII or binary_little_endian/big_endian ``.ply`` vertex coordinates in pure NumPy."""
    with open(path, "rb") as fh:
        fmt: str | None = None
        vertex_count = 0
        in_vertex = False
        vertex_props: list[tuple[str, str]] = []

        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format" and len(parts) >= 2:
                fmt = parts[1]
            elif parts[0] == "element" and len(parts) >= 3:
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if len(parts) >= 3 and parts[1] != "list":
                    vertex_props.append((parts[2], parts[1]))

        if vertex_count == 0:
            return np.empty((0, 3), dtype=np.float32)

        if fmt == "ascii":
            data = np.loadtxt(fh, dtype=np.float32, max_rows=vertex_count)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            return data[:, : max(3, min(4, data.shape[1]))]

        if fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            cols = [name for name, _ in vertex_props]
            # Fast contiguous <f4 path when all vertex properties are float32
            if all(_PLY_TYPE_MAP.get(pt) == "f4" for _, pt in vertex_props):
                n_cols = len(vertex_props)
                raw = np.fromfile(fh, dtype=endian + "f4", count=vertex_count * n_cols)
                mat = raw.reshape(vertex_count, n_cols)
                if all(c in cols for c in ("x", "y", "z")):
                    extra = [c for c in ("intensity", "i") if c in cols][:1]
                    idx = [cols.index(c) for c in (["x", "y", "z"] + extra)]
                    return np.ascontiguousarray(mat[:, idx], dtype=np.float32)
                return np.ascontiguousarray(mat[:, :3], dtype=np.float32)

            dt = np.dtype(
                [(name, endian + _PLY_TYPE_MAP[ptype]) for name, ptype in vertex_props]
            )
            structured = np.fromfile(fh, dtype=dt, count=vertex_count)
            xyz_cols = ["x", "y", "z"]
            if all(c in cols for c in xyz_cols):
                extra = [c for c in ("intensity", "i") if c in cols][:1]
                selected = xyz_cols + extra
                return np.column_stack([structured[c].astype(np.float32) for c in selected])
            return np.column_stack([structured[c].astype(np.float32) for c in cols[:3]])

    raise ValueError(f"Unsupported PLY format {fmt!r} in {path}.")


def _read_pcd_numpy(path: Path) -> np.ndarray:
    """Read ASCII or binary PCL ``.pcd`` (v0.7) point clouds in pure NumPy (returns float32 ``(N, 3)``)."""
    with open(path, "rb") as fh:
        fields: list[str] = []
        sizes: list[int] = []
        types: list[str] = []
        counts: list[int] = []
        n_points: int = 0
        data_mode: str | None = None

        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PCD header: {path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            if key == "FIELDS":
                fields = parts[1:]
            elif key == "SIZE":
                sizes = [int(x) for x in parts[1:]]
            elif key == "TYPE":
                types = [x.upper() for x in parts[1:]]
            elif key == "COUNT":
                counts = [int(x) for x in parts[1:]]
            elif key == "POINTS":
                n_points = int(parts[1])
            elif key == "DATA":
                data_mode = parts[1].lower()
                break

        if n_points == 0:
            return np.empty((0, 3), dtype=np.float32)

        if not counts:
            counts = [1] * len(fields)

        # Resolve column indices for x, y, z (default to first 3 columns if unnamed)
        lower_fields = [f.lower() for f in fields]
        if all(c in lower_fields for c in ("x", "y", "z")):
            xyz_names = [fields[lower_fields.index(c)] for c in ("x", "y", "z")]
            xyz_idx = [lower_fields.index(c) for c in ("x", "y", "z")]
        else:
            xyz_names = fields[:3]
            xyz_idx = [0, 1, 2]

        if data_mode == "ascii":
            total_cols = sum(counts)
            text = fh.read().decode("ascii", errors="replace")
            flat = np.fromstring(text, sep=" ", dtype=np.float32)
            if total_cols > 0 and flat.size >= n_points * total_cols:
                mat = flat[: n_points * total_cols].reshape(n_points, total_cols)
                return np.ascontiguousarray(mat[:, xyz_idx], dtype=np.float32)
            # Fallback to line-based parsing if non-numeric trailing columns exist
            rows = np.loadtxt(text.splitlines(), dtype=np.float32, usecols=xyz_idx, ndmin=2)
            return rows

        if data_mode == "binary":
            # Fast contiguous <f4 path (zero structured-array column-stack overhead)
            if (
                len(fields) == len(sizes) == len(types) == len(counts)
                and all(t == "F" and s == 4 and c == 1 for s, t, c in zip(sizes, types, counts))
            ):
                n_cols = len(fields)
                raw = np.fromfile(fh, dtype="<f4", count=n_points * n_cols)
                mat = raw.reshape(n_points, n_cols)
                return np.ascontiguousarray(mat[:, xyz_idx], dtype=np.float32)

            type_char = {"F": "f", "I": "i", "U": "u"}
            dtype_spec = []
            for fname, fsize, ftype, fcount in zip(fields, sizes, types, counts):
                base = f"<{type_char[ftype]}{fsize}"
                dtype_spec.append((fname, base) if fcount == 1 else (fname, base, (fcount,)))
            structured = np.fromfile(fh, dtype=np.dtype(dtype_spec), count=n_points)
            return np.column_stack([structured[c].astype(np.float32) for c in xyz_names])

    raise ValueError(f"Unsupported PCD DATA mode {data_mode!r} in {path}.")


def load_point_cloud(path: Path, *, num_cols: int | None = None) -> np.ndarray:
    """Load a LiDAR scan (``.pcd``, ``.ply``, ``.npy``, or ``.bin``) as float32 ``(N, C)``.

    Parameters
    ----------
    num_cols : int | None
        Explicit column count for raw headerless ``.bin`` files (e.g., ``3`` for XYZ or
        ``4`` for KITTI XYZI). When ``None``, infers 4 if divisible by 4 else 3.
    """
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    if suffix == ".bin":
        raw = np.fromfile(path, dtype=np.float32)
        if num_cols is not None:
            cols = int(num_cols)
            if cols < 1 or raw.size % cols != 0:
                raise ValueError(
                    f"Binary point cloud {path} has {raw.size} float32 values, "
                    f"not divisible by num_cols={cols}."
                )
            return raw.reshape(-1, cols)
        if raw.size % 4 == 0:
            return raw.reshape(-1, 4)
        if raw.size % 3 == 0:
            return raw.reshape(-1, 3)
        raise ValueError(
            f"Binary point cloud {path} has {raw.size} float32 values (not divisible by 4 or 3); "
            "specify num_cols explicitly."
        )
    if suffix == ".ply":
        try:
            return _read_ply_numpy(path)
        except Exception:
            pass  # Fall through to open3d if exotic PLY layout
    if suffix == ".pcd":
        try:
            return _read_pcd_numpy(path)
        except Exception:
            pass  # Fall through to open3d for binary_compressed PCD

    try:
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(path))
        return np.asarray(pcd.points, dtype=np.float32)
    except ImportError as exc:
        raise ImportError(
            f"Reading {suffix!r} point cloud {path} requires open3d (`pip install DeepVerse[vis]`)."
        ) from exc


class LiDARLoader:
    """Lazy per-scene LiDAR point-cloud loader backed by ``ScenarioCatalog``."""

    def __init__(self, catalog: ScenarioCatalog) -> None:
        self.catalog = catalog
        self._entries: list[SensorEntry] = list(catalog.lidars)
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
                    f"Unknown LiDAR sensor {sensor!r}. Available: {self.sensor_ids}."
                )
            return self._id_to_idx[sensor]
        idx = int(sensor)
        if idx < 0 or idx >= self.num_sensors:
            raise IndexError(
                f"LiDAR sensor index {idx} out of range [0, {self.num_sensors})."
            )
        return idx

    def _files_for(self, idx: int) -> list[Path]:
        if idx not in self._files_cache:
            self._files_cache[idx] = self.catalog.list_sensor_files(self._entries[idx])
        return self._files_cache[idx]

    def properties(self, sensor: int | str = 0) -> dict[str, Any]:
        """Return LiDAR sensor properties from ``scenario.yaml``."""
        return dict(self._entries[self._resolve_idx(sensor)].properties)

    def get_path(self, scene_idx: int, sensor: int | str = 0) -> Path:
        """Return the LiDAR scan file path for ``scene_idx`` without loading points."""
        files = self._files_for(self._resolve_idx(sensor))
        if scene_idx < 0 or scene_idx >= len(files):
            raise IndexError(
                f"LiDAR scene index {scene_idx} out of range [0, {len(files)})."
            )
        return files[scene_idx]

    def load(
        self,
        scene_idx: int,
        sensor: int | str = 0,
        *,
        num_cols: int | None = None,
    ) -> np.ndarray:
        """Lazily load point cloud ``(N_pts, 3+)`` for ``scene_idx``."""
        idx = self._resolve_idx(sensor)
        cols = num_cols
        if cols is None and "num_cols" in self._entries[idx].properties:
            cols = int(self._entries[idx].properties["num_cols"])
        return load_point_cloud(self.get_path(scene_idx, sensor=idx), num_cols=cols)
