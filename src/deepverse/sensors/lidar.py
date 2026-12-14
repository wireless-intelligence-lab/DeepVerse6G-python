"""Lazy LiDAR point-cloud loader (pure-NumPy .pcd/.ply/.npy/.bin + optional Open3D fallback)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.catalog import ScenarioCatalog
from ._base import _BaseSensorLoader


class _UnsupportedPointCloudLayout(ValueError):
    """Raised when a .ply/.pcd uses an exotic layout (e.g. binary_compressed) needing Open3D."""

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


def _select_ply_columns(cols: list[str]) -> list[str]:
    if all(c in cols for c in ("x", "y", "z")):
        extra = [c for c in ("intensity", "i") if c in cols][:1]
        return ["x", "y", "z"] + extra
    return cols[:3]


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

        cols = [name for name, _ in vertex_props]
        selected_cols = _select_ply_columns(cols) if cols else []

        if fmt == "ascii":
            data = np.loadtxt(fh, dtype=np.float32, max_rows=vertex_count)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            if selected_cols and len(cols) <= data.shape[1]:
                idx = [cols.index(c) for c in selected_cols]
                return np.ascontiguousarray(data[:, idx], dtype=np.float32)
            return np.ascontiguousarray(data[:, : max(3, min(4, data.shape[1]))], dtype=np.float32)

        if fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            if any(pt not in _PLY_TYPE_MAP for _, pt in vertex_props):
                raise _UnsupportedPointCloudLayout(f"Unsupported PLY property type in {path}.")
            # Fast contiguous <f4 path when all vertex properties are float32
            if all(_PLY_TYPE_MAP.get(pt) == "f4" for _, pt in vertex_props):
                n_cols = len(vertex_props)
                raw = np.fromfile(fh, dtype=endian + "f4", count=vertex_count * n_cols)
                if raw.size != vertex_count * n_cols:
                    raise ValueError(f"Truncated binary PLY payload in {path}.")
                mat = raw.reshape(vertex_count, n_cols)
                idx = [cols.index(c) for c in selected_cols]
                return np.ascontiguousarray(mat[:, idx], dtype=np.float32)

            dt = np.dtype(
                [(name, endian + _PLY_TYPE_MAP[ptype]) for name, ptype in vertex_props]
            )
            structured = np.fromfile(fh, dtype=dt, count=vertex_count)
            if structured.size != vertex_count:
                raise ValueError(f"Truncated binary PLY payload in {path}.")
            return np.column_stack([structured[c].astype(np.float32) for c in selected_cols])

    raise _UnsupportedPointCloudLayout(f"Unsupported PLY format {fmt!r} in {path}.")


def _read_pcd_numpy(path: Path) -> np.ndarray:
    """Read ASCII or binary PCL ``.pcd`` (v0.7) point clouds in pure NumPy (returns float32 ``(N, 3)``)."""
    with open(path, "rb") as fh:
        fields: list[str] = []
        sizes: list[int] = []
        types: list[str] = []
        counts: list[int] = []
        n_points: int | None = None
        width: int = 0
        height: int = 1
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
            elif key == "WIDTH":
                width = int(parts[1])
            elif key == "HEIGHT":
                height = int(parts[1])
            elif key == "POINTS":
                n_points = int(parts[1])
            elif key == "DATA":
                data_mode = parts[1].lower()
                break

        if n_points is None:
            n_points = width * height
        if n_points == 0:
            return np.empty((0, 3), dtype=np.float32)

        if not counts:
            counts = [1] * len(fields)

        # Cumulative ASCII/flat column start offset for each field (handles COUNT > 1)
        col_offsets: list[int] = []
        off = 0
        for c in counts:
            col_offsets.append(off)
            off += c

        lower_fields = [f.lower() for f in fields]
        if all(c in lower_fields for c in ("x", "y", "z")):
            xyz_pos = [lower_fields.index(c) for c in ("x", "y", "z")]
            xyz_names = [fields[i] for i in xyz_pos]
            xyz_col_idx = [col_offsets[i] for i in xyz_pos]
        else:
            xyz_names = fields[:3]
            xyz_col_idx = col_offsets[:3] if len(col_offsets) >= 3 else [0, 1, 2]

        if data_mode == "ascii":
            total_cols = sum(counts)
            text = fh.read().decode("ascii", errors="replace")
            flat = np.fromstring(text, sep=" ", dtype=np.float32)
            if total_cols > 0 and flat.size >= n_points * total_cols:
                mat = flat[: n_points * total_cols].reshape(n_points, total_cols)
                return np.ascontiguousarray(mat[:, xyz_col_idx], dtype=np.float32)
            # Fallback to line-based parsing if non-numeric trailing columns exist
            rows = np.loadtxt(text.splitlines(), dtype=np.float32, usecols=xyz_col_idx, ndmin=2)
            return rows

        if data_mode == "binary":
            # Fast contiguous <f4 path (zero structured-array column-stack overhead)
            if (
                len(fields) == len(sizes) == len(types) == len(counts)
                and all(t == "F" and s == 4 and c == 1 for s, t, c in zip(sizes, types, counts))
            ):
                n_cols = len(fields)
                raw = np.fromfile(fh, dtype="<f4", count=n_points * n_cols)
                if raw.size != n_points * n_cols:
                    raise ValueError(f"Truncated binary PCD payload in {path}.")
                mat = raw.reshape(n_points, n_cols)
                return np.ascontiguousarray(mat[:, xyz_col_idx], dtype=np.float32)

            type_char = {"F": "f", "I": "i", "U": "u"}
            dtype_spec = []
            for fname, fsize, ftype, fcount in zip(fields, sizes, types, counts):
                if ftype not in type_char:
                    raise _UnsupportedPointCloudLayout(f"Unsupported PCD TYPE {ftype!r} in {path}.")
                base = f"<{type_char[ftype]}{fsize}"
                dtype_spec.append((fname, base) if fcount == 1 else (fname, base, (fcount,)))
            structured = np.fromfile(fh, dtype=np.dtype(dtype_spec), count=n_points)
            if structured.size != n_points:
                raise ValueError(f"Truncated binary PCD payload in {path}.")
            return np.column_stack([structured[c].astype(np.float32) for c in xyz_names])

    raise _UnsupportedPointCloudLayout(f"Unsupported PCD DATA mode {data_mode!r} in {path}.")


def load_point_cloud(path: str | Path, *, num_cols: int | None = None) -> np.ndarray:
    """Load a LiDAR scan (``.pcd``, ``.ply``, ``.npy``, or ``.bin``) as float32 ``(N, C)``.

    Parameters
    ----------
    num_cols : int | None
        Explicit column count for raw headerless ``.bin`` files (e.g., ``3`` for XYZ or
        ``4`` for KITTI XYZI). When ``None``, infers 4 if divisible by 4 else 3.
    """
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"Point cloud file not found: {fpath}")
    suffix = fpath.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(fpath), dtype=np.float32)
    if suffix == ".bin":
        raw = np.fromfile(fpath, dtype=np.float32)
        if num_cols is not None:
            cols = int(num_cols)
            if cols < 1 or raw.size % cols != 0:
                raise ValueError(
                    f"Binary point cloud {fpath} has {raw.size} float32 values, "
                    f"not divisible by num_cols={cols}."
                )
            return raw.reshape(-1, cols)
        if raw.size % 4 == 0:
            return raw.reshape(-1, 4)
        if raw.size % 3 == 0:
            return raw.reshape(-1, 3)
        raise ValueError(
            f"Binary point cloud {fpath} has {raw.size} float32 values (not divisible by 4 or 3); "
            "specify num_cols explicitly."
        )
    fallback_err: Exception | None = None
    if suffix == ".ply":
        try:
            return _read_ply_numpy(fpath)
        except _UnsupportedPointCloudLayout as exc:
            fallback_err = exc
    elif suffix == ".pcd":
        try:
            return _read_pcd_numpy(fpath)
        except _UnsupportedPointCloudLayout as exc:
            fallback_err = exc

    try:
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(fpath))
        return np.asarray(pcd.points, dtype=np.float32)
    except ImportError as exc:
        detail = f" ({fallback_err})" if fallback_err is not None else ""
        raise ImportError(
            f"Reading {suffix!r} point cloud {fpath}{detail} requires open3d (`pip install DeepVerse[vis]`)."
        ) from exc


class LiDARLoader(_BaseSensorLoader):
    """Lazy per-scene LiDAR point-cloud loader backed by ``ScenarioCatalog``."""

    _label = "LiDAR"

    def __init__(self, catalog: ScenarioCatalog) -> None:
        super().__init__(catalog, catalog.lidars)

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
