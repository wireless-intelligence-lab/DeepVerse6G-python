"""Fast per-scene Wireless InSite / DeepVerse ``.mat`` path reader with prefetching & LRU caching.

Reads only the required MATLAB variables (``channels``, ``rx_locs``, ``tx_loc``),
converts raw ``(8|10, P)`` path matrices straight into frozen ``Paths`` objects,
and supports background ``ThreadPoolExecutor`` prefetching to hide SSD I/O latency
during GPU synthesis.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterable, Iterator, Literal

import numpy as np
import scipy.io

from ..physics.constants import dbm_to_watts
from ..physics.paths import Paths
from .catalog import ScenarioCatalog

DEFAULT_POWER_NORMALIZATION_DB = 30.0
LinkType = Literal["bs-bs", "bs-ue"]


@dataclass(frozen=True)
class LinkData:
    """Raw global-frame ray-tracing data for a single ``(scene, tx, rx)`` link."""

    scene_id: int
    tx_idx: int
    rx_idx: int
    link_type: LinkType
    paths: Paths
    tx_loc: np.ndarray  # (3,) meters
    rx_loc: np.ndarray  # (3,) meters
    distance: float  # meters (NaN if absent)
    pathloss_db: float  # dB (NaN if absent)


def _unwrap_channel_matrix(channels_obj: np.ndarray, local_idx: int) -> np.ndarray:
    """Safely extract the 2D numeric ``(num_features, num_paths)`` matrix from MATLAB cell/struct arrays.

    Handles both real Wireless InSite ``dtype=[('p', 'O')]`` MATLAB structs (``channels[0][rx][0][0]['p']``)
    and plain nested object cell arrays.
    """
    arr = np.asarray(channels_obj)
    # Typical MATLAB cell layout: shape (1, N_rx) where element [0, local_idx] is a (1, 1) struct/object
    if arr.ndim == 2 and arr.shape[0] == 1:
        cell = arr[0, local_idx]
    elif arr.ndim == 1:
        cell = arr[local_idx]
    else:
        cell = arr.reshape(-1)[local_idx]

    # Peel nested 1x1 MATLAB cell and structured-dtype wrappers (e.g. dtype=[('p', 'O')], np.void)
    while True:
        if isinstance(cell, np.void):
            cell = cell["p"] if (cell.dtype.names and "p" in cell.dtype.names) else cell[0]
            continue
        if isinstance(cell, np.ndarray):
            if cell.dtype.names:
                if cell.size == 0:
                    return np.empty((10, 0), dtype=np.float64)
                first = cell.reshape(-1)[0]
                cell = first["p"] if "p" in cell.dtype.names else first[0]
                continue
            if cell.dtype == object and cell.size == 1:
                cell = cell.reshape(-1)[0]
                continue
        break

    mat = np.asarray(cell, dtype=np.float64)
    if mat.size == 0:
        return np.empty((10, 0), dtype=np.float64)
    if mat.ndim == 1:
        # Single-path edge case where MATLAB squeezed (F, 1) -> (F,)
        return mat.reshape(-1, 1)
    return mat


def raydata_matrix_to_paths(
    path_matrix: np.ndarray,
    carrier_freq: float,
    *,
    max_num_paths: int | None = None,
    power_normalization_db: float = DEFAULT_POWER_NORMALIZATION_DB,
) -> Paths:
    """Convert a raw Wireless InSite ``(8|10, P)`` path matrix directly into a ``Paths`` object.

    Row layout (matching DeepVerse / DeepMIMO `.mat` files):
    - 0: phase (degrees)
    - 1: ToA (seconds)
    - 2: rx power (dBm, shifted by ``power_normalization_db`` before dBm->Watts)
    - 3: DoA_phi (degrees)
    - 4: DoA_theta (degrees)
    - 5: DoD_phi (degrees)
    - 6: DoD_theta (degrees)
    - 7: LoS status
    - 8: Doppler_vel (m/s, optional)
    - 9: Doppler_acc (m/s^2, optional)
    """
    mat = np.asarray(path_matrix, dtype=np.float64)
    if mat.size == 0 or mat.shape[1] == 0:
        empty = np.empty(0, dtype=np.float64)
        return Paths(
            power=empty,
            phase=empty,
            toa=empty,
            dod_theta=empty,
            dod_phi=empty,
            doa_theta=empty,
            doa_phi=empty,
            carrier_freq=carrier_freq,
            doppler_vel=empty,
            doppler_acc=empty,
            los=np.empty(0, dtype=np.int8),
            antenna_applied=False,
        )

    if mat.shape[0] < 8:
        raise ValueError(
            f"Expected ray-tracing path matrix with >= 8 feature rows, got shape {mat.shape}."
        )

    if max_num_paths is not None:
        mat = mat[:, : min(int(max_num_paths), mat.shape[1])]

    has_doppler = mat.shape[0] >= 10
    los_raw = mat[7]
    los = np.where(np.isfinite(los_raw), los_raw, -1).astype(np.int8)
    return Paths(
        power=np.asarray(dbm_to_watts(mat[2] + power_normalization_db), dtype=np.float64),
        phase=np.radians(mat[0]),
        toa=mat[1],
        doa_phi=np.radians(mat[3]),
        doa_theta=np.radians(mat[4]),
        dod_phi=np.radians(mat[5]),
        dod_theta=np.radians(mat[6]),
        los=los,
        doppler_vel=mat[8] if has_doppler else None,
        doppler_acc=mat[9] if has_doppler else None,
        carrier_freq=carrier_freq,
        antenna_applied=False,
    )


class MatPathReader:
    """Fast per-scene ``.mat`` reader with optional LRU RAM cache and threaded prefetching."""

    def __init__(
        self,
        catalog: ScenarioCatalog,
        *,
        power_normalization_db: float | None = None,
        cache_maxsize: int = 0,
    ) -> None:
        if catalog.wireless_params is None:
            raise ValueError(
                f"Scenario {catalog.scenario_name!r} has no wireless/params.mat metadata."
            )
        self.catalog = catalog
        self.carrier_freq: float = catalog.wireless_params.carrier_freq
        if power_normalization_db is None:
            # Normalize ray-tracing received power from params.mat transmit_power to 1 W (30 dBm)
            self.power_normalization_db: float = (
                DEFAULT_POWER_NORMALIZATION_DB - float(catalog.wireless_params.tx_power_dbm)
            )
        else:
            self.power_normalization_db = float(power_normalization_db)
        self._cache_maxsize: int = max(0, int(cache_maxsize))
        self._cache: OrderedDict[tuple[LinkType, int, int, int, int | None], LinkData] = OrderedDict()
        self._lock = Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _cache_get(
        self, key: tuple[LinkType, int, int, int, int | None]
    ) -> LinkData | None:
        if self._cache_maxsize <= 0:
            return None
        with self._lock:
            item = self._cache.get(key)
            if item is not None:
                self._cache.move_to_end(key)
            return item

    def _cache_put(
        self, key: tuple[LinkType, int, int, int, int | None], value: LinkData
    ) -> None:
        if self._cache_maxsize <= 0:
            return
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_maxsize:
                self._cache.popitem(last=False)

    def _extract_rx_meta(self, rx_locs: np.ndarray, local_idx: int) -> tuple[np.ndarray, float, float]:
        row = np.asarray(rx_locs, dtype=np.float64)
        if row.ndim == 2:
            row = row[local_idx]
        loc = row[:3].copy()
        dist = float(row[3]) if row.shape[0] > 3 else float("nan")
        pl = float(row[4]) if row.shape[0] > 4 else float("nan")
        return loc, dist, pl

    def _extract_tx_loc(
        self,
        mat: dict[str, np.ndarray],
        scene_id: int,
        tx_bs_0based: int,
    ) -> np.ndarray:
        if "tx_loc" in mat and np.asarray(mat["tx_loc"]).size >= 3:
            return np.asarray(mat["tx_loc"], dtype=np.float64).reshape(-1)[:3].copy()
        bs_mat_path = self.catalog.bs_bs_mat_path(scene_id, tx_bs_0based)
        if bs_mat_path.is_file():
            bs_mat = scipy.io.loadmat(bs_mat_path, variable_names=["rx_locs"])
            if "rx_locs" in bs_mat:
                return np.asarray(bs_mat["rx_locs"], dtype=np.float64)[tx_bs_0based, :3].copy()
        return np.full(3, np.nan, dtype=np.float64)

    def load_bs_bs(
        self,
        scene_id: int,
        tx_bs: int = 0,
        rx_bs: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        """Load raw global-frame BS-to-BS (including monostatic radar) paths for one scene."""
        key: tuple[LinkType, int, int, int, int | None] = (
            "bs-bs",
            int(scene_id),
            int(tx_bs),
            int(rx_bs),
            max_num_paths,
        )
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        mat_path = self.catalog.bs_bs_mat_path(scene_id, tx_bs)
        if not mat_path.is_file():
            raise FileNotFoundError(f"BS-BS ray-tracing file not found: {mat_path}")

        mat = scipy.io.loadmat(mat_path, variable_names=["channels", "rx_locs", "tx_loc"])
        path_matrix = _unwrap_channel_matrix(mat["channels"], rx_bs)
        paths = raydata_matrix_to_paths(
            path_matrix,
            carrier_freq=self.carrier_freq,
            max_num_paths=max_num_paths,
            power_normalization_db=self.power_normalization_db,
        )
        rx_loc, dist, pl = self._extract_rx_meta(mat["rx_locs"], rx_bs)
        tx_loc = self._extract_tx_loc(mat, scene_id, tx_bs)

        result = LinkData(
            scene_id=int(scene_id),
            tx_idx=int(tx_bs),
            rx_idx=int(rx_bs),
            link_type="bs-bs",
            paths=paths,
            tx_loc=tx_loc,
            rx_loc=rx_loc,
            distance=dist,
            pathloss_db=pl,
        )
        self._cache_put(key, result)
        return result

    def load_bs_ue(
        self,
        scene_id: int,
        tx_bs: int = 0,
        ue_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        """Load raw global-frame BS-to-UE communication paths for one scene."""
        key: tuple[LinkType, int, int, int, int | None] = (
            "bs-ue",
            int(scene_id),
            int(tx_bs),
            int(ue_idx),
            max_num_paths,
        )
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        mat_path, ue_start = self.catalog.bs_ue_mat_path(scene_id, tx_bs, ue_idx)
        if not mat_path.is_file():
            raise FileNotFoundError(f"BS-UE ray-tracing file not found: {mat_path}")

        mat = scipy.io.loadmat(mat_path, variable_names=["channels", "rx_locs", "tx_loc"])
        local_idx = int(ue_idx) - int(ue_start)
        path_matrix = _unwrap_channel_matrix(mat["channels"], local_idx)
        paths = raydata_matrix_to_paths(
            path_matrix,
            carrier_freq=self.carrier_freq,
            max_num_paths=max_num_paths,
            power_normalization_db=self.power_normalization_db,
        )
        rx_loc, dist, pl = self._extract_rx_meta(mat["rx_locs"], local_idx)
        tx_loc = self._extract_tx_loc(mat, scene_id, tx_bs)

        result = LinkData(
            scene_id=int(scene_id),
            tx_idx=int(tx_bs),
            rx_idx=int(ue_idx),
            link_type="bs-ue",
            paths=paths,
            tx_loc=tx_loc,
            rx_loc=rx_loc,
            distance=dist,
            pathloss_db=pl,
        )
        self._cache_put(key, result)
        return result

    def load_link(
        self,
        scene_id: int,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        """Unified dispatcher for loading either a ``bs-bs`` or ``bs-ue`` link."""
        if link_type == "bs-bs":
            return self.load_bs_bs(scene_id, tx_bs=tx_idx, rx_bs=rx_idx, max_num_paths=max_num_paths)
        if link_type == "bs-ue":
            return self.load_bs_ue(scene_id, tx_bs=tx_idx, ue_idx=rx_idx, max_num_paths=max_num_paths)
        raise ValueError(f"Unknown link_type {link_type!r}; expected 'bs-bs' or 'bs-ue'.")

    def iter_prefetch(
        self,
        scene_ids: Iterable[int],
        *,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        max_num_paths: int | None = None,
        num_workers: int = 4,
    ) -> Iterator[LinkData]:
        """Stream ``LinkData`` in order using background threads to overlap `.mat` I/O with compute."""
        ids = list(scene_ids)
        if not ids:
            return
        if num_workers <= 1 or len(ids) == 1:
            for sid in ids:
                yield self.load_link(
                    sid,
                    link_type=link_type,
                    tx_idx=tx_idx,
                    rx_idx=rx_idx,
                    max_num_paths=max_num_paths,
                )
            return

        def _load(sid: int) -> LinkData:
            return self.load_link(
                sid,
                link_type=link_type,
                tx_idx=tx_idx,
                rx_idx=rx_idx,
                max_num_paths=max_num_paths,
            )

        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            yield from pool.map(_load, ids)
