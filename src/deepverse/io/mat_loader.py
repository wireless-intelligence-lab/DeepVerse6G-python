"""Fast per-scene Wireless InSite / DeepVerse ``.mat`` path reader with prefetching & LRU caching.

Reads only the required MATLAB variables (``channels``, ``rx_locs``, ``tx_loc``),
converts raw ``(8|10, P)`` path matrices straight into frozen ``Paths`` objects,
and supports background ``ThreadPoolExecutor`` prefetching to hide SSD I/O latency
during GPU synthesis.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
import scipy.io

from ..physics.constants import REFERENCE_TX_POWER_DBM, dbm_to_watts
from ..physics.paths import Paths
from .catalog import ScenarioCatalog

DEFAULT_POWER_NORMALIZATION_DB: float = REFERENCE_TX_POWER_DBM
LinkType = Literal["bs-bs", "bs-ue"]


def _empty_paths(carrier_freq: float) -> Paths:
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


def _empty_link_data(
    scene_id: int,
    link_type: LinkType,
    tx_idx: int,
    rx_idx: int,
    carrier_freq: float,
) -> LinkData:
    nan_loc = np.full(3, np.nan, dtype=np.float64)
    return LinkData(
        scene_id=int(scene_id),
        tx_idx=int(tx_idx),
        rx_idx=int(rx_idx),
        link_type=link_type,
        paths=_empty_paths(carrier_freq),
        tx_loc=nan_loc.copy(),
        rx_loc=nan_loc.copy(),
        distance=float("nan"),
        pathloss_db=float("nan"),
    )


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
    mat = np.ascontiguousarray(path_matrix, dtype=np.float64)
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
        if int(max_num_paths) < 0:
            raise ValueError(f"max_num_paths must be >= 0, got {max_num_paths}.")
        if int(max_num_paths) == 0:
            return _empty_paths(carrier_freq)
        if int(max_num_paths) < mat.shape[1]:
            mat = np.ascontiguousarray(mat[:, : int(max_num_paths)])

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
        self._tx_loc_cache_maxsize: int = max(256, self._cache_maxsize)
        self._tx_loc_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._lock = Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._tx_loc_cache.clear()

    def __getstate__(self) -> dict[str, object]:
        return {
            "catalog": self.catalog,
            "carrier_freq": self.carrier_freq,
            "power_normalization_db": self.power_normalization_db,
            "_cache_maxsize": self._cache_maxsize,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.catalog = state["catalog"]  # type: ignore[assignment]
        self.carrier_freq = float(state["carrier_freq"])  # type: ignore[arg-type]
        self.power_normalization_db = float(state["power_normalization_db"])  # type: ignore[arg-type]
        self._cache_maxsize = int(state["_cache_maxsize"])  # type: ignore[arg-type]
        self._cache = OrderedDict()
        self._tx_loc_cache_maxsize = max(256, self._cache_maxsize)
        self._tx_loc_cache = OrderedDict()
        self._lock = Lock()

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

    def _tx_loc_cache_put(self, cache_key: tuple[int, int], loc: np.ndarray) -> None:
        with self._lock:
            self._tx_loc_cache[cache_key] = loc.copy()
            self._tx_loc_cache.move_to_end(cache_key)
            while len(self._tx_loc_cache) > self._tx_loc_cache_maxsize:
                self._tx_loc_cache.popitem(last=False)

    @staticmethod
    def _safe_loc_row(rx_locs: np.ndarray, idx: int) -> np.ndarray:
        arr = np.asarray(rx_locs, dtype=np.float64)
        if arr.ndim == 2:
            if 0 <= idx < arr.shape[0] and arr.shape[1] >= 3:
                return arr[idx, :3].copy()
            return np.full(3, np.nan, dtype=np.float64)
        flat = arr.reshape(-1)
        if idx == 0 and flat.size >= 3:
            return flat[:3].copy()
        return np.full(3, np.nan, dtype=np.float64)

    def _extract_tx_loc(
        self,
        mat: dict[str, np.ndarray],
        scene_id: int,
        tx_bs_0based: int,
    ) -> np.ndarray:
        cache_key = (int(scene_id), int(tx_bs_0based))
        if "tx_loc" in mat and np.asarray(mat["tx_loc"]).size >= 3:
            loc = np.asarray(mat["tx_loc"], dtype=np.float64).reshape(-1)[:3].copy()
            self._tx_loc_cache_put(cache_key, loc)
            return loc
        with self._lock:
            cached = self._tx_loc_cache.get(cache_key)
            if cached is not None:
                self._tx_loc_cache.move_to_end(cache_key)
        if cached is not None:
            return cached.copy()
        bs_mat_path = self.catalog.bs_bs_mat_path(scene_id, tx_bs_0based)
        if bs_mat_path.is_file():
            bs_mat = scipy.io.loadmat(bs_mat_path, variable_names=["rx_locs"])
            if "rx_locs" in bs_mat:
                loc = self._safe_loc_row(bs_mat["rx_locs"], tx_bs_0based)
                self._tx_loc_cache_put(cache_key, loc)
                return loc.copy()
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
        if int(tx_bs) < 0 or int(rx_bs) < 0:
            raise IndexError(f"BS indices must be >= 0, got tx_bs={tx_bs}, rx_bs={rx_bs}.")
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
        if int(tx_bs) < 0 or int(ue_idx) < 0:
            raise IndexError(f"Link indices must be >= 0, got tx_bs={tx_bs}, ue_idx={ue_idx}.")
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

    def load_scene_links(
        self,
        scene_id: int,
        links: Iterable[tuple[LinkType, int, int]],
        *,
        max_num_paths: int | None = None,
        allow_missing: bool = False,
    ) -> dict[tuple[LinkType, int, int], LinkData]:
        """Load multiple links for a single scene, reading each underlying ``.mat`` file ONCE.

        When ``allow_missing=True`` (used during ``pack_scenario`` on dynamic CARLA scenes where
        early scenes may have 0 spawned vehicles), missing BS-UE/BS-BS files or out-of-range UE
        entries emit an empty 0-path ``LinkData`` instead of raising.
        """
        sid = int(scene_id)
        results: dict[tuple[LinkType, int, int], LinkData] = {}

        bs_bs_groups: dict[int, list[int]] = {}
        bs_ue_groups: dict[tuple[Path, int, int], list[int]] = {}

        for lt, tx, rx in links:
            tx_i, rx_i = int(tx), int(rx)
            if lt == "bs-bs":
                bs_bs_groups.setdefault(tx_i, []).append(rx_i)
            elif lt == "bs-ue":
                try:
                    mat_path, ue_start = self.catalog.bs_ue_mat_path(sid, tx_i, rx_i)
                except FileNotFoundError:
                    if allow_missing:
                        results[("bs-ue", tx_i, rx_i)] = _empty_link_data(
                            sid, "bs-ue", tx_i, rx_i, self.carrier_freq
                        )
                        continue
                    raise
                bs_ue_groups.setdefault((mat_path, tx_i, int(ue_start)), []).append(rx_i)
            else:
                raise ValueError(f"Unknown link_type {lt!r}; expected 'bs-bs' or 'bs-ue'.")

        # 1. Read each BS-BS .mat file ONCE (also caches tx_loc for BS-UE files!)
        for tx_i, rx_list in bs_bs_groups.items():
            mat_path = self.catalog.bs_bs_mat_path(sid, tx_i)
            if not mat_path.is_file():
                if allow_missing:
                    for rx_i in rx_list:
                        results[("bs-bs", tx_i, rx_i)] = _empty_link_data(
                            sid, "bs-bs", tx_i, rx_i, self.carrier_freq
                        )
                    continue
                raise FileNotFoundError(f"BS-BS ray-tracing file not found: {mat_path}")
            mat = scipy.io.loadmat(mat_path, variable_names=["channels", "rx_locs", "tx_loc"])
            if "tx_loc" in mat and np.asarray(mat["tx_loc"]).size >= 3:
                tx_loc = np.asarray(mat["tx_loc"], dtype=np.float64).reshape(-1)[:3].copy()
            elif "rx_locs" in mat:
                tx_loc = self._safe_loc_row(mat["rx_locs"], tx_i)
            else:
                tx_loc = np.full(3, np.nan, dtype=np.float64)
            self._tx_loc_cache_put((sid, tx_i), tx_loc)

            channels_obj = mat["channels"]
            rx_locs = mat["rx_locs"]
            for rx_i in rx_list:
                try:
                    path_matrix = _unwrap_channel_matrix(channels_obj, rx_i)
                    rx_loc, dist, pl = self._extract_rx_meta(rx_locs, rx_i)
                except IndexError:
                    if allow_missing:
                        results[("bs-bs", tx_i, rx_i)] = _empty_link_data(
                            sid, "bs-bs", tx_i, rx_i, self.carrier_freq
                        )
                        continue
                    raise
                paths = raydata_matrix_to_paths(
                    path_matrix,
                    carrier_freq=self.carrier_freq,
                    max_num_paths=max_num_paths,
                    power_normalization_db=self.power_normalization_db,
                )
                results[("bs-bs", tx_i, rx_i)] = LinkData(
                    scene_id=sid,
                    tx_idx=tx_i,
                    rx_idx=rx_i,
                    link_type="bs-bs",
                    paths=paths,
                    tx_loc=tx_loc.copy(),
                    rx_loc=rx_loc,
                    distance=dist,
                    pathloss_db=pl,
                )

        # 2. Read each BS-UE .mat file ONCE
        for (mat_path, tx_i, ue_start), ue_list in bs_ue_groups.items():
            if not mat_path.is_file():
                if allow_missing:
                    for ue_i in ue_list:
                        results[("bs-ue", tx_i, ue_i)] = _empty_link_data(
                            sid, "bs-ue", tx_i, ue_i, self.carrier_freq
                        )
                    continue
                raise FileNotFoundError(f"BS-UE ray-tracing file not found: {mat_path}")
            mat = scipy.io.loadmat(mat_path, variable_names=["channels", "rx_locs", "tx_loc"])
            tx_loc = self._extract_tx_loc(mat, sid, tx_i)
            channels_obj = mat["channels"]
            rx_locs = mat["rx_locs"]
            for ue_i in ue_list:
                local_idx = ue_i - ue_start
                try:
                    path_matrix = _unwrap_channel_matrix(channels_obj, local_idx)
                    rx_loc, dist, pl = self._extract_rx_meta(rx_locs, local_idx)
                except IndexError:
                    if allow_missing:
                        results[("bs-ue", tx_i, ue_i)] = _empty_link_data(
                            sid, "bs-ue", tx_i, ue_i, self.carrier_freq
                        )
                        continue
                    raise
                paths = raydata_matrix_to_paths(
                    path_matrix,
                    carrier_freq=self.carrier_freq,
                    max_num_paths=max_num_paths,
                    power_normalization_db=self.power_normalization_db,
                )
                results[("bs-ue", tx_i, ue_i)] = LinkData(
                    scene_id=sid,
                    tx_idx=tx_i,
                    rx_idx=ue_i,
                    link_type="bs-ue",
                    paths=paths,
                    tx_loc=tx_loc.copy(),
                    rx_loc=rx_loc,
                    distance=dist,
                    pathloss_db=pl,
                )

        return results

    def __repr__(self) -> str:
        return (
            f"MatPathReader(scenario={self.catalog.scenario_name!r}, "
            f"scenes={self.catalog.num_scenes}, f_0={self.carrier_freq/1e9:.3g} GHz)"
        )

    def iter_prefetch(
        self,
        scene_ids: Iterable[int],
        *,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        max_num_paths: int | None = None,
        num_workers: int = 4,
        max_prefetch: int | None = None,
    ) -> Iterator[LinkData]:
        """Stream ``LinkData`` in order with bounded sliding-window background prefetching."""
        it = iter(scene_ids)
        if num_workers <= 1:
            for sid in it:
                yield self.load_link(
                    sid,
                    link_type=link_type,
                    tx_idx=tx_idx,
                    rx_idx=rx_idx,
                    max_num_paths=max_num_paths,
                )
            return

        workers = int(num_workers)
        window = max(1, 2 * workers if max_prefetch is None else int(max_prefetch))

        def _load(sid: int) -> LinkData:
            return self.load_link(
                sid,
                link_type=link_type,
                tx_idx=tx_idx,
                rx_idx=rx_idx,
                max_num_paths=max_num_paths,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: deque[Future[LinkData]] = deque()
            for _ in range(window):
                try:
                    sid = next(it)
                except StopIteration:
                    break
                pending.append(pool.submit(_load, sid))

            while pending:
                fut = pending.popleft()
                try:
                    nxt = next(it)
                    pending.append(pool.submit(_load, nxt))
                except StopIteration:
                    pass
                yield fut.result()
