"""Unified ``PathStore`` interface and optional sharded CSR packer (HDF5 & NumPy NPZ).

Design goals:
- Keep raw per-scene ``.mat`` scenario folders as a fast, zero-conversion default.
- Offer an opt-in ``pack_scenario()`` packer producing slice-downloadable shards
  (e.g., 500 scenes/shard) with flat CSR offset arrays:
  - ``toa`` stored in ``float64`` (preserving picosecond delay accuracy)
  - angles, power, phase, and Doppler stored in ``float32`` + compression (~2x smaller than ``.mat``)
  - ``format="npz"`` works with zero extra dependencies; ``format="h5"`` uses ``h5py`` for O(1)
    partial slicing without decompressing a whole shard.
  - Atomic ``*.tmp`` writes + ``manifest.json`` enable safe ``resume=True`` restarts.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ..physics.constants import DEFAULT_SHARD_SIZE
from ..physics.paths import Paths
from ._shard_utils import (
    ShardFormat,
    ShardHandleCache,
    atomic_write_json,
    has_h5py,
    optional_tqdm,
    remove_stale_shards,
    resolve_shard_format,
    unique_tmp_path,
)
from .catalog import ScenarioCatalog, ScenarioParams
from .mat_loader import LinkData, LinkType, MatPathReader

SHARD_STORE_SCHEMA_VERSION = 1


def _link_key(link_type: LinkType, tx_idx: int, rx_idx: int) -> str:
    return f"{link_type}_tx{int(tx_idx)}_rx{int(rx_idx)}"


@runtime_checkable
class PathStore(Protocol):
    """Common read interface shared by raw ``.mat`` folders and packed sharded stores."""

    carrier_freq: float

    def load_bs_bs(
        self,
        scene_id: int,
        tx_bs: int = 0,
        rx_bs: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData: ...

    def load_bs_ue(
        self,
        scene_id: int,
        tx_bs: int = 0,
        ue_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData: ...

    def load_link(
        self,
        scene_id: int,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData: ...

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
    ) -> Iterator[LinkData]: ...


def _pack_link_arrays(items: list[LinkData]) -> dict[str, np.ndarray]:
    """Concatenate a shard's per-scene ``LinkData`` into flat CSR arrays."""
    n_scenes = len(items)
    offsets = np.zeros(n_scenes + 1, dtype=np.int64)
    for i, item in enumerate(items):
        offsets[i + 1] = offsets[i] + item.paths.num_paths

    total_p = int(offsets[-1])
    if total_p == 0:
        toa = np.empty(0, dtype=np.float64)
        features = np.empty((0, 8), dtype=np.float32)
        los = np.empty(0, dtype=np.int8)
    else:
        toa = np.concatenate([it.paths.toa for it in items]).astype(np.float64, copy=False)
        features = np.empty((total_p, 8), dtype=np.float32)
        features[:, 0] = np.concatenate([it.paths.power for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 1] = np.concatenate([it.paths.phase for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 2] = np.concatenate([it.paths.dod_theta for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 3] = np.concatenate([it.paths.dod_phi for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 4] = np.concatenate([it.paths.doa_theta for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 5] = np.concatenate([it.paths.doa_phi for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 6] = np.concatenate([it.paths.doppler_vel for it in items]).astype(
            np.float32, copy=False
        )
        features[:, 7] = np.concatenate([it.paths.doppler_acc for it in items]).astype(
            np.float32, copy=False
        )
        los = np.concatenate(
            [
                it.paths.los
                if it.paths.los is not None
                else np.zeros(it.paths.num_paths, dtype=np.int8)
                for it in items
            ]
        ).astype(np.int8, copy=False)

    tx_locs = np.stack([it.tx_loc for it in items], axis=0).astype(np.float64, copy=False)
    rx_locs = np.stack([it.rx_loc for it in items], axis=0).astype(np.float64, copy=False)
    distances = np.array([it.distance for it in items], dtype=np.float32)
    pathloss_db = np.array([it.pathloss_db for it in items], dtype=np.float32)

    return {
        "offsets": offsets,
        "toa": toa,
        "features": features,
        "los": los,
        "tx_locs": tx_locs,
        "rx_locs": rx_locs,
        "distances": distances,
        "pathloss_db": pathloss_db,
    }


def _write_shard_h5(
    shard_path: Path,
    link_payloads: dict[str, dict[str, np.ndarray]],
    compression: str | None = "lzf",
) -> None:
    import h5py

    tmp_path = unique_tmp_path(shard_path)
    try:
        with h5py.File(tmp_path, "w") as h5f:
            for lkey, arrays in link_payloads.items():
                grp = h5f.create_group(lkey)
                for name, arr in arrays.items():
                    # Skip compression/chunking on tiny/empty arrays
                    use_comp = compression if arr.size >= 64 else None
                    chunks: tuple[int, ...] | None = None
                    if use_comp is not None and arr.shape[0] > 0:
                        if name == "features" and arr.ndim == 2:
                            chunks = (min(arr.shape[0], 16384), arr.shape[1])
                        elif name in ("tx_locs", "rx_locs") and arr.ndim == 2:
                            chunks = (1, arr.shape[1])
                        elif arr.ndim == 1:
                            chunks = (min(arr.shape[0], 65536),)
                    grp.create_dataset(name, data=arr, compression=use_comp, chunks=chunks)
        os.replace(tmp_path, shard_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_shard_npz(
    shard_path: Path,
    link_payloads: dict[str, dict[str, np.ndarray]],
) -> None:
    tmp_path = unique_tmp_path(shard_path)
    try:
        flat: dict[str, np.ndarray] = {}
        for lkey, arrays in link_payloads.items():
            for name, arr in arrays.items():
                flat[f"{lkey}__{name}"] = arr
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(fh, **flat)
        os.replace(tmp_path, shard_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _unpack_path_slice(
    container: Any,
    prefix: str,
    sl: slice,
    carrier_freq: float,
    *,
    copy_arrays: bool,
) -> Paths:
    """Unpack one scene's CSR path slice from either an HDF5 group or an NPZ dict."""
    toa_raw = container[f"{prefix}toa"][sl]
    toa = np.asarray(toa_raw, dtype=np.float64)
    if copy_arrays:
        toa = toa.copy()
    feat_key = f"{prefix}features"
    if feat_key in container:
        feat = np.asarray(container[feat_key][sl], dtype=np.float64)
        power = np.ascontiguousarray(feat[:, 0])
        phase = np.ascontiguousarray(feat[:, 1])
        dod_theta = np.ascontiguousarray(feat[:, 2])
        dod_phi = np.ascontiguousarray(feat[:, 3])
        doa_theta = np.ascontiguousarray(feat[:, 4])
        doa_phi = np.ascontiguousarray(feat[:, 5])
        dop_vel = np.ascontiguousarray(feat[:, 6])
        dop_acc = np.ascontiguousarray(feat[:, 7])
    else:
        def _arr(name: str) -> np.ndarray:
            a = np.asarray(container[f"{prefix}{name}"][sl], dtype=np.float64)
            return a.copy() if copy_arrays else a

        power = _arr("power")
        phase = _arr("phase")
        dod_theta = _arr("dod_theta")
        dod_phi = _arr("dod_phi")
        doa_theta = _arr("doa_theta")
        doa_phi = _arr("doa_phi")
        dop_vel = _arr("doppler_vel")
        dop_acc = _arr("doppler_acc")

    los = np.asarray(container[f"{prefix}los"][sl], dtype=np.int8)
    if copy_arrays:
        los = los.copy()
    return Paths(
        power=power,
        phase=phase,
        toa=toa,
        dod_theta=dod_theta,
        dod_phi=dod_phi,
        doa_theta=doa_theta,
        doa_phi=doa_phi,
        carrier_freq=carrier_freq,
        doppler_vel=dop_vel,
        doppler_acc=dop_acc,
        los=los,
        antenna_applied=False,
    )


def pack_scenario(
    scenario_root: str | Path,
    out_dir: str | Path,
    *,
    shard_size: int = DEFAULT_SHARD_SIZE,
    format: ShardFormat = "auto",
    scenes: list[int] | None = None,
    links: list[tuple[LinkType, int, int]] | None = None,
    max_num_paths: int | None = None,
    compression: str | None = "lzf",
    num_workers: int = 4,
    resume: bool = True,
    overwrite: bool = False,
    progress: bool = True,
) -> Path:
    """Pack a raw per-scene ``.mat`` DeepVerse scenario into compressed CSR shards.

    Parameters
    ----------
    scenario_root : str | Path
        Path to the source DeepVerse scenario folder (containing ``wireless/params.mat``).
    out_dir : str | Path
        Destination directory where ``manifest.json`` and ``shard_XXXX.{h5|npz}`` are written.
    shard_size : int
        Number of scenes per shard file (default 500 -> ~14 slice-downloadable shards for DT31).
    format : {"auto", "h5", "npz"}
        ``"h5"`` requires ``h5py``; ``"npz"`` uses pure NumPy compressed zip archives;
        ``"auto"`` chooses ``"h5"`` when ``h5py`` is installed and ``"npz"`` otherwise.
    scenes : list[int] | None
        Explicit subset of scene IDs to pack; ``None`` packs all discovered scenes.
    links : list[tuple[LinkType, int, int]] | None
        Links ``(link_type, tx_idx, rx_idx)`` to pack. Defaults to all BS-BS links and
        all BS-UE links discovered in the scenario.
    resume : bool
        If True and ``manifest.json`` already exists in ``out_dir``, skips already-completed shards.
    overwrite : bool
        If True, rebuilds all shards from scratch even if present.
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}.")
    if max_num_paths is not None and int(max_num_paths) < 0:
        raise ValueError(f"max_num_paths must be >= 0, got {max_num_paths}.")

    resolved_fmt = resolve_shard_format(format)

    catalog = ScenarioCatalog.discover(scenario_root)
    if catalog.wireless_params is None:
        raise ValueError(f"Scenario {catalog.scenario_name!r} has no wireless/params.mat.")

    reader = MatPathReader(catalog)
    target_scenes = list(catalog.scene_ids) if scenes is None else list(scenes)
    if not target_scenes:
        raise ValueError("No scenes available to pack.")

    if links is None:
        target_links: list[tuple[LinkType, int, int]] = []
        bs_indices = (
            [bs1 - 1 for bs1 in catalog.bs_ids_1based]
            if catalog.bs_ids_1based
            else list(range(catalog.wireless_params.num_bs))
        )
        n_sc = len(target_scenes)
        probe_sids = [
            target_scenes[i]
            for i in sorted({0, n_sc // 4, n_sc // 2, (3 * n_sc) // 4, n_sc - 1})
        ]
        for tx in bs_indices:
            if any(catalog.bs_bs_mat_path(sid, tx).is_file() for sid in probe_sids):
                for rx in bs_indices:
                    target_links.append(("bs-bs", tx, rx))
            for ue in range(catalog.num_ue_estimate):
                target_links.append(("bs-ue", tx, ue))
    else:
        target_links = [(lt, int(tx), int(rx)) for lt, tx, rx in links]

    if not target_links:
        raise ValueError("No wireless links found to pack.")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    if overwrite:
        remove_stale_shards(out_path)
    manifest_path = out_path / "manifest.json"

    requested_link_keys = [_link_key(lt, tx, rx) for lt, tx, rx in target_links]
    wp_dict = asdict(catalog.wireless_params)
    completed_shards: dict[str, dict[str, Any]] = {}
    if resume and not overwrite and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_link_keys = [item["key"] for item in existing.get("links", [])]
        if existing.get("scenario_name") != catalog.scenario_name:
            raise ValueError(
                f"Existing pack in {out_path} belongs to scenario {existing.get('scenario_name')!r}, "
                f"not {catalog.scenario_name!r}. Pass overwrite=True to rebuild."
            )
        if existing.get("wireless_params") != wp_dict:
            raise ValueError(
                f"Existing pack in {out_path} has different wireless_params than "
                f"{catalog.scenario_name!r}. Pass overwrite=True to rebuild."
            )
        if existing.get("scene_ids") != target_scenes:
            raise ValueError(
                f"Existing pack in {out_path} has different scene_ids than requested. "
                "Pass overwrite=True to rebuild."
            )
        if existing.get("format") != resolved_fmt or existing.get("shard_size") != shard_size:
            raise ValueError(
                f"Existing pack in {out_path} has format={existing.get('format')!r}, "
                f"shard_size={existing.get('shard_size')} (requested {resolved_fmt!r}, {shard_size}). "
                "Pass overwrite=True to rebuild."
            )
        if existing_link_keys != requested_link_keys:
            raise ValueError(
                f"Existing pack in {out_path} has different links ({existing_link_keys}) "
                f"than requested ({requested_link_keys}). Pass overwrite=True to rebuild."
            )
        if existing.get("max_num_paths") != max_num_paths:
            raise ValueError(
                f"Existing pack in {out_path} has max_num_paths={existing.get('max_num_paths')!r} "
                f"(requested {max_num_paths!r}). Pass overwrite=True to rebuild."
            )
        for sh in existing.get("shards", []):
            if (out_path / sh["filename"]).is_file():
                completed_shards[sh["filename"]] = sh

    shard_entries: list[dict[str, Any]] = []
    manifest_base: dict[str, Any] = {
        "store_type": "sharded_paths",
        "schema_version": SHARD_STORE_SCHEMA_VERSION,
        "format": resolved_fmt,
        "scenario_name": catalog.scenario_name,
        "wireless_params": wp_dict,
        "scene_ids": target_scenes,
        "bs_ids_1based": catalog.bs_ids_1based,
        "num_ue": catalog.num_ue_estimate,
        "shard_size": shard_size,
        "max_num_paths": max_num_paths,
        "links": [
            {"link_type": lt, "tx_idx": tx, "rx_idx": rx, "key": _link_key(lt, tx, rx)}
            for lt, tx, rx in target_links
        ],
    }

    shard_starts = list(range(0, len(target_scenes), shard_size))
    pbar = optional_tqdm(len(target_scenes), f"Packing {catalog.scenario_name}") if progress else None

    try:
        for shard_idx, start in enumerate(shard_starts):
            shard_scenes = target_scenes[start : start + shard_size]
            fname = f"shard_{shard_idx:04d}.{resolved_fmt}"
            shard_file = out_path / fname

            if fname in completed_shards and completed_shards[fname]["scene_ids"] == shard_scenes:
                shard_entries.append(completed_shards[fname])
                if pbar is not None:
                    pbar.update(len(shard_scenes))
                continue

            # Inverted scene-first loop: reads each scene's .mat files ONCE across all links!
            per_link_items: dict[tuple[LinkType, int, int], list[LinkData]] = {
                link: [] for link in target_links
            }
            if num_workers <= 1 or len(shard_scenes) == 1:
                scene_results = []
                for sid in shard_scenes:
                    scene_results.append(
                        reader.load_scene_links(
                            sid, target_links, max_num_paths=max_num_paths, allow_missing=True
                        )
                    )
                    if pbar is not None:
                        pbar.update(1)
            else:
                workers = int(num_workers)
                window = max(2, 2 * workers)
                scene_results = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    s_it = iter(shard_scenes)
                    pending: deque[Future[dict[tuple[LinkType, int, int], LinkData]]] = deque()
                    for _ in range(window):
                        try:
                            sid = next(s_it)
                        except StopIteration:
                            break
                        pending.append(
                            pool.submit(
                                reader.load_scene_links,
                                sid,
                                target_links,
                                max_num_paths=max_num_paths,
                                allow_missing=True,
                            )
                        )
                    while pending:
                        fut = pending.popleft()
                        try:
                            nxt = next(s_it)
                            pending.append(
                                pool.submit(
                                    reader.load_scene_links,
                                    nxt,
                                    target_links,
                                    max_num_paths=max_num_paths,
                                    allow_missing=True,
                                )
                            )
                        except StopIteration:
                            pass
                        scene_results.append(fut.result())
                        if pbar is not None:
                            pbar.update(1)

            for scene_map in scene_results:
                for link in target_links:
                    per_link_items[link].append(scene_map[link])

            link_payloads: dict[str, dict[str, np.ndarray]] = {
                _link_key(lt, tx, rx): _pack_link_arrays(per_link_items[(lt, tx, rx)])
                for lt, tx, rx in target_links
            }

            if resolved_fmt == "h5":
                _write_shard_h5(shard_file, link_payloads, compression=compression)
            else:
                _write_shard_npz(shard_file, link_payloads)

            shard_entries.append(
                {
                    "filename": fname,
                    "scene_ids": shard_scenes,
                    "num_scenes": len(shard_scenes),
                }
            )
            # Checkpoint manifest as in-progress (complete=False) for safe resume
            atomic_write_json(
                manifest_path, {**manifest_base, "complete": False, "shards": shard_entries}
            )
    finally:
        if pbar is not None:
            pbar.close()

    atomic_write_json(manifest_path, {**manifest_base, "complete": True, "shards": shard_entries})
    return out_path


class ShardedPathStore:
    """Lazy CSR reader for packed sharded ``.h5`` or ``.npz`` path stores."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        shard_cache_size: int | None = None,
        link_cache_maxsize: int = 0,
        allow_partial: bool = False,
    ) -> None:
        self.store_dir = Path(store_dir).resolve()
        manifest_path = self.store_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Sharded store manifest not found: {manifest_path}")

        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("store_type") != "sharded_paths":
            raise ValueError(
                f"Directory {self.store_dir} is not a sharded_paths store "
                f"(store_type={self.manifest.get('store_type')!r})."
            )
        if self.manifest.get("schema_version") != SHARD_STORE_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible sharded_paths schema_version "
                f"{self.manifest.get('schema_version')!r} (expected {SHARD_STORE_SCHEMA_VERSION})."
            )

        self.format: Literal["h5", "npz"] = self.manifest["format"]
        if self.format == "h5" and not has_h5py():
            raise ImportError(
                f"Store {self.store_dir} uses HDF5 shards; install h5py (`pip install DeepVerse[io]`)."
            )

        self.scenario_name: str = self.manifest["scenario_name"]
        self.wireless_params = ScenarioParams(**self.manifest["wireless_params"])
        self.carrier_freq: float = self.wireless_params.carrier_freq
        self.bs_ids_1based: list[int] = list(self.manifest["bs_ids_1based"])
        self.num_ue: int = int(self.manifest["num_ue"])
        self.available_links: set[str] = {item["key"] for item in self.manifest["links"]}

        # Map scene_id -> (shard_filename, local_scene_idx)
        self._scene_map: dict[int, tuple[str, int]] = {}
        present_scene_ids: list[int] = []
        for sh in self.manifest.get("shards", []):
            fname = sh["filename"]
            for local_i, sid in enumerate(sh["scene_ids"]):
                sid_i = int(sid)
                self._scene_map[sid_i] = (fname, local_i)
                present_scene_ids.append(sid_i)

        declared_scene_ids = [int(s) for s in self.manifest["scene_ids"]]
        is_complete = bool(self.manifest.get("complete", True)) and len(self._scene_map) == len(
            declared_scene_ids
        )
        if not is_complete:
            if not allow_partial:
                raise RuntimeError(
                    f"Sharded path store at {self.store_dir} is incomplete "
                    f"({len(self._scene_map)}/{len(declared_scene_ids)} scenes packed). "
                    "Re-run `pack_scenario(..., resume=True)` to finish or pass allow_partial=True."
                )
            self.scene_ids: list[int] = present_scene_ids
        else:
            self.scene_ids = declared_scene_ids

        # Lightweight HDF5 handles can cache 32 shards; decompressed NPZ dicts default to 2 shards
        default_cache = 32 if self.format == "h5" else 2
        self._shard_cache_size = max(
            1, int(default_cache if shard_cache_size is None else shard_cache_size)
        )
        self._handles = ShardHandleCache(self.format, self._shard_cache_size)
        # Lightweight per-(shard, link) metadata cache (offsets, tx_locs, rx_locs, distances, pl)
        self._meta_cache: dict[
            tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._link_cache_maxsize = max(0, int(link_cache_maxsize))
        self._link_cache: OrderedDict[tuple[LinkType, int, int, int, int | None], LinkData] = OrderedDict()
        self._lock = Lock()
        self._allow_partial = bool(allow_partial)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "store_dir": self.store_dir,
            "_shard_cache_size": self._shard_cache_size,
            "_link_cache_maxsize": self._link_cache_maxsize,
            "_allow_partial": self._allow_partial,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            state["store_dir"],
            shard_cache_size=state["_shard_cache_size"],
            link_cache_maxsize=state["_link_cache_maxsize"],
            allow_partial=state.get("_allow_partial", False),
        )

    def close(self) -> None:
        """Close any cached HDF5 file handles."""
        self._handles.close()
        with self._lock:
            self._meta_cache.clear()
            self._link_cache.clear()

    def __enter__(self) -> ShardedPathStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _read_slice(
        self,
        filename: str,
        lkey: str,
        local_idx: int,
        max_num_paths: int | None,
    ) -> tuple[Paths, np.ndarray, np.ndarray, float, float]:
        if max_num_paths is not None and int(max_num_paths) < 0:
            raise ValueError(f"max_num_paths must be >= 0, got {max_num_paths}.")
        shard_path = self.store_dir / filename

        if self.format == "h5":
            # Hold handle lock across lookup AND read (eliminates TOCTOU eviction race)
            with self._handles.lock:
                shard = self._handles.get_locked(shard_path)
                grp = shard[lkey]
                mkey = (filename, lkey)
                meta = self._meta_cache.get(mkey)
                if meta is None:
                    meta = (
                        np.asarray(grp["offsets"][:], dtype=np.int64),
                        np.asarray(grp["tx_locs"][:], dtype=np.float64),
                        np.asarray(grp["rx_locs"][:], dtype=np.float64),
                        np.asarray(grp["distances"][:], dtype=np.float32),
                        np.asarray(grp["pathloss_db"][:], dtype=np.float32),
                    )
                    if len(self._meta_cache) > max(64, 4 * self._shard_cache_size):
                        self._meta_cache.clear()
                    self._meta_cache[mkey] = meta
                offsets, tx_locs_arr, rx_locs_arr, dists_arr, pls_arr = meta

                p0 = int(offsets[local_idx])
                p1 = int(offsets[local_idx + 1])
                if max_num_paths is not None:
                    p1 = min(p1, p0 + int(max_num_paths))
                paths = _unpack_path_slice(
                    grp, "", slice(p0, p1), self.carrier_freq, copy_arrays=False
                )
                tx_loc = tx_locs_arr[local_idx].copy()
                rx_loc = rx_locs_arr[local_idx].copy()
                dist = float(dists_arr[local_idx])
                pl = float(pls_arr[local_idx])
        else:
            with self._handles.lock:
                shard = self._handles.get_locked(shard_path)
            prefix = f"{lkey}__"
            offsets = shard[f"{prefix}offsets"]
            p0 = int(offsets[local_idx])
            p1 = int(offsets[local_idx + 1])
            if max_num_paths is not None:
                p1 = min(p1, p0 + int(max_num_paths))
            paths = _unpack_path_slice(
                shard, prefix, slice(p0, p1), self.carrier_freq, copy_arrays=True
            )
            tx_loc = shard[f"{prefix}tx_locs"][local_idx].astype(np.float64, copy=True)
            rx_loc = shard[f"{prefix}rx_locs"][local_idx].astype(np.float64, copy=True)
            dist = float(shard[f"{prefix}distances"][local_idx])
            pl = float(shard[f"{prefix}pathloss_db"][local_idx])

        return paths, tx_loc, rx_loc, dist, pl

    def load_link(
        self,
        scene_id: int,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        if int(tx_idx) < 0 or int(rx_idx) < 0:
            raise IndexError(f"Link indices must be >= 0, got tx_idx={tx_idx}, rx_idx={rx_idx}.")
        key: tuple[LinkType, int, int, int, int | None] = (
            link_type,
            int(scene_id),
            int(tx_idx),
            int(rx_idx),
            max_num_paths,
        )
        if self._link_cache_maxsize > 0:
            with self._lock:
                cached = self._link_cache.get(key)
                if cached is not None:
                    self._link_cache.move_to_end(key)
                    return cached

        if int(scene_id) not in self._scene_map:
            raise KeyError(f"Scene {scene_id} not found in sharded store {self.store_dir}.")
        lkey = _link_key(link_type, tx_idx, rx_idx)
        if lkey not in self.available_links:
            raise KeyError(
                f"Link {lkey!r} not packed in store {self.store_dir} "
                f"(available: {sorted(self.available_links)})."
            )

        fname, local_idx = self._scene_map[int(scene_id)]
        paths, tx_loc, rx_loc, dist, pl = self._read_slice(fname, lkey, local_idx, max_num_paths)
        result = LinkData(
            scene_id=int(scene_id),
            tx_idx=int(tx_idx),
            rx_idx=int(rx_idx),
            link_type=link_type,
            paths=paths,
            tx_loc=tx_loc,
            rx_loc=rx_loc,
            distance=dist,
            pathloss_db=pl,
        )

        if self._link_cache_maxsize > 0:
            with self._lock:
                self._link_cache[key] = result
                self._link_cache.move_to_end(key)
                while len(self._link_cache) > self._link_cache_maxsize:
                    self._link_cache.popitem(last=False)
        return result

    def load_bs_bs(
        self,
        scene_id: int,
        tx_bs: int = 0,
        rx_bs: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        return self.load_link(
            scene_id, link_type="bs-bs", tx_idx=tx_bs, rx_idx=rx_bs, max_num_paths=max_num_paths
        )

    def load_bs_ue(
        self,
        scene_id: int,
        tx_bs: int = 0,
        ue_idx: int = 0,
        *,
        max_num_paths: int | None = None,
    ) -> LinkData:
        return self.load_link(
            scene_id, link_type="bs-ue", tx_idx=tx_bs, rx_idx=ue_idx, max_num_paths=max_num_paths
        )

    def iter_prefetch(
        self,
        scene_ids: Iterable[int],
        *,
        link_type: LinkType = "bs-bs",
        tx_idx: int = 0,
        rx_idx: int = 0,
        max_num_paths: int | None = None,
        num_workers: int = 1,
        max_prefetch: int | None = None,
    ) -> Iterator[LinkData]:
        it = iter(scene_ids)
        # Sharded reads are already contiguous in memory/OS page cache; avoid HDF5 thread contention
        if num_workers <= 1 or self.format == "h5":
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
        window = max(2, 2 * workers) if max_prefetch is None else max(1, int(max_prefetch))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: deque[Future[LinkData]] = deque()
            for _ in range(window):
                try:
                    sid = next(it)
                except StopIteration:
                    break
                pending.append(
                    pool.submit(
                        self.load_link,
                        sid,
                        link_type=link_type,
                        tx_idx=tx_idx,
                        rx_idx=rx_idx,
                        max_num_paths=max_num_paths,
                    )
                )
            while pending:
                fut = pending.popleft()
                try:
                    nxt = next(it)
                    pending.append(
                        pool.submit(
                            self.load_link,
                            nxt,
                            link_type=link_type,
                            tx_idx=tx_idx,
                            rx_idx=rx_idx,
                            max_num_paths=max_num_paths,
                        )
                    )
                except StopIteration:
                    pass
                yield fut.result()

    def __repr__(self) -> str:
        return (
            f"ShardedPathStore(scenario={self.scenario_name!r}, format={self.format!r}, "
            f"scenes={len(self.scene_ids)}, links={len(self.available_links)})"
        )


def open_path_store(
    path: str | Path,
    *,
    cache_maxsize: int = 0,
    catalog: ScenarioCatalog | None = None,
) -> MatPathReader | ShardedPathStore:
    """Open either a raw per-scene ``.mat`` scenario folder or a packed sharded store."""
    root = Path(path).resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("store_type") == "sharded_paths":
            return ShardedPathStore(root, link_cache_maxsize=cache_maxsize)

    cat = catalog if catalog is not None else ScenarioCatalog.discover(root)
    return MatPathReader(cat, cache_maxsize=cache_maxsize)
