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

import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Iterator, Literal, Protocol, runtime_checkable

import numpy as np

from ..physics.paths import Paths
from .catalog import ScenarioCatalog, ScenarioParams
from .mat_loader import LinkData, LinkType, MatPathReader

SHARD_STORE_SCHEMA_VERSION = 1
ShardFormat = Literal["auto", "h5", "npz"]


def _has_h5py() -> bool:
    try:
        import h5py  # noqa: F401

        return True
    except ImportError:
        return False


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
        power = np.empty(0, dtype=np.float32)
        phase = np.empty(0, dtype=np.float32)
        dod_theta = np.empty(0, dtype=np.float32)
        dod_phi = np.empty(0, dtype=np.float32)
        doa_theta = np.empty(0, dtype=np.float32)
        doa_phi = np.empty(0, dtype=np.float32)
        doppler_vel = np.empty(0, dtype=np.float32)
        doppler_acc = np.empty(0, dtype=np.float32)
        los = np.empty(0, dtype=np.int8)
    else:
        toa = np.concatenate([it.paths.toa for it in items]).astype(np.float64, copy=False)
        power = np.concatenate([it.paths.power for it in items]).astype(np.float32, copy=False)
        phase = np.concatenate([it.paths.phase for it in items]).astype(np.float32, copy=False)
        dod_theta = np.concatenate([it.paths.dod_theta for it in items]).astype(np.float32, copy=False)
        dod_phi = np.concatenate([it.paths.dod_phi for it in items]).astype(np.float32, copy=False)
        doa_theta = np.concatenate([it.paths.doa_theta for it in items]).astype(np.float32, copy=False)
        doa_phi = np.concatenate([it.paths.doa_phi for it in items]).astype(np.float32, copy=False)
        doppler_vel = np.concatenate([it.paths.doppler_vel for it in items]).astype(
            np.float32, copy=False
        )
        doppler_acc = np.concatenate([it.paths.doppler_acc for it in items]).astype(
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
        "power": power,
        "phase": phase,
        "dod_theta": dod_theta,
        "dod_phi": dod_phi,
        "doa_theta": doa_theta,
        "doa_phi": doa_phi,
        "doppler_vel": doppler_vel,
        "doppler_acc": doppler_acc,
        "los": los,
        "tx_locs": tx_locs,
        "rx_locs": rx_locs,
        "distances": distances,
        "pathloss_db": pathloss_db,
    }


def _write_shard_h5(
    shard_path: Path,
    link_payloads: dict[str, dict[str, np.ndarray]],
    compression: str | None = "gzip",
) -> None:
    import h5py

    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
    with h5py.File(tmp_path, "w") as h5f:
        for lkey, arrays in link_payloads.items():
            grp = h5f.create_group(lkey)
            for name, arr in arrays.items():
                # Skip compression on tiny/empty arrays to avoid HDF5 overhead
                use_comp = compression if arr.size >= 64 else None
                grp.create_dataset(name, data=arr, compression=use_comp)
    os.replace(tmp_path, shard_path)


def _write_shard_npz(
    shard_path: Path,
    link_payloads: dict[str, dict[str, np.ndarray]],
) -> None:
    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
    flat: dict[str, np.ndarray] = {}
    for lkey, arrays in link_payloads.items():
        for name, arr in arrays.items():
            flat[f"{lkey}__{name}"] = arr
    with open(tmp_path, "wb") as fh:
        np.savez_compressed(fh, **flat)
    os.replace(tmp_path, shard_path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def pack_scenario(
    scenario_root: str | Path,
    out_dir: str | Path,
    *,
    shard_size: int = 500,
    format: ShardFormat = "auto",
    scenes: list[int] | None = None,
    links: list[tuple[LinkType, int, int]] | None = None,
    max_num_paths: int | None = None,
    compression: str | None = "gzip",
    num_workers: int = 4,
    resume: bool = True,
    overwrite: bool = False,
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

    resolved_fmt: Literal["h5", "npz"]
    if format == "auto":
        resolved_fmt = "h5" if _has_h5py() else "npz"
    elif format == "h5":
        if not _has_h5py():
            raise ImportError(
                "format='h5' requires h5py. Install with `pip install DeepVerse[io]` "
                "or pass format='npz' for zero-dependency compressed shards."
            )
        resolved_fmt = "h5"
    elif format == "npz":
        resolved_fmt = "npz"
    else:
        raise ValueError(f"Unsupported shard format {format!r}; expected 'auto', 'h5', or 'npz'.")

    catalog = ScenarioCatalog.discover(scenario_root)
    if catalog.wireless_params is None:
        raise ValueError(f"Scenario {catalog.scenario_name!r} has no wireless/params.mat.")

    reader = MatPathReader(catalog)
    target_scenes = list(catalog.scene_ids) if scenes is None else list(scenes)
    if not target_scenes:
        raise ValueError("No scenes available to pack.")

    if links is None:
        target_links: list[tuple[LinkType, int, int]] = []
        num_bs = len(catalog.bs_ids_1based) or catalog.wireless_params.num_bs
        for tx in range(num_bs):
            for rx in range(num_bs):
                if catalog.bs_bs_mat_path(target_scenes[0], tx).is_file():
                    target_links.append(("bs-bs", tx, rx))
            for ue in range(catalog.num_ue_estimate):
                target_links.append(("bs-ue", tx, ue))
    else:
        target_links = [(lt, int(tx), int(rx)) for lt, tx, rx in links]

    if not target_links:
        raise ValueError("No wireless links found to pack.")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"

    completed_shards: dict[str, dict[str, Any]] = {}
    if resume and not overwrite and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("format") != resolved_fmt or existing.get("shard_size") != shard_size:
            raise ValueError(
                f"Existing pack in {out_path} has format={existing.get('format')!r}, "
                f"shard_size={existing.get('shard_size')} (requested {resolved_fmt!r}, {shard_size}). "
                "Pass overwrite=True to rebuild."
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
        "wireless_params": asdict(catalog.wireless_params),
        "scene_ids": target_scenes,
        "bs_ids_1based": catalog.bs_ids_1based,
        "num_ue": catalog.num_ue_estimate,
        "shard_size": shard_size,
        "links": [
            {"link_type": lt, "tx_idx": tx, "rx_idx": rx, "key": _link_key(lt, tx, rx)}
            for lt, tx, rx in target_links
        ],
    }

    for shard_idx, start in enumerate(range(0, len(target_scenes), shard_size)):
        shard_scenes = target_scenes[start : start + shard_size]
        fname = f"shard_{shard_idx:04d}.{resolved_fmt}"
        shard_file = out_path / fname

        if fname in completed_shards and completed_shards[fname]["scene_ids"] == shard_scenes:
            shard_entries.append(completed_shards[fname])
            continue

        link_payloads: dict[str, dict[str, np.ndarray]] = {}
        for lt, tx, rx in target_links:
            items = list(
                reader.iter_prefetch(
                    shard_scenes,
                    link_type=lt,
                    tx_idx=tx,
                    rx_idx=rx,
                    max_num_paths=max_num_paths,
                    num_workers=num_workers,
                )
            )
            link_payloads[_link_key(lt, tx, rx)] = _pack_link_arrays(items)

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
        # Update manifest after each shard so interruptions resume cleanly
        _atomic_write_json(manifest_path, {**manifest_base, "shards": shard_entries})

    _atomic_write_json(manifest_path, {**manifest_base, "shards": shard_entries})
    return out_path


class ShardedPathStore:
    """Lazy CSR reader for packed sharded ``.h5`` or ``.npz`` path stores."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        shard_cache_size: int = 2,
        link_cache_maxsize: int = 0,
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

        self.format: Literal["h5", "npz"] = self.manifest["format"]
        if self.format == "h5" and not _has_h5py():
            raise ImportError(
                f"Store {self.store_dir} uses HDF5 shards; install h5py (`pip install DeepVerse[io]`)."
            )

        self.scenario_name: str = self.manifest["scenario_name"]
        self.wireless_params = ScenarioParams(**self.manifest["wireless_params"])
        self.carrier_freq: float = self.wireless_params.carrier_freq
        self.scene_ids: list[int] = list(self.manifest["scene_ids"])
        self.bs_ids_1based: list[int] = list(self.manifest["bs_ids_1based"])
        self.num_ue: int = int(self.manifest["num_ue"])
        self.available_links: set[str] = {item["key"] for item in self.manifest["links"]}

        # Map scene_id -> (shard_filename, local_scene_idx)
        self._scene_map: dict[int, tuple[str, int]] = {}
        for sh in self.manifest["shards"]:
            fname = sh["filename"]
            for local_i, sid in enumerate(sh["scene_ids"]):
                self._scene_map[int(sid)] = (fname, local_i)

        self._shard_cache_size = max(1, int(shard_cache_size))
        self._shard_cache: OrderedDict[str, Any] = OrderedDict()
        self._link_cache_maxsize = max(0, int(link_cache_maxsize))
        self._link_cache: OrderedDict[tuple[LinkType, int, int, int, int | None], LinkData] = OrderedDict()
        self._lock = Lock()

    def close(self) -> None:
        """Close any cached HDF5 file handles."""
        with self._lock:
            for handle in self._shard_cache.values():
                if hasattr(handle, "close"):
                    try:
                        handle.close()
                    except Exception:
                        pass
            self._shard_cache.clear()
            self._link_cache.clear()

    def __enter__(self) -> ShardedPathStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get_shard(self, filename: str) -> Any:
        with self._lock:
            cached = self._shard_cache.get(filename)
            if cached is not None:
                self._shard_cache.move_to_end(filename)
                return cached

            path = self.store_dir / filename
            if self.format == "h5":
                import h5py

                handle: Any = h5py.File(path, "r")
            else:
                with np.load(path) as data:
                    handle = {k: data[k] for k in data.files}

            self._shard_cache[filename] = handle
            self._shard_cache.move_to_end(filename)
            while len(self._shard_cache) > self._shard_cache_size:
                _, evicted = self._shard_cache.popitem(last=False)
                if hasattr(evicted, "close"):
                    try:
                        evicted.close()
                    except Exception:
                        pass
            return handle

    def _read_slice(
        self,
        filename: str,
        lkey: str,
        local_idx: int,
        max_num_paths: int | None,
    ) -> tuple[Paths, np.ndarray, np.ndarray, float, float]:
        shard = self._get_shard(filename)
        if self.format == "h5":
            with self._lock:
                grp = shard[lkey]
                p0 = int(grp["offsets"][local_idx])
                p1 = int(grp["offsets"][local_idx + 1])
                if max_num_paths is not None:
                    p1 = min(p1, p0 + int(max_num_paths))
                sl = slice(p0, p1)
                toa = np.asarray(grp["toa"][sl], dtype=np.float64)
                power = np.asarray(grp["power"][sl], dtype=np.float64)
                phase = np.asarray(grp["phase"][sl], dtype=np.float64)
                dod_theta = np.asarray(grp["dod_theta"][sl], dtype=np.float64)
                dod_phi = np.asarray(grp["dod_phi"][sl], dtype=np.float64)
                doa_theta = np.asarray(grp["doa_theta"][sl], dtype=np.float64)
                doa_phi = np.asarray(grp["doa_phi"][sl], dtype=np.float64)
                dop_vel = np.asarray(grp["doppler_vel"][sl], dtype=np.float64)
                dop_acc = np.asarray(grp["doppler_acc"][sl], dtype=np.float64)
                los = np.asarray(grp["los"][sl], dtype=np.int8)
                tx_loc = np.asarray(grp["tx_locs"][local_idx], dtype=np.float64)
                rx_loc = np.asarray(grp["rx_locs"][local_idx], dtype=np.float64)
                dist = float(grp["distances"][local_idx])
                pl = float(grp["pathloss_db"][local_idx])
        else:
            prefix = f"{lkey}__"
            offsets = shard[f"{prefix}offsets"]
            p0 = int(offsets[local_idx])
            p1 = int(offsets[local_idx + 1])
            if max_num_paths is not None:
                p1 = min(p1, p0 + int(max_num_paths))
            sl = slice(p0, p1)
            toa = shard[f"{prefix}toa"][sl].astype(np.float64, copy=True)
            power = shard[f"{prefix}power"][sl].astype(np.float64, copy=True)
            phase = shard[f"{prefix}phase"][sl].astype(np.float64, copy=True)
            dod_theta = shard[f"{prefix}dod_theta"][sl].astype(np.float64, copy=True)
            dod_phi = shard[f"{prefix}dod_phi"][sl].astype(np.float64, copy=True)
            doa_theta = shard[f"{prefix}doa_theta"][sl].astype(np.float64, copy=True)
            doa_phi = shard[f"{prefix}doa_phi"][sl].astype(np.float64, copy=True)
            dop_vel = shard[f"{prefix}doppler_vel"][sl].astype(np.float64, copy=True)
            dop_acc = shard[f"{prefix}doppler_acc"][sl].astype(np.float64, copy=True)
            los = shard[f"{prefix}los"][sl].astype(np.int8, copy=True)
            tx_loc = shard[f"{prefix}tx_locs"][local_idx].astype(np.float64, copy=True)
            rx_loc = shard[f"{prefix}rx_locs"][local_idx].astype(np.float64, copy=True)
            dist = float(shard[f"{prefix}distances"][local_idx])
            pl = float(shard[f"{prefix}pathloss_db"][local_idx])

        paths = Paths(
            power=power,
            phase=phase,
            toa=toa,
            dod_theta=dod_theta,
            dod_phi=dod_phi,
            doa_theta=doa_theta,
            doa_phi=doa_phi,
            carrier_freq=self.carrier_freq,
            doppler_vel=dop_vel,
            doppler_acc=dop_acc,
            los=los,
            antenna_applied=False,
        )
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
    ) -> Iterator[LinkData]:
        ids = list(scene_ids)
        if not ids:
            return
        # Sharded reads are already contiguous in memory/OS page cache; avoid HDF5 thread contention
        if num_workers <= 1 or self.format == "h5" or len(ids) == 1:
            for sid in ids:
                yield self.load_link(
                    sid,
                    link_type=link_type,
                    tx_idx=tx_idx,
                    rx_idx=rx_idx,
                    max_num_paths=max_num_paths,
                )
            return

        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            yield from pool.map(
                lambda sid: self.load_link(
                    sid,
                    link_type=link_type,
                    tx_idx=tx_idx,
                    rx_idx=rx_idx,
                    max_num_paths=max_num_paths,
                ),
                ids,
            )


def open_path_store(
    path: str | Path,
    *,
    cache_maxsize: int = 0,
) -> MatPathReader | ShardedPathStore:
    """Open either a raw per-scene ``.mat`` scenario folder or a packed sharded store."""
    root = Path(path).resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("store_type") == "sharded_paths":
            return ShardedPathStore(root, link_cache_maxsize=cache_maxsize)

    catalog = ScenarioCatalog.discover(root)
    return MatPathReader(catalog, cache_maxsize=cache_maxsize)
