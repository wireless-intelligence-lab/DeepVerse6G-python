"""Unified lazy multi-modal ``Dataset`` API, one-line sharded export, and sweeps for DeepVerse.

Core UX principles:
- **Zero-config opening:** ``dv.open("scenarios/DT31")`` works even when no config file exists yet,
  auto-discovering ``wireless/params.mat``, scenes, cameras, LiDARs, and mobility.
- **Zero ``tx``/``rx``/``scene`` boilerplate:** single ``ds`` object with lazy modality views
  (``ds.radar[i]``, ``ds.range_angle[i]``, ``ds.comm[i]``, ``ds.best_beam[i]``, ``ds.camera[i]``,
  ``ds.lidar[i]``, ``ds.mobility[i]``) defaulting to monostatic ``bs=0, ue=0``.
- **Always-O(1) lazy views:** ``ds[0:500]``, ``ds.select(...)``, ``ds.with_radar(...)``,
  ``ds.with_comm(...)``, ``ds.split(...)``, and ``ds.window(...)`` do zero compute.
- **One-line bulk export & live==export parity:** ``ds.export(...)`` and ``ds.radar.export(...)``
  write atomic, resumable sharded ``.h5`` or ``.npz`` archives reopenable via ``dv.open(...)``.
- **Stateless by default, opt-in SHA-256 config-hash cache** (``cache_dir``) and deterministic
  per-scene RF noise seeding (``SeedSequence``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator, Literal, Sequence

import numpy as np

from ..comm import Codebook, DFTCodebook, MeasuredPatternCodebook, OFDMChannel, get_comm_preset
from ..config import (
    AntennaConfig,
    CommConfig,
    DeepVerseConfig,
    RadarConfig,
    load_config,
    resolve_antenna_configs,
    save_config,
)
from ..io import (
    MatPathReader,
    ScenarioCatalog,
    ShardedPathStore,
    build_default_config,
    open_path_store,
)
from ..physics import Antenna, BackendName, Paths, resolve_backend_and_device
from ..physics.backend import require_torch
from ..radar import (
    FMCWWaveform,
    RadarChannel,
    angle_axis_deg,
    get_radar_preset,
    range_angle_map,
    range_axis_m,
    range_doppler_map,
    velocity_axis_mps,
)
from ..sensors import CameraLoader, LiDARLoader, MobilityLoader
from .torch_adapter import (
    WindowedDataset,
    compute_episode_splits,
    compute_leak_free_splits,
    make_torch_dataset,
)

logger = logging.getLogger(__name__)

EXPORT_SCHEMA_VERSION = 1
ExportFormat = Literal["auto", "h5", "npz"]
DTypeName = Literal["complex64", "complex128"]

_RA_DSP_KEYS = frozenset(
    {
        "n_range_fft",
        "n_angle_fft",
        "range_window",
        "angle_window",
        "mti",
        "mti_method",
        "tx_idx",
        "tx_indices",
        "chirp_reduce",
        "output",
    }
)
_RD_DSP_KEYS = frozenset(
    {
        "n_range_fft",
        "n_doppler_fft",
        "range_window",
        "doppler_window",
        "mti",
        "mti_method",
        "tx_idx",
        "tx_indices",
        "output",
    }
)
_VALID_DSP_OPTIONS = _RA_DSP_KEYS | _RD_DSP_KEYS
_UNEXPORTABLE_MODALITIES = frozenset({"lidar", "mobility", "paths", "comm_paths"})
_SCENE_MODALITIES = (
    "radar",
    "range_angle",
    "range_doppler",
    "comm",
    "comm_bs",
    "beam_powers",
    "best_beam",
    "paths",
    "comm_paths",
    "camera",
    "lidar",
    "mobility",
)


def _has_h5py() -> bool:
    try:
        import h5py  # noqa: F401

        return True
    except ImportError:
        return False


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = _unique_tmp_path(path)
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _deep_merge_dict(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _apply_antenna_field(ant_data: Any, field: str, value: Any) -> None:
    if isinstance(ant_data, dict):
        ant_data[field] = value
    elif isinstance(ant_data, list):
        for item in ant_data:
            if isinstance(item, dict):
                item[field] = value


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _set_nested_dict_value(target: dict[str, Any], dotted_path: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(target)
    parts = [p for p in dotted_path.replace("__", ".").split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty parameter path: {dotted_path!r}")
    cur = out
    for key in parts[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[parts[-1]] = value
    return out


class _ExportedShardReader:
    """Lazy reader for pre-exported sharded datasets (``store_type == 'exported_dataset'``)."""

    def __init__(self, export_dir: Path, *, shard_cache_size: int = 2) -> None:
        self.export_dir = export_dir.resolve()
        manifest_path = self.export_dir / "manifest.json"
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.format: Literal["h5", "npz"] = self.manifest["format"]
        if self.format == "h5" and not _has_h5py():
            raise ImportError(
                f"Exported dataset {self.export_dir} uses HDF5 shards; install h5py (`pip install DeepVerse[io]`)."
            )
        self.modalities: list[str] = list(self.manifest["modalities"])
        self.scene_ids: list[int] = [int(s) for s in self.manifest["scene_ids"]]
        self.recipe_hash: str = str(self.manifest.get("recipe_hash", ""))
        self.config: DeepVerseConfig = DeepVerseConfig.model_validate(self.manifest["config"])

        self._scene_map: dict[int, tuple[str, int]] = {}
        for sh in self.manifest["shards"]:
            fname = sh["filename"]
            for local_i, sid in enumerate(sh["scene_ids"]):
                self._scene_map[int(sid)] = (fname, local_i)

        self._cache_size = max(1, int(shard_cache_size))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = Lock()
        self._pid: int = os.getpid()

    def _ensure_pid(self) -> None:
        cur_pid = os.getpid()
        if cur_pid != self._pid:
            self._cache = OrderedDict()
            self._pid = cur_pid

    def __getstate__(self) -> dict[str, Any]:
        return {"export_dir": self.export_dir, "_cache_size": self._cache_size}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["export_dir"], shard_cache_size=state["_cache_size"])

    def close(self) -> None:
        with self._lock:
            for handle in self._cache.values():
                if hasattr(handle, "close"):
                    try:
                        handle.close()
                    except Exception:
                        pass
            self._cache.clear()

    def _get_shard_locked(self, filename: str) -> Any:
        self._ensure_pid()
        cached = self._cache.get(filename)
        if cached is not None:
            self._cache.move_to_end(filename)
            return cached

        path = self.export_dir / filename
        if self.format == "h5":
            import h5py

            handle: Any = h5py.File(path, "r")
        else:
            with np.load(path) as data:
                handle = {k: data[k] for k in data.files}

        self._cache[filename] = handle
        self._cache.move_to_end(filename)
        while len(self._cache) > self._cache_size:
            _, evicted = self._cache.popitem(last=False)
            if hasattr(evicted, "close"):
                try:
                    evicted.close()
                except Exception:
                    pass
        return handle

    def read_item(self, modality: str, scene_id: int) -> Any:
        if modality not in self.modalities:
            raise KeyError(
                f"Modality {modality!r} was not exported in {self.export_dir} "
                f"(available: {self.modalities})."
            )
        fname, local_i = self._scene_map[int(scene_id)]
        # Hold lock across BOTH shard lookup and slice read (no TOCTOU eviction race!)
        with self._lock:
            shard = self._get_shard_locked(fname)
            val = np.asarray(shard[modality][local_i])
        if val.ndim == 0:
            return val.item()
        return val


class ModalityView:
    """Lazy, sliceable view over a single modality on a ``Dataset``.

    Supports:
    - ``view[i]`` -> single scene (zero ``tx``/``rx`` boilerplate)
    - ``view[start:stop:step]`` -> list or stacked array over slice
    - ``view.compute(batch_size=32, max_mem_gb=8.0)`` -> full materialization with RAM guard
    - ``view.iter_batches(batch_size=32)`` -> bounded-RAM streaming batches
    - ``view.export(out_dir, shard_size=500, ...)`` -> one-line sharded export
    """

    def __init__(self, dataset: Dataset, modality: str) -> None:
        self._dataset = dataset
        self.modality = modality

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int | slice | Sequence[int] | np.ndarray) -> Any:
        if isinstance(idx, (str, bytes)):
            raise TypeError(f"Unsupported index type {type(idx).__name__} for ModalityView.")
        if isinstance(idx, (int, np.integer)):
            return self._dataset.get_modality_item(self.modality, int(idx))
        if isinstance(idx, slice):
            indices = range(*idx.indices(len(self)))
            return self._materialize_indices(list(indices))
        if isinstance(idx, np.ndarray):
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise TypeError("NumPy array index for ModalityView must be a 1D integer array.")
            return self._materialize_indices([int(i) for i in idx.tolist()])
        if isinstance(idx, Sequence):
            return self._materialize_indices([int(i) for i in idx])
        raise TypeError(f"Unsupported index type {type(idx).__name__} for ModalityView.")

    def __call__(self, idx: int | None = None, **overrides: Any) -> Any:
        """Callable shorthand: ``ds.radar(100)`` or ``ds.radar(100, rx_rotation=(0, 0, -45))``."""
        if idx is None:
            return self.compute()
        if overrides:
            return self._dataset.get_modality_item(self.modality, int(idx), **overrides)
        return self._dataset.get_modality_item(self.modality, int(idx))

    def path(self, idx: int, sensor: int | str = 0) -> Path:
        """Return the raw file path for file-backed sensors (``camera`` or ``lidar``)."""
        cat_idx = self._dataset._catalog_pos_for(idx)
        if self.modality == "camera":
            if self._dataset._camera is None:
                raise RuntimeError("No camera sensor discovered in this scenario.")
            return self._dataset._camera.get_path(cat_idx, sensor=sensor)
        if self.modality == "lidar":
            if self._dataset._lidar is None:
                raise RuntimeError("No LiDAR sensor discovered in this scenario.")
            return self._dataset._lidar.get_path(cat_idx, sensor=sensor)
        raise TypeError(f"path() is only supported for 'camera' and 'lidar', not {self.modality!r}.")

    def _materialize_indices(
        self,
        indices: list[int],
        *,
        max_mem_gb: float | None = None,
    ) -> Any:
        if not indices:
            return []
        first = self._dataset.get_modality_item(self.modality, indices[0])
        if max_mem_gb is not None and isinstance(first, np.ndarray):
            est_gb = (first.nbytes * len(indices)) / (1024.0 ** 3)
            if est_gb > max_mem_gb:
                raise MemoryError(
                    f"Materializing {len(indices)} scenes of {self.modality!r} requires "
                    f"~{est_gb:.2f} GB (exceeds max_mem_gb={max_mem_gb:.2f} GB). "
                    f"Use `ds.{self.modality}.export(...)` or `ds.{self.modality}.iter_batches(...)` instead."
                )
        items = [first] + [
            self._dataset.get_modality_item(self.modality, i) for i in indices[1:]
        ]
        if all(isinstance(x, np.ndarray) for x in items):
            shapes = {x.shape for x in items}
            if len(shapes) == 1:
                return np.stack(items, axis=0)
            return items
        if all(isinstance(x, (int, float, np.number)) for x in items):
            return np.asarray(items)
        return items

    def compute(self, *, max_mem_gb: float = 8.0) -> Any:
        """Materialize all scenes in this view into RAM (with a safety RAM guard)."""
        return self._materialize_indices(list(range(len(self))), max_mem_gb=max_mem_gb)

    def iter_batches(self, batch_size: int = 32) -> Iterator[tuple[np.ndarray, Any]]:
        """Stream ``(scene_ids_batch, data_batch)`` in bounded RAM."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        n = len(self)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = list(range(start, end))
            sids = np.array([self._dataset.scene_ids[i] for i in batch_idx], dtype=np.int64)
            yield sids, self._materialize_indices(batch_idx)

    def export(
        self,
        out_dir: str | Path,
        *,
        shard_size: int = 500,
        format: ExportFormat = "auto",
        compression: str | None = "lzf",
        resume: bool = True,
        overwrite: bool = False,
        progress: bool = True,
    ) -> Path:
        """Export all scenes of this modality in one line as resumable sharded ``.h5``/``.npz``."""
        return self._dataset.export(
            out_dir,
            modalities=[self.modality],
            shard_size=shard_size,
            format=format,
            compression=compression,
            resume=resume,
            overwrite=overwrite,
            progress=progress,
        )

    def __repr__(self) -> str:
        return (
            f"ModalityView(modality={self.modality!r}, scenario={self._dataset.scenario_name!r}, "
            f"scenes={len(self)})"
        )


class SceneView:
    """Lightweight zero-compute handle representing a single scene on a ``Dataset``."""

    def __init__(self, dataset: Dataset, pos_idx: int) -> None:
        self._dataset = dataset
        self._pos_idx = pos_idx
        self.scene_id = dataset.scene_ids[pos_idx]

    @property
    def radar(self) -> np.ndarray:
        return self._dataset.get_modality_item("radar", self._pos_idx)

    @property
    def range_angle(self) -> np.ndarray:
        return self._dataset.get_modality_item("range_angle", self._pos_idx)

    @property
    def range_doppler(self) -> np.ndarray:
        return self._dataset.get_modality_item("range_doppler", self._pos_idx)

    @property
    def comm(self) -> np.ndarray:
        return self._dataset.get_modality_item("comm", self._pos_idx)

    @property
    def comm_bs(self) -> np.ndarray:
        return self._dataset.get_modality_item("comm_bs", self._pos_idx)

    @property
    def beam_powers(self) -> np.ndarray:
        return self._dataset.get_modality_item("beam_powers", self._pos_idx)

    @property
    def best_beam(self) -> int:
        return self._dataset.get_modality_item("best_beam", self._pos_idx)

    @property
    def paths(self) -> Paths:
        return self._dataset.get_modality_item("paths", self._pos_idx)

    @property
    def comm_paths(self) -> Paths:
        return self._dataset.get_modality_item("comm_paths", self._pos_idx)

    @property
    def camera(self) -> np.ndarray:
        return self._dataset.get_modality_item("camera", self._pos_idx)

    @property
    def lidar(self) -> np.ndarray:
        return self._dataset.get_modality_item("lidar", self._pos_idx)

    @property
    def mobility(self) -> Any:
        return self._dataset.get_modality_item("mobility", self._pos_idx)

    def keys(self) -> tuple[str, ...]:
        """Return all valid modality names accessible on this ``SceneView``."""
        return _SCENE_MODALITIES

    def __contains__(self, modality: object) -> bool:
        return isinstance(modality, str) and modality in _SCENE_MODALITIES

    def __getitem__(self, modality: str) -> Any:
        if not isinstance(modality, str):
            raise TypeError(f"SceneView key must be a modality string, got {type(modality).__name__}.")
        return self._dataset.get_modality_item(modality, self._pos_idx)

    def __repr__(self) -> str:
        return f"SceneView(scenario={self._dataset.scenario_name!r}, scene_id={self.scene_id})"


class Dataset:
    """Unified, lazy multi-modal DeepVerse dataset handle.

    Opening a scenario or config is instantaneous (<10 ms) and performs zero physics
    synthesis until a modality is indexed, computed, exported, or iterated.
    """

    def __init__(
        self,
        *,
        config: DeepVerseConfig,
        scenario_root: Path | None,
        catalog: ScenarioCatalog | None,
        path_store: MatPathReader | ShardedPathStore | None,
        exported_reader: _ExportedShardReader | None = None,
        scene_ids: list[int],
        bs: int = 0,
        ue: int = 0,
        radar_link: tuple[int, int] | None = None,
        sensor: int | str = 0,
        codebook: Codebook | None = None,
        dsp_options: dict[str, Any] | None = None,
        device: str = "auto",
        backend: BackendName = "auto",
        dtype: DTypeName = "complex64",
        cache_dir: str | Path | None = None,
        owns_handles: bool = True,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._scenario_root = scenario_root
        self._catalog = catalog
        self._path_store = path_store
        self._exported_reader = exported_reader
        self._owns_handles: bool = bool(owns_handles)
        self._scene_ids: list[int] = [int(s) for s in scene_ids]
        self._scene_id_to_pos: dict[int, int] = {sid: i for i, sid in enumerate(self._scene_ids)}
        # Map global scene_id -> catalog file index so split/sliced views NEVER leak camera/LiDAR frames!
        self._scene_id_to_catalog_idx: dict[int, int] = (
            {int(sid): i for i, sid in enumerate(catalog.scene_ids)}
            if catalog is not None and catalog.scene_ids
            else {}
        )

        self._bs: int = int(bs)
        self._ue: int = int(ue)
        self._radar_link: tuple[int, int] = (
            (self._bs, self._bs) if radar_link is None else (int(radar_link[0]), int(radar_link[1]))
        )
        self._sensor: int | str = sensor
        self._codebook: Codebook | None = codebook
        self._dsp_options: dict[str, Any] = dict(dsp_options or {})

        self._backend, self._device = resolve_backend_and_device(device=device, backend=backend)
        self._dtype: DTypeName = dtype
        self._cache_dir: Path | None = None if cache_dir is None else Path(cache_dir).resolve()

        # Lazy sensor loaders (zero disk reads until accessed)
        self._camera: CameraLoader | None = CameraLoader(catalog) if catalog is not None else None
        self._lidar: LiDARLoader | None = LiDARLoader(catalog) if catalog is not None else None
        self._mobility: MobilityLoader | None = (
            MobilityLoader(catalog) if catalog is not None else None
        )

        # Lazily constructed physics channels, default codebook & cached recipe hash
        self._radar_channel: RadarChannel | None = None
        self._comm_channel: OFDMChannel | None = None
        self._comm_bs_channel: OFDMChannel | None = None
        self._cached_default_codebook: Codebook | None = None
        self._cached_recipe_hash: str | None = None
        self._warned_freq_mismatch: bool = False
        self._warned_uncacheable: bool = False

    def __getstate__(self) -> dict[str, Any]:
        """Strip non-picklable runtime channels/caches so Windows spawn DataLoader works."""
        state = dict(self.__dict__)
        state["_radar_channel"] = None
        state["_comm_channel"] = None
        state["_comm_bs_channel"] = None
        state["_cached_default_codebook"] = None
        state["_cached_recipe_hash"] = None
        return state

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def open(
        cls,
        source: str | Path | DeepVerseConfig,
        *,
        radar: str | RadarConfig | dict[str, Any] | None = None,
        comm: str | CommConfig | dict[str, Any] | None = None,
        codebook: Codebook | None = None,
        bs: int = 0,
        ue: int = 0,
        radar_link: tuple[int, int] | None = None,
        sensor: int | str = 0,
        dsp_options: dict[str, Any] | None = None,
        device: str = "auto",
        backend: BackendName = "auto",
        dtype: DTypeName = "complex64",
        cache_dir: str | Path | None = None,
        path_cache_maxsize: int = 0,
        quiet: bool = False,
    ) -> Dataset:
        """Open a DeepVerse scenario folder, config file (YAML/JSON/``.m``), or exported shard dir.

        Works out of the box even when a scenario folder has **no config file yet** by
        auto-discovering ``wireless/params.mat``, scenes, and ``param/scenario.yaml``.
        """
        exported_reader: _ExportedShardReader | None = None
        catalog: ScenarioCatalog | None = None
        path_store: MatPathReader | ShardedPathStore | None = None
        scenario_root: Path | None = None

        if isinstance(source, DeepVerseConfig):
            cfg = source.model_copy(deep=True)
            scenario_root = Path(cfg.dataset_folder) / cfg.scenario
            catalog = ScenarioCatalog.discover(scenario_root)
            if catalog.wireless_params is not None:
                path_store = open_path_store(scenario_root, cache_maxsize=path_cache_maxsize)
            scene_ids = list(cfg.scenes) if cfg.scenes is not None else list(catalog.scene_ids)
        else:
            src_path = Path(source).resolve()
            if src_path.is_dir():
                manifest_path = src_path / "manifest.json"
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    st_type = manifest.get("store_type")
                    if st_type == "exported_dataset":
                        exported_reader = _ExportedShardReader(src_path)
                        cfg = exported_reader.config
                        scene_ids = list(exported_reader.scene_ids)
                        scenario_root = src_path
                    elif st_type == "sharded_paths":
                        path_store = ShardedPathStore(src_path, link_cache_maxsize=path_cache_maxsize)
                        cfg = DeepVerseConfig(
                            dataset_folder=str(src_path.parent),
                            scenario=path_store.scenario_name,
                            basestations=path_store.bs_ids_1based or [1],
                            scenes=list(path_store.scene_ids),
                            radar=RadarConfig(enable=True),
                            comm=CommConfig(enable=path_store.num_ue > 0),
                        )
                        scene_ids = list(path_store.scene_ids)
                        scenario_root = src_path
                    else:
                        raise ValueError(f"Unknown manifest store_type {st_type!r} in {src_path}.")
                else:
                    # Raw DeepVerse scenario folder
                    scenario_root = src_path
                    catalog = ScenarioCatalog.discover(scenario_root)
                    if catalog.detected_config_path is not None:
                        cfg = load_config(scenario_root / catalog.detected_config_path)
                    else:
                        cfg = build_default_config(catalog)
                        if not quiet:
                            cf_str = (
                                f"{catalog.wireless_params.carrier_freq/1e9:.3g} GHz"
                                if catalog.wireless_params
                                else "no wireless"
                            )
                            logger.info(
                                "No config file found in %s — using discovered defaults "
                                "(%d BS, %d scenes, %s). Configure via ds.with_radar()/ds.with_comm() "
                                "or save with ds.save_config().",
                                scenario_root,
                                catalog.num_bs,
                                catalog.num_scenes,
                                cf_str,
                            )
                    if catalog.wireless_params is not None:
                        path_store = MatPathReader(catalog, cache_maxsize=path_cache_maxsize)
                    scene_ids = (
                        list(cfg.scenes) if cfg.scenes is not None else list(catalog.scene_ids)
                    )
            elif src_path.is_file():
                # Config file (.yaml, .json, .m)
                cfg = load_config(src_path)
                candidate_root = Path(cfg.dataset_folder) / cfg.scenario if cfg.dataset_folder else src_path.parent.parent
                if not candidate_root.is_dir() and src_path.parent.name == "param":
                    candidate_root = src_path.parent.parent
                scenario_root = candidate_root.resolve()
                catalog = ScenarioCatalog.discover(scenario_root)
                if catalog.wireless_params is not None:
                    path_store = open_path_store(scenario_root, cache_maxsize=path_cache_maxsize)
                scene_ids = list(cfg.scenes) if cfg.scenes is not None else list(catalog.scene_ids)
            else:
                raise FileNotFoundError(f"Dataset source not found: {src_path}")

        ds = cls(
            config=cfg,
            scenario_root=scenario_root,
            catalog=catalog,
            path_store=path_store,
            exported_reader=exported_reader,
            scene_ids=scene_ids,
            bs=bs,
            ue=ue,
            radar_link=radar_link,
            sensor=sensor,
            codebook=codebook,
            dsp_options=dsp_options,
            device=device,
            backend=backend,
            dtype=dtype,
            cache_dir=cache_dir,
        )

        if radar is not None:
            ds = ds.with_radar(radar)
        if comm is not None:
            ds = ds.with_comm(comm)
        return ds

    # ------------------------------------------------------------------
    # Properties & Modality Views
    # ------------------------------------------------------------------
    @property
    def config(self) -> DeepVerseConfig:
        """Read-only copy of the active Pydantic v2 configuration."""
        return self._config.model_copy(deep=True)

    @property
    def scenario_name(self) -> str:
        if self._catalog is not None:
            return self._catalog.scenario_name
        return self._config.scenario or (self._scenario_root.name if self._scenario_root else "unknown")

    @property
    def scene_ids(self) -> list[int]:
        return list(self._scene_ids)

    @property
    def device(self) -> str:
        return self._device

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def recipe_hash(self) -> str:
        """Cached deterministic SHA-256 hash of scenario + synthesis config + active link + dtype."""
        if self._cached_recipe_hash is not None:
            return self._cached_recipe_hash

        cfg_dump = self._config.model_dump(mode="json")
        # Exclude scene subset and host filesystem root so splits & moved dirs share cache!
        cfg_dump.pop("scenes", None)
        cfg_dump.pop("dataset_folder", None)

        cb_info: dict[str, Any] | None = None
        if self._codebook is not None:
            cb_info = {
                "cls": type(self._codebook).__name__,
                "num_antennas": self._codebook.num_antennas,
                "num_beams": self._codebook.num_beams,
            }
            if isinstance(self._codebook, DFTCodebook):
                cb_info["spacing"] = self._codebook.spacing
                cb_info["phase_sign"] = self._codebook.phase_sign
                cb_info["beam_angles_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(self._codebook.beam_angles_deg, dtype=np.float64).tobytes()
                ).hexdigest()
            elif isinstance(self._codebook, MeasuredPatternCodebook):
                cb_info["spacing"] = self._codebook.spacing
                cb_info["phase_sign"] = self._codebook.phase_sign
                cb_info["chamber_offset_deg"] = self._codebook.chamber_offset_deg
                cb_info["boresight_rotation_deg"] = self._codebook.boresight_rotation_deg
                h_pat = hashlib.sha256()
                h_pat.update(np.ascontiguousarray(self._codebook.patterns, dtype=np.float64).tobytes())
                h_pat.update(np.ascontiguousarray(self._codebook.angles_deg, dtype=np.float64).tobytes())
                cb_info["patterns_sha256"] = h_pat.hexdigest()

        eff_cf = self._path_store.carrier_freq if self._path_store is not None else None
        p_norm = (
            self._path_store.power_normalization_db
            if isinstance(self._path_store, MatPathReader)
            else None
        )

        payload = {
            "scenario": self.scenario_name,
            "config": cfg_dump,
            "effective_carrier_freq": eff_cf,
            "power_normalization_db": p_norm,
            "bs": self._bs,
            "ue": self._ue,
            "radar_link": list(self._radar_link),
            "sensor": self._sensor,
            "dsp_options": self._dsp_options,
            "dtype": self._dtype,
            "codebook": cb_info,
        }
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=_json_default
        ).encode("utf-8")
        self._cached_recipe_hash = hashlib.sha256(canonical).hexdigest()
        return self._cached_recipe_hash

    @property
    def radar(self) -> ModalityView:
        return ModalityView(self, "radar")

    @property
    def range_angle(self) -> ModalityView:
        return ModalityView(self, "range_angle")

    @property
    def range_doppler(self) -> ModalityView:
        return ModalityView(self, "range_doppler")

    @property
    def comm(self) -> ModalityView:
        return ModalityView(self, "comm")

    @property
    def comm_bs(self) -> ModalityView:
        return ModalityView(self, "comm_bs")

    @property
    def beam_powers(self) -> ModalityView:
        return ModalityView(self, "beam_powers")

    @property
    def best_beam(self) -> ModalityView:
        return ModalityView(self, "best_beam")

    @property
    def paths(self) -> ModalityView:
        return ModalityView(self, "paths")

    @property
    def comm_paths(self) -> ModalityView:
        return ModalityView(self, "comm_paths")

    @property
    def camera(self) -> ModalityView:
        return ModalityView(self, "camera")

    @property
    def lidar(self) -> ModalityView:
        return ModalityView(self, "lidar")

    @property
    def mobility(self) -> ModalityView:
        return ModalityView(self, "mobility")

    def by_scene_id(self, scene_id: int) -> SceneView:
        """Return a zero-compute ``SceneView`` for an explicit global ``scene_id``."""
        sid = int(scene_id)
        pos = self._scene_id_to_pos.get(sid)
        if pos is None:
            raise KeyError(
                f"scene_id {sid} is not present in this Dataset view "
                f"(available range: {self._scene_ids[0]}..{self._scene_ids[-1]})."
                if self._scene_ids
                else f"scene_id {sid} is not present in this empty Dataset view."
            )
        return SceneView(self, pos)

    def radar_axes(
        self,
        *,
        n_range_fft: int | None = None,
        n_doppler_fft: int | None = None,
        n_angle_fft: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Return physical ``{'range_m', 'velocity_mps', 'angle_deg'}`` axes matching this dataset.

        Automatically binds ``rx_antenna.phase_sign``, ``spacing``, TDM-MIMO ``effective_t_period``,
        and any configured ``dsp_options`` so plots never suffer sign or velocity mismatches.
        """
        ch = self._get_radar_channel()
        nr = n_range_fft if n_range_fft is not None else self._dsp_options.get("n_range_fft")
        nd = n_doppler_fft if n_doppler_fft is not None else self._dsp_options.get("n_doppler_fft")
        na = int(
            n_angle_fft
            if n_angle_fft is not None
            else self._dsp_options.get("n_angle_fft", 64)
        )
        return {
            "range_m": range_axis_m(ch.waveform, n_range_fft=nr),
            "velocity_mps": velocity_axis_mps(ch.waveform, n_doppler_fft=nd),
            "angle_deg": angle_axis_deg(
                n_angle_fft=na,
                spacing_lambda=ch.rx_antenna.spacing[0],
                phase_sign=ch.rx_antenna.phase_sign,
            ),
        }

    def summary(self) -> str:
        """Return a concise human-readable multi-line summary of this dataset."""
        mode = "exported" if self._exported_reader is not None else "live"
        cf_hz = self._path_store.carrier_freq if self._path_store is not None else None
        cf_str = f"{cf_hz/1e9:.3g} GHz" if cf_hz is not None else "n/a"
        r_cf = self._config.radar.carrier_freq or cf_hz
        r_cf_str = f"{r_cf/1e9:.3g} GHz" if r_cf is not None else "n/a"
        avail_mods: list[str] = []
        if self._exported_reader is not None:
            avail_mods = list(self._exported_reader.modalities)
        else:
            if self._path_store is not None:
                avail_mods.extend(["radar", "range_angle", "range_doppler", "comm", "best_beam", "paths", "comm_paths"])
            if self._camera is not None and self._camera.num_sensors > 0:
                avail_mods.append(f"camera({self._camera.num_sensors})")
            if self._lidar is not None and self._lidar.num_sensors > 0:
                avail_mods.append(f"lidar({self._lidar.num_sensors})")
            if self._mobility is not None and self._mobility.available:
                avail_mods.append("mobility")
        lines = [
            f"DeepVerse Dataset: {self.scenario_name} [{mode}]",
            f"  Scenes:     {len(self)} ({self._scene_ids[0]}..{self._scene_ids[-1]})" if self._scene_ids else "  Scenes:     0",
            f"  Links:      bs={self._bs}, ue={self._ue}, radar_link={self._radar_link}",
            f"  Wireless:   scenario f_0={cf_str} | radar f_0={r_cf_str} ({self._config.radar.fmcw.n_samples_per_chirp}x{self._config.radar.fmcw.n_chirps})",
            f"  Modalities: {', '.join(avail_mods) or 'none'}",
            f"  Runtime:    device={self._device}, backend={self._backend}, dtype={self._dtype}",
        ]
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._scene_ids)

    def __getitem__(self, idx: int | slice | Sequence[int] | np.ndarray) -> SceneView | Dataset:
        """``ds[i]`` -> zero-work ``SceneView``; ``ds[0:500]`` -> zero-work sliced ``Dataset``."""
        if isinstance(idx, (str, bytes)):
            raise TypeError(f"Unsupported index type {type(idx).__name__} for Dataset.")
        if isinstance(idx, (int, np.integer)):
            return SceneView(self, self._resolve_scene_pos(int(idx)))
        if isinstance(idx, slice):
            return self._clone(scene_ids=self._scene_ids[idx])
        if isinstance(idx, np.ndarray):
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise TypeError("NumPy array index for Dataset must be a 1D integer array.")
            selected = [self._scene_ids[self._resolve_scene_pos(int(i))] for i in idx.tolist()]
            return self._clone(scene_ids=selected)
        if isinstance(idx, Sequence):
            selected = [self._scene_ids[self._resolve_scene_pos(int(i))] for i in idx]
            return self._clone(scene_ids=selected)
        raise TypeError(f"Unsupported index type {type(idx).__name__} for Dataset.")

    def __repr__(self) -> str:
        mode = "exported" if self._exported_reader is not None else "live"
        return (
            f"Dataset(scenario={self.scenario_name!r}, scenes={len(self)}, "
            f"bs={self._bs}, ue={self._ue}, radar_link={self._radar_link}, "
            f"device={self._device!r}, backend={self._backend!r}, mode={mode!r})"
        )

    def __enter__(self) -> Dataset:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying HDF5 shard handles (no-op on borrowed derived slice/config views)."""
        if not self._owns_handles:
            return
        if self._exported_reader is not None:
            self._exported_reader.close()
        if isinstance(self._path_store, ShardedPathStore):
            self._path_store.close()

    # ------------------------------------------------------------------
    # Immutable O(1) View Modifiers & Soft->Hard Config Persistence
    # ------------------------------------------------------------------
    def _clone(self, **updates: Any) -> Dataset:
        owns = updates.get("owns_handles", "path_store" in updates and updates["path_store"] is not self._path_store)
        return Dataset(
            config=updates.get("config", self._config),
            scenario_root=self._scenario_root,
            catalog=self._catalog,
            path_store=updates.get("path_store", self._path_store),
            exported_reader=self._exported_reader,
            scene_ids=updates.get("scene_ids", self._scene_ids),
            bs=updates.get("bs", self._bs),
            ue=updates.get("ue", self._ue),
            radar_link=updates.get("radar_link", self._radar_link),
            sensor=updates.get("sensor", self._sensor),
            codebook=updates.get("codebook", self._codebook),
            dsp_options=updates.get("dsp_options", self._dsp_options),
            device=updates.get("device", self._device),
            backend=updates.get("backend", self._backend),
            dtype=updates.get("dtype", self._dtype),
            cache_dir=updates.get("cache_dir", self._cache_dir),
            owns_handles=bool(owns),
        )

    def select(
        self,
        *,
        bs: int | None = None,
        ue: int | None = None,
        radar_link: tuple[int, int] | None = None,
        sensor: int | str | None = None,
        scenes: Sequence[int] | None = None,
    ) -> Dataset:
        """Return an O(1) lazy view bound to specific BS/UE/sensor/scene indices."""
        new_bs = self._bs if bs is None else int(bs)
        new_radar_link = (
            radar_link
            if radar_link is not None
            else ((new_bs, new_bs) if bs is not None else self._radar_link)
        )
        return self._clone(
            bs=new_bs,
            ue=self._ue if ue is None else int(ue),
            radar_link=new_radar_link,
            sensor=self._sensor if sensor is None else sensor,
            scene_ids=self._scene_ids if scenes is None else [int(s) for s in scenes],
        )

    def _require_live(self, method_name: str) -> None:
        if self._exported_reader is not None:
            raise RuntimeError(
                f"{method_name}() cannot be applied to a pre-exported dataset ({self._scenario_root}). "
                "Open the source scenario folder to modify synthesis/DSP settings and re-export."
            )

    def with_radar(
        self,
        preset_or_config: str | RadarConfig | dict[str, Any] | None = None,
        *,
        rotation: tuple[float, float, float] | None = None,
        enable_noise: bool | None = None,
        phase_sign: Literal[1, -1] | None = None,
        **overrides: Any,
    ) -> Dataset:
        """Return a lazy view with an updated radar preset or validated ``RadarConfig``."""
        self._require_live("with_radar")
        if isinstance(preset_or_config, str):
            radar_cfg = get_radar_preset(
                preset_or_config,
                rotation=rotation,
                enable_noise=enable_noise,
                phase_sign=phase_sign,
                **overrides,
            )
        else:
            if isinstance(preset_or_config, RadarConfig):
                data = preset_or_config.model_dump()
            else:
                data = self._config.radar.model_dump()
                data["enable"] = True
                if isinstance(preset_or_config, dict):
                    data = _deep_merge_dict(data, preset_or_config)
            if overrides:
                data = _deep_merge_dict(data, overrides)
            if rotation is not None:
                _apply_antenna_field(data.get("tx_antenna"), "rotation", tuple(rotation))
                _apply_antenna_field(data.get("rx_antenna"), "rotation", tuple(rotation))
            if phase_sign is not None:
                _apply_antenna_field(data.get("tx_antenna"), "phase_sign", phase_sign)
                _apply_antenna_field(data.get("rx_antenna"), "phase_sign", phase_sign)
            if enable_noise is not None:
                data["impairments"]["enable_noise"] = bool(enable_noise)
            radar_cfg = RadarConfig.model_validate(data)

        new_cfg = self._config.model_copy(deep=True)
        new_cfg.radar = radar_cfg
        return self._clone(config=new_cfg)

    def with_comm(
        self,
        config_or_dict: str | CommConfig | dict[str, Any] | None = None,
        **overrides: Any,
    ) -> Dataset:
        """Return a lazy view with an updated comm preset (e.g. ``'DEEPSENSE_60GHZ_16X4'``) or ``CommConfig``."""
        self._require_live("with_comm")
        if isinstance(config_or_dict, str):
            comm_cfg = get_comm_preset(config_or_dict, **overrides)
        else:
            if isinstance(config_or_dict, CommConfig):
                data = config_or_dict.model_dump()
            else:
                data = self._config.comm.model_dump()
                data["enable"] = True
                if isinstance(config_or_dict, dict):
                    data = _deep_merge_dict(data, config_or_dict)
            if overrides:
                data = _deep_merge_dict(data, overrides)
            comm_cfg = CommConfig.model_validate(data)
        new_cfg = self._config.model_copy(deep=True)
        new_cfg.comm = comm_cfg
        return self._clone(config=new_cfg)

    def with_codebook(self, codebook: Codebook) -> Dataset:
        """Return a lazy view using ``codebook`` for ``beam_powers`` and ``best_beam``."""
        self._require_live("with_codebook")
        return self._clone(codebook=codebook)

    def with_dsp(self, **dsp_options: Any) -> Dataset:
        """Return a lazy view with updated DSP options (e.g., ``n_angle_fft=64, mti=True``)."""
        self._require_live("with_dsp")
        unknown = sorted(set(dsp_options.keys()) - _VALID_DSP_OPTIONS)
        if unknown:
            raise ValueError(
                f"Unknown DSP option(s) {unknown}. Valid options: {sorted(_VALID_DSP_OPTIONS)}."
            )
        merged = dict(self._dsp_options)
        merged.update(dsp_options)
        return self._clone(dsp_options=merged)

    def with_cache(self, cache_dir: str | Path | None) -> Dataset:
        """Return a view with opt-in SHA-256 config-hash disk caching enabled (or disabled if None)."""
        return self._clone(cache_dir=cache_dir)

    def with_config(self, **dotted_overrides: Any) -> Dataset:
        """Return a lazy view applying dotted or ``__``-separated Pydantic config overrides."""
        self._require_live("with_config")
        data = self._config.model_dump()
        for key, val in dotted_overrides.items():
            data = _set_nested_dict_value(data, key, val)
        new_cfg = DeepVerseConfig.model_validate(data)
        updates: dict[str, Any] = {"config": new_cfg}
        if "scenes" in dotted_overrides:
            if new_cfg.scenes is not None:
                updates["scene_ids"] = list(new_cfg.scenes)
            elif self._catalog is not None:
                updates["scene_ids"] = list(self._catalog.scene_ids)
        return self._clone(**updates)

    def cache_paths(self, maxsize: int | None = None) -> Dataset:
        """Pin raw global-frame ``Paths`` in an in-memory LRU cache shared across derived views.

        When ``maxsize=None`` (default), automatically sizes to ``max(512, len(self))``.
        """
        if self._path_store is None:
            return self
        cap = max(512, len(self)) if maxsize is None else int(maxsize)
        if isinstance(self._path_store, MatPathReader):
            new_store: MatPathReader | ShardedPathStore = MatPathReader(
                self._path_store.catalog,
                power_normalization_db=self._path_store.power_normalization_db,
                cache_maxsize=cap,
            )
            return self._clone(path_store=new_store)
        if isinstance(self._path_store, ShardedPathStore):
            new_store = ShardedPathStore(
                self._path_store.store_dir,
                link_cache_maxsize=cap,
            )
            return self._clone(path_store=new_store)
        return self

    def sweep(
        self,
        param_path: str,
        values: Sequence[Any],
    ) -> Iterator[tuple[Any, Dataset]]:
        """Yield ``(value, DatasetView)`` pairs sharing the same underlying raw-``Paths`` cache.

        Supports convenience shortcuts ``"radar.rotation"`` (applies to both Tx & Rx) and
        ``"radar.phase_sign"``, as well as any dotted Pydantic config path.
        """
        norm = param_path.replace("__", ".").strip()
        for val in values:
            if norm == "radar.rotation":
                yield val, self.with_radar(rotation=val)
            elif norm == "radar.phase_sign":
                yield val, self.with_radar(phase_sign=val)
            else:
                yield val, self.with_config(**{param_path: val})

    def save_config(self, path: str | Path | None = None) -> Path:
        """Persist the current soft-configured ``DeepVerseConfig`` to YAML/JSON.

        Defaults to ``<scenario_root>/param/config.yaml`` and invalidates any stale
        ``param/catalog.json`` so future ``dv.open(scenario_root)`` picks it up immediately.
        """
        if path is None:
            if self._scenario_root is None:
                raise ValueError("Specify an explicit path when no scenario_root is attached.")
            out = self._scenario_root / "param" / "config.yaml"
        else:
            out = Path(path)
        saved = save_config(self._config, out)
        # Invalidate cached catalog.json if saving into this scenario's directory
        if self._scenario_root is not None:
            stale_catalog = self._scenario_root / "param" / "catalog.json"
            if stale_catalog.is_file():
                try:
                    stale_catalog.unlink()
                except OSError:
                    pass
        return saved

    # ------------------------------------------------------------------
    # Internal Synthesis & Caching Engine
    # ------------------------------------------------------------------
    def _resolve_scene_pos(self, idx: int) -> int:
        n = len(self._scene_ids)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Scene index {idx} out of range [0, {n}).")
        return idx

    def _catalog_pos_for(self, pos_idx: int) -> int:
        """Map a view-local positional index to the global catalog index for file-backed sensors."""
        p_idx = self._resolve_scene_pos(pos_idx)
        scene_id = self._scene_ids[p_idx]
        return self._scene_id_to_catalog_idx.get(scene_id, p_idx)

    def _select_bs_antenna_config(
        self,
        ant_cfg: AntennaConfig | list[AntennaConfig],
        bs_0based: int,
    ) -> AntennaConfig:
        """Select the ``AntennaConfig`` for 0-based ``bs_0based``, supporting sparse 1-based BS lists."""
        if isinstance(ant_cfg, AntennaConfig):
            return ant_cfg.model_copy(deep=True)
        if len(ant_cfg) == 1:
            return ant_cfg[0].model_copy(deep=True)
        bs_1based = bs_0based + 1
        if (
            len(ant_cfg) == len(self._config.basestations)
            and bs_1based in self._config.basestations
        ):
            slot = self._config.basestations.index(bs_1based)
            return ant_cfg[slot].model_copy(deep=True)
        if 0 <= bs_0based < len(ant_cfg):
            return ant_cfg[bs_0based].model_copy(deep=True)
        raise ValueError(
            f"Cannot map BS index {bs_0based} (1-based {bs_1based}) into antenna list of length "
            f"{len(ant_cfg)} with basestations={self._config.basestations}."
        )

    def _select_ue_antenna_config(
        self,
        ant_cfg: AntennaConfig | list[AntennaConfig],
        ue_0based: int,
    ) -> AntennaConfig:
        """Select the ``AntennaConfig`` for 0-based ``ue_0based`` (handles multi-UE lists cleanly)."""
        if isinstance(ant_cfg, AntennaConfig):
            return ant_cfg.model_copy(deep=True)
        if len(ant_cfg) == 1:
            return ant_cfg[0].model_copy(deep=True)
        if 0 <= ue_0based < len(ant_cfg):
            return ant_cfg[ue_0based].model_copy(deep=True)
        raise ValueError(
            f"UE index {ue_0based} out of range for ue_antenna list of length {len(ant_cfg)}."
        )

    def _require_path_store(self) -> MatPathReader | ShardedPathStore:
        if self._path_store is None:
            raise RuntimeError(
                f"No wireless ray-tracing path store attached to Dataset({self.scenario_name!r})."
            )
        return self._path_store

    def _per_scene_rng(
        self,
        seed: int | None,
        scene_id: int,
        tx_idx: int,
        rx_idx: int,
    ) -> np.random.Generator | None:
        if seed is None:
            return np.random.default_rng()
        seq = np.random.SeedSequence([int(seed), int(scene_id), int(tx_idx), int(rx_idx)])
        return np.random.default_rng(seq)

    def _get_radar_channel(self) -> RadarChannel:
        if self._radar_channel is not None:
            return self._radar_channel
        store = self._require_path_store()
        rcfg = self._config.radar
        tx_ant = Antenna.from_config(
            self._select_bs_antenna_config(rcfg.tx_antenna, self._radar_link[0])
        )
        rx_ant = Antenna.from_config(
            self._select_bs_antenna_config(rcfg.rx_antenna, self._radar_link[1])
        )
        f0 = rcfg.carrier_freq if rcfg.carrier_freq is not None else store.carrier_freq
        n_tx_tdm = (
            tx_ant.num_ports
            if (rcfg.fmcw.tdm_mimo and rcfg.fmcw.active_tx_mask is None)
            else None
        )
        wf = FMCWWaveform.from_config(rcfg.fmcw, carrier_freq=f0, n_tx_tdm=n_tx_tdm)
        has_imp = (
            rcfg.impairments.enable_noise
            or rcfg.impairments.if_hpf_cutoff_hz is not None
            or rcfg.impairments.adc_bits is not None
            or rcfg.impairments.lo_phase_noise_std_rad > 0
            or rcfg.impairments.antenna_gain_dbi != 0
            or rcfg.impairments.tx_power_dbm != 30.0
        )
        self._radar_channel = RadarChannel(
            tx_antenna=tx_ant,
            rx_antenna=rx_ant,
            waveform=wf,
            impairments=rcfg.impairments if has_imp else None,
            min_path_power_db_rel=rcfg.min_path_power_db_rel,
            max_num_paths=rcfg.num_paths,
            dtype=self._dtype,
            device=self._device,
            backend=self._backend,
        )
        return self._radar_channel

    def _get_comm_channel(self, bs_to_bs: bool = False) -> OFDMChannel:
        if bs_to_bs and self._comm_bs_channel is not None:
            return self._comm_bs_channel
        if not bs_to_bs and self._comm_channel is not None:
            return self._comm_channel

        store = self._require_path_store()
        ccfg = self._config.comm
        if bs_to_bs:
            tx_ant = Antenna.from_config(
                self._select_bs_antenna_config(ccfg.bs_antenna, self._radar_link[0])
            )
            rx_ant = Antenna.from_config(
                self._select_bs_antenna_config(ccfg.bs_antenna, self._radar_link[1])
            )
        else:
            tx_ant = Antenna.from_config(
                self._select_bs_antenna_config(ccfg.bs_antenna, self._bs)
            )
            rx_ant = Antenna.from_config(
                self._select_ue_antenna_config(ccfg.ue_antenna, self._ue)
            )

        ch = OFDMChannel.from_config(
            tx_antenna=tx_ant,
            rx_antenna=rx_ant,
            comm_cfg=ccfg,
            carrier_freq=store.carrier_freq,
            dtype=self._dtype,
            device=self._device,
            backend=self._backend,
        )
        if bs_to_bs:
            self._comm_bs_channel = ch
        else:
            self._comm_channel = ch
        return ch

    def _get_codebook(self) -> Codebook:
        if self._codebook is not None:
            return self._codebook
        if self._cached_default_codebook is not None:
            return self._cached_default_codebook
        comm_ch = self._get_comm_channel(bs_to_bs=False)
        n_ant = comm_ch.tx_antenna.num_ports
        # Default unitary DFT codebook matching tx_antenna.num_ports (min 1)
        self._cached_default_codebook = DFTCodebook(
            num_antennas=n_ant,
            num_beams=max(1, n_ant),
            spacing=comm_ch.tx_antenna.spacing[0],
            phase_sign=comm_ch.tx_antenna.phase_sign,
        )
        return self._cached_default_codebook

    def _is_stochastic_uncacheable(self, modality: str) -> bool:
        if modality in ("radar", "range_angle", "range_doppler"):
            imp = self._config.radar.impairments
            return bool((imp.enable_noise or imp.lo_phase_noise_std_rad > 0) and imp.seed is None)
        if modality in ("comm", "comm_bs", "beam_powers", "best_beam"):
            imp = self._config.comm.impairments
            return bool((imp.enable_noise or imp.lo_phase_noise_std_rad > 0) and imp.seed is None)
        return False

    def _disk_cache_path(self, modality: str, scene_id: int) -> Path | None:
        if self._cache_dir is None:
            return None
        if self._is_stochastic_uncacheable(modality):
            if not self._warned_uncacheable:
                self._warned_uncacheable = True
                warnings.warn(
                    f"Skipping cache_dir for stochastic modality {modality!r} because impairments.seed "
                    "is None (unseeded random noise). Set impairments.seed=<int> to enable deterministic caching.",
                    UserWarning,
                    stacklevel=3,
                )
            return None
        return self._cache_dir / self.recipe_hash[:16] / f"{modality}_s{scene_id}.npy"

    def get_modality_item(self, modality: str, pos_idx: int, **overrides: Any) -> Any:
        """Lazily fetch or synthesize one scene of ``modality`` at positional index ``pos_idx``."""
        p_idx = self._resolve_scene_pos(pos_idx)
        scene_id = self._scene_ids[p_idx]

        # Fast path: pre-exported sharded dataset (zero re-synthesis!)
        if self._exported_reader is not None and not overrides and modality in self._exported_reader.modalities:
            return self._exported_reader.read_item(modality, scene_id)

        # Per-call soft overrides (e.g., ds.radar(100, rx_rotation=(0, 0, -45)))
        if overrides:
            patched = self._apply_call_overrides(modality, overrides)
            return patched.get_modality_item(modality, p_idx)

        # Opt-in SHA-256 config-hash disk cache check
        cache_path = self._disk_cache_path(modality, scene_id)
        if cache_path is not None and cache_path.is_file():
            val = np.load(cache_path)
            return val.item() if val.ndim == 0 else val

        result = self._compute_modality_item(modality, p_idx, scene_id)

        if cache_path is not None and isinstance(result, (np.ndarray, int, float, np.number)):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = _unique_tmp_path(cache_path)
            with open(tmp, "wb") as fh:
                np.save(fh, np.asarray(result))
            os.replace(tmp, cache_path)

        return result

    def _apply_call_overrides(self, modality: str, overrides: dict[str, Any]) -> Dataset:
        ov = dict(overrides)
        ds_out: Dataset = self
        if modality in ("range_angle", "range_doppler"):
            dsp_ov = {k: ov.pop(k) for k in list(ov.keys()) if k in _VALID_DSP_OPTIONS}
            if dsp_ov:
                ds_out = ds_out.with_dsp(**dsp_ov)
            if not ov:
                return ds_out
        if modality in ("radar", "range_angle", "range_doppler"):
            tx_rot = ov.pop("tx_rotation", None)
            rx_rot = ov.pop("rx_rotation", None)
            rot = ov.pop("rotation", None)
            ps = ov.pop("phase_sign", None)
            tx_ant = {"rotation": tx_rot} if tx_rot is not None else None
            rx_ant = {"rotation": rx_rot} if rx_rot is not None else None
            return ds_out.with_radar(
                rotation=rot,
                phase_sign=ps,
                **({"tx_antenna": tx_ant} if tx_ant else {}),
                **({"rx_antenna": rx_ant} if rx_ant else {}),
                **ov,
            )
        return ds_out.with_config(**ov)

    def _get_base_for_derived(self, base_mod: str, pos_idx: int, scene_id: int) -> Any:
        """Fetch base modality for a derived view without writing raw base arrays to disk cache."""
        if self._exported_reader is not None and base_mod in self._exported_reader.modalities:
            return self._exported_reader.read_item(base_mod, scene_id)
        cache_path = self._disk_cache_path(base_mod, scene_id)
        if cache_path is not None and cache_path.is_file():
            val = np.load(cache_path)
            return val.item() if val.ndim == 0 else val
        return self._compute_modality_item(base_mod, pos_idx, scene_id)

    def _dsp_range_angle(self, cube: np.ndarray) -> np.ndarray:
        opts = {k: v for k, v in self._dsp_options.items() if k in _RA_DSP_KEYS}
        return range_angle_map(cube, **opts)

    def _dsp_range_doppler(self, cube: np.ndarray) -> np.ndarray:
        opts = {k: v for k, v in self._dsp_options.items() if k in _RD_DSP_KEYS}
        return range_doppler_map(cube, **opts)

    def _compute_modality_item(self, modality: str, pos_idx: int, scene_id: int) -> Any:
        if modality == "paths":
            store = self._require_path_store()
            tx, rx = self._radar_link
            return store.load_bs_bs(scene_id, tx_bs=tx, rx_bs=rx).paths

        if modality == "comm_paths":
            store = self._require_path_store()
            return store.load_bs_ue(scene_id, tx_bs=self._bs, ue_idx=self._ue).paths

        if modality == "radar":
            store = self._require_path_store()
            tx, rx = self._radar_link
            link = store.load_bs_bs(scene_id, tx_bs=tx, rx_bs=rx)
            ch = self._get_radar_channel()
            rng = self._per_scene_rng(self._config.radar.impairments.seed, scene_id, tx, rx)
            warn = not self._warned_freq_mismatch
            cube = ch.generate(link.paths, rng=rng, warn_freq_mismatch=warn)
            self._warned_freq_mismatch = True
            return cube

        if modality == "range_angle":
            cube = self._get_base_for_derived("radar", pos_idx, scene_id)
            return self._dsp_range_angle(cube)

        if modality == "range_doppler":
            cube = self._get_base_for_derived("radar", pos_idx, scene_id)
            return self._dsp_range_doppler(cube)

        if modality == "comm":
            store = self._require_path_store()
            link = store.load_bs_ue(scene_id, tx_bs=self._bs, ue_idx=self._ue)
            ch = self._get_comm_channel(bs_to_bs=False)
            rng = self._per_scene_rng(self._config.comm.impairments.seed, scene_id, self._bs, self._ue)
            return ch.generate(link.paths, rng=rng)

        if modality == "comm_bs":
            store = self._require_path_store()
            tx, rx = self._radar_link
            link = store.load_bs_bs(scene_id, tx_bs=tx, rx_bs=rx)
            ch = self._get_comm_channel(bs_to_bs=True)
            rng = self._per_scene_rng(self._config.comm.impairments.seed, scene_id, tx, rx)
            return ch.generate(link.paths, rng=rng)

        if modality == "beam_powers":
            h = self._get_base_for_derived("comm", pos_idx, scene_id)
            return self._get_codebook().beam_powers(h)

        if modality == "best_beam":
            h = self._get_base_for_derived("comm", pos_idx, scene_id)
            return self._get_codebook().best_beam(h)

        if modality == "camera":
            if self._camera is None or self._camera.num_sensors == 0:
                raise RuntimeError("No camera sensor available in this scenario.")
            return self._camera.load(self._catalog_pos_for(pos_idx), sensor=self._sensor)

        if modality == "lidar":
            if self._lidar is None or self._lidar.num_sensors == 0:
                raise RuntimeError("No LiDAR sensor available in this scenario.")
            return self._lidar.load(self._catalog_pos_for(pos_idx), sensor=self._sensor)

        if modality == "mobility":
            if self._mobility is None or not self._mobility.available:
                raise RuntimeError("No mobility.mat available in this scenario.")
            return self._mobility.get_scene(scene_id)

        raise ValueError(
            f"Unknown modality {modality!r}. Supported: 'radar', 'range_angle', 'range_doppler', "
            "'comm', 'comm_bs', 'beam_powers', 'best_beam', 'paths', 'camera', 'lidar', 'mobility'."
        )

    # ------------------------------------------------------------------
    # One-Line Sharded Export
    # ------------------------------------------------------------------
    def export(
        self,
        out_dir: str | Path,
        *,
        modalities: Sequence[str] = ("radar",),
        shard_size: int = 500,
        format: ExportFormat = "auto",
        compression: str | None = "lzf",
        resume: bool = True,
        overwrite: bool = False,
        progress: bool = True,
    ) -> Path:
        """Materialize and export selected modalities for all scenes in one line.

        Deduplicates shared synthesis per scene (e.g. exporting ``["radar", "range_angle",
        "range_doppler"]`` synthesizes ``radar`` only ONCE per scene) and writes atomic,
        resumable sharded ``.h5`` or ``.npz`` files reopenable via ``dv.open(out_dir)``.
        """
        if shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size}.")
        mod_list = list(modalities)
        if not mod_list:
            raise ValueError("modalities must be non-empty.")

        bad_mods = [m for m in mod_list if m in _UNEXPORTABLE_MODALITIES]
        if bad_mods:
            raise ValueError(
                f"Cannot export ragged/object modality {bad_mods} as fixed-shape tensor shards. "
                "Use `deepverse pack` for raw paths, or access lidar/mobility lazily from the scenario."
            )

        resolved_fmt: Literal["h5", "npz"]
        if format == "auto":
            resolved_fmt = "h5" if _has_h5py() else "npz"
        elif format == "h5":
            if not _has_h5py():
                raise ImportError("format='h5' requires h5py (`pip install DeepVerse[io]`).")
            resolved_fmt = "h5"
        elif format == "npz":
            resolved_fmt = "npz"
        else:
            raise ValueError(f"Unsupported export format {format!r}; expected 'auto', 'h5', or 'npz'.")

        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)
        manifest_path = out_path / "manifest.json"
        r_hash = self.recipe_hash

        completed: dict[str, dict[str, Any]] = {}
        if resume and not overwrite and manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("recipe_hash") != r_hash
                or existing.get("modalities") != mod_list
                or existing.get("format") != resolved_fmt
                or existing.get("shard_size") != shard_size
            ):
                raise ValueError(
                    f"Existing export in {out_path} has a different recipe/modalities/format. "
                    "Pass overwrite=True to replace it."
                )
            for sh in existing.get("shards", []):
                if (out_path / sh["filename"]).is_file():
                    completed[sh["filename"]] = sh

        manifest_base: dict[str, Any] = {
            "store_type": "exported_dataset",
            "schema_version": EXPORT_SCHEMA_VERSION,
            "format": resolved_fmt,
            "scenario_name": self.scenario_name,
            "recipe_hash": r_hash,
            "modalities": mod_list,
            "scene_ids": self._scene_ids,
            "shard_size": shard_size,
            "config": self._config.model_dump(mode="json"),
        }

        mod_set = set(mod_list)
        need_radar_base = bool(mod_set & {"radar", "range_angle", "range_doppler"})
        need_comm_base = bool(mod_set & {"comm", "beam_powers", "best_beam"})

        shard_entries: list[dict[str, Any]] = []
        n_total = len(self._scene_ids)
        pbar: Any = None
        if progress:
            try:
                from tqdm import tqdm

                pbar = tqdm(
                    total=n_total,
                    desc=f"Exporting {self.scenario_name} ({','.join(mod_list)})",
                    unit="scene",
                )
            except ImportError:
                pbar = None

        try:
            for shard_idx, start in enumerate(range(0, n_total, shard_size)):
                end = min(start + shard_size, n_total)
                shard_scene_ids = self._scene_ids[start:end]
                fname = f"shard_{shard_idx:04d}.{resolved_fmt}"
                shard_file = out_path / fname

                if fname in completed and completed[fname]["scene_ids"] == shard_scene_ids:
                    shard_entries.append(completed[fname])
                    if pbar is not None:
                        pbar.update(len(shard_scene_ids))
                    continue

                # DAG-deduplicated per-scene synthesis: compute radar/comm at most ONCE per scene!
                per_mod_items: dict[str, list[Any]] = {m: [] for m in mod_list}
                for pos_i in range(start, end):
                    sid = self._scene_ids[pos_i]
                    radar_cube: np.ndarray | None = None
                    comm_h: np.ndarray | None = None
                    beam_p: np.ndarray | None = None

                    if need_radar_base and self._exported_reader is None:
                        radar_cube = (
                            self.get_modality_item("radar", pos_i)
                            if "radar" in mod_set
                            else self._get_base_for_derived("radar", pos_i, sid)
                        )
                    if need_comm_base and self._exported_reader is None:
                        comm_h = (
                            self.get_modality_item("comm", pos_i)
                            if "comm" in mod_set
                            else self._get_base_for_derived("comm", pos_i, sid)
                        )

                    for mod in mod_list:
                        if self._exported_reader is not None and mod in self._exported_reader.modalities:
                            val = self._exported_reader.read_item(mod, sid)
                        elif mod == "radar" and radar_cube is not None:
                            val = radar_cube
                        elif mod == "range_angle" and radar_cube is not None:
                            val = self._dsp_range_angle(radar_cube)
                        elif mod == "range_doppler" and radar_cube is not None:
                            val = self._dsp_range_doppler(radar_cube)
                        elif mod == "comm" and comm_h is not None:
                            val = comm_h
                        elif mod == "beam_powers" and comm_h is not None:
                            if beam_p is None:
                                beam_p = self._get_codebook().beam_powers(comm_h)
                            val = beam_p
                        elif mod == "best_beam" and comm_h is not None:
                            if beam_p is None:
                                beam_p = self._get_codebook().beam_powers(comm_h)
                            val = int(np.argmax(beam_p))
                        else:
                            val = self.get_modality_item(mod, pos_i)
                        per_mod_items[mod].append(val)
                    if pbar is not None:
                        pbar.update(1)

                arrays: dict[str, np.ndarray] = {
                    mod: np.stack([np.asarray(x) for x in per_mod_items[mod]], axis=0)
                    for mod in mod_list
                }

                tmp_file = _unique_tmp_path(shard_file)
                if resolved_fmt == "h5":
                    import h5py

                    with h5py.File(tmp_file, "w") as h5f:
                        for mod, arr in arrays.items():
                            use_comp = compression if arr.size >= 64 else None
                            chunks = (1, *arr.shape[1:]) if (use_comp is not None and arr.ndim >= 2) else None
                            h5f.create_dataset(mod, data=arr, compression=use_comp, chunks=chunks)
                else:
                    with open(tmp_file, "wb") as fh:
                        np.savez_compressed(fh, **arrays)
                os.replace(tmp_file, shard_file)

                shard_entries.append(
                    {
                        "filename": fname,
                        "scene_ids": shard_scene_ids,
                        "num_scenes": len(shard_scene_ids),
                    }
                )
                _atomic_write_json(manifest_path, {**manifest_base, "shards": shard_entries})
        finally:
            if pbar is not None:
                pbar.close()

        _atomic_write_json(manifest_path, {**manifest_base, "shards": shard_entries})
        return out_path

    # ------------------------------------------------------------------
    # Leak-Free Splits, Sequence Windowing & PyTorch DataLoader
    # ------------------------------------------------------------------
    def split(
        self,
        ratios: tuple[float, ...] = (0.7, 0.15, 0.15),
        *,
        strategy: Literal["temporal", "episode"] = "temporal",
        gap: int = 0,
        max_scene_step: int = 1,
    ) -> tuple[Dataset, ...]:
        """Return leak-free ``Dataset`` splits (``strategy='temporal'`` or ``'episode'``)."""
        if strategy == "temporal":
            index_groups = compute_leak_free_splits(len(self), ratios=ratios, gap=gap)
        elif strategy == "episode":
            index_groups = compute_episode_splits(
                self._scene_ids, ratios=ratios, max_scene_step=max_scene_step
            )
        else:
            raise ValueError(
                f"Unsupported split strategy {strategy!r}; expected 'temporal' or 'episode'."
            )
        return tuple(
            self._clone(scene_ids=[self._scene_ids[i] for i in group]) for group in index_groups
        )

    def window(
        self,
        *,
        history: int = 5,
        horizon: int = 1,
        stride: int = 1,
        inputs: Sequence[str] = ("range_angle",),
        targets: Sequence[str] = ("best_beam",),
        require_contiguous: bool = True,
        max_scene_step: int = 1,
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> WindowedDataset:
        """Create a lazy, gap-aware sequence window dataset for temporal ML models."""
        return WindowedDataset(
            self,
            history=history,
            horizon=horizon,
            stride=stride,
            inputs=inputs,
            targets=targets,
            require_contiguous=require_contiguous,
            max_scene_step=max_scene_step,
            transform=transform,
        )

    def to_torch(
        self,
        modalities: Sequence[str],
        *,
        transform: Callable[[dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Wrap selected modalities into a native ``torch.utils.data.Dataset``."""
        return make_torch_dataset(self, modalities=modalities, transform=transform)

    def dataloader(
        self,
        modalities: Sequence[str],
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        transform: Callable[[dict[str, Any]], Any] | None = None,
        **dataloader_kwargs: Any,
    ) -> Any:
        """Return a ready-to-iterate ``torch.utils.data.DataLoader`` over selected modalities."""
        torch = require_torch()
        torch_ds = self.to_torch(modalities=modalities, transform=transform)
        return torch.utils.data.DataLoader(
            torch_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            collate_fn=collate_fn,
            **dataloader_kwargs,
        )


def open_dataset(
    source: str | Path | DeepVerseConfig,
    **kwargs: Any,
) -> Dataset:
    """Convenience entry point ``dv.open(...)`` for opening any DeepVerse scenario or export."""
    return Dataset.open(source, **kwargs)
