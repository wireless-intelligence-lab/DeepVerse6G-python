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
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator, Literal, Sequence

import numpy as np

from ..comm import Codebook, DFTCodebook, OFDMChannel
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
    get_radar_preset,
    range_angle_map,
    range_doppler_map,
)
from ..sensors import CameraLoader, LiDARLoader, MobilityLoader
from .torch_adapter import WindowedDataset, compute_leak_free_splits, make_torch_dataset

logger = logging.getLogger(__name__)

EXPORT_SCHEMA_VERSION = 1
ExportFormat = Literal["auto", "h5", "npz"]
DTypeName = Literal["complex64", "complex128"]


def _has_h5py() -> bool:
    try:
        import h5py  # noqa: F401

        return True
    except ImportError:
        return False


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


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

    def close(self) -> None:
        with self._lock:
            for handle in self._cache.values():
                if hasattr(handle, "close"):
                    try:
                        handle.close()
                    except Exception:
                        pass
            self._cache.clear()

    def _get_shard(self, filename: str) -> Any:
        with self._lock:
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
        shard = self._get_shard(fname)
        with self._lock:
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

    def __getitem__(self, idx: int | slice | Sequence[int]) -> Any:
        if isinstance(idx, (int, np.integer)):
            return self._dataset.get_modality_item(self.modality, int(idx))
        if isinstance(idx, slice):
            indices = range(*idx.indices(len(self)))
            return self._materialize_indices(list(indices))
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
        scene_idx = self._dataset._resolve_scene_pos(idx)
        if self.modality == "camera":
            if self._dataset._camera is None:
                raise RuntimeError("No camera sensor discovered in this scenario.")
            return self._dataset._camera.get_path(scene_idx, sensor=sensor)
        if self.modality == "lidar":
            if self._dataset._lidar is None:
                raise RuntimeError("No LiDAR sensor discovered in this scenario.")
            return self._dataset._lidar.get_path(scene_idx, sensor=sensor)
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
        compression: str | None = "gzip",
        resume: bool = True,
        overwrite: bool = False,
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
    def camera(self) -> np.ndarray:
        return self._dataset.get_modality_item("camera", self._pos_idx)

    @property
    def lidar(self) -> np.ndarray:
        return self._dataset.get_modality_item("lidar", self._pos_idx)

    @property
    def mobility(self) -> Any:
        return self._dataset.get_modality_item("mobility", self._pos_idx)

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
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._scenario_root = scenario_root
        self._catalog = catalog
        self._path_store = path_store
        self._exported_reader = exported_reader
        self._scene_ids: list[int] = [int(s) for s in scene_ids]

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

        # Lazily constructed physics channels & deduplicated warning state
        self._radar_channel: RadarChannel | None = None
        self._comm_channel: OFDMChannel | None = None
        self._comm_bs_channel: OFDMChannel | None = None
        self._warned_freq_mismatch: bool = False

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def open(
        cls,
        source: str | Path | DeepVerseConfig,
        *,
        radar: str | RadarConfig | dict[str, Any] | None = None,
        comm: CommConfig | dict[str, Any] | None = None,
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
        """Deterministic SHA-256 hash of scenario + synthesis config + active link + dtype."""
        payload = {
            "scenario": self.scenario_name,
            "config": self._config.model_dump(mode="json"),
            "bs": self._bs,
            "ue": self._ue,
            "radar_link": list(self._radar_link),
            "sensor": self._sensor,
            "dsp_options": self._dsp_options,
            "dtype": self._dtype,
            "codebook": (
                None
                if self._codebook is None
                else {
                    "cls": type(self._codebook).__name__,
                    "num_antennas": self._codebook.num_antennas,
                    "num_beams": self._codebook.num_beams,
                }
            ),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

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
    def camera(self) -> ModalityView:
        return ModalityView(self, "camera")

    @property
    def lidar(self) -> ModalityView:
        return ModalityView(self, "lidar")

    @property
    def mobility(self) -> ModalityView:
        return ModalityView(self, "mobility")

    def __len__(self) -> int:
        return len(self._scene_ids)

    def __getitem__(self, idx: int | slice | Sequence[int]) -> SceneView | Dataset:
        """``ds[i]`` -> zero-work ``SceneView``; ``ds[0:500]`` -> zero-work sliced ``Dataset``."""
        if isinstance(idx, (int, np.integer)):
            return SceneView(self, self._resolve_scene_pos(int(idx)))
        if isinstance(idx, slice):
            return self._clone(scene_ids=self._scene_ids[idx])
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

    def close(self) -> None:
        """Close any underlying HDF5 shard handles."""
        if self._exported_reader is not None:
            self._exported_reader.close()
        if isinstance(self._path_store, ShardedPathStore):
            self._path_store.close()

    # ------------------------------------------------------------------
    # Immutable O(1) View Modifiers & Soft->Hard Config Persistence
    # ------------------------------------------------------------------
    def _clone(self, **updates: Any) -> Dataset:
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
        if isinstance(preset_or_config, str):
            radar_cfg = get_radar_preset(
                preset_or_config,
                rotation=rotation,
                enable_noise=enable_noise,
                phase_sign=phase_sign,
                **overrides,
            )
        elif isinstance(preset_or_config, RadarConfig):
            data = preset_or_config.model_dump()
            data.update(overrides)
            radar_cfg = RadarConfig.model_validate(data)
        else:
            data = self._config.radar.model_dump()
            data["enable"] = True
            if isinstance(preset_or_config, dict):
                data.update(preset_or_config)
            if rotation is not None:
                if isinstance(data["tx_antenna"], dict):
                    data["tx_antenna"]["rotation"] = tuple(rotation)
                if isinstance(data["rx_antenna"], dict):
                    data["rx_antenna"]["rotation"] = tuple(rotation)
            if phase_sign is not None:
                if isinstance(data["tx_antenna"], dict):
                    data["tx_antenna"]["phase_sign"] = phase_sign
                if isinstance(data["rx_antenna"], dict):
                    data["rx_antenna"]["phase_sign"] = phase_sign
            if enable_noise is not None:
                data["impairments"]["enable_noise"] = bool(enable_noise)
            for k, v in overrides.items():
                if isinstance(v, dict) and isinstance(data.get(k), dict):
                    data[k].update(v)
                else:
                    data[k] = v
            radar_cfg = RadarConfig.model_validate(data)

        new_cfg = self._config.model_copy(deep=True)
        new_cfg.radar = radar_cfg
        return self._clone(config=new_cfg)

    def with_comm(
        self,
        config_or_dict: CommConfig | dict[str, Any] | None = None,
        **overrides: Any,
    ) -> Dataset:
        """Return a lazy view with an updated ``CommConfig``."""
        if isinstance(config_or_dict, CommConfig):
            data = config_or_dict.model_dump()
            data.update(overrides)
        else:
            data = self._config.comm.model_dump()
            data["enable"] = True
            if isinstance(config_or_dict, dict):
                for k, v in config_or_dict.items():
                    if isinstance(v, dict) and isinstance(data.get(k), dict):
                        data[k].update(v)
                    else:
                        data[k] = v
            for k, v in overrides.items():
                if isinstance(v, dict) and isinstance(data.get(k), dict):
                    data[k].update(v)
                else:
                    data[k] = v
        new_cfg = self._config.model_copy(deep=True)
        new_cfg.comm = CommConfig.model_validate(data)
        return self._clone(config=new_cfg)

    def with_codebook(self, codebook: Codebook) -> Dataset:
        """Return a lazy view using ``codebook`` for ``beam_powers`` and ``best_beam``."""
        return self._clone(codebook=codebook)

    def with_dsp(self, **dsp_options: Any) -> Dataset:
        """Return a lazy view with updated DSP options (e.g., ``n_angle_fft=64, mti=True``)."""
        merged = dict(self._dsp_options)
        merged.update(dsp_options)
        return self._clone(dsp_options=merged)

    def with_cache(self, cache_dir: str | Path | None) -> Dataset:
        """Return a view with opt-in SHA-256 config-hash disk caching enabled (or disabled if None)."""
        return self._clone(cache_dir=cache_dir)

    def with_config(self, **dotted_overrides: Any) -> Dataset:
        """Return a lazy view applying dotted or ``__``-separated Pydantic config overrides."""
        data = self._config.model_dump()
        for key, val in dotted_overrides.items():
            data = _set_nested_dict_value(data, key, val)
        return self._clone(config=DeepVerseConfig.model_validate(data))

    def cache_paths(self, maxsize: int = 512) -> Dataset:
        """Pin raw global-frame ``Paths`` in an in-memory LRU cache shared across derived views."""
        if self._path_store is None:
            return self
        if isinstance(self._path_store, MatPathReader):
            new_store: MatPathReader | ShardedPathStore = MatPathReader(
                self._path_store.catalog,
                power_normalization_db=self._path_store.power_normalization_db,
                cache_maxsize=int(maxsize),
            )
            return self._clone(path_store=new_store)
        if isinstance(self._path_store, ShardedPathStore):
            new_store = ShardedPathStore(
                self._path_store.store_dir,
                link_cache_maxsize=int(maxsize),
            )
            return self._clone(path_store=new_store)
        return self

    def sweep(
        self,
        param_path: str,
        values: Sequence[Any],
    ) -> Iterator[tuple[Any, Dataset]]:
        """Yield ``(value, DatasetView)`` pairs sharing the same underlying raw-``Paths`` cache."""
        for val in values:
            yield val, self.with_config(**{param_path: val})

    def save_config(self, path: str | Path | None = None) -> Path:
        """Persist the current soft-configured ``DeepVerseConfig`` to YAML/JSON.

        Defaults to ``<scenario_root>/param/config.yaml`` so future ``dv.open(scenario_root)``
        picks it up automatically.
        """
        if path is None:
            if self._scenario_root is None:
                raise ValueError("Specify an explicit path when no scenario_root is attached.")
            out = self._scenario_root / "param" / "config.yaml"
        else:
            out = Path(path)
        return save_config(self._config, out)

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
        n_bs = max(len(self._config.basestations), self._radar_link[0] + 1, self._radar_link[1] + 1)
        tx_cfgs = resolve_antenna_configs(rcfg.tx_antenna, n_bs)
        rx_cfgs = resolve_antenna_configs(rcfg.rx_antenna, n_bs)
        tx_ant = Antenna.from_config(tx_cfgs[self._radar_link[0]])
        rx_ant = Antenna.from_config(rx_cfgs[self._radar_link[1]])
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
        n_bs = max(len(self._config.basestations), self._bs + 1, self._radar_link[1] + 1)
        bs_cfgs = resolve_antenna_configs(ccfg.bs_antenna, n_bs)
        tx_ant = Antenna.from_config(bs_cfgs[self._bs])
        if bs_to_bs:
            rx_ant = Antenna.from_config(bs_cfgs[self._radar_link[1]])
        else:
            ue_cfgs = resolve_antenna_configs(ccfg.ue_antenna, max(1, self._ue + 1))
            rx_ant = Antenna.from_config(ue_cfgs[self._ue])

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
        comm_ch = self._get_comm_channel(bs_to_bs=False)
        n_ant = comm_ch.tx_antenna.num_ports
        # Sensible default: oversampled DFT codebook (4x antennas, min 1)
        return DFTCodebook(
            num_antennas=n_ant,
            num_beams=max(1, n_ant),
            spacing=comm_ch.tx_antenna.spacing[0],
            phase_sign=comm_ch.tx_antenna.phase_sign,
        )

    def _is_stochastic_uncacheable(self, modality: str) -> bool:
        if modality in ("radar", "range_angle", "range_doppler"):
            imp = self._config.radar.impairments
            return bool((imp.enable_noise or imp.lo_phase_noise_std_rad > 0) and imp.seed is None)
        if modality in ("comm", "comm_bs", "beam_powers", "best_beam"):
            imp = self._config.comm.impairments
            return bool((imp.enable_noise or imp.lo_phase_noise_std_rad > 0) and imp.seed is None)
        return False

    def _disk_cache_path(self, modality: str, scene_id: int) -> Path | None:
        if self._cache_dir is None or self._is_stochastic_uncacheable(modality):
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
            tmp = cache_path.with_suffix(".tmp.npy")
            np.save(tmp, np.asarray(result))
            os.replace(tmp, cache_path)

        return result

    def _apply_call_overrides(self, modality: str, overrides: dict[str, Any]) -> Dataset:
        ov = dict(overrides)
        if modality in ("radar", "range_angle", "range_doppler"):
            tx_rot = ov.pop("tx_rotation", None)
            rx_rot = ov.pop("rx_rotation", None)
            rot = ov.pop("rotation", None)
            ps = ov.pop("phase_sign", None)
            tx_ant = {"rotation": tx_rot} if tx_rot is not None else None
            rx_ant = {"rotation": rx_rot} if rx_rot is not None else None
            return self.with_radar(
                rotation=rot,
                phase_sign=ps,
                **({"tx_antenna": tx_ant} if tx_ant else {}),
                **({"rx_antenna": rx_ant} if rx_ant else {}),
                **ov,
            )
        return self.with_config(**ov)

    def _compute_modality_item(self, modality: str, pos_idx: int, scene_id: int) -> Any:
        if modality == "paths":
            store = self._require_path_store()
            tx, rx = self._radar_link
            return store.load_bs_bs(scene_id, tx_bs=tx, rx_bs=rx).paths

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
            cube = self.get_modality_item("radar", pos_idx)
            opts = {
                k: v
                for k, v in self._dsp_options.items()
                if k in ("n_range_fft", "n_angle_fft", "range_window", "angle_window", "mti", "mti_method", "tx_idx", "chirp_reduce", "output")
            }
            return range_angle_map(cube, **opts)

        if modality == "range_doppler":
            cube = self.get_modality_item("radar", pos_idx)
            opts = {
                k: v
                for k, v in self._dsp_options.items()
                if k in ("n_range_fft", "n_doppler_fft", "range_window", "doppler_window", "mti", "mti_method", "tx_idx", "output")
            }
            return range_doppler_map(cube, **opts)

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
            h = self.get_modality_item("comm", pos_idx)
            return self._get_codebook().beam_powers(h)

        if modality == "best_beam":
            h = self.get_modality_item("comm", pos_idx)
            return self._get_codebook().best_beam(h)

        if modality == "camera":
            if self._camera is None or self._camera.num_sensors == 0:
                raise RuntimeError("No camera sensor available in this scenario.")
            return self._camera.load(pos_idx, sensor=self._sensor)

        if modality == "lidar":
            if self._lidar is None or self._lidar.num_sensors == 0:
                raise RuntimeError("No LiDAR sensor available in this scenario.")
            return self._lidar.load(pos_idx, sensor=self._sensor)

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
        compression: str | None = "gzip",
        resume: bool = True,
        overwrite: bool = False,
    ) -> Path:
        """Materialize and export selected modalities for all scenes in one line.

        Writes atomic, resumable sharded ``.h5`` or ``.npz`` files plus ``manifest.json``
        storing the full ``DeepVerseConfig`` and SHA-256 ``recipe_hash``.
        The exported directory re-opens with ``dv.open(out_dir)`` for zero-compute training!
        """
        if shard_size < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size}.")
        mod_list = list(modalities)
        if not mod_list:
            raise ValueError("modalities must be non-empty.")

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

        shard_entries: list[dict[str, Any]] = []
        n_total = len(self._scene_ids)

        for shard_idx, start in enumerate(range(0, n_total, shard_size)):
            end = min(start + shard_size, n_total)
            shard_scene_ids = self._scene_ids[start:end]
            fname = f"shard_{shard_idx:04d}.{resolved_fmt}"
            shard_file = out_path / fname

            if fname in completed and completed[fname]["scene_ids"] == shard_scene_ids:
                shard_entries.append(completed[fname])
                continue

            arrays: dict[str, np.ndarray] = {}
            for mod in mod_list:
                items = [self.get_modality_item(mod, i) for i in range(start, end)]
                arrays[mod] = np.stack([np.asarray(x) for x in items], axis=0)

            tmp_file = shard_file.with_suffix(shard_file.suffix + ".tmp")
            if resolved_fmt == "h5":
                import h5py

                with h5py.File(tmp_file, "w") as h5f:
                    for mod, arr in arrays.items():
                        use_comp = compression if arr.size >= 64 else None
                        h5f.create_dataset(mod, data=arr, compression=use_comp)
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

        _atomic_write_json(manifest_path, {**manifest_base, "shards": shard_entries})
        return out_path

    # ------------------------------------------------------------------
    # Leak-Free Splits, Sequence Windowing & PyTorch DataLoader
    # ------------------------------------------------------------------
    def split(
        self,
        ratios: tuple[float, ...] = (0.7, 0.15, 0.15),
        *,
        strategy: Literal["temporal"] = "temporal",
        gap: int = 0,
    ) -> tuple[Dataset, ...]:
        """Return leak-free contiguous ``Dataset`` splits separated by ``gap`` buffer scenes."""
        if strategy != "temporal":
            raise ValueError(f"Unsupported split strategy {strategy!r}; expected 'temporal'.")
        index_groups = compute_leak_free_splits(len(self), ratios=ratios, gap=gap)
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
        transform: Callable[[dict[str, Any]], Any] | None = None,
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
        )


def open_dataset(
    source: str | Path | DeepVerseConfig,
    **kwargs: Any,
) -> Dataset:
    """Convenience entry point ``dv.open(...)`` for opening any DeepVerse scenario or export."""
    return Dataset.open(source, **kwargs)
