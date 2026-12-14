"""One-time scenario directory indexer and zero-config discovery for DeepVerse.

Replaces legacy 0.x per-scene ``glob`` + regex + ``pandas.DataFrame`` scanning (Bug #9)
with a single lightweight ``os.scandir`` pass and optional ``catalog.json`` cache.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import yaml
from natsort import natsorted

from ..config.schema import (
    CommConfig,
    DeepVerseConfig,
    RadarConfig,
    SensorConfig,
)
from ..physics.constants import CONFIG_EXTENSIONS
from ._shard_utils import atomic_write_json

_SCENE_DIR_RE = re.compile(r"^scene_(\d+)$")
_BS_BS_FILE_RE = re.compile(r"^BS(\d+)_BS\.mat$")
_BS_UE_FILE_RE = re.compile(r"^BS(\d+)_UE_(\d+)-(\d+)\.mat$")

CATALOG_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ScenarioParams:
    """Scenario-level wireless metadata parsed once from ``wireless/params.mat``."""

    carrier_freq: float  # Hz
    tx_power_dbm: float  # dBm
    num_bs: int
    user_grids: list[list[int]] = field(default_factory=list)
    doppler_available: bool = False
    dual_polar_available: bool = False

    @classmethod
    def from_mat(cls, path: str | Path) -> ScenarioParams:
        """Load scenario metadata from a DeepVerse ``params.mat`` file."""
        mat_path = Path(path)
        if not mat_path.is_file():
            raise FileNotFoundError(f"Scenario params file not found: {mat_path}")
        data = scipy.io.loadmat(mat_path)
        try:
            cf = float(np.asarray(data["carrier_freq"]).reshape(-1)[0])
            tx_pow = float(np.asarray(data["transmit_power"]).reshape(-1)[0])
            num_bs = int(np.asarray(data["num_BS"]).reshape(-1)[0])
            grids = np.asarray(data["user_grids"], dtype=int).tolist()
            doppler = bool(int(np.asarray(data["doppler_available"]).reshape(-1)[0]))
            polar = bool(int(np.asarray(data["dual_polar_available"]).reshape(-1)[0]))
        except KeyError as exc:
            raise KeyError(
                f"Missing required key {exc} in scenario params file {mat_path}."
            ) from exc

        return cls(
            carrier_freq=cf,
            tx_power_dbm=tx_pow,
            num_bs=num_bs,
            user_grids=grids,
            doppler_available=doppler,
            dual_polar_available=polar,
        )


@dataclass(frozen=True)
class UEFileSpan:
    """Maps a single ``BS{tx}_UE_{start}-{end}.mat`` file to its 0-based UE index range."""

    filename: str
    tx_bs_0based: int
    ue_start: int
    ue_end: int  # Filename upper bound; exact count validated from file on load


@dataclass(frozen=True)
class SensorEntry:
    """Discovered non-RF sensor entry from ``param/scenario.yaml``."""

    sensor_id: str
    modality: str
    directory: str  # Relative to scenario_root
    properties: dict[str, Any] = field(default_factory=dict)
    num_files: int = 0


@dataclass
class ScenarioCatalog:
    """Lightweight one-time index of a DeepVerse scenario folder.

    Scans the filesystem once with ``os.scandir`` (no ``glob``, no ``pandas``),
    eliminating per-scene directory listing overhead on 7,000+ scene scenarios.
    """

    scenario_root: Path
    scenario_name: str
    wireless_params: ScenarioParams | None
    scene_ids: list[int]
    bs_ids_1based: list[int]
    num_ue_estimate: int
    # Per-tx (0-based) BS-UE filename spans discovered from the scenario template
    ue_file_spans: dict[int, list[UEFileSpan]]
    # Relative paths to discovered sensors and mobility file
    cameras: list[SensorEntry] = field(default_factory=list)
    lidars: list[SensorEntry] = field(default_factory=list)
    mobility_file: str | None = None
    # Auto-discovered config file (param/config.yaml | .json | .m), if present
    detected_config_path: str | None = None

    @property
    def num_scenes(self) -> int:
        return len(self.scene_ids)

    @property
    def num_bs(self) -> int:
        if self.wireless_params is not None:
            return self.wireless_params.num_bs
        return len(self.bs_ids_1based)

    @property
    def wireless_dir(self) -> Path:
        return self.scenario_root / "wireless"

    def scene_dir(self, scene_id: int) -> Path:
        return self.wireless_dir / f"scene_{scene_id}"

    def bs_bs_mat_path(self, scene_id: int, tx_bs_0based: int) -> Path:
        return self.scene_dir(scene_id) / f"BS{tx_bs_0based + 1}_BS.mat"

    def bs_ue_mat_path(self, scene_id: int, tx_bs_0based: int, ue_idx: int) -> tuple[Path, int]:
        """Resolve ``(mat_path, ue_start)`` for a given ``(scene_id, tx_bs_0based, ue_idx)``."""
        if ue_idx < 0:
            raise IndexError(f"ue_idx must be >= 0, got {ue_idx}.")
        scene_path = self.scene_dir(scene_id)
        spans = self.ue_file_spans.get(tx_bs_0based, [])
        for i, span in enumerate(spans):
            # When adjacent chunked spans touch (e.g. 0-100 and 100-200), upper bound is exclusive
            next_start = spans[i + 1].ue_start if i + 1 < len(spans) else None
            in_span = (
                span.ue_start <= ue_idx < next_start
                if (next_start is not None and next_start <= span.ue_end)
                else (span.ue_start <= ue_idx <= span.ue_end)
            )
            if in_span:
                cand = scene_path / span.filename
                if cand.is_file():
                    return cand, span.ue_start
        # Dynamic CARLA scenes may have varying UE counts per scene -> scan this scene dir once
        if scene_path.is_dir():
            found: list[tuple[int, int, Path]] = []
            with os.scandir(scene_path) as it:
                for entry in it:
                    m = _BS_UE_FILE_RE.match(entry.name)
                    if m and int(m.group(1)) - 1 == tx_bs_0based:
                        found.append((int(m.group(2)), int(m.group(3)), Path(entry.path)))
            found.sort(key=lambda item: item[0])
            for i, (start, end, fpath) in enumerate(found):
                next_start = found[i + 1][0] if i + 1 < len(found) else None
                in_span = (
                    start <= ue_idx < next_start
                    if (next_start is not None and next_start <= end)
                    else (start <= ue_idx <= end)
                )
                if in_span:
                    return fpath, start
        raise FileNotFoundError(
            f"No BS{tx_bs_0based + 1}_UE_*.mat file covering ue_idx={ue_idx} "
            f"in scene_{scene_id} ({scene_path})."
        )

    @classmethod
    def discover(
        cls,
        scenario_root: str | Path,
        *,
        use_cache: bool = True,
        cache_filename: str = "catalog.json",
    ) -> ScenarioCatalog:
        """Index a DeepVerse scenario folder once (or load cached ``param/catalog.json``)."""
        root = Path(scenario_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Scenario directory not found: {root}")

        cache_path = root / "param" / cache_filename
        if use_cache and cache_path.is_file():
            try:
                return cls.from_json(cache_path, scenario_root=root)
            except Exception:
                # Stale or incompatible cache -> rebuild cleanly
                pass

        # 1. Auto-detect config file (prefer param/config.*, then root config.*)
        detected_cfg: str | None = None
        param_dir = root / "param"
        for base_dir in (param_dir, root):
            for ext in CONFIG_EXTENSIONS:
                cand_path = base_dir / f"config{ext}"
                if cand_path.is_file():
                    detected_cfg = str(cand_path.relative_to(root).as_posix())
                    break
            if detected_cfg is not None:
                break

        # 2. Scan wireless/params.mat and wireless/scene_* with fast os.scandir
        wireless_dir = root / "wireless"
        wireless_params: ScenarioParams | None = None
        scene_ids: list[int] = []
        bs_ids_set: set[int] = set()
        ue_spans: dict[int, list[UEFileSpan]] = {}
        num_ue_estimate = 0

        if wireless_dir.is_dir():
            params_mat = wireless_dir / "params.mat"
            if params_mat.is_file():
                wireless_params = ScenarioParams.from_mat(params_mat)

            with os.scandir(wireless_dir) as it:
                for entry in it:
                    if entry.is_dir():
                        m = _SCENE_DIR_RE.match(entry.name)
                        if m:
                            scene_ids.append(int(m.group(1)))
            scene_ids.sort()

            # Probe up to 5 evenly-spaced scenes (scene_0 in CARLA may have 0 spawned vehicles)
            if scene_ids:
                n_sc = len(scene_ids)
                probe_positions = sorted({0, n_sc // 4, n_sc // 2, (3 * n_sc) // 4, n_sc - 1})
                ue_template_scene: Path | None = None
                for pos in probe_positions:
                    sc_dir = wireless_dir / f"scene_{scene_ids[pos]}"
                    found_ue_here: dict[int, list[UEFileSpan]] = {}
                    with os.scandir(sc_dir) as it:
                        for entry in it:
                            if not entry.is_file():
                                continue
                            m_bs = _BS_BS_FILE_RE.match(entry.name)
                            if m_bs:
                                bs_ids_set.add(int(m_bs.group(1)))
                                continue
                            m_ue = _BS_UE_FILE_RE.match(entry.name)
                            if m_ue:
                                tx_1 = int(m_ue.group(1))
                                u_start = int(m_ue.group(2))
                                u_end = int(m_ue.group(3))
                                bs_ids_set.add(tx_1)
                                found_ue_here.setdefault(tx_1 - 1, []).append(
                                    UEFileSpan(
                                        filename=entry.name,
                                        tx_bs_0based=tx_1 - 1,
                                        ue_start=u_start,
                                        ue_end=u_end,
                                    )
                                )
                    if found_ue_here and not ue_spans:
                        ue_spans = found_ue_here
                        ue_template_scene = sc_dir
                    if bs_ids_set and ue_spans:
                        break

                for tx_k in ue_spans:
                    ue_spans[tx_k].sort(key=lambda s: s.ue_start)

                # Inspect exact UE count from first BS's UE files in the sampled scene
                if ue_spans and ue_template_scene is not None:
                    first_tx = min(ue_spans.keys())
                    total_ues = 0
                    for span in ue_spans[first_tx]:
                        try:
                            mat = scipy.io.loadmat(
                                ue_template_scene / span.filename, variable_names=["rx_locs"]
                            )
                            if "rx_locs" in mat:
                                total_ues += int(np.asarray(mat["rx_locs"]).shape[0])
                            else:
                                total_ues += max(0, span.ue_end - span.ue_start + 1)
                        except Exception:
                            total_ues += max(0, span.ue_end - span.ue_start + 1)
                    num_ue_estimate = total_ues

        if wireless_params is not None and not bs_ids_set:
            bs_ids_1based = list(range(1, wireless_params.num_bs + 1))
        else:
            bs_ids_1based = sorted(bs_ids_set)

        # 3. Parse param/scenario.yaml or root scenario.yaml for camera, LiDAR, and mobility metadata
        cameras: list[SensorEntry] = []
        lidars: list[SensorEntry] = []
        mobility_file: str | None = None

        scenario_yaml: Path | None = None
        for cand_yaml in (param_dir / "scenario.yaml", root / "scenario.yaml"):
            if cand_yaml.is_file():
                scenario_yaml = cand_yaml
                break

        def _resolve_case_insensitive(base: Path, rel_name: str) -> Path:
            direct = base / rel_name
            if direct.exists():
                return direct
            parts = Path(rel_name).parts
            cur = base
            for part in parts:
                nxt = cur / part
                if nxt.exists():
                    cur = nxt
                    continue
                if cur.is_dir():
                    with os.scandir(cur) as it:
                        match = next(
                            (e.path for e in it if e.name.lower() == part.lower()), None
                        )
                    if match is not None:
                        cur = Path(match)
                        continue
                return direct
            return cur

        def _safe_rel_posix(path_obj: Path, fallback: str) -> str:
            try:
                return path_obj.resolve().relative_to(root).as_posix()
            except ValueError:
                return fallback

        if scenario_yaml is not None:
            sc_meta = yaml.safe_load(scenario_yaml.read_text(encoding="utf-8")) or {}
            for mod in sc_meta.get("modalities", []):
                mod_name = str(mod.get("name", ""))
                mod_rel = str(mod.get("path", ""))
                mod_abs = _resolve_case_insensitive(root, mod_rel)
                if "object" in mod_name.lower():
                    if mod_abs.is_file():
                        mobility_file = _safe_rel_posix(mod_abs, str(mod_abs))
                    continue

                for sensor in mod.get("sensors", []):
                    sid = str(sensor.get("id", ""))
                    s_dir = _resolve_case_insensitive(mod_abs, sid)
                    n_files = 0
                    if s_dir.is_dir():
                        with os.scandir(s_dir) as it:
                            n_files = sum(1 for e in it if e.is_file())
                    rel_dir = (
                        _safe_rel_posix(s_dir, str(s_dir))
                        if s_dir.exists()
                        else (Path(mod_rel) / sid).as_posix()
                    )
                    entry = SensorEntry(
                        sensor_id=sid,
                        modality=mod_name,
                        directory=rel_dir,
                        properties=dict(sensor.get("properties", {}) or {}),
                        num_files=n_files,
                    )
                    if mod_name.lower() == "camera":
                        cameras.append(entry)
                    elif mod_name.lower() == "lidar":
                        lidars.append(entry)

        # Sensor-only scenarios without wireless/: infer 0-based scene_ids from sensor frame count
        if not scene_ids and (cameras or lidars):
            max_frames = max((e.num_files for e in (*cameras, *lidars)), default=0)
            if max_frames > 0:
                scene_ids = list(range(max_frames))

        return cls(
            scenario_root=root,
            scenario_name=root.name,
            wireless_params=wireless_params,
            scene_ids=scene_ids,
            bs_ids_1based=bs_ids_1based,
            num_ue_estimate=num_ue_estimate,
            ue_file_spans=ue_spans,
            cameras=cameras,
            lidars=lidars,
            mobility_file=mobility_file,
            detected_config_path=detected_cfg,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "scenario_name": self.scenario_name,
            "wireless_params": None if self.wireless_params is None else asdict(self.wireless_params),
            "scene_ids": self.scene_ids,
            "bs_ids_1based": self.bs_ids_1based,
            "num_ue_estimate": self.num_ue_estimate,
            "ue_file_spans": {
                str(k): [asdict(span) for span in v] for k, v in self.ue_file_spans.items()
            },
            "cameras": [asdict(c) for c in self.cameras],
            "lidars": [asdict(l) for l in self.lidars],
            "mobility_file": self.mobility_file,
            "detected_config_path": self.detected_config_path,
        }

    def save_json(self, path: str | Path | None = None) -> Path:
        """Atomically persist catalog index to JSON (defaults to ``<scenario_root>/param/catalog.json``)."""
        out = Path(path) if path is not None else (self.scenario_root / "param" / "catalog.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, self.to_dict())
        return out

    @classmethod
    def from_json(cls, path: str | Path, *, scenario_root: str | Path | None = None) -> ScenarioCatalog:
        """Load a previously saved ``catalog.json`` index."""
        json_path = Path(path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != CATALOG_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible catalog schema version {payload.get('schema_version')!r}."
            )
        root = (
            Path(scenario_root).resolve()
            if scenario_root is not None
            else json_path.parent.parent.resolve()
        )
        wp_raw = payload.get("wireless_params")
        wp = None if wp_raw is None else ScenarioParams(**wp_raw)
        ue_spans = {
            int(k): [UEFileSpan(**item) for item in v]
            for k, v in (payload.get("ue_file_spans") or {}).items()
        }
        return cls(
            scenario_root=root,
            scenario_name=payload["scenario_name"],
            wireless_params=wp,
            scene_ids=list(payload["scene_ids"]),
            bs_ids_1based=list(payload["bs_ids_1based"]),
            num_ue_estimate=int(payload["num_ue_estimate"]),
            ue_file_spans=ue_spans,
            cameras=[SensorEntry(**c) for c in payload.get("cameras", [])],
            lidars=[SensorEntry(**l) for l in payload.get("lidars", [])],
            mobility_file=payload.get("mobility_file"),
            detected_config_path=payload.get("detected_config_path"),
        )

    def list_sensor_files(self, entry: SensorEntry) -> list[Path]:
        """Return naturally sorted file paths for a discovered camera/LiDAR sensor."""
        s_dir = self.scenario_root / entry.directory
        if not s_dir.is_dir():
            return []
        with os.scandir(s_dir) as it:
            files = [Path(e.path) for e in it if e.is_file()]
        return list(natsorted(files, key=lambda p: p.name))


def build_default_config(catalog: ScenarioCatalog) -> DeepVerseConfig:
    """Build a valid zero-config ``DeepVerseConfig`` from auto-discovered scenario metadata.

    Allows ``dv.open("scenarios/DT31")`` to work out of the box when no ``config.yaml``
    or ``config.m`` exists yet in the scenario folder.
    """
    has_wireless = catalog.wireless_params is not None and catalog.num_scenes > 0
    bs_ids = catalog.bs_ids_1based if catalog.bs_ids_1based else [1]
    return DeepVerseConfig(
        dataset_folder=str(catalog.scenario_root.parent),
        scenario=catalog.scenario_name,
        basestations=bs_ids,
        scenes=None,
        comm=CommConfig(
            enable=has_wireless and catalog.num_ue_estimate > 0,
            enable_doppler=bool(catalog.wireless_params.doppler_available)
            if catalog.wireless_params
            else False,
        ),
        radar=RadarConfig(
            enable=has_wireless,
        ),
        sensors=SensorConfig(
            camera=len(catalog.cameras) > 0,
            camera_ids=list(range(1, len(catalog.cameras) + 1)) if catalog.cameras else None,
            lidar=len(catalog.lidars) > 0,
            position=catalog.mobility_file is not None,
        ),
    )
