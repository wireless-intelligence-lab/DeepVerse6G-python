"""DeepVerse 6G (1.0 Beta) — Multi-modal digital twin dataset & wireless/radar physics framework."""

from . import comm, config, datasets, io, physics, radar, sensors
from .comm import Codebook, DFTCodebook, MeasuredPatternCodebook, OFDMChannel
from .config import DeepVerseConfig, load_config, save_config
from .datasets import Dataset, ModalityView, SceneView, WindowedDataset, open_dataset as open
from .io import MatPathReader, ScenarioCatalog, ShardedPathStore, open_path_store, pack_scenario
from .physics import Antenna, Paths
from .radar import FMCWWaveform, RadarChannel, get_radar_preset, list_radar_presets

__version__ = "1.0.0b0"

__all__ = [
    "__version__",
    "Antenna",
    "Codebook",
    "DFTCodebook",
    "Dataset",
    "DeepVerseConfig",
    "FMCWWaveform",
    "MatPathReader",
    "MeasuredPatternCodebook",
    "ModalityView",
    "OFDMChannel",
    "Paths",
    "RadarChannel",
    "ScenarioCatalog",
    "SceneView",
    "ShardedPathStore",
    "WindowedDataset",
    "comm",
    "config",
    "datasets",
    "get_radar_preset",
    "io",
    "list_radar_presets",
    "load_config",
    "open",
    "open_path_store",
    "pack_scenario",
    "physics",
    "radar",
    "save_config",
    "sensors",
]
