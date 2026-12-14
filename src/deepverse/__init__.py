"""DeepVerse 6G (1.0 Beta) — Multi-modal digital twin dataset & wireless/radar physics framework."""

from . import comm, config, io, physics, radar
from .comm import Codebook, DFTCodebook, MeasuredPatternCodebook, OFDMChannel
from .config import DeepVerseConfig, load_config, save_config
from .io import MatPathReader, ScenarioCatalog, ShardedPathStore, open_path_store, pack_scenario
from .physics import Antenna, Paths
from .radar import FMCWWaveform, RadarChannel

__version__ = "1.0.0b0"

__all__ = [
    "__version__",
    "Antenna",
    "Codebook",
    "DFTCodebook",
    "DeepVerseConfig",
    "FMCWWaveform",
    "MatPathReader",
    "MeasuredPatternCodebook",
    "OFDMChannel",
    "Paths",
    "RadarChannel",
    "ScenarioCatalog",
    "ShardedPathStore",
    "comm",
    "config",
    "io",
    "load_config",
    "open_path_store",
    "pack_scenario",
    "physics",
    "radar",
    "save_config",
]
