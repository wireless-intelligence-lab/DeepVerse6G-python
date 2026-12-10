"""DeepVerse 6G (v2) — Multi-modal digital twin dataset & wireless/radar physics framework."""

from . import comm, config, physics, radar
from .comm import Codebook, DFTCodebook, MeasuredPatternCodebook, OFDMChannel
from .config import DeepVerseConfig, load_config, save_config
from .physics import Antenna, Paths
from .radar import FMCWWaveform, RadarChannel

__version__ = "2.0.0a0"

__all__ = [
    "__version__",
    "Antenna",
    "Codebook",
    "DFTCodebook",
    "DeepVerseConfig",
    "FMCWWaveform",
    "MeasuredPatternCodebook",
    "OFDMChannel",
    "Paths",
    "RadarChannel",
    "comm",
    "config",
    "load_config",
    "physics",
    "radar",
    "save_config",
]
