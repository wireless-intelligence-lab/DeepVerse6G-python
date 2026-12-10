"""Typed configuration schemas and multi-format loaders for DeepVerse v2."""

from .loaders import (
    load_config,
    normalize_legacy_dict,
    parse_legacy_matlab_config,
    save_config,
)
from .schema import (
    AntennaConfig,
    CommConfig,
    DeepVerseConfig,
    FMCWConfig,
    OFDMConfig,
    RadarConfig,
    RadiationPatternType,
    RFImpairmentsConfig,
    SensorConfig,
    resolve_antenna_configs,
)

__all__ = [
    "AntennaConfig",
    "CommConfig",
    "DeepVerseConfig",
    "FMCWConfig",
    "OFDMConfig",
    "RadarConfig",
    "RadiationPatternType",
    "RFImpairmentsConfig",
    "SensorConfig",
    "load_config",
    "normalize_legacy_dict",
    "parse_legacy_matlab_config",
    "resolve_antenna_configs",
    "save_config",
]
