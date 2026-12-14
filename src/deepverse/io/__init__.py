"""Fast scenario indexing, per-scene ``.mat`` loading, and sharded storage for DeepVerse."""

from .catalog import (
    ScenarioCatalog,
    ScenarioParams,
    SensorEntry,
    UEFileSpan,
    build_default_config,
)
from .mat_loader import (
    DEFAULT_POWER_NORMALIZATION_DB,
    LinkData,
    LinkType,
    MatPathReader,
    raydata_matrix_to_paths,
)
from .store import (
    PathStore,
    ShardFormat,
    ShardedPathStore,
    open_path_store,
    pack_scenario,
)

__all__ = [
    "DEFAULT_POWER_NORMALIZATION_DB",
    "LinkData",
    "LinkType",
    "MatPathReader",
    "PathStore",
    "ScenarioCatalog",
    "ScenarioParams",
    "SensorEntry",
    "ShardFormat",
    "ShardedPathStore",
    "UEFileSpan",
    "build_default_config",
    "open_path_store",
    "pack_scenario",
    "raydata_matrix_to_paths",
]
