"""Configuration loaders and savers for YAML, JSON, and legacy DeepVerse 0.x MATLAB (.m) files."""

from __future__ import annotations

import ast
import copy
import json
import re
import warnings
from pathlib import Path
from typing import Any

import yaml

from ..io._shard_utils import atomic_write_text
from ..physics.constants import CONFIG_EXTENSIONS
from .schema import (
    AntennaConfig,
    CommConfig,
    DeepVerseConfig,
    FMCWConfig,
    OFDMConfig,
    RadarConfig,
    RFImpairmentsConfig,
    SensorConfig,
)

_MATLAB_ASSIGN_RE = re.compile(r"^dv\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*=\s*(.*?)\s*;?\s*$")
_MATLAB_RANGE_RE = re.compile(
    r"^\[?\s*(-?\d+)\s*:\s*(-?\d+)(?:\s*:\s*(-?\d+))?\s*\]?$"
)


def _strip_matlab_comment(line: str) -> str:
    """Strip a MATLAB ``%`` comment outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "%" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_matlab_value(raw_expr: str) -> Any:
    """Safely parse a MATLAB config RHS expression without ``eval()``."""
    expr = raw_expr.strip()
    if expr == "" or expr == "[]":
        return None

    # MATLAB range syntax: [start:end] or [start:step:end]
    range_match = _MATLAB_RANGE_RE.match(expr)
    if range_match:
        start = int(range_match.group(1))
        if range_match.group(3) is not None:
            step = int(range_match.group(2))
            end = int(range_match.group(3))
        else:
            step = 1
            end = int(range_match.group(2))
        if step == 0:
            raise ValueError(f"MATLAB range step cannot be zero: {expr!r}")
        stop = end + 1 if step > 0 else end - 1
        return list(range(start, stop, step))

    # Handle Python-style raw string prefixes sometimes written in legacy 0.x config.m
    if len(expr) >= 3 and expr[0] in ("r", "R") and expr[1] in ("'", '"') and expr[-1] == expr[1]:
        return expr[2:-1]

    # Handle plain MATLAB single- or double-quoted strings (backslashes are literal in MATLAB, e.g. Windows paths)
    if len(expr) >= 2 and expr[0] in ("'", '"') and expr[-1] == expr[0]:
        q = expr[0]
        inner = expr[1:-1]
        # Only treat as a single string literal if no unescaped matching quote appears inside
        if q == "'" and "'" not in inner.replace("''", ""):
            return inner.replace("''", "'")
        if q == '"' and '"' not in inner.replace('""', ""):
            return inner.replace('""', '"')

    # Map MATLAB booleans to Python literals (outside quotes)
    if expr == "true":
        return True
    if expr == "false":
        return False

    # Handle flat MATLAB array literals: [16 4], [0 0 -90], [true false], [true, false]
    if expr.startswith("[") and expr.endswith("]") and "[" not in expr[1:-1] and "]" not in expr[1:-1]:
        inner = expr[1:-1].strip()
        if not inner:
            return None
        # Tokenize on commas and/or whitespace outside quotes
        tokens = [t for t in re.split(r"[\s,]+", inner) if t]
        parsed_items: list[Any] = []
        ok = True
        for tok in tokens:
            if tok == "true":
                parsed_items.append(True)
            elif tok == "false":
                parsed_items.append(False)
            else:
                try:
                    parsed_items.append(ast.literal_eval(tok))
                except (SyntaxError, ValueError):
                    ok = False
                    break
        if ok:
            return parsed_items

    # Normalize standalone MATLAB booleans only outside quoted string literals
    def _replace_bools_outside_quotes(text: str) -> str:
        parts: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ("'", '"'):
                j = i + 1
                while j < n:
                    if text[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if text[j] == ch:
                        j += 1
                        break
                    j += 1
                parts.append(text[i:j])
                i = j
            else:
                j = i
                while j < n and text[j] not in ("'", '"'):
                    j += 1
                seg = re.sub(r"\btrue\b", "True", text[i:j])
                seg = re.sub(r"\bfalse\b", "False", seg)
                parts.append(seg)
                i = j
        return "".join(parts)

    norm_expr = _replace_bools_outside_quotes(expr)
    try:
        return ast.literal_eval(norm_expr)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Could not safely parse MATLAB value expression: {expr!r}") from exc


def _assign_nested(target: dict[str, Any], keys: list[str], value: Any) -> None:
    cur = target
    for key in keys[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    cur[keys[-1]] = value


def parse_legacy_matlab_config(text: str) -> dict[str, Any]:
    """Parse a legacy DeepVerse 0.x ``config.m`` file into a nested dictionary."""
    params: dict[str, Any] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = _strip_matlab_comment(raw_line).strip()
        if not line:
            continue
        match = _MATLAB_ASSIGN_RE.match(line)
        if not match:
            continue
        dotted_key, raw_val = match.group(1), match.group(2)
        try:
            parsed = _parse_matlab_value(raw_val)
        except ValueError as exc:
            raise ValueError(f"Error parsing line {line_no} ({dotted_key}): {exc}") from exc
        _assign_nested(params, dotted_key.split("."), parsed)
    return params


def _normalize_antenna_dict(ant: Any) -> Any:
    if isinstance(ant, list):
        return [_normalize_antenna_dict(item) for item in ant]
    if not isinstance(ant, dict):
        return ant

    out = copy.deepcopy(ant)
    if "FoV" in out:
        fov_val = out.pop("FoV")
        out.setdefault("fov", fov_val)

    for nullable_key in ("fov", "rotation"):
        if nullable_key in out and out[nullable_key] == []:
            out[nullable_key] = None

    if "shape" in out and isinstance(out["shape"], list):
        out["shape"] = tuple(out["shape"])
    if "spacing" in out and isinstance(out["spacing"], list):
        if len(out["spacing"]) == 1:
            out["spacing"] = float(out["spacing"][0])
        else:
            out["spacing"] = tuple(out["spacing"])
    if "rotation" in out and isinstance(out["rotation"], list):
        out["rotation"] = tuple(out["rotation"])
    if "fov" in out and isinstance(out["fov"], list):
        out["fov"] = tuple(out["fov"])
    return out


def normalize_legacy_dict(
    raw: dict[str, Any],
    *,
    prune_unknown: bool = True,
) -> dict[str, Any]:
    """Normalize a legacy DeepVerse 0.x config dictionary into the DeepVerse 1.0 schema layout.

    Parameters
    ----------
    raw : dict[str, Any]
        Raw parsed config dictionary.
    prune_unknown : bool
        If True (used for legacy ``.m`` configs), unknown legacy keys are warned and stripped.
        If False (used for strict 1.0 ``.yaml``/``.json`` files), unknown keys are preserved
        so Pydantic's ``extra="forbid"`` catches typos loudly.
    """
    data = copy.deepcopy(raw)

    # Top-level sensor flags (0.x flat keys -> 1.0 sensors block)
    sensors = dict(data.pop("sensors", {}) or {})
    if "camera" in data:
        sensors.setdefault("camera", bool(data.pop("camera")))
    if "camera_id" in data:
        cam_ids = data.pop("camera_id")
        if isinstance(cam_ids, (int, str)) and not isinstance(cam_ids, bool):
            cam_ids = [cam_ids]
        sensors.setdefault("camera_ids", cam_ids)
    if "camera_ids" in sensors and isinstance(sensors["camera_ids"], (int, str)) and not isinstance(sensors["camera_ids"], bool):
        sensors["camera_ids"] = [sensors["camera_ids"]]
    if "lidar" in data:
        sensors.setdefault("lidar", bool(data.pop("lidar")))
    if "lidar_id" in data:
        lidar_ids = data.pop("lidar_id")
        if isinstance(lidar_ids, (int, str)) and not isinstance(lidar_ids, bool):
            lidar_ids = [lidar_ids]
        sensors.setdefault("lidar_ids", lidar_ids)
    if "lidar_ids" in sensors and isinstance(sensors["lidar_ids"], (int, str)) and not isinstance(sensors["lidar_ids"], bool):
        sensors["lidar_ids"] = [sensors["lidar_ids"]]
    if "position" in data:
        sensors.setdefault("position", bool(data.pop("position")))
    if sensors:
        data["sensors"] = sensors

    # Coerce basestations / scenes if scalar int (never bool)
    if "basestations" in data and isinstance(data["basestations"], int) and not isinstance(data["basestations"], bool):
        data["basestations"] = [data["basestations"]]
    if "scenes" in data and isinstance(data["scenes"], int) and not isinstance(data["scenes"], bool):
        data["scenes"] = [data["scenes"]]

    # Communication block
    if isinstance(data.get("comm"), dict):
        comm = data["comm"]
        if "OFDM" in comm:
            ofdm_legacy = comm.pop("OFDM")
            comm.setdefault("ofdm", ofdm_legacy)
        if "enable_Doppler" in comm:
            comm.setdefault("enable_doppler", bool(comm.pop("enable_Doppler")))
        if "enable_doppler" in comm:
            comm["enable_doppler"] = bool(comm["enable_doppler"])
        if "generate_OFDM_channels" in comm:
            comm.setdefault("generate_ofdm_channels", bool(comm.pop("generate_OFDM_channels")))

        rx_filter_legacy = comm.pop("activate_RX_filter", None)
        if rx_filter_legacy is not None and not isinstance(comm.get("ofdm"), dict):
            comm["ofdm"] = {}
        if isinstance(comm.get("ofdm"), dict):
            ofdm = comm["ofdm"]
            if "bandwidth" in ofdm and "bandwidth_hz" not in ofdm:
                # Legacy DeepVerse 0.x stores OFDM.bandwidth in GHz (consts.PARAMSET_OFDM_BW_MULT = 1e9)
                ofdm["bandwidth_hz"] = float(ofdm.pop("bandwidth")) * 1e9
            if "RX_filter" in ofdm and "rx_filter" not in ofdm:
                ofdm["rx_filter"] = bool(ofdm.pop("RX_filter"))
            if rx_filter_legacy is not None and "rx_filter" not in ofdm:
                ofdm["rx_filter"] = bool(rx_filter_legacy)
            if (
                "selected_subcarriers" in ofdm
                and isinstance(ofdm["selected_subcarriers"], int)
                and not isinstance(ofdm["selected_subcarriers"], bool)
            ):
                ofdm["selected_subcarriers"] = [ofdm["selected_subcarriers"]]

        for key in ("bs_antenna", "ue_antenna"):
            if key in comm:
                comm[key] = _normalize_antenna_dict(comm[key])

    # Radar block
    if isinstance(data.get("radar"), dict):
        radar = data["radar"]
        if "FMCW" in radar:
            fmcw_legacy = radar.pop("FMCW")
            radar.setdefault("fmcw", fmcw_legacy)
        if isinstance(radar.get("fmcw"), dict):
            fmcw = radar["fmcw"]
            if "Fs" in fmcw and "fs" not in fmcw:
                fmcw["fs"] = fmcw.pop("Fs")
            if "T_period" in fmcw and "t_period" not in fmcw:
                fmcw["t_period"] = fmcw.pop("T_period")
        for key in ("tx_antenna", "rx_antenna"):
            if key in radar:
                radar[key] = _normalize_antenna_dict(radar[key])

    if prune_unknown:
        def _prune_unknown(mapping: Any, model_cls: type, prefix: str = "") -> None:
            if isinstance(mapping, list):
                for idx, item in enumerate(mapping):
                    _prune_unknown(item, model_cls, prefix=f"{prefix}[{idx}]")
                return
            if not isinstance(mapping, dict):
                return
            allowed = set(model_cls.model_fields.keys())
            for k in list(mapping.keys()):
                if k not in allowed:
                    full = f"{prefix}.{k}" if prefix else k
                    warnings.warn(
                        f"Ignoring unknown legacy config key {full!r} (not part of DeepVerse 1.0 schema).",
                        UserWarning,
                        stacklevel=3,
                    )
                    mapping.pop(k)

        _prune_unknown(data, DeepVerseConfig)
        if isinstance(data.get("sensors"), dict):
            _prune_unknown(data["sensors"], SensorConfig, "sensors")
        if isinstance(data.get("comm"), dict):
            _prune_unknown(data["comm"], CommConfig, "comm")
            _prune_unknown(data["comm"].get("ofdm"), OFDMConfig, "comm.ofdm")
            _prune_unknown(data["comm"].get("impairments"), RFImpairmentsConfig, "comm.impairments")
            _prune_unknown(data["comm"].get("bs_antenna"), AntennaConfig, "comm.bs_antenna")
            _prune_unknown(data["comm"].get("ue_antenna"), AntennaConfig, "comm.ue_antenna")
        if isinstance(data.get("radar"), dict):
            _prune_unknown(data["radar"], RadarConfig, "radar")
            _prune_unknown(data["radar"].get("fmcw"), FMCWConfig, "radar.fmcw")
            _prune_unknown(data["radar"].get("impairments"), RFImpairmentsConfig, "radar.impairments")
            _prune_unknown(data["radar"].get("tx_antenna"), AntennaConfig, "radar.tx_antenna")
            _prune_unknown(data["radar"].get("rx_antenna"), AntennaConfig, "radar.rx_antenna")

    return data


def load_config(
    source: str | Path | dict[str, Any] | DeepVerseConfig,
    *,
    strict: bool | None = None,
) -> DeepVerseConfig:
    """Load and validate a DeepVerse configuration from YAML, JSON, legacy ``.m``, or dict.

    Parameters
    ----------
    strict : bool | None
        If True, unknown keys raise Pydantic ``ValidationError`` (default for 1.0 ``.yaml``/``.yml``/``.json``/dict).
        If False, unknown legacy keys are warned and pruned (default for legacy ``.m`` files).
    """
    if isinstance(source, DeepVerseConfig):
        return source.model_copy(deep=True)

    if isinstance(source, dict):
        prune = False if strict is None else (not strict)
        return DeepVerseConfig.model_validate(normalize_legacy_dict(source, prune_unknown=prune))

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")

    if suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(text) or {}
    elif suffix == ".json":
        raw = json.loads(text)
    elif suffix == ".m":
        raw = parse_legacy_matlab_config(text)
    else:
        raise ValueError(
            f"Unsupported config format {suffix!r}. Supported extensions: {', '.join(CONFIG_EXTENSIONS)}"
        )

    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level mapping in config file {path}, got {type(raw).__name__}.")

    is_legacy_m = suffix == ".m"
    prune = is_legacy_m if strict is None else (not strict)
    return DeepVerseConfig.model_validate(normalize_legacy_dict(raw, prune_unknown=prune))


def save_config(config: DeepVerseConfig, path: str | Path) -> Path:
    """Atomically serialize a DeepVerseConfig to YAML or JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    payload = config.model_dump(mode="json")

    if suffix in (".yaml", ".yml"):
        atomic_write_text(out_path, yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    elif suffix == ".json":
        atomic_write_text(out_path, json.dumps(payload, indent=2), encoding="utf-8")
    else:
        raise ValueError(
            f"Unsupported save format {suffix!r}. Supported extensions: .yaml, .yml, .json"
        )
    # Invalidate stale catalog.json if saving a config inside a scenario's param/ folder
    if out_path.parent.name == "param":
        stale_catalog = out_path.parent / "catalog.json"
        if stale_catalog.is_file():
            stale_catalog.unlink(missing_ok=True)
    return out_path
