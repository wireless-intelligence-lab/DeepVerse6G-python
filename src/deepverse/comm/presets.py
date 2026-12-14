"""Verified communication hardware presets (e.g. DeepSense 6G 60 GHz 16x4 UPA) for DeepVerse."""

from __future__ import annotations

import copy
from typing import Any, Callable, Literal

from ..config.schema import AntennaConfig, CommConfig, OFDMConfig, RFImpairmentsConfig


def _preset_deepsense_60ghz_16x4() -> CommConfig:
    """DeepSense 6G / Terragraph 60 GHz 16x4 UPA phased array with 4-element elevation combining.

    Collapses the 4 vertical elements into 16 azimuth RF ports matching real DeepSense 6G
    Scenario 31 / DT31 64-beam phased-array measurements.
    """
    return CommConfig(
        enable=True,
        carrier_freq=60e9,
        num_paths=25,
        enable_doppler=True,
        generate_ofdm_channels=True,
        bs_antenna=AntennaConfig(
            shape=(16, 4),
            spacing=0.5,
            fov=(180.0, 180.0),
            phase_sign=1,
            radiation_pattern="cosine_q",
            cosine_q=1.5,
            elevation_combining_weights=[0.5, 0.5, 0.5, 0.5],
        ),
        ue_antenna=AntennaConfig(
            shape=(1, 1),
            radiation_pattern="isotropic",
        ),
        ofdm=OFDMConfig(
            bandwidth_hz=50e6,
            subcarriers=512,
            selected_subcarriers=None,
        ),
        impairments=RFImpairmentsConfig(
            enable_noise=False,
            tx_power_dbm=30.0,
        ),
    )


_COMM_PRESET_FACTORIES: dict[str, Callable[[], CommConfig]] = {
    "DEEPSENSE_60GHZ_16X4": _preset_deepsense_60ghz_16x4,
}

_COMM_PRESET_ALIASES: dict[str, str] = {
    "deepsense_60ghz_16x4": "DEEPSENSE_60GHZ_16X4",
    "deepsense_60ghz": "DEEPSENSE_60GHZ_16X4",
    "60ghz_16x4": "DEEPSENSE_60GHZ_16X4",
    "dt31_comm": "DEEPSENSE_60GHZ_16X4",
}


def list_comm_presets() -> list[str]:
    """Return canonical names of all built-in communication hardware presets."""
    return list(_COMM_PRESET_FACTORIES.keys())


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_comm_preset(
    name: str,
    *,
    rotation: tuple[float, float, float] | None = None,
    phase_sign: Literal[1, -1] | None = None,
    carrier_freq: float | None = None,
    bs_antenna: dict[str, Any] | None = None,
    ue_antenna: dict[str, Any] | None = None,
    ofdm: dict[str, Any] | None = None,
    impairments: dict[str, Any] | None = None,
    **overrides: Any,
) -> CommConfig:
    """Instantiate a validated ``CommConfig`` from a named hardware preset with optional overrides."""
    canonical = _COMM_PRESET_ALIASES.get(name.strip().lower())
    if canonical is None:
        raise ValueError(
            f"Unknown comm preset {name!r}. Available presets: {list_comm_presets()}."
        )

    data = _COMM_PRESET_FACTORIES[canonical]().model_dump()
    if carrier_freq is not None:
        data["carrier_freq"] = float(carrier_freq)
    if rotation is not None and isinstance(data.get("bs_antenna"), dict):
        data["bs_antenna"]["rotation"] = tuple(rotation)
    if phase_sign is not None and isinstance(data.get("bs_antenna"), dict):
        data["bs_antenna"]["phase_sign"] = phase_sign
    if bs_antenna:
        data["bs_antenna"] = _deep_merge(data["bs_antenna"], bs_antenna)
    if ue_antenna:
        data["ue_antenna"] = _deep_merge(data["ue_antenna"], ue_antenna)
    if ofdm:
        data["ofdm"] = _deep_merge(data["ofdm"], ofdm)
    if impairments:
        data["impairments"] = _deep_merge(data["impairments"], impairments)
    if overrides:
        data = _deep_merge(data, overrides)

    return CommConfig.model_validate(data)
