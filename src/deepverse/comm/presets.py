"""Verified communication hardware presets (e.g. DeepSense 6G 60 GHz 16x4 UPA) for DeepVerse."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from ..config.schema import (
    AntennaConfig,
    CommConfig,
    OFDMConfig,
    RFImpairmentsConfig,
    deep_merge_dict,
)
from ..physics.constants import (
    DEFAULT_ANTENNA_SPACING_LAMBDA,
    DEFAULT_CARRIER_FREQ_COMM_HZ,
    REFERENCE_TX_POWER_DBM,
)


def _preset_deepsense_60ghz_16x4() -> CommConfig:
    """DeepSense 6G / Sivers 60 GHz 16x4 UPA phased array with 4-element elevation combining.

    Collapses the 4 vertical elements per column into 16 horizontal RF ports matching real
    DeepSense 6G Scenario 31 / DT31 64-beam phased-array measurements. Note that this generic
    preset leaves ``rotation=None``; pass ``rotation=(0.0, 0.0, -48.0)`` for DT31 testbed yaw.
    """
    return CommConfig(
        enable=True,
        carrier_freq=DEFAULT_CARRIER_FREQ_COMM_HZ,
        num_paths=25,
        enable_doppler=True,
        generate_ofdm_channels=True,
        bs_antenna=AntennaConfig(
            shape=(16, 4),
            spacing=DEFAULT_ANTENNA_SPACING_LAMBDA,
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
            tx_power_dbm=REFERENCE_TX_POWER_DBM,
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


def get_comm_preset(
    name: str,
    *,
    rotation: tuple[float, float, float] | None = None,
    enable_noise: bool | None = None,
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
    if enable_noise is not None:
        data["impairments"]["enable_noise"] = bool(enable_noise)
    if bs_antenna:
        # Clear incompatible elevation_combining_weights if shape/positions_lambda changes N_z
        if "elevation_combining_weights" not in bs_antenna and isinstance(data.get("bs_antenna"), dict):
            existing_w = data["bs_antenna"].get("elevation_combining_weights")
            if existing_w is not None:
                if bs_antenna.get("positions_lambda") is not None:
                    data["bs_antenna"]["elevation_combining_weights"] = None
                elif "shape" in bs_antenna and int(bs_antenna["shape"][1]) != len(existing_w):
                    data["bs_antenna"]["elevation_combining_weights"] = None
        data["bs_antenna"] = deep_merge_dict(data["bs_antenna"], bs_antenna)
    if ue_antenna:
        data["ue_antenna"] = deep_merge_dict(data["ue_antenna"], ue_antenna)
    if ofdm:
        data["ofdm"] = deep_merge_dict(data["ofdm"], ofdm)
    if impairments:
        data["impairments"] = deep_merge_dict(data["impairments"], impairments)
    if overrides:
        data = deep_merge_dict(data, overrides)

    return CommConfig.model_validate(data)
