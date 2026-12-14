"""Verified hardware radar presets (TI AWR2243, TI AWR1843) for DeepVerse.

Gives everyday users one-line access to hardware-accurate 77 GHz FMCW radar
configurations (element positions, chirp timing, idle time ``T_period``,
active Tx masks, noise figure, and analog IF high-pass filtering) without
hand-entering low-level RF parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from ..config.schema import (
    AntennaConfig,
    FMCWConfig,
    RadarConfig,
    RFImpairmentsConfig,
    deep_merge_dict,
)
from ..physics.constants import (
    DEFAULT_CARRIER_FREQ_RADAR_HZ,
    DEFAULT_MIN_PATH_POWER_DB_REL,
)

# TI AWR2243BOOST / AWR1843BOOST physical 3-Tx x 4-Rx PCB antenna coordinates (wavelengths):
# - 4 Rx elements along y spaced by 0.5*lambda
# - 3 Tx elements: Tx0=(0, 0, 0), Tx1=(0, 1.0, 0.5) [elevated lambda/2], Tx2=(0, 2.0, 0)
_TI_3TX_POSITIONS_LAMBDA: list[tuple[float, float, float]] = [
    (0.0, 0.0, 0.0),
    (0.0, 1.0, 0.5),
    (0.0, 2.0, 0.0),
]

_TI_4RX_POSITIONS_LAMBDA: list[tuple[float, float, float]] = [
    (0.0, 0.0, 0.0),
    (0.0, 0.5, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 1.5, 0.0),
]

_TI_DEFAULT_NUM_PATHS: int = 5000
_TI_DEFAULT_TX_POWER_DBM: float = 12.0
_TI_DEFAULT_IF_HPF_HZ: float = 175e3
_UNSET: Any = object()


def _make_ti_antennas(
    rotation: tuple[float, float, float] | None = None,
) -> tuple[AntennaConfig, AntennaConfig]:
    """Build standard TI AWR2243/AWR1843 3-Tx / 4-Rx PCB antenna configs."""
    common: dict[str, Any] = {
        "rotation": rotation,
        "fov": (180.0, 180.0),
        "phase_sign": -1,
        "radiation_pattern": "cosine_q",
        "cosine_q": 1.5,
    }
    return (
        AntennaConfig(positions_lambda=list(_TI_3TX_POSITIONS_LAMBDA), **common),
        AntennaConfig(positions_lambda=list(_TI_4RX_POSITIONS_LAMBDA), **common),
    )


def _preset_ti_awr2243_simo() -> RadarConfig:
    """TI AWR2243 77 GHz FMCW radar in 1x4 SIMO mode."""
    tx_ant, rx_ant = _make_ti_antennas()
    return RadarConfig(
        enable=True,
        carrier_freq=DEFAULT_CARRIER_FREQ_RADAR_HZ,
        num_paths=_TI_DEFAULT_NUM_PATHS,
        min_path_power_db_rel=DEFAULT_MIN_PATH_POWER_DB_REL,
        tx_antenna=tx_ant,
        rx_antenna=rx_ant,
        fmcw=FMCWConfig(
            chirp_slope=15e12,
            fs=5e6,
            n_samples_per_chirp=256,
            n_chirps=250,
            t_period=60e-6,  # 51.2 us active ADC window + 8.8 us idle/flyback
            adc_start_time=0.0,
            tdm_mimo=False,
            active_tx_mask=[True, False, False],  # 1 active Tx -> 1x4 SIMO
        ),
        impairments=RFImpairmentsConfig(
            enable_noise=True,
            noise_figure_db=12.0,
            tx_power_dbm=_TI_DEFAULT_TX_POWER_DBM,
            if_hpf_cutoff_hz=_TI_DEFAULT_IF_HPF_HZ,
            if_hpf_order=2,
        ),
    )


def _preset_ti_awr2243_mimo_3x4() -> RadarConfig:
    """TI AWR2243 77 GHz FMCW radar in full 3x4 TDM-MIMO mode (12 virtual channels)."""
    tx_ant, rx_ant = _make_ti_antennas()
    return RadarConfig(
        enable=True,
        carrier_freq=DEFAULT_CARRIER_FREQ_RADAR_HZ,
        num_paths=_TI_DEFAULT_NUM_PATHS,
        min_path_power_db_rel=DEFAULT_MIN_PATH_POWER_DB_REL,
        tx_antenna=tx_ant,
        rx_antenna=rx_ant,
        fmcw=FMCWConfig(
            chirp_slope=30e12,
            fs=10e6,
            n_samples_per_chirp=256,
            n_chirps=128,
            t_period=40e-6,  # 25.6 us active ADC window + 14.4 us idle/flyback
            adc_start_time=0.0,
            tdm_mimo=True,
            active_tx_mask=[True, True, True],
        ),
        impairments=RFImpairmentsConfig(
            enable_noise=True,
            noise_figure_db=12.0,
            tx_power_dbm=_TI_DEFAULT_TX_POWER_DBM,
            if_hpf_cutoff_hz=_TI_DEFAULT_IF_HPF_HZ,
            if_hpf_order=2,
        ),
    )


def _preset_ti_awr2243_deepsense_s31() -> RadarConfig:
    """Hardware-calibrated TI AWR2243 77 GHz 1x4 SIMO preset for DeepVerse DT31 <-> DeepSense 6G Scenario 31.

    Calibrated directly against real DeepSense 6G Scenario 31 TI AWR2243 measurements:
    - S = 8.014 THz/s, Fs = 6.2 MHz, 256 samples x 250 chirps, t_period = 46.29 us (41.29 us + 5 us idle)
    - Independent radar mounting yaw = -57.2 deg, phase_sign = -1 (0-bin azimuth bias, |R| = 0.962)
    - Physical RF budget: 12 dBm Tx, 12 dB NF, 10 dBi two-way PCB patch gain, 175 kHz IF HPF
    """
    tx_ant, rx_ant = _make_ti_antennas(rotation=(0.0, 0.0, -57.2))
    return RadarConfig(
        enable=True,
        carrier_freq=DEFAULT_CARRIER_FREQ_RADAR_HZ,
        num_paths=_TI_DEFAULT_NUM_PATHS,
        min_path_power_db_rel=DEFAULT_MIN_PATH_POWER_DB_REL,
        tx_antenna=tx_ant,
        rx_antenna=rx_ant,
        fmcw=FMCWConfig(
            chirp_slope=8.014e12,
            fs=6.2e6,
            n_samples_per_chirp=256,
            n_chirps=250,
            t_period=46.29e-6,  # 41.29 us active ADC window + 5.0 us idle/flyback
            adc_start_time=0.0,
            tdm_mimo=False,
            active_tx_mask=[True, False, False],  # 1 active Tx -> 1x4 SIMO
        ),
        impairments=RFImpairmentsConfig(
            enable_noise=True,
            noise_figure_db=12.0,
            tx_power_dbm=_TI_DEFAULT_TX_POWER_DBM,
            antenna_gain_dbi=10.0,
            if_hpf_cutoff_hz=_TI_DEFAULT_IF_HPF_HZ,
            if_hpf_order=2,
        ),
    )


def _preset_ti_awr1843() -> RadarConfig:
    """TI AWR1843 77 GHz medium-range automotive FMCW radar (3x4 TDM-MIMO, 15 dB NF)."""
    tx_ant, rx_ant = _make_ti_antennas()
    return RadarConfig(
        enable=True,
        carrier_freq=DEFAULT_CARRIER_FREQ_RADAR_HZ,
        num_paths=_TI_DEFAULT_NUM_PATHS,
        min_path_power_db_rel=DEFAULT_MIN_PATH_POWER_DB_REL,
        tx_antenna=tx_ant,
        rx_antenna=rx_ant,
        fmcw=FMCWConfig(
            chirp_slope=29.982e12,
            fs=10e6,
            n_samples_per_chirp=256,
            n_chirps=128,
            t_period=60e-6,
            adc_start_time=6e-6,
            tdm_mimo=True,
            active_tx_mask=[True, True, True],
        ),
        impairments=RFImpairmentsConfig(
            enable_noise=True,
            noise_figure_db=15.0,
            tx_power_dbm=_TI_DEFAULT_TX_POWER_DBM,
            if_hpf_cutoff_hz=_TI_DEFAULT_IF_HPF_HZ,
            if_hpf_order=2,
        ),
    )


_PRESET_FACTORIES: dict[str, Callable[[], RadarConfig]] = {
    "TI_AWR2243_SIMO": _preset_ti_awr2243_simo,
    "TI_AWR2243_DEEPSENSE_S31": _preset_ti_awr2243_deepsense_s31,
    "TI_AWR2243_MIMO_3x4": _preset_ti_awr2243_mimo_3x4,
    "TI_AWR1843": _preset_ti_awr1843,
}

# Case-insensitive lookup map (also supports convenient aliases like "ti_awr2243")
_PRESET_ALIASES: dict[str, str] = {
    "ti_awr2243": "TI_AWR2243_SIMO",
    "ti_awr2243_simo": "TI_AWR2243_SIMO",
    "ti_awr2243_1x4": "TI_AWR2243_SIMO",
    "ti_awr2243_deepsense_s31": "TI_AWR2243_DEEPSENSE_S31",
    "deepsense_s31": "TI_AWR2243_DEEPSENSE_S31",
    "dt31": "TI_AWR2243_DEEPSENSE_S31",
    "dt31_radar": "TI_AWR2243_DEEPSENSE_S31",
    "ti_awr2243_mimo": "TI_AWR2243_MIMO_3x4",
    "ti_awr2243_mimo_3x4": "TI_AWR2243_MIMO_3x4",
    "ti_awr2243_3x4": "TI_AWR2243_MIMO_3x4",
    "ti_awr1843": "TI_AWR1843",
    "awr2243": "TI_AWR2243_SIMO",
    "awr1843": "TI_AWR1843",
}


def list_radar_presets() -> list[str]:
    """Return canonical names of all built-in radar hardware presets."""
    return list(_PRESET_FACTORIES.keys())


def get_radar_preset(
    name: str,
    *,
    rotation: tuple[float, float, float] | None = None,
    enable_noise: bool | None = None,
    phase_sign: Literal[1, -1] | None = None,
    carrier_freq: float | None = None,
    num_paths: int | None = _UNSET,
    min_path_power_db_rel: float | None = _UNSET,
    fmcw: dict[str, Any] | None = None,
    impairments: dict[str, Any] | None = None,
    tx_antenna: dict[str, Any] | None = None,
    rx_antenna: dict[str, Any] | None = None,
    **overrides: Any,
) -> RadarConfig:
    """Instantiate a validated ``RadarConfig`` from a named hardware preset with optional overrides.

    Parameters
    ----------
    name : str
        Preset name (case-insensitive), e.g. ``"TI_AWR2243_SIMO"``,
        ``"TI_AWR2243_DEEPSENSE_S31"``, ``"TI_AWR2243_MIMO_3x4"``, or ``"TI_AWR1843"``.
        Call :func:`list_radar_presets` to view all presets.
    rotation : tuple[float, float, float] | None
        Convenience override applying ``(gamma, beta, alpha)`` degrees to both Tx and Rx antennas.
    enable_noise : bool | None
        Convenience toggle for thermal AWGN on/off without touching other impairment settings.
    phase_sign : {1, -1} | None
        Convenience override for steering phase sign on both Tx and Rx antennas.
    carrier_freq : float | None
        Optional carrier frequency override in Hz.
    num_paths : int | None
        Maximum multipath components to retain (pass ``None`` explicitly to keep all paths).
    min_path_power_db_rel : float | None
        Relative power pruning floor in dB (pass ``None`` explicitly to disable pruning).
    fmcw, impairments, tx_antenna, rx_antenna : dict | None
        Optional partial dict overrides deep-merged into the corresponding preset sub-configs.
    **overrides : Any
        Additional top-level ``RadarConfig`` field overrides (e.g., ``enable=False``).
    """
    key = name.strip().lower()
    canonical = _PRESET_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown radar preset {name!r}. Available presets: {list_radar_presets()}."
        )

    data = _PRESET_FACTORIES[canonical]().model_dump()

    if carrier_freq is not None:
        data["carrier_freq"] = float(carrier_freq)
    if num_paths is not _UNSET:
        data["num_paths"] = None if num_paths is None else int(num_paths)
    if min_path_power_db_rel is not _UNSET:
        data["min_path_power_db_rel"] = (
            None if min_path_power_db_rel is None else float(min_path_power_db_rel)
        )
    if rotation is not None:
        data["tx_antenna"]["rotation"] = tuple(rotation)
        data["rx_antenna"]["rotation"] = tuple(rotation)
    if phase_sign is not None:
        data["tx_antenna"]["phase_sign"] = phase_sign
        data["rx_antenna"]["phase_sign"] = phase_sign
    if enable_noise is not None:
        data["impairments"]["enable_noise"] = bool(enable_noise)

    if fmcw:
        data["fmcw"] = deep_merge_dict(data["fmcw"], fmcw)
    if impairments:
        data["impairments"] = deep_merge_dict(data["impairments"], impairments)
    if tx_antenna:
        if "shape" in tx_antenna and "positions_lambda" not in tx_antenna:
            data["tx_antenna"]["positions_lambda"] = None
        data["tx_antenna"] = deep_merge_dict(data["tx_antenna"], tx_antenna)
    if rx_antenna:
        if "shape" in rx_antenna and "positions_lambda" not in rx_antenna:
            data["rx_antenna"]["positions_lambda"] = None
        data["rx_antenna"] = deep_merge_dict(data["rx_antenna"], rx_antenna)
    if overrides:
        data = deep_merge_dict(data, overrides)

    return RadarConfig.model_validate(data)
