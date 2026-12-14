"""Exact SI physical constants and RF unit conversion helpers for DeepVerse."""

from __future__ import annotations

import numpy as np

# Exact SI constants (2019 SI redefinition)
SPEED_OF_LIGHT: float = 299_792_458.0  # m/s
BOLTZMANN_K: float = 1.380649e-23  # J/K
REFERENCE_TEMP_K: float = 290.0  # K (IEEE standard noise temperature T_0)

# Canonical RF, DSP, and I/O defaults (single source of truth across DeepVerse)
REFERENCE_TX_POWER_DBM: float = 30.0  # 1 W = 30 dBm reference transmit power
DEFAULT_NOISE_FIGURE_DB: float = 10.0  # dB
DEFAULT_DB_FLOOR: float = 1e-30  # Linear power floor for dB/dBm conversion
DEFAULT_MIN_PATH_POWER_DB_REL: float = -60.0  # Relative path pruning floor (dB)
DEFAULT_CARRIER_FREQ_COMM_HZ: float = 60e9  # 60 GHz default mmWave comm carrier
DEFAULT_CARRIER_FREQ_RADAR_HZ: float = 77e9  # 77 GHz default automotive radar carrier
DEFAULT_ANTENNA_SPACING_LAMBDA: float = 0.5  # Half-wavelength spacing
DEFAULT_ANGLE_FFT: int = 64  # Default zero-padded Angle FFT length
DEFAULT_SHARD_SIZE: int = 500  # Default scenes per HDF5/NPZ shard
CONFIG_EXTENSIONS: tuple[str, ...] = (".yaml", ".yml", ".json", ".m")


def db_to_linear(db: float | np.ndarray) -> float | np.ndarray:
    """Convert a power ratio from decibels (dB) to linear scale."""
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0) if isinstance(db, np.ndarray) else 10.0 ** (db / 10.0)


def linear_to_db(val: float | np.ndarray, floor: float = DEFAULT_DB_FLOOR) -> float | np.ndarray:
    """Convert a non-negative linear power ratio to decibels (dB)."""
    if isinstance(val, np.ndarray):
        return 10.0 * np.log10(np.maximum(val, floor))
    return float(10.0 * np.log10(max(val, floor)))


def dbm_to_watts(dbm: float | np.ndarray) -> float | np.ndarray:
    """Convert power from dBm to linear Watts."""
    if isinstance(dbm, np.ndarray):
        return 10.0 ** ((np.asarray(dbm, dtype=np.float64) - REFERENCE_TX_POWER_DBM) / 10.0)
    return 10.0 ** ((dbm - REFERENCE_TX_POWER_DBM) / 10.0)


def watts_to_dbm(watts: float | np.ndarray, floor: float = DEFAULT_DB_FLOOR) -> float | np.ndarray:
    """Convert power from linear Watts to dBm."""
    if isinstance(watts, np.ndarray):
        return 10.0 * np.log10(np.maximum(watts, floor)) + REFERENCE_TX_POWER_DBM
    return float(10.0 * np.log10(max(watts, floor)) + REFERENCE_TX_POWER_DBM)


def thermal_noise_power_w(
    bandwidth_hz: float,
    noise_figure_db: float = 0.0,
    temperature_k: float = REFERENCE_TEMP_K,
) -> float:
    """Compute receiver thermal noise power sigma_n^2 = k_B * T_0 * B * F (Watts)."""
    if bandwidth_hz <= 0:
        raise ValueError(f"bandwidth_hz must be > 0, got {bandwidth_hz}.")
    if temperature_k <= 0:
        raise ValueError(f"temperature_k must be > 0, got {temperature_k}.")
    noise_factor = float(db_to_linear(noise_figure_db))
    return BOLTZMANN_K * temperature_k * bandwidth_hz * noise_factor
