"""Pydantic v2 configuration schemas for DeepVerse 1.0.

All physical quantities use explicit SI units unless suffixed otherwise
(e.g., ``_db``, ``_dbm``, ``_dbi``, ``_deg``, ``_lambda``).
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..physics.constants import (
    DEFAULT_ANTENNA_SPACING_LAMBDA,
    DEFAULT_NOISE_FIGURE_DB,
    REFERENCE_TEMP_K,
    REFERENCE_TX_POWER_DBM,
)

RadiationPatternType = Literal[
    "isotropic",
    "halfwave-dipole",
    "cosine_q",
    "3gpp_38901",
    "custom",
]


class AntennaConfig(BaseModel):
    """Configuration for a transmitting or receiving antenna array."""

    model_config = ConfigDict(extra="forbid")

    shape: tuple[int, int] = Field(
        default=(1, 1),
        description="Array dimensions (N_y, N_z) = (horizontal, vertical) elements.",
    )
    spacing: float | tuple[float, float] = Field(
        default=DEFAULT_ANTENNA_SPACING_LAMBDA,
        description="Element spacing in wavelengths (scalar or (dy, dz)).",
    )
    positions_lambda: list[tuple[float, float, float]] | None = Field(
        default=None,
        description=(
            "Optional explicit 3D element coordinates (N_elem, 3) in wavelengths. "
            "When provided, overrides the regular grid implied by shape and spacing."
        ),
    )
    rotation: tuple[float, float, float] | None = Field(
        default=None,
        description=(
            "Array orientation Euler angles (gamma, beta, alpha) in degrees "
            "(roll about x, pitch/downtilt about y, yaw/bearing about z)."
        ),
    )
    fov: tuple[float, float] | None = Field(
        default=None,
        description="Field of View (fov_azimuth_deg, fov_elevation_deg) in degrees.",
    )
    phase_sign: Literal[1, -1] = Field(
        default=1,
        description=(
            "Steering-vector phase sign convention: exp(phase_sign * 1j * 2*pi * r_lambda . u). "
            "Use -1 to match inverted Rx element ordering or conjugated mixer conventions."
        ),
    )
    radiation_pattern: RadiationPatternType = Field(
        default="isotropic",
        description="Element radiation pattern model.",
    )
    cosine_q: float = Field(
        default=1.0,
        ge=0.0,
        description="Exponent q for cosine^q power radiation pattern (when radiation_pattern='cosine_q').",
    )
    elevation_combining_weights: list[float] | list[tuple[float, float]] | None = Field(
        default=None,
        description=(
            "Optional fixed elevation sub-array combining weights along the vertical (z) axis "
            "(length N_z). Real floats or (real, imag) tuples; collapses an (N_y, N_z) UPA into N_y ports."
        ),
    )

    @field_validator("shape")
    @classmethod
    def _validate_shape(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] < 1 or v[1] < 1:
            raise ValueError(f"Antenna shape elements must be >= 1, got {v}.")
        return v

    @field_validator("spacing")
    @classmethod
    def _validate_spacing(cls, v: float | tuple[float, float]) -> float | tuple[float, float]:
        if isinstance(v, tuple):
            if v[0] <= 0 or v[1] <= 0:
                raise ValueError(f"Antenna spacing values must be > 0, got {v}.")
        elif v <= 0:
            raise ValueError(f"Antenna spacing must be > 0, got {v}.")
        return v

    @field_validator("fov")
    @classmethod
    def _validate_fov(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is None:
            return None
        az, el = v
        if not (0 < az <= 360 and 0 < el <= 360):
            raise ValueError(f"FoV angles must lie in (0, 360], got {v}.")
        return v

    @model_validator(mode="after")
    def _validate_combining_and_positions(self) -> AntennaConfig:
        if self.positions_lambda is not None and len(self.positions_lambda) == 0:
            raise ValueError("positions_lambda must be non-empty when provided.")
        if self.elevation_combining_weights is not None:
            if self.positions_lambda is not None:
                raise ValueError(
                    "elevation_combining_weights cannot be combined with arbitrary positions_lambda."
                )
            if len(self.elevation_combining_weights) != self.shape[1]:
                raise ValueError(
                    f"elevation_combining_weights length ({len(self.elevation_combining_weights)}) "
                    f"must match vertical shape N_z ({self.shape[1]})."
                )
        return self

    @property
    def spacing_yz(self) -> tuple[float, float]:
        """Return (dy, dz) element spacing in wavelengths."""
        if isinstance(self.spacing, tuple):
            return self.spacing
        return (self.spacing, self.spacing)

    @property
    def num_elements(self) -> int:
        """Total physical elements before any hardware combining."""
        if self.positions_lambda is not None:
            return len(self.positions_lambda)
        return self.shape[0] * self.shape[1]


class RFImpairmentsConfig(BaseModel):
    """Physical RF receiver noise and analog hardware impairment settings."""

    model_config = ConfigDict(extra="forbid")

    enable_noise: bool = Field(
        default=False,
        description="Inject complex AWGN thermal noise in the raw IQ / frequency domain.",
    )
    noise_figure_db: float = Field(
        default=DEFAULT_NOISE_FIGURE_DB,
        ge=0.0,
        description="Receiver noise figure in dB (e.g., ~12 dB for TI AWR2243).",
    )
    tx_power_dbm: float = Field(
        default=REFERENCE_TX_POWER_DBM,
        description=(
            "Transmitter output power in dBm used to scale 1 W-normalized ray-tracing channels "
            "to physical Watts (default 30.0 dBm = 1 W unit gain; e.g. 12.0 dBm for TI AWR2243)."
        ),
    )
    antenna_gain_dbi: float = Field(
        default=0.0,
        description="Combined Tx+Rx element gain offset in dBi.",
    )
    temperature_k: float = Field(
        default=REFERENCE_TEMP_K,
        gt=0.0,
        description="Reference thermal noise temperature T_0 in Kelvin.",
    )
    if_bandwidth_hz: float | None = Field(
        default=None,
        gt=0.0,
        description="Noise bandwidth B_IF in Hz; defaults to waveform Fs (or OFDM subcarrier BW).",
    )
    target_snr_db: float | None = Field(
        default=None,
        description="Optional direct target SNR (dB) overriding kTB*NF thermal noise calculation.",
    )
    sigma_iq: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional direct complex IQ noise standard deviation (CN(0, sigma_iq^2)).",
    )
    if_hpf_cutoff_hz: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional analog IF high-pass filter cutoff frequency in Hz (attenuates DC/close clutter).",
    )
    if_hpf_order: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Butterworth order of the analog IF high-pass filter.",
    )
    adc_bits: int | None = Field(
        default=None,
        ge=2,
        le=24,
        description="Optional ADC uniform quantization bit depth.",
    )
    lo_phase_noise_std_rad: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional per-chirp / per-symbol local oscillator phase noise std in radians.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional non-negative RNG seed for reproducible noise/impairment draws.",
    )

    @property
    def is_active(self) -> bool:
        """Return True if any impairment or non-unity gain/power scaling is enabled."""
        return bool(
            self.enable_noise
            or self.if_hpf_cutoff_hz is not None
            or self.adc_bits is not None
            or self.lo_phase_noise_std_rad > 0.0
            or self.antenna_gain_dbi != 0.0
            or self.tx_power_dbm != REFERENCE_TX_POWER_DBM
        )


class OFDMConfig(BaseModel):
    """OFDM waveform parameters for communication channels."""

    model_config = ConfigDict(extra="forbid")

    bandwidth_hz: float = Field(
        default=50e6,
        gt=0.0,
        description="Total OFDM channel bandwidth in Hz.",
    )
    subcarriers: int = Field(
        default=512,
        ge=1,
        description="Total number of OFDM subcarriers (FFT size).",
    )
    selected_subcarriers: list[int] | None = Field(
        default=None,
        description="Subset of subcarrier indices to synthesize; None selects all [0..subcarriers-1].",
    )
    rx_filter: bool = Field(
        default=False,
        description="Enable receiver pulse-shaping / LPF flag.",
    )
    centered_subcarriers: bool = Field(
        default=False,
        description="Center subcarrier frequencies around DC (-floor(K/2)..+floor((K-1)/2)).",
    )

    @model_validator(mode="after")
    def _validate_selected_subcarriers(self) -> OFDMConfig:
        if self.selected_subcarriers is not None:
            if len(self.selected_subcarriers) == 0:
                raise ValueError("selected_subcarriers must be non-empty when specified.")
            invalid = [sc for sc in self.selected_subcarriers if sc < 0 or sc >= self.subcarriers]
            if invalid:
                raise ValueError(
                    f"selected_subcarriers contains out-of-range indices {invalid[:5]} "
                    f"for subcarriers={self.subcarriers}."
                )
        return self


class CommConfig(BaseModel):
    """Communication channel synthesis configuration."""

    model_config = ConfigDict(extra="forbid")

    enable: bool = False
    carrier_freq: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional carrier frequency override in Hz; defaults to scenario params.mat.",
    )
    num_paths: int | None = Field(
        default=25,
        ge=1,
        description="Maximum multipath components per link; None keeps all ray-traced paths.",
    )
    enable_doppler: bool = True
    generate_ofdm_channels: bool = True
    bs_antenna: AntennaConfig | list[AntennaConfig] = Field(default_factory=AntennaConfig)
    ue_antenna: AntennaConfig | list[AntennaConfig] = Field(default_factory=AntennaConfig)
    ofdm: OFDMConfig = Field(default_factory=OFDMConfig)
    impairments: RFImpairmentsConfig = Field(default_factory=RFImpairmentsConfig)


class FMCWConfig(BaseModel):
    """FMCW radar waveform timing and MIMO configuration."""

    model_config = ConfigDict(extra="forbid")

    chirp_slope: float = Field(
        default=15e12,
        gt=0.0,
        description="Linear chirp frequency slope S in Hz/s.",
    )
    fs: float = Field(
        default=4e6,
        gt=0.0,
        description="Fast-time ADC sampling rate in Hz.",
    )
    n_samples_per_chirp: int = Field(
        default=256,
        ge=1,
        description="Number of fast-time ADC samples per chirp.",
    )
    n_chirps: int = Field(
        default=128,
        ge=1,
        description="Number of chirps (slow-time frames) per coherent processing interval.",
    )
    t_period: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Chirp repetition interval (PRI = active ramp + idle time) in seconds. "
            "Defaults to active sampling duration T_chirp = n_samples_per_chirp / fs."
        ),
    )
    adc_start_time: float = Field(
        default=0.0,
        ge=0.0,
        description="Delay between chirp ramp start and first ADC sample in seconds.",
    )
    tdm_mimo: bool = Field(
        default=False,
        description="Enable time-division multiplexed (TDM) MIMO chirp interleaving across active Tx elements.",
    )
    active_tx_mask: list[bool] | None = Field(
        default=None,
        description="Optional boolean mask selecting active Tx antenna elements (e.g., [True, False, False] for 1x4 SIMO).",
    )

    @property
    def t_chirp(self) -> float:
        """Active ADC sampling duration of a single chirp in seconds."""
        return self.n_samples_per_chirp / self.fs

    @property
    def chirp_period(self) -> float:
        """Single-chirp repetition interval in seconds (``t_period`` if set, else ``adc_start_time + t_chirp``)."""
        min_ramp = self.adc_start_time + self.t_chirp
        return self.t_period if self.t_period is not None else min_ramp

    @property
    def effective_t_period(self) -> float:
        """Effective slow-time repetition interval per Tx in seconds.

        When ``tdm_mimo=True`` and ``active_tx_mask`` is set, equals
        ``chirp_period * sum(active_tx_mask)`` (matching ``FMCWWaveform.effective_t_period``).
        """
        n_tx = sum(1 for flag in self.active_tx_mask if flag) if (self.tdm_mimo and self.active_tx_mask) else 1
        return self.chirp_period * n_tx

    @property
    def t_pause(self) -> float:
        """Idle/reset time between consecutive chirps in seconds."""
        return max(0.0, self.chirp_period - (self.adc_start_time + self.t_chirp))

    @property
    def bandwidth_hz(self) -> float:
        """Effective swept bandwidth over the ADC sampling window in Hz."""
        return self.chirp_slope * self.t_chirp

    @model_validator(mode="after")
    def _validate_timing(self) -> FMCWConfig:
        min_ramp = self.adc_start_time + self.t_chirp
        if self.t_period is not None and self.t_period < min_ramp - 1e-15:
            raise ValueError(
                f"t_period ({self.t_period:.6g} s) must be >= adc_start_time + T_chirp "
                f"({min_ramp:.6g} s)."
            )
        if self.active_tx_mask is not None and not any(self.active_tx_mask):
            raise ValueError("active_tx_mask must enable at least one Tx element.")
        return self


class RadarConfig(BaseModel):
    """FMCW radar synthesis configuration."""

    model_config = ConfigDict(extra="forbid")

    enable: bool = False
    carrier_freq: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Optional explicit radar carrier frequency f_0 in Hz (e.g., 77e9 for TI AWR2243). "
            "When None, defaults to the scenario params.mat carrier_freq."
        ),
    )
    num_paths: int | None = Field(
        default=5000,
        ge=1,
        description="Maximum multipath components per radar link; None keeps all ray-traced paths.",
    )
    min_path_power_db_rel: float | None = Field(
        default=None,
        le=0.0,
        description=(
            "Optional relative power threshold in dB (e.g., -60.0) to prune weak paths "
            "below peak_power + min_path_power_db_rel before IF synthesis."
        ),
    )
    tx_antenna: AntennaConfig | list[AntennaConfig] = Field(default_factory=AntennaConfig)
    rx_antenna: AntennaConfig | list[AntennaConfig] = Field(default_factory=AntennaConfig)
    fmcw: FMCWConfig = Field(default_factory=FMCWConfig)
    impairments: RFImpairmentsConfig = Field(default_factory=RFImpairmentsConfig)


class SensorConfig(BaseModel):
    """Non-RF sensor modality toggles."""

    model_config = ConfigDict(extra="forbid")

    camera: bool = False
    camera_ids: list[int | str] | None = None
    lidar: bool = False
    lidar_ids: list[int | str] | None = None
    position: bool = False


class DeepVerseConfig(BaseModel):
    """Top-level configuration schema for a DeepVerse dataset / simulation run."""

    model_config = ConfigDict(extra="forbid")

    dataset_folder: str = Field(
        default="",
        description="Root directory containing DeepVerse scenarios.",
    )
    scenario: str = Field(
        default="",
        description="Scenario folder name inside dataset_folder (e.g., 'DT31').",
    )
    basestations: list[int] = Field(
        default_factory=lambda: [1],
        description="1-based active base station IDs.",
    )
    scenes: list[int] | None = Field(
        default=None,
        description="Scene indices to include; None discovers all scenes in the scenario.",
    )
    comm: CommConfig = Field(default_factory=CommConfig)
    radar: RadarConfig = Field(default_factory=RadarConfig)
    sensors: SensorConfig = Field(default_factory=SensorConfig)

    @field_validator("basestations")
    @classmethod
    def _validate_basestations(cls, v: list[int]) -> list[int]:
        if len(v) == 0:
            raise ValueError("basestations must contain at least one base station ID.")
        if any(bs < 1 for bs in v):
            raise ValueError(f"basestations IDs are 1-based integers >= 1, got {v}.")
        return v


def resolve_antenna_configs(
    ant_cfg: AntennaConfig | list[AntennaConfig],
    count: int,
) -> list[AntennaConfig]:
    """Return ``count`` distinct AntennaConfig instances (never aliased).

    Replaces legacy alpha (0.x) ``create_antennas`` helper, fixing:
    - ``UnboundLocalError`` when ``rotation is None``
    - ``[Antenna(...)] * n`` shared-reference aliasing
    - dead ``ant = antennas * n_ant`` assignment for 1-element lists
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}.")
    if count == 0:
        return []

    if isinstance(ant_cfg, AntennaConfig):
        return [ant_cfg.model_copy(deep=True) for _ in range(count)]

    if isinstance(ant_cfg, list):
        if len(ant_cfg) == 1:
            return [ant_cfg[0].model_copy(deep=True) for _ in range(count)]
        if len(ant_cfg) != count:
            raise ValueError(
                f"Number of antenna configs ({len(ant_cfg)}) must be 1 or match "
                f"the number of devices ({count})."
            )
        return [item.model_copy(deep=True) for item in ant_cfg]

    raise TypeError(
        f"Expected AntennaConfig or list[AntennaConfig], got {type(ant_cfg).__name__}."
    )


def deep_merge_dict(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into a deep copy of ``base`` without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
