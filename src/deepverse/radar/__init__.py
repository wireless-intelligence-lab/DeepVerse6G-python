"""FMCW radar waveform, channel synthesis, DSP, and hardware presets for DeepVerse."""

from .dsp import (
    angle_axis_deg,
    angle_fft,
    background_subtract,
    ca_cfar_2d,
    doppler_fft,
    get_window,
    mti_filter,
    range_angle_map,
    range_axis_m,
    range_doppler_map,
    range_fft,
    tdm_doppler_compensate,
    velocity_axis_mps,
)
from .fmcw import FMCWWaveform, RadarChannel
from .presets import get_radar_preset, list_radar_presets

__all__ = [
    "FMCWWaveform",
    "RadarChannel",
    "angle_axis_deg",
    "angle_fft",
    "background_subtract",
    "ca_cfar_2d",
    "doppler_fft",
    "get_radar_preset",
    "get_window",
    "list_radar_presets",
    "mti_filter",
    "range_angle_map",
    "range_axis_m",
    "range_doppler_map",
    "range_fft",
    "tdm_doppler_compensate",
    "velocity_axis_mps",
]
