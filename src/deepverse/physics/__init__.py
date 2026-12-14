"""Core physical models for DeepVerse."""

from .antenna import Antenna, create_antennas
from .backend import (
    BackendName,
    is_cuda_available,
    is_torch_available,
    require_torch,
    resolve_backend_and_device,
)
from .constants import (
    BOLTZMANN_K,
    REFERENCE_TEMP_K,
    SPEED_OF_LIGHT,
    db_to_linear,
    dbm_to_watts,
    linear_to_db,
    thermal_noise_power_w,
    watts_to_dbm,
)
from .coordinates import (
    cartesian_to_spherical,
    gcs_to_lcs_rotation,
    lcs_to_gcs_rotation,
    rotate_spherical_angles,
    spherical_to_cartesian,
)
from .impairments import (
    add_awgn,
    apply_adc_quantization,
    apply_if_highpass_filter,
    apply_lo_phase_noise,
    apply_rf_impairments,
    apply_rf_impairments_torch,
    compute_thermal_noise_sigma,
    generate_complex_awgn,
)
from .paths import Paths

__all__ = [
    "BOLTZMANN_K",
    "REFERENCE_TEMP_K",
    "SPEED_OF_LIGHT",
    "Antenna",
    "BackendName",
    "Paths",
    "is_cuda_available",
    "is_torch_available",
    "require_torch",
    "resolve_backend_and_device",
    "add_awgn",
    "apply_adc_quantization",
    "apply_if_highpass_filter",
    "apply_lo_phase_noise",
    "apply_rf_impairments",
    "apply_rf_impairments_torch",
    "cartesian_to_spherical",
    "compute_thermal_noise_sigma",
    "create_antennas",
    "db_to_linear",
    "dbm_to_watts",
    "gcs_to_lcs_rotation",
    "generate_complex_awgn",
    "lcs_to_gcs_rotation",
    "linear_to_db",
    "rotate_spherical_angles",
    "spherical_to_cartesian",
    "thermal_noise_power_w",
    "watts_to_dbm",
]
