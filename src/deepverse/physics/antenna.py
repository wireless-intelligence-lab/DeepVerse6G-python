"""Antenna array geometry, radiation patterns, steering vectors, and sub-array combining.

Fixes legacy 0.x Bug #5 and Bug #7:
- Explicit 3D element coordinates ``positions_lambda`` (supports ULA, UPA, non-uniform
  MIMO virtual arrays, and arbitrary physical Rx ordering on radar PCBs).
- Configurable steering phase sign ``phase_sign: Literal[1, -1]`` to match hardware
  mixer conjugation (s_TX * s_RX* vs s_RX * s_TX*) and FFT sign conventions cleanly.
- Element radiation patterns: isotropic, halfwave-dipole, cosine^q, 3GPP TR 38.901,
  and custom callable (for measured chamber patterns).
- Optional hardware elevation sub-array combining (e.g., 16x4 UPA -> 16 azimuth ports).
- Distinct per-device instances via ``create_antennas()`` (no aliasing or None-rotation bugs).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from ..config.schema import AntennaConfig, RadiationPatternType, resolve_antenna_configs
from .constants import DEFAULT_ANTENNA_SPACING_LAMBDA, db_to_linear
from .coordinates import (
    cartesian_to_spherical,
    gcs_to_lcs_rotation,
    spherical_to_cartesian,
)

PatternFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

# 3GPP TR 38.901 Table 7.3-1 directional element pattern parameters
_TR38901_HPBW_DEG: float = 65.0
_TR38901_MAX_ATTEN_DB: float = 30.0
_TR38901_BEAM_FACTOR: float = 12.0


def _regular_grid_positions_lambda(
    shape: tuple[int, int],
    spacing_yz: tuple[float, float],
) -> np.ndarray:
    """Build regular planar array element positions ``(N_y * N_z, 3)`` in wavelengths.

    Matches legacy 0.x element indexing: panel lies in the ``y-z`` plane (``x = 0``),
    with vertical index ``z`` varying slowest and horizontal index ``y`` varying fastest:
    ``positions[iz * N_y + iy] = [0, iy * dy, iz * dz]``.
    """
    n_y, n_z = int(shape[0]), int(shape[1])
    dy, dz = float(spacing_yz[0]), float(spacing_yz[1])
    z_grid, y_grid = np.meshgrid(
        np.arange(n_z, dtype=np.float64) * dz,
        np.arange(n_y, dtype=np.float64) * dy,
        indexing="ij",
    )
    x_grid = np.zeros_like(y_grid)
    return np.stack([x_grid.ravel(), y_grid.ravel(), z_grid.ravel()], axis=-1)


def _parse_combining_weights(
    weights: list[float] | list[tuple[float, float]] | np.ndarray | None,
    n_z: int,
) -> np.ndarray | None:
    if weights is None:
        return None
    if isinstance(weights, np.ndarray):
        arr = np.asarray(weights, dtype=np.complex128).reshape(-1)
    elif len(weights) > 0 and isinstance(weights[0], (tuple, list)):
        arr = np.array([complex(w[0], w[1]) for w in weights], dtype=np.complex128)
    else:
        arr = np.asarray(weights, dtype=np.complex128).reshape(-1)

    if arr.shape[0] != n_z:
        raise ValueError(
            f"elevation_combining_weights length ({arr.shape[0]}) must match N_z ({n_z})."
        )
    return arr


class Antenna:
    """Physical antenna array model with explicit 3D geometry, patterns, and combining."""

    def __init__(
        self,
        shape: tuple[int, int] = (1, 1),
        spacing: float | tuple[float, float] = DEFAULT_ANTENNA_SPACING_LAMBDA,
        rotation: tuple[float, float, float] | None = None,
        fov: tuple[float, float] | None = None,
        *,
        positions_lambda: np.ndarray | list[tuple[float, float, float]] | None = None,
        phase_sign: Literal[1, -1] = 1,
        radiation_pattern: RadiationPatternType = "isotropic",
        cosine_q: float = 1.0,
        elevation_combining_weights: list[float] | list[tuple[float, float]] | np.ndarray | None = None,
        custom_pattern_fn: PatternFn | None = None,
    ) -> None:
        if phase_sign not in (1, -1):
            raise ValueError(f"phase_sign must be +1 or -1, got {phase_sign}.")
        if radiation_pattern == "custom" and custom_pattern_fn is None:
            raise ValueError("custom_pattern_fn must be provided when radiation_pattern='custom'.")
        if float(cosine_q) < 0.0:
            raise ValueError(f"cosine_q must be >= 0.0, got {cosine_q}.")

        self.shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        if isinstance(spacing, (tuple, list)):
            self.spacing: tuple[float, float] = (float(spacing[0]), float(spacing[1]))
        else:
            s = float(spacing)
            self.spacing = (s, s)

        self._rotation: tuple[float, float, float] | None = None
        self._rot_matrix_T: np.ndarray | None = None
        self.rotation = rotation
        self.fov: tuple[float, float] | None = (
            None if fov is None else (float(fov[0]), float(fov[1]))
        )
        self.phase_sign: Literal[1, -1] = phase_sign
        self.radiation_pattern: RadiationPatternType = radiation_pattern
        self.cosine_q: float = float(cosine_q)
        self._custom_pattern_fn: PatternFn | None = custom_pattern_fn

        if positions_lambda is not None:
            pos = np.asarray(positions_lambda, dtype=np.float64)
            if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
                raise ValueError(
                    f"positions_lambda must have shape (N_elem, 3) with N_elem >= 1, got {pos.shape}."
                )
            if elevation_combining_weights is not None:
                raise ValueError(
                    "elevation_combining_weights cannot be used with explicit positions_lambda."
                )
            self.positions_lambda: np.ndarray = pos.copy()
            self._is_regular_grid = False
        else:
            self.positions_lambda = _regular_grid_positions_lambda(self.shape, self.spacing)
            self._is_regular_grid = True

        self.elevation_combining_weights: np.ndarray | None = _parse_combining_weights(
            elevation_combining_weights, self.shape[1]
        )

    @classmethod
    def from_config(
        cls,
        cfg: AntennaConfig,
        *,
        custom_pattern_fn: PatternFn | None = None,
    ) -> Antenna:
        """Instantiate an ``Antenna`` from a validated ``AntennaConfig``."""
        return cls(
            shape=cfg.shape,
            spacing=cfg.spacing_yz,
            rotation=cfg.rotation,
            fov=cfg.fov,
            positions_lambda=cfg.positions_lambda,
            phase_sign=cfg.phase_sign,
            radiation_pattern=cfg.radiation_pattern,
            cosine_q=cfg.cosine_q,
            elevation_combining_weights=cfg.elevation_combining_weights,
            custom_pattern_fn=custom_pattern_fn,
        )

    @property
    def rotation(self) -> tuple[float, float, float] | None:
        """Array orientation Euler angles ``(gamma, beta, alpha)`` in degrees."""
        return self._rotation

    @rotation.setter
    def rotation(self, value: tuple[float, float, float] | None) -> None:
        if value is None:
            self._rotation = None
            self._rot_matrix_T = None
            return
        rot = (float(value[0]), float(value[1]), float(value[2]))
        self._rotation = rot
        if any(a != 0.0 for a in rot):
            self._rot_matrix_T = gcs_to_lcs_rotation(*rot).as_matrix().T.copy()
        else:
            self._rot_matrix_T = None

    @property
    def num_elements(self) -> int:
        """Total number of physical radiating elements before sub-array combining."""
        return int(self.positions_lambda.shape[0])

    @property
    def num_ports(self) -> int:
        """Number of RF output ports (equals ``shape[0]`` if elevation combining is enabled)."""
        if self.elevation_combining_weights is not None:
            return int(self.shape[0])
        return self.num_elements

    def apply_rotation(
        self,
        theta: np.ndarray,
        phi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform global spherical angles ``(theta, phi)`` (radians) into this antenna's LCS."""
        theta_arr = np.asarray(theta, dtype=np.float64)
        phi_arr = np.asarray(phi, dtype=np.float64)
        orig_shape = np.broadcast_shapes(theta_arr.shape, phi_arr.shape)
        if self._rot_matrix_T is None:
            return (
                np.broadcast_to(theta_arr, orig_shape).copy(),
                np.broadcast_to(phi_arr, orig_shape).copy(),
            )
        if int(np.prod(orig_shape)) == 0:
            return np.empty(orig_shape, dtype=np.float64), np.empty(orig_shape, dtype=np.float64)
        u_gcs = spherical_to_cartesian(
            np.broadcast_to(theta_arr, orig_shape),
            np.broadcast_to(phi_arr, orig_shape),
        )
        u_lcs = u_gcs @ self._rot_matrix_T
        return cartesian_to_spherical(u_lcs)

    def is_in_fov(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Return boolean mask of local angles ``(theta, phi)`` (radians) inside the antenna FoV."""
        theta_arr = np.asarray(theta, dtype=np.float64)
        phi_arr = np.asarray(phi, dtype=np.float64)
        if self.fov is None:
            return np.ones(np.broadcast_shapes(theta_arr.shape, phi_arr.shape), dtype=bool)

        half_az = np.radians(self.fov[0]) / 2.0
        half_el = np.radians(self.fov[1]) / 2.0
        # Wrap azimuth into [-pi, pi) so inputs in [0, 2*pi) work identically to [-pi, pi]
        phi_wrapped = (phi_arr + np.pi) % (2.0 * np.pi) - np.pi
        in_az = (phi_wrapped >= -half_az) & (phi_wrapped <= half_az)
        in_el = (theta_arr >= (np.pi / 2.0 - half_el)) & (theta_arr <= (np.pi / 2.0 + half_el))
        return in_az & in_el

    def element_pattern_gain(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Compute element **field amplitude** gain ``g(theta, phi)`` in the local antenna frame.

        Power gain is ``|g(theta, phi)|^2``.

        Supported models:
        - ``"isotropic"``: ``g = 1``.
        - ``"halfwave-dipole"``: vertical z-aligned half-wave dipole,
          ``g(theta) = cos((pi/2) * cos(theta)) / sin(theta)`` (peak 1 at ``theta = pi/2``).
        - ``"cosine_q"``: forward-hemisphere patch along ``+x``,
          ``|g|^2 = max(0, sin(theta) * cos(phi))^q``.
        - ``"3gpp_38901"``: 3GPP TR 38.901 Table 7.3-1 directional element pattern
          (``theta_3dB = 65 deg``, ``phi_3dB = 65 deg``, ``SLA_V = 30 dB``, ``A_m = 30 dB``,
          normalized to 0 dB at boresight ``theta = pi/2, phi = 0``).
        - ``"custom"``: evaluates user-supplied ``custom_pattern_fn(theta, phi)``.
        """
        theta_arr = np.asarray(theta, dtype=np.float64)
        phi_arr = np.asarray(phi, dtype=np.float64)
        out_shape = np.broadcast_shapes(theta_arr.shape, phi_arr.shape)
        theta_b = np.broadcast_to(theta_arr, out_shape)
        phi_b = np.broadcast_to(phi_arr, out_shape)

        if self.radiation_pattern == "isotropic":
            return np.ones(out_shape, dtype=np.float64)

        if self.radiation_pattern == "halfwave-dipole":
            sin_t = np.sin(theta_b)
            cos_t = np.cos(theta_b)
            safe_sin = np.where(np.abs(sin_t) > 1e-12, sin_t, 1.0)
            gain = np.where(
                np.abs(sin_t) > 1e-12,
                np.abs(np.cos(0.5 * np.pi * cos_t) / safe_sin),
                0.0,
            )
            return gain

        if self.radiation_pattern == "cosine_q":
            # Projection onto boresight (+x) in local frame; back hemisphere is strictly 0 even for q=0
            cos_psi = np.sin(theta_b) * np.cos(phi_b)
            forward = np.maximum(cos_psi, 0.0)
            return np.where(cos_psi > 0.0, forward ** (0.5 * self.cosine_q), 0.0)

        if self.radiation_pattern == "3gpp_38901":
            # 3GPP TR 38.901 Table 7.3-1 (relative to boresight theta=90 deg, phi=0 deg)
            theta_deg = np.degrees(theta_b)
            phi_deg = np.degrees(phi_b)
            # Wrap phi to [-180, 180]
            phi_deg = (phi_deg + 180.0) % 360.0 - 180.0
            a_v = -np.minimum(
                _TR38901_BEAM_FACTOR * ((theta_deg - 90.0) / _TR38901_HPBW_DEG) ** 2,
                _TR38901_MAX_ATTEN_DB,
            )
            a_h = -np.minimum(
                _TR38901_BEAM_FACTOR * (phi_deg / _TR38901_HPBW_DEG) ** 2,
                _TR38901_MAX_ATTEN_DB,
            )
            a_total_db = -np.minimum(-(a_v + a_h), _TR38901_MAX_ATTEN_DB)
            return np.sqrt(db_to_linear(a_total_db))

        if self.radiation_pattern == "custom":
            if self._custom_pattern_fn is None:
                raise ValueError("custom_pattern_fn must be set when radiation_pattern='custom'.")
            val = np.asarray(self._custom_pattern_fn(theta_b, phi_b))
            return np.broadcast_to(val, out_shape).copy()

        raise ValueError(f"Unknown radiation_pattern: {self.radiation_pattern!r}")

    def array_response_vector(
        self,
        theta: np.ndarray,
        phi: np.ndarray,
        *,
        apply_elevation_combining: bool = True,
    ) -> np.ndarray:
        """Compute steering matrix of shape ``(N_ports, P)`` for local angles ``(theta, phi)`` (rad).

        Phase convention:
        ``a_n(theta, phi) = exp(phase_sign * 1j * 2*pi * (r_n . u(theta, phi)))``
        where ``r_n`` is the 3D element coordinate in wavelengths and ``u`` is the unit direction.

        If ``elevation_combining_weights`` is configured and ``apply_elevation_combining=True``,
        combines the ``N_z`` vertical elements per horizontal column via Hermitian inner product
        ``w_el^H a_el`` (``sum_z conj(w_z) * a_{z, y}``), returning shape ``(N_y, P)``.
        """
        theta_b, phi_b = np.broadcast_arrays(
            np.asarray(theta, dtype=np.float64),
            np.asarray(phi, dtype=np.float64),
        )
        theta_arr = theta_b.reshape(-1)
        phi_arr = phi_b.reshape(-1)
        n_paths = int(theta_arr.size)
        if n_paths == 0:
            n_out = self.num_ports if apply_elevation_combining else self.num_elements
            return np.empty((n_out, 0), dtype=np.complex128)

        # Unit direction vectors: (3, P)
        u_vec = spherical_to_cartesian(theta_arr, phi_arr).T  # (3, P)
        phase = (self.phase_sign * 2.0 * np.pi) * (self.positions_lambda @ u_vec)  # (N_elem, P)
        steering = np.exp(1j * phase)

        if apply_elevation_combining and self.elevation_combining_weights is not None:
            n_y, n_z = self.shape
            # steering is ordered (z, y, P); apply Hermitian combining w_el^H a_el along z
            steering_zy = steering.reshape(n_z, n_y, n_paths)
            steering = np.tensordot(
                np.conj(self.elevation_combining_weights), steering_zy, axes=([0], [0])
            )

        return steering

    def __repr__(self) -> str:
        return (
            f"Antenna(shape={self.shape}, spacing={self.spacing}, "
            f"rotation={self.rotation}, fov={self.fov}, "
            f"phase_sign={self.phase_sign}, pattern={self.radiation_pattern!r}, "
            f"ports={self.num_ports})"
        )


def create_antennas(
    ant_cfg: AntennaConfig | list[AntennaConfig],
    count: int,
    *,
    custom_pattern_fn: PatternFn | None = None,
) -> list[Antenna]:
    """Create ``count`` independent ``Antenna`` objects from an ``AntennaConfig`` or list."""
    configs = resolve_antenna_configs(ant_cfg, count)
    return [Antenna.from_config(cfg, custom_pattern_fn=custom_pattern_fn) for cfg in configs]
