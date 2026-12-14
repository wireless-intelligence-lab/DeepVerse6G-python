"""Phase-invariant beamforming codebooks for DeepVerse.

Fixes legacy 0.x Bug #10:
- Always computes non-negative real received beam power ``p in R_{>=0}^M``
  (e.g., ``|w_m^H h|^2`` averaged across subcarriers), never raw complex inner products,
  eliminating complex-argmax label corruption (~50% corruption in 0.x user code).
- Provides both analytic ``DFTCodebook`` and hardware-calibrated ``MeasuredPatternCodebook``
  with explicit separation between chamber calibration offset and testbed boresight rotation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import hashlib
from pathlib import Path
from typing import Any, Literal
import warnings

import numpy as np
import scipy.io
from natsort import natsorted

from ..physics.constants import DEFAULT_ANTENNA_SPACING_LAMBDA, db_to_linear


def _ula_steering_matrix(
    num_antennas: int,
    sin_phi: np.ndarray,
    spacing: float,
    phase_sign: Literal[1, -1],
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Build ULA steering matrix ``W`` of shape ``(num_antennas, M)``."""
    n_idx = np.arange(num_antennas, dtype=np.float64)[:, None]
    mat = np.exp(phase_sign * 1j * 2.0 * np.pi * spacing * (n_idx @ sin_phi[None, :]))
    if normalize:
        mat = mat / np.sqrt(num_antennas)
    return mat


def _steering_beam_powers(matrix: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute ``mean_k(|W^H h_k|^2)`` across subcarriers (always real, >= 0)."""
    proj = matrix.conj().T @ h
    powers = np.mean(np.real(proj) ** 2 + np.imag(proj) ** 2, axis=-1)
    return np.maximum(powers, 0.0)


def _compute_trapezoidal_u_weights(effective_angles_rad: np.ndarray) -> np.ndarray:
    """Compute forward-hemisphere u-space quadrature weights ``0.5 * max(cos(phi), 0) * dphi``.

    Handles arbitrary angle conventions (``[-90, 90]``, ``[-180, 180]``, ``[0, 360)``,
    unsorted / FFT-ordered grids, truncated sectors, and single-point grids) with exact
    trapezoidal endpoint half-steps.
    """
    n = effective_angles_rad.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        cos_val = max(float(np.cos(effective_angles_rad[0])), 0.0)
        return np.array([0.5 * cos_val], dtype=np.float64)

    wrapped = (effective_angles_rad + np.pi) % (2.0 * np.pi) - np.pi
    order = np.argsort(wrapped)
    ang_s = wrapped[order]
    diffs = np.diff(ang_s)

    dphi_s = np.empty(n, dtype=np.float64)
    if n > 2:
        dphi_s[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])

    # Detect full 2*pi circular wrap vs open/truncated sector
    wrap_gap = (2.0 * np.pi) - (ang_s[-1] - ang_s[0])
    pos_diffs = diffs[diffs > 0.0]
    med_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.0
    if med_step > 0.0 and wrap_gap <= 1.5 * med_step:
        dphi_s[0] = 0.5 * (diffs[0] + wrap_gap)
        dphi_s[-1] = 0.5 * (diffs[-1] + wrap_gap)
    else:
        dphi_s[0] = 0.5 * diffs[0]
        dphi_s[-1] = 0.5 * diffs[-1]

    dphi = np.empty(n, dtype=np.float64)
    dphi[order] = dphi_s
    cos_eff = np.maximum(np.cos(effective_angles_rad), 0.0)
    return 0.5 * cos_eff * dphi


def _normalize_channel_to_2d(channel: np.ndarray, num_antennas: int) -> np.ndarray:
    """Coerce a single-link channel array into shape ``(num_antennas, K)``.

    Accepted input shapes:
    - ``(N,)`` -> ``(N, 1)``
    - ``(N, K)`` -> ``(N, K)``
    - ``(1, N, K)`` or ``(N, 1, K)`` -> ``(N, K)`` (from ``OFDMChannel.generate`` for MISO/SIMO)
    """
    h = np.asarray(channel, dtype=np.complex128)
    if h.ndim == 1:
        if h.shape[0] != num_antennas:
            raise ValueError(
                f"Channel antenna dimension ({h.shape[0]}) does not match codebook ({num_antennas})."
            )
        return h[:, None]

    if h.ndim == 2:
        if h.shape[0] == num_antennas:
            return h
        raise ValueError(
            f"2D channel must have shape ({num_antennas}, K), got {h.shape}."
        )

    if h.ndim == 3:
        n_rx, n_tx, n_sc = h.shape
        if n_rx == num_antennas and n_tx == 1:
            return h[:, 0, :]
        if n_tx == num_antennas and n_rx == 1:
            return h[0, :, :]
        raise ValueError(
            f"3D channel must be SIMO ({num_antennas}, 1, K) or MISO (1, {num_antennas}, K), "
            f"got {h.shape}."
        )

    raise ValueError(f"Unsupported channel ndim={h.ndim}; expected 1D, 2D, or 3D array.")


class Codebook(ABC):
    """Base class for beamforming codebooks producing strictly real, non-negative beam powers."""

    num_antennas: int
    num_beams: int

    @abstractmethod
    def beam_powers(self, channel: np.ndarray) -> np.ndarray:
        """Compute non-negative real received power vector ``p`` of shape ``(num_beams,)``."""

    @staticmethod
    def best_beam_from_powers(powers: np.ndarray) -> int:
        """Return index of the maximum finite beam power from a precomputed 1D power vector."""
        arr = np.asarray(powers, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("Codebook has 0 beams.")
        if not np.all(np.isfinite(arr)):
            safe = np.where(np.isfinite(arr), arr, -np.inf)
            if np.all(safe == -np.inf):
                raise ValueError("All computed beam powers are non-finite (NaN/inf).")
            return int(np.argmax(safe))
        return int(np.argmax(arr))

    def best_beam(self, channel: np.ndarray) -> int:
        """Return index of the maximum-power beam (strictly invariant to global channel phase)."""
        return self.best_beam_from_powers(self.beam_powers(channel))

    def fingerprint(self) -> dict[str, Any]:
        """Return a JSON-serializable descriptor for deterministic cache/export hashing."""
        return {
            "cls": type(self).__name__,
            "num_antennas": self.num_antennas,
            "num_beams": self.num_beams,
        }

    def top_k_beams(self, channel: np.ndarray, k: int = 5) -> np.ndarray:
        """Return indices of the top-``k`` beams ordered by descending received power."""
        if k < 1 or k > self.num_beams:
            raise ValueError(f"k must lie in [1, {self.num_beams}], got {k}.")
        powers = self.beam_powers(channel)
        if not np.all(np.isfinite(powers)):
            powers = np.where(np.isfinite(powers), powers, -np.inf)
        return np.argsort(powers)[::-1][:k]


class DFTCodebook(Codebook):
    """Uniform linear array (ULA) DFT / steering-vector codebook.

    Computes received beam power:
        ``p_m = (1 / K) * sum_{k=0}^{K-1} |w_m^H h_k|^2``
    where ``w_m`` is the unit-norm steering vector for beam ``m``.
    """

    def __init__(
        self,
        num_antennas: int,
        num_beams: int,
        *,
        spacing: float = DEFAULT_ANTENNA_SPACING_LAMBDA,
        phase_sign: Literal[1, -1] = 1,
        beam_angles_deg: Sequence[float] | np.ndarray | None = None,
        normalize: bool = True,
    ) -> None:
        if num_antennas < 1:
            raise ValueError(f"num_antennas must be >= 1, got {num_antennas}.")
        if num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {num_beams}.")
        if spacing <= 0:
            raise ValueError(f"spacing must be > 0, got {spacing}.")
        if phase_sign not in (1, -1):
            raise ValueError(f"phase_sign must be +1 or -1, got {phase_sign}.")

        self.num_antennas = int(num_antennas)
        self.num_beams = int(num_beams)
        self.spacing = float(spacing)
        self.phase_sign: Literal[1, -1] = phase_sign
        self.normalize: bool = bool(normalize)

        if beam_angles_deg is not None:
            angles = np.asarray(beam_angles_deg, dtype=np.float64).reshape(-1)
            if angles.shape[0] != self.num_beams:
                raise ValueError(
                    f"beam_angles_deg length ({angles.shape[0]}) must match num_beams ({self.num_beams})."
                )
            self.beam_angles_deg = angles.copy()
            sin_phi = np.sin(np.radians(angles))
        else:
            # Symmetric spatial-frequency grid u_m in (-1, 1); unitary when M == N and spacing == 0.5
            u_grid = (2.0 * np.arange(self.num_beams, dtype=np.float64) + 1.0 - self.num_beams) / self.num_beams
            self.beam_angles_deg = np.degrees(np.arcsin(np.clip(u_grid, -1.0, 1.0)))
            sin_phi = u_grid

        # Codebook matrix W of shape (N_ant, M): columns are steering vectors matching Antenna convention
        self.matrix: np.ndarray = _ula_steering_matrix(
            self.num_antennas, sin_phi, self.spacing, self.phase_sign, normalize=self.normalize
        )

    @classmethod
    def from_angles_deg(
        cls,
        num_antennas: int,
        beam_angles_deg: Sequence[float] | np.ndarray,
        *,
        spacing: float = DEFAULT_ANTENNA_SPACING_LAMBDA,
        phase_sign: Literal[1, -1] = 1,
        normalize: bool = True,
    ) -> DFTCodebook:
        """Build a steering-vector codebook pointed at explicit azimuth angles (degrees)."""
        angles = np.asarray(beam_angles_deg, dtype=np.float64).reshape(-1)
        return cls(
            num_antennas=num_antennas,
            num_beams=int(angles.shape[0]),
            spacing=spacing,
            phase_sign=phase_sign,
            beam_angles_deg=angles,
            normalize=normalize,
        )

    def beam_powers(self, channel: np.ndarray) -> np.ndarray:
        """Return non-negative real beam power vector ``p`` of shape ``(num_beams,)``.

        Computes ``mean_k(|W^H @ h_k|^2)`` across subcarriers.
        """
        h = _normalize_channel_to_2d(channel, self.num_antennas)  # (N, K)
        return _steering_beam_powers(self.matrix, h)

    def fingerprint(self) -> dict[str, Any]:
        return {
            **super().fingerprint(),
            "spacing": self.spacing,
            "phase_sign": self.phase_sign,
            "normalize": self.normalize,
            "matrix_sha256": hashlib.sha256(
                np.ascontiguousarray(self.matrix, dtype=np.complex128).tobytes()
            ).hexdigest()[:16],
        }

    def __repr__(self) -> str:
        return (
            f"DFTCodebook(num_antennas={self.num_antennas}, num_beams={self.num_beams}, "
            f"spacing={self.spacing}, phase_sign={self.phase_sign})"
        )


class MeasuredPatternCodebook(Codebook):
    """Hardware-calibrated codebook using chamber-measured beam power patterns.

    Computes received beam powers via dense angular spectrum weighting:
        ``p = P_meas @ mean_k(|F_dense^H h_k|^2)``
    where ``P_meas`` has shape ``(M, N_grid)`` in linear power and ``F_dense`` is the
    steering matrix evaluated across the angle grid ``angles_deg - chamber_offset_deg``.

    ``chamber_offset_deg`` (anechoic chamber zero-angle calibration) is kept strictly
    separate from ``boresight_rotation_deg`` (field testbed mounting rotation, which
    belongs on the ``Antenna.rotation``).
    """

    def __init__(
        self,
        num_antennas: int,
        patterns: np.ndarray,
        angles_deg: np.ndarray,
        *,
        spacing: float = DEFAULT_ANTENNA_SPACING_LAMBDA,
        phase_sign: Literal[1, -1] = 1,
        chamber_offset_deg: float = 0.0,
        boresight_rotation_deg: float = 0.0,
        patterns_in_db: bool = False,
    ) -> None:
        if num_antennas < 1:
            raise ValueError(f"num_antennas must be >= 1, got {num_antennas}.")
        if spacing <= 0:
            raise ValueError(f"spacing must be > 0, got {spacing}.")
        if phase_sign not in (1, -1):
            raise ValueError(f"phase_sign must be +1 or -1, got {phase_sign}.")

        pat = np.asarray(patterns, dtype=np.float64)
        ang = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
        if pat.ndim != 2:
            raise ValueError(f"patterns must be 2D (num_beams, N_grid), got {pat.shape}.")
        if pat.shape[1] != ang.shape[0]:
            raise ValueError(
                f"patterns angle axis ({pat.shape[1]}) must match angles_deg ({ang.shape[0]})."
            )

        if patterns_in_db:
            pat = np.asarray(db_to_linear(pat), dtype=np.float64)
        if np.any(pat < 0.0):
            raise ValueError("Linear beam power patterns must be non-negative.")

        self.num_antennas = int(num_antennas)
        self.num_beams = int(pat.shape[0])
        self.spacing = float(spacing)
        self.phase_sign: Literal[1, -1] = phase_sign
        self.chamber_offset_deg = float(chamber_offset_deg)
        self.boresight_rotation_deg = float(boresight_rotation_deg)
        if self.boresight_rotation_deg != 0.0:
            warnings.warn(
                "MeasuredPatternCodebook.boresight_rotation_deg is stored as metadata only "
                "and is not applied to beam_powers(). Apply field testbed boresight yaw on "
                "Antenna.rotation (e.g. comm.bs_antenna.rotation) instead.",
                UserWarning,
                stacklevel=2,
            )
        self.angles_deg = ang.copy()
        self.patterns = pat.copy()  # (M, N_grid), linear power

        # Effective local angles after removing chamber measurement zero-offset
        effective_angles_rad = np.radians(self.angles_deg - self.chamber_offset_deg)
        sin_phi = np.sin(effective_angles_rad)
        # Dense steering matrix F_dense of shape (N_ant, N_grid), unit-norm columns
        self.dense_steering: np.ndarray = _ula_steering_matrix(
            self.num_antennas, sin_phi, self.spacing, self.phase_sign, normalize=True
        )
        # Exact forward-hemisphere u-space trapezoidal quadrature weights (2*pi-periodic)
        self.quadrature_weights: np.ndarray = _compute_trapezoidal_u_weights(effective_angles_rad)

    @classmethod
    def from_mat_dir(
        cls,
        mat_dir: str | Path,
        num_antennas: int,
        *,
        pattern_key: str | None = None,
        angles_deg: np.ndarray | None = None,
        angle_key: str | None = None,
        glob_pattern: str = "*.mat",
        spacing: float = DEFAULT_ANTENNA_SPACING_LAMBDA,
        phase_sign: Literal[1, -1] = 1,
        chamber_offset_deg: float = 0.0,
        boresight_rotation_deg: float = 0.0,
        patterns_in_db: bool = False,
    ) -> MeasuredPatternCodebook:
        """Load per-beam measured chamber patterns from a directory of ``.mat`` files."""
        directory = Path(mat_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"Measured pattern directory not found: {directory}")

        files = natsorted(directory.glob(glob_pattern), key=lambda p: p.name)
        if not files:
            raise FileNotFoundError(
                f"No files matching {glob_pattern!r} found in {directory}."
            )

        rows: list[np.ndarray] = []
        extracted_angles: np.ndarray | None = None

        for file_path in files:
            mat = scipy.io.loadmat(file_path)
            user_keys = [k for k in mat.keys() if not k.startswith("__")]
            if not user_keys:
                raise ValueError(f"No data variables found in {file_path}.")

            if angle_key is not None and extracted_angles is None and angle_key in mat:
                extracted_angles = np.asarray(mat[angle_key], dtype=np.float64).reshape(-1)

            key = pattern_key
            if key is None:
                candidates = [k for k in user_keys if k != angle_key]
                key = candidates[0] if candidates else user_keys[0]
            if key not in mat:
                raise KeyError(f"Key {key!r} not found in {file_path} (available: {user_keys}).")

            rows.append(np.asarray(mat[key], dtype=np.float64).reshape(-1))

        patterns = np.stack(rows, axis=0)
        if angles_deg is not None:
            grid = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
        elif extracted_angles is not None:
            grid = extracted_angles
        else:
            # Default symmetric [-90, 90] deg grid matching N_grid points
            grid = np.linspace(-90.0, 90.0, patterns.shape[1], dtype=np.float64)

        return cls(
            num_antennas=num_antennas,
            patterns=patterns,
            angles_deg=grid,
            spacing=spacing,
            phase_sign=phase_sign,
            chamber_offset_deg=chamber_offset_deg,
            boresight_rotation_deg=boresight_rotation_deg,
            patterns_in_db=patterns_in_db,
        )

    def angular_spectrum(self, channel: np.ndarray) -> np.ndarray:
        """Compute non-negative angular power spectrum ``|F_dense^H h|^2`` averaged over subcarriers."""
        h = _normalize_channel_to_2d(channel, self.num_antennas)  # (N, K)
        return _steering_beam_powers(self.dense_steering, h)

    def beam_powers(self, channel: np.ndarray) -> np.ndarray:
        """Return non-negative real beam power vector ``p = P_meas @ (w_u * |F_dense^H h|^2)``."""
        spec = self.angular_spectrum(channel)  # (N_grid,)
        powers = self.patterns @ (spec * self.quadrature_weights)  # (M,)
        return np.maximum(powers, 0.0)

    def fingerprint(self) -> dict[str, Any]:
        return {
            **super().fingerprint(),
            "spacing": self.spacing,
            "phase_sign": self.phase_sign,
            "chamber_offset_deg": self.chamber_offset_deg,
            "boresight_rotation_deg": self.boresight_rotation_deg,
            "patterns_sha256": hashlib.sha256(
                np.ascontiguousarray(self.patterns, dtype=np.float64).tobytes()
            ).hexdigest()[:16],
            "angles_sha256": hashlib.sha256(
                np.ascontiguousarray(self.angles_deg, dtype=np.float64).tobytes()
            ).hexdigest()[:16],
        }

    def __repr__(self) -> str:
        return (
            f"MeasuredPatternCodebook(num_antennas={self.num_antennas}, num_beams={self.num_beams}, "
            f"grid={self.angles_deg.size}, chamber_offset_deg={self.chamber_offset_deg}, "
            f"boresight_rotation_deg={self.boresight_rotation_deg})"
        )
