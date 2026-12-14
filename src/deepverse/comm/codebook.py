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
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import scipy.io
from natsort import natsorted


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

    def best_beam(self, channel: np.ndarray) -> int:
        """Return index of the maximum-power beam (strictly invariant to global channel phase)."""
        powers = self.beam_powers(channel)
        if powers.size == 0:
            raise ValueError("Codebook has 0 beams.")
        if not np.all(np.isfinite(powers)):
            safe = np.where(np.isfinite(powers), powers, -np.inf)
            if np.all(safe == -np.inf):
                raise ValueError("All computed beam powers are non-finite (NaN/inf).")
            return int(np.argmax(safe))
        return int(np.argmax(powers))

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
        spacing: float = 0.5,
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

        n_idx = np.arange(self.num_antennas, dtype=np.float64)[:, None]  # (N, 1)
        if beam_angles_deg is not None:
            angles = np.asarray(beam_angles_deg, dtype=np.float64).reshape(-1)
            if angles.shape[0] != self.num_beams:
                raise ValueError(
                    f"beam_angles_deg length ({angles.shape[0]}) must match num_beams ({self.num_beams})."
                )
            self.beam_angles_deg = angles.copy()
            sin_phi = np.sin(np.radians(angles))[None, :]  # (1, M)
        else:
            # Symmetric spatial-frequency grid u_m in (-1, 1); unitary when M == N and spacing == 0.5
            u_grid = (2.0 * np.arange(self.num_beams, dtype=np.float64) + 1.0 - self.num_beams) / self.num_beams
            self.beam_angles_deg = np.degrees(np.arcsin(np.clip(u_grid, -1.0, 1.0)))
            sin_phi = u_grid[None, :]  # (1, M)

        # Codebook matrix W of shape (N_ant, M): columns are steering vectors matching Antenna convention
        matrix = np.exp(self.phase_sign * 1j * 2.0 * np.pi * self.spacing * (n_idx @ sin_phi))
        if normalize:
            matrix = matrix / np.sqrt(self.num_antennas)
        self.matrix: np.ndarray = matrix  # (N_ant, M)

    @classmethod
    def from_angles_deg(
        cls,
        num_antennas: int,
        beam_angles_deg: Sequence[float] | np.ndarray,
        *,
        spacing: float = 0.5,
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
        # Complex projections: (M, K)
        proj = self.matrix.conj().T @ h
        # Power |w_m^H h_k|^2 averaged over subcarriers -> real float64 (M,)
        powers = np.mean(np.real(proj) ** 2 + np.imag(proj) ** 2, axis=-1)
        return np.maximum(powers, 0.0)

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
        spacing: float = 0.5,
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
            pat = 10.0 ** (pat / 10.0)
        if np.any(pat < 0.0):
            raise ValueError("Linear beam power patterns must be non-negative.")

        self.num_antennas = int(num_antennas)
        self.num_beams = int(pat.shape[0])
        self.spacing = float(spacing)
        self.phase_sign: Literal[1, -1] = phase_sign
        self.chamber_offset_deg = float(chamber_offset_deg)
        self.boresight_rotation_deg = float(boresight_rotation_deg)
        self.angles_deg = ang.copy()
        self.patterns = pat.copy()  # (M, N_grid), linear power

        # Effective local angles after removing chamber measurement zero-offset
        effective_angles_rad = np.radians(self.angles_deg - self.chamber_offset_deg)
        n_idx = np.arange(self.num_antennas, dtype=np.float64)[:, None]  # (N, 1)
        sin_phi = np.sin(effective_angles_rad)[None, :]  # (1, N_grid)
        # Dense steering matrix F_dense of shape (N_ant, N_grid), unit-norm columns
        self.dense_steering: np.ndarray = (
            np.exp(self.phase_sign * 1j * 2.0 * np.pi * self.spacing * (n_idx @ sin_phi))
            / np.sqrt(self.num_antennas)
        )
        # u-space quadrature weights du = cos(phi_eff) |d(phi_eff)| in the forward hemisphere
        # (eliminates 1/cos(phi) off-boresight integration bias and N_grid scaling)
        in_front = np.abs(effective_angles_rad) <= (0.5 * np.pi)
        if effective_angles_rad.size > 1:
            dphi = np.abs(np.gradient(effective_angles_rad))
        else:
            dphi = np.ones_like(effective_angles_rad)
        du = np.where(in_front, np.maximum(np.cos(effective_angles_rad), 0.0) * dphi, 0.0)
        self.quadrature_weights: np.ndarray = 0.5 * du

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
        spacing: float = 0.5,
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
        proj = self.dense_steering.conj().T @ h  # (N_grid, K)
        spec = np.mean(np.real(proj) ** 2 + np.imag(proj) ** 2, axis=-1)
        return np.maximum(spec, 0.0)

    def beam_powers(self, channel: np.ndarray) -> np.ndarray:
        """Return non-negative real beam power vector ``p = P_meas @ (w_u * |F_dense^H h|^2)``."""
        spec = self.angular_spectrum(channel)  # (N_grid,)
        powers = self.patterns @ (spec * self.quadrature_weights)  # (M,)
        return np.maximum(powers, 0.0)

    def __repr__(self) -> str:
        return (
            f"MeasuredPatternCodebook(num_antennas={self.num_antennas}, num_beams={self.num_beams}, "
            f"grid={self.angles_deg.size}, chamber_offset_deg={self.chamber_offset_deg})"
        )
