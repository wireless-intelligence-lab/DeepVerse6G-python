"""Vectorized, non-mutating multipath representation for DeepVerse.

Key improvements over legacy 0.x ``wireless/Paths.py``:
1. Fixes Bug #1: ``wavelength = SPEED_OF_LIGHT / carrier_freq`` (was inverted).
2. Fixes Bug #3 structurally: all filtering (FoV, delay cutoff ``tau < T_chirp``,
   power pruning, top-K) returns a new consistently masked ``Paths`` object so
   array responses and waveform samples always share the exact same path set.
3. Non-mutating transformations: ``apply_antennas()`` returns a new ``Paths``
   object, leaving the raw global-frame ray-traced paths intact for rapid
   multi-antenna / multi-orientation sweeps without reloading ``.mat`` files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .constants import SPEED_OF_LIGHT, db_to_linear

if TYPE_CHECKING:
    from .antenna import Antenna


@dataclass(frozen=True)
class Paths:
    """Vectorized container for ``P`` ray-traced propagation paths.

    All angles and phases are stored in **radians**, delays in **seconds**,
    powers in **linear Watts**, and Doppler velocities/accelerations in
    **m/s** and **m/s^2** (rate of change of total propagation path length).
    """

    power: np.ndarray  # (P,) linear Watts
    phase: np.ndarray  # (P,) radians
    toa: np.ndarray  # (P,) seconds
    dod_theta: np.ndarray  # (P,) radians (zenith)
    dod_phi: np.ndarray  # (P,) radians (azimuth)
    doa_theta: np.ndarray  # (P,) radians (zenith)
    doa_phi: np.ndarray  # (P,) radians (azimuth)
    carrier_freq: float  # Hz
    doppler_vel: np.ndarray | None = None  # (P,) m/s
    doppler_acc: np.ndarray | None = None  # (P,) m/s^2
    los: np.ndarray | None = None  # (P,) int/bool LoS indicator
    antenna_applied: bool = False

    def __post_init__(self) -> None:
        if self.carrier_freq <= 0:
            raise ValueError(f"carrier_freq must be > 0 Hz, got {self.carrier_freq}.")

        power = np.asarray(self.power, dtype=np.float64).reshape(-1)
        n = power.shape[0]
        phase = np.asarray(self.phase, dtype=np.float64).reshape(-1)
        toa = np.asarray(self.toa, dtype=np.float64).reshape(-1)
        dod_theta = np.asarray(self.dod_theta, dtype=np.float64).reshape(-1)
        dod_phi = np.asarray(self.dod_phi, dtype=np.float64).reshape(-1)
        doa_theta = np.asarray(self.doa_theta, dtype=np.float64).reshape(-1)
        doa_phi = np.asarray(self.doa_phi, dtype=np.float64).reshape(-1)

        for name, arr in (
            ("phase", phase),
            ("toa", toa),
            ("dod_theta", dod_theta),
            ("dod_phi", dod_phi),
            ("doa_theta", doa_theta),
            ("doa_phi", doa_phi),
        ):
            if arr.shape[0] != n:
                raise ValueError(
                    f"Path attribute '{name}' has length {arr.shape[0]}, expected {n}."
                )

        if self.doppler_vel is None:
            doppler_vel = np.zeros(n, dtype=np.float64)
        else:
            doppler_vel = np.asarray(self.doppler_vel, dtype=np.float64).reshape(-1)
            if doppler_vel.shape[0] != n:
                raise ValueError(
                    f"doppler_vel has length {doppler_vel.shape[0]}, expected {n}."
                )

        if self.doppler_acc is None:
            doppler_acc = np.zeros(n, dtype=np.float64)
        else:
            doppler_acc = np.asarray(self.doppler_acc, dtype=np.float64).reshape(-1)
            if doppler_acc.shape[0] != n:
                raise ValueError(
                    f"doppler_acc has length {doppler_acc.shape[0]}, expected {n}."
                )

        if self.los is None:
            los = None
        else:
            los = np.asarray(self.los).reshape(-1)
            if los.shape[0] != n:
                raise ValueError(f"los has length {los.shape[0]}, expected {n}.")

        object.__setattr__(self, "power", power)
        object.__setattr__(self, "phase", phase)
        object.__setattr__(self, "toa", toa)
        object.__setattr__(self, "dod_theta", dod_theta)
        object.__setattr__(self, "dod_phi", dod_phi)
        object.__setattr__(self, "doa_theta", doa_theta)
        object.__setattr__(self, "doa_phi", doa_phi)
        object.__setattr__(self, "doppler_vel", doppler_vel)
        object.__setattr__(self, "doppler_acc", doppler_acc)
        object.__setattr__(self, "los", los)
        object.__setattr__(self, "carrier_freq", float(self.carrier_freq))

    @classmethod
    def from_raytracing_dict(
        cls,
        path_dict: Mapping[str, Any],
        carrier_freq: float,
        max_num_paths: int | None = None,
    ) -> Paths:
        """Construct ``Paths`` from a DeepVerse ray-tracing path dictionary.

        In DeepVerse 0.x ray-tracing dicts, ``phase``, ``DoD_*``, and ``DoA_*`` are stored in **degrees**
        and ``power`` is already converted to linear Watts.
        """
        power = np.asarray(path_dict["power"], dtype=np.float64).reshape(-1)
        limit = len(power) if max_num_paths is None else min(int(max_num_paths), len(power))

        dop_vel = path_dict.get("Doppler_vel")
        dop_acc = path_dict.get("Doppler_acc")
        los = path_dict.get("LoS")

        return cls(
            power=power[:limit],
            phase=np.radians(np.asarray(path_dict["phase"], dtype=np.float64).reshape(-1)[:limit]),
            toa=np.asarray(path_dict["ToA"], dtype=np.float64).reshape(-1)[:limit],
            dod_theta=np.radians(
                np.asarray(path_dict["DoD_theta"], dtype=np.float64).reshape(-1)[:limit]
            ),
            dod_phi=np.radians(
                np.asarray(path_dict["DoD_phi"], dtype=np.float64).reshape(-1)[:limit]
            ),
            doa_theta=np.radians(
                np.asarray(path_dict["DoA_theta"], dtype=np.float64).reshape(-1)[:limit]
            ),
            doa_phi=np.radians(
                np.asarray(path_dict["DoA_phi"], dtype=np.float64).reshape(-1)[:limit]
            ),
            carrier_freq=carrier_freq,
            doppler_vel=(
                None
                if dop_vel is None
                else np.asarray(dop_vel, dtype=np.float64).reshape(-1)[:limit]
            ),
            doppler_acc=(
                None
                if dop_acc is None
                else np.asarray(dop_acc, dtype=np.float64).reshape(-1)[:limit]
            ),
            los=None if los is None else np.asarray(los).reshape(-1)[:limit],
            antenna_applied=False,
        )

    @property
    def num_paths(self) -> int:
        """Number of propagation paths ``P``."""
        return int(self.power.shape[0])

    @property
    def wavelength(self) -> float:
        """Carrier wavelength in meters: ``lambda = c / f_0``."""
        return SPEED_OF_LIGHT / self.carrier_freq

    def with_carrier_freq(self, carrier_freq: float) -> Paths:
        """Return a lightweight view of these paths evaluated at a new carrier frequency ``f_0`` (Hz)."""
        return Paths(
            power=self.power,
            phase=self.phase,
            toa=self.toa,
            dod_theta=self.dod_theta,
            dod_phi=self.dod_phi,
            doa_theta=self.doa_theta,
            doa_phi=self.doa_phi,
            carrier_freq=carrier_freq,
            doppler_vel=self.doppler_vel,
            doppler_acc=self.doppler_acc,
            los=self.los,
            antenna_applied=self.antenna_applied,
        )

    def _take(self, selector: np.ndarray) -> Paths:
        """Slice all path arrays consistently using a boolean mask or integer index array."""
        return Paths(
            power=self.power[selector].copy(),
            phase=self.phase[selector].copy(),
            toa=self.toa[selector].copy(),
            dod_theta=self.dod_theta[selector].copy(),
            dod_phi=self.dod_phi[selector].copy(),
            doa_theta=self.doa_theta[selector].copy(),
            doa_phi=self.doa_phi[selector].copy(),
            carrier_freq=self.carrier_freq,
            doppler_vel=self.doppler_vel[selector].copy(),
            doppler_acc=self.doppler_acc[selector].copy(),
            los=None if self.los is None else self.los[selector].copy(),
            antenna_applied=self.antenna_applied,
        )

    def filter_mask(self, mask: np.ndarray) -> Paths:
        """Return a new ``Paths`` retaining only entries where ``mask`` is True."""
        bool_mask = np.asarray(mask, dtype=bool).reshape(-1)
        if bool_mask.shape[0] != self.num_paths:
            raise ValueError(
                f"Filter mask length ({bool_mask.shape[0]}) does not match num_paths ({self.num_paths})."
            )
        return self._take(bool_mask)

    def filter_finite(self) -> Paths:
        """Return a new ``Paths`` removing any path with NaN/Inf in any physical field."""
        if self.num_paths == 0:
            return self
        mask = (
            np.isfinite(self.power)
            & np.isfinite(self.phase)
            & np.isfinite(self.toa)
            & np.isfinite(self.dod_theta)
            & np.isfinite(self.dod_phi)
            & np.isfinite(self.doa_theta)
            & np.isfinite(self.doa_phi)
            & np.isfinite(self.doppler_vel)
            & np.isfinite(self.doppler_acc)
        )
        if bool(np.all(mask)):
            return self
        return self._take(mask)

    def filter_delay(self, max_toa: float, min_toa: float = 0.0) -> Paths:
        """Return a new ``Paths`` keeping paths with ``min_toa <= toa < max_toa``."""
        mask = (self.toa >= min_toa) & (self.toa < max_toa)
        return self.filter_mask(mask)

    def prune_by_power(self, min_rel_db: float) -> Paths:
        """Keep only finite-power paths within ``min_rel_db`` (<= 0 dB) of the strongest path."""
        if min_rel_db > 0.0:
            raise ValueError(f"min_rel_db must be <= 0.0 dB, got {min_rel_db}.")
        if self.num_paths == 0:
            return self
        finite_mask = np.isfinite(self.power)
        if not np.any(finite_mask):
            return self.filter_mask(np.zeros(self.num_paths, dtype=bool))
        peak_power = float(np.max(self.power[finite_mask]))
        if peak_power <= 0.0:
            return self.filter_mask(np.zeros(self.num_paths, dtype=bool))
        threshold = peak_power * float(db_to_linear(min_rel_db))
        return self.filter_mask(finite_mask & (self.power >= threshold))

    def top_k(self, k: int) -> Paths:
        """Return a new ``Paths`` keeping the ``k`` strongest finite-power paths sorted descending."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}.")
        if k == 0 or self.num_paths == 0:
            return self.filter_mask(np.zeros(self.num_paths, dtype=bool))

        finite_mask = np.isfinite(self.power)
        if not np.all(finite_mask):
            valid_idx = np.flatnonzero(finite_mask)
            if valid_idx.size == 0:
                return self.filter_mask(np.zeros(self.num_paths, dtype=bool))
            valid_powers = self.power[valid_idx]
            if valid_idx.size <= k:
                idx = valid_idx[np.argsort(valid_powers)[::-1]]
            else:
                sub = np.argpartition(valid_powers, -k)[-k:]
                idx = valid_idx[sub[np.argsort(valid_powers[sub])[::-1]]]
        else:
            if self.num_paths <= k:
                if self.num_paths <= 1 or bool(np.all(self.power[:-1] >= self.power[1:])):
                    return self
                idx = np.argsort(self.power)[::-1]
            else:
                idx = np.argpartition(self.power, -k)[-k:]
                idx = idx[np.argsort(self.power[idx])[::-1]]

        return self._take(idx)

    def cir(
        self,
        doppler_shift: bool = False,
        time_offset: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute complex path amplitudes ``a`` and delays ``toa``.

        Parameters
        ----------
        doppler_shift : bool
            If True, applies Doppler phase shift using the exact wavelength ``lambda = c / f_0``.
        time_offset : float | None
            Evaluation time ``t`` (seconds) for Doppler phase. When ``None`` (default),
            uses ``t = self.toa`` for compatibility with snapshot OFDM channel evaluation.
        """
        a = np.sqrt(np.fmax(self.power, 0.0)) * np.exp(1j * self.phase)
        if doppler_shift and self.num_paths > 0:
            a = self.apply_doppler(a, time_offset=time_offset)
        return a, self.toa

    def apply_doppler(
        self,
        amplitudes: np.ndarray,
        time_offset: float | None = None,
    ) -> np.ndarray:
        """Apply Doppler phase shift ``exp(-j * 2*pi * t * (v_d + 0.5 * a_d * t) / lambda)``."""
        t = self.toa if time_offset is None else float(time_offset)
        delta_dist = t * (self.doppler_vel + 0.5 * t * self.doppler_acc)
        doppler_phase = -2.0 * np.pi * delta_dist / self.wavelength
        return np.asarray(amplitudes, dtype=np.complex128) * np.exp(1j * doppler_phase)

    def apply_antennas(
        self,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        *,
        apply_fov: bool = True,
        apply_pattern: bool = True,
    ) -> Paths:
        """Return a **new** ``Paths`` transformed into the Tx and Rx local antenna frames.

        Because this method is non-mutating, you can retain the raw global-frame ``Paths``
        and rapidly compare multiple antenna orientations, FoVs, or radiation patterns
        without re-reading ray-tracing files from disk.

        Raises
        ------
        RuntimeError
            If called on a ``Paths`` instance that already has antenna transformations applied.
        """
        if self.antenna_applied:
            raise RuntimeError(
                "Antennas have already been applied to this Paths instance. "
                "Keep the raw global-frame Paths object to evaluate multiple antenna setups."
            )

        dod_theta_lcs, dod_phi_lcs = tx_antenna.apply_rotation(self.dod_theta, self.dod_phi)
        doa_theta_lcs, doa_phi_lcs = rx_antenna.apply_rotation(self.doa_theta, self.doa_phi)

        if apply_fov:
            in_tx = tx_antenna.is_in_fov(dod_theta_lcs, dod_phi_lcs)
            in_rx = rx_antenna.is_in_fov(doa_theta_lcs, doa_phi_lcs)
            mask = in_tx & in_rx
        else:
            mask = np.ones(self.num_paths, dtype=bool)

        dod_theta_f = dod_theta_lcs[mask]
        dod_phi_f = dod_phi_lcs[mask]
        doa_theta_f = doa_theta_lcs[mask]
        doa_phi_f = doa_phi_lcs[mask]
        power_f = self.power[mask].copy()
        phase_f = self.phase[mask].copy()

        if apply_pattern and power_f.size > 0:
            g_tx = tx_antenna.element_pattern_gain(dod_theta_f, dod_phi_f)
            g_rx = rx_antenna.element_pattern_gain(doa_theta_f, doa_phi_f)
            # element_pattern_gain returns field amplitude gain; power scales by |g|^2
            power_f = power_f * (np.abs(g_tx) ** 2) * (np.abs(g_rx) ** 2)
            for gain in (g_tx, g_rx):
                if np.iscomplexobj(gain):
                    phase_f = phase_f + np.angle(gain)
                elif np.any(gain < 0.0):
                    phase_f = phase_f + np.where(gain < 0.0, np.pi, 0.0)

        return Paths(
            power=power_f,
            phase=phase_f,
            toa=self.toa[mask].copy(),
            dod_theta=dod_theta_f,
            dod_phi=dod_phi_f,
            doa_theta=doa_theta_f,
            doa_phi=doa_phi_f,
            carrier_freq=self.carrier_freq,
            doppler_vel=self.doppler_vel[mask].copy(),
            doppler_acc=self.doppler_acc[mask].copy(),
            los=None if self.los is None else self.los[mask].copy(),
            antenna_applied=True,
        )

    def __repr__(self) -> str:
        return (
            f"Paths(num_paths={self.num_paths}, f_0={self.carrier_freq/1e9:.3g} GHz, "
            f"antenna_applied={self.antenna_applied})"
        )
