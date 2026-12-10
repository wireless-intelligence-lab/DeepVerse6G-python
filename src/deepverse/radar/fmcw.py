"""Vectorized, memory-bounded FMCW radar waveform and MIMO channel generator for DeepVerse v2.

Fixes DeepVerse v1 Bugs #2, #3, #4, #6, and the RAM blowup in Bug #9:
- Bug #2: Slow-time chirp starts use ``T_period`` (active chirp + idle/flyback pause),
  not ``T_chirp``. Setting ``t_period=None`` cleanly defaults to non-stop ``T_period = T_chirp``.
- Bug #3: Delay cutoff ``tau < T_chirp`` (and optional power pruning / top-K) is applied
  to ``Paths`` *before* computing Tx/Rx steering vectors, eliminating shape mismatches.
- Bug #4: Explicit radar ``carrier_freq`` (``f_0``) independent of comm ray-tracing frequency.
- Bug #6: Optional raw-IQ RF impairments (thermal AWGN, IF HPF, LO phase noise, ADC quantization).
- Bug #9 (RAM): Accumulates ``S_IF = sum_b A_b @ W_b`` over path chunks instead of materializing
  a ``(P, N_chirps * N_samples)`` matrix.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np

from ..config.schema import FMCWConfig, RFImpairmentsConfig
from ..physics.antenna import Antenna
from ..physics.constants import SPEED_OF_LIGHT
from ..physics.impairments import apply_rf_impairments
from ..physics.paths import Paths


class FMCWWaveform:
    """Linear Frequency Modulated Continuous Wave (FMCW) radar waveform model."""

    def __init__(
        self,
        n_chirps: int,
        n_samples_per_chirp: int,
        chirp_slope: float,
        fs: float,
        carrier_freq: float,
        *,
        t_period: float | None = None,
        adc_start_time: float = 0.0,
        tdm_mimo: bool = False,
        active_tx_mask: list[bool] | None = None,
    ) -> None:
        if n_chirps < 1:
            raise ValueError(f"n_chirps must be >= 1, got {n_chirps}.")
        if n_samples_per_chirp < 1:
            raise ValueError(f"n_samples_per_chirp must be >= 1, got {n_samples_per_chirp}.")
        if chirp_slope <= 0:
            raise ValueError(f"chirp_slope must be > 0 Hz/s, got {chirp_slope}.")
        if fs <= 0:
            raise ValueError(f"fs must be > 0 Hz, got {fs}.")
        if carrier_freq <= 0:
            raise ValueError(f"carrier_freq must be > 0 Hz, got {carrier_freq}.")
        if adc_start_time < 0:
            raise ValueError(f"adc_start_time must be >= 0 s, got {adc_start_time}.")

        self.n_chirps: int = int(n_chirps)
        self.n_samples_per_chirp: int = int(n_samples_per_chirp)
        self.chirp_slope: float = float(chirp_slope)
        self.fs: float = float(fs)
        self.carrier_freq: float = float(carrier_freq)
        self.adc_start_time: float = float(adc_start_time)
        self.tdm_mimo: bool = bool(tdm_mimo)
        self.active_tx_mask: list[bool] | None = (
            None if active_tx_mask is None else [bool(x) for x in active_tx_mask]
        )

        # Active ADC sampling duration and minimum ramp duration
        self.t_chirp: float = self.n_samples_per_chirp / self.fs
        min_ramp = self.adc_start_time + self.t_chirp
        self.t_period: float = min_ramp if t_period is None else float(t_period)
        if self.t_period < min_ramp - 1e-15:
            raise ValueError(
                f"t_period ({self.t_period:.6g} s) must be >= adc_start_time + T_chirp "
                f"({min_ramp:.6g} s)."
            )
        self.t_pause: float = max(0.0, self.t_period - min_ramp)
        self.t_frame: float = self.n_chirps * self.t_period
        self.bandwidth: float = self.chirp_slope * self.t_chirp
        self.wavelength: float = SPEED_OF_LIGHT / self.carrier_freq

        # Fast-time sample instants within a single chirp: (N_samples,)
        self.time_fast: np.ndarray = (
            self.adc_start_time + np.arange(self.n_samples_per_chirp, dtype=np.float64) / self.fs
        )
        # Slow-time chirp start instants (Bug #2 fix: uses t_period, NOT t_chirp): (N_chirps,)
        self.time_slow: np.ndarray = np.arange(self.n_chirps, dtype=np.float64) * self.t_period
        # Full 2D sample times (N_chirps, N_samples)
        self.time_grid: np.ndarray = self.time_slow[:, None] + self.time_fast[None, :]

    @classmethod
    def from_config(cls, cfg: FMCWConfig, carrier_freq: float) -> FMCWWaveform:
        """Build an ``FMCWWaveform`` from a validated ``FMCWConfig`` and carrier frequency."""
        return cls(
            n_chirps=cfg.n_chirps,
            n_samples_per_chirp=cfg.n_samples_per_chirp,
            chirp_slope=cfg.chirp_slope,
            fs=cfg.fs,
            carrier_freq=carrier_freq,
            t_period=cfg.t_period,
            adc_start_time=cfg.adc_start_time,
            tdm_mimo=cfg.tdm_mimo,
            active_tx_mask=cfg.active_tx_mask,
        )

    @property
    def range_resolution(self) -> float:
        """Range bin width ``Delta_R = c / (2 * B)`` in meters."""
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth)

    @property
    def max_unambiguous_range(self) -> float:
        """Maximum unambiguous complex-IF range ``R_max = Fs * c / (2 * S)`` in meters."""
        return (self.fs * SPEED_OF_LIGHT) / (2.0 * self.chirp_slope)

    @property
    def velocity_resolution(self) -> float:
        """Doppler radial velocity bin width ``Delta_v = lambda / (2 * N_chirps * T_period)`` (m/s)."""
        return self.wavelength / (2.0 * self.n_chirps * self.t_period)

    @property
    def max_unambiguous_velocity(self) -> float:
        """Maximum unambiguous radial velocity ``+/- lambda / (4 * T_period)`` (m/s)."""
        return self.wavelength / (4.0 * self.t_period)

    def synthesize_path_chunk(
        self,
        amplitudes: np.ndarray,
        toa: np.ndarray,
        doppler_vel: np.ndarray,
        doppler_acc: np.ndarray,
        *,
        slow_time_offset: float = 0.0,
        slow_time_scale: float = 1.0,
    ) -> np.ndarray:
        """Synthesize baseband IF waveforms for a chunk of ``B`` pre-filtered paths.

        Parameters
        ----------
        amplitudes, toa, doppler_vel, doppler_acc : np.ndarray
            1D arrays of length ``B`` (already filtered to ``toa < T_chirp``).
        slow_time_offset : float
            Additional slow-time start offset in seconds (used for TDM-MIMO Tx interleaving).
        slow_time_scale : float
            Multiplier on ``T_period`` between consecutive chirps of the same Tx (e.g., ``N_tx``
            for TDM-MIMO where each Tx fires once every ``N_tx * T_period``).

        Returns
        -------
        np.ndarray
            Complex IF waveform matrix of shape ``(B, N_chirps * N_samples)``.
        """
        n_c = self.n_chirps
        n_s = self.n_samples_per_chirp

        # Sample times: (1, T) where T = N_chirps * N_samples
        t_slow = self.time_slow * slow_time_scale + slow_time_offset  # (N_chirps,)
        t_full = (t_slow[:, None] + self.time_fast[None, :]).reshape(1, n_c * n_s)
        t_fast = np.broadcast_to(self.time_fast[None, :], (n_c, n_s)).reshape(1, n_c * n_s)
        chirp_idx = np.repeat(np.arange(n_c), n_s).reshape(1, n_c * n_s)

        a = np.asarray(amplitudes, dtype=np.complex128).reshape(-1, 1)
        tau0 = np.asarray(toa, dtype=np.float64).reshape(-1, 1)
        v_d = np.asarray(doppler_vel, dtype=np.float64).reshape(-1, 1)
        a_d = np.asarray(doppler_acc, dtype=np.float64).reshape(-1, 1)

        # Time-varying propagation delay: tau(t) = tau0 + (v_d * t + 0.5 * a_d * t^2) / c
        tau_t = tau0 + (v_d * t_full + 0.5 * a_d * (t_full ** 2)) / SPEED_OF_LIGHT

        # Active chirp echo window: echo arrives after t_fast >= tau0
        in_curr_chirp = t_fast >= tau0
        # Spillover from previous chirp (only possible for chirp_idx > 0 and when tau0 > T_pause)
        in_prev_chirp = (chirp_idx > 0) & (t_fast < (tau0 - self.t_pause))

        # Baseband dechirped IF signal (mixer s_TX * s_RX*):
        # phase = 2*pi * (S * tau(t) * t_fast + (f_0 - 0.5 * S * tau(t)) * tau(t))
        slope = self.chirp_slope
        f0 = self.carrier_freq
        phase1 = 2.0 * np.pi * (slope * tau_t * t_fast + (f0 - 0.5 * slope * tau_t) * tau_t)
        sig = np.exp(1j * phase1) * in_curr_chirp

        if np.any(in_prev_chirp):
            tau_prev = tau_t - self.t_period
            phase2 = 2.0 * np.pi * (
                slope * tau_prev * t_fast + (f0 - 0.5 * slope * tau_prev) * tau_prev
            )
            sig = sig + np.exp(1j * phase2) * in_prev_chirp

        # Conjugate path gain consistent with s_TX * s_RX* mixing
        return np.conj(a) * sig

    def __repr__(self) -> str:
        return (
            f"FMCWWaveform(f_0={self.carrier_freq/1e9:.3g} GHz, "
            f"n_chirps={self.n_chirps}, n_samples={self.n_samples_per_chirp}, "
            f"S={self.chirp_slope/1e12:.3g} THz/s, Fs={self.fs/1e6:.3g} MHz, "
            f"T_chirp={self.t_chirp*1e6:.3g} us, T_period={self.t_period*1e6:.3g} us, "
            f"BW={self.bandwidth/1e6:.3g} MHz)"
        )


class RadarChannel:
    """Chunked FMCW MIMO/SIMO radar channel synthesizer."""

    def __init__(
        self,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        waveform: FMCWWaveform,
        *,
        impairments: RFImpairmentsConfig | None = None,
        min_path_power_db_rel: float | None = None,
        max_num_paths: int | None = None,
        chunk_size: int = 2048,
        dtype: Literal["complex64", "complex128"] = "complex128",
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        self.tx_antenna = tx_antenna
        self.rx_antenna = rx_antenna
        self.waveform = waveform
        self.impairments = impairments
        self.min_path_power_db_rel = min_path_power_db_rel
        self.max_num_paths = max_num_paths
        self.chunk_size = int(chunk_size)
        self.dtype = np.complex64 if dtype == "complex64" else np.complex128
        self.coeffs: np.ndarray | None = None
        self.last_num_paths: int = 0

    def _resolve_active_tx_indices(self) -> np.ndarray:
        n_tx = self.tx_antenna.num_ports
        mask = self.waveform.active_tx_mask
        if mask is None:
            return np.arange(n_tx, dtype=int)
        if len(mask) != n_tx:
            raise ValueError(
                f"active_tx_mask length ({len(mask)}) must match tx_antenna.num_ports ({n_tx})."
            )
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        if idx.size == 0:
            raise ValueError("active_tx_mask must have at least one active Tx port.")
        return idx

    def generate(
        self,
        paths: Paths,
        *,
        rng: np.random.Generator | None = None,
        warn_freq_mismatch: bool = True,
    ) -> np.ndarray:
        """Synthesize the FMCW radar IF cube for ``paths``.

        Parameters
        ----------
        paths : Paths
            Either raw global-frame ``Paths`` (``antenna_applied=False``, in which case
            ``paths.apply_antennas(tx_antenna, rx_antenna)`` is called non-mutatingly)
            or pre-transformed local-frame ``Paths`` (``antenna_applied=True``).
        rng : np.random.Generator | None
            Optional RNG passed to RF impairments (thermal noise / LO phase noise).
        warn_freq_mismatch : bool
            Emit a ``UserWarning`` if ``paths.carrier_freq`` differs from ``waveform.carrier_freq``
            by more than 1% (common when reusing 60 GHz ray-tracing geometry for 77 GHz radar).

        Returns
        -------
        np.ndarray
            Complex radar IF cube with shape ``(N_rx_ports, N_tx_active, N_samples, N_chirps)``.
        """
        if warn_freq_mismatch and abs(paths.carrier_freq - self.waveform.carrier_freq) / self.waveform.carrier_freq > 0.01:
            warnings.warn(
                f"Radar waveform carrier_freq ({self.waveform.carrier_freq/1e9:.3g} GHz) differs "
                f"from ray-tracing paths carrier_freq ({paths.carrier_freq/1e9:.3g} GHz). "
                "Geometric delays/angles/Doppler are evaluated at waveform.carrier_freq while "
                "path powers remain from the ray-tracing frequency.",
                UserWarning,
                stacklevel=2,
            )

        # 1. Apply antenna rotations, FoV, and radiation patterns (non-mutating if raw paths)
        local_paths = (
            paths
            if paths.antenna_applied
            else paths.apply_antennas(self.tx_antenna, self.rx_antenna)
        )

        # 2. Bug #3 fix: filter out-of-window delays & prune weak paths BEFORE steering synthesis
        #    Cutoff is adc_start_time + T_chirp so any path with delay beyond the sampling window
        #    is cleanly excluded from both array responses and waveform generation.
        max_delay = self.waveform.adc_start_time + self.waveform.t_chirp
        filtered = local_paths.filter_delay(max_toa=max_delay, min_toa=0.0)
        if self.min_path_power_db_rel is not None:
            filtered = filtered.prune_by_power(self.min_path_power_db_rel)
        if self.max_num_paths is not None:
            filtered = filtered.top_k(self.max_num_paths)

        self.last_num_paths = filtered.num_paths

        n_rx = self.rx_antenna.num_ports
        active_tx_idx = self._resolve_active_tx_indices()
        n_tx_active = int(active_tx_idx.size)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        total_t = n_c * n_s

        if filtered.num_paths == 0:
            cube = np.zeros((n_rx, n_tx_active, n_s, n_c), dtype=self.dtype)
        else:
            amplitudes, toa = filtered.cir(doppler_shift=False)
            acc = np.zeros((n_rx, n_tx_active, total_t), dtype=np.complex128)

            # 3. Chunked path accumulation: peak memory is O(chunk_size * N_chirps * N_samples)
            for start in range(0, filtered.num_paths, self.chunk_size):
                end = min(start + self.chunk_size, filtered.num_paths)

                a_tx = self.tx_antenna.array_response_vector(
                    filtered.dod_theta[start:end], filtered.dod_phi[start:end]
                )[active_tx_idx, :]  # (N_tx_active, B)
                a_rx = self.rx_antenna.array_response_vector(
                    filtered.doa_theta[start:end], filtered.doa_phi[start:end]
                )  # (N_rx, B)

                if self.waveform.tdm_mimo and n_tx_active > 1:
                    # TDM-MIMO: each active Tx transmits at staggered slow-time offsets
                    for local_tx_i in range(n_tx_active):
                        w_tx = self.waveform.synthesize_path_chunk(
                            amplitudes[start:end],
                            toa[start:end],
                            filtered.doppler_vel[start:end],
                            filtered.doppler_acc[start:end],
                            slow_time_offset=local_tx_i * self.waveform.t_period,
                            slow_time_scale=float(n_tx_active),
                        )  # (B, T)
                        spatial_rx = a_rx * a_tx[local_tx_i : local_tx_i + 1, :]  # (N_rx, B)
                        acc[:, local_tx_i, :] += spatial_rx @ w_tx
                else:
                    w_chunk = self.waveform.synthesize_path_chunk(
                        amplitudes[start:end],
                        toa[start:end],
                        filtered.doppler_vel[start:end],
                        filtered.doppler_acc[start:end],
                    )  # (B, T)
                    # Combined spatial steering matrix: (N_rx * N_tx_active, B)
                    spatial = (a_rx[:, None, :] * a_tx[None, :, :]).reshape(
                        n_rx * n_tx_active, end - start
                    )
                    acc += (spatial @ w_chunk).reshape(n_rx, n_tx_active, total_t)

            # Reshape (N_rx, N_tx_active, N_chirps, N_samples) -> (N_rx, N_tx_active, N_samples, N_chirps)
            cube = np.swapaxes(
                acc.reshape(n_rx, n_tx_active, n_c, n_s), -1, -2
            ).astype(self.dtype, copy=False)

        # 4. Optional physical RF receiver impairments in raw complex IQ domain
        if self.impairments is not None:
            cube = apply_rf_impairments(
                cube,
                self.impairments,
                fs_hz=self.waveform.fs,
                fast_time_axis=-2,
                slow_time_axis=-1,
                rng=rng,
            )

        self.coeffs = cube
        return cube
