"""Vectorized, memory-bounded FMCW radar waveform and MIMO channel generator for DeepVerse.

Fixes legacy 0.x Bugs #2, #3, #4, #6, and Bug #9:
- Bug #2: Slow-time chirp starts use ``T_period`` (active chirp + idle/flyback pause),
  not ``T_chirp``. Setting ``t_period=None`` cleanly defaults to non-stop ``T_period = T_chirp``.
- Bug #3: Delay cutoff ``tau < T_chirp`` (and optional power pruning / top-K) is applied
  to ``Paths`` *before* computing Tx/Rx steering vectors, eliminating shape mismatches.
- Bug #4: Explicit radar ``carrier_freq`` (``f_0``) independent of comm ray-tracing frequency.
- Bug #6: Optional raw-IQ RF impairments (thermal AWGN, IF HPF, LO phase noise, ADC quantization).
- Bug #9: Accumulates ``S_IF = sum_b A_b @ W_b`` over path chunks on NumPy CPU or
  PyTorch CPU/CUDA (with double-precision wrapped phase -> complex64/128 GEMM).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import warnings

import numpy as np

from ..config.schema import FMCWConfig, RadarConfig, RFImpairmentsConfig
from ..physics.antenna import Antenna
from ..physics.backend import (
    BackendName,
    DTypeName,
    cycles_to_wrapped_phase_torch,
    require_torch,
    resolve_backend_and_device,
    torch_dtypes,
)
from ..physics.constants import SPEED_OF_LIGHT
from ..physics.impairments import apply_rf_impairments, apply_rf_impairments_torch
from ..physics.paths import Paths

# Adaptive synthesis chunk memory budgets (bytes)
_TORCH_CHUNK_BUDGET_BYTES: int = 256 * 1024 * 1024
_NUMPY_CHUNK_BUDGET_BYTES: int = 128 * 1024 * 1024
_STATIC_CHUNK_BUDGET_BYTES: int = 64 * 1024 * 1024


def _fmcw_if_cycles(tau: Any, t_fast: Any, slope: float, f0: float) -> Any:
    """Dechirped FMCW IF phase in cycles: ``tau * (S * t_fast + f_0 - 0.5 * S * tau)``."""
    return tau * (slope * t_fast + f0 - 0.5 * slope * tau)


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
        n_tx_tdm: int | None = None,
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
        self._n_tx_tdm_explicit: bool = n_tx_tdm is not None
        if n_tx_tdm is not None:
            if int(n_tx_tdm) < 1:
                raise ValueError(f"n_tx_tdm must be >= 1, got {n_tx_tdm}.")
            self.n_tx_tdm: int = int(n_tx_tdm) if self.tdm_mimo else 1
        elif self.tdm_mimo and self.active_tx_mask is not None:
            self.n_tx_tdm = max(1, int(sum(self.active_tx_mask)))
        else:
            self.n_tx_tdm = 1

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
        self.effective_t_period: float = self.t_period * self.n_tx_tdm
        self.t_frame: float = self.n_chirps * self.effective_t_period
        self.bandwidth: float = self.chirp_slope * self.t_chirp
        self.wavelength: float = SPEED_OF_LIGHT / self.carrier_freq

        # Fast-time sample instants within a single chirp: (N_samples,)
        self.time_fast: np.ndarray = (
            self.adc_start_time + np.arange(self.n_samples_per_chirp, dtype=np.float64) / self.fs
        )
        # Slow-time chirp start instants per Tx (uses effective_t_period for TDM-MIMO): (N_chirps,)
        self.time_slow: np.ndarray = np.arange(self.n_chirps, dtype=np.float64) * self.effective_t_period
        # Full 2D sample times (N_chirps, N_samples)
        self.time_grid: np.ndarray = self.time_slow[:, None] + self.time_fast[None, :]

    @classmethod
    def from_config(
        cls,
        cfg: FMCWConfig,
        carrier_freq: float,
        *,
        n_tx_tdm: int | None = None,
    ) -> FMCWWaveform:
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
            n_tx_tdm=n_tx_tdm,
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
        """Doppler radial velocity bin width ``Delta_v = lambda / (2 * N_chirps * T_eff)`` (m/s)."""
        return self.wavelength / (2.0 * self.n_chirps * self.effective_t_period)

    @property
    def max_unambiguous_velocity(self) -> float:
        """Maximum unambiguous radial velocity ``+/- lambda / (4 * T_eff)`` (m/s)."""
        return self.wavelength / (4.0 * self.effective_t_period)

    def synthesize_path_chunk(
        self,
        amplitudes: np.ndarray,
        toa: np.ndarray,
        doppler_vel: np.ndarray,
        doppler_acc: np.ndarray,
        *,
        slow_time_offset: float = 0.0,
        slow_time_scale: float = 1.0,
        has_prev_chirp_at_zero: bool = False,
        return_split_spillover: bool = False,
    ) -> Any:
        """Synthesize baseband IF waveforms for a chunk of ``B`` pre-filtered paths on NumPy CPU.

        Returns complex IF waveform matrix of shape ``(B, N_chirps * N_samples)``,
        or ``(sig_curr, sig_prev_or_None)`` when ``return_split_spillover=True``.
        """
        n_c = self.n_chirps
        n_s = self.n_samples_per_chirp

        a = np.asarray(amplitudes, dtype=np.complex128).reshape(-1, 1)
        tau0 = np.asarray(toa, dtype=np.float64).reshape(-1, 1)
        if tau0.shape[0] == 0:
            empty = np.empty((0, n_c * n_s), dtype=np.complex128)
            return (empty, None) if return_split_spillover else empty

        v_d = np.asarray(doppler_vel, dtype=np.float64).reshape(-1, 1)
        a_d = np.asarray(doppler_acc, dtype=np.float64).reshape(-1, 1)

        # Sample times: (1, T) where T = N_chirps * N_samples
        t_slow = np.arange(n_c, dtype=np.float64) * (self.t_period * slow_time_scale) + slow_time_offset
        t_full = (t_slow[:, None] + self.time_fast[None, :]).reshape(1, n_c * n_s)
        t_fast = np.broadcast_to(self.time_fast[None, :], (n_c, n_s)).reshape(1, n_c * n_s)
        chirp_idx = np.repeat(np.arange(n_c), n_s).reshape(1, n_c * n_s)

        # Time-varying propagation delay: tau(t) = tau0 + (v_d * t + 0.5 * a_d * t^2) / c
        tau_t = tau0 + (v_d * t_full) / SPEED_OF_LIGHT
        if np.any(a_d != 0.0):
            tau_t = tau_t + (0.5 * a_d * (t_full ** 2)) / SPEED_OF_LIGHT

        # Active chirp echo window: echo arrives after t_fast >= tau0
        in_curr_chirp = t_fast >= tau0

        # Baseband dechirped IF signal (mixer s_TX * s_RX*)
        slope = self.chirp_slope
        f0 = self.carrier_freq
        phase1 = 2.0 * np.pi * _fmcw_if_cycles(tau_t, t_fast, slope, f0)
        sig_curr = np.exp(1j * phase1) * in_curr_chirp

        # Spillover from previous global chirp (possible whenever a prior chirp exists & max(tau0) > T_pause)
        sig_prev: np.ndarray | None = None
        if (n_c > 1 or has_prev_chirp_at_zero) and float(np.max(tau0)) > self.t_pause:
            if has_prev_chirp_at_zero:
                in_prev_chirp = t_fast < (tau0 - self.t_pause)
            else:
                in_prev_chirp = (chirp_idx > 0) & (t_fast < (tau0 - self.t_pause))
            if np.any(in_prev_chirp):
                tau_prev = tau_t - self.t_period
                phase2 = 2.0 * np.pi * _fmcw_if_cycles(tau_prev, t_fast, slope, f0)
                sig_prev = np.exp(1j * phase2) * in_prev_chirp

        a_conj = np.conj(a)
        if return_split_spillover:
            return a_conj * sig_curr, (None if sig_prev is None else a_conj * sig_prev)
        if sig_prev is not None:
            sig_curr = sig_curr + sig_prev
        return a_conj * sig_curr

    def __repr__(self) -> str:
        return (
            f"FMCWWaveform(f_0={self.carrier_freq/1e9:.3g} GHz, "
            f"n_chirps={self.n_chirps}, n_samples={self.n_samples_per_chirp}, "
            f"S={self.chirp_slope/1e12:.3g} THz/s, Fs={self.fs/1e6:.3g} MHz, "
            f"T_chirp={self.t_chirp*1e6:.3g} us, T_period={self.t_period*1e6:.3g} us, "
            f"BW={self.bandwidth/1e6:.3g} MHz)"
        )


class RadarChannel:
    """Chunked FMCW MIMO/SIMO radar channel synthesizer (NumPy CPU or PyTorch CPU/CUDA)."""

    def __init__(
        self,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        waveform: FMCWWaveform,
        *,
        impairments: RFImpairmentsConfig | None = None,
        min_path_power_db_rel: float | None = None,
        max_num_paths: int | None = None,
        chunk_size: int | None = None,
        dtype: DTypeName = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> None:
        self.backend, self.device = resolve_backend_and_device(device=device, backend=backend)
        total_t = int(waveform.n_chirps) * int(waveform.n_samples_per_chirp)
        if chunk_size is None:
            # Memory-bounded adaptive chunk size (~128 MB CPU / ~256 MB PyTorch working set)
            if self.backend == "torch":
                bytes_per_path = max(1, total_t * (24 if dtype == "complex64" else 40))
                resolved_chunk = max(32, min(1024, _TORCH_CHUNK_BUDGET_BYTES // bytes_per_path))
            else:
                bytes_per_path = max(1, total_t * 48)
                resolved_chunk = max(32, min(2048, _NUMPY_CHUNK_BUDGET_BYTES // bytes_per_path))
        else:
            resolved_chunk = int(chunk_size)
        if resolved_chunk < 1:
            raise ValueError(f"chunk_size must be >= 1, got {resolved_chunk}.")

        self.tx_antenna = tx_antenna
        self.rx_antenna = rx_antenna
        self.waveform = waveform
        active_tx_idx = self._resolve_active_tx_indices()
        n_tx_active = int(active_tx_idx.size)
        if n_tx_active > 1 and tx_antenna.phase_sign != rx_antenna.phase_sign:
            raise ValueError(
                f"MIMO RadarChannel requires matching tx_antenna.phase_sign ({tx_antenna.phase_sign}) "
                f"and rx_antenna.phase_sign ({rx_antenna.phase_sign}) across {n_tx_active} active Tx ports."
            )
        if waveform.tdm_mimo and waveform.n_tx_tdm != n_tx_active:
            if waveform._n_tx_tdm_explicit:
                raise ValueError(
                    f"waveform.n_tx_tdm ({waveform.n_tx_tdm}) does not match active Tx count ({n_tx_active})."
                )
            self.waveform = FMCWWaveform(
                n_chirps=waveform.n_chirps,
                n_samples_per_chirp=waveform.n_samples_per_chirp,
                chirp_slope=waveform.chirp_slope,
                fs=waveform.fs,
                carrier_freq=waveform.carrier_freq,
                t_period=waveform.t_period,
                adc_start_time=waveform.adc_start_time,
                tdm_mimo=waveform.tdm_mimo,
                active_tx_mask=waveform.active_tx_mask,
                n_tx_tdm=n_tx_active,
            )

        self.impairments = impairments
        self.min_path_power_db_rel = min_path_power_db_rel
        self.max_num_paths = max_num_paths
        self.chunk_size = resolved_chunk
        self.dtype_name: DTypeName = dtype
        self.dtype = np.complex64 if dtype == "complex64" else np.complex128
        self.coeffs: Any = None
        self.last_num_paths: int = 0

        # Cached PyTorch time grids (populated lazily on first torch call)
        self._torch_cache: dict[tuple[float, float], tuple[Any, Any, Any]] = {}
        self._torch_t_fast_1d: Any = None

    @classmethod
    def from_config(
        cls,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        radar_cfg: RadarConfig,
        carrier_freq: float,
        *,
        chunk_size: int | None = None,
        dtype: DTypeName = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> RadarChannel:
        """Instantiate a ``RadarChannel`` from a validated ``RadarConfig`` and fallback carrier."""
        effective_cf = radar_cfg.carrier_freq if radar_cfg.carrier_freq is not None else carrier_freq
        mask = radar_cfg.fmcw.active_tx_mask
        n_tx_active = int(sum(mask)) if mask is not None else tx_antenna.num_ports
        waveform = FMCWWaveform.from_config(
            radar_cfg.fmcw,
            carrier_freq=effective_cf,
            n_tx_tdm=n_tx_active if radar_cfg.fmcw.tdm_mimo else 1,
        )
        imp = radar_cfg.impairments
        return cls(
            tx_antenna=tx_antenna,
            rx_antenna=rx_antenna,
            waveform=waveform,
            impairments=imp if imp.is_active else None,
            min_path_power_db_rel=radar_cfg.min_path_power_db_rel,
            max_num_paths=radar_cfg.num_paths,
            chunk_size=chunk_size,
            dtype=dtype,
            device=device,
            backend=backend,
        )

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

    def _prepare_filtered_paths(
        self,
        paths: Paths,
        *,
        warn_freq_mismatch: bool,
    ) -> Paths:
        if (
            warn_freq_mismatch
            and abs(paths.carrier_freq - self.waveform.carrier_freq) / self.waveform.carrier_freq > 0.01
        ):
            warnings.warn(
                f"Radar waveform carrier_freq ({self.waveform.carrier_freq/1e9:.3g} GHz) differs "
                f"from ray-tracing paths carrier_freq ({paths.carrier_freq/1e9:.3g} GHz). "
                "Geometric delays/angles/Doppler are evaluated at waveform.carrier_freq while "
                "path powers remain from the ray-tracing frequency.",
                UserWarning,
                stacklevel=3,
            )

        # Bug #3 fix + Perf: drop non-finite & out-of-window delays BEFORE antenna rotation/FoV/pattern!
        max_delay = self.waveform.adc_start_time + self.waveform.t_chirp
        pre_filtered = paths.filter_finite().filter_delay(max_toa=max_delay, min_toa=0.0)
        filtered = (
            pre_filtered
            if pre_filtered.antenna_applied
            else pre_filtered.apply_antennas(self.tx_antenna, self.rx_antenna)
        )
        if self.min_path_power_db_rel is not None:
            filtered = filtered.prune_by_power(self.min_path_power_db_rel)
        if self.max_num_paths is not None:
            filtered = filtered.top_k(self.max_num_paths)
        return filtered

    def _get_torch_time_grids(
        self,
        slow_time_offset: float,
        slow_time_scale: float,
    ) -> tuple[Any, Any, Any]:
        """Cache ``(t_full, t_fast, is_gt_first_chirp)`` on the target PyTorch device."""
        key = (float(slow_time_offset), float(slow_time_scale))
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached

        torch = require_torch()
        dev = torch.device(self.device)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        total_t = n_c * n_s

        t_slow = np.arange(n_c, dtype=np.float64) * (self.waveform.t_period * slow_time_scale) + slow_time_offset
        t_full_np = (t_slow[:, None] + self.waveform.time_fast[None, :]).reshape(1, total_t)
        t_fast_np = np.broadcast_to(self.waveform.time_fast[None, :], (n_c, n_s)).reshape(1, total_t)
        gt_first_np = (np.repeat(np.arange(n_c), n_s) > 0).reshape(1, total_t)

        t_full = torch.as_tensor(t_full_np, dtype=torch.float64, device=dev)
        t_fast = torch.as_tensor(t_fast_np, dtype=torch.float64, device=dev)
        gt_first = torch.as_tensor(gt_first_np, dtype=torch.bool, device=dev)
        self._torch_cache[key] = (t_full, t_fast, gt_first)
        return t_full, t_fast, gt_first

    def _get_torch_t_fast_1d(self) -> Any:
        if self._torch_t_fast_1d is None:
            torch = require_torch()
            self._torch_t_fast_1d = torch.as_tensor(
                self.waveform.time_fast, dtype=torch.float64, device=torch.device(self.device)
            ).reshape(1, -1)
        return self._torch_t_fast_1d

    def _synthesize_chunk_torch(
        self,
        tau0_np: np.ndarray,
        v_d_np: np.ndarray,
        a_d_np: np.ndarray,
        *,
        slow_time_offset: float = 0.0,
        slow_time_scale: float = 1.0,
        has_prev_chirp_at_zero: bool = False,
        return_split_spillover: bool = False,
    ) -> Any:
        """Synthesize unit-amplitude IF waveforms ``(B, T)`` on PyTorch CPU/CUDA with zero CUDA syncs.

        Computes time-varying delay and fractional phase cycles in ``float64`` (eliminating
        float32 phase cancellation at 77 GHz) before generating ``complex64`` or ``complex128``
        phasors via fused ``torch.polar`` for high-throughput cuBLAS/MKL GEMM.
        """
        torch = require_torch()
        dev = torch.device(self.device)
        c_dtype, real_dtype = torch_dtypes(self.dtype_name)

        if len(tau0_np) == 0:
            empty = torch.empty(
                (0, self.waveform.n_chirps * self.waveform.n_samples_per_chirp),
                dtype=c_dtype,
                device=dev,
            )
            return (empty, None) if return_split_spillover else empty

        t_full, t_fast, gt_first = self._get_torch_time_grids(slow_time_offset, slow_time_scale)
        tau0 = torch.as_tensor(tau0_np, dtype=torch.float64, device=dev).reshape(-1, 1)
        v_d = torch.as_tensor(v_d_np, dtype=torch.float64, device=dev).reshape(-1, 1)

        inv_c = 1.0 / SPEED_OF_LIGHT
        tau_t = tau0 + (v_d * inv_c) * t_full
        # CPU check avoids GPU->CPU synchronization stall!
        if np.any(a_d_np != 0.0):
            a_d = torch.as_tensor(a_d_np, dtype=torch.float64, device=dev).reshape(-1, 1)
            tau_t = tau_t + (0.5 * inv_c * a_d) * (t_full * t_full)

        slope = self.waveform.chirp_slope
        f0 = self.waveform.carrier_freq

        # Exact float64 phase: wrap fractional cycles only when downcasting to float32
        phase1 = cycles_to_wrapped_phase_torch(
            _fmcw_if_cycles(tau_t, t_fast, slope, f0), real_dtype
        )
        in_curr = (t_fast >= tau0).to(real_dtype)
        sig_curr = torch.polar(in_curr, phase1)

        # Synthesize spillover ONLY for paths that actually exceed t_pause (zero GPU syncs)
        spill_payload: tuple[np.ndarray, Any] | None = None
        idx_t: Any = None
        if self.waveform.n_chirps > 1 or has_prev_chirp_at_zero:
            spill_idx = np.flatnonzero(tau0_np > self.waveform.t_pause)
            if spill_idx.size > 0:
                idx_t = torch.as_tensor(spill_idx, dtype=torch.long, device=dev)
                tau0_sp = tau0.index_select(0, idx_t)
                tau_t_sp = tau_t.index_select(0, idx_t)
                if has_prev_chirp_at_zero:
                    in_prev_mask = t_fast < (tau0_sp - self.waveform.t_pause)
                else:
                    in_prev_mask = gt_first & (t_fast < (tau0_sp - self.waveform.t_pause))
                tau_prev = tau_t_sp - self.waveform.t_period
                phase2 = cycles_to_wrapped_phase_torch(
                    _fmcw_if_cycles(tau_prev, t_fast, slope, f0), real_dtype
                )
                sig_prev_sub = torch.polar(in_prev_mask.to(real_dtype), phase2)
                spill_payload = (spill_idx, sig_prev_sub)

        if return_split_spillover:
            return sig_curr, spill_payload
        if spill_payload is not None and idx_t is not None:
            _, sig_prev_sub = spill_payload
            sig_curr.index_add_(0, idx_t, sig_prev_sub)
        return sig_curr

    def _synthesize_static_numpy(
        self,
        filtered: Paths,
        a_conj_all: np.ndarray,
        toa: np.ndarray,
        static_idx: np.ndarray,
        active_tx_idx: np.ndarray,
        acc_4d: np.ndarray,
    ) -> None:
        """Fast 1D fast-time synthesis for static paths (v_d=0, a_d=0), broadcast across chirps."""
        n_rx = self.rx_antenna.num_ports
        n_tx_active = int(active_tx_idx.size)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        is_tdm = self.waveform.tdm_mimo and n_tx_active > 1
        slope = self.waveform.chirp_slope
        f0 = self.waveform.carrier_freq
        t_fast = self.waveform.time_fast[None, :]  # (1, N_s)
        t_pause = self.waveform.t_pause
        t_period = self.waveform.t_period
        can_spill = n_c > 1 or is_tdm

        static_chunk = max(
            self.chunk_size, min(4096, max(1, _STATIC_CHUNK_BUDGET_BYTES // max(1, n_s * 48)))
        )
        curr_acc = np.zeros((n_rx, n_tx_active, n_s), dtype=np.complex128)
        prev_acc: np.ndarray | None = None

        for start in range(0, static_idx.size, static_chunk):
            c_idx = static_idx[start : start + static_chunk]
            a_tx = self.tx_antenna.array_response_vector(
                filtered.dod_theta[c_idx], filtered.dod_phi[c_idx]
            )[active_tx_idx, :]  # (N_tx, B)
            a_rx = self.rx_antenna.array_response_vector(
                filtered.doa_theta[c_idx], filtered.doa_phi[c_idx]
            )  # (N_rx, B)
            a_conj = a_conj_all[c_idx]  # (B,)
            tau0 = toa[c_idx][:, None]  # (B, 1)

            phase1 = 2.0 * np.pi * _fmcw_if_cycles(tau0, t_fast, slope, f0)
            w_curr = np.exp(1j * phase1) * (t_fast >= tau0)  # (B, N_s)
            spatial = ((a_rx[:, None, :] * a_tx[None, :, :]) * a_conj[None, None, :]).reshape(
                n_rx * n_tx_active, c_idx.size
            )
            curr_acc += (spatial @ w_curr).reshape(n_rx, n_tx_active, n_s)

            if can_spill:
                sp_local = np.flatnonzero(toa[c_idx] > t_pause)
                if sp_local.size > 0:
                    if prev_acc is None:
                        prev_acc = np.zeros((n_rx, n_tx_active, n_s), dtype=np.complex128)
                    tau_sp = toa[c_idx[sp_local]][:, None]
                    in_prev = t_fast < (tau_sp - t_pause)
                    tau_prev = tau_sp - t_period
                    phase2 = 2.0 * np.pi * _fmcw_if_cycles(tau_prev, t_fast, slope, f0)
                    w_prev = np.exp(1j * phase2) * in_prev  # (B_sp, N_s)
                    if is_tdm:
                        for local_tx_i in range(n_tx_active):
                            prev_tx_i = (local_tx_i - 1) % n_tx_active
                            sp_mat = (
                                a_rx[:, sp_local] * a_tx[prev_tx_i : prev_tx_i + 1, sp_local]
                            ) * a_conj[sp_local][None, :]
                            prev_acc[:, local_tx_i, :] += sp_mat @ w_prev
                    else:
                        sp_mat = (
                            (a_rx[:, None, sp_local] * a_tx[None, :, sp_local])
                            * a_conj[sp_local][None, None, :]
                        ).reshape(n_rx * n_tx_active, sp_local.size)
                        prev_acc += (sp_mat @ w_prev).reshape(n_rx, n_tx_active, n_s)

        acc_4d += curr_acc[:, :, None, :]
        if prev_acc is not None:
            if is_tdm:
                if n_c > 1:
                    acc_4d[:, 0, 1:, :] += prev_acc[:, 0, None, :]
                acc_4d[:, 1:, :, :] += prev_acc[:, 1:, None, :]
            elif n_c > 1:
                acc_4d[:, :, 1:, :] += prev_acc[:, :, None, :]

    def _synthesize_static_torch(
        self,
        filtered: Paths,
        a_conj_all: np.ndarray,
        toa: np.ndarray,
        static_idx: np.ndarray,
        active_tx_idx: np.ndarray,
        acc_4d: Any,
    ) -> None:
        """Fast 1D fast-time static-path synthesis on PyTorch CPU/CUDA, broadcast across chirps."""
        torch = require_torch()
        dev = torch.device(self.device)
        c_dtype, real_dtype = torch_dtypes(self.dtype_name)

        n_rx = self.rx_antenna.num_ports
        n_tx_active = int(active_tx_idx.size)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        is_tdm = self.waveform.tdm_mimo and n_tx_active > 1
        slope = self.waveform.chirp_slope
        f0 = self.waveform.carrier_freq
        t_fast = self._get_torch_t_fast_1d()  # (1, N_s) float64
        t_pause = self.waveform.t_pause
        t_period = self.waveform.t_period
        can_spill = n_c > 1 or is_tdm

        static_chunk = max(
            self.chunk_size, min(4096, max(1, _STATIC_CHUNK_BUDGET_BYTES // max(1, n_s * 32)))
        )
        curr_acc = torch.zeros((n_rx, n_tx_active, n_s), dtype=c_dtype, device=dev)
        prev_acc: Any = None

        for start in range(0, static_idx.size, static_chunk):
            c_idx = static_idx[start : start + static_chunk]
            a_tx = self.tx_antenna.array_response_vector(
                filtered.dod_theta[c_idx], filtered.dod_phi[c_idx]
            )[active_tx_idx, :]
            a_rx = self.rx_antenna.array_response_vector(
                filtered.doa_theta[c_idx], filtered.doa_phi[c_idx]
            )
            a_conj = a_conj_all[c_idx]
            tau0_t = torch.as_tensor(toa[c_idx], dtype=torch.float64, device=dev).reshape(-1, 1)

            phase1 = cycles_to_wrapped_phase_torch(
                _fmcw_if_cycles(tau0_t, t_fast, slope, f0), real_dtype
            )
            w_curr = torch.polar((t_fast >= tau0_t).to(real_dtype), phase1)  # (B, N_s)

            spatial_np = (
                (a_rx[:, None, :] * a_tx[None, :, :]) * a_conj[None, None, :]
            ).reshape(n_rx * n_tx_active, c_idx.size)
            spatial_t = torch.as_tensor(spatial_np, dtype=c_dtype, device=dev)
            curr_acc.view(n_rx * n_tx_active, n_s).addmm_(spatial_t, w_curr)

            if can_spill:
                sp_local = np.flatnonzero(toa[c_idx] > t_pause)
                if sp_local.size > 0:
                    if prev_acc is None:
                        prev_acc = torch.zeros((n_rx, n_tx_active, n_s), dtype=c_dtype, device=dev)
                    tau_sp_t = torch.as_tensor(
                        toa[c_idx[sp_local]], dtype=torch.float64, device=dev
                    ).reshape(-1, 1)
                    tau_prev_t = tau_sp_t - t_period
                    phase2 = cycles_to_wrapped_phase_torch(
                        _fmcw_if_cycles(tau_prev_t, t_fast, slope, f0), real_dtype
                    )
                    w_prev = torch.polar((t_fast < (tau_sp_t - t_pause)).to(real_dtype), phase2)
                    if is_tdm:
                        for local_tx_i in range(n_tx_active):
                            prev_tx_i = (local_tx_i - 1) % n_tx_active
                            sp_np = (
                                a_rx[:, sp_local] * a_tx[prev_tx_i : prev_tx_i + 1, sp_local]
                            ) * a_conj[sp_local][None, :]
                            prev_acc[:, local_tx_i, :].addmm_(
                                torch.as_tensor(sp_np, dtype=c_dtype, device=dev), w_prev
                            )
                    else:
                        sp_np = (
                            (a_rx[:, None, sp_local] * a_tx[None, :, sp_local])
                            * a_conj[sp_local][None, None, :]
                        ).reshape(n_rx * n_tx_active, sp_local.size)
                        prev_acc.view(n_rx * n_tx_active, n_s).addmm_(
                            torch.as_tensor(sp_np, dtype=c_dtype, device=dev), w_prev
                        )

        acc_4d.add_(curr_acc.unsqueeze(2))
        if prev_acc is not None:
            if is_tdm:
                if n_c > 1:
                    acc_4d[:, 0, 1:, :].add_(prev_acc[:, 0, :].unsqueeze(1))
                acc_4d[:, 1:, :, :].add_(prev_acc[:, 1:, :].unsqueeze(2))
            elif n_c > 1:
                acc_4d[:, :, 1:, :].add_(prev_acc.unsqueeze(2))

    def _generate_numpy(
        self,
        filtered: Paths,
        active_tx_idx: np.ndarray,
    ) -> np.ndarray:
        n_rx = self.rx_antenna.num_ports
        n_tx_active = int(active_tx_idx.size)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        total_t = n_c * n_s

        if filtered.num_paths == 0:
            return np.zeros((n_rx, n_tx_active, n_s, n_c), dtype=self.dtype)

        amplitudes, toa = filtered.cir(doppler_shift=False)
        a_conj_all = np.conj(amplitudes)
        acc = np.zeros((n_rx, n_tx_active, total_t), dtype=np.complex128)
        acc_4d = acc.reshape(n_rx, n_tx_active, n_c, n_s)

        is_static = (filtered.doppler_vel == 0.0) & (filtered.doppler_acc == 0.0)
        static_idx = np.flatnonzero(is_static)
        dyn_idx = np.flatnonzero(~is_static)

        if static_idx.size > 0:
            self._synthesize_static_numpy(
                filtered, a_conj_all, toa, static_idx, active_tx_idx, acc_4d
            )

        ones_amp = np.ones(1, dtype=np.complex128)
        for start in range(0, dyn_idx.size, self.chunk_size):
            c_idx = dyn_idx[start : start + self.chunk_size]
            b = int(c_idx.size)

            a_tx = self.tx_antenna.array_response_vector(
                filtered.dod_theta[c_idx], filtered.dod_phi[c_idx]
            )[active_tx_idx, :]  # (N_tx_active, B)
            a_rx = self.rx_antenna.array_response_vector(
                filtered.doa_theta[c_idx], filtered.doa_phi[c_idx]
            )  # (N_rx, B)
            a_conj = a_conj_all[c_idx]
            unit_amp = np.broadcast_to(ones_amp, (b,))

            if self.waveform.tdm_mimo and n_tx_active > 1:
                for local_tx_i in range(n_tx_active):
                    w_curr, w_prev = self.waveform.synthesize_path_chunk(
                        unit_amp,
                        toa[c_idx],
                        filtered.doppler_vel[c_idx],
                        filtered.doppler_acc[c_idx],
                        slow_time_offset=local_tx_i * self.waveform.t_period,
                        slow_time_scale=float(n_tx_active),
                        has_prev_chirp_at_zero=(local_tx_i > 0),
                        return_split_spillover=True,
                    )
                    spatial_rx = (a_rx * a_tx[local_tx_i : local_tx_i + 1, :]) * a_conj[None, :]
                    acc[:, local_tx_i, :] += spatial_rx @ w_curr
                    if w_prev is not None:
                        prev_tx_i = (local_tx_i - 1) % n_tx_active
                        spatial_prev = (
                            a_rx * a_tx[prev_tx_i : prev_tx_i + 1, :]
                        ) * a_conj[None, :]
                        acc[:, local_tx_i, :] += spatial_prev @ w_prev
            else:
                w_chunk = self.waveform.synthesize_path_chunk(
                    unit_amp,
                    toa[c_idx],
                    filtered.doppler_vel[c_idx],
                    filtered.doppler_acc[c_idx],
                )
                spatial = (
                    (a_rx[:, None, :] * a_tx[None, :, :]) * a_conj[None, None, :]
                ).reshape(n_rx * n_tx_active, b)
                acc += (spatial @ w_chunk).reshape(n_rx, n_tx_active, total_t)

        return np.ascontiguousarray(np.swapaxes(acc_4d, -1, -2), dtype=self.dtype)

    def _generate_torch(
        self,
        filtered: Paths,
        active_tx_idx: np.ndarray,
    ) -> Any:
        torch = require_torch()
        dev = torch.device(self.device)
        c_dtype, _ = torch_dtypes(self.dtype_name)

        n_rx = self.rx_antenna.num_ports
        n_tx_active = int(active_tx_idx.size)
        n_c = self.waveform.n_chirps
        n_s = self.waveform.n_samples_per_chirp
        total_t = n_c * n_s

        if filtered.num_paths == 0:
            return torch.zeros((n_rx, n_tx_active, n_s, n_c), dtype=c_dtype, device=dev)

        amplitudes, toa = filtered.cir(doppler_shift=False)
        a_conj_all = np.conj(amplitudes)

        is_static = (filtered.doppler_vel == 0.0) & (filtered.doppler_acc == 0.0)
        static_idx = np.flatnonzero(is_static)
        dyn_idx = np.flatnonzero(~is_static)

        with torch.no_grad():
            acc = torch.zeros((n_rx, n_tx_active, total_t), dtype=c_dtype, device=dev)
            acc_4d = acc.view(n_rx, n_tx_active, n_c, n_s)

            if static_idx.size > 0:
                self._synthesize_static_torch(
                    filtered, a_conj_all, toa, static_idx, active_tx_idx, acc_4d
                )

            for start in range(0, dyn_idx.size, self.chunk_size):
                c_idx = dyn_idx[start : start + self.chunk_size]
                b = int(c_idx.size)

                a_tx = self.tx_antenna.array_response_vector(
                    filtered.dod_theta[c_idx], filtered.dod_phi[c_idx]
                )[active_tx_idx, :]  # (N_tx_active, B)
                a_rx = self.rx_antenna.array_response_vector(
                    filtered.doa_theta[c_idx], filtered.doa_phi[c_idx]
                )  # (N_rx, B)
                a_conj = a_conj_all[c_idx]  # (B,)

                if self.waveform.tdm_mimo and n_tx_active > 1:
                    for local_tx_i in range(n_tx_active):
                        w_curr, spill_payload = self._synthesize_chunk_torch(
                            toa[c_idx],
                            filtered.doppler_vel[c_idx],
                            filtered.doppler_acc[c_idx],
                            slow_time_offset=local_tx_i * self.waveform.t_period,
                            slow_time_scale=float(n_tx_active),
                            has_prev_chirp_at_zero=(local_tx_i > 0),
                            return_split_spillover=True,
                        )
                        spatial_np = (a_rx * a_tx[local_tx_i : local_tx_i + 1, :]) * a_conj[None, :]
                        spatial_t = torch.as_tensor(spatial_np, dtype=c_dtype, device=dev)
                        acc[:, local_tx_i, :].addmm_(spatial_t, w_curr)
                        if spill_payload is not None:
                            sp_local, w_prev_sub = spill_payload
                            prev_tx_i = (local_tx_i - 1) % n_tx_active
                            spatial_prev_np = (
                                a_rx[:, sp_local] * a_tx[prev_tx_i : prev_tx_i + 1, sp_local]
                            ) * a_conj[sp_local][None, :]
                            spatial_prev_t = torch.as_tensor(
                                spatial_prev_np, dtype=c_dtype, device=dev
                            )
                            acc[:, local_tx_i, :].addmm_(spatial_prev_t, w_prev_sub)
                else:
                    w_chunk = self._synthesize_chunk_torch(
                        toa[c_idx],
                        filtered.doppler_vel[c_idx],
                        filtered.doppler_acc[c_idx],
                    )  # (B, T)
                    spatial_np = (
                        (a_rx[:, None, :] * a_tx[None, :, :]) * a_conj[None, None, :]
                    ).reshape(n_rx * n_tx_active, b)
                    spatial_t = torch.as_tensor(spatial_np, dtype=c_dtype, device=dev)
                    acc.view(n_rx * n_tx_active, total_t).addmm_(spatial_t, w_chunk)

            # (N_rx, N_tx_active, N_chirps, N_samples) -> (N_rx, N_tx_active, N_samples, N_chirps)
            return acc_4d.transpose(-1, -2).contiguous()

    def generate(
        self,
        paths: Paths,
        *,
        rng: np.random.Generator | None = None,
        warn_freq_mismatch: bool = True,
        return_torch: bool = False,
        store_coeffs: bool = True,
    ) -> Any:
        """Synthesize the FMCW radar IF cube for ``paths``.

        Returns
        -------
        np.ndarray | torch.Tensor
            Complex radar IF cube with shape ``(N_rx_ports, N_tx_active, N_samples, N_chirps)``.
        """
        filtered = self._prepare_filtered_paths(paths, warn_freq_mismatch=warn_freq_mismatch)
        self.last_num_paths = filtered.num_paths
        active_tx_idx = self._resolve_active_tx_indices()

        if self.backend == "torch":
            cube_t = self._generate_torch(filtered, active_tx_idx)
            if self.impairments is not None:
                cube_t = apply_rf_impairments_torch(
                    cube_t,
                    self.impairments,
                    fs_hz=self.waveform.fs,
                    fast_time_axis=-2,
                    slow_time_axis=-1,
                    rng=rng,
                )

            if return_torch:
                if store_coeffs:
                    self.coeffs = cube_t
                return cube_t
            cube_np = cube_t.detach().cpu().numpy()
            if store_coeffs:
                self.coeffs = cube_np
            return cube_np

        cube = self._generate_numpy(filtered, active_tx_idx)
        if self.impairments is not None:
            cube = apply_rf_impairments(
                cube,
                self.impairments,
                fs_hz=self.waveform.fs,
                fast_time_axis=-2,
                slow_time_axis=-1,
                rng=rng,
            )

        if return_torch:
            torch = require_torch()
            cube_t = torch.as_tensor(cube)
            if store_coeffs:
                self.coeffs = cube_t
            return cube_t
        if store_coeffs:
            self.coeffs = cube
        return cube

    def generate_batch(
        self,
        paths_list: Sequence[Paths],
        *,
        rng: np.random.Generator | None = None,
        warn_freq_mismatch: bool = True,
        return_torch: bool = False,
    ) -> Any:
        """Synthesize a batch of scenes, keeping waveform grids resident on GPU and warning once.

        Returns
        -------
        np.ndarray | torch.Tensor
            Stacked complex radar cubes of shape ``(B, N_rx_ports, N_tx_active, N_samples, N_chirps)``.
        """
        if len(paths_list) == 0:
            n_rx = self.rx_antenna.num_ports
            n_tx = int(self._resolve_active_tx_indices().size)
            shape = (0, n_rx, n_tx, self.waveform.n_samples_per_chirp, self.waveform.n_chirps)
            if return_torch:
                torch = require_torch()
                c_dtype, _ = torch_dtypes(self.dtype_name)
                return torch.empty(shape, dtype=c_dtype, device=self.device)
            return np.empty(shape, dtype=self.dtype)

        batch_rng = rng
        if batch_rng is None and self.impairments is not None and self.impairments.seed is not None:
            batch_rng = np.random.default_rng(self.impairments.seed)

        results = []
        warned = False
        for paths in paths_list:
            do_warn = warn_freq_mismatch and not warned
            cube = self.generate(
                paths,
                rng=batch_rng,
                warn_freq_mismatch=do_warn,
                return_torch=return_torch,
            )
            if do_warn:
                warned = True
            results.append(cube)

        if return_torch:
            torch = require_torch()
            return torch.stack(results, dim=0)
        return np.stack(results, axis=0)

    def __repr__(self) -> str:
        n_tx = int(self._resolve_active_tx_indices().size)
        return (
            f"RadarChannel(f_0={self.waveform.carrier_freq/1e9:.3g} GHz, "
            f"rx={self.rx_antenna.num_ports}, tx={n_tx}, "
            f"cube=({self.waveform.n_samples_per_chirp}x{self.waveform.n_chirps}), "
            f"device={self.device!r}, backend={self.backend!r}, dtype={self.dtype_name!r})"
        )
