"""Vectorized OFDM MIMO communication channel synthesizer for DeepVerse.

Improvements over legacy 0.x ``wireless/Channel.py``:
- Uses fixed ``Paths.wavelength = c / f_0`` for Doppler phase shifts (Bug #1 fixed).
- Non-mutating ``paths.apply_antennas()`` supports element radiation patterns and
  hardware elevation sub-array combining (e.g., 16x4 UPA -> 16 azimuth ports).
- Cleanly returns a zero-filled tensor when a link has 0 active paths (instead of ``None``).
- Optional physical RF impairments (AWGN, LO phase noise) via ``RFImpairmentsConfig``.
- Supports NumPy CPU (default) and optional PyTorch CPU/CUDA via ``device`` & ``backend``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import warnings

import numpy as np

from ..config.schema import CommConfig, RFImpairmentsConfig
from ..physics.antenna import Antenna
from ..physics.backend import (
    BackendName,
    DTypeName,
    cycles_to_wrapped_phase_torch,
    require_torch,
    resolve_backend_and_device,
    torch_dtypes,
)
from ..physics.impairments import apply_rf_impairments, apply_rf_impairments_torch
from ..physics.paths import Paths


def ofdm_subcarrier_frequencies(
    bandwidth_hz: float,
    selected_subcarriers: Sequence[int] | np.ndarray | None,
    total_subcarriers: int,
    *,
    centered: bool = False,
) -> np.ndarray:
    """Compute baseband frequencies (Hz) of the selected OFDM subcarriers.

    Parameters
    ----------
    bandwidth_hz : float
        Total OFDM bandwidth in Hz.
    selected_subcarriers : Sequence[int] | np.ndarray | None
        Subcarrier indices in ``[0, total_subcarriers)``. If ``None``, selects all subcarriers.
    total_subcarriers : int
        Total FFT size / number of subcarriers ``K``.
    centered : bool
        If True, shifts indices by ``-floor(K / 2)`` to center around DC;
        False matches legacy 0.x indexing ``k * (B / K)``.
    """
    if bandwidth_hz <= 0:
        raise ValueError(f"bandwidth_hz must be > 0, got {bandwidth_hz}.")
    if total_subcarriers < 1:
        raise ValueError(f"total_subcarriers must be >= 1, got {total_subcarriers}.")

    if selected_subcarriers is None:
        idx = np.arange(total_subcarriers, dtype=np.float64)
    else:
        idx = np.asarray(selected_subcarriers, dtype=np.float64).reshape(-1)
        if idx.size == 0:
            raise ValueError("selected_subcarriers must be non-empty.")

    if centered:
        idx = idx - np.floor(total_subcarriers / 2.0)

    subcarrier_spacing = float(bandwidth_hz) / float(total_subcarriers)
    return subcarrier_spacing * idx


class OFDMChannel:
    """Vectorized frequency-domain OFDM MIMO channel generator (NumPy CPU or PyTorch CPU/CUDA)."""

    def __init__(
        self,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        *,
        carrier_freq: float,
        bandwidth_hz: float,
        total_subcarriers: int = 512,
        selected_subcarriers: Sequence[int] | np.ndarray | None = None,
        doppler_shift: bool = True,
        centered_subcarriers: bool = False,
        max_num_paths: int | None = None,
        impairments: RFImpairmentsConfig | None = None,
        dtype: DTypeName = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> None:
        if carrier_freq <= 0:
            raise ValueError(f"carrier_freq must be > 0 Hz, got {carrier_freq}.")
        if impairments is not None and impairments.if_hpf_cutoff_hz is not None:
            raise ValueError(
                "if_hpf_cutoff_hz is a time-domain analog filter and cannot be applied to "
                "frequency-domain OFDM subcarriers."
            )
        self.backend, self.device = resolve_backend_and_device(device=device, backend=backend)
        self.tx_antenna = tx_antenna
        self.rx_antenna = rx_antenna
        self.carrier_freq = float(carrier_freq)
        self.bandwidth_hz = float(bandwidth_hz)
        self.total_subcarriers = int(total_subcarriers)
        self.selected_subcarriers = (
            np.arange(self.total_subcarriers, dtype=int)
            if selected_subcarriers is None
            else np.asarray(selected_subcarriers, dtype=int).reshape(-1)
        )
        self.doppler_shift = bool(doppler_shift)
        self.centered_subcarriers = bool(centered_subcarriers)
        self.max_num_paths = max_num_paths
        self.impairments = impairments
        self.dtype_name: DTypeName = dtype
        self.dtype = np.complex64 if dtype == "complex64" else np.complex128

        self.subcarrier_freqs: np.ndarray = ofdm_subcarrier_frequencies(
            bandwidth_hz=self.bandwidth_hz,
            selected_subcarriers=self.selected_subcarriers,
            total_subcarriers=self.total_subcarriers,
            centered=self.centered_subcarriers,
        )
        self.coeffs: Any = None
        self.last_num_paths: int = 0
        self._torch_sc_freqs: Any = None

    @classmethod
    def from_config(
        cls,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        comm_cfg: CommConfig,
        carrier_freq: float,
        *,
        dtype: DTypeName = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> OFDMChannel:
        """Instantiate an ``OFDMChannel`` from a validated ``CommConfig``."""
        if comm_cfg.ofdm.rx_filter:
            warnings.warn(
                "OFDMConfig.rx_filter=True is currently a metadata flag and does not apply "
                "a time-domain receiver pulse-shaping filter in OFDMChannel.",
                UserWarning,
                stacklevel=2,
            )
        effective_cf = comm_cfg.carrier_freq if comm_cfg.carrier_freq is not None else carrier_freq
        imp = comm_cfg.impairments
        return cls(
            tx_antenna=tx_antenna,
            rx_antenna=rx_antenna,
            carrier_freq=effective_cf,
            bandwidth_hz=comm_cfg.ofdm.bandwidth_hz,
            total_subcarriers=comm_cfg.ofdm.subcarriers,
            selected_subcarriers=comm_cfg.ofdm.selected_subcarriers,
            doppler_shift=comm_cfg.enable_doppler,
            centered_subcarriers=comm_cfg.ofdm.centered_subcarriers,
            max_num_paths=comm_cfg.num_paths,
            impairments=imp if imp.is_active else None,
            dtype=dtype,
            device=device,
            backend=backend,
        )

    def _generate_torch(
        self,
        local_paths: Paths,
        time_offset: float | None,
    ) -> Any:
        torch = require_torch()
        dev = torch.device(self.device)
        c_dtype, real_dtype = torch_dtypes(self.dtype_name)

        n_rx = self.rx_antenna.num_ports
        n_tx = self.tx_antenna.num_ports
        n_sc = int(self.subcarrier_freqs.shape[0])

        if local_paths.num_paths == 0:
            return torch.zeros((n_rx, n_tx, n_sc), dtype=c_dtype, device=dev)

        if self._torch_sc_freqs is None:
            self._torch_sc_freqs = torch.as_tensor(
                self.subcarrier_freqs, dtype=torch.float64, device=dev
            ).reshape(1, -1)

        a_tx = self.tx_antenna.array_response_vector(local_paths.dod_theta, local_paths.dod_phi)
        a_rx = self.rx_antenna.array_response_vector(local_paths.doa_theta, local_paths.doa_phi)
        eval_paths = (
            local_paths
            if local_paths.carrier_freq == self.carrier_freq
            else local_paths.with_carrier_freq(self.carrier_freq)
        )
        a, tau = eval_paths.cir(doppler_shift=self.doppler_shift, time_offset=time_offset)
        scale = 1.0 / np.sqrt(self.total_subcarriers)

        # Fold path amplitude and 1/sqrt(K) into tiny spatial matrix (N_rx * N_tx, P)
        spatial_np = (
            (a_rx[:, None, :] * a_tx[None, :, :]) * (a * scale)[None, None, :]
        ).reshape(n_rx * n_tx, local_paths.num_paths)

        with torch.no_grad():
            spatial_t = torch.as_tensor(spatial_np, dtype=c_dtype, device=dev)
            tau_t = torch.as_tensor(tau, dtype=torch.float64, device=dev).reshape(-1, 1)
            phase = cycles_to_wrapped_phase_torch(-(tau_t * self._torch_sc_freqs), real_dtype)
            freq_phase = torch.polar(torch.ones_like(phase), phase)
            return (spatial_t @ freq_phase).view(n_rx, n_tx, n_sc).contiguous()

    def generate(
        self,
        paths: Paths,
        *,
        time_offset: float | None = None,
        rng: np.random.Generator | None = None,
        return_torch: bool = False,
        store_coeffs: bool = True,
    ) -> Any:
        """Synthesize the MIMO OFDM channel tensor ``H`` of shape ``(N_rx_ports, N_tx_ports, K_sel)``."""
        if self.impairments is not None and self.impairments.if_hpf_cutoff_hz is not None:
            raise ValueError(
                "if_hpf_cutoff_hz is a time-domain analog filter and cannot be applied to "
                "frequency-domain OFDM subcarriers."
            )

        clean_paths = paths.filter_finite()
        local_paths = (
            clean_paths
            if clean_paths.antenna_applied
            else clean_paths.apply_antennas(self.tx_antenna, self.rx_antenna)
        )
        if self.max_num_paths is not None:
            local_paths = local_paths.top_k(self.max_num_paths)

        self.last_num_paths = local_paths.num_paths
        n_rx = self.rx_antenna.num_ports
        n_tx = self.tx_antenna.num_ports
        n_sc = int(self.subcarrier_freqs.shape[0])
        subcarrier_bw = self.bandwidth_hz / float(self.total_subcarriers)

        if self.backend == "torch":
            ch_t = self._generate_torch(local_paths, time_offset=time_offset)
            if self.impairments is not None:
                ch_t = apply_rf_impairments_torch(
                    ch_t,
                    self.impairments,
                    fs_hz=subcarrier_bw,
                    fast_time_axis=-1,
                    slow_time_axis=None,
                    rng=rng,
                )

            if return_torch:
                if store_coeffs:
                    self.coeffs = ch_t
                return ch_t
            ch_np = ch_t.detach().cpu().numpy()
            if store_coeffs:
                self.coeffs = ch_np
            return ch_np

        if local_paths.num_paths == 0:
            channel = np.zeros((n_rx, n_tx, n_sc), dtype=self.dtype)
        else:
            a_tx = self.tx_antenna.array_response_vector(
                local_paths.dod_theta, local_paths.dod_phi
            )
            a_rx = self.rx_antenna.array_response_vector(
                local_paths.doa_theta, local_paths.doa_phi
            )
            spatial = (a_rx[:, None, :] * a_tx[None, :, :]).reshape(
                n_rx * n_tx, local_paths.num_paths
            )
            eval_paths = (
                local_paths
                if local_paths.carrier_freq == self.carrier_freq
                else local_paths.with_carrier_freq(self.carrier_freq)
            )
            a, tau = eval_paths.cir(
                doppler_shift=self.doppler_shift,
                time_offset=time_offset,
            )
            freq_phase = np.exp(
                -1j * 2.0 * np.pi * tau[:, None] * self.subcarrier_freqs[None, :]
            )
            path_freq = (a[:, None] * freq_phase) / np.sqrt(self.total_subcarriers)
            channel = (spatial @ path_freq).reshape(n_rx, n_tx, n_sc).astype(self.dtype, copy=False)

        if self.impairments is not None:
            channel = apply_rf_impairments(
                channel,
                self.impairments,
                fs_hz=subcarrier_bw,
                fast_time_axis=-1,
                slow_time_axis=None,
                rng=rng,
            )

        if return_torch:
            torch = require_torch()
            ch_t = torch.as_tensor(channel)
            if store_coeffs:
                self.coeffs = ch_t
            return ch_t
        if store_coeffs:
            self.coeffs = channel
        return channel

    def generate_batch(
        self,
        paths_list: Sequence[Paths],
        *,
        time_offset: float | None = None,
        rng: np.random.Generator | None = None,
        return_torch: bool = False,
    ) -> Any:
        """Synthesize a batch of OFDM MIMO channels of shape ``(B, N_rx_ports, N_tx_ports, K_sel)``."""
        if len(paths_list) == 0:
            shape = (0, self.rx_antenna.num_ports, self.tx_antenna.num_ports, int(self.subcarrier_freqs.shape[0]))
            if return_torch:
                torch = require_torch()
                c_dtype, _ = torch_dtypes(self.dtype_name)
                return torch.empty(shape, dtype=c_dtype, device=self.device)
            return np.empty(shape, dtype=self.dtype)

        batch_rng = rng
        if batch_rng is None and self.impairments is not None and self.impairments.seed is not None:
            batch_rng = np.random.default_rng(self.impairments.seed)

        results = [
            self.generate(p, time_offset=time_offset, rng=batch_rng, return_torch=return_torch)
            for p in paths_list
        ]
        if return_torch:
            torch = require_torch()
            return torch.stack(results, dim=0)
        return np.stack(results, axis=0)

    def __repr__(self) -> str:
        return (
            f"OFDMChannel(f_0={self.carrier_freq/1e9:.3g} GHz, "
            f"ports=({self.rx_antenna.num_ports}x{self.tx_antenna.num_ports}), "
            f"K={self.subcarrier_freqs.size}/{self.total_subcarriers}, "
            f"device={self.device!r}, backend={self.backend!r}, dtype={self.dtype_name!r})"
        )
