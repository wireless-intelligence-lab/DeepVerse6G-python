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

from typing import Any, Literal, Sequence

import numpy as np

from ..config.schema import CommConfig, RFImpairmentsConfig
from ..physics.antenna import Antenna
from ..physics.backend import BackendName, require_torch, resolve_backend_and_device
from ..physics.impairments import apply_rf_impairments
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
        dtype: Literal["complex64", "complex128"] = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> None:
        if carrier_freq <= 0:
            raise ValueError(f"carrier_freq must be > 0 Hz, got {carrier_freq}.")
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
        self.dtype_name: Literal["complex64", "complex128"] = dtype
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
        dtype: Literal["complex64", "complex128"] = "complex128",
        device: str = "cpu",
        backend: BackendName = "auto",
    ) -> OFDMChannel:
        """Instantiate an ``OFDMChannel`` from a validated ``CommConfig``."""
        effective_cf = comm_cfg.carrier_freq if comm_cfg.carrier_freq is not None else carrier_freq
        imp = comm_cfg.impairments
        has_imp = (
            imp.enable_noise
            or imp.lo_phase_noise_std_rad > 0
            or imp.antenna_gain_dbi != 0.0
            or imp.adc_bits is not None
            or imp.tx_power_dbm != 30.0
            or imp.if_hpf_cutoff_hz is not None
        )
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
            impairments=imp if has_imp else None,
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
        c_dtype = torch.complex64 if self.dtype_name == "complex64" else torch.complex128
        real_dtype = torch.float32 if self.dtype_name == "complex64" else torch.float64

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
            cycles = -(tau_t * self._torch_sc_freqs)
            if real_dtype == torch.float32:
                phase = (2.0 * np.pi * (cycles - torch.floor(cycles))).to(torch.float32)
            else:
                phase = 2.0 * np.pi * cycles
            freq_phase = torch.polar(torch.ones_like(phase), phase)
            return (spatial_t @ freq_phase).view(n_rx, n_tx, n_sc).contiguous()

    def generate(
        self,
        paths: Paths,
        *,
        time_offset: float | None = None,
        rng: np.random.Generator | None = None,
        return_torch: bool = False,
    ) -> Any:
        """Synthesize the MIMO OFDM channel tensor ``H`` of shape ``(N_rx_ports, N_tx_ports, K_sel)``."""
        if self.impairments is not None and self.impairments.if_hpf_cutoff_hz is not None:
            raise ValueError(
                "if_hpf_cutoff_hz is a time-domain analog filter and cannot be applied to "
                "frequency-domain OFDM subcarriers."
            )

        local_paths = (
            paths
            if paths.antenna_applied
            else paths.apply_antennas(self.tx_antenna, self.rx_antenna)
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
                ch_np = apply_rf_impairments(
                    ch_t.detach().cpu().numpy(),
                    self.impairments,
                    fs_hz=subcarrier_bw,
                    fast_time_axis=-1,
                    slow_time_axis=None,
                    rng=rng,
                )
                self.coeffs = ch_np
                if return_torch:
                    torch = require_torch()
                    return torch.as_tensor(ch_np, device=self.device)
                return ch_np

            if return_torch:
                self.coeffs = ch_t
                return ch_t
            ch_np = ch_t.detach().cpu().numpy()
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

        self.coeffs = channel
        if return_torch:
            torch = require_torch()
            return torch.as_tensor(channel)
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
                c_dtype = torch.complex64 if self.dtype_name == "complex64" else torch.complex128
                return torch.empty(shape, dtype=c_dtype, device=self.device)
            return np.empty(shape, dtype=self.dtype)

        results = [
            self.generate(p, time_offset=time_offset, rng=rng, return_torch=return_torch)
            for p in paths_list
        ]
        if return_torch:
            torch = require_torch()
            return torch.stack(results, dim=0)
        return np.stack(results, axis=0)
