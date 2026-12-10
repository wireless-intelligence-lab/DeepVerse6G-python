"""Vectorized OFDM MIMO communication channel synthesizer for DeepVerse v2.

Improvements over DeepVerse v1 ``wireless/Channel.py``:
- Uses fixed ``Paths.wavelength = c / f_0`` for Doppler phase shifts (Bug #1 fixed).
- Non-mutating ``paths.apply_antennas()`` supports element radiation patterns and
  hardware elevation sub-array combining (e.g., 16x4 UPA -> 16 azimuth ports).
- Cleanly returns a zero-filled tensor when a link has 0 active paths (instead of ``None``).
- Optional physical RF impairments (AWGN, LO phase noise) via ``RFImpairmentsConfig``.
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from ..config.schema import CommConfig, RFImpairmentsConfig
from ..physics.antenna import Antenna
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
        False matches DeepVerse v1 indexing ``k * (B / K)``.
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
    """Vectorized frequency-domain OFDM MIMO channel generator."""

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
    ) -> None:
        if carrier_freq <= 0:
            raise ValueError(f"carrier_freq must be > 0 Hz, got {carrier_freq}.")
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
        self.dtype = np.complex64 if dtype == "complex64" else np.complex128

        self.subcarrier_freqs: np.ndarray = ofdm_subcarrier_frequencies(
            bandwidth_hz=self.bandwidth_hz,
            selected_subcarriers=self.selected_subcarriers,
            total_subcarriers=self.total_subcarriers,
            centered=self.centered_subcarriers,
        )
        self.coeffs: np.ndarray | None = None
        self.last_num_paths: int = 0

    @classmethod
    def from_config(
        cls,
        tx_antenna: Antenna,
        rx_antenna: Antenna,
        comm_cfg: CommConfig,
        carrier_freq: float,
        *,
        dtype: Literal["complex64", "complex128"] = "complex128",
    ) -> OFDMChannel:
        """Instantiate an ``OFDMChannel`` from a validated ``CommConfig``."""
        effective_cf = comm_cfg.carrier_freq if comm_cfg.carrier_freq is not None else carrier_freq
        return cls(
            tx_antenna=tx_antenna,
            rx_antenna=rx_antenna,
            carrier_freq=effective_cf,
            bandwidth_hz=comm_cfg.ofdm.bandwidth_hz,
            total_subcarriers=comm_cfg.ofdm.subcarriers,
            selected_subcarriers=comm_cfg.ofdm.selected_subcarriers,
            doppler_shift=comm_cfg.enable_doppler,
            max_num_paths=comm_cfg.num_paths,
            impairments=comm_cfg.impairments if comm_cfg.impairments.enable_noise or comm_cfg.impairments.lo_phase_noise_std_rad > 0 else None,
            dtype=dtype,
        )

    def generate(
        self,
        paths: Paths,
        *,
        time_offset: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Synthesize the MIMO OFDM channel tensor ``H`` of shape ``(N_rx_ports, N_tx_ports, K_sel)``.

        Parameters
        ----------
        paths : Paths
            Raw global-frame ``Paths`` (``antenna_applied=False``) or pre-transformed
            local-frame ``Paths`` (``antenna_applied=True``).
        time_offset : float | None
            Optional evaluation time ``t`` (seconds) for Doppler phase shift; when ``None``,
            evaluates Doppler at ``t = paths.toa``.
        rng : np.random.Generator | None
            Optional RNG for RF impairments.
        """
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

        if local_paths.num_paths == 0:
            channel = np.zeros((n_rx, n_tx, n_sc), dtype=self.dtype)
        else:
            a_tx = self.tx_antenna.array_response_vector(
                local_paths.dod_theta, local_paths.dod_phi
            )  # (N_tx, P)
            a_rx = self.rx_antenna.array_response_vector(
                local_paths.doa_theta, local_paths.doa_phi
            )  # (N_rx, P)
            spatial = (a_rx[:, None, :] * a_tx[None, :, :]).reshape(
                n_rx * n_tx, local_paths.num_paths
            )

            # Evaluate CIR at channel's carrier frequency if different from paths.carrier_freq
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
                fs_hz=self.bandwidth_hz,
                fast_time_axis=-1,
                slow_time_axis=-1,
                rng=rng,
            )

        self.coeffs = channel
        return channel
