"""Physical RF receiver noise and analog hardware impairments for DeepVerse.

Fixes legacy 0.x Bug #6:
- Injects thermal AWGN ``n ~ CN(0, sigma_n^2)`` directly in the raw complex IQ domain
  across physical Rx antennas *before* Range/Doppler/Angle FFTs, automatically reproducing
  the physical angular noise correlation observed on real FMCW radar arrays (e.g., TI AWR2243).
- Optional analog IF high-pass filter, ADC uniform quantization, and LO phase noise.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy import signal as sp_signal

from ..config.schema import RFImpairmentsConfig
from .constants import REFERENCE_TEMP_K, db_to_linear, dbm_to_watts, thermal_noise_power_w


def compute_thermal_noise_sigma(
    bandwidth_hz: float,
    noise_figure_db: float = 10.0,
    temperature_k: float = REFERENCE_TEMP_K,
) -> float:
    """Compute complex IQ noise standard deviation ``sigma_n = sqrt(k_B * T_0 * B_IF * F)``.

    For complex circularly symmetric Gaussian noise ``n ~ CN(0, sigma_n^2)``,
    ``E[|n|^2] = sigma_n^2`` with Re(n), Im(n) i.i.d. ``N(0, sigma_n^2 / 2)``.
    """
    noise_power = thermal_noise_power_w(
        bandwidth_hz=bandwidth_hz,
        noise_figure_db=noise_figure_db,
        temperature_k=temperature_k,
    )
    return float(np.sqrt(noise_power))


def generate_complex_awgn(
    shape: tuple[int, ...],
    sigma: float,
    rng: np.random.Generator | None = None,
    dtype: np.dtype | type = np.complex128,
) -> np.ndarray:
    """Draw complex circularly symmetric AWGN ``n ~ CN(0, sigma^2)`` with ``E[|n|^2] = sigma^2``."""
    if sigma < 0.0:
        raise ValueError(f"Noise std sigma must be >= 0, got {sigma}.")
    if sigma == 0.0:
        return np.zeros(shape, dtype=dtype)
    gen = np.random.default_rng() if rng is None else rng
    scale = sigma / np.sqrt(2.0)
    real = gen.normal(0.0, scale, size=shape)
    imag = gen.normal(0.0, scale, size=shape)
    return (real + 1j * imag).astype(dtype, copy=False)


def add_awgn(
    iq: np.ndarray,
    *,
    sigma_iq: float | None = None,
    target_snr_db: float | None = None,
    bandwidth_hz: float | None = None,
    noise_figure_db: float = 10.0,
    temperature_k: float = REFERENCE_TEMP_K,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Inject complex AWGN into an IQ array and return ``(noisy_iq, sigma_used)``.

    Precedence for noise level:
    1. ``sigma_iq`` (direct complex std)
    2. ``target_snr_db`` (scaled relative to mean signal power ``mean(|iq|^2)``)
    3. Physical thermal floor ``sqrt(k_B * T_0 * bandwidth_hz * F)``
    """
    arr = np.asarray(iq)
    if sigma_iq is not None:
        sigma = float(sigma_iq)
    elif target_snr_db is not None:
        sig_power = float(np.mean(np.abs(arr) ** 2))
        if sig_power <= 0.0:
            sigma = 0.0
        else:
            snr_lin = float(db_to_linear(target_snr_db))
            sigma = float(np.sqrt(sig_power / snr_lin))
    elif bandwidth_hz is not None:
        sigma = compute_thermal_noise_sigma(
            bandwidth_hz=bandwidth_hz,
            noise_figure_db=noise_figure_db,
            temperature_k=temperature_k,
        )
    else:
        raise ValueError(
            "Provide one of sigma_iq, target_snr_db, or bandwidth_hz to compute AWGN level."
        )

    noise = generate_complex_awgn(arr.shape, sigma=sigma, rng=rng, dtype=arr.dtype)
    return arr + noise, sigma


@lru_cache(maxsize=64)
def _butter_highpass_sos(order: int, cutoff_hz: float, fs_hz: float) -> np.ndarray:
    nyquist = 0.5 * fs_hz
    return sp_signal.butter(order, cutoff_hz / nyquist, btype="highpass", output="sos")


def apply_if_highpass_filter(
    iq: np.ndarray,
    fs_hz: float,
    cutoff_hz: float,
    *,
    order: int = 2,
    axis: int = -1,
    init_state: Literal["steady", "zero"] = "steady",
) -> np.ndarray:
    """Apply a Butterworth analog-equivalent IF high-pass filter along the fast-time axis.

    Parameters
    ----------
    init_state : {"steady", "zero"}
        - ``"steady"`` (default): initializes filter state with ``sosfilt_zi`` scaled by
          the first sample so DC offsets do not produce artificial startup ringing.
        - ``"zero"``: zero initial filter state.
    """
    arr = np.asarray(iq)
    nyquist = 0.5 * fs_hz
    if not (0.0 < cutoff_hz < nyquist):
        raise ValueError(
            f"IF HPF cutoff_hz ({cutoff_hz}) must lie in (0, Fs/2={nyquist})."
        )
    if arr.size == 0:
        return arr.copy()

    sos = _butter_highpass_sos(int(order), float(cutoff_hz), float(fs_hz))
    ax = axis % arr.ndim

    if init_state == "zero":
        real_f = sp_signal.sosfilt(sos, np.real(arr), axis=ax)
        imag_f = sp_signal.sosfilt(sos, np.imag(arr), axis=ax)
    elif init_state == "steady":
        zi_base = sp_signal.sosfilt_zi(sos)  # (n_sections, 2)
        zi_shape = [1] * (arr.ndim + 1)
        zi_shape[0] = sos.shape[0]
        zi_shape[ax + 1] = 2
        zi_b = zi_base.reshape(zi_shape)

        r_in = np.real(arr)
        i_in = np.imag(arr)
        r0 = np.take(r_in, [0], axis=ax)[None, ...]
        i0 = np.take(i_in, [0], axis=ax)[None, ...]
        real_f, _ = sp_signal.sosfilt(sos, r_in, axis=ax, zi=zi_b * r0)
        imag_f, _ = sp_signal.sosfilt(sos, i_in, axis=ax, zi=zi_b * i0)
    else:
        raise ValueError(f"Unknown init_state {init_state!r}; expected 'steady' or 'zero'.")

    return (real_f + 1j * imag_f).astype(arr.dtype, copy=False)


def apply_lo_phase_noise(
    iq: np.ndarray,
    std_rad: float,
    *,
    axis: int = -2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply i.i.d. Gaussian local oscillator phase jitter along ``axis`` (e.g. per chirp)."""
    if std_rad <= 0.0:
        return iq
    gen = np.random.default_rng() if rng is None else rng
    n_steps = iq.shape[axis]
    phases = gen.normal(0.0, std_rad, size=n_steps)
    expand_shape = [1] * iq.ndim
    expand_shape[axis] = n_steps
    factor = np.exp(1j * phases).reshape(expand_shape)
    return (iq * factor).astype(iq.dtype, copy=False)


def apply_adc_quantization(
    iq: np.ndarray,
    n_bits: int,
    full_scale: float | None = None,
) -> np.ndarray:
    """Apply symmetric uniform mid-tread ADC quantization to I and Q channels."""
    if n_bits < 2:
        raise ValueError(f"n_bits must be >= 2, got {n_bits}.")
    if iq.size == 0:
        return iq.copy()
    max_amp = full_scale
    if max_amp is None:
        max_amp = float(max(np.max(np.abs(np.real(iq))), np.max(np.abs(np.imag(iq)))))
    if max_amp <= 0.0:
        return iq.copy()

    levels = (2 ** (n_bits - 1)) - 1
    step = max_amp / levels

    def _quant(x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -max_amp, max_amp)
        return np.round(clipped / step) * step

    return (_quant(np.real(iq)) + 1j * _quant(np.imag(iq))).astype(iq.dtype, copy=False)


def apply_rf_impairments(
    iq: np.ndarray,
    config: RFImpairmentsConfig,
    *,
    fs_hz: float,
    fast_time_axis: int = -1,
    slow_time_axis: int | None = -2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply configured RF receiver impairments to raw complex IQ data in physical order:

    1. Transmit power scaling from 1 W (30 dBm) reference to ``tx_power_dbm``
    2. Analog gain offset (if ``antenna_gain_dbi != 0``)
    3. LO phase noise (per-step along ``slow_time_axis``, or scalar CPE when ``slow_time_axis=None``)
    4. Complex thermal AWGN (if ``enable_noise``)
    5. Analog IF high-pass filter (if ``if_hpf_cutoff_hz`` is set)
    6. ADC quantization (if ``adc_bits`` is set)
    """
    gen = np.random.default_rng(config.seed) if rng is None else rng
    out = np.asarray(iq).copy()

    if config.tx_power_dbm != 30.0:
        out = out * np.sqrt(float(dbm_to_watts(config.tx_power_dbm)))

    if config.antenna_gain_dbi != 0.0:
        out = out * np.sqrt(float(db_to_linear(config.antenna_gain_dbi)))

    if config.lo_phase_noise_std_rad > 0.0:
        if slow_time_axis is None:
            phase = float(gen.normal(0.0, config.lo_phase_noise_std_rad))
            out = (out * np.exp(1j * phase)).astype(out.dtype, copy=False)
        elif out.ndim >= 2:
            out = apply_lo_phase_noise(
                out, config.lo_phase_noise_std_rad, axis=slow_time_axis, rng=gen
            )

    if config.enable_noise:
        bw = config.if_bandwidth_hz if config.if_bandwidth_hz is not None else fs_hz
        out, _ = add_awgn(
            out,
            sigma_iq=config.sigma_iq,
            target_snr_db=config.target_snr_db,
            bandwidth_hz=bw,
            noise_figure_db=config.noise_figure_db,
            temperature_k=config.temperature_k,
            rng=gen,
        )

    if config.if_hpf_cutoff_hz is not None:
        out = apply_if_highpass_filter(
            out,
            fs_hz=fs_hz,
            cutoff_hz=config.if_hpf_cutoff_hz,
            order=config.if_hpf_order,
            axis=fast_time_axis,
        )

    if config.adc_bits is not None:
        out = apply_adc_quantization(out, n_bits=config.adc_bits)

    return out


def apply_rf_impairments_torch(
    iq_t: Any,
    config: RFImpairmentsConfig,
    *,
    fs_hz: float,
    fast_time_axis: int = -1,
    slow_time_axis: int | None = -2,
    rng: np.random.Generator | None = None,
) -> Any:
    """Apply configured RF receiver impairments directly on a PyTorch tensor (CPU or CUDA).

    Keeps gain scaling, LO phase noise, complex AWGN, and ADC quantization entirely on the
    tensor's device without host round-trips. Only falls back to SciPy on CPU when
    ``if_hpf_cutoff_hz`` is configured.
    """
    from .backend import require_torch

    torch = require_torch()
    out = iq_t.clone()
    dev = out.device
    real_dtype = torch.float32 if out.dtype == torch.complex64 else torch.float64

    # Optional deterministic per-device PyTorch generator
    torch_gen = None
    if rng is not None:
        seed_val = int(rng.integers(0, 2**31 - 1))
        torch_gen = torch.Generator(device=dev)
        torch_gen.manual_seed(seed_val)
    elif config.seed is not None:
        torch_gen = torch.Generator(device=dev)
        torch_gen.manual_seed(int(config.seed))

    if config.tx_power_dbm != 30.0:
        out.mul_(float(np.sqrt(dbm_to_watts(config.tx_power_dbm))))

    if config.antenna_gain_dbi != 0.0:
        out.mul_(float(np.sqrt(db_to_linear(config.antenna_gain_dbi))))

    if config.lo_phase_noise_std_rad > 0.0:
        if slow_time_axis is None:
            phase = torch.empty((1,), dtype=real_dtype, device=dev).normal_(
                0.0, float(config.lo_phase_noise_std_rad), generator=torch_gen
            )
            factor = torch.polar(torch.ones_like(phase), phase)
            out.mul_(factor)
        elif out.ndim >= 2:
            ax = slow_time_axis % out.ndim
            n_steps = out.shape[ax]
            phases = torch.empty((n_steps,), dtype=real_dtype, device=dev).normal_(
                0.0, float(config.lo_phase_noise_std_rad), generator=torch_gen
            )
            expand_shape = [1] * out.ndim
            expand_shape[ax] = n_steps
            factor = torch.polar(torch.ones_like(phases), phases).view(expand_shape)
            out.mul_(factor)

    if config.enable_noise:
        if config.sigma_iq is not None:
            sigma = float(config.sigma_iq)
        elif config.target_snr_db is not None:
            sig_power = float(torch.mean(out.real * out.real + out.imag * out.imag).item())
            if sig_power <= 0.0:
                sigma = 0.0
            else:
                sigma = float(np.sqrt(sig_power / float(db_to_linear(config.target_snr_db))))
        else:
            bw = config.if_bandwidth_hz if config.if_bandwidth_hz is not None else fs_hz
            sigma = compute_thermal_noise_sigma(
                bandwidth_hz=bw,
                noise_figure_db=config.noise_figure_db,
                temperature_k=config.temperature_k,
            )

        if sigma > 0.0:
            scale = sigma / float(np.sqrt(2.0))
            nr = torch.empty(out.shape, dtype=real_dtype, device=dev).normal_(
                0.0, scale, generator=torch_gen
            )
            ni = torch.empty(out.shape, dtype=real_dtype, device=dev).normal_(
                0.0, scale, generator=torch_gen
            )
            out.add_(torch.complex(nr, ni))

    if config.if_hpf_cutoff_hz is not None:
        hpf_np = apply_if_highpass_filter(
            out.detach().cpu().numpy(),
            fs_hz=fs_hz,
            cutoff_hz=config.if_hpf_cutoff_hz,
            order=config.if_hpf_order,
            axis=fast_time_axis,
        )
        out = torch.as_tensor(hpf_np, dtype=out.dtype, device=dev)

    if config.adc_bits is not None and out.numel() > 0:
        r_abs = torch.max(torch.abs(out.real))
        i_abs = torch.max(torch.abs(out.imag))
        max_amp = float(torch.maximum(r_abs, i_abs).item())
        if max_amp > 0.0:
            levels = float((2 ** (int(config.adc_bits) - 1)) - 1)
            step = max_amp / levels
            qr = torch.round(torch.clamp(out.real, -max_amp, max_amp) / step) * step
            qi = torch.round(torch.clamp(out.imag, -max_amp, max_amp) / step) * step
            out = torch.complex(qr, qi)

    return out
