"""Tested FMCW radar digital signal processing (DSP) primitives for DeepVerse.

Provides clean, physically consistent Range, Doppler, and Angle FFTs, windowing,
MTI static-clutter filtering, background subtraction, 2D CA-CFAR detection, and
physical axis helpers (meters, m/s, degrees).

All functions accept standard DeepVerse ``RadarChannel`` 4D cubes
``(N_rx, N_tx, N_samples, N_chirps)`` as well as 3D ``(N_ant, N_samples, N_chirps)``
and 2D ``(N_samples, N_chirps)`` arrays.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import uniform_filter

from .fmcw import FMCWWaveform

WindowName = Literal["hann", "hamming", "blackman", "rect"] | None
OutputScale = Literal["power", "magnitude", "db", "complex"]
MTIMethod = Literal["mean_sub", "two_pulse"]


def get_window(window: WindowName, length: int) -> np.ndarray:
    """Return a 1D FFT taper window of length ``length``."""
    if length < 1:
        raise ValueError(f"Window length must be >= 1, got {length}.")
    if window is None or window == "rect":
        return np.ones(length, dtype=np.float64)
    if window == "hann":
        return np.hanning(length)
    if window == "hamming":
        return np.hamming(length)
    if window == "blackman":
        return np.blackman(length)
    raise ValueError(
        f"Unknown window {window!r}; expected 'hann', 'hamming', 'blackman', 'rect', or None."
    )


def _apply_window(arr: np.ndarray, window: WindowName, axis: int) -> np.ndarray:
    if window is None or window == "rect":
        return arr
    n = arr.shape[axis]
    w = get_window(window, n)
    shape = [1] * arr.ndim
    shape[axis] = n
    return arr * w.reshape(shape)


def _to_virtual_cube(iq: np.ndarray, tx_idx: int | None = None) -> np.ndarray:
    """Normalize 4D ``(N_rx, N_tx, N_s, N_c)`` or 3D ``(N_ant, N_s, N_c)`` to 3D ``(N_ant, N_s, N_c)``."""
    arr = np.asarray(iq)
    if arr.ndim == 4:
        if tx_idx is not None:
            return arr[:, tx_idx, :, :]
        n_rx, n_tx, n_s, n_c = arr.shape
        return arr.reshape(n_rx * n_tx, n_s, n_c)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2:
        return arr[None, :, :]
    raise ValueError(
        f"Expected 2D (N_s, N_c), 3D (N_ant, N_s, N_c), or 4D (N_rx, N_tx, N_s, N_c) IQ cube, "
        f"got shape {arr.shape}."
    )


def _format_power_output(
    power: np.ndarray,
    output: Literal["power", "magnitude", "db"],
    db_floor: float = 1e-20,
) -> np.ndarray:
    if output == "power":
        return power
    if output == "magnitude":
        return np.sqrt(np.maximum(power, 0.0))
    if output == "db":
        return 10.0 * np.log10(np.maximum(power, db_floor))
    raise ValueError(f"Unsupported output scale {output!r}; expected 'power', 'magnitude', or 'db'.")


def mti_filter(
    iq: np.ndarray,
    *,
    axis: int = -1,
    method: MTIMethod = "mean_sub",
) -> np.ndarray:
    """Moving Target Indication (MTI) filter to suppress zero-Doppler static clutter.

    Parameters
    ----------
    iq : np.ndarray
        Complex IQ cube with slow-time (chirps) along ``axis`` (default ``-1``).
    method : {"mean_sub", "two_pulse"}
        - ``"mean_sub"``: subtracts slow-time mean per range/antenna cell (preserves chirp count).
        - ``"two_pulse"``: two-pulse canceller ``x[..., 1:] - x[..., :-1]`` (reduces chirp count by 1).
    """
    arr = np.asarray(iq)
    if method == "mean_sub":
        return arr - np.mean(arr, axis=axis, keepdims=True)
    if method == "two_pulse":
        return np.diff(arr, n=1, axis=axis)
    raise ValueError(f"Unknown MTI method {method!r}; expected 'mean_sub' or 'two_pulse'.")


def background_subtract(
    iq: np.ndarray,
    background: np.ndarray,
    *,
    mode: Literal["complex", "magnitude"] = "complex",
) -> np.ndarray:
    """Subtract a reference static background IQ cube or map from ``iq``."""
    arr = np.asarray(iq)
    bg = np.asarray(background)
    if mode == "complex":
        return arr - bg
    if mode == "magnitude":
        return np.maximum(np.abs(arr) - np.abs(bg), 0.0)
    raise ValueError(f"Unknown background_subtract mode {mode!r}; expected 'complex' or 'magnitude'.")


def range_fft(
    iq: np.ndarray,
    *,
    n_fft: int | None = None,
    window: WindowName = "hann",
    axis: int = -2,
    remove_dc: bool = False,
) -> np.ndarray:
    """Compute the fast-time Range FFT along ``axis`` (default ``-2`` = ``N_samples``)."""
    arr = np.asarray(iq)
    if remove_dc:
        arr = arr - np.mean(arr, axis=axis, keepdims=True)
    windowed = _apply_window(arr, window, axis=axis)
    return np.fft.fft(windowed, n=n_fft, axis=axis)


def doppler_fft(
    range_cube: np.ndarray,
    *,
    n_fft: int | None = None,
    window: WindowName = "hann",
    axis: int = -1,
    shift: bool = True,
) -> np.ndarray:
    """Compute the slow-time Doppler FFT along ``axis`` (default ``-1`` = ``N_chirps``)."""
    arr = np.asarray(range_cube)
    windowed = _apply_window(arr, window, axis=axis)
    spec = np.fft.fft(windowed, n=n_fft, axis=axis)
    return np.fft.fftshift(spec, axes=axis) if shift else spec


def angle_fft(
    cube: np.ndarray,
    *,
    n_fft: int = 64,
    window: WindowName = None,
    axis: int = 0,
    shift: bool = True,
) -> np.ndarray:
    """Compute the spatial Angle FFT across the virtual antenna array axis (default ``0``)."""
    arr = np.asarray(cube)
    windowed = _apply_window(arr, window, axis=axis)
    spec = np.fft.fft(windowed, n=n_fft, axis=axis)
    return np.fft.fftshift(spec, axes=axis) if shift else spec


def range_doppler_map(
    iq: np.ndarray,
    *,
    n_range_fft: int | None = None,
    n_doppler_fft: int | None = None,
    range_window: WindowName = "hann",
    doppler_window: WindowName = "hann",
    mti: bool = False,
    mti_method: MTIMethod = "mean_sub",
    tx_idx: int | None = None,
    output: Literal["power", "magnitude", "db"] = "power",
) -> np.ndarray:
    """Compute a 2D Range-Doppler map of shape ``(N_range, N_doppler)``.

    Multi-antenna cubes are combined non-coherently (averaged power across antennas)
    so targets at any azimuth angle appear with full SNR.
    """
    cube = _to_virtual_cube(iq, tx_idx=tx_idx)  # (N_ant, N_s, N_c)
    if mti:
        cube = mti_filter(cube, axis=-1, method=mti_method)
    r_cube = range_fft(cube, n_fft=n_range_fft, window=range_window, axis=-2)
    rd_cube = doppler_fft(r_cube, n_fft=n_doppler_fft, window=doppler_window, axis=-1, shift=True)
    power = np.mean(np.real(rd_cube) ** 2 + np.imag(rd_cube) ** 2, axis=0)
    return _format_power_output(power, output=output)


def range_angle_map(
    iq: np.ndarray,
    *,
    n_range_fft: int | None = None,
    n_angle_fft: int = 64,
    range_window: WindowName = "hann",
    angle_window: WindowName = None,
    mti: bool = False,
    mti_method: MTIMethod = "mean_sub",
    tx_idx: int | None = None,
    chirp_reduce: Literal["mean_power", "sum_power", "coherent_zero_doppler"] = "mean_power",
    output: Literal["power", "magnitude", "db"] = "power",
) -> np.ndarray:
    """Compute a 2D Range-Angle map of shape ``(N_range, N_angle)``.

    Matches the standard DeepSense 6G / TI AWR2243 processing pipeline:
    1. Optional MTI clutter removal along chirps
    2. Windowed Range FFT along fast-time
    3. Zero-padded Angle FFT (with ``fftshift``) across physical/virtual Rx antennas
    4. Non-coherent power averaging across chirps (``mean_power`` default)
    """
    cube = _to_virtual_cube(iq, tx_idx=tx_idx)  # (N_ant, N_s, N_c)
    if mti:
        cube = mti_filter(cube, axis=-1, method=mti_method)
    r_cube = range_fft(cube, n_fft=n_range_fft, window=range_window, axis=-2)

    if chirp_reduce == "coherent_zero_doppler":
        r_coh = np.mean(r_cube, axis=-1)  # (N_ant, N_range)
        ra_c = angle_fft(r_coh, n_fft=n_angle_fft, window=angle_window, axis=0, shift=True)
        power = (np.real(ra_c) ** 2 + np.imag(ra_c) ** 2).T  # (N_range, N_angle)
    else:
        ra_cube = angle_fft(r_cube, n_fft=n_angle_fft, window=angle_window, axis=0, shift=True)
        mag2 = np.real(ra_cube) ** 2 + np.imag(ra_cube) ** 2  # (N_angle, N_range, N_c)
        if chirp_reduce == "mean_power":
            power = np.mean(mag2, axis=-1).T  # (N_range, N_angle)
        elif chirp_reduce == "sum_power":
            power = np.sum(mag2, axis=-1).T
        else:
            raise ValueError(
                f"Unknown chirp_reduce {chirp_reduce!r}; expected 'mean_power', "
                "'sum_power', or 'coherent_zero_doppler'."
            )

    return _format_power_output(power, output=output)


def ca_cfar_2d(
    power_map: np.ndarray,
    *,
    guard_cells: tuple[int, int] = (2, 2),
    training_cells: tuple[int, int] = (6, 6),
    pfa: float = 1e-4,
    threshold_factor: float | None = None,
    min_power: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(H*W) 2D Cell-Averaging CFAR detector on a linear power map.

    Parameters
    ----------
    power_map : np.ndarray
        2D non-negative linear power map (e.g., Range-Doppler or Range-Angle power).
    guard_cells : tuple[int, int]
        Half-width ``(g_row, g_col)`` of guard cells around the cell under test.
    training_cells : tuple[int, int]
        Thickness ``(t_row, t_col)`` of training ring outside the guard region.
    pfa : float
        Desired false-alarm probability (for exponential/chi-squared-2 power cells,
        ``alpha = N_train * (P_fa^(-1/N_train) - 1)``). Ignored if ``threshold_factor`` is set.
    threshold_factor : float | None
        Optional explicit multiplier ``alpha`` applied to the estimated local noise mean.
    min_power : float
        Optional absolute minimum power floor for detections.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(detections_bool_mask, threshold_map)`` both matching ``power_map.shape``.
    """
    pmap = np.asarray(power_map, dtype=np.float64)
    if pmap.ndim != 2:
        raise ValueError(f"power_map must be 2D, got shape {pmap.shape}.")

    gr, gc = int(guard_cells[0]), int(guard_cells[1])
    tr, tc = int(training_cells[0]), int(training_cells[1])
    if gr < 0 or gc < 0 or tr < 1 or tc < 1:
        raise ValueError(
            f"guard_cells must be >= 0 and training_cells >= 1; got {guard_cells}, {training_cells}."
        )

    outer_h = 2 * (gr + tr) + 1
    outer_w = 2 * (gc + tc) + 1
    inner_h = 2 * gr + 1
    inner_w = 2 * gc + 1
    n_outer = outer_h * outer_w
    n_inner = inner_h * inner_w
    n_train = n_outer - n_inner

    outer_sum = uniform_filter(pmap, size=(outer_h, outer_w), mode="reflect") * n_outer
    inner_sum = uniform_filter(pmap, size=(inner_h, inner_w), mode="reflect") * n_inner
    noise_mean = np.maximum((outer_sum - inner_sum) / n_train, 0.0)

    if threshold_factor is not None:
        alpha = float(threshold_factor)
    else:
        if not (0.0 < pfa < 1.0):
            raise ValueError(f"pfa must lie in (0, 1), got {pfa}.")
        alpha = float(n_train * (pfa ** (-1.0 / n_train) - 1.0))

    threshold = np.maximum(alpha * noise_mean, float(min_power))
    detections = pmap > threshold
    return detections, threshold


def range_axis_m(waveform: FMCWWaveform, n_range_fft: int | None = None) -> np.ndarray:
    """Return physical range bin centers in meters for ``range_fft``."""
    n_r = waveform.n_samples_per_chirp if n_range_fft is None else int(n_range_fft)
    return np.arange(n_r, dtype=np.float64) * (waveform.max_unambiguous_range / n_r)


def velocity_axis_mps(
    waveform: FMCWWaveform,
    n_doppler_fft: int | None = None,
    *,
    shift: bool = True,
) -> np.ndarray:
    """Return physical Doppler radial velocity bins in m/s for ``doppler_fft``."""
    n_d = waveform.n_chirps if n_doppler_fft is None else int(n_doppler_fft)
    freqs = np.fft.fftfreq(n_d, d=waveform.t_period)
    if shift:
        freqs = np.fft.fftshift(freqs)
    return 0.5 * waveform.wavelength * freqs


def angle_axis_deg(
    n_angle_fft: int = 64,
    *,
    spacing_lambda: float = 0.5,
    shift: bool = True,
    phase_sign: Literal[1, -1] = 1,
) -> np.ndarray:
    """Return azimuth angles in degrees corresponding to ``angle_fft`` bins.

    For a ULA with element spacing ``d_lambda`` and steering phase
    ``exp(phase_sign * j * 2*pi * d_lambda * m * sin(phi))``, FFT bin spatial
    frequency ``f_k in [-0.5, 0.5)`` satisfies ``sin(phi) = phase_sign * f_k / d_lambda``.
    """
    spatial_freq = np.fft.fftfreq(int(n_angle_fft), d=1.0)
    if shift:
        spatial_freq = np.fft.fftshift(spatial_freq)
    sin_phi = np.clip(phase_sign * spatial_freq / float(spacing_lambda), -1.0, 1.0)
    return np.degrees(np.arcsin(sin_phi))
