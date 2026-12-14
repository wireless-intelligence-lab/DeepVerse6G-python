"""Tested FMCW radar digital signal processing (DSP) primitives for DeepVerse.

Provides clean, physically consistent Range, Doppler, and Angle FFTs, windowing,
MTI static-clutter filtering, background subtraction, 2D CA-CFAR detection, and
physical axis helpers (meters, m/s, degrees).

All functions accept standard DeepVerse ``RadarChannel`` 4D cubes
``(N_rx, N_tx, N_samples, N_chirps)`` as well as 3D ``(N_ant, N_samples, N_chirps)``
and 2D ``(N_samples, N_chirps)`` arrays.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Sequence

import numpy as np
from scipy import stats as sp_stats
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
    # Preserve single-precision complex64/float32 inputs (avoid accidental float64 upcast)
    real_dtype = arr.real.dtype if np.iscomplexobj(arr) else arr.dtype
    if real_dtype == np.float32:
        w = w.astype(np.float32, copy=False)
    shape = [1] * arr.ndim
    shape[axis] = n
    return arr * w.reshape(shape)


@lru_cache(maxsize=32)
def _shifted_dft_matrix(n_ant: int, n_angle_fft: int) -> np.ndarray:
    """Cached shifted DFT basis matrix F of shape ``(n_angle_fft, n_ant)``."""
    return np.fft.fftshift(np.fft.fft(np.eye(n_ant, dtype=np.complex128), n=n_angle_fft, axis=0), axes=0)


def _to_virtual_cube(
    iq: np.ndarray,
    tx_idx: int | None = None,
    tx_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Normalize 4D ``(N_rx, N_tx, N_s, N_c)`` or 3D ``(N_ant, N_s, N_c)`` to 3D ``(N_ant, N_s, N_c)``.

    For 4D MIMO cubes, virtual channels are ordered with **Tx slowest, Rx fastest**
    (``tx_0:rx_0..rx_{N_rx-1}, tx_1:rx_0..``), producing a monotonic virtual ULA
    for standard TDM-MIMO layouts (e.g. TI AWR2243 with ``tx_indices=[0, 2]``).
    """
    arr = np.asarray(iq)
    if arr.ndim == 4:
        if tx_idx is not None:
            return arr[:, tx_idx, :, :]
        if tx_indices is not None:
            arr = arr[:, list(tx_indices), :, :]
        n_rx, n_tx, n_s, n_c = arr.shape
        return arr.transpose(1, 0, 2, 3).reshape(n_tx * n_rx, n_s, n_c)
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
        if arr.shape[axis] < 2:
            raise ValueError(
                f"mti_filter(method='two_pulse') requires >= 2 chirps along axis {axis}, "
                f"got {arr.shape[axis]}."
            )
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


def tdm_doppler_compensate(
    rd_cube: np.ndarray,
    n_tx_active: int | None = None,
    *,
    doppler_axis: int = -1,
    tx_axis: int = 1,
    shifted: bool = True,
) -> np.ndarray:
    """Apply TDM-MIMO inter-chirp Doppler phase compensation in the Range-Doppler domain.

    In TDM-MIMO, active transmitter ``m in {0, ..., N_tx - 1}`` fires ``m * T_period``
    after Tx 0, introducing a Doppler-dependent phase shift
    ``exp(+j * 2*pi * (m / N_tx) * f_norm)`` across the virtual array. Multiplying by
    the conjugate phase restores coherent Angle-FFT beamforming for moving targets.
    """
    arr = np.asarray(rd_cube)
    d_ax = doppler_axis % arr.ndim
    t_ax = tx_axis % arr.ndim
    if d_ax == t_ax:
        raise ValueError(f"doppler_axis ({doppler_axis}) and tx_axis ({tx_axis}) must differ.")

    n_tx = arr.shape[t_ax] if n_tx_active is None else int(n_tx_active)
    if n_tx < 1:
        raise ValueError(f"n_tx_active must be >= 1, got {n_tx}.")
    if arr.shape[t_ax] != n_tx:
        raise ValueError(
            f"tx_axis length ({arr.shape[t_ax]}) does not match n_tx_active ({n_tx})."
        )
    if n_tx == 1:
        return arr.copy()

    n_d = arr.shape[d_ax]
    f_norm = np.fft.fftfreq(n_d, d=1.0)
    if shifted:
        f_norm = np.fft.fftshift(f_norm)

    tx_idx = np.arange(n_tx, dtype=np.float64)
    t_shape = [1] * arr.ndim
    d_shape = [1] * arr.ndim
    t_shape[t_ax] = n_tx
    d_shape[d_ax] = n_d
    phase = -2.0 * np.pi * (tx_idx.reshape(t_shape) / float(n_tx)) * f_norm.reshape(d_shape)
    return (arr * np.exp(1j * phase)).astype(arr.dtype, copy=False)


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
    tx_indices: Sequence[int] | None = None,
    output: Literal["power", "magnitude", "db"] = "power",
) -> np.ndarray:
    """Compute a 2D Range-Doppler map of shape ``(N_range, N_doppler)``.

    Multi-antenna cubes are combined non-coherently (averaged power across antennas)
    so targets at any azimuth angle appear with full SNR.
    """
    cube = _to_virtual_cube(iq, tx_idx=tx_idx, tx_indices=tx_indices)  # (N_ant, N_s, N_c)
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
    tx_indices: Sequence[int] | None = None,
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
    if mti and mti_method == "mean_sub" and chirp_reduce == "coherent_zero_doppler":
        raise ValueError(
            "Cannot combine mti=True (mti_method='mean_sub') with "
            "chirp_reduce='coherent_zero_doppler' because mean subtraction removes DC."
        )
    cube = _to_virtual_cube(iq, tx_idx=tx_idx, tx_indices=tx_indices)  # (N_ant, N_s, N_c)
    if mti:
        cube = mti_filter(cube, axis=-1, method=mti_method)
    r_cube = range_fft(cube, n_fft=n_range_fft, window=range_window, axis=-2)

    if chirp_reduce == "coherent_zero_doppler":
        r_coh = np.mean(r_cube, axis=-1)  # (N_ant, N_range)
        ra_c = angle_fft(r_coh, n_fft=n_angle_fft, window=angle_window, axis=0, shift=True)
        power = (np.real(ra_c) ** 2 + np.imag(ra_c) ** 2).T  # (N_range, N_angle)
    elif chirp_reduce in ("mean_power", "sum_power"):
        n_ant, _, n_c = r_cube.shape
        if n_c > n_ant:
            # Exact spatial-covariance shortcut: P(r, k) = Re(f_k^T R_r f_k^*)
            # Avoids materializing (N_angle, N_range, N_chirps) (~10-20x faster, ~1000x less RAM)
            x = _apply_window(r_cube, angle_window, axis=0)  # (N_ant, N_range, N_c)
            x_r = np.transpose(x, (1, 0, 2))  # (N_range, N_ant, N_c)
            cov = np.matmul(x_r, np.conj(np.swapaxes(x_r, -1, -2)))  # (N_range, N_ant, N_ant)
            if chirp_reduce == "mean_power":
                cov = cov / float(n_c)
            f_mat = _shifted_dft_matrix(n_ant, int(n_angle_fft))
            if cov.dtype == np.complex64:
                f_mat = f_mat.astype(np.complex64, copy=False)
            rf_h = np.matmul(cov, f_mat.conj().T)  # (N_range, N_ant, N_angle)
            power = np.maximum(np.sum(np.real(f_mat.T[None, :, :] * rf_h), axis=1), 0.0)
        else:
            ra_cube = angle_fft(r_cube, n_fft=n_angle_fft, window=angle_window, axis=0, shift=True)
            mag2 = np.real(ra_cube) ** 2 + np.imag(ra_cube) ** 2  # (N_angle, N_range, N_c)
            power = (
                np.mean(mag2, axis=-1).T if chirp_reduce == "mean_power" else np.sum(mag2, axis=-1).T
            )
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
    n_looks: int = 1,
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
        Desired false-alarm probability. Uses exact F-distribution thresholds for
        ``n_looks``-averaged power cells (for ``n_looks=1``, reduces to
        ``alpha = N_train * (P_fa^(-1/N_train) - 1)``). Ignored if ``threshold_factor`` is set.
    n_looks : int
        Number of independent non-coherently averaged looks per power cell (e.g., ``N_chirps``
        for a chirp-averaged Range-Angle map, or ``N_ant`` for a non-coherent Range-Doppler map).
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
    if int(n_looks) < 1:
        raise ValueError(f"n_looks must be >= 1, got {n_looks}.")
    looks = int(n_looks)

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

    # Zero-padded summation normalized by exact in-bounds training cell count (no border self-masking)
    outer_sum = uniform_filter(pmap, size=(outer_h, outer_w), mode="constant", cval=0.0) * n_outer
    inner_sum = uniform_filter(pmap, size=(inner_h, inner_w), mode="constant", cval=0.0) * n_inner
    ones = np.ones(pmap.shape, dtype=np.float64)
    valid_outer = np.rint(
        uniform_filter(ones, size=(outer_h, outer_w), mode="constant", cval=0.0) * n_outer
    )
    valid_inner = np.rint(
        uniform_filter(ones, size=(inner_h, inner_w), mode="constant", cval=0.0) * n_inner
    )
    valid_n_train = np.maximum(valid_outer - valid_inner, 1.0)
    noise_mean = np.maximum((outer_sum - inner_sum) / valid_n_train, 0.0)

    if threshold_factor is not None:
        alpha: np.ndarray | float = float(threshold_factor)
    else:
        if not (0.0 < pfa < 1.0):
            raise ValueError(f"pfa must lie in (0, 1), got {pfa}.")
        unique_m, inv = np.unique(valid_n_train, return_inverse=True)
        if looks == 1:
            alpha_unique = unique_m * (pfa ** (-1.0 / unique_m) - 1.0)
        else:
            alpha_unique = sp_stats.f.isf(pfa, 2.0 * looks, 2.0 * looks * unique_m)
        alpha = alpha_unique[inv].reshape(pmap.shape)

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
    freqs = np.fft.fftfreq(n_d, d=waveform.effective_t_period)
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
