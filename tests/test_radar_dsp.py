"""Analytic unit tests for radar DSP primitives (Range-Angle, Range-Doppler, MTI, CFAR)."""

from __future__ import annotations

import numpy as np

from deepverse.physics import SPEED_OF_LIGHT, Antenna, Paths, generate_complex_awgn
from deepverse.radar import (
    FMCWWaveform,
    RadarChannel,
    angle_axis_deg,
    angle_fft,
    background_subtract,
    ca_cfar_2d,
    get_radar_preset,
    list_radar_presets,
    mti_filter,
    range_angle_map,
    range_axis_m,
    range_doppler_map,
    range_fft,
    velocity_axis_mps,
)


def _point_targets(
    ranges_m: list[float],
    vels_mps: list[float],
    az_deg: list[float],
    powers: list[float],
    carrier_freq: float = 77e9,
) -> Paths:
    n = len(ranges_m)
    return Paths(
        power=np.array(powers, dtype=np.float64),
        phase=np.zeros(n, dtype=np.float64),
        toa=2.0 * np.array(ranges_m, dtype=np.float64) / SPEED_OF_LIGHT,
        dod_theta=np.full(n, np.pi / 2.0),
        dod_phi=np.radians(az_deg),
        doa_theta=np.full(n, np.pi / 2.0),
        doa_phi=np.radians(az_deg),
        carrier_freq=carrier_freq,
        doppler_vel=2.0 * np.array(vels_mps, dtype=np.float64),
    )


def test_range_angle_and_range_doppler_peak_localization() -> None:
    """Verify Range-Angle and Range-Doppler DSP maps localize a moving off-boresight target."""
    f0 = 77e9
    wf = FMCWWaveform(
        n_chirps=64,
        n_samples_per_chirp=128,
        chirp_slope=20e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=50e-6,
    )
    tx = Antenna(shape=(1, 1))
    rx = Antenna(shape=(8, 1), spacing=0.5, phase_sign=1)
    paths = _point_targets([25.0], [+7.5], [+30.0], [1e-5], carrier_freq=f0)

    cube = RadarChannel(tx, rx, wf).generate(paths)  # (8, 1, 128, 64)

    # Range-Angle map
    ra = range_angle_map(cube, n_angle_fft=128, range_window="hann", output="power")
    assert ra.shape == (128, 128)
    r_idx, a_idx = np.unravel_index(np.argmax(ra), ra.shape)
    r_axis = range_axis_m(wf)
    a_axis = angle_axis_deg(n_angle_fft=128, spacing_lambda=0.5, phase_sign=1)

    assert abs(r_axis[r_idx] - 25.0) <= wf.range_resolution
    assert abs(a_axis[a_idx] - 30.0) <= 2.0

    # Range-Doppler map
    rd = range_doppler_map(cube, range_window="hann", doppler_window="hann", output="power")
    assert rd.shape == (128, 64)
    rd_r, rd_d = np.unravel_index(np.argmax(rd), rd.shape)
    v_axis = velocity_axis_mps(wf)

    assert abs(r_axis[rd_r] - 25.0) <= wf.range_resolution
    assert abs(v_axis[rd_d] - 7.5) <= wf.velocity_resolution


def test_mti_suppresses_strong_static_clutter() -> None:
    """Verify MTI filter removes a 20 dB stronger static target while preserving moving target."""
    f0 = 77e9
    wf = FMCWWaveform(
        n_chirps=64,
        n_samples_per_chirp=128,
        chirp_slope=20e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=50e-6,
    )
    tx, rx = Antenna(shape=(1, 1)), Antenna(shape=(4, 1), spacing=0.5)

    # Static clutter at 10 m (100x stronger) + moving target at 30 m (v_r = +6 m/s)
    paths = _point_targets(
        ranges_m=[10.0, 30.0],
        vels_mps=[0.0, 6.0],
        az_deg=[0.0, 20.0],
        powers=[1e-4, 1e-6],
        carrier_freq=f0,
    )
    cube = RadarChannel(tx, rx, wf).generate(paths)
    r_axis = range_axis_m(wf)

    # Without MTI, peak is dominated by the 10 m static clutter
    ra_raw = range_angle_map(cube, n_angle_fft=64, mti=False)
    r_raw, _ = np.unravel_index(np.argmax(ra_raw), ra_raw.shape)
    assert abs(r_axis[r_raw] - 10.0) <= wf.range_resolution

    # With MTI, static clutter vanishes and 30 m moving target becomes the peak!
    ra_mti = range_angle_map(cube, n_angle_fft=64, mti=True)
    r_mti, _ = np.unravel_index(np.argmax(ra_mti), ra_mti.shape)
    assert abs(r_axis[r_mti] - 30.0) <= wf.range_resolution

    # Two-pulse canceller reduces chirp axis by 1
    assert mti_filter(cube, method="two_pulse").shape == (4, 1, 128, 63)


def test_ca_cfar_2d_detects_target_in_awgn() -> None:
    """Verify 2D CA-CFAR detects a moving target in thermal noise with low false alarms."""
    f0 = 77e9
    wf = FMCWWaveform(
        n_chirps=64,
        n_samples_per_chirp=128,
        chirp_slope=20e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=50e-6,
    )
    tx, rx = Antenna(shape=(1, 1)), Antenna(shape=(4, 1))
    paths = _point_targets([22.0], [-5.0], [10.0], [1e-5], carrier_freq=f0)

    rng = np.random.default_rng(123)
    cube = RadarChannel(tx, rx, wf).generate(paths)
    cube_noisy = cube + generate_complex_awgn(cube.shape, sigma=1e-3, rng=rng)

    rd_pow = range_doppler_map(cube_noisy, range_window="hann", doppler_window="hann", output="power")
    det, thresh = ca_cfar_2d(rd_pow, guard_cells=(2, 2), training_cells=(6, 6), pfa=1e-5)

    assert det.shape == rd_pow.shape
    assert thresh.shape == rd_pow.shape
    peak_r, peak_d = np.unravel_index(np.argmax(rd_pow), rd_pow.shape)
    assert bool(det[peak_r, peak_d]) is True
    # False alarm rate across the whole 128x64 map should stay tiny
    assert int(np.sum(det)) < 30


def test_background_subtract_and_dsp_dirichlet_noise_correlation() -> None:
    """Verify background_subtract and 4-antenna Angle FFT Dirichlet first null at dk=16."""
    rng = np.random.default_rng(77)
    bg = generate_complex_awgn((4, 1, 64, 32), sigma=1.0, rng=rng)
    assert np.allclose(background_subtract(bg, bg, mode="complex"), 0.0)

    noise = generate_complex_awgn((4, 256, 128), sigma=1.0, rng=rng)
    r_cube = range_fft(noise, window=None, axis=-2)
    a_cube = angle_fft(r_cube, n_fft=64, window=None, axis=0, shift=True)
    flat = a_cube.reshape(64, -1)
    denom = float(np.mean(np.abs(flat[0]) ** 2))
    corr_16 = float(np.abs(np.mean(flat[0] * np.conj(flat[16])))) / denom
    assert corr_16 < 0.04


def test_hardware_radar_presets_construct_and_synthesize() -> None:
    """Verify all built-in hardware presets build valid RadarChannels with exact shapes."""
    names = list_radar_presets()
    assert {"TI_AWR2243_SIMO", "TI_AWR2243_MIMO_3x4", "TI_AWR1843"}.issubset(set(names))

    # 1. TI AWR2243 SIMO (1 active Tx x 4 Rx) with rotation & chirp count overrides
    simo_cfg = get_radar_preset(
        "ti_awr2243",
        rotation=(0.0, 0.0, -90.0),
        enable_noise=False,
        fmcw={"n_chirps": 16, "n_samples_per_chirp": 64},
    )
    assert simo_cfg.carrier_freq == 77e9
    assert simo_cfg.tx_antenna.rotation == (0.0, 0.0, -90.0)
    assert simo_cfg.rx_antenna.phase_sign == -1

    wf_simo = FMCWWaveform.from_config(simo_cfg.fmcw, simo_cfg.carrier_freq)
    ch_simo = RadarChannel(
        Antenna.from_config(simo_cfg.tx_antenna),
        Antenna.from_config(simo_cfg.rx_antenna),
        wf_simo,
    )
    paths = _point_targets([20.0], [5.0], [-90.0], [1e-5], carrier_freq=77e9)
    cube_simo = ch_simo.generate(paths)
    assert cube_simo.shape == (4, 1, 64, 16)

    # 2. TI AWR2243 MIMO 3x4 (3 active Tx x 4 Rx -> 12 virtual channels)
    mimo_cfg = get_radar_preset(
        "TI_AWR2243_MIMO_3x4",
        enable_noise=False,
        fmcw={"n_chirps": 16, "n_samples_per_chirp": 64},
    )
    wf_mimo = FMCWWaveform.from_config(mimo_cfg.fmcw, mimo_cfg.carrier_freq)
    ch_mimo = RadarChannel(
        Antenna.from_config(mimo_cfg.tx_antenna),
        Antenna.from_config(mimo_cfg.rx_antenna),
        wf_mimo,
    )
    cube_mimo = ch_mimo.generate(_point_targets([20.0], [5.0], [10.0], [1e-5], carrier_freq=77e9))
    assert cube_mimo.shape == (4, 3, 64, 16)

    # 3. TI AWR1843 preset validates cleanly (includes non-zero adc_start_time)
    awr1843_cfg = get_radar_preset("TI_AWR1843")
    assert awr1843_cfg.fmcw.adc_start_time == 6e-6
    assert awr1843_cfg.impairments.noise_figure_db == 15.0
