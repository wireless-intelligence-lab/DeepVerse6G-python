"""Analytic physics verification tests for DeepVerse 1.0 (Phase 1 Verification Gate).

Covers Blueprint Section 5 mandatory tests:
- Test #1: Wavelength & Doppler Sign Test (single moving target at 77 GHz, T_period = 50 us)
- Test #3: Delay Cutoff Consistency Test (tau < T_chirp mixed with tau > T_chirp)
- Test #5: Thermal Noise Floor & Dirichlet Angular Correlation Test (4-ant 64-pt Angle FFT)
- Test #6: Memory-Bounded Chunked Radar Synthesis check
- Plus Pydantic config schema & legacy MATLAB .m loader verification.
"""

from __future__ import annotations

import tracemalloc
import warnings

import numpy as np
import pytest

from deepverse.config import (
    AntennaConfig,
    DeepVerseConfig,
    RFImpairmentsConfig,
    load_config,
    parse_legacy_matlab_config,
    resolve_antenna_configs,
)
from deepverse.physics import (
    BOLTZMANN_K,
    REFERENCE_TEMP_K,
    SPEED_OF_LIGHT,
    Antenna,
    Paths,
    compute_thermal_noise_sigma,
    generate_complex_awgn,
)
from deepverse.radar import FMCWWaveform, RadarChannel


def _single_target_paths(
    range_m: float,
    radial_vel_mps: float,
    carrier_freq: float,
    *,
    azimuth_deg: float = 0.0,
    zenith_deg: float = 90.0,
    power: float = 1e-6,
    phase_rad: float = 0.3,
) -> Paths:
    """Create an analytic monostatic radar point target path.

    For monostatic radar reflecting off a target at range ``R`` moving at radial
    velocity ``v_r`` (+away / -approaching), round-trip path length is ``2*R``
    so ``ToA = 2*R / c`` and ``doppler_vel = d(2R)/dt = 2*v_r``.
    """
    toa = 2.0 * range_m / SPEED_OF_LIGHT
    doppler_vel = 2.0 * radial_vel_mps
    theta = np.radians(zenith_deg)
    phi = np.radians(azimuth_deg)
    return Paths(
        power=np.array([power]),
        phase=np.array([phase_rad]),
        toa=np.array([toa]),
        dod_theta=np.array([theta]),
        dod_phi=np.array([phi]),
        doa_theta=np.array([theta]),
        doa_phi=np.array([phi]),
        carrier_freq=carrier_freq,
        doppler_vel=np.array([doppler_vel]),
        doppler_acc=np.array([0.0]),
    )


# ---------------------------------------------------------------------------
# Verification Test #1: Wavelength & Doppler Sign Test
# ---------------------------------------------------------------------------
def test_wavelength_formula_and_paths_doppler() -> None:
    """Bug #1 regression: wavelength must equal c / f_0 (~5 mm at 60 GHz, NOT 200 m)."""
    f0 = 60e9
    expected_lambda = SPEED_OF_LIGHT / f0
    paths = _single_target_paths(range_m=15.0, radial_vel_mps=5.0, carrier_freq=f0)

    assert np.isclose(paths.wavelength, expected_lambda, rtol=1e-12)
    assert paths.wavelength < 0.01  # ~0.005 m, never 200 m

    a_static, toa = paths.cir(doppler_shift=False)
    a_doppler, _ = paths.cir(doppler_shift=True, time_offset=1e-3)
    expected_phase = -2.0 * np.pi * (1e-3 * paths.doppler_vel[0]) / expected_lambda
    assert np.allclose(a_doppler, a_static * np.exp(1j * expected_phase), rtol=1e-12)


@pytest.mark.parametrize("radial_vel_mps", [0.0, +10.0, -10.0])
def test_fmcw_range_and_doppler_sign(radial_vel_mps: float) -> None:
    """Blueprint Test #1: R=30 m, v_r=0 / +/-10 m/s, f_0=77 GHz, T_period=50 us.

    Verifies:
    - Range FFT peak within <= 0.5 bin of exact mid-frame Doppler-coupled range bin
      (R_mid / Delta_R + f_D / Delta_f), where R_mid = R_0 + v_r * T_frame / 2
    - Doppler FFT peak within <= 0.5 bin of v_r / Delta_v with exact sign
    - Idle time T_pause = T_period - T_chirp > 0 is properly honored (Bug #2 fix)
    """
    f0 = 77e9
    fs = 10e6
    n_samples = 256  # T_chirp = 25.6 us
    n_chirps = 128
    t_period = 50e-6  # T_pause = 24.4 us > 0 (tests Bug #2 directly!)
    chirp_slope = 30e12  # 30 MHz/us -> BW = 768 MHz, Delta_R ~ 0.195 m, R_max = 50 m

    waveform = FMCWWaveform(
        n_chirps=n_chirps,
        n_samples_per_chirp=n_samples,
        chirp_slope=chirp_slope,
        fs=fs,
        carrier_freq=f0,
        t_period=t_period,
    )
    assert waveform.t_pause > 20e-6  # Ensure non-zero idle break between chirps

    range_m = 30.0
    paths = _single_target_paths(range_m=range_m, radial_vel_mps=radial_vel_mps, carrier_freq=f0)
    tx_ant = Antenna(shape=(1, 1))
    rx_ant = Antenna(shape=(1, 1))

    channel = RadarChannel(tx_ant, rx_ant, waveform)
    cube = channel.generate(paths)  # (1, 1, N_samples, N_chirps)
    assert cube.shape == (1, 1, n_samples, n_chirps)

    iq = cube[0, 0]  # (N_samples, N_chirps)
    # 2D Range-Doppler FFT
    rd = np.fft.fft(iq, axis=0)
    rd = np.fft.fftshift(np.fft.fft(rd, axis=1), axes=1)
    mag = np.abs(rd)

    peak_r_bin, peak_d_shifted = np.unravel_index(np.argmax(mag), mag.shape)
    peak_d_bin = int(peak_d_shifted) - (n_chirps // 2)

    # Exact FMCW range bin at CPI midpoint including range walk & intra-chirp Doppler coupling
    r_mid = range_m + radial_vel_mps * (0.5 * waveform.t_frame)
    f_doppler = 2.0 * radial_vel_mps / waveform.wavelength
    df_fast = fs / n_samples
    expected_r_bin = (r_mid / waveform.range_resolution) + (f_doppler / df_fast)
    expected_d_bin = radial_vel_mps / waveform.velocity_resolution

    assert abs(peak_r_bin - expected_r_bin) <= 0.5, (
        f"Range bin mismatch: got {peak_r_bin}, expected {expected_r_bin:.2f}"
    )
    assert abs(peak_d_bin - expected_d_bin) <= 0.5, (
        f"Doppler bin mismatch: got {peak_d_bin}, expected {expected_d_bin:.2f}"
    )
    if radial_vel_mps != 0.0:
        assert np.sign(peak_d_bin) == np.sign(radial_vel_mps)
    else:
        assert peak_d_bin == 0


def test_radar_carrier_freq_override_warning() -> None:
    """Bug #4 verification: radar f_0=77 GHz works cleanly on 60 GHz ray-tracing paths."""
    paths_60g = _single_target_paths(range_m=20.0, radial_vel_mps=8.0, carrier_freq=60e9)
    waveform_77g = FMCWWaveform(
        n_chirps=64,
        n_samples_per_chirp=128,
        chirp_slope=30e12,
        fs=10e6,
        carrier_freq=77e9,
        t_period=50e-6,
    )
    channel = RadarChannel(Antenna(shape=(1, 1)), Antenna(shape=(1, 1)), waveform_77g)

    with pytest.warns(UserWarning, match="carrier_freq"):
        cube = channel.generate(paths_60g)

    rd = np.fft.fftshift(np.fft.fft2(cube[0, 0]), axes=1)
    _, peak_d_shifted = np.unravel_index(np.argmax(np.abs(rd)), rd.shape)
    peak_d_bin = int(peak_d_shifted) - 32
    expected_d_bin_77g = 8.0 / waveform_77g.velocity_resolution
    assert abs(peak_d_bin - expected_d_bin_77g) <= 0.5


# ---------------------------------------------------------------------------
# Verification Test #3: Delay Cutoff Consistency Test
# ---------------------------------------------------------------------------
def test_delay_cutoff_consistency_and_zero_paths() -> None:
    """Blueprint Test #3 (Bug #3 fix): mix paths with tau < T_chirp and tau > T_chirp."""
    f0 = 77e9
    fs = 10e6
    n_samples = 128  # T_chirp = 12.8 us
    n_chirps = 32
    waveform = FMCWWaveform(
        n_chirps=n_chirps,
        n_samples_per_chirp=n_samples,
        chirp_slope=20e12,
        fs=fs,
        carrier_freq=f0,
    )
    t_chirp = waveform.t_chirp

    # Mix 2 valid paths (tau < T_chirp) and 2 out-of-window paths (tau > T_chirp)
    mixed_paths = Paths(
        power=np.array([1e-6, 5e-7, 1e-4, 2e-4]),
        phase=np.array([0.1, 0.2, 0.3, 0.4]),
        toa=np.array([0.1 * t_chirp, 0.4 * t_chirp, 1.2 * t_chirp, 3.5 * t_chirp]),
        dod_theta=np.full(4, np.pi / 2),
        dod_phi=np.array([0.0, 0.2, -0.3, 0.5]),
        doa_theta=np.full(4, np.pi / 2),
        doa_phi=np.array([0.0, 0.2, -0.3, 0.5]),
        carrier_freq=f0,
    )

    tx_ant = Antenna(shape=(1, 1))
    rx_ant = Antenna(shape=(4, 1))
    channel = RadarChannel(tx_ant, rx_ant, waveform)

    cube_mixed = channel.generate(mixed_paths)
    assert cube_mixed.shape == (4, 1, n_samples, n_chirps)
    assert channel.last_num_paths == 2

    # Must match manually pre-filtered valid-only paths to machine precision
    valid_only = mixed_paths.filter_delay(max_toa=t_chirp)
    cube_valid = channel.generate(valid_only)
    assert np.allclose(cube_mixed, cube_valid, atol=1e-15, rtol=1e-12)

    # All-out-of-window paths -> clean zero cube, no crash
    all_late = mixed_paths.filter_mask(np.array([False, False, True, True]))
    cube_empty = channel.generate(all_late)
    assert cube_empty.shape == (4, 1, n_samples, n_chirps)
    assert np.all(cube_empty == 0)
    assert channel.last_num_paths == 0


# ---------------------------------------------------------------------------
# Verification Test #5: Thermal Noise Floor & Dirichlet Angular Correlation Test
# ---------------------------------------------------------------------------
def test_thermal_noise_floor_and_dirichlet_angle_correlation() -> None:
    """Blueprint Test #5: 4-antenna noise-only IQ cube through 64-pt Angle FFT.

    Verifies:
    - Measured IQ variance matches theoretical sigma_n^2 = k_B * T_0 * B_IF * F
    - Range-FFT bins are white (uncorrelated across lags >= 1)
    - 64-pt zero-padded Angle FFT has Dirichlet angular correlation with first null at Delta_k = 16
    """
    bw_hz = 10e6
    nf_db = 12.0
    sigma_theory = compute_thermal_noise_sigma(bw_hz, noise_figure_db=nf_db, temperature_k=REFERENCE_TEMP_K)
    expected_var = BOLTZMANN_K * REFERENCE_TEMP_K * bw_hz * (10.0 ** (nf_db / 10.0))
    assert np.isclose(sigma_theory ** 2, expected_var, rtol=1e-12)

    n_rx = 4
    n_samples = 256
    n_chirps = 256
    n_angle_fft = 64

    rng = np.random.default_rng(12345)
    iq_noise = generate_complex_awgn((n_rx, n_samples, n_chirps), sigma=sigma_theory, rng=rng)

    # 1. Raw IQ variance matches sigma_n^2 within 3%
    emp_var = float(np.mean(np.abs(iq_noise) ** 2))
    assert np.isclose(emp_var, expected_var, rtol=0.03)

    # 2. Range FFT whiteness across range bins (normalized complex autocorrelation for lag != 0)
    rng_fft = np.fft.fft(iq_noise, axis=1)  # (4, 256, 256)
    flat_rng = rng_fft.transpose(0, 2, 1).reshape(-1, n_samples)  # (1024, 256)
    lag1_corr = np.abs(np.mean(flat_rng[:, :-1] * np.conj(flat_rng[:, 1:]))) / np.mean(
        np.abs(flat_rng) ** 2
    )
    assert lag1_corr < 0.05

    # 3. 64-pt zero-padded Angle FFT Dirichlet correlation across angle bins
    # For N_rx=4 i.i.d. antennas zero-padded to N_fft=64, theoretical normalized
    # correlation between angle bins separated by dk is:
    #   |rho(dk)| = |sin(pi * N_rx * dk / N_fft) / (N_rx * sin(pi * dk / N_fft))|
    # which has its first null at dk = N_fft / N_rx = 64 / 4 = 16!
    ang_fft = np.fft.fft(rng_fft, n=n_angle_fft, axis=0)  # (64, 256, 256)
    samples = ang_fft.reshape(n_angle_fft, -1)  # (64, 65536)
    denom = float(np.mean(np.abs(samples[0]) ** 2))

    # Check empirical |rho(dk)| against theoretical Dirichlet kernel across lags 0..32
    dks = np.arange(0, 33)
    emp_corr = np.array(
        [np.abs(np.mean(samples[0] * np.conj(samples[dk]))) / denom for dk in dks]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        theory_corr = np.where(
            dks == 0,
            1.0,
            np.abs(
                np.sin(np.pi * n_rx * dks / n_angle_fft)
                / (n_rx * np.sin(np.pi * dks / n_angle_fft))
            ),
        )

    assert np.max(np.abs(emp_corr - theory_corr)) < 0.03
    # Explicit first null at Delta_k = 16
    assert emp_corr[16] < 0.03


# ---------------------------------------------------------------------------
# Verification Test #6 (CPU chunked memory-bound check)
# ---------------------------------------------------------------------------
def test_chunked_synthesis_equivalence_and_memory_bound() -> None:
    """Verify chunked path accumulation matches full matrix multiply and keeps peak RAM bounded."""
    rng = np.random.default_rng(7)
    n_paths = 400
    f0 = 77e9
    waveform = FMCWWaveform(
        n_chirps=32,
        n_samples_per_chirp=64,
        chirp_slope=20e12,
        fs=10e6,
        carrier_freq=f0,
    )
    paths = Paths(
        power=rng.uniform(1e-9, 1e-6, size=n_paths),
        phase=rng.uniform(-np.pi, np.pi, size=n_paths),
        toa=rng.uniform(1e-8, 0.5 * waveform.t_chirp, size=n_paths),
        dod_theta=np.full(n_paths, np.pi / 2),
        dod_phi=rng.uniform(-0.8, 0.8, size=n_paths),
        doa_theta=np.full(n_paths, np.pi / 2),
        doa_phi=rng.uniform(-0.8, 0.8, size=n_paths),
        carrier_freq=f0,
        doppler_vel=rng.uniform(-20.0, 20.0, size=n_paths),
    )

    tx_ant = Antenna(shape=(1, 1))
    rx_ant = Antenna(shape=(4, 1))

    ch_full = RadarChannel(tx_ant, rx_ant, waveform, chunk_size=1000)
    ch_chunked = RadarChannel(tx_ant, rx_ant, waveform, chunk_size=64)

    cube_full = ch_full.generate(paths)

    tracemalloc.start()
    cube_chunked = ch_chunked.generate(paths)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert np.allclose(cube_chunked, cube_full, rtol=1e-11, atol=1e-13)
    # Chunked peak overhead for 64 paths x 2048 samples stays well under 50 MB
    assert peak_bytes < 50 * 1024 * 1024


# ---------------------------------------------------------------------------
# Config Schema & Legacy MATLAB .m Loader Verification
# ---------------------------------------------------------------------------
def test_config_schema_and_legacy_matlab_loader() -> None:
    """Verify Bug #7 fixes (distinct antennas, rotation=None) and legacy config.m parsing."""
    legacy_m = """
    %% Sample legacy 0.x config.m
    dv.basestations = [1, 2]; % active BSs
    dv.dataset_folder = r'D:\\DeepVerse\\scenarios';
    dv.scenario = 'DT31';
    dv.scenes = [1:2:7];
    dv.camera = true;
    dv.camera_id = [1:3];
    dv.comm.enable = true;
    dv.comm.OFDM.bandwidth = 0.05; % GHz in v1
    dv.comm.OFDM.subcarriers = 512;
    dv.comm.OFDM.selected_subcarriers = [0, 1];
    dv.comm.bs_antenna.shape = [16, 4];
    dv.comm.bs_antenna.rotation = [];
    dv.comm.bs_antenna.FoV =;
    dv.comm.enable_Doppler = 1;
    dv.radar.enable = true;
    dv.radar.FMCW.Fs = 10e6;
    dv.radar.FMCW.chirp_slope = 30e12;
    dv.radar.FMCW.n_samples_per_chirp = 256;
    dv.radar.FMCW.n_chirps = 128;
    dv.radar.FMCW.T_period = 50e-6;
    """
    raw = parse_legacy_matlab_config(legacy_m)
    assert raw["scenes"] == [1, 3, 5, 7]  # Fixes 0.x swapped step/end MATLAB range bug
    assert raw["camera_id"] == [1, 2, 3]

    cfg = load_config(raw)
    assert isinstance(cfg, DeepVerseConfig)
    assert np.isclose(cfg.comm.ofdm.bandwidth_hz, 50e6)
    assert cfg.comm.enable_doppler is True
    assert cfg.comm.bs_antenna.rotation is None
    assert cfg.comm.bs_antenna.fov is None
    assert cfg.radar.fmcw.fs == 10e6
    assert cfg.radar.fmcw.t_period == 50e-6
    assert cfg.radar.carrier_freq is None  # Defaults to scenario params.mat unless overridden

    # Bug #7: distinct AntennaConfig instances (never aliased!)
    resolved = resolve_antenna_configs(cfg.comm.bs_antenna, count=3)
    assert len(resolved) == 3
    assert resolved[0] is not resolved[1]
    resolved[0].rotation = (0.0, 0.0, -45.0)
    assert resolved[1].rotation is None


def test_rf_impairments_integration_in_radar_channel() -> None:
    """Verify thermal AWGN configured via RFImpairmentsConfig injects exact IQ noise."""
    f0 = 77e9
    waveform = FMCWWaveform(
        n_chirps=16, n_samples_per_chirp=64, chirp_slope=20e12, fs=10e6, carrier_freq=f0
    )
    sigma = 1e-3
    imp = RFImpairmentsConfig(enable_noise=True, sigma_iq=sigma, seed=42)
    channel = RadarChannel(Antenna(shape=(1, 1)), Antenna(shape=(4, 1)), waveform, impairments=imp)

    empty_paths = Paths(
        power=np.array([]),
        phase=np.array([]),
        toa=np.array([]),
        dod_theta=np.array([]),
        dod_phi=np.array([]),
        doa_theta=np.array([]),
        doa_phi=np.array([]),
        carrier_freq=f0,
    )
    cube = channel.generate(empty_paths)
    emp_std = float(np.sqrt(np.mean(np.abs(cube) ** 2)))
    assert np.isclose(emp_std, sigma, rtol=0.06)
