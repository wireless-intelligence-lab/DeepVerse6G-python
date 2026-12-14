"""TDD regression tests for Audit Batch 1: Physics, RF Noise, TDM-MIMO & DSP correctness.

Every test here targets a verified bug found in the 5-agent pre-release audit.
"""

from __future__ import annotations

import numpy as np
import pytest

from deepverse.comm import DFTCodebook, MeasuredPatternCodebook, OFDMChannel
from deepverse.config import CommConfig, FMCWConfig, OFDMConfig, RFImpairmentsConfig
from deepverse.physics import (
    BOLTZMANN_K,
    REFERENCE_TEMP_K,
    SPEED_OF_LIGHT,
    Antenna,
    Paths,
    apply_if_highpass_filter,
    apply_rf_impairments,
    dbm_to_watts,
    rotate_spherical_angles,
)
from deepverse.radar import (
    FMCWWaveform,
    RadarChannel,
    angle_axis_deg,
    ca_cfar_2d,
    get_radar_preset,
    range_angle_map,
    range_doppler_map,
    tdm_doppler_compensate,
    velocity_axis_mps,
)


def _monostatic_paths(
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


# ---------------------------------------------------------------------------
# 1. tx_power_dbm scaling in apply_rf_impairments
# ---------------------------------------------------------------------------
def test_tx_power_dbm_scales_signal_amplitude() -> None:
    """Audit C1: tx_power_dbm must scale 1W-normalized IQ amplitude to physical Watts."""
    iq = np.ones((2, 16), dtype=np.complex128)
    cfg_30 = RFImpairmentsConfig(enable_noise=False, tx_power_dbm=30.0)  # 1 W -> scale = 1
    cfg_12 = RFImpairmentsConfig(enable_noise=False, tx_power_dbm=12.0)  # 15.85 mW

    out_30 = apply_rf_impairments(iq, cfg_30, fs_hz=1e6)
    out_12 = apply_rf_impairments(iq, cfg_12, fs_hz=1e6)

    assert np.allclose(out_30, iq)
    expected_scale = np.sqrt(dbm_to_watts(12.0))
    assert np.allclose(out_12, iq * expected_scale, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. OFDM thermal noise per-subcarrier BW & scalar CPE LO phase noise
# ---------------------------------------------------------------------------
def test_ofdm_thermal_noise_uses_subcarrier_bw_and_scalar_cpe_lo() -> None:
    """Audit C2: OFDM noise uses B/K (not full B) and LO phase noise is a single CPE across K."""
    k_total = 256
    bw_hz = 25.6e6  # subcarrier spacing = 100 kHz
    nf_db = 10.0

    # Pure thermal noise test on 0-path channel
    imp_noise = RFImpairmentsConfig(
        enable_noise=True,
        noise_figure_db=nf_db,
        tx_power_dbm=30.0,
        seed=7,
    )
    ofdm = OFDMChannel(
        Antenna((1, 1)),
        Antenna((1, 1)),
        carrier_freq=60e9,
        bandwidth_hz=bw_hz,
        total_subcarriers=k_total,
        selected_subcarriers=list(range(k_total)),
        impairments=imp_noise,
    )
    empty = Paths(
        power=np.array([]), phase=np.array([]), toa=np.array([]),
        dod_theta=np.array([]), dod_phi=np.array([]),
        doa_theta=np.array([]), doa_phi=np.array([]),
        carrier_freq=60e9,
    )
    # Average over 20 draws for tight empirical variance check
    rng = np.random.default_rng(123)
    vars_emp = [float(np.mean(np.abs(ofdm.generate(empty, rng=rng)) ** 2)) for _ in range(20)]
    subcarrier_bw = bw_hz / k_total
    expected_var = BOLTZMANN_K * REFERENCE_TEMP_K * subcarrier_bw * (10.0 ** (nf_db / 10.0))
    assert np.isclose(np.mean(vars_emp), expected_var, rtol=0.12)

    # LO phase noise on OFDM must apply ONE common phase error (CPE) across all subcarriers
    imp_lo = RFImpairmentsConfig(enable_noise=False, lo_phase_noise_std_rad=0.5, tx_power_dbm=30.0, seed=9)
    ofdm_clean = OFDMChannel(
        Antenna((1, 1)), Antenna((1, 1)), carrier_freq=60e9, bandwidth_hz=bw_hz,
        total_subcarriers=64, selected_subcarriers=list(range(16)),
    )
    ofdm_lo = OFDMChannel(
        Antenna((1, 1)), Antenna((1, 1)), carrier_freq=60e9, bandwidth_hz=bw_hz,
        total_subcarriers=64, selected_subcarriers=list(range(16)), impairments=imp_lo,
    )
    p = _monostatic_paths([15.0], [0.0], [0.0], [1e-4], carrier_freq=60e9)
    h_clean = ofdm_clean.generate(p)[0, 0]
    h_lo = ofdm_lo.generate(p)[0, 0]
    phase_diffs = np.angle(h_lo / h_clean)
    # Every subcarrier must experience the exact same scalar CPE phase shift
    assert np.allclose(phase_diffs, phase_diffs[0], atol=1e-12)
    assert abs(phase_diffs[0]) > 1e-4

    # IF HPF is a time-domain filter and must be rejected on frequency-domain OFDM
    imp_hpf = RFImpairmentsConfig(enable_noise=False, if_hpf_cutoff_hz=1e5)
    ofdm_bad = OFDMChannel(
        Antenna((1, 1)), Antenna((1, 1)), carrier_freq=60e9, bandwidth_hz=bw_hz,
        total_subcarriers=64, selected_subcarriers=[0, 1], impairments=imp_hpf,
    )
    with pytest.raises(ValueError, match="if_hpf_cutoff_hz"):
        ofdm_bad.generate(p)


def test_ofdm_from_config_forwards_centered_subcarriers_and_antenna_gain() -> None:
    """Audit I5: OFDMConfig.centered_subcarriers & antenna_gain_dbi work through from_config."""
    ccfg = CommConfig(
        enable=True,
        ofdm=OFDMConfig(
            bandwidth_hz=50e6,
            subcarriers=64,
            selected_subcarriers=[0, 32],
            centered_subcarriers=True,
        ),
        impairments=RFImpairmentsConfig(enable_noise=False, antenna_gain_dbi=6.0, tx_power_dbm=30.0),
    )
    ch = OFDMChannel.from_config(Antenna((1, 1)), Antenna((1, 1)), ccfg, carrier_freq=60e9)
    assert ch.centered_subcarriers is True
    assert np.isclose(ch.subcarrier_freqs[1], 0.0)  # DC at index K/2 = 32
    assert ch.impairments is not None and ch.impairments.antenna_gain_dbi == 6.0


# ---------------------------------------------------------------------------
# 3. TDM-MIMO velocity scaling, virtual array ordering, spillover & Doppler comp
# ---------------------------------------------------------------------------
def test_tdm_mimo_velocity_axis_and_virtual_array_ordering() -> None:
    """Audit C3 & C4: TDM-MIMO velocity scales by N_tx_active and virtual ULA ordering is monotonic."""
    f0 = 77e9
    # 2-Tx x 4-Rx azimuth ULA: Tx at y=[0, 2.0], Rx at y=[0, 0.5, 1.0, 1.5] -> 8-elem virtual ULA at 0.5*lambda
    tx_ant = Antenna(positions_lambda=[(0.0, 0.0, 0.0), (0.0, 2.0, 0.0)], phase_sign=1)
    rx_ant = Antenna(positions_lambda=[(0.0, 0.5 * i, 0.0) for i in range(4)], phase_sign=1)
    wf = FMCWWaveform(
        n_chirps=64,
        n_samples_per_chirp=128,
        chirp_slope=20e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=40e-6,
        tdm_mimo=True,
        active_tx_mask=[True, True],
    )

    assert np.isclose(wf.effective_t_period, 80e-6)
    assert np.isclose(wf.t_frame, 64 * 80e-6)

    # Static off-boresight target at +25 deg -> virtual 8-element ULA must peak sharply at +25 deg
    paths_static = _monostatic_paths([20.0], [0.0], [+25.0], [1e-5], carrier_freq=f0)
    cube_static = RadarChannel(tx_ant, rx_ant, wf).generate(paths_static)
    ra = range_angle_map(cube_static, n_angle_fft=128, range_window="hann")
    _, a_idx = np.unravel_index(np.argmax(ra), ra.shape)
    a_axis = angle_axis_deg(128, spacing_lambda=0.5, phase_sign=1)
    assert abs(a_axis[a_idx] - 25.0) <= 2.0

    # Moving target at v_r = +5 m/s -> velocity_axis_mps must locate peak at +5 m/s (NOT +10 m/s!)
    paths_mov = _monostatic_paths([20.0], [+5.0], [+25.0], [1e-5], carrier_freq=f0)
    cube_mov = RadarChannel(tx_ant, rx_ant, wf).generate(paths_mov)
    rd = range_doppler_map(cube_mov, range_window="hann", doppler_window="hann")
    _, d_idx = np.unravel_index(np.argmax(rd), rd.shape)
    v_axis = velocity_axis_mps(wf)
    assert abs(v_axis[d_idx] - 5.0) <= wf.velocity_resolution

    # TDM Doppler compensation restores accurate +25 deg angle for a fast moving target (v_r=+10 m/s)
    paths_fast = _monostatic_paths([20.0], [+10.0], [+25.0], [1e-5], carrier_freq=f0)
    cube_fast = RadarChannel(tx_ant, rx_ant, wf).generate(paths_fast)
    rd_4d = np.fft.fftshift(np.fft.fft2(cube_fast, axes=(-2, -1)), axes=-1)
    rd_comp = tdm_doppler_compensate(rd_4d, n_tx_active=2, doppler_axis=-1, tx_axis=1, shifted=True)
    # Pick target (r, d) peak and check Angle FFT across virtual array (tx slow, rx fast)
    rd_pow = np.mean(np.abs(rd_comp) ** 2, axis=(0, 1))
    pr, pd = np.unravel_index(np.argmax(rd_pow), rd_pow.shape)
    virtual_vec = rd_comp[:, :, pr, pd].T.reshape(-1)  # (N_tx * N_rx,) = (8,)
    ang_spec = np.fft.fftshift(np.fft.fft(virtual_vec, n=128))
    assert abs(a_axis[int(np.argmax(np.abs(ang_spec)))] - 25.0) <= 2.0


def test_tdm_mimo_spillover_uses_previous_tx_steering() -> None:
    """Audit C5: TDM-MIMO spillover into chirp 0 of Tx1 comes from Tx0's steering vector."""
    f0 = 77e9
    # Non-stop TDM chirps (t_pause = 0) so tau0 > t_pause creates spillover into chirp 0 of Tx1!
    wf = FMCWWaveform(
        n_chirps=2,
        n_samples_per_chirp=64,
        chirp_slope=10e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=6.4e-6,  # t_pause = 0
        tdm_mimo=True,
        active_tx_mask=[True, True],
    )
    tx_ant = Antenna(positions_lambda=[(0.0, 0.0, 0.0), (0.0, 2.0, 0.0)], phase_sign=1)
    rx_ant = Antenna(shape=(1, 1))
    # Target with tau = 2.0 us -> samples t_fast < 2.0 us on Tx1 chirp 0 receive Tx0 chirp 0 spillover!
    paths = _monostatic_paths([300.0], [0.0], [30.0], [1e-5], carrier_freq=f0)
    cube = RadarChannel(tx_ant, rx_ant, wf).generate(paths)
    # At sample 0 (t_fast = 0 < tau): Tx0 chirp 0 has NO previous chirp -> 0; Tx1 chirp 0 HAS Tx0 spillover -> non-zero!
    assert np.isclose(abs(cube[0, 0, 0, 0]), 0.0)
    assert abs(cube[0, 1, 0, 0]) > 0.0


# ---------------------------------------------------------------------------
# 4. Elevation combining conjugate, FoV wrapping, cosine_q==0, complex pattern phase
# ---------------------------------------------------------------------------
def test_elevation_combining_uses_hermitian_conjugate() -> None:
    """Audit C9: w_el = a_el(theta_0) must maximize gain at theta_0 (w^H a), not mirror to pi - theta_0."""
    theta_target = np.radians(105.0)  # 15 deg downtilt
    theta_mirror = np.radians(75.0)   # 15 deg uptilt
    dz = 0.5
    z_idx = np.arange(4, dtype=np.float64)
    w_el = np.exp(1j * 2.0 * np.pi * dz * z_idx * np.cos(theta_target)) / 2.0

    ant = Antenna(shape=(4, 4), spacing=0.5, phase_sign=1, elevation_combining_weights=w_el)
    resp = ant.array_response_vector(
        np.array([theta_target, theta_mirror]),
        np.array([0.0, 0.0]),
    )
    gain_target = float(np.linalg.norm(resp[:, 0]))
    gain_mirror = float(np.linalg.norm(resp[:, 1]))
    assert gain_target > 3.5 * gain_mirror


def test_fov_wraps_0_to_2pi_and_cosine_q_zero_blocks_back_hemisphere() -> None:
    """Audit C7 & I6: phi=350 deg is in [-90, 90] FoV when rotation=None; cosine_q=0 zeros back lobe."""
    ant_fov = Antenna(rotation=None, fov=(180.0, 180.0))
    theta = np.radians([90.0, 90.0])
    phi = np.radians([350.0, 180.0])  # 350 deg == -10 deg (front), 180 deg (back)
    assert np.array_equal(ant_fov.is_in_fov(theta, phi), [True, False])

    ant_cos0 = Antenna(radiation_pattern="cosine_q", cosine_q=0.0)
    g = ant_cos0.element_pattern_gain(theta, np.radians([0.0, 180.0]))
    assert np.allclose(g, [1.0, 0.0])

    # Empty array rotation must not crash
    t_empty, p_empty = rotate_spherical_angles(np.array([]), np.array([]), (0.0, 0.0, -45.0))
    assert t_empty.size == 0 and p_empty.size == 0


def test_apply_antennas_preserves_complex_custom_pattern_phase() -> None:
    """Audit I4: complex phase of custom_pattern_fn must propagate into Paths.phase."""
    ant_tx = Antenna(
        radiation_pattern="custom",
        custom_pattern_fn=lambda t, p: np.full_like(t, 2.0 * np.exp(1j * 0.4), dtype=np.complex128),
    )
    ant_rx = Antenna(
        radiation_pattern="custom",
        custom_pattern_fn=lambda t, p: np.full_like(t, 1.5 * np.exp(1j * 0.3), dtype=np.complex128),
    )
    raw = _monostatic_paths([10.0], [0.0], [0.0], [1.0], carrier_freq=60e9)
    applied = raw.apply_antennas(ant_tx, ant_rx)
    assert np.isclose(applied.power[0], 9.0)  # |2|^2 * |1.5|^2 = 9
    assert np.isclose(applied.phase[0], 0.7)  # 0.4 + 0.3


# ---------------------------------------------------------------------------
# 5. NaN resilience in Paths, FMCWConfig adc_start_time, IF HPF steady init
# ---------------------------------------------------------------------------
def test_nan_path_does_not_wipe_out_valid_paths_or_poison_top_k() -> None:
    """Audit S5: a single NaN power must be discarded, not wipe all paths or win top_k."""
    p = Paths(
        power=np.array([1e-5, np.nan, 5e-6]),
        phase=np.array([0.0, 0.0, 0.0]),
        toa=np.array([1e-7, 2e-7, 3e-7]),
        dod_theta=np.full(3, np.pi / 2),
        dod_phi=np.zeros(3),
        doa_theta=np.full(3, np.pi / 2),
        doa_phi=np.zeros(3),
        carrier_freq=77e9,
    )
    pruned = p.prune_by_power(-60.0)
    assert pruned.num_paths == 2
    assert np.all(np.isfinite(pruned.power))

    top2 = p.top_k(2)
    assert top2.num_paths == 2
    assert np.all(np.isfinite(top2.power))
    assert np.allclose(top2.power, [1e-5, 5e-6])


def test_fmcw_config_validates_adc_start_time_and_hpf_steady_init() -> None:
    """Audit C8 & I3: FMCWConfig accounts for adc_start_time; IF HPF avoids DC step ringing."""
    with pytest.raises(ValueError, match="adc_start_time"):
        FMCWConfig(fs=10e6, n_samples_per_chirp=256, adc_start_time=6e-6, t_period=28e-6)

    cfg = FMCWConfig(fs=10e6, n_samples_per_chirp=256, adc_start_time=6e-6, t_period=60e-6)
    wf = FMCWWaveform.from_config(cfg, carrier_freq=77e9)
    assert np.isclose(cfg.t_pause, wf.t_pause)

    # Constant DC signal through steady-state-initialized HPF must be ~0 from sample 0 (no ringing!)
    dc = np.ones((1, 256), dtype=np.complex128)
    out = apply_if_highpass_filter(dc, fs_hz=10e6, cutoff_hz=175e3, order=2, axis=-1)
    assert np.max(np.abs(out)) < 1e-10


# ---------------------------------------------------------------------------
# 6. Multi-look ca_cfar_2d & MeasuredPatternCodebook u-space weighting
# ---------------------------------------------------------------------------
def test_ca_cfar_2d_multi_look_and_no_border_self_masking() -> None:
    """Audit C6: multi-look CFAR uses exact F-distribution threshold and never self-masks borders."""
    # 1. Border target at row 2 (within guard+training of top edge) must still be detected!
    rng = np.random.default_rng(42)
    # 250-look averaged Gamma noise (mean=1.0, small variance ~ 1/250)
    pmap = rng.gamma(shape=250.0, scale=1.0 / 250.0, size=(64, 64))
    pmap[2, 20] = 3.0  # Moderate 4.8 dB target right near top border!
    det, _ = ca_cfar_2d(pmap, guard_cells=(2, 2), training_cells=(6, 6), pfa=1e-4, n_looks=250)
    assert bool(det[2, 20]) is True
    assert int(np.sum(det)) < 10


def test_measured_pattern_codebook_u_space_weighting_removes_off_boresight_bias() -> None:
    """Audit I2: identical-gain narrow beams at 0 deg vs 60 deg must give equal power for equal-SNR targets."""
    angles_deg = np.linspace(-80.0, 80.0, 321)
    # Uniform all-ones pattern vs narrow beams at 0 deg and 60 deg; for a unit-norm ULA steering
    # vector h(phi_0), integral |f(phi)^H h(phi_0)|^2 du = 2/N_ant independent of phi_0!
    n_ant = 16
    ant = Antenna(shape=(n_ant, 1), spacing=0.5, phase_sign=1)
    flat_pat = np.ones((1, angles_deg.size), dtype=np.float64)
    cb = MeasuredPatternCodebook(n_ant, flat_pat, angles_deg, spacing=0.5, phase_sign=1)

    h_0 = ant.array_response_vector(np.array([np.pi / 2.0]), np.radians([0.0]))[:, 0]
    h_60 = ant.array_response_vector(np.array([np.pi / 2.0]), np.radians([60.0]))[:, 0]

    p_0 = cb.beam_powers(h_0)[0]
    p_60 = cb.beam_powers(h_60)[0]
    # Without cos(phi) du weighting, p_60 / p_0 is ~2.0 (+3 dB bias); with weighting it is ~1.0!
    assert np.isclose(p_60 / p_0, 1.0, rtol=0.10)


def test_get_radar_preset_accepts_num_paths_and_shape_override() -> None:
    """Audit S6/C5: get_radar_preset accepts num_paths & clears positions_lambda if shape overridden."""
    cfg = get_radar_preset(
        "TI_AWR2243_SIMO",
        num_paths=500,
        min_path_power_db_rel=-50.0,
        rx_antenna={"shape": (8, 1)},
    )
    assert cfg.num_paths == 500
    assert cfg.min_path_power_db_rel == -50.0
    assert cfg.rx_antenna.shape == (8, 1)
    assert cfg.rx_antenna.positions_lambda is None


def test_tdm_mimo_spillover_matches_tx0_phase_and_torch_parity() -> None:
    """Verify TDM-MIMO spillover carries Tx0's steering phase and matches between NumPy and PyTorch."""
    f0 = 77e9
    wf = FMCWWaveform(
        n_chirps=2,
        n_samples_per_chirp=64,
        chirp_slope=10e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=6.4e-6,  # t_pause = 0
        tdm_mimo=True,
        active_tx_mask=[True, True],
    )
    tx_ant = Antenna(positions_lambda=[(0.0, 0.0, 0.0), (0.0, 2.0, 0.0)], phase_sign=1)
    rx_ant = Antenna(shape=(1, 1))
    # Target at phi = 15 deg so a_tx[0] = 1, a_tx[1] = exp(j * 4*pi * sin(15 deg)) != 1
    paths = _monostatic_paths([300.0], [0.0], [15.0], [1e-5], carrier_freq=f0)
    cube_np = RadarChannel(tx_ant, rx_ant, wf, backend="numpy").generate(paths)

    # Compare spillover sample on Tx1 chirp 0 against an identical 1-Tx run shifted by t_period
    tx0_only = Antenna(positions_lambda=[(0.0, 0.0, 0.0)], phase_sign=1)
    wf_1tx = FMCWWaveform(
        n_chirps=2,
        n_samples_per_chirp=64,
        chirp_slope=10e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=6.4e-6,
    )
    cube_ref = RadarChannel(tx0_only, rx_ant, wf_1tx, backend="numpy").generate(paths)
    # Chirp 1 sample 0 of 1-Tx run is pure spillover from Tx0 chirp 0 -> must equal Tx1 chirp 0 sample 0!
    assert np.isclose(cube_np[0, 1, 0, 0], cube_ref[0, 0, 0, 1], rtol=1e-12, atol=1e-15)

    # Verify PyTorch CPU matches NumPy to machine precision on TDM-MIMO with spillover
    cube_pt = RadarChannel(tx_ant, rx_ant, wf, backend="torch", device="cpu").generate(paths)
    assert np.allclose(cube_pt, cube_np, rtol=1e-10, atol=1e-12)


def test_edge_guards_empty_synth_adc_mti_and_nan_codebook() -> None:
    """Verify edge-case guards: P=0 synth, empty ADC, 1-chirp two_pulse MTI, coherent+MTI, NaN beams."""
    from deepverse.physics import apply_adc_quantization
    from deepverse.radar import mti_filter

    wf = FMCWWaveform(n_chirps=4, n_samples_per_chirp=16, chirp_slope=10e12, fs=5e6, carrier_freq=77e9)
    empty_w = wf.synthesize_path_chunk(np.array([]), np.array([]), np.array([]), np.array([]))
    assert empty_w.shape == (0, 64)

    empty_iq = np.empty((0, 16), dtype=np.complex128)
    assert apply_adc_quantization(empty_iq, n_bits=8).shape == (0, 16)

    one_chirp = np.ones((2, 1, 16, 1), dtype=np.complex128)
    with pytest.raises(ValueError, match="two_pulse"):
        mti_filter(one_chirp, method="two_pulse")

    cube = np.ones((2, 1, 16, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="coherent_zero_doppler"):
        range_angle_map(cube, mti=True, mti_method="mean_sub", chirp_reduce="coherent_zero_doppler")

    # Codebook with NaN in one beam does not select the NaN beam
    cb = DFTCodebook(num_antennas=4, num_beams=4)
    h = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.complex128)
    h_nan = np.array([np.nan, 1.0, 1.0, 1.0], dtype=np.complex128)
    with pytest.raises(ValueError, match="non-finite"):
        cb.best_beam(h_nan)
    assert 0 <= cb.best_beam(h) < 4


def test_mat_path_reader_respects_params_transmit_power(tmp_path) -> None:
    """Audit C1: MatPathReader normalizes received dBm using params.mat transmit_power."""
    import scipy.io
    from deepverse.io import MatPathReader, ScenarioCatalog

    for sim_tx_dbm in (0.0, 10.0, 30.0):
        sc = tmp_path / f"sc_{int(sim_tx_dbm)}"
        (sc / "wireless" / "scene_0").mkdir(parents=True)
        scipy.io.savemat(
            sc / "wireless" / "params.mat",
            {
                "carrier_freq": np.array([[60e9]]),
                "transmit_power": np.array([[sim_tx_dbm]]),
                "num_BS": np.array([[1]]),
                "user_grids": np.array([[1, 1, 1]]),
                "doppler_available": np.array([[1]]),
                "dual_polar_available": np.array([[0]]),
            },
        )
        # Same physical 85 dB path loss -> received dBm = sim_tx_dbm - 85.0
        p_mat = np.zeros((10, 1), dtype=np.float64)
        p_mat[1] = [1e-7]
        p_mat[2] = [sim_tx_dbm - 85.0]
        p_mat[4] = [90.0]
        p_mat[6] = [90.0]
        p_mat[7] = [np.nan]  # Also test NaN LoS safety
        outer = np.empty((1, 1), dtype=object)
        inner = np.empty((1, 1), dtype=object)
        inner[0, 0] = p_mat
        outer[0, 0] = inner
        scipy.io.savemat(
            sc / "wireless" / "scene_0" / "BS1_BS.mat",
            {"channels": outer, "rx_locs": np.array([[0.0, 0.0, 5.0, 0.0, 0.0]])},
        )
        cat = ScenarioCatalog.discover(sc, use_cache=False)
        reader = MatPathReader(cat)
        link = reader.load_bs_bs(0, 0, 0)
        # Regardless of sim_tx_dbm, 1W-normalized channel power gain must be exact 10^(-85/10)!
        assert np.isclose(link.paths.power[0], 10.0 ** (-8.5), rtol=1e-12, atol=0.0)
        assert link.paths.los is not None and int(link.paths.los[0]) == -1
