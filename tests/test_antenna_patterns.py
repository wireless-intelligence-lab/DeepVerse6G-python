"""Analytic antenna rotation, phase-sign, pattern, and sub-array combining tests.

Covers Blueprint Section 5 Verification Test #2 (Azimuth Sign & Rotation Test) plus
radiation patterns, FoV masking, hardware elevation combining, and non-mutating
Paths multi-orientation sweeps.
"""

from __future__ import annotations

import numpy as np
import pytest

from deepverse.comm import OFDMChannel
from deepverse.physics import SPEED_OF_LIGHT, Antenna, Paths, rotate_spherical_angles


# ---------------------------------------------------------------------------
# Verification Test #2: Azimuth Sign & Rotation Test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("phase_sign", [1, -1])
def test_azimuth_sign_and_bs_rotation(phase_sign: int) -> None:
    """Blueprint Test #2: single target at phi=+20 deg with BS rotation [0, 0, -45 deg].

    Verifies:
    - Local azimuth is phi_local = +20 - (-45) = +65 deg
    - Angle FFT peak matches analytical (N_FFT / 2) * sin(phi_local) * phase_sign
    - Flipping phase_sign from +1 to -1 cleanly reverses the angle bin (k -> -k)
    """
    n_ant = 16
    n_fft = 256
    phi_global_deg = 20.0
    bs_rotation = (0.0, 0.0, -45.0)  # (gamma, beta, alpha)

    theta_g = np.array([np.pi / 2.0])
    phi_g = np.array([np.radians(phi_global_deg)])

    theta_l, phi_l = rotate_spherical_angles(theta_g, phi_g, bs_rotation)
    assert np.isclose(np.degrees(theta_l[0]), 90.0, atol=1e-10)
    assert np.isclose(np.degrees(phi_l[0]), 65.0, atol=1e-10)

    ant = Antenna(shape=(n_ant, 1), spacing=0.5, rotation=bs_rotation, phase_sign=phase_sign)
    steering = ant.array_response_vector(theta_l, phi_l)[:, 0]  # (N_ant,)

    spectrum = np.fft.fftshift(np.fft.fft(steering, n=n_fft))
    peak_shifted = int(np.argmax(np.abs(spectrum)))
    peak_bin = peak_shifted - (n_fft // 2)

    expected_bin = phase_sign * (n_fft / 2.0) * np.sin(phi_l[0])
    assert abs(peak_bin - expected_bin) <= 0.6


def test_reversed_rx_positions_mirrors_azimuth() -> None:
    """Physical Rx0->Rx3 ordering along -y mirrors azimuth spectrum identically to phase_sign=-1."""
    n_ant = 4
    pos_neg_y = np.array([[0.0, -0.5 * i, 0.0] for i in range(n_ant)])
    ant_pos_flip = Antenna(positions_lambda=pos_neg_y, phase_sign=1)
    ant_sign_flip = Antenna(shape=(n_ant, 1), spacing=0.5, phase_sign=-1)

    theta = np.array([np.pi / 2.0, np.pi / 2.0])
    phi = np.radians([-30.0, 25.0])
    assert np.allclose(
        ant_pos_flip.array_response_vector(theta, phi),
        ant_sign_flip.array_response_vector(theta, phi),
        atol=1e-12,
    )


def test_radiation_patterns_and_fov() -> None:
    """Verify isotropic, halfwave-dipole, cosine^q, 3GPP 38.901, custom patterns and FoV."""
    theta = np.radians([90.0, 90.0, 0.0])  # boresight, 60 deg off-az, pole
    phi = np.radians([0.0, 60.0, 0.0])

    # Isotropic
    ant_iso = Antenna(radiation_pattern="isotropic")
    assert np.allclose(ant_iso.element_pattern_gain(theta, phi), [1.0, 1.0, 1.0])

    # Halfwave dipole: 1 at horizon (90 deg), 0 at poles (0 deg)
    ant_dip = Antenna(radiation_pattern="halfwave-dipole")
    g_dip = ant_dip.element_pattern_gain(theta, phi)
    assert np.isclose(g_dip[0], 1.0)
    assert np.isclose(g_dip[1], 1.0)
    assert np.isclose(g_dip[2], 0.0, atol=1e-12)

    # Cosine^q patch (power = cos^q -> amplitude = cos^(q/2)): at 60 deg, cos(60)=0.5
    ant_cos = Antenna(radiation_pattern="cosine_q", cosine_q=2.0)
    g_cos = ant_cos.element_pattern_gain(theta, phi)
    assert np.isclose(g_cos[0], 1.0)
    assert np.isclose(g_cos[1], 0.5)
    assert np.isclose(g_cos[2], 0.0, atol=1e-12)

    # 3GPP TR 38.901: 0 dB at boresight, attenuated off-boresight
    ant_3gpp = Antenna(radiation_pattern="3gpp_38901")
    g_3gpp = ant_3gpp.element_pattern_gain(theta, phi)
    assert np.isclose(g_3gpp[0], 1.0)
    assert g_3gpp[1] < 0.5
    assert g_3gpp[2] < 0.1

    # Custom callable pattern
    ant_custom = Antenna(
        radiation_pattern="custom",
        custom_pattern_fn=lambda t, p: 0.5 * np.ones_like(t),
    )
    assert np.allclose(ant_custom.element_pattern_gain(theta, phi), 0.5)

    # FoV filtering
    ant_fov = Antenna(fov=(90.0, 60.0))  # az in [-45, 45], el in [60, 120]
    in_fov = ant_fov.is_in_fov(theta, phi)
    assert np.array_equal(in_fov, [True, False, False])


def test_hardware_elevation_combining_16x4_upa() -> None:
    """Verify 16x4 UPA with fixed elevation weights collapses to 16 azimuth ports cleanly."""
    w_el = np.array([1.0, 1.0, 1.0, 1.0]) / 2.0  # unit-norm uniform elevation combiner
    bs_ant = Antenna(shape=(16, 4), spacing=0.5, elevation_combining_weights=w_el)
    ue_ant = Antenna(shape=(1, 1))

    assert bs_ant.num_elements == 64
    assert bs_ant.num_ports == 16

    # Horizon path (theta=90 deg): all 4 vertical elements are in phase -> sum(w_el) = 2.0
    theta = np.array([np.pi / 2.0])
    phi = np.radians([15.0])
    combined = bs_ant.array_response_vector(theta, phi)  # (16, 1)
    ula_16 = Antenna(shape=(16, 1), spacing=0.5).array_response_vector(theta, phi)
    assert combined.shape == (16, 1)
    assert np.allclose(combined, 2.0 * ula_16, atol=1e-12)

    # End-to-end OFDM channel shape uses num_ports=16
    paths = Paths(
        power=np.array([1e-5]),
        phase=np.array([0.0]),
        toa=np.array([100e-9]),
        dod_theta=theta,
        dod_phi=phi,
        doa_theta=theta,
        doa_phi=np.array([0.0]),
        carrier_freq=60e9,
    )
    ofdm = OFDMChannel(
        tx_antenna=bs_ant,
        rx_antenna=ue_ant,
        carrier_freq=60e9,
        bandwidth_hz=50e6,
        total_subcarriers=64,
        selected_subcarriers=[0, 1, 2, 3],
    )
    h = ofdm.generate(paths)
    assert h.shape == (1, 16, 4)


def test_non_mutating_paths_rapid_angle_sweep() -> None:
    """Verify raw global Paths is never mutated so repeated orientation/FoV sweeps reuse all paths."""
    raw_paths = Paths(
        power=np.array([1e-5, 2e-5]),
        phase=np.array([0.0, 0.5]),
        toa=np.array([50e-9, 80e-9]),
        dod_theta=np.radians([90.0, 90.0]),
        dod_phi=np.radians([-60.0, +60.0]),
        doa_theta=np.radians([90.0, 90.0]),
        doa_phi=np.radians([0.0, 0.0]),
        carrier_freq=60e9,
    )
    rx_iso = Antenna(shape=(1, 1))

    # Narrow 60-deg FoV looking at -60 deg sees only path 0
    tx_left = Antenna(shape=(8, 1), rotation=(0.0, 0.0, -60.0), fov=(60.0, 180.0))
    p_left = raw_paths.apply_antennas(tx_left, rx_iso)
    assert p_left.num_paths == 1
    assert np.isclose(p_left.power[0], 1e-5)

    # Raw paths must remain completely intact for the next sweep!
    assert raw_paths.num_paths == 2
    assert raw_paths.antenna_applied is False

    # Same raw_paths rotated to +60 deg now sees path 1 cleanly
    tx_right = Antenna(shape=(8, 1), rotation=(0.0, 0.0, +60.0), fov=(60.0, 180.0))
    p_right = raw_paths.apply_antennas(tx_right, rx_iso)
    assert p_right.num_paths == 1
    assert np.isclose(p_right.power[0], 2e-5)

    # Double-applying antennas to an already-transformed Paths still raises cleanly
    with pytest.raises(RuntimeError, match="already been applied"):
        p_right.apply_antennas(tx_left, rx_iso)
