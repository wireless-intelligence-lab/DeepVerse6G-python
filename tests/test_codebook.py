"""Beamforming codebook & complex phase-invariance tests (Blueprint Verification Test #4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io

from deepverse.comm import DFTCodebook, MeasuredPatternCodebook, OFDMChannel
from deepverse.physics import Antenna, Paths


# ---------------------------------------------------------------------------
# Verification Test #4: Complex Phase-Invariance Codebook Test
# ---------------------------------------------------------------------------
def test_dft_codebook_complex_phase_invariance() -> None:
    """Blueprint Test #4 (Bug #10 fix): beam selection must be 100% invariant to e^{j*psi}."""
    n_ant = 16
    n_beams = 64
    cb = DFTCodebook(num_antennas=n_ant, num_beams=n_beams, spacing=0.5, phase_sign=1)

    rng = np.random.default_rng(2026)
    # Multi-subcarrier OFDM-like channel (1, N_ant, K)
    tx_ant = Antenna(shape=(n_ant, 1), spacing=0.5, phase_sign=1)
    rx_ant = Antenna(shape=(1, 1))
    paths = Paths(
        power=np.array([1e-5, 2e-6]),
        phase=np.array([0.4, -1.2]),
        toa=np.array([60e-9, 110e-9]),
        dod_theta=np.radians([90.0, 90.0]),
        dod_phi=np.radians([18.0, -35.0]),
        doa_theta=np.radians([90.0, 90.0]),
        doa_phi=np.radians([0.0, 0.0]),
        carrier_freq=60e9,
    )
    ofdm = OFDMChannel(
        tx_antenna=tx_ant,
        rx_antenna=rx_ant,
        carrier_freq=60e9,
        bandwidth_hz=50e6,
        total_subcarriers=64,
        selected_subcarriers=list(range(16)),
    )
    h_base = ofdm.generate(paths)  # (1, 16, 16)

    ref_powers = cb.beam_powers(h_base)
    ref_best = cb.best_beam(h_base)

    # Beam powers must be strictly real and non-negative
    assert np.isrealobj(ref_powers)
    assert np.all(ref_powers >= 0.0)

    # Selected beam angle should point right near the dominant +18 deg path
    assert abs(cb.beam_angles_deg[ref_best] - 18.0) < 2.5

    # Test 50 random global phase rotations psi in [0, 2*pi)
    for psi in rng.uniform(0.0, 2.0 * np.pi, size=50):
        h_rot = h_base * np.exp(1j * psi)
        powers_rot = cb.beam_powers(h_rot)
        assert np.allclose(powers_rot, ref_powers, rtol=1e-12, atol=1e-15)
        assert cb.best_beam(h_rot) == ref_best


def test_measured_pattern_codebook_phase_invariance_and_chamber_offset(tmp_path: Path) -> None:
    """Verify MeasuredPatternCodebook phase invariance, .mat dir loading, and chamber offset."""
    n_ant = 16
    angles_deg = np.linspace(-60.0, 60.0, 121)
    beam_centers = np.linspace(-45.0, 45.0, 7)

    # Write synthetic chamber-measured Gaussian beam patterns into .mat files
    for idx, center in enumerate(beam_centers):
        pat = np.exp(-0.5 * ((angles_deg - center) / 4.0) ** 2)
        scipy.io.savemat(tmp_path / f"beam_{idx + 1}.mat", {"pattern": pat, "angles": angles_deg})

    chamber_offset = 5.0
    cb = MeasuredPatternCodebook.from_mat_dir(
        tmp_path,
        num_antennas=n_ant,
        pattern_key="pattern",
        angle_key="angles",
        chamber_offset_deg=chamber_offset,
        boresight_rotation_deg=-90.0,
    )
    assert cb.num_beams == 7
    assert cb.chamber_offset_deg == 5.0
    assert cb.boresight_rotation_deg == -90.0

    # Target at local angle = +10 deg corresponds to chamber angle 10 + 5 = +15 deg (beam index 4)
    ant = Antenna(shape=(n_ant, 1), spacing=0.5, phase_sign=1)
    h = ant.array_response_vector(np.array([np.pi / 2.0]), np.radians([10.0]))[:, 0]

    ref_powers = cb.beam_powers(h)
    ref_best = cb.best_beam(h)
    assert ref_best == 4  # beam_centers[4] == +15.0 deg

    rng = np.random.default_rng(99)
    for psi in rng.uniform(0.0, 2.0 * np.pi, size=30):
        h_rot = h * np.exp(1j * psi)
        assert np.allclose(cb.beam_powers(h_rot), ref_powers, rtol=1e-12, atol=1e-15)
        assert cb.best_beam(h_rot) == ref_best
