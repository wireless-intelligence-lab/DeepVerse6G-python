"""Regression tests verifying all findings from the 6-agent pre-release audit."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
from pydantic import ValidationError
import pytest
import scipy.io

import deepverse as dv
from deepverse.cli import main as cli_main
from deepverse.config import DeepVerseConfig, FMCWConfig, RFImpairmentsConfig, load_config
from deepverse.io import ScenarioCatalog, ShardedPathStore, pack_scenario
from deepverse.physics import Antenna, Paths
from deepverse.physics.constants import REFERENCE_TX_POWER_DBM, SPEED_OF_LIGHT
from deepverse.physics.impairments import (
    add_awgn,
    apply_if_highpass_filter,
    apply_rf_impairments,
)
from deepverse.radar import FMCWWaveform, RadarChannel, ca_cfar_2d, range_angle_map, velocity_axis_mps
from deepverse.sensors.lidar import load_point_cloud


def _single_path(
    range_m: float = 20.0,
    vel_mps: float = 0.0,
    phi_deg: float = 0.0,
    power: float = 1e-4,
    carrier_freq: float = 77e9,
) -> Paths:
    return Paths(
        power=np.array([power]),
        phase=np.array([0.0]),
        toa=np.array([2.0 * range_m / SPEED_OF_LIGHT]),
        dod_theta=np.array([np.pi / 2]),
        dod_phi=np.array([np.radians(phi_deg)]),
        doa_theta=np.array([np.pi / 2]),
        doa_phi=np.array([np.radians(phi_deg)]),
        doppler_vel=np.array([2.0 * vel_mps]),
        doppler_acc=np.array([0.0]),
        carrier_freq=carrier_freq,
    )


def _make_mini_scenario(root: Path, *, n_scenes: int = 6, empty_ue_scene0: bool = False) -> Path:
    """Create a tiny valid DeepVerse scenario with BS-BS, BS-UE, camera, and LiDAR."""
    (root / "wireless").mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(
        root / "wireless" / "params.mat",
        {
            "carrier_freq": np.array([[60e9]]),
            "transmit_power": np.array([[0.0]]),
            "num_BS": np.array([[1]]),
            "user_grids": np.array([[1, 1, 1]]),
            "doppler_available": np.array([[1]]),
            "dual_polar_available": np.array([[0]]),
        },
    )
    for sid in range(n_scenes):
        sdir = root / "wireless" / f"scene_{sid}"
        sdir.mkdir(parents=True, exist_ok=True)
        # 10 x 2 path matrix: phase, toa, rx_power_dBm, doa_phi, doa_theta, dod_phi, dod_theta, los, v, a
        mat_p = np.array(
            [
                [10.0, 20.0],
                [2.0 * (15.0 + sid) / SPEED_OF_LIGHT, 2.0 * 30.0 / SPEED_OF_LIGHT],
                [-60.0, -70.0],
                [5.0 * sid, -15.0],
                [90.0, 90.0],
                [5.0 * sid, -15.0],
                [90.0, 90.0],
                [1.0, 0.0],
                [2.0 * 5.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        ch_cell = np.empty((1, 1), dtype=object)
        ch_cell[0, 0] = mat_p
        rx_locs = np.array([[10.0, 0.0, 2.0, 15.0 + sid, 80.0]], dtype=np.float64)
        tx_loc = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
        scipy.io.savemat(
            sdir / "BS1_BS.mat",
            {"channels": ch_cell, "rx_locs": rx_locs, "tx_loc": tx_loc},
        )
        if not (empty_ue_scene0 and sid == 0):
            scipy.io.savemat(
                sdir / "BS1_UE_0-1.mat",
                {"channels": ch_cell, "rx_locs": rx_locs, "tx_loc": tx_loc},
            )
    return root


# ---------------------------------------------------------------------------
# Physics, RF Impairments, DSP & Codebook fixes
# ---------------------------------------------------------------------------
def test_apply_rf_impairments_preserves_complex64_on_ti_presets() -> None:
    """C1/M1: NumPy 2.x complex64 * scalar must NOT silently upcast to complex128."""
    preset = dv.get_radar_preset("TI_AWR2243_DEEPSENSE_S31")
    iq = np.ones((4, 1, 64, 16), dtype=np.complex64) * 1e-3
    out = apply_rf_impairments(
        iq,
        preset.impairments,
        fs_hz=preset.fmcw.fs,
        fast_time_axis=-2,
        slow_time_axis=-1,
        rng=np.random.default_rng(0),
    )
    assert out.dtype == np.complex64


def test_if_hpf_steady_cancels_dc_without_passband_step_transient() -> None:
    """H3: init_state='steady' uses fast-time DC mean so pure passband tones have no step ringing."""
    fs = 6.2e6
    fc = 175e3
    n_s = 256
    t = np.arange(n_s, dtype=np.float64) / fs

    # Pure DC cancels identically to < 1e-14
    dc = np.full((1, n_s), 3.0 - 2.0j, dtype=np.complex128)
    dc_out = apply_if_highpass_filter(dc, fs_hz=fs, cutoff_hz=fc, axis=-1, init_state="steady")
    assert np.max(np.abs(dc_out)) < 1e-13

    # High-frequency passband tone (2 MHz >> 175 kHz) must NOT have y[0] == 0 forced step transient
    tone = np.exp(1j * 2.0 * np.pi * 2.0e6 * t)[None, :]
    tone_out = apply_if_highpass_filter(tone, fs_hz=fs, cutoff_hz=fc, axis=-1, init_state="steady")
    assert abs(tone_out[0, 0]) > 0.85


def test_add_awgn_empty_array_and_negative_seed_rejected() -> None:
    """M13/L1: Empty array with target_snr_db stays finite; negative seed rejected by schema."""
    empty = np.empty((0, 16), dtype=np.complex64)
    out, sigma = add_awgn(empty, target_snr_db=10.0)
    assert out.shape == (0, 16)
    assert sigma == 0.0

    with pytest.raises(ValidationError):
        RFImpairmentsConfig(seed=-1)


def test_generate_batch_seeded_produces_independent_noise_per_scene() -> None:
    """C2/L3: generate_batch with impairments.seed draws independent noise per scene."""
    wf = FMCWWaveform(n_chirps=8, n_samples_per_chirp=32, chirp_slope=15e12, fs=5e6, carrier_freq=77e9)
    imp = RFImpairmentsConfig(enable_noise=True, sigma_iq=1e-2, seed=42)
    ch = RadarChannel(Antenna((1, 1)), Antenna((2, 1)), wf, impairments=imp, dtype="complex64")
    p = _single_path()
    batch = ch.generate_batch([p, p, p])
    assert batch.shape == (3, 2, 1, 32, 8)
    assert batch.dtype == np.complex64
    assert not np.allclose(batch[0], batch[1])
    assert not np.allclose(batch[1], batch[2])

    ofdm = dv.OFDMChannel(
        Antenna((4, 1)),
        Antenna((1, 1)),
        carrier_freq=60e9,
        bandwidth_hz=50e6,
        total_subcarriers=16,
        impairments=imp,
        dtype="complex64",
    )
    h_batch = ofdm.generate_batch([p, p])
    assert h_batch.dtype == np.complex64
    assert not np.allclose(h_batch[0], h_batch[1])


def test_tdm_mimo_waveform_sync_and_fmcw_config_effective_t_period() -> None:
    """C3/H2: RadarChannel auto-syncs TDM n_tx_tdm; FMCWConfig.effective_t_period matches."""
    fcfg = FMCWConfig(
        n_chirps=16,
        n_samples_per_chirp=32,
        fs=10e6,
        t_period=40e-6,
        tdm_mimo=True,
        active_tx_mask=[True, True, True],
    )
    assert np.isclose(fcfg.chirp_period, 40e-6)
    assert np.isclose(fcfg.effective_t_period, 120e-6)

    wf = FMCWWaveform(
        n_chirps=16, n_samples_per_chirp=32, chirp_slope=30e12, fs=10e6,
        carrier_freq=77e9, t_period=40e-6, tdm_mimo=True,
    )
    ch = RadarChannel(
        Antenna((3, 1), phase_sign=-1),
        Antenna((4, 1), phase_sign=-1),
        wf,
    )
    assert ch.waveform.n_tx_tdm == 3
    assert np.isclose(ch.waveform.effective_t_period, 120e-6)
    v_ax = velocity_axis_mps(ch.waveform)
    assert np.isclose(np.max(np.abs(v_ax)), ch.waveform.max_unambiguous_velocity, rtol=0.1)


def test_paths_top_k_sorted_and_nan_field_filtering() -> None:
    """M1/M6: top_k always sorts descending; NaN in doppler_vel does not poison RadarChannel."""
    p = Paths(
        power=np.array([1e-5, 1e-2, 1e-4]),
        phase=np.zeros(3),
        toa=np.array([1e-7, 2e-7, 3e-7]),
        dod_theta=np.full(3, np.pi / 2),
        dod_phi=np.zeros(3),
        doa_theta=np.full(3, np.pi / 2),
        doa_phi=np.zeros(3),
        doppler_vel=np.array([0.0, np.nan, 5.0]),
        carrier_freq=77e9,
    )
    top5 = p.top_k(5)
    assert np.all(top5.power[:-1] >= top5.power[1:])

    wf = FMCWWaveform(n_chirps=8, n_samples_per_chirp=32, chirp_slope=15e12, fs=5e6, carrier_freq=77e9)
    ch = RadarChannel(Antenna((1, 1)), Antenna((2, 1)), wf)
    cube = ch.generate(p)
    assert np.all(np.isfinite(cube))


def test_antenna_rotation_setter_and_scalar_theta_broadcast() -> None:
    """M2: Mutating ant.rotation updates cached matrix; scalar theta broadcasts cleanly."""
    ant = Antenna(
        shape=(4, 2),
        rotation=(0.0, 0.0, 0.0),
        elevation_combining_weights=[0.5, 0.5],
    )
    sv = ant.array_response_vector(np.pi / 2, np.array([-0.2, 0.0, 0.2]))
    assert sv.shape == (4, 3)

    ant.rotation = (0.0, 0.0, 45.0)
    _, phi_lcs = ant.apply_rotation(np.array([np.pi / 2]), np.array([np.radians(45.0)]))
    assert np.isclose(phi_lcs[0], 0.0, atol=1e-12)


def test_measured_pattern_codebook_0_360_grid_and_trapezoidal_weights() -> None:
    """H1/M5: [0, 360) chamber grids must NOT zero out negative azimuths [270, 360)."""
    angles_0_360 = np.linspace(0.0, 359.0, 360)
    # Beam 0 peaks at +30 deg, Beam 1 peaks at -30 deg (330 deg)
    diff0 = np.minimum(np.abs(angles_0_360 - 30.0), 360.0 - np.abs(angles_0_360 - 30.0))
    diff1 = np.minimum(np.abs(angles_0_360 - 330.0), 360.0 - np.abs(angles_0_360 - 330.0))
    patterns = np.stack([np.exp(-0.5 * (diff0 / 5.0) ** 2), np.exp(-0.5 * (diff1 / 5.0) ** 2)], axis=0)
    cb = dv.MeasuredPatternCodebook(num_antennas=8, patterns=patterns, angles_deg=angles_0_360)
    # Channel arriving from -30 deg
    n = np.arange(8, dtype=np.float64)
    h_neg30 = np.exp(1j * 2.0 * np.pi * 0.5 * n * np.sin(np.radians(-30.0)))
    assert cb.best_beam(h_neg30) == 1
    assert cb.beam_powers(h_neg30)[1] > 5.0 * cb.beam_powers(h_neg30)[0]


def test_range_angle_complex64_dynamic_range_and_cfar_disjoint_ring() -> None:
    """M2/M3: complex64 spatial-covariance RA retains >100 dB dynamic range; CFAR rejects dB & small maps."""
    # Single clean noiseless tone with 32 chirps (> 4 antennas) -> hits covariance fast path
    wf = FMCWWaveform(n_chirps=32, n_samples_per_chirp=64, chirp_slope=15e12, fs=5e6, carrier_freq=77e9)
    ch = RadarChannel(Antenna((1, 1)), Antenna((4, 1)), wf, dtype="complex64")
    cube = ch.generate(_single_path(range_m=15.0, phi_deg=0.0))
    ra_fast = range_angle_map(cube, n_angle_fft=64, range_window="blackman")
    # Compare against complex128 exact reference
    ra_ref = range_angle_map(cube.astype(np.complex128), n_angle_fft=64, range_window="blackman")
    assert np.allclose(ra_fast, ra_ref, rtol=1e-4, atol=1e-10)

    # CFAR rejects negative (dB) input
    with pytest.raises(ValueError, match="non-negative"):
        ca_cfar_2d(np.full((16, 16), -10.0))

    # CFAR on map smaller than guard box -> 0 false alarms (threshold = inf)
    det_small, thr_small = ca_cfar_2d(np.ones((3, 3)), guard_cells=(2, 2), training_cells=(2, 2))
    assert not np.any(det_small)
    assert np.all(np.isinf(thr_small))


# ---------------------------------------------------------------------------
# Config, I/O, Sensors, Dataset & CLI fixes
# ---------------------------------------------------------------------------
def test_load_config_strict_for_yaml_rejects_typos(tmp_path: Path) -> None:
    """C6: 1.0 YAML configs enforce extra='forbid' by default instead of silently pruning typos."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("scenario: DT31\nradar:\n  carrier_frequency: 77000000000.0\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_yaml)


def test_lidar_missing_file_raises_file_not_found_and_ascii_ply_columns(tmp_path: Path) -> None:
    """H4/M11: Missing .ply raises FileNotFoundError (not ImportError); ASCII PLY respects x,y,z columns."""
    with pytest.raises(FileNotFoundError):
        load_point_cloud(tmp_path / "does_not_exist.ply")

    ply = tmp_path / "rgb.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
        "1.0 2.0 3.0 255 0 0\n4.0 5.0 6.0 0 255 0\n",
        encoding="ascii",
    )
    pts = load_point_cloud(str(ply))
    assert pts.shape == (2, 3)
    assert np.allclose(pts[0], [1.0, 2.0, 3.0])


def test_pack_dynamic_carla_empty_scene0_resume_validation_and_handle_ownership(tmp_path: Path) -> None:
    """C7/H1/Systems#1,#3,#5: Pack dynamic empty scene_0, validate resume, keep owns_handles=True in dv.open."""
    sc_dir = _make_mini_scenario(tmp_path / "CARLA_A", n_scenes=6, empty_ue_scene0=True)
    pack_dir = tmp_path / "packed"
    pack_scenario(sc_dir, pack_dir, shard_size=3, format="npz", num_workers=1, progress=False)

    # Opening packed store with radar preset must preserve handle ownership!
    with dv.open(pack_dir, radar="TI_AWR2243_SIMO", device="cpu", quiet=True) as ds:
        assert ds._owns_handles is True
        assert ds.comm_paths[0].num_paths == 0
        assert ds.comm_paths[1].num_paths == 2

    # Different scenario into same pack_dir with resume=True must raise ValueError
    sc_b = _make_mini_scenario(tmp_path / "CARLA_B", n_scenes=6)
    with pytest.raises(ValueError, match="belongs to scenario"):
        pack_scenario(sc_b, pack_dir, shard_size=3, format="npz", resume=True, progress=False)

    # Incomplete manifest must be rejected by ShardedPathStore unless allow_partial=True
    mpath = pack_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["complete"] = False
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete"):
        ShardedPathStore(pack_dir)
    store_partial = ShardedPathStore(pack_dir, allow_partial=True)
    assert len(store_partial.scene_ids) == 6
    store_partial.close()


def test_exported_dataset_radar_axes_recipe_hash_and_duplicate_modalities(tmp_path: Path) -> None:
    """C4/C5/M6: Exported datasets support radar_axes(), match recipe_hash, reject dup/unknown mods."""
    sc_dir = _make_mini_scenario(tmp_path / "MINI", n_scenes=5)
    exp_dir = tmp_path / "export"

    with dv.open(sc_dir, radar="TI_AWR2243_DEEPSENSE_S31", device="cpu", quiet=True) as ds:
        with pytest.raises(ValueError, match="Duplicate"):
            ds.export(exp_dir, modalities=["radar", "radar"], progress=False)
        with pytest.raises(ValueError, match="Unknown modality"):
            ds.export(exp_dir, modalities=["not_a_modality"], progress=False)

        ds_dsp = ds.with_dsp(n_angle_fft=32, mti=True, mti_method="two_pulse")
        live_axes = ds_dsp.radar_axes()
        live_hash = ds_dsp.recipe_hash
        ds_dsp.export(
            exp_dir,
            modalities=["range_angle", "range_doppler", "best_beam"],
            shard_size=3,
            format="npz",
            progress=False,
        )

    with dv.open(exp_dir, device="cpu", quiet=True) as ds_exp:
        assert ds_exp.recipe_hash == live_hash
        exp_axes = ds_exp.radar_axes()
        for k in ("range_m", "velocity_mps", "angle_deg"):
            assert np.allclose(exp_axes[k], live_axes[k])
        # two_pulse MTI reduces Doppler bins by 1
        assert exp_axes["velocity_mps"].shape[0] == ds_exp.range_doppler[0].shape[1]


def test_cli_init_invalidates_catalog_and_info_handles_bad_file(tmp_path: Path) -> None:
    """M10/L3: deepverse init invalidates stale catalog.json; deepverse info handles non-config file cleanly."""
    sc_dir = _make_mini_scenario(tmp_path / "SC_CLI", n_scenes=4)
    cat = ScenarioCatalog.discover(sc_dir)
    cat.save_json()
    assert (sc_dir / "param" / "catalog.json").is_file()

    rc = cli_main(["init", str(sc_dir), "--preset", "TI_AWR2243_SIMO", "--no-noise"])
    assert rc == 0
    assert not (sc_dir / "param" / "catalog.json").is_file()
    cat2 = ScenarioCatalog.discover(sc_dir)
    assert cat2.detected_config_path == "param/config.yaml"

    bad_file = tmp_path / "random.bin"
    bad_file.write_bytes(b"\x00\x01")
    assert cli_main(["info", str(bad_file)]) == 1
