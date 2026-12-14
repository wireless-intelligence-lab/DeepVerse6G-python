"""TDD regression & performance tests for Audit Batch 2: GPU/CPU synthesis, DSP & Fast I/O."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import scipy.io
import yaml

from deepverse.config import RFImpairmentsConfig
from deepverse.io import MatPathReader, ScenarioCatalog, ShardedPathStore, pack_scenario
from deepverse.physics import SPEED_OF_LIGHT, Antenna, Paths
from deepverse.physics.backend import is_torch_available as has_torch
from deepverse.radar import (
    FMCWWaveform,
    RadarChannel,
    angle_fft,
    doppler_fft,
    range_angle_map,
    range_fft,
)
from deepverse.sensors import LiDARLoader, MobilityLoader, load_point_cloud


def _mixed_static_dynamic_paths(
    n_static: int = 80,
    n_dynamic: int = 20,
    carrier_freq: float = 77e9,
    seed: int = 42,
    max_toa: float = 20e-6,
) -> Paths:
    rng = np.random.default_rng(seed)
    n = n_static + n_dynamic
    v_d = np.zeros(n, dtype=np.float64)
    a_d = np.zeros(n, dtype=np.float64)
    v_d[n_static:] = rng.uniform(-25.0, 25.0, size=n_dynamic)
    a_d[n_static : n_static + n_dynamic // 2] = rng.uniform(-3.0, 3.0, size=n_dynamic // 2)
    return Paths(
        power=rng.uniform(1e-10, 1e-6, size=n),
        phase=rng.uniform(-np.pi, np.pi, size=n),
        toa=rng.uniform(1e-7, max_toa, size=n),
        dod_theta=rng.uniform(np.pi / 3, 2 * np.pi / 3, size=n),
        dod_phi=rng.uniform(-1.0, 1.0, size=n),
        doa_theta=rng.uniform(np.pi / 3, 2 * np.pi / 3, size=n),
        doa_phi=rng.uniform(-1.0, 1.0, size=n),
        carrier_freq=carrier_freq,
        doppler_vel=v_d,
        doppler_acc=a_d,
    )


def _reference_brute_force_fmcw(
    tx_ant: Antenna,
    rx_ant: Antenna,
    wf: FMCWWaveform,
    paths: Paths,
) -> np.ndarray:
    """Reference un-split brute-force FMCW synthesis (explicitly treats every path as dynamic)."""
    local = paths.apply_antennas(tx_ant, rx_ant)
    filtered = local.filter_delay(max_toa=wf.adc_start_time + wf.t_chirp, min_toa=0.0)
    amplitudes, toa = filtered.cir(doppler_shift=False)
    a_tx = tx_ant.array_response_vector(filtered.dod_theta, filtered.dod_phi)
    a_rx = rx_ant.array_response_vector(filtered.doa_theta, filtered.doa_phi)
    n_rx, n_tx = rx_ant.num_ports, tx_ant.num_ports
    n_c, n_s = wf.n_chirps, wf.n_samples_per_chirp
    acc = np.zeros((n_rx, n_tx, n_c * n_s), dtype=np.complex128)
    if wf.tdm_mimo and n_tx > 1:
        for t in range(n_tx):
            w_curr, w_prev = wf.synthesize_path_chunk(
                amplitudes,
                toa,
                filtered.doppler_vel,
                filtered.doppler_acc,
                slow_time_offset=t * wf.t_period,
                slow_time_scale=float(n_tx),
                has_prev_chirp_at_zero=(t > 0),
                return_split_spillover=True,
            )
            acc[:, t, :] += (a_rx * a_tx[t : t + 1, :]) @ w_curr
            if w_prev is not None:
                prev_t = (t - 1) % n_tx
                acc[:, t, :] += (a_rx * a_tx[prev_t : prev_t + 1, :]) @ w_prev
    else:
        w = wf.synthesize_path_chunk(amplitudes, toa, filtered.doppler_vel, filtered.doppler_acc)
        spatial = (a_rx[:, None, :] * a_tx[None, :, :]).reshape(n_rx * n_tx, filtered.num_paths)
        acc += (spatial @ w).reshape(n_rx, n_tx, n_c * n_s)
    return np.swapaxes(acc.reshape(n_rx, n_tx, n_c, n_s), -1, -2)


# ---------------------------------------------------------------------------
# 1. Static vs. dynamic path split numerical parity (SIMO & TDM-MIMO, spillover, NumPy & PyTorch)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tdm_mimo", [False, True])
@pytest.mark.parametrize("with_spillover", [False, True])
def test_static_dynamic_split_matches_brute_force_numpy_and_torch(
    tdm_mimo: bool, with_spillover: bool
) -> None:
    """Audit P1/P2: Static-path fast path must match brute-force synthesis to machine precision."""
    f0 = 77e9
    n_s, n_c = 64, 32
    fs = 10e6  # t_chirp = 6.4 us
    t_period = 6.4e-6 if with_spillover else 20e-6  # t_pause = 0 vs 13.6 us
    wf = FMCWWaveform(
        n_chirps=n_c,
        n_samples_per_chirp=n_s,
        chirp_slope=20e12,
        fs=fs,
        carrier_freq=f0,
        t_period=t_period,
        tdm_mimo=tdm_mimo,
        active_tx_mask=[True, True] if tdm_mimo else [True],
    )
    tx_ant = Antenna(shape=(2, 1)) if tdm_mimo else Antenna(shape=(1, 1))
    rx_ant = Antenna(shape=(4, 1), rotation=(0.0, 0.0, -30.0))
    paths = _mixed_static_dynamic_paths(n_static=60, n_dynamic=15, carrier_freq=f0, max_toa=5.5e-6)

    ref = _reference_brute_force_fmcw(tx_ant, rx_ant, wf, paths)
    cube_np = RadarChannel(tx_ant, rx_ant, wf, backend="numpy", dtype="complex128").generate(paths)
    assert np.allclose(cube_np, ref, rtol=1e-11, atol=1e-13)

    if has_torch():
        cube_pt = RadarChannel(
            tx_ant, rx_ant, wf, backend="torch", device="cpu", dtype="complex128"
        ).generate(paths)
        assert np.allclose(cube_pt, ref, rtol=1e-10, atol=1e-12)
        cube_pt32 = RadarChannel(
            tx_ant, rx_ant, wf, backend="torch", device="cpu", dtype="complex64"
        ).generate(paths)
        assert np.allclose(cube_pt32, ref, rtol=5e-4, atol=1e-6)


def test_adaptive_chunk_size_and_delay_before_antenna_and_shallow_carrier_freq() -> None:
    """Audit P3/P7/P8: adaptive chunk_size bounds memory; delay filters before antenna; shallow copy."""
    # Large TI-like waveform: T = 256 * 250 = 64,000 samples -> default chunk_size must be bounded!
    wf = FMCWWaveform(
        n_chirps=250, n_samples_per_chirp=256, chirp_slope=15e12, fs=5e6, carrier_freq=77e9
    )
    ch_np = RadarChannel(Antenna((1, 1)), Antenna((4, 1)), wf, backend="numpy", dtype="complex128")
    # 2048 * 64000 * 16 B would be 2.1 GB per buffer; adaptive chunk_size must cap well below 2048
    assert ch_np.chunk_size <= 512

    # Delay filtering happens BEFORE apply_antennas so late paths never invoke element_pattern_gain
    seen_counts: list[int] = []

    def _spy_pattern(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        seen_counts.append(int(theta.size))
        return np.ones_like(theta)

    tx = Antenna(radiation_pattern="custom", custom_pattern_fn=_spy_pattern)
    rx = Antenna(shape=(1, 1))
    wf_small = FMCWWaveform(
        n_chirps=4, n_samples_per_chirp=32, chirp_slope=10e12, fs=10e6, carrier_freq=77e9
    )  # t_chirp = 3.2 us
    paths = Paths(
        power=np.array([1e-5, 1e-5, 1e-5]),
        phase=np.zeros(3),
        toa=np.array([1e-6, 10e-6, 20e-6]),  # Only 1 path is < 3.2 us!
        dod_theta=np.full(3, np.pi / 2),
        dod_phi=np.zeros(3),
        doa_theta=np.full(3, np.pi / 2),
        doa_phi=np.zeros(3),
        carrier_freq=77e9,
    )
    RadarChannel(tx, rx, wf_small).generate(paths)
    assert seen_counts == [1]

    # Shallow with_carrier_freq shares array buffers (no 10x memcpy)
    p2 = paths.with_carrier_freq(60e9)
    assert np.shares_memory(p2.toa, paths.toa)
    assert p2.carrier_freq == 60e9


# ---------------------------------------------------------------------------
# 2. Covariance range_angle_map parity, complex64 window dtype, GPU impairments
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chirp_reduce", ["mean_power", "sum_power"])
@pytest.mark.parametrize("angle_window", [None, "hann"])
def test_covariance_range_angle_map_exact_parity_and_complex64_dtype(
    chirp_reduce: str, angle_window: str | None
) -> None:
    """Audit P5/P6: covariance RA map matches brute-force Angle FFT; complex64 stays complex64."""
    rng = np.random.default_rng(7)
    iq64 = (rng.normal(size=(4, 1, 64, 32)) + 1j * rng.normal(size=(4, 1, 64, 32))).astype(
        np.complex64
    )

    # complex64 inputs through windowed FFTs must stay complex64 (no accidental float64 upcast!)
    r_fft = range_fft(iq64, window="hann")
    assert r_fft.dtype == np.complex64
    d_fft = doppler_fft(r_fft, window="hann")
    assert d_fft.dtype == np.complex64
    a_fft = angle_fft(r_fft[:, 0, :, :], n_fft=64, window="hann", axis=0)
    assert a_fft.dtype == np.complex64

    # Exact parity of covariance RA map vs explicit per-chirp Angle FFT power reduction
    iq128 = iq64.astype(np.complex128)
    ra_fast = range_angle_map(
        iq128,
        n_angle_fft=64,
        range_window="hann",
        angle_window=angle_window,
        chirp_reduce=chirp_reduce,
        output="power",
    )
    r_cube = range_fft(iq128[:, 0, :, :], window="hann", axis=-2)
    a_cube = angle_fft(r_cube, n_fft=64, window=angle_window, axis=0, shift=True)
    mag2 = np.abs(a_cube) ** 2
    ra_ref = (np.mean(mag2, axis=-1) if chirp_reduce == "mean_power" else np.sum(mag2, axis=-1)).T
    assert np.allclose(ra_fast, ra_ref, rtol=1e-11, atol=1e-12)


@pytest.mark.skipif(not has_torch(), reason="PyTorch not installed")
def test_torch_native_rf_impairments_stays_on_torch_and_matches_stats() -> None:
    """Audit P4: apply_rf_impairments_torch runs directly in PyTorch without NumPy round-trip."""
    import torch

    from deepverse.physics.impairments import apply_rf_impairments_torch

    imp = RFImpairmentsConfig(
        enable_noise=True,
        sigma_iq=1e-2,
        tx_power_dbm=12.0,
        antenna_gain_dbi=3.0,
        lo_phase_noise_std_rad=0.05,
        adc_bits=12,
        seed=123,
    )
    iq_t = torch.ones((4, 1, 64, 64), dtype=torch.complex64)
    out_t = apply_rf_impairments_torch(
        iq_t, imp, fs_hz=5e6, fast_time_axis=-2, slow_time_axis=-1
    )
    assert isinstance(out_t, torch.Tensor)
    assert out_t.dtype == torch.complex64
    assert out_t.shape == iq_t.shape

    # Zero-signal noise variance check on torch path
    imp_noise = RFImpairmentsConfig(enable_noise=True, sigma_iq=0.2, tx_power_dbm=30.0, seed=9)
    z = torch.zeros((4, 1, 256, 128), dtype=torch.complex64)
    n_out = apply_rf_impairments_torch(z, imp_noise, fs_hz=5e6)
    emp_var = float(torch.mean(torch.abs(n_out) ** 2).item())
    assert np.isclose(emp_var, 0.04, rtol=0.05)


# ---------------------------------------------------------------------------
# 3. Fast I/O: bounded iter_prefetch, contiguous paths, single-read pack_scenario, resume validation
# ---------------------------------------------------------------------------
def _make_multi_link_scenario(root: Path, n_scenes: int = 8) -> Path:
    sc = root / "MultiLink"
    wireless = sc / "wireless"
    wireless.mkdir(parents=True)
    scipy.io.savemat(
        wireless / "params.mat",
        {
            "carrier_freq": np.array([[60e9]]),
            "transmit_power": np.array([[0.0]]),
            "num_BS": np.array([[2]]),
            "user_grids": np.array([[1, 1, 2]]),
            "doppler_available": np.array([[1]]),
            "dual_polar_available": np.array([[0]]),
        },
    )

    def _cells(mats: list[np.ndarray]) -> np.ndarray:
        arr = np.empty((1, len(mats)), dtype=object)
        for i, m in enumerate(mats):
            inner = np.empty((1, 1), dtype=object)
            inner[0, 0] = m
            arr[0, i] = inner
        return arr

    for s in range(n_scenes):
        sdir = wireless / f"scene_{s}"
        sdir.mkdir()
        for bs in (1, 2):
            m0 = np.zeros((10, 3), dtype=np.float64)
            m0[1] = [1e-7 * (s + 1), 2e-7, 3e-7]
            m0[2] = [-80.0 - bs, -85.0, -90.0]
            m0[4] = [90.0, 90.0, 90.0]
            m0[6] = [90.0, 90.0, 90.0]
            m1 = m0.copy()
            m1[2] -= 5.0
            scipy.io.savemat(
                sdir / f"BS{bs}_BS.mat",
                {
                    "channels": _cells([m0, m1]),
                    "rx_locs": np.array([[0.0, 0.0, 5.0, 0.0, 0.0], [10.0, 0.0, 5.0, 10.0, 80.0]]),
                },
            )
            scipy.io.savemat(
                sdir / f"BS{bs}_UE_0-1.mat",
                {
                    "channels": _cells([m0, m1]),
                    "rx_locs": np.array(
                        [[5.0 + s, 1.0, 1.5, 6.0, 75.0], [8.0 + s, 2.0, 1.5, 9.0, 82.0]]
                    ),
                },
            )
    return sc


def test_mat_loader_contiguous_and_bounded_iter_prefetch(tmp_path: Path) -> None:
    """Audit I1/I2: paths arrays are C-contiguous and iter_prefetch bounds in-flight tasks."""
    sc = _make_multi_link_scenario(tmp_path, n_scenes=12)
    cat = ScenarioCatalog.discover(sc, use_cache=False)
    reader = MatPathReader(cat)

    link = reader.load_bs_bs(0, 0, 0)
    assert link.paths.toa.flags["C_CONTIGUOUS"]
    assert link.paths.power.flags["C_CONTIGUOUS"]
    assert link.paths.doa_phi.flags["C_CONTIGUOUS"]

    # Bounded sliding-window prefetch must accept max_prefetch and preserve exact order
    streamed = list(
        reader.iter_prefetch(range(12), link_type="bs-bs", num_workers=2, max_prefetch=3)
    )
    assert [x.scene_id for x in streamed] == list(range(12))


def test_pack_scenario_reads_each_mat_file_once_and_validates_resume(tmp_path: Path) -> None:
    """Audit I3/I4/I5: pack_scenario reads each .mat file once per scene & validates resume args."""
    sc = _make_multi_link_scenario(tmp_path, n_scenes=4)
    out_h5 = tmp_path / "packed_h5"

    real_loadmat = scipy.io.loadmat
    mat_reads: list[str] = []

    def _counting_loadmat(file_name, *args, **kwargs):
        mat_reads.append(str(file_name))
        return real_loadmat(file_name, *args, **kwargs)

    # 4 scenes x (2 BS-BS files + 2 BS-UE files) = 16 scene .mat files (8 links total!)
    # Old code read 4 scenes x 8 links = 32+ times (+ extra tx_loc loads = 40+!).
    # Inverted packer must read each scene .mat file AT MOST ONCE (<= 20 including catalog probe)!
    with patch("scipy.io.loadmat", side_effect=_counting_loadmat):
        pack_scenario(sc, out_h5, shard_size=2, format="h5", num_workers=1)

    scene_mat_reads = [p for p in mat_reads if "scene_" in p]
    # 4 scenes x 4 files = 16 scene files (+1 probe during ScenarioCatalog.discover = 17)
    assert len(scene_mat_reads) <= 18, f"Expected <= 18 scene .mat reads, got {len(scene_mat_reads)}"

    # Verify default shard_cache_size >= 16 and exact roundtrip parity
    cat = ScenarioCatalog.discover(sc, use_cache=False)
    reader = MatPathReader(cat)
    with ShardedPathStore(out_h5) as store:
        assert store._shard_cache_size >= 16
        for s in range(4):
            for lt, tx, rx in [("bs-bs", 0, 1), ("bs-ue", 1, 1)]:
                a = reader.load_link(s, lt, tx, rx)
                b = store.load_link(s, lt, tx, rx)
                assert np.allclose(a.paths.toa, b.paths.toa, rtol=1e-12)
                assert np.allclose(a.paths.power, b.paths.power, rtol=1e-5)
                assert np.allclose(a.tx_loc, b.tx_loc)

    # Resume with different links or max_num_paths must raise ValueError (not silently produce mixed shards!)
    with pytest.raises(ValueError, match="links|max_num_paths"):
        pack_scenario(
            sc,
            out_h5,
            shard_size=2,
            format="h5",
            links=[("bs-bs", 0, 0)],
            resume=True,
        )
    with pytest.raises(ValueError, match="links|max_num_paths"):
        pack_scenario(
            sc,
            out_h5,
            shard_size=2,
            format="h5",
            max_num_paths=1,
            resume=True,
        )


# ---------------------------------------------------------------------------
# 4. SoA MobilityLoader & fast LiDAR .pcd/.ply/.bin fixes
# ---------------------------------------------------------------------------
def test_mobility_loader_soa_and_lidar_bin_3col_and_fast_pcd(tmp_path: Path) -> None:
    """Audit I6/I7: SoA MobilityLoader, 3-col .bin reshape fix, fast binary & ASCII .pcd."""
    # 1. 3-column .bin with 12 points (36 floats = divisible by BOTH 3 and 4!)
    pts3 = np.arange(36, dtype=np.float32).reshape(12, 3)
    bin_path = tmp_path / "cloud3.bin"
    pts3.tofile(bin_path)
    loaded3 = load_point_cloud(bin_path, num_cols=3)
    assert loaded3.shape == (12, 3)
    assert np.allclose(loaded3, pts3)

    # 2. Fast contiguous binary .pcd (x, y, z float32)
    pcd_bin = tmp_path / "fast_bin.pcd"
    header = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 12\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 12\nDATA binary\n"
    ).encode("ascii")
    pcd_bin.write_bytes(header + pts3.astype("<f4").tobytes())
    loaded_pcd = load_point_cloud(pcd_bin)
    assert loaded_pcd.shape == (12, 3)
    assert loaded_pcd.dtype == np.float32
    assert np.allclose(loaded_pcd, pts3)

    # 3. Fast ASCII .pcd
    pcd_asc = tmp_path / "fast_asc.pcd"
    asc_body = "\n".join(f"{r[0]} {r[1]} {r[2]}" for r in pts3) + "\n"
    pcd_asc.write_text(header.decode("ascii").replace("binary", "ascii") + asc_body, encoding="utf-8")
    loaded_asc = load_point_cloud(pcd_asc)
    assert loaded_asc.shape == (12, 3)
    assert loaded_asc.dtype == np.float32
    assert np.allclose(loaded_asc, pts3)

    # 4. MobilityLoader uses Struct-of-Arrays internal storage + preserves exact API
    sc = tmp_path / "MobSc"
    (sc / "param").mkdir(parents=True)
    obj_info = np.array(
        [(1, "car", np.array([4.5, 2.0, 1.5]))],
        dtype=[("id", "i4"), ("name", "O"), ("dimensions", "O")],
    )
    o0 = np.array(
        [(10, 1, np.array([1.0, 2.0, 0.5]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 90.0]))],
        dtype=[("id", "i4"), ("type", "i4"), ("location", "O"), ("velocity", "O"), ("rotation", "O")],
    )
    o1 = np.array(
        [(10, 1, np.array([2.0, 2.0, 0.5]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 90.0]))],
        dtype=[("id", "i4"), ("type", "i4"), ("location", "O"), ("velocity", "O"), ("rotation", "O")],
    )
    scenes_arr = np.array([(o0,), (o1,)], dtype=[("objects", "O")])
    scipy.io.savemat(sc / "param" / "mobility.mat", {"object_info": obj_info, "scene": scenes_arr})
    (sc / "param" / "scenario.yaml").write_text(
        yaml.safe_dump({"modalities": [{"name": "moving_objects", "path": "param/mobility.mat"}]}),
        encoding="utf-8",
    )
    cat = ScenarioCatalog.discover(sc, use_cache=False)
    mob = MobilityLoader(cat)
    assert mob.object_ids == [10]
    assert hasattr(mob, "_positions") and isinstance(mob._positions, np.ndarray)
    s0 = mob.get_scene(0)
    assert len(s0) == 1 and s0[0].object_id == 10 and np.allclose(s0[0].position, [1.0, 2.0, 0.5])
    sc_idx, traj = mob.trajectory(10)
    assert np.array_equal(sc_idx, [0, 1])
    assert np.allclose(traj, [[1.0, 2.0, 0.5], [2.0, 2.0, 0.5]])
