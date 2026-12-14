"""TDD regression tests for Audit Batch 3: Alignment, Pickling/DataLoader, Concurrency & Cache."""

from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import scipy.io
import yaml

import deepverse as dv
from deepverse.comm import DFTCodebook, MeasuredPatternCodebook
from deepverse.config import AntennaConfig, CommConfig, RadarConfig
from deepverse.datasets.torch_adapter import compute_leak_free_splits
from deepverse.physics.backend import is_torch_available


def _make_full_scenario(
    root: Path,
    *,
    scene_ids: list[int] = [10, 11, 12, 13, 14, 15],
    bs_ids_1based: list[int] = [1],
    n_ue: int = 2,
) -> Path:
    sc = root / "Batch3Sc"
    wireless = sc / "wireless"
    param = sc / "param"
    cam_dir = sc / "camera" / "cam1"
    lidar_dir = sc / "lidar" / "lidar1"
    wireless.mkdir(parents=True)
    param.mkdir(parents=True)
    cam_dir.mkdir(parents=True)
    lidar_dir.mkdir(parents=True)

    max_bs = max(bs_ids_1based)
    scipy.io.savemat(
        wireless / "params.mat",
        {
            "carrier_freq": np.array([[60e9]]),
            "transmit_power": np.array([[0.0]]),
            "num_BS": np.array([[max_bs]]),
            "user_grids": np.array([[1, 1, n_ue]]),
            "doppler_available": np.array([[1]]),
            "dual_polar_available": np.array([[0]]),
        },
    )
    (param / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "modalities": [
                    {"name": "camera", "path": "camera", "sensors": [{"id": "cam1"}]},
                    {"name": "lidar", "path": "lidar", "sensors": [{"id": "lidar1"}]},
                    {"name": "moving_objects", "path": "param/mobility.mat"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Distinct camera files, LiDAR .npy scans, and mobility positions per scene index
    mob_scenes = []
    obj_info = np.array(
        [(1, "car", np.array([4.0, 2.0, 1.5]))],
        dtype=[("id", "i4"), ("name", "O"), ("dimensions", "O")],
    )

    def _cells(mats: list[np.ndarray]) -> np.ndarray:
        arr = np.empty((1, len(mats)), dtype=object)
        for i, m in enumerate(mats):
            inner = np.empty((1, 1), dtype=object)
            inner[0, 0] = m
            arr[0, i] = inner
        return arr

    for idx, sid in enumerate(scene_ids):
        (cam_dir / f"frame_{sid:04d}.jpg").write_bytes(f"cam_{sid}".encode("ascii"))
        # Unique LiDAR scan identifying scene_id in x-coordinate
        np.save(lidar_dir / f"scan_{sid:04d}.npy", np.array([[float(sid), 0.0, 1.0]], dtype=np.float32))

        obj = np.array(
            [(7, 1, np.array([float(sid), 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.zeros(3))],
            dtype=[("id", "i4"), ("type", "i4"), ("location", "O"), ("velocity", "O"), ("rotation", "O")],
        )
        mob_scenes.append((obj,))

        sdir = wireless / f"scene_{sid}"
        sdir.mkdir()
        for bs1 in bs_ids_1based:
            p_mat = np.zeros((10, 2), dtype=np.float64)
            p_mat[1] = [1e-7 * (idx + 1), 2e-7]
            p_mat[2] = [-80.0 - bs1, -88.0]
            p_mat[3] = [10.0 + idx, -15.0]
            p_mat[4] = [90.0, 90.0]
            p_mat[5] = [10.0 + idx, -15.0]
            p_mat[6] = [90.0, 90.0]
            p_mat[8] = [5.0, 0.0]
            bs_mats = [p_mat for _ in range(max_bs)]
            bs_locs = np.zeros((max_bs, 5), dtype=np.float64)
            bs_locs[:, 2] = 5.0
            scipy.io.savemat(
                sdir / f"BS{bs1}_BS.mat",
                {"channels": _cells(bs_mats), "rx_locs": bs_locs},
            )
            ue_mats = [p_mat for _ in range(n_ue)]
            ue_locs = np.zeros((n_ue, 5), dtype=np.float64)
            ue_locs[:, 0] = np.arange(n_ue) + 10.0
            scipy.io.savemat(
                sdir / f"BS{bs1}_UE_0-{n_ue - 1}.mat",
                {"channels": _cells(ue_mats), "rx_locs": ue_locs},
            )

    scipy.io.savemat(
        param / "mobility.mat",
        {"object_info": obj_info, "scene": np.array(mob_scenes, dtype=[("objects", "O")])},
    )
    return sc


# ---------------------------------------------------------------------------
# 1. Camera / LiDAR / Mobility alignment on split & sliced datasets (NO train->val leakage!)
# ---------------------------------------------------------------------------
def test_camera_lidar_mobility_stay_aligned_after_split_and_slice(tmp_path: Path) -> None:
    """Audit C1: val.camera[0], val.lidar[0], val.mobility[0] must match val's scene_id, NOT train[0]."""
    sc = _make_full_scenario(tmp_path, scene_ids=[10, 11, 12, 13, 14, 15])
    ds = dv.open(sc, device="cpu", quiet=True)

    train, val = ds.split((0.5, 0.5))
    assert train.scene_ids == [10, 11, 12]
    assert val.scene_ids == [13, 14, 15]

    # val[0] is scene_id=13 (NOT scene_id=10!)
    assert val.camera.path(0).name == "frame_0013.jpg"
    assert val.lidar.path(0).name == "scan_0013.npy"
    assert np.isclose(val.lidar[0][0, 0], 13.0)
    assert np.isclose(val.mobility[0][0].position[0], 13.0)

    # Slicing also stays aligned
    sliced = ds[2:5]
    assert sliced.scene_ids == [12, 13, 14]
    assert sliced.camera.path(0).name == "frame_0012.jpg"
    assert np.isclose(sliced.lidar[1][0, 0], 13.0)
    assert np.isclose(sliced.mobility[2][0].position[0], 14.0)


# ---------------------------------------------------------------------------
# 2. Sparse 1-based basestations, multi-UE ue_antenna list, and comm_bs Tx antenna
# ---------------------------------------------------------------------------
def test_sparse_basestations_multi_ue_antenna_list_and_comm_bs_tx(tmp_path: Path) -> None:
    """Audit S1/S2: sparse BSs [2, 4], multi-UE ue_antenna list, and comm_bs Tx antenna index."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1], bs_ids_1based=[2, 4], n_ue=2)
    ds = dv.open(sc, device="cpu", quiet=True)

    # Configure per-BS antenna list matching sparse basestations=[2, 4] and per-UE list of length 2
    ds_cfg = ds.with_comm(
        bs_antenna=[AntennaConfig(shape=(4, 1)), AntennaConfig(shape=(8, 1))],
        ue_antenna=[AntennaConfig(shape=(1, 1)), AntennaConfig(shape=(2, 1))],
        ofdm={"subcarriers": 16, "selected_subcarriers": [0, 1, 2, 3]},
    )

    # BS2 (0-based idx 1) -> UE0 (1 port) and UE1 (2 ports) must both work without count mismatch!
    h_bs2_ue0 = ds_cfg.select(bs=1, ue=0).comm[0]
    assert h_bs2_ue0.shape == (1, 4, 4)
    h_bs2_ue1 = ds_cfg.select(bs=1, ue=1).comm[0]
    assert h_bs2_ue1.shape == (2, 4, 4)

    # BS4 (0-based idx 3) -> 8 Tx ports!
    h_bs4_ue0 = ds_cfg.select(bs=3, ue=0).comm[0]
    assert h_bs4_ue0.shape == (1, 8, 4)

    # comm_bs with radar_link=(3, 1) (BS4 -> BS2) must use BS4 (8 ports) as Tx and BS2 (4 ports) as Rx!
    h_bs4_to_bs2 = ds_cfg.select(bs=1, radar_link=(3, 1)).comm_bs[0]
    assert h_bs4_to_bs2.shape == (4, 8, 4)


# ---------------------------------------------------------------------------
# 3. Pickling, Windows spawn DataLoader(num_workers=2), bool dtype, collate_fn, WindowedDataset cache
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not is_torch_available(), reason="PyTorch not installed")
def test_pickling_spawn_dataloader_bool_dtype_and_window_cache(tmp_path: Path) -> None:
    """Audit C2/S3/S4: DataLoader(num_workers=2) on Windows spawn, bool->torch.bool, kwargs, cache."""
    import torch
    from deepverse.datasets.torch_adapter import _convert_sample_to_torch

    # bool must convert to torch.bool (not torch.long!)
    conv = _convert_sample_to_torch({"flag": True, "np_flag": np.bool_(False), "idx": 5}, torch)
    assert conv["flag"].dtype == torch.bool
    assert conv["np_flag"].dtype == torch.bool
    assert conv["idx"].dtype == torch.long

    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2, 3, 4, 5], bs_ids_1based=[1], n_ue=1)
    ds = (
        dv.open(sc, device="cpu", quiet=True)
        .with_radar(
            "TI_AWR2243_SIMO",
            enable_noise=False,
            fmcw={"n_chirps": 8, "n_samples_per_chirp": 16},
        )
        .with_comm(
            bs_antenna={"shape": (4, 1)},
            ofdm={"subcarriers": 16, "selected_subcarriers": [0, 1]},
        )
    )

    # Top-level torch dataset must be picklable
    torch_ds = ds.to_torch(["range_angle", "best_beam"])
    unpickled = pickle.loads(pickle.dumps(torch_ds))
    assert len(unpickled) == 6
    assert torch.allclose(unpickled[0]["range_angle"], torch_ds[0]["range_angle"])

    # Real Windows spawn DataLoader with num_workers=2!
    loader = ds.dataloader(
        ["range_angle", "best_beam"],
        batch_size=2,
        num_workers=2,
        shuffle=False,
        persistent_workers=False,
    )
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0]["range_angle"].shape == (2, 16, 64)
    assert batches[0]["best_beam"].shape == (2,)

    # WindowedDataset sliding cache prevents 3x redundant synthesis of overlapping frames
    win = ds.window(history=3, horizon=1, stride=1, inputs=("range_angle",), targets=("best_beam",))
    assert pickle.loads(pickle.dumps(win.to_torch())) is not None
    orig_get = ds.get_modality_item
    call_count = 0

    def _counting_get(mod, idx, **kw):
        nonlocal call_count
        if mod == "range_angle":
            call_count += 1
        return orig_get(mod, idx, **kw)

    with patch.object(ds, "get_modality_item", side_effect=_counting_get):
        _ = win[0]  # frames 0, 1, 2 (3 calls)
        _ = win[1]  # frames 1, 2, 3 -> only frame 3 computed! (1 new call -> total 4, not 6!)
    assert call_count == 4


# ---------------------------------------------------------------------------
# 4. compute_leak_free_splits no negative wraparound & exported dataset modifier safety
# ---------------------------------------------------------------------------
def test_splits_no_negative_wraparound_and_exported_dataset_rejects_modifiers(tmp_path: Path) -> None:
    """Audit C3/S5: skewed split ratios never produce negative counts; exported ds rejects with_*."""
    splits = compute_leak_free_splits(10, ratios=(0.01, 0.01, 0.01, 0.01, 0.96), gap=0)
    assert all(len(s) >= 1 for s in splits)
    flat = [i for s in splits for i in s]
    assert flat == list(range(10))

    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2], bs_ids_1based=[1], n_ue=1)
    ds = dv.open(sc, device="cpu", quiet=True).with_radar(
        "TI_AWR2243_SIMO", enable_noise=False, fmcw={"n_chirps": 4, "n_samples_per_chirp": 16}
    )
    exp_dir = ds.export(tmp_path / "exp_out", modalities=["range_angle"], format="npz")
    ds_exp = dv.open(exp_dir, device="cpu", quiet=True)
    with pytest.raises(RuntimeError, match="exported"):
        ds_exp.with_radar("TI_AWR1843")
    with pytest.raises(RuntimeError, match="exported"):
        ds_exp.with_dsp(mti=True)
    ds_exp.close()


# ---------------------------------------------------------------------------
# 5. Complete recipe_hash, derived-cache isolation, DAG export(), with_* deep merge & validation
# ---------------------------------------------------------------------------
def test_recipe_hash_completeness_and_derived_cache_isolation(tmp_path: Path) -> None:
    """Audit S6/S7: recipe_hash tracks codebook/norm/cf, ignores scenes, derived mods don't cache raw radar."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2, 3], bs_ids_1based=[1], n_ue=1)
    ds = (
        dv.open(sc, device="cpu", quiet=True)
        .with_radar("TI_AWR2243_SIMO", enable_noise=False, fmcw={"n_chirps": 4, "n_samples_per_chirp": 16})
        .with_comm(bs_antenna={"shape": (4, 1)}, ofdm={"subcarriers": 16, "selected_subcarriers": [0, 1]})
    )

    # Train and val splits must share the SAME recipe_hash (invariant to scenes subset!)
    tr, va = ds.split((0.5, 0.5))
    assert tr.recipe_hash == va.recipe_hash

    # Changing DFTCodebook phase_sign or spacing must change recipe_hash
    h_cb1 = ds.with_codebook(DFTCodebook(4, 8, phase_sign=1)).recipe_hash
    h_cb2 = ds.with_codebook(DFTCodebook(4, 8, phase_sign=-1)).recipe_hash
    assert h_cb1 != h_cb2

    # Changing MeasuredPatternCodebook patterns or chamber_offset_deg must change recipe_hash
    ang = np.linspace(-60.0, 60.0, 13)
    p1 = np.ones((2, 13))
    p2 = np.ones((2, 13)) * 2.0
    h_mp1 = ds.with_codebook(MeasuredPatternCodebook(4, p1, ang, chamber_offset_deg=0.0)).recipe_hash
    h_mp2 = ds.with_codebook(MeasuredPatternCodebook(4, p2, ang, chamber_offset_deg=0.0)).recipe_hash
    h_mp3 = ds.with_codebook(MeasuredPatternCodebook(4, p1, ang, chamber_offset_deg=5.0)).recipe_hash
    assert len({h_mp1, h_mp2, h_mp3}) == 3

    # NumPy scalar in dsp_options must hash cleanly without TypeError
    h_np = ds.with_dsp(n_angle_fft=np.int64(32)).recipe_hash
    assert isinstance(h_np, str) and len(h_np) == 64

    # Caching range_angle must NOT write raw radar_*.npy files to cache_dir
    cache_dir = tmp_path / "disk_cache"
    ds_cached = ds.with_cache(cache_dir)
    _ = ds_cached.range_angle[0]
    cached_files = sorted(p.name for p in (cache_dir / ds_cached.recipe_hash[:16]).glob("*.npy"))
    assert cached_files == ["range_angle_s0.npy"]


def test_dag_export_deduplicates_synthesis_and_rejects_ragged(tmp_path: Path) -> None:
    """Audit P1/S8: export(['radar','range_angle','range_doppler']) synthesizes radar ONCE per scene."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2], bs_ids_1based=[1], n_ue=1)
    ds = (
        dv.open(sc, device="cpu", quiet=True)
        .with_radar("TI_AWR2243_SIMO", enable_noise=False, fmcw={"n_chirps": 4, "n_samples_per_chirp": 16})
        .with_comm(bs_antenna={"shape": (4, 1)}, ofdm={"subcarriers": 16, "selected_subcarriers": [0, 1]})
    )

    # Ragged/object modalities must fail fast before synthesis
    for bad_mod in ("lidar", "mobility", "paths"):
        with pytest.raises(ValueError, match="export"):
            ds.export(tmp_path / f"bad_{bad_mod}", modalities=[bad_mod], format="npz")

    radar_ch = ds._get_radar_channel()
    comm_ch = ds._get_comm_channel(bs_to_bs=False)
    r_calls = 0
    c_calls = 0
    orig_r = radar_ch.generate
    orig_c = comm_ch.generate

    def _spy_r(*args, **kwargs):
        nonlocal r_calls
        r_calls += 1
        return orig_r(*args, **kwargs)

    def _spy_c(*args, **kwargs):
        nonlocal c_calls
        c_calls += 1
        return orig_c(*args, **kwargs)

    with patch.object(radar_ch, "generate", side_effect=_spy_r), patch.object(
        comm_ch, "generate", side_effect=_spy_c
    ):
        exp_dir = ds.export(
            tmp_path / "dag_exp",
            modalities=["radar", "range_angle", "range_doppler", "comm", "beam_powers", "best_beam"],
            format="npz",
        )

    # 3 scenes -> radar synthesized 3 times (NOT 9!), comm synthesized 3 times (NOT 9!)
    assert r_calls == 3
    assert c_calls == 3

    # Verify exported values match live synthesis
    ds_exp = dv.open(exp_dir, device="cpu", quiet=True)
    assert np.allclose(ds_exp.range_angle[1], ds.range_angle[1])
    assert int(ds_exp.best_beam[1]) == int(ds.best_beam[1])
    ds_exp.close()


def test_with_modifiers_deep_merge_validation_and_getitem_guards(tmp_path: Path) -> None:
    """Audit S9/S10: deep merge in with_radar, DSP override routing, with_dsp validation, __getitem__."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2, 3], bs_ids_1based=[1], n_ue=1)
    ds = dv.open(sc, device="cpu", quiet=True).with_radar(
        "TI_AWR2243_SIMO", enable_noise=False, fmcw={"n_chirps": 8, "n_samples_per_chirp": 16}
    )

    # Dict merge in with_radar must deep-merge fmcw (preserving chirp_slope=15e12!)
    ds2 = ds.with_radar({"fmcw": {"n_chirps": 4}})
    assert ds2.config.radar.fmcw.n_chirps == 4
    assert ds2.config.radar.fmcw.chirp_slope == 15e12

    # with_radar(RadarConfig, rotation=..., phase_sign=...) must apply rotation/phase_sign
    base_rcfg = RadarConfig(enable=True, tx_antenna=[AntennaConfig(), AntennaConfig()])
    ds3 = ds.with_radar(base_rcfg, rotation=(0.0, 0.0, -45.0), phase_sign=-1)
    assert isinstance(ds3.config.radar.tx_antenna, list)
    assert all(a.rotation == (0.0, 0.0, -45.0) for a in ds3.config.radar.tx_antenna)
    assert all(a.phase_sign == -1 for a in ds3.config.radar.tx_antenna)

    # Per-call DSP override on range_angle must route mti/n_angle_fft to with_dsp (not crash with_radar!)
    ra_mti = ds.range_angle(0, mti=True, n_angle_fft=32)
    assert ra_mti.shape == (16, 32)

    # Unknown DSP option raises ValueError immediately
    with pytest.raises(ValueError, match="Unknown DSP"):
        ds.with_dsp(n_ang_fft_typo=32)

    # with_config(scenes=[0, 2]) syncs _scene_ids
    ds_sub = ds.with_config(scenes=[0, 2])
    assert ds_sub.scene_ids == [0, 2]
    assert len(ds_sub) == 2

    # __getitem__ rejects str/bytes and supports 1D numpy integer arrays
    with pytest.raises(TypeError):
        _ = ds["01"]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = ds.radar["01"]  # type: ignore[index]
    ds_arr = ds[np.array([0, 2])]
    assert ds_arr.scene_ids == [0, 2]
