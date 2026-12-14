"""End-to-end tests for unified lazy Dataset, zero-config open, sweeps, caching, export & PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import deepverse as dv
from deepverse.physics import is_torch_available
from tests.test_io_catalog import _create_mini_scenario


def test_zero_config_open_soft_to_hard_save_and_lazy_views(tmp_path: Path) -> None:
    """Verify dv.open() works with NO config file, supports soft overrides, and saves config.yaml."""
    scenario = _create_mini_scenario(tmp_path, n_scenes=6)

    # Zero-config open -> instant, discovers defaults automatically
    ds = dv.open(scenario, device="cpu", quiet=True)
    assert len(ds) == 6
    assert ds.scene_ids == [0, 1, 2, 3, 4, 5]

    # Soft config in code (preset + comm antenna) -> zero files written
    ds_soft = (
        ds.with_radar(
            "TI_AWR2243_SIMO",
            rotation=(0.0, 0.0, -90.0),
            enable_noise=False,
            fmcw={"n_chirps": 16, "n_samples_per_chirp": 64},
        )
        .with_comm(
            bs_antenna={"shape": (8, 1), "spacing": 0.5},
            ofdm={"subcarriers": 64, "selected_subcarriers": [0, 1, 2, 3]},
        )
        .with_codebook(dv.DFTCodebook(num_antennas=8, num_beams=16))
        .with_dsp(n_angle_fft=32)
    )

    # Zero tx/rx boilerplate access via modality views AND SceneView
    cube0 = ds_soft.radar[0]
    assert cube0.shape == (4, 1, 64, 16)
    ra0 = ds_soft.range_angle[0]
    assert ra0.shape == (64, 32)
    rd0 = ds_soft.range_doppler[0]
    assert rd0.shape == (64, 16)
    h0 = ds_soft.comm[0]
    assert h0.shape == (1, 8, 4)
    bp0 = ds_soft.beam_powers[0]
    assert bp0.shape == (16,) and np.all(bp0 >= 0)
    beam0 = ds_soft.best_beam[0]
    assert isinstance(beam0, int) and 0 <= beam0 < 16
    assert np.allclose(ds_soft[0].range_angle, ra0)

    # Persist soft config -> hard param/config.yaml and verify auto-load on reopen
    saved = ds_soft.save_config()
    assert saved == scenario / "param" / "config.yaml"
    ds_reopened = dv.open(scenario, device="cpu", quiet=True)
    assert ds_reopened.config.radar.carrier_freq == 77e9
    assert ds_reopened.config.radar.fmcw.n_chirps == 16
    assert ds_reopened.config.comm.bs_antenna.shape == (8, 1)


def test_cached_paths_sweep_and_config_hash_disk_cache(tmp_path: Path) -> None:
    """Verify zero-reload sweeps and SHA-256 config-hash disk cache isolation."""
    scenario = _create_mini_scenario(tmp_path / "data", n_scenes=4)
    cache_dir = tmp_path / "cache"

    ds = (
        dv.open(scenario, device="cpu", cache_dir=cache_dir, quiet=True)
        .with_radar(
            "TI_AWR2243_SIMO",
            enable_noise=True,
            fmcw={"n_chirps": 8, "n_samples_per_chirp": 32},
            impairments={"seed": 42, "sigma_iq": 1e-4},
        )
        .cache_paths(maxsize=16)
    )

    # Deterministic per-scene noise seeding + disk cache hit
    c1 = ds.radar[2]
    c2 = ds.radar[2]
    assert np.array_equal(c1, c2)
    hash_files = list(cache_dir.rglob("radar_s2.npy"))
    assert len(hash_files) == 1

    # Changing rotation changes recipe_hash -> writes to separate cache dir, no stale data!
    results = []
    for rot, view in ds[0:2].sweep("radar.rx_antenna.rotation", [(0.0, 0.0, 0.0), (0.0, 0.0, -45.0)]):
        results.append((rot, view.radar[0]))
    assert not np.allclose(results[0][1], results[1][1])


@pytest.mark.parametrize("fmt", ["npz", "h5"])
def test_one_line_sharded_export_and_reopen_parity(tmp_path: Path, fmt: str) -> None:
    """Verify ds.export() writes resumable shards and dv.open(export_dir) matches live synthesis."""
    if fmt == "h5":
        pytest.importorskip("h5py")

    scenario = _create_mini_scenario(tmp_path / "src", n_scenes=5)
    ds = (
        dv.open(scenario, device="cpu", quiet=True)
        .with_radar(
            "TI_AWR2243_SIMO",
            enable_noise=False,
            fmcw={"n_chirps": 8, "n_samples_per_chirp": 32},
        )
        .with_comm(
            bs_antenna={"shape": (8, 1), "spacing": 0.5},
            ofdm={"subcarriers": 32, "selected_subcarriers": [0, 1]},
        )
        .with_codebook(dv.DFTCodebook(8, 16))
        .with_dsp(n_angle_fft=32)
    )

    export_dir = tmp_path / f"export_{fmt}"
    ds.export(
        export_dir,
        modalities=["range_angle", "best_beam"],
        shard_size=2,
        format=fmt,
    )
    assert len(list(export_dir.glob(f"shard_*.{fmt}"))) == 3

    # Resume is idempotent
    ds.export(export_dir, modalities=["range_angle", "best_beam"], shard_size=2, format=fmt, resume=True)

    # Reopen with identical API — zero re-synthesis!
    ds_exp = dv.open(export_dir)
    try:
        assert len(ds_exp) == 5
        for i in range(5):
            assert np.allclose(ds_exp.range_angle[i], ds.range_angle[i])
            assert ds_exp.best_beam[i] == ds.best_beam[i]
    finally:
        ds_exp.close()


def test_leak_free_splits_gap_aware_windows_and_pytorch_dataloader(tmp_path: Path) -> None:
    """Verify temporal splits enforce buffer gaps, windows skip scene gaps, and DataLoader works."""
    scenario = _create_mini_scenario(tmp_path, n_scenes=12)
    ds = (
        dv.open(scenario, device="cpu", quiet=True)
        .with_radar(
            "TI_AWR2243_SIMO",
            enable_noise=False,
            fmcw={"n_chirps": 8, "n_samples_per_chirp": 32},
        )
        .with_comm(
            bs_antenna={"shape": (4, 1), "spacing": 0.5},
            ofdm={"subcarriers": 16, "selected_subcarriers": [0]},
        )
        .with_codebook(dv.DFTCodebook(4, 8))
        .with_dsp(n_angle_fft=16)
    )

    # 1. Leak-free temporal split with gap=2
    train, val, test = ds.split((0.5, 0.25, 0.25), strategy="temporal", gap=2)
    assert max(train.scene_ids) + 2 < min(val.scene_ids)
    assert max(val.scene_ids) + 2 < min(test.scene_ids)
    assert set(train.scene_ids).isdisjoint(val.scene_ids)
    assert set(val.scene_ids).isdisjoint(test.scene_ids)

    # 2. Gap-aware sequence windowing: drop scene 5 -> no window may bridge 4 -> 6!
    gapped = ds.select(scenes=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
    win = gapped.window(history=3, horizon=1, inputs=["range_angle"], targets=["best_beam"])
    for k in range(len(win)):
        item = win[k]
        sids = item["scene_ids"]
        assert np.all(np.diff(sids) == 1)
        assert item["target_scene_id"] == int(sids[-1]) + 1
        assert item["range_angle"].shape == (3, 32, 16)

    # 3. PyTorch DataLoader integration
    if is_torch_available():
        loader = win.dataloader(batch_size=2, shuffle=False, num_workers=0)
        batch = next(iter(loader))
        assert tuple(batch["range_angle"].shape) == (2, 3, 32, 16)
        assert tuple(batch["best_beam"].shape) == (2,)
