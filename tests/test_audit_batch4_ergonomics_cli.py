"""TDD tests for Audit Batch 4: Ergonomics, Comm Presets, Legacy config.m, CLI & Packaging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import deepverse as dv
from deepverse.cli import main as cli_main
from deepverse.config import load_config, parse_legacy_matlab_config
from deepverse.io import ScenarioCatalog, build_default_config
from tests.test_audit_batch3_dataset_concurrency import _make_full_scenario


# ---------------------------------------------------------------------------
# 1. Dataset ergonomics: context manager, summary, by_scene_id, radar_axes, comm_paths,
#    SceneView dict access, sweep("radar.rotation"), episode split, reprs, comm preset
# ---------------------------------------------------------------------------
def test_dataset_ergonomics_summary_by_scene_id_axes_and_sceneview(tmp_path: Path) -> None:
    """Audit E1-E6: context manager, summary(), by_scene_id(), radar_axes(), comm_paths, SceneView."""
    sc = _make_full_scenario(tmp_path, scene_ids=[10, 11, 12, 50, 51, 52], bs_ids_1based=[1], n_ue=1)
    with dv.open(sc, device="cpu", quiet=True) as ds:
        ds = (
            ds.with_radar(
                "TI_AWR2243_SIMO",
                enable_noise=False,
                fmcw={"n_chirps": 8, "n_samples_per_chirp": 32},
            )
            .with_comm("DEEPSENSE_60GHZ_16X4", ofdm={"subcarriers": 16, "selected_subcarriers": [0, 1]})
            .with_dsp(n_angle_fft=32)
        )

        # 60 GHz 16x4 UPA comm preset collapses 4 vertical elements -> 16 azimuth ports!
        assert ds.comm[0].shape == (1, 16, 2)
        assert "DEEPSENSE_60GHZ_16X4" in dv.list_comm_presets()

        # summary() returns human-readable overview
        summary = ds.summary()
        assert "Batch3Sc" in summary
        assert "6" in summary

        # by_scene_id() finds non-0-based scene directly & raises KeyError if missing
        sv50 = ds.by_scene_id(50)
        assert sv50.scene_id == 50
        assert np.allclose(sv50["range_angle"], ds.range_angle[3])
        assert "radar" in sv50.keys()
        with pytest.raises(KeyError):
            ds.by_scene_id(999)

        # radar_axes() auto-binds phase_sign=-1 from TI_AWR2243_SIMO and n_angle_fft=32 from dsp!
        axes = ds.radar_axes()
        assert axes["range_m"].shape == (32,)
        assert axes["velocity_mps"].shape == (8,)
        assert axes["angle_deg"].shape == (32,)
        # phase_sign=-1 means angle_axis_deg is descending (+90 -> -90)
        assert axes["angle_deg"][0] > axes["angle_deg"][-1]

        # comm_paths returns BS-UE Paths
        cp = ds.comm_paths[0]
        assert isinstance(cp, dv.Paths)
        assert cp.num_paths == 2

        # Clean __repr__ on Paths, ModalityView, WindowedDataset, Codebook
        assert "Paths(" in repr(cp)
        assert "ModalityView(" in repr(ds.radar)
        assert "WindowedDataset(" in repr(ds.window(history=2, horizon=1))
        assert "DFTCodebook(" in repr(dv.DFTCodebook(16, 64))

        # sweep("radar.rotation", ...) shortcut updates BOTH tx and rx rotation!
        rot_vals = [(0.0, 0.0, -30.0), (0.0, 0.0, -60.0)]
        for rot, view in ds[0:2].cache_paths().sweep("radar.rotation", rot_vals):
            assert view.config.radar.tx_antenna.rotation == rot
            assert view.config.radar.rx_antenna.rotation == rot

        # Episode-aware split separates [10,11,12] and [50,51,52] cleanly without breaking episodes!
        ep_train, ep_val = ds.split((0.5, 0.5), strategy="episode")
        assert ep_train.scene_ids == [10, 11, 12]
        assert ep_val.scene_ids == [50, 51, 52]

        # Closing a derived slice view must NOT break the parent Dataset!
        sub = ds[0:2]
        sub.close()
        assert ds.radar[0].shape == (4, 1, 32, 8)


def test_unseeded_cache_dir_warns_user(tmp_path: Path) -> None:
    """Audit E7: using cache_dir with unseeded stochastic noise warns instead of silently skipping."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1], bs_ids_1based=[1], n_ue=1)
    ds = (
        dv.open(sc, device="cpu", cache_dir=tmp_path / "cache", quiet=True)
        .with_radar("TI_AWR2243_SIMO", enable_noise=True, fmcw={"n_chirps": 4, "n_samples_per_chirp": 16})
    )
    with pytest.warns(UserWarning, match="cache_dir|seed"):
        _ = ds.radar[0]


# ---------------------------------------------------------------------------
# 2. Compact zero-config YAML, catalog.json invalidation, CLI info <config.yaml>, progress flag
# ---------------------------------------------------------------------------
def test_compact_default_config_catalog_invalidation_and_cli_config_info(tmp_path: Path, capsys) -> None:
    """Audit E8-E10: build_default_config sets scenes=None; save_config invalidates catalog.json."""
    sc = _make_full_scenario(tmp_path, scene_ids=[0, 1, 2], bs_ids_1based=[1], n_ue=1)
    cat = ScenarioCatalog.discover(sc, use_cache=False)
    cat.save_json()  # Write param/catalog.json BEFORE config.yaml exists (detected_config_path=None)
    assert (sc / "param" / "catalog.json").is_file()

    cfg = build_default_config(cat)
    assert cfg.scenes is None  # Compact YAML — never dumps 7,000 scene IDs!

    # Save soft config -> must invalidate stale catalog.json so reopen loads the new config.yaml!
    ds = dv.open(sc, device="cpu", quiet=True).with_radar(
        "TI_AWR2243_SIMO", enable_noise=False, fmcw={"n_chirps": 4, "n_samples_per_chirp": 16}
    )
    cfg_path = ds.save_config()
    assert cfg_path.is_file()
    reopened = dv.open(sc, device="cpu", quiet=True)
    assert reopened.config.radar.carrier_freq == 77e9

    # deepverse info <config.yaml> must work cleanly!
    rc = cli_main(["info", str(cfg_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "77" in out

    # export(..., progress=False) and pack_scenario(..., progress=False) work cleanly
    ds.export(tmp_path / "exp_np", modalities=["range_angle"], format="npz", progress=False)
    dv.pack_scenario(sc, tmp_path / "pack_np", format="npz", progress=False)


# ---------------------------------------------------------------------------
# 3. Hardened legacy config.m parser
# ---------------------------------------------------------------------------
def test_legacy_matlab_config_hardening() -> None:
    """Audit L1-L5: unprefixed Windows paths, [16 4], 0:5, [true false], scalar IDs, unknown keys."""
    legacy_m = r"""
    dv.dataset_folder = 'C:\Users\alice\DeepVerse\scenarios';
    dv.scenario = 'DT31';
    dv.basestations = [1 2];
    dv.scenes = 0:2:6;
    dv.camera = true;
    dv.camera_id = 1;
    dv.comm.enable = true;
    dv.comm.OFDM.bandwidth = 0.05;
    dv.comm.OFDM.subcarriers = 64;
    dv.comm.OFDM.selected_subcarriers = 0;
    dv.comm.bs_antenna.shape = [16 4];
    dv.comm.bs_antenna.rotation = [0 0 -90];
    dv.radar.enable = true;
    dv.radar.FMCW.Fs = 5e6;
    dv.radar.FMCW.active_tx_mask = [true false false];
    dv.some_removed_v0_flag = 123;
    """
    parsed = parse_legacy_matlab_config(legacy_m)
    assert parsed["dataset_folder"] == r"C:\Users\alice\DeepVerse\scenarios"
    assert parsed["basestations"] == [1, 2]
    assert parsed["scenes"] == [0, 2, 4, 6]
    assert parsed["radar"]["FMCW"]["active_tx_mask"] == [True, False, False]

    with pytest.warns(UserWarning, match="Ignoring unknown legacy config key"):
        cfg = load_config(parsed, strict=False)
    assert cfg.sensors.camera_ids == [1]
    assert cfg.comm.ofdm.selected_subcarriers == [0]
    assert cfg.comm.bs_antenna.shape == (16, 4)
    assert cfg.comm.bs_antenna.rotation == (0.0, 0.0, -90.0)
    assert cfg.radar.fmcw.active_tx_mask == [True, False, False]

    # Real DT31 config.m uses string camera_id & lidar_id lists!
    dt31_m = """
    dv.dataset_folder = 'scenarios';
    dv.scenario = 'DT31';
    dv.scenes = [0:10];
    dv.camera = false;
    dv.camera_id = ["unit1_cam1"];
    dv.lidar = false;
    dv.lidar_id = ["unit1_lidar1"];
    """
    cfg_dt31 = load_config(parse_legacy_matlab_config(dt31_m))
    assert cfg_dt31.sensors.camera_ids == ["unit1_cam1"]
    assert cfg_dt31.sensors.lidar_ids == ["unit1_lidar1"]


def test_dt31_deepsense_s31_preset_and_yaml_config() -> None:
    """Verify hardware-calibrated DT31 <-> DeepSense S31 preset and drop-in YAML config."""
    preset = dv.get_radar_preset("TI_AWR2243_DEEPSENSE_S31")
    assert preset.carrier_freq == 77e9
    assert preset.fmcw.chirp_slope == 8.014e12
    assert preset.fmcw.fs == 6.2e6
    assert np.isclose(preset.fmcw.t_period, 46.29e-6)
    assert preset.rx_antenna.rotation == (0.0, 0.0, -57.2)
    assert preset.impairments.antenna_gain_dbi == 10.0

    repo_root = Path(__file__).resolve().parent.parent
    yaml_cfg = dv.load_config(repo_root / "configs" / "dt31_deepsense_s31.yaml")
    assert yaml_cfg.scenario == "DT31"
    assert yaml_cfg.scenes is None
    assert yaml_cfg.comm.bs_antenna.shape == (16, 4)
    assert dv.Antenna.from_config(yaml_cfg.comm.bs_antenna).num_ports == 16
    assert yaml_cfg.radar.carrier_freq == 77e9
    assert yaml_cfg.radar.rx_antenna.phase_sign == -1


# ---------------------------------------------------------------------------
# 4. Packaging & top-level exports
# ---------------------------------------------------------------------------
def test_packaging_py_typed_and_top_level_exports() -> None:
    """Audit PKG1: py.typed marker & ergonomic top-level exports."""
    pkg_dir = Path(dv.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    for name in (
        "open",
        "open_dataset",
        "AntennaConfig",
        "CommConfig",
        "RadarConfig",
        "RFImpairmentsConfig",
        "get_comm_preset",
        "list_comm_presets",
        "range_angle_map",
        "range_doppler_map",
        "ca_cfar_2d",
        "tdm_doppler_compensate",
    ):
        assert hasattr(dv, name), f"Missing top-level export deepverse.{name}"
