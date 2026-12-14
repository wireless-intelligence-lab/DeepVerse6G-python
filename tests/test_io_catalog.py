"""Tests for fast ScenarioCatalog discovery, zero-config defaults, and MatPathReader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import yaml

from deepverse.io import (
    MatPathReader,
    ScenarioCatalog,
    build_default_config,
)
from deepverse.physics import SPEED_OF_LIGHT


def _make_matlab_channels_cell(matrices: list[np.ndarray]) -> np.ndarray:
    """Create a MATLAB-style (1, N) object cell array matching Wireless InSite .mat files."""
    cells = np.empty((1, len(matrices)), dtype=object)
    for i, mat in enumerate(matrices):
        inner = np.empty((1, 1), dtype=object)
        inner[0, 0] = mat
        cells[0, i] = inner
    return cells


def _create_mini_scenario(root: Path, n_scenes: int = 5) -> Path:
    """Build a realistic miniature DeepVerse scenario directory in ``root``."""
    scenario = root / "MiniDT31"
    wireless = scenario / "wireless"
    param = scenario / "param"
    cam_dir = scenario / "camera" / "cam1"
    lidar_dir = scenario / "lidar" / "lidar1"
    wireless.mkdir(parents=True)
    param.mkdir(parents=True)
    cam_dir.mkdir(parents=True)
    lidar_dir.mkdir(parents=True)

    # wireless/params.mat
    scipy.io.savemat(
        wireless / "params.mat",
        {
            "carrier_freq": np.array([[60e9]]),
            "transmit_power": np.array([[10.0]]),
            "num_BS": np.array([[1]]),
            "user_grids": np.array([[1, 1, 2]]),
            "doppler_available": np.array([[1]]),
            "dual_polar_available": np.array([[0]]),
        },
    )

    # param/scenario.yaml
    (param / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "modalities": [
                    {"name": "camera", "path": "camera", "sensors": [{"id": "cam1", "properties": {"fps": 10}}]},
                    {"name": "lidar", "path": "lidar", "sensors": [{"id": "lidar1"}]},
                    {"name": "moving_objects", "path": "param/mobility.mat"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (param / "mobility.mat").write_bytes(b"placeholder")

    for s in range(n_scenes):
        (cam_dir / f"frame_{s}.jpg").write_bytes(b"jpg")
        (lidar_dir / f"scan_{s}.ply").write_bytes(b"ply")
        s_dir = wireless / f"scene_{s}"
        s_dir.mkdir()

        # BS1_BS.mat (monostatic radar, 3 paths per scene)
        n_paths = 3
        bs_mat = np.zeros((10, n_paths), dtype=np.float64)
        bs_mat[0] = [10.0, 20.0, 30.0]  # phase (deg)
        bs_mat[1] = [1e-7 * (s + 1), 2e-7, 3e-7]  # ToA (s)
        bs_mat[2] = [-90.0, -95.0, -100.0]  # power (dBm before +30 norm)
        bs_mat[3] = [15.0, -10.0, 5.0]  # DoA_phi (deg)
        bs_mat[4] = [90.0, 90.0, 90.0]  # DoA_theta (deg)
        bs_mat[5] = [15.0, -10.0, 5.0]  # DoD_phi (deg)
        bs_mat[6] = [90.0, 90.0, 90.0]  # DoD_theta (deg)
        bs_mat[7] = [1.0, 0.0, 0.0]  # LoS
        bs_mat[8] = [10.0 + s, -5.0, 0.0]  # Doppler_vel (m/s)
        bs_mat[9] = [0.0, 0.0, 0.0]  # Doppler_acc

        scipy.io.savemat(
            s_dir / "BS1_BS.mat",
            {
                "channels": _make_matlab_channels_cell([bs_mat]),
                "rx_locs": np.array([[1.0, 2.0, 3.0, 0.0, 0.0]]),
                "tx_loc": np.array([[1.0, 2.0, 3.0]]),
            },
        )

        # BS1_UE_0-1.mat (2 UEs: UE0 has 2 paths, UE1 has 0 paths)
        ue0_mat = bs_mat[:, :2].copy()
        ue0_mat[3] = [25.0 + s, -20.0]
        ue1_mat = np.empty((10, 0), dtype=np.float64)
        scipy.io.savemat(
            s_dir / "BS1_UE_0-1.mat",
            {
                "channels": _make_matlab_channels_cell([ue0_mat, ue1_mat]),
                "rx_locs": np.array(
                    [
                        [10.0 + s, 5.0, 1.5, 11.2, 85.0],
                        [20.0 + s, 8.0, 1.5, 21.5, 92.0],
                    ]
                ),
            },
        )

    return scenario


def test_catalog_discovery_json_cache_and_zero_config(tmp_path: Path) -> None:
    scenario = _create_mini_scenario(tmp_path, n_scenes=5)

    catalog = ScenarioCatalog.discover(scenario, use_cache=False)
    assert catalog.scenario_name == "MiniDT31"
    assert catalog.scene_ids == [0, 1, 2, 3, 4]
    assert catalog.bs_ids_1based == [1]
    assert catalog.num_ue_estimate == 2
    assert catalog.wireless_params is not None
    assert catalog.wireless_params.carrier_freq == 60e9
    assert catalog.wireless_params.doppler_available is True
    assert len(catalog.cameras) == 1 and catalog.cameras[0].num_files == 5
    assert len(catalog.lidars) == 1 and catalog.lidars[0].num_files == 5
    assert catalog.mobility_file == "param/mobility.mat"
    assert catalog.detected_config_path is None

    # Save and reload catalog.json cleanly
    cache_file = catalog.save_json()
    reloaded = ScenarioCatalog.discover(scenario, use_cache=True)
    assert cache_file.is_file()
    assert reloaded.to_dict() == catalog.to_dict()

    # Zero-config auto-generation
    cfg = build_default_config(catalog)
    assert cfg.scenario == "MiniDT31"
    assert cfg.basestations == [1]
    assert cfg.scenes is None  # Compact default (auto-discovers all scenes on load)
    assert cfg.radar.enable is True
    assert cfg.comm.enable is True
    assert cfg.sensors.camera is True
    assert cfg.sensors.lidar is True
    assert cfg.sensors.position is True


def test_mat_path_reader_bs_ue_cache_and_prefetch(tmp_path: Path) -> None:
    scenario = _create_mini_scenario(tmp_path, n_scenes=5)
    catalog = ScenarioCatalog.discover(scenario, use_cache=False)
    reader = MatPathReader(catalog, cache_maxsize=8)

    # 1. BS-BS link (monostatic radar)
    link_radar = reader.load_bs_bs(scene_id=2, tx_bs=0, rx_bs=0)
    assert link_radar.paths.num_paths == 3
    assert np.isclose(link_radar.paths.wavelength, SPEED_OF_LIGHT / 60e9)
    assert np.isclose(link_radar.paths.toa[0], 3e-7)
    assert np.isclose(np.degrees(link_radar.paths.doa_phi[0]), 15.0)
    assert np.isclose(link_radar.paths.doppler_vel[0], 12.0)
    # Power: -90 dBm received from 10 dBm transmit_power -> 100 dB pathloss = 1e-10 W/W (1W-normalized)
    assert np.isclose(link_radar.paths.power[0], 1e-10, rtol=1e-12, atol=0.0)
    assert np.allclose(link_radar.tx_loc, [1.0, 2.0, 3.0])

    # 2. BS-UE link (UE0 with 2 paths + fallback tx_loc from BS1_BS.mat; UE1 empty)
    link_ue0 = reader.load_bs_ue(scene_id=3, tx_bs=0, ue_idx=0)
    assert link_ue0.paths.num_paths == 2
    assert np.isclose(np.degrees(link_ue0.paths.doa_phi[0]), 28.0)
    assert np.allclose(link_ue0.rx_loc, [13.0, 5.0, 1.5])
    assert np.allclose(link_ue0.tx_loc, [1.0, 2.0, 3.0])

    link_ue1 = reader.load_bs_ue(scene_id=3, tx_bs=0, ue_idx=1)
    assert link_ue1.paths.num_paths == 0

    # 3. LRU cache returns exact cached object
    assert reader.load_bs_bs(scene_id=2, tx_bs=0, rx_bs=0) is link_radar

    # 4. Threaded prefetch preserves exact scene order
    streamed = list(reader.iter_prefetch([0, 1, 2, 3, 4], link_type="bs-bs", num_workers=3))
    assert [item.scene_id for item in streamed] == [0, 1, 2, 3, 4]
    assert np.allclose([item.paths.toa[0] for item in streamed], [1e-7, 2e-7, 3e-7, 4e-7, 5e-7])


def test_real_matlab_struct_p_field_and_root_scenario_yaml(tmp_path: Path) -> None:
    """Regression test for real Wireless InSite dtype=[('p', 'O')] structs and root scenario.yaml."""
    sc = tmp_path / "RealLayout"
    (sc / "wireless" / "scene_0").mkdir(parents=True)
    (sc / "wireless" / "scene_1").mkdir(parents=True)
    (sc / "LiDAR" / "bs1").mkdir(parents=True)
    (sc / "LiDAR" / "bs1" / "0.ply").write_bytes(b"ply")

    scipy.io.savemat(
        sc / "wireless" / "params.mat",
        {
            "carrier_freq": np.array([[28e9]]),
            "transmit_power": np.array([[0.0]]),
            "num_BS": np.array([[1]]),
            "user_grids": np.array([[1, 1, 1]]),
            "doppler_available": np.array([[1]]),
            "dual_polar_available": np.array([[0]]),
        },
    )
    # Root-level scenario.yaml (not in param/) with lowercase 'lidar' matching 'LiDAR'
    (sc / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "modalities": [
                    {"name": "LiDAR", "path": "lidar", "sensors": [{"id": "bs1"}]},
                ]
            }
        ),
        encoding="utf-8",
    )

    p_mat = np.zeros((10, 2), dtype=np.float64)
    p_mat[1] = [1e-7, 2e-7]
    p_mat[2] = [-80.0, -90.0]
    p_mat[4] = [90.0, 90.0]
    p_mat[6] = [90.0, 90.0]

    # Exact MATLAB struct array: channels[0, 0] has dtype=[('p', 'O')]
    struct_cell = np.empty((1, 1), dtype=[("p", "O")])
    struct_cell[0, 0]["p"] = p_mat
    outer = np.empty((1, 1), dtype=object)
    outer[0, 0] = struct_cell

    scipy.io.savemat(
        sc / "wireless" / "scene_0" / "BS1_BS.mat",
        {"channels": outer, "rx_locs": np.array([[0.0, 0.0, 5.0, 0.0, 0.0]])},
    )
    # UE spawns only in scene_1 (not scene_0!)
    scipy.io.savemat(
        sc / "wireless" / "scene_1" / "BS1_BS.mat",
        {"channels": outer, "rx_locs": np.array([[0.0, 0.0, 5.0, 0.0, 0.0]])},
    )
    scipy.io.savemat(
        sc / "wireless" / "scene_1" / "BS1_UE_0-1.mat",
        {"channels": outer, "rx_locs": np.array([[10.0, 0.0, 1.5, 10.6, 80.0]])},
    )

    cat = ScenarioCatalog.discover(sc, use_cache=False)
    assert len(cat.lidars) == 1 and cat.lidars[0].num_files == 1
    assert cat.num_ue_estimate == 1

    reader = MatPathReader(cat)
    bs_link = reader.load_bs_bs(0, 0, 0)
    assert bs_link.paths.num_paths == 2
    assert np.isclose(bs_link.paths.toa[0], 1e-7)

    ue_link = reader.load_bs_ue(1, 0, 0)
    assert ue_link.paths.num_paths == 2
    assert np.allclose(ue_link.rx_loc, [10.0, 0.0, 1.5])
