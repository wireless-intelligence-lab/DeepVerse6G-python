"""Unit tests for lazy CameraLoader, LiDARLoader (pure-NumPy PLY/NPY), and MobilityLoader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
import yaml

from deepverse.io import ScenarioCatalog
from deepverse.sensors import CameraLoader, LiDARLoader, MobilityLoader


def _write_ascii_ply(path: Path, pts: np.ndarray) -> None:
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {pts.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    body = "\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts)
    path.write_text(header + body + "\n", encoding="ascii")


def _write_binary_ply(path: Path, pts: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {pts.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header)
        pts.astype("<f4").tofile(fh)


def _write_ascii_pcd(path: Path, pts: np.ndarray) -> None:
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb label\n"
        "SIZE 4 4 4 4 4\n"
        "TYPE F F F F U\n"
        "COUNT 1 1 1 1 1\n"
        f"WIDTH {pts.shape[0]}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {pts.shape[0]}\n"
        "DATA ascii\n"
    )
    body = "\n".join(f"{x:.6f} {y:.6f} {z:.6f} 0.0 1" for x, y, z in pts)
    path.write_text(header + body + "\n", encoding="ascii")


def _write_binary_pcd(path: Path, pts: np.ndarray) -> None:
    header = (
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {pts.shape[0]}\n"
        "HEIGHT 1\n"
        f"POINTS {pts.shape[0]}\n"
        "DATA binary\n"
    ).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header)
        pts.astype("<f4").tofile(fh)


def test_camera_lidar_and_mobility_loaders(tmp_path: Path) -> None:
    scenario = tmp_path / "SensorScenario"
    param = scenario / "param"
    cam_dir = scenario / "camera" / "cam1"
    lidar_dir = scenario / "lidar" / "lidar1"
    param.mkdir(parents=True)
    cam_dir.mkdir(parents=True)
    lidar_dir.mkdir(parents=True)

    # Write scenario.yaml
    (param / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "modalities": [
                    {"name": "camera", "path": "camera", "sensors": [{"id": "cam1", "properties": {"fov": 90}}]},
                    {"name": "lidar", "path": "lidar", "sensors": [{"id": "lidar1", "properties": {"channels": 64}}]},
                    {"name": "moving_objects", "path": "param/mobility.mat"},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Camera files (PNG if matplotlib/PIL available, plus raw path test)
    (cam_dir / "0.jpg").write_bytes(b"fake")
    (cam_dir / "1.jpg").write_bytes(b"fake")

    # LiDAR files: ASCII PLY, binary PLY, NPY, ASCII PCD, binary PCD
    pts0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    pts1 = np.array([[7.0, 8.0, 9.0], [-1.0, -2.0, 0.5]], dtype=np.float32)
    pts2 = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    pts3 = np.array([[10.5, -2.5, 1.25], [3.0, 4.0, 5.0]], dtype=np.float32)
    pts4 = np.array([[-5.0, 6.0, 0.75]], dtype=np.float32)
    _write_ascii_ply(lidar_dir / "0.ply", pts0)
    _write_binary_ply(lidar_dir / "1.ply", pts1)
    np.save(lidar_dir / "2.npy", pts2)
    _write_ascii_pcd(lidar_dir / "3.pcd", pts3)
    _write_binary_pcd(lidar_dir / "4.pcd", pts4)

    # Mobility .mat file
    obj_info = np.array(
        [(1, "car", np.array([4.5, 1.9, 1.5]))],
        dtype=[("id", "i4"), ("name", "O"), ("dimensions", "O")],
    )
    scene_objs_0 = np.array(
        [(101, 1, np.array([10.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))],
        dtype=[("id", "i4"), ("type", "i4"), ("location", "O"), ("velocity", "O"), ("rotation", "O")],
    )
    scene_objs_1 = np.array(
        [(101, 1, np.array([15.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))],
        dtype=[("id", "i4"), ("type", "i4"), ("location", "O"), ("velocity", "O"), ("rotation", "O")],
    )
    scenes_struct = np.array(
        [(scene_objs_0,), (scene_objs_1,)],
        dtype=[("objects", "O")],
    )
    scipy.io.savemat(param / "mobility.mat", {"object_info": obj_info, "scene": scenes_struct})

    catalog = ScenarioCatalog.discover(scenario, use_cache=False)

    # CameraLoader
    cam = CameraLoader(catalog)
    assert cam.num_sensors == 1
    assert cam.sensor_ids == ["cam1"]
    assert cam.properties(0)["fov"] == 90
    assert cam.get_path(1, "cam1").name == "1.jpg"

    # LiDARLoader (pure NumPy ASCII/binary PLY, NPY, ASCII/binary PCD)
    lidar = LiDARLoader(catalog)
    assert lidar.num_sensors == 1
    assert np.allclose(lidar.load(0), pts0)
    assert np.allclose(lidar.load(1, "lidar1"), pts1)
    assert np.allclose(lidar.load(2), pts2)
    assert np.allclose(lidar.load(3), pts3)
    assert np.allclose(lidar.load(4), pts4)

    # MobilityLoader
    mob = MobilityLoader(catalog)
    assert mob.available is True
    assert mob.object_ids == [101]
    st0 = mob.get_scene(0)
    assert len(st0) == 1
    assert st0[0].object_type == "car"
    assert np.allclose(st0[0].position, [10.0, 0.0, 0.0])
    assert np.allclose(st0[0].dimensions, [4.5, 1.9, 1.5])
    s_ids, traj = mob.trajectory(101)
    assert np.array_equal(s_ids, [0, 1])
    assert np.allclose(traj, [[10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
