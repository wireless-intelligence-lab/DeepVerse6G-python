"""Tests for the deepverse CLI (info, init, pack, export)."""

from __future__ import annotations

from pathlib import Path

import deepverse as dv
from deepverse.cli import main
from tests.test_io_catalog import _create_mini_scenario


def test_cli_info_init_pack_export(tmp_path: Path, capsys) -> None:
    scenario = _create_mini_scenario(tmp_path / "data", n_scenes=4)

    # 1. info on raw scenario
    assert main(["info", str(scenario)]) == 0
    out = capsys.readouterr().out
    assert "MiniDT31" in out
    assert "60 GHz" in out

    # 2. init param/config.yaml with preset & rotation
    assert (
        main(
            [
                "init",
                str(scenario),
                "--preset",
                "TI_AWR2243_SIMO",
                "--rotation",
                "0",
                "0",
                "-90",
                "--no-noise",
            ]
        )
        == 0
    )
    cfg_path = scenario / "param" / "config.yaml"
    assert cfg_path.is_file()
    cfg = dv.load_config(cfg_path)
    assert cfg.radar.carrier_freq == 77e9
    assert cfg.radar.tx_antenna.rotation == (0.0, 0.0, -90.0)
    assert cfg.radar.impairments.enable_noise is False

    # 3. pack raw scenario -> sharded npz store
    pack_dir = tmp_path / "packed"
    assert main(["pack", str(scenario), str(pack_dir), "--shard-size", "2", "--format", "npz"]) == 0
    assert (pack_dir / "manifest.json").is_file()
    assert main(["info", str(pack_dir)]) == 0
    assert "sharded_paths" in capsys.readouterr().out

    # 4. export modalities -> resumable sharded dataset
    # Edit config to small chirp count for fast CLI export test
    cfg.radar.fmcw.n_chirps = 8
    cfg.radar.fmcw.n_samples_per_chirp = 32
    dv.save_config(cfg, cfg_path)

    export_dir = tmp_path / "exported"
    assert (
        main(
            [
                "export",
                str(scenario),
                str(export_dir),
                "-m",
                "range_angle",
                "best_beam",
                "--device",
                "cpu",
                "--shard-size",
                "2",
                "--format",
                "npz",
            ]
        )
        == 0
    )
    assert main(["info", str(export_dir)]) == 0
    assert "exported_dataset" in capsys.readouterr().out

    ds_exp = dv.open(export_dir)
    try:
        assert len(ds_exp) == 4
        assert ds_exp.range_angle[0].shape == (32, 64)
    finally:
        ds_exp.close()
