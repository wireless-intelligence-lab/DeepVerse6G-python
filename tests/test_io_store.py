"""Tests for unified PathStore and sharded CSR packer (.npz and .h5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from deepverse.io import (
    MatPathReader,
    PathStore,
    ShardedPathStore,
    open_path_store,
    pack_scenario,
)
from tests.test_io_catalog import _create_mini_scenario


@pytest.mark.parametrize("fmt", ["npz", "h5"])
def test_pack_and_roundtrip_sharded_store(tmp_path: Path, fmt: str) -> None:
    if fmt == "h5":
        pytest.importorskip("h5py")

    scenario = _create_mini_scenario(tmp_path / "src", n_scenes=5)
    raw_store = open_path_store(scenario)
    assert isinstance(raw_store, MatPathReader)
    assert isinstance(raw_store, PathStore)

    pack_dir = tmp_path / f"packed_{fmt}"
    pack_scenario(scenario, pack_dir, shard_size=2, format=fmt, num_workers=2)

    # 5 scenes with shard_size=2 -> 3 shards (2 + 2 + 1)
    shard_files = sorted(pack_dir.glob(f"shard_*.{fmt}"))
    assert len(shard_files) == 3
    assert (pack_dir / "manifest.json").is_file()

    packed_store = open_path_store(pack_dir)
    assert isinstance(packed_store, ShardedPathStore)
    assert isinstance(packed_store, PathStore)

    try:
        for sid in range(5):
            raw_bs = raw_store.load_bs_bs(sid, tx_bs=0, rx_bs=0)
            pk_bs = packed_store.load_bs_bs(sid, tx_bs=0, rx_bs=0)
            # ToA stored in float64 (exact!), angles/power in float32 (rtol=1e-6)
            assert np.allclose(pk_bs.paths.toa, raw_bs.paths.toa, rtol=1e-12, atol=0.0)
            assert np.allclose(pk_bs.paths.power, raw_bs.paths.power, rtol=1e-6)
            assert np.allclose(pk_bs.paths.doa_phi, raw_bs.paths.doa_phi, rtol=1e-6)
            assert np.allclose(pk_bs.paths.doppler_vel, raw_bs.paths.doppler_vel, rtol=1e-6)
            assert np.allclose(pk_bs.tx_loc, raw_bs.tx_loc, rtol=1e-12)

            # BS-UE0 (non-empty) and BS-UE1 (0 paths!)
            raw_ue0 = raw_store.load_bs_ue(sid, tx_bs=0, ue_idx=0)
            pk_ue0 = packed_store.load_bs_ue(sid, tx_bs=0, ue_idx=0)
            assert np.allclose(pk_ue0.paths.doa_phi, raw_ue0.paths.doa_phi, rtol=1e-6)
            assert np.allclose(pk_ue0.rx_loc, raw_ue0.rx_loc, rtol=1e-12)

            pk_ue1 = packed_store.load_bs_ue(sid, tx_bs=0, ue_idx=1)
            assert pk_ue1.paths.num_paths == 0

        # Resume is idempotent (skips completed shards cleanly)
        pack_scenario(scenario, pack_dir, shard_size=2, format=fmt, resume=True)

        # Prefetch iterator preserves exact scene order
        streamed = list(packed_store.iter_prefetch([0, 2, 4], link_type="bs-bs"))
        assert [it.scene_id for it in streamed] == [0, 2, 4]
    finally:
        packed_store.close()
