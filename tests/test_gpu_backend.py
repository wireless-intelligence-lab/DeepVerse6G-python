"""PyTorch CPU & CUDA backend parity tests and Verification Test #6 GPU benchmark."""

from __future__ import annotations

import time

import numpy as np
import pytest

from deepverse.comm import OFDMChannel
from deepverse.physics import (
    Antenna,
    Paths,
    is_cuda_available,
    is_torch_available,
    resolve_backend_and_device,
)
from deepverse.radar import FMCWWaveform, RadarChannel


def _random_paths(n_paths: int, carrier_freq: float, max_toa: float, seed: int = 0) -> Paths:
    rng = np.random.default_rng(seed)
    return Paths(
        power=rng.uniform(1e-9, 1e-6, size=n_paths),
        phase=rng.uniform(-np.pi, np.pi, size=n_paths),
        toa=rng.uniform(1e-8, max_toa, size=n_paths),
        dod_theta=np.full(n_paths, np.pi / 2),
        dod_phi=rng.uniform(-1.0, 1.0, size=n_paths),
        doa_theta=np.full(n_paths, np.pi / 2),
        doa_phi=rng.uniform(-1.0, 1.0, size=n_paths),
        carrier_freq=carrier_freq,
        doppler_vel=rng.uniform(-25.0, 25.0, size=n_paths),
        doppler_acc=rng.uniform(-1.0, 1.0, size=n_paths),
    )


def test_device_backend_resolution() -> None:
    assert resolve_backend_and_device(device="cpu", backend="auto") == ("numpy", "cpu")
    assert resolve_backend_and_device(device="cpu", backend="numpy") == ("numpy", "cpu")
    if is_torch_available():
        assert resolve_backend_and_device(device="cpu", backend="torch") == ("torch", "cpu")
    if is_cuda_available():
        assert resolve_backend_and_device(device="auto", backend="auto") == ("torch", "cuda")
        assert resolve_backend_and_device(device="cuda", backend="auto") == ("torch", "cuda")
        with pytest.raises(ValueError, match="backend='numpy'"):
            resolve_backend_and_device(device="cuda", backend="numpy")


@pytest.mark.skipif(not is_torch_available(), reason="PyTorch not installed")
@pytest.mark.parametrize(
    "device,dtype,rtol,atol",
    [
        ("cpu", "complex128", 1e-11, 1e-13),
        ("cpu", "complex64", 1e-4, 1e-5),
        pytest.param(
            "cuda",
            "complex128",
            1e-11,
            1e-13,
            marks=pytest.mark.skipif(not is_cuda_available(), reason="CUDA unavailable"),
        ),
        pytest.param(
            "cuda",
            "complex64",
            1e-4,
            1e-5,
            marks=pytest.mark.skipif(not is_cuda_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_radar_and_ofdm_torch_matches_numpy(
    device: str, dtype: str, rtol: float, atol: float
) -> None:
    """Verify PyTorch CPU & CUDA match NumPy reference (including TDM-MIMO & T_period > T_chirp)."""
    f0 = 77e9
    waveform = FMCWWaveform(
        n_chirps=32,
        n_samples_per_chirp=64,
        chirp_slope=30e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=10e-6,  # non-zero T_pause
        tdm_mimo=True,
    )
    paths = _random_paths(150, carrier_freq=f0, max_toa=0.4 * waveform.t_chirp, seed=11)
    tx_ant = Antenna(shape=(2, 1), spacing=0.5, phase_sign=-1)
    rx_ant = Antenna(shape=(4, 1), spacing=0.5, phase_sign=-1)

    ch_np = RadarChannel(tx_ant, rx_ant, waveform, dtype=dtype, device="cpu", backend="numpy")
    ch_pt = RadarChannel(
        tx_ant, rx_ant, waveform, dtype=dtype, device=device, backend="torch", chunk_size=64
    )

    cube_np = ch_np.generate(paths)
    cube_pt = ch_pt.generate(paths)
    assert cube_pt.shape == cube_np.shape
    assert np.allclose(cube_pt, cube_np, rtol=rtol, atol=atol)

    # OFDM parity check (including elevation combining)
    bs_ant = Antenna(
        shape=(8, 2),
        spacing=0.5,
        elevation_combining_weights=[0.70710678, 0.70710678],
    )
    ue_ant = Antenna(shape=(1, 1))
    ofdm_np = OFDMChannel(
        bs_ant, ue_ant, carrier_freq=60e9, bandwidth_hz=50e6, total_subcarriers=64,
        selected_subcarriers=list(range(16)), dtype=dtype, device="cpu", backend="numpy",
    )
    ofdm_pt = OFDMChannel(
        bs_ant, ue_ant, carrier_freq=60e9, bandwidth_hz=50e6, total_subcarriers=64,
        selected_subcarriers=list(range(16)), dtype=dtype, device=device, backend="torch",
    )
    paths_comm = _random_paths(40, carrier_freq=60e9, max_toa=200e-9, seed=22)
    h_np = ofdm_np.generate(paths_comm)
    h_pt = ofdm_pt.generate(paths_comm)
    assert np.allclose(h_pt, h_np, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Verification Test #6: Memory & Speed GPU Benchmark (100 scenes, 4x256x250)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not is_cuda_available(), reason="CUDA GPU required for Verification Test #6")
def test_gpu_100_scenes_radar_benchmark() -> None:
    """Blueprint Test #6: 100 scenes of 4x256x250 radar on GPU < 3 s and < 2 GB peak GPU RAM."""
    import torch

    f0 = 77e9
    waveform = FMCWWaveform(
        n_chirps=250,
        n_samples_per_chirp=256,
        chirp_slope=15e12,
        fs=10e6,
        carrier_freq=f0,
        t_period=50e-6,
    )
    tx_ant = Antenna(shape=(1, 1))
    rx_ant = Antenna(shape=(4, 1), spacing=0.5)

    # Realistic post-pruning radar scenes (~256 strong paths per scene; 100 scenes)
    scenes = [_random_paths(256, carrier_freq=f0, max_toa=0.3 * waveform.t_chirp, seed=s) for s in range(100)]

    channel = RadarChannel(
        tx_ant,
        rx_ant,
        waveform,
        dtype="complex64",
        device="cuda",
        backend="torch",
        chunk_size=256,
    )

    # Warm up CUDA context & cuBLAS kernels once
    _ = channel.generate(scenes[0], return_torch=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    batch = channel.generate_batch(scenes, return_torch=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gpu_bytes = torch.cuda.max_memory_allocated()

    assert batch.shape == (100, 4, 1, 256, 250)
    assert peak_gpu_bytes < 2 * 1024 ** 3, f"Peak GPU memory {peak_gpu_bytes / 1e9:.2f} GB >= 2 GB"
    assert elapsed < 3.0, f"100 scenes took {elapsed:.2f} s (>= 3.0 s target)"
