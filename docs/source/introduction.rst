Introduction
============

**DeepVerse 6G** pairs co-located, time-synchronized multi-modal digital twin scenarios
(60 GHz / 28 GHz ray-tracing wireless channels, 77 GHz FMCW automotive radar, RGB cameras,
LiDAR point clouds, and 3D object mobility trajectories) with a fast, modular Python
synthesis and dataset engine.

What's New in 1.0 Beta
----------------------

- **Hardware-Validated Physics:** Exact carrier wavelength (:math:`\lambda = c / f_0`),
  FMCW chirp repetition interval (``t_period`` including idle/flyback time), consistent
  pre-steering delay filtering, independent radar carrier frequency (e.g., 77 GHz radar on
  60 GHz ray-tracing geometry), explicit 3D element coordinates & ``phase_sign``, 5 element
  radiation patterns, hardware elevation sub-array combining (e.g., Sivers 16x4 UPA to 16
  horizontal ports), and physical raw-IQ thermal AWGN / IF high-pass filter / LO phase noise.
- **100x–900x Faster Synthesis:** One-time ``os.scandir`` catalog indexing, static/dynamic
  FMCW path splitting, adaptive chunked NumPy CPU + PyTorch CPU/CUDA synthesis, and exact
  spatial-covariance Range-Angle maps (~4–12 ms/scene on RTX 2080 SUPER).
- **Zero-Boilerplate Lazy ``Dataset``:** Instant ``dv.open()`` (works even with no config
  file yet), zero ``tx``/``rx`` clutter in single-BS/UE scenarios, zero-reload parameter
  sweeps (``cache_paths().sweep()``), DAG-deduplicated resumable ``.h5``/``.npz`` exports,
  leak-free temporal/episode splits, gap-aware sequence windows, and Windows/Linux-safe
  PyTorch ``DataLoader(num_workers > 0)`` support.
- **Built-In Radar DSP & Codebooks:** Windowed Range/Doppler/Angle FFTs, MTI clutter
  suppression, multi-look border-safe 2D CA-CFAR, TDM-MIMO Doppler compensation,
  phase-invariant ``DFTCodebook`` and ``MeasuredPatternCodebook``, and calibrated hardware
  presets (``TI_AWR2243_SIMO``, ``TI_AWR2243_DEEPSENSE_S31``, ``TI_AWR2243_MIMO_3x4``,
  ``TI_AWR1843``, and ``DEEPSENSE_60GHZ_16X4``).

Legacy 0.x Archive
------------------

The legacy ``0.0.4a`` alpha release remains permanently available at git tag ``v0.0.4a``
and on branch ``main``.
