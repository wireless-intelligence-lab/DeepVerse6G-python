Datasets, Sharded Exports & PyTorch ML Workflows
================================================

Modality Reference
------------------

Every modality is accessed lazily via ``ds.<modality>[i]`` or ``ds[i].<modality>`` (or
dict syntax ``ds[i]["radar"]``):

.. list-table:: DeepVerse 1.0 Modalities
   :header-rows: 1
   :widths: 16 26 16 14 28

   * - Modality
     - Shape / Type
     - Default Dtype
     - Exportable?
     - Notes
   * - ``radar``
     - ``(N_rx, N_tx_act, N_s, N_c)``
     - ``complex64``
     - Yes
     - Synthesized FMCW IF cube
   * - ``range_angle``
     - ``(N_range, N_angle)``
     - ``float32``
     - Yes
     - Controlled by ``with_dsp(...)``
   * - ``range_doppler``
     - ``(N_range, N_doppler)``
     - ``float32``
     - Yes
     - Controlled by ``with_dsp(...)``
   * - ``comm``
     - ``(N_ue_ports, N_bs_ports, K_sel)``
     - ``complex64``
     - Yes
     - BS → UE OFDM MIMO channel
   * - ``comm_bs``
     - ``(N_rx_bs, N_tx_bs, K_sel)``
     - ``complex64``
     - Yes
     - BS → BS OFDM channel (uses ``radar_link``)
   * - ``beam_powers``
     - ``(M,)``
     - ``float64``
     - Yes
     - Real non-negative beam power vector
   * - ``best_beam``
     - ``int``
     - ``int64``
     - Yes
     - Phase-invariant optimal beam index
   * - ``paths``
     - ``Paths`` object
     - —
     - No (use ``pack``)
     - Raw global-frame BS-BS ray paths
   * - ``comm_paths``
     - ``Paths`` object
     - —
     - No (use ``pack``)
     - Raw global-frame BS-UE ray paths
   * - ``camera``
     - ``(H, W, 3)`` RGB
     - ``uint8``
     - Yes (uniform)
     - Use ``ds.camera.path(i)`` for zero-copy path
   * - ``lidar``
     - ``(N_pts, 3+)``
     - ``float32``
     - No (ragged)
     - Pure-NumPy ``.pcd/.ply/.npy/.bin`` + ``.path(i)``
   * - ``mobility``
     - ``list[ObjectState]``
     - —
     - No (ragged)
     - Per-scene moving objects + velocities/boxes

Multi-BS, Multi-UE & Sensor Selection
-------------------------------------

.. code-block:: python

   # Select specific BS, UE, bistatic radar link, and distinct camera/LiDAR sensors:
   sub = ds.select(
       bs=1,
       ue=3,
       radar_link=(0, 1),
       camera_sensor="unit1_cam1",
       lidar_sensor="unit1_lidar1",
   )
   scene = sub.by_scene_id(100)       # Look up by explicit global scene_id
   ra_alt = ds.radar(100, rx_rotation=(0.0, 0.0, -45.0))  # Per-call override

Storage, Packing, Exporting & Caching Matrix
--------------------------------------------

- **Raw ``.mat`` scenario folder:** Zero upfront conversion; best for quick exploration.
- **Packed CSR path store (``deepverse pack`` / ``dv.pack_scenario``):** Compresses raw
  ray-tracing paths into 500-scene HDF5/NPZ shards (eliminates 14,000+ tiny ``.mat`` opens
  on Windows while allowing arbitrary radar/comm/antenna re-synthesis).
- **Pre-exported tensor shards (``ds.export(...)`` / ``deepverse export``):** Synthesizes
  radar/comm once per scene (DAG-deduplicated; streams HDF5 row-by-row with O(1) RAM) into
  resumable shards. Re-open with ``dv.open(export_dir)`` for zero-synthesis ML training
  (including ``ds_exp.radar_axes()``).
- **Opt-in disk cache (``ds.with_cache(cache_dir)``):** SHA-256 recipe-hashed per-scene
  ``.npy`` cache. Set ``impairments.seed=<int>`` for deterministic caching (unseeded random
  noise emits a warning and skips disk caching).

Leak-Free Splits, Gap-Aware Windowing & PyTorch DataLoader
----------------------------------------------------------

.. code-block:: python

   # 1. Leak-free temporal split with 10-frame buffer gap (or strategy="episode"):
   train, val, test = ds_exp.split((0.7, 0.15, 0.15), strategy="temporal", gap=10)

   # 2. Gap-aware sequence windows (never crosses missing scenes or episode boundaries):
   win_train = train.window(
       history=5,
       horizon=1,
       stride=1,
       inputs=["range_angle"],
       targets=["best_beam"],
       require_contiguous=True,
       cache_size=32,
   )

   # 3. Spawn- & fork-safe PyTorch DataLoader:
   loader = win_train.dataloader(batch_size=32, shuffle=True, num_workers=2)

.. note::
   When ``inputs`` and ``targets`` contain the same modality name (e.g., forecasting
   ``range_angle`` from past ``range_angle`` frames), the target key is automatically named
   ``"target_<modality>"``. When passing ``num_workers > 0`` on a live CUDA ``Dataset``,
   DeepVerse automatically clones worker synthesis to CPU (with a warning) to avoid Linux
   CUDA fork crashes and multi-context VRAM blowup on Windows; export shards first for
   maximum multi-worker GPU training throughput.
