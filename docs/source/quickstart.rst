Quickstart
==========

Installation
------------

Lightweight CPU install (NumPy / SciPy / Pydantic):

.. code-block:: bash

   pip install DeepVerse

Recommended NVIDIA CUDA GPU install (~100x–900x faster radar synthesis):

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cu121
   pip install "DeepVerse[io]"

Fast multi-threaded CPU install (5x faster radar without a GPU — pass ``backend="torch"``):

.. code-block:: bash

   pip install "DeepVerse[gpu,io]"

Opening Any Scenario (Zero-Config)
----------------------------------

``dv.open()`` works on raw DeepVerse scenario folders (with or without ``config.yaml`` /
legacy ``config.m``), config files, packed CSR path stores, or pre-exported shard datasets:

.. code-block:: python

   import deepverse as dv

   with dv.open(
       "scenarios/DT31",
       radar="TI_AWR2243_DEEPSENSE_S31",
       comm="DEEPSENSE_60GHZ_16X4",
       device="auto",
   ) as ds:
       print(ds.summary())

       cube = ds.radar[100]          # (4, 1, 256, 250) complex FMCW IF cube
       ra   = ds.range_angle[100]    # (256, 64) Range-Angle power map
       rd   = ds.range_doppler[100]  # (256, 250) Range-Doppler power map
       axes = ds.radar_axes()        # {'range_m', 'velocity_mps', 'angle_deg'}
       H    = ds.comm[100]           # (1, 16, 512) 60 GHz OFDM channel
       beam = ds.best_beam[100]      # phase-invariant optimal beam index
       pts  = ds.lidar[100]          # (N_pts, 3+) LiDAR point cloud
       mob  = ds.mobility[100]       # moving object states at scene 100

Soft In-Code Configuration & Saving
-----------------------------------

.. code-block:: python

   ds = (
       dv.open("scenarios/DT31", device="auto")
       .with_radar("TI_AWR2243_DEEPSENSE_S31", enable_noise=True)
       .with_comm("DEEPSENSE_60GHZ_16X4", rotation=(0.0, 0.0, -48.0))
       .with_codebook(dv.DFTCodebook(num_antennas=16, num_beams=64))
       .with_dsp(n_angle_fft=64, mti=True)
   )
   ds.save_config()  # Writes scenarios/DT31/param/config.yaml

One-Line Sharded Export & PyTorch Training
------------------------------------------

.. code-block:: python

   # Synthesize radar/comm once per scene into resumable HDF5/NPZ shards:
   ds.export("exports/dt31_isac", modalities=["range_angle", "best_beam"], shard_size=500)

   # Re-open with identical API — zero re-synthesis during ML training:
   ds_fast = dv.open("exports/dt31_isac")
   train, val, test = ds_fast.split((0.7, 0.15, 0.15), strategy="temporal", gap=10)

   seq = train.window(history=5, horizon=1, inputs=["range_angle"], targets=["best_beam"])
   loader = seq.dataloader(batch_size=32, shuffle=True, num_workers=2)

Parameter Sweeps Without Reloading ``.mat`` Files
-------------------------------------------------

.. code-block:: python

   sub = ds[0:200].cache_paths()
   for rot, view in sub.sweep("radar.rotation", [(0, 0, -45), (0, 0, -57.2)]):
       ra_maps = view.range_angle.compute(max_mem_gb=4.0)

Command-Line Interface
----------------------

.. code-block:: bash

   deepverse info scenarios/DT31
   deepverse init scenarios/DT31 --preset TI_AWR2243_DEEPSENSE_S31
   deepverse pack scenarios/DT31 packed/DT31 --shard-size 500
   deepverse export scenarios/DT31 exports/dt31 -m range_angle best_beam --radar TI_AWR2243_DEEPSENSE_S31
