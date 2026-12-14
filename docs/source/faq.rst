Frequently Asked Questions & Troubleshooting
============================================

Why does ``pip install DeepVerse[gpu]`` install CPU-only PyTorch on Windows?
----------------------------------------------------------------------------

PyPI hosts CPU-only PyTorch wheels on Windows. For NVIDIA CUDA GPU acceleration, install
PyTorch from the official CUDA index *first*, then install DeepVerse:

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cu121
   pip install "DeepVerse[io,vis]"

Why does ``ds.camera[0]`` raise an ``ImportError``?
---------------------------------------------------

Core ``DeepVerse`` keeps image/plotting libraries optional. Install Pillow (or the full
visualization extra): ``pip install pillow`` or ``pip install "DeepVerse[vis]"``.

Why do I see a ``UserWarning`` about 77 GHz vs 60 GHz carrier frequency?
------------------------------------------------------------------------

Ray-traced scenarios such as ``DT31`` store ``wireless/params.mat`` at 60 GHz, while
automotive FMCW radar presets run at 77 GHz. DeepVerse evaluates all geometric delays,
angles, Doppler phases, and wavelengths exactly at 77 GHz while keeping ray-traced path
powers from 60 GHz, and emits a one-time warning to make this transparent.

Why does ``ds.with_cache(cache_dir)`` warn and skip caching?
------------------------------------------------------------

If ``impairments.enable_noise=True`` (or ``lo_phase_noise_std_rad > 0``) and
``impairments.seed=None``, each read draws fresh unseeded random noise and cannot be
deterministically cached. Set ``impairments.seed = 42`` to enable SHA-256 disk caching.

Why does ``ds.best_beam[i]`` only return beams ``0..15`` instead of ``0..63``?
------------------------------------------------------------------------------

Without an explicit codebook, ``Dataset`` builds a default unitary ``DFTCodebook`` with
``num_beams = tx_antenna.num_ports`` (16 for ``DEEPSENSE_60GHZ_16X4``). Pass
``codebook=dv.DFTCodebook(16, 64)`` or ``MeasuredPatternCodebook.from_mat_dir(...)`` to
``dv.open(..., codebook=cb)``.

Why does ``ds.export()`` reject ``lidar``, ``mobility``, or ``paths``?
----------------------------------------------------------------------

Those modalities have variable (ragged) lengths per scene and cannot be stored in fixed-shape
tensor arrays. Use ``deepverse pack`` for compressed CSR storage of raw ``paths``, and load
``lidar``/``mobility`` lazily from the scenario folder.

Why did ``ds.save_config()`` not save my ``.with_codebook()`` or ``.with_dsp()`` settings?
------------------------------------------------------------------------------------------

``save_config()`` persists the validated ``DeepVerseConfig`` (radar/comm/antenna/RF/sensor
physics). Runtime post-processing helpers (``codebook`` and ``dsp_options``) are passed in
Python code (and ``dsp_options`` are also persisted inside ``ds.export()`` manifests).

Why does ``ds.with_radar(...)`` raise ``RuntimeError`` on an exported dataset?
------------------------------------------------------------------------------

Exported shard directories store pre-computed tensors without raw ray-tracing paths. To
change radar/comm physics parameters, open the original scenario or packed path store and
re-export.

How do I use ``DataLoader(num_workers > 0)`` safely on Windows / Linux?
-----------------------------------------------------------------------

1. On Windows, always guard your script with ``if __name__ == "__main__":``.
2. For best throughput, export your training modalities once via ``ds.export(...)`` and
   open the exported shard directory. If you pass ``num_workers > 0`` on a live CUDA
   ``Dataset``, DeepVerse automatically switches worker synthesis to CPU to avoid Linux
   CUDA fork crashes and Windows multi-context VRAM overhead.
