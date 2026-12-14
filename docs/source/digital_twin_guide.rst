Digital Twin Calibration Guide (DT31 ↔ DeepSense 6G Scenario 31)
================================================================

DeepVerse ships a hardware-calibrated configuration file —
``configs/dt31_deepsense_s31.yaml`` — together with the calibrated radar preset
``TI_AWR2243_DEEPSENSE_S31`` and the generic Sivers 60 GHz comm preset
``DEEPSENSE_60GHZ_16X4``, validated directly against all **7,012 scenes** of real
**DeepSense 6G Scenario 31** hardware measurements.

.. note::
   ``TI_AWR2243_DEEPSENSE_S31`` includes DT31's calibrated radar yaw (``-57.2°``) and
   ``antenna_gain_dbi=10.0``. By contrast, ``DEEPSENSE_60GHZ_16X4`` is a generic hardware
   preset (``rotation=None``, ``num_paths=25``, ``enable_doppler=True``, all 512 subcarriers);
   ``configs/dt31_deepsense_s31.yaml`` adds DT31's calibrated comm yaw (``-48.0°``),
   ``num_paths=500``, ``enable_doppler=False``, and single-subcarrier narrowband evaluation
   (``selected_subcarriers=[0]`` → shape ``(1, 16, 1)``).

Quick Usage
-----------

Copy ``configs/dt31_deepsense_s31.yaml`` into ``<DT31_folder>/param/config.yaml`` (or open
it directly after updating ``dataset_folder`` relative to your working directory):

.. code-block:: python

   import numpy as np
   import deepverse as dv

   # Load chamber-measured 64-beam patterns (maps 0..180 deg chamber sweep to [-90, +90] LCS)
   cb = dv.MeasuredPatternCodebook.from_mat_dir(
       "deepsense/codebook/codebook_beams",
       num_antennas=16,
       pattern_key="beam_pattern",
       angles_deg=np.linspace(-90.0, 90.0, 211),
       chamber_offset_deg=4.0,
   )
   cb.patterns[:, 0] = cb.patterns[:, 1]  # Fix unstable first chamber sample

   with dv.open("scenarios/DT31", codebook=cb, device="auto") as ds:
       ra   = ds.range_angle[100]  # 77 GHz TI AWR2243 Range-Angle map
       beam = ds.best_beam[100]    # 60 GHz Sivers 64-beam index

Sivers 60 GHz Array (64 Physical Elements → 16 Horizontal Ports)
----------------------------------------------------------------

The Sivers 60 GHz phased array physically contains **64 patch elements** arranged in
**16 horizontal columns × 4 vertical rows**. Each vertical column of 4 elements is
hard-wired in-phase on the PCB (narrowing elevation beamwidth without electronic elevation
steering), leaving **16 independently steerable horizontal RF ports**.

In DeepVerse 1.0, this is modeled directly via:

- ``shape: [16, 4]`` (64 physical elements)
- ``elevation_combining_weights: [0.5, 0.5, 0.5, 0.5]`` (unit-norm 4-to-1 vertical combiner)
- Output channel shape ``(1, 16, K)`` — directly compatible with 16-antenna 64-beam codebooks.

Synthesizing 77 GHz FMCW Radar from 60 GHz Ray-Tracing Paths
------------------------------------------------------------

Wireless InSite traces geometric propagation paths at 60 GHz, outputting per-path
:math:`(\tau_0, \text{DoD}, \text{DoA}, v_d, a_d, P_{\text{rx}}, \psi_0)`. When
``radar.carrier_freq = 77e9`` is configured:

1. **Exact at 77 GHz:** Time of arrival :math:`\tau_0 = 2R/c`, arrival/departure angles,
   kinematic path-length velocities :math:`v_d`, wavelength :math:`\lambda = c / 77\text{ GHz}`,
   Doppler phase :math:`2\pi f_0 \tau(t)`, beat frequency :math:`S \tau_0`, and 77 GHz
   array steering vectors (defined in :math:`\lambda`).
2. **Approximated (triggers a one-time ``UserWarning``):** Path power :math:`P_{\text{rx}}`
   and reflection phase remain from the 60 GHz ray trace (a nearly constant global scaling
   offset between 60 and 77 GHz with closely matching metal/asphalt reflections).

Verified Phase 5 Sim-to-Real Benchmarks (7,012 Scenes, RTX 2080 SUPER)
----------------------------------------------------------------------

- **60 GHz Comm (Sivers 16×4, yaw ``-48.0°``, ``MeasuredPatternCodebook(chamber_offset_deg=4.0)``):**
  Beam correlation :math:`r = 0.94`, **30.1% Top-1**, **71.1% Top-3**, **86.6% Top-5**,
  **MABE = 1.90 beams** (all 7,012 scenes in **16.3 s** on CPU).
- **77 GHz Radar (TI AWR2243 1×4 SIMO, yaw ``-57.2°``, ``phase_sign=-1``, ``t_period=46.29 us``):**
  Range :math:`r = 0.993`, Doppler :math:`r = 0.986` (exact **1.000** velocity slope),
  Azimuth coherence :math:`|R| = 0.962` (0-bin bias), RA/RD SNR = **24.4 / 19.2 dB**
  (real TI AWR2243: **20.7 / 22.0 dB**), at **4.2–11.8 ms/scene** (~29–83 s for all 7,012
  scenes, **< 190 MB VRAM**).
