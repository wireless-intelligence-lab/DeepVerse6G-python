Migration Guide (0.0.4a → 1.0 Beta)
===================================

DeepVerse **1.0 Beta** is a ground-up revision focused on physics correctness, GPU
scalability, and researcher ergonomics. Legacy ``0.0.4a`` remains archived on branch
``main`` / tag ``v0.0.4a``. Existing v1 scenario folders (``wireless/scene_*``,
``param/scenario.yaml``, ``config.m``) load out of the box without re-running ray tracing.

Before / After API Quick Reference
----------------------------------

.. list-table:: Legacy 0.0.4a vs DeepVerse 1.0 Beta
   :header-rows: 1
   :widths: 45 55

   * - DeepVerse 0.0.4a (Alpha)
     - DeepVerse 1.0 Beta
   * - ``pm = ParameterManager("config.m"); ds = Dataset(pm.params)``
     - ``ds = dv.open("scenarios/DT31", device="auto")``
   * - Eager multi-hour CPU generation holding 14+ GB in RAM
     - Instant lazy indexing (``ds.radar[100]``) & GPU synthesis (~4–12 ms/scene)
   * - ``ds.comm_dataset.data[scene][bs][ue].coeffs``
     - ``ds.comm[scene]`` (or ``ds.select(bs=..., ue=...).comm[scene]``)
   * - ``ds.radar_dataset.data[scene][tx][rx].coeffs``
     - ``ds.radar[scene]`` (or ``ds.select(radar_link=(tx, rx)).radar[scene]``)
   * - ``(F @ h).argmax()`` *(buggy complex real-part argmax!)*
     - ``ds.best_beam[scene]`` / ``codebook.best_beam(h)`` *(phase-invariant power)*
   * - Manual ``config.m`` editing only
     - Strict YAML/JSON + soft overrides ``ds.with_radar(...).save_config()``

Automatic Legacy ``config.m`` Translations
------------------------------------------

When opening a scenario with an existing ``config.m`` (or calling ``dv.load_config("config.m")``),
DeepVerse 1.0 automatically translates:

- ``comm.OFDM.bandwidth`` (GHz in 0.x) → ``comm.ofdm.bandwidth_hz`` (Hz in 1.0)
- ``comm.enable_Doppler`` → ``comm.enable_doppler``
- ``comm.generate_OFDM_channels`` → ``comm.generate_ofdm_channels``
- ``comm.activate_RX_filter`` / ``comm.OFDM.RX_filter`` → ``comm.ofdm.rx_filter``
- ``radar.FMCW.Fs`` / ``radar.FMCW.T_period`` → ``radar.fmcw.fs`` / ``radar.fmcw.t_period``
- ``*.FoV`` → ``*.fov``; empty MATLAB ``[]`` → ``None``
- Flat ``camera``, ``camera_id``, ``lidar``, ``lidar_id``, ``position`` → ``sensors.*``

Physics Fixes That Intentionally Change Numerical Outputs
---------------------------------------------------------

1. **Wavelength bug fixed:** ``lambda = c / f_0`` (was inverted ``f_0 / c`` in 0.x).
2. **Slow-time chirp interval fixed:** uses ``t_period`` (ramp + idle) instead of ``t_chirp``.
3. **Delay cutoff unified:** ``tau < adc_start_time + t_chirp`` applied before steering vectors.
4. **Independent radar carrier frequency:** supports 77 GHz radar on 60 GHz ray-tracing paths.
5. **Hardware-aligned azimuth & patterns:** explicit ``phase_sign=-1``, 3D ``positions_lambda``,
   5 element radiation patterns, and 16×4 vertical elevation combining.
6. **Physical RF receiver chain:** raw-IQ thermal AWGN, Butterworth IF HPF, LO phase noise,
   and ADC quantization.
