Hardware Presets & Configuration
================================

Built-In Radar Hardware Presets
-------------------------------

Instantiate any radar preset via ``dv.get_radar_preset(name, **overrides)`` or pass its
name directly into ``dv.open(src, radar="...")`` / ``ds.with_radar("...")``.

.. list-table:: Built-in 77 GHz FMCW Radar Presets
   :header-rows: 1
   :widths: 22 14 14 14 16 20

   * - Canonical Name
     - Tx × Rx Mode
     - Slope / Fs
     - Samples × Chirps
     - ``t_period`` / ``adc_start``
     - RF Impairments & Yaw
   * - ``TI_AWR2243_SIMO``
     - 1×4 SIMO
     - 15 THz/s, 5 MHz
     - 256 × 250
     - 60 µs / 0 µs
     - 12 dBm Tx, 12 dB NF, 175 kHz HPF, yaw ``None``
   * - ``TI_AWR2243_DEEPSENSE_S31``
     - 1×4 SIMO
     - 8.014 THz/s, 6.2 MHz
     - 256 × 250
     - 46.29 µs / 0 µs
     - 12 dBm Tx, 12 dB NF, +10 dBi gain, 175 kHz HPF, yaw ``-57.2°``
   * - ``TI_AWR2243_MIMO_3x4``
     - 3×4 TDM-MIMO
     - 30 THz/s, 10 MHz
     - 256 × 128
     - 40 µs / 0 µs (eff. 120 µs)
     - 12 dBm Tx, 12 dB NF, 175 kHz HPF, yaw ``None``
   * - ``TI_AWR1843``
     - 3×4 TDM-MIMO
     - 29.982 THz/s, 10 MHz
     - 256 × 128
     - 60 µs / 6 µs (eff. 180 µs)
     - 12 dBm Tx, 15 dB NF, 175 kHz HPF, yaw ``None``

All four TI presets use physical 3-Tx / 4-Rx PCB coordinates (``positions_lambda``),
``phase_sign=-1``, ``fov=(180, 180)``, and ``cosine_q=1.5`` patch patterns.

**Case-insensitive aliases:**

- ``TI_AWR2243_SIMO``: ``ti_awr2243``, ``awr2243``, ``ti_awr2243_simo``, ``ti_awr2243_1x4``
- ``TI_AWR2243_DEEPSENSE_S31``: ``deepsense_s31``, ``dt31``, ``dt31_radar``, ``ti_awr2243_deepsense_s31``
- ``TI_AWR2243_MIMO_3x4``: ``ti_awr2243_mimo``, ``ti_awr2243_mimo_3x4``, ``ti_awr2243_3x4``
- ``TI_AWR1843``: ``ti_awr1843``, ``awr1843``

Built-In Communication Hardware Presets
---------------------------------------

.. list-table:: Built-in Communication Presets
   :header-rows: 1
   :widths: 24 18 18 20 20

   * - Canonical Name
     - Carrier & OFDM
     - BS Array
     - Elevation Combining
     - Aliases
   * - ``DEEPSENSE_60GHZ_16X4``
     - 60 GHz, 50 MHz, 512 subcarriers
     - ``(16, 4)``, ``cosine_q=1.5``, ``phase_sign=+1``
     - ``[0.5, 0.5, 0.5, 0.5]`` → 16 ports
     - ``deepsense_60ghz``, ``60ghz_16x4``, ``dt31_comm``

Customizing Presets
-------------------

Both ``get_radar_preset`` and ``get_comm_preset`` support convenience overrides
(``rotation``, ``enable_noise``, ``phase_sign``, ``carrier_freq``) as well as deep-merged
sub-config dicts (``fmcw``, ``ofdm``, ``impairments``, ``tx_antenna``, ``rx_antenna``,
``bs_antenna``, ``ue_antenna``):

.. code-block:: python

   import deepverse as dv

   radar_cfg = dv.get_radar_preset(
       "TI_AWR2243_MIMO_3x4",
       rotation=(0.0, 0.0, -57.2),
       enable_noise=True,
       fmcw={"n_chirps": 64},
       impairments={"seed": 42},
   )
   comm_cfg = dv.get_comm_preset(
       "DEEPSENSE_60GHZ_16X4",
       rotation=(0.0, 0.0, -48.0),
       ofdm={"selected_subcarriers": [0]},
   )

Configuration Schema & Strict Validation
----------------------------------------

DeepVerse 1.0 uses strict Pydantic v2 models (``ConfigDict(extra="forbid")``):

- **``DeepVerseConfig``**: ``dataset_folder``, ``scenario``, ``basestations``, ``scenes`` (``None`` = auto-discover all), ``comm``, ``radar``, ``sensors``
- **``CommConfig``**: ``enable``, ``carrier_freq``, ``num_paths``, ``enable_doppler``, ``generate_ofdm_channels``, ``bs_antenna``, ``ue_antenna``, ``ofdm`` (``OFDMConfig``), ``impairments``
- **``RadarConfig``**: ``enable``, ``carrier_freq``, ``num_paths``, ``min_path_power_db_rel``, ``tx_antenna``, ``rx_antenna``, ``fmcw`` (``FMCWConfig``), ``impairments``
- **``AntennaConfig``**: ``shape``, ``spacing``, ``positions_lambda``, ``rotation``, ``fov``, ``phase_sign``, ``radiation_pattern``, ``cosine_q``, ``elevation_combining_weights``
- **``RFImpairmentsConfig``**: ``enable_noise``, ``noise_figure_db``, ``tx_power_dbm`` (default ``30.0`` dBm = 1 W), ``antenna_gain_dbi``, ``temperature_k``, ``if_bandwidth_hz``, ``target_snr_db``, ``sigma_iq``, ``if_hpf_cutoff_hz``, ``if_hpf_order``, ``adc_bits``, ``lo_phase_noise_std_rad``, ``seed``
- **``SensorConfig``**: ``camera``, ``camera_ids``, ``lidar``, ``lidar_ids``, ``position``

Loading ``.yaml`` / ``.yml`` / ``.json`` configs enforces strict key validation by default
(catching typos like ``carrier_frequency`` immediately with ``ValidationError``). Legacy
``.m`` files automatically normalize 0.x keys (e.g., ``OFDM.bandwidth`` GHz → ``bandwidth_hz``,
``FoV`` → ``fov``, ``Fs`` → ``fs``, ``T_period`` → ``t_period``) and warn on obsolete keys.
Pass ``strict=False`` to ``dv.load_config(...)`` if loading a raw legacy dict.
