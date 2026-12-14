API Reference
=============

Top-level convenience imports (``import deepverse as dv``):

- ``dv.open`` / ``dv.open_dataset`` — open any raw scenario, config file, packed store, or exported shard directory
- ``dv.__version__`` — package version string (``"1.0.0b0"``)
- Physics & waveforms: ``dv.Paths``, ``dv.Antenna``, ``dv.FMCWWaveform``, ``dv.RadarChannel``, ``dv.OFDMChannel``
- Presets & DSP: ``dv.get_radar_preset``, ``dv.list_radar_presets``, ``dv.get_comm_preset``, ``dv.list_comm_presets``, ``dv.range_angle_map``, ``dv.range_doppler_map``, ``dv.mti_filter``, ``dv.ca_cfar_2d``, ``dv.tdm_doppler_compensate``, ``dv.range_axis_m``, ``dv.velocity_axis_mps``, ``dv.angle_axis_deg``
- Codebooks & storage: ``dv.Codebook``, ``dv.DFTCodebook``, ``dv.MeasuredPatternCodebook``, ``dv.ScenarioCatalog``, ``dv.MatPathReader``, ``dv.ShardedPathStore``, ``dv.pack_scenario``, ``dv.open_path_store``
- Configuration: ``dv.DeepVerseConfig``, ``dv.RadarConfig``, ``dv.CommConfig``, ``dv.AntennaConfig``, ``dv.FMCWConfig``, ``dv.OFDMConfig``, ``dv.RFImpairmentsConfig``, ``dv.SensorConfig``, ``dv.load_config``, ``dv.save_config``

.. toctree::
   :maxdepth: 2

   deepverse.datasets
   deepverse.config
   deepverse.physics
   deepverse.radar
   deepverse.comm
   deepverse.io
   deepverse.sensors
   deepverse.cli
