Command-Line Interface (CLI)
============================

Installing DeepVerse registers the ``deepverse`` console script (also runnable via
``python -m deepverse.cli``).

.. code-block:: bash

   deepverse --version

``deepverse info``
------------------

Inspect any raw scenario folder, config file (``.yaml``, ``.yml``, ``.json``, ``.m``),
packed CSR path store, or pre-exported shard dataset:

.. code-block:: bash

   deepverse info scenarios/DT31
   deepverse info configs/dt31_deepsense_s31.yaml
   deepverse info packed/DT31
   deepverse info exports/dt31_isac

``deepverse init``
------------------

Generate a validated ``param/config.yaml`` (or custom YAML/JSON path) from discovered
scenario metadata and optional radar preset/rotation settings. Automatically invalidates
any stale ``param/catalog.json`` cache in ``<scenario>/param/``.

.. code-block:: bash

   deepverse init scenarios/DT31 --preset TI_AWR2243_DEEPSENSE_S31
   deepverse init scenarios/DT31 --preset TI_AWR2243_SIMO --rotation 0 0 -57.2 --no-noise
   deepverse init scenarios/DT31 -i   # Interactive prompt mode
   deepverse init scenarios/DT31 -o custom_config.json

Flags:

- ``--preset NAME`` — radar hardware preset (``TI_AWR2243_SIMO``, ``TI_AWR2243_DEEPSENSE_S31``, ``TI_AWR2243_MIMO_3x4``, ``TI_AWR1843``)
- ``--rotation GAMMA BETA ALPHA`` — radar Tx/Rx Euler angles in degrees
- ``--no-noise`` — disable thermal AWGN noise
- ``-o, --output PATH`` — custom output ``.yaml``/``.json`` path
- ``-i, --interactive`` — interactive configuration wizard

``deepverse pack``
------------------

Convert a folder of per-scene ``wireless/scene_*/BS*.mat`` files into compressed,
resumable CSR shards (``.h5`` when ``h5py`` is installed, or pure-NumPy ``.npz``):

.. code-block:: bash

   deepverse pack scenarios/DT31 packed/DT31 --shard-size 500 --format auto --workers 4

Flags: ``--shard-size INT`` (default ``500``), ``--format {auto,h5,npz}``,
``--workers INT`` (default ``4``), ``--overwrite``.

``deepverse export``
--------------------

Synthesize and export fixed-shape modalities into resumable shards reopenable via
``dv.open(output)``:

.. code-block:: bash

   deepverse export scenarios/DT31 exports/dt31_isac \
       -m range_angle range_doppler best_beam \
       --radar TI_AWR2243_DEEPSENSE_S31 \
       --comm DEEPSENSE_60GHZ_16X4 \
       --device auto --dtype complex64 --shard-size 500

Flags: ``-m/--modalities MOD [MOD ...]`` (required), ``--radar PRESET``, ``--comm PRESET``,
``--device {auto,cpu,cuda}``, ``--dtype {complex64,complex128}``, ``--shard-size INT``,
``--format {auto,h5,npz}``, ``--overwrite``.
