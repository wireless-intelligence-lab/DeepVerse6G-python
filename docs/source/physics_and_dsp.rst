Physics, Coordinate Conventions & Radar DSP
===========================================

Coordinate Frame & 3D Euler Rotations
-------------------------------------

DeepVerse uses a single canonical right-handed coordinate system compatible with
**3GPP TR 38.901** and **Wireless InSite**:

- **Global Cartesian axes:** right-handed :math:`(x, y, z)`.
- **Unrotated panel orientation:** lies in the :math:`y\text{-}z` plane with boresight
  along :math:`+x`, horizontal elements along :math:`+y`, and vertical elements along :math:`+z`.
- **Spherical angles (radians):**
  - Zenith :math:`\theta \in [0, \pi]` measured from :math:`+z` (horizon = :math:`\pi/2`).
  - Azimuth :math:`\phi \in [-\pi, \pi]` measured from :math:`+x` toward :math:`+y`.
  - Unit direction vector: :math:`\mathbf{u}(\theta, \phi) = [\sin\theta\cos\phi,\; \sin\theta\sin\phi,\; \cos\theta]^T`.
- **Euler orientation** ``rotation = (gamma, beta, alpha)`` in degrees:
  ``gamma`` (roll about :math:`+x`), ``beta`` (downtilt/pitch about :math:`+y`), ``alpha`` (yaw/bearing about :math:`+z`), with
  :math:`\mathbf{R}_{\text{GCS}\to\text{LCS}} = (\mathbf{R}_z(\alpha)\mathbf{R}_y(\beta)\mathbf{R}_x(\gamma))^T`.

Steering Vectors, ``phase_sign`` & Element Patterns
---------------------------------------------------

For element coordinates :math:`\mathbf{r}_n` (in wavelengths ``positions_lambda``):

.. math::

   a_n(\theta, \phi) = \exp\!\left(\text{phase\_sign} \cdot j 2\pi\, \mathbf{r}_n \cdot \mathbf{u}(\theta, \phi)\right)

- Use ``phase_sign = -1`` for TI FMCW hardware mixers (:math:`s_{\text{TX}} s_{\text{RX}}^*`)
  and ``ds.radar_axes()`` / ``angle_axis_deg(..., phase_sign=-1)`` so positive local azimuth
  aligns with the physical Angle FFT axis.
- **Supported element radiation patterns:** ``"isotropic"``, ``"halfwave-dipole"``,
  ``"cosine_q"`` (forward-hemisphere :math:`\max(0, \sin\theta\cos\phi)^{q/2}`),
  ``"3gpp_38901"`` (Table 7.3-1: 65° HPBW, 30 dB max attenuation), and ``"custom"``
  (user callable ``fn(theta, phi)``).
- **Elevation sub-array combining:** Setting ``elevation_combining_weights`` (length :math:`N_z`)
  applies Hermitian vertical combining :math:`\mathbf{w}_{\text{el}}^H \mathbf{a}_{\text{el}}`,
  collapsing an :math:`(N_y, N_z)` UPA into :math:`N_y` horizontal RF ports (e.g., Sivers 16×4 → 16 ports).

RF Receiver Impairments Pipeline
--------------------------------

``apply_rf_impairments`` and ``apply_rf_impairments_torch`` apply impairments in exact
physical receiver order:

1. **Tx power scaling** from 1 W (30 dBm) ray-tracing normalization to ``tx_power_dbm``
2. **Combined analog antenna gain offset** (``antenna_gain_dbi``)
3. **LO phase noise** (``lo_phase_noise_std_rad``: per-chirp on FMCW radar, scalar CPE on OFDM)
4. **Complex circular AWGN** :math:`\mathcal{CN}(0, \sigma^2)` (precedence: ``sigma_iq`` → ``target_snr_db`` → thermal :math:`k_B T_0 B F`)
5. **Butterworth analog IF high-pass filter** (``if_hpf_cutoff_hz``, radar fast-time only; initialized with per-chirp DC mean so constant DC cancels without passband ringing)
6. **Uniform mid-tread ADC quantization** (``adc_bits``)

When ``seed`` is set on a ``Dataset``, per-scene streams are derived via
``np.random.SeedSequence([seed, scene_id, tx_idx, rx_idx])`` for reproducible independent draws.

Radar DSP & Beamforming Codebooks
---------------------------------

- **Core FFTs:** ``range_fft``, ``doppler_fft``, ``angle_fft`` (preserving ``complex64`` inputs).
- **2D Maps:** ``range_angle_map`` (uses an exact spatial-covariance fast path when
  :math:`N_{\text{chirps}} > N_{\text{ant}}`) and ``range_doppler_map``.
- **Clutter suppression:** ``mti_filter(iq, method="mean_sub" | "two_pulse")`` and ``background_subtract``.
- **TDM-MIMO Doppler compensation:** ``tdm_doppler_compensate(rd_cube, n_tx_active=3)`` removes
  the inter-Tx slow-time Doppler phase shift :math:`-2\pi (m/N_{\text{tx}}) f_{\text{norm}}`
  before forming the virtual array Angle FFT.
- **2D CA-CFAR:** ``ca_cfar_2d(power_map, guard_cells, training_cells, pfa, n_looks)`` uses a
  disjoint 4-strip training ring (zero CUT cancellation) and exact :math:`F`-distribution
  thresholds for ``n_looks``-averaged power maps.
- **Codebooks:** ``DFTCodebook`` and ``MeasuredPatternCodebook`` always return real
  non-negative received beam powers :math:`\mathbf{p} \in \mathbb{R}_{\ge 0}^M` (strictly
  invariant to global channel phase).
