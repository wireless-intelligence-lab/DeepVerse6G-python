# DeepVerse 6G (`1.0 Beta`)

Multi-modal digital twin dataset & high-fidelity wireless/radar physics simulation framework for 6G sensing and communication research.

**Main Dataset Website:** [https://deepverse6g.net/](https://deepverse6g.net/)

> **Versioning note:** DeepVerse `1.0.0b0` (branch `v1`) is a ground-up physics, performance, and API revision validated against real DeepSense 6G hardware measurements. The legacy `0.0.4a` alpha release remains permanently preserved at git tag [`v0.0.4a`](https://github.com/wireless-intelligence-lab/DeepVerse6G-python/releases/tag/v0.0.4a) and on branch `main`.

---

## Highlights in `1.0 Beta`

- **Hardware-Validated Physics:** Exact wavelength ($\lambda = c / f_0$), FMCW chirp repetition interval (`t_period` with idle/flyback break), consistent pre-steering delay filtering, independent radar carrier frequency (`77 GHz` on `60 GHz` ray-tracing geometry), explicit 3D `positions_lambda` + `phase_sign`, 5 element radiation patterns, hardware elevation combining (e.g., 16×4 UPA → 16 ports), and physical raw-IQ thermal AWGN / IF high-pass filter / LO phase noise.
- **100×–900× Faster Synthesis:** One-time `os.scandir` catalog (zero per-scene `glob`/`pandas`), chunked NumPy CPU + multi-threaded PyTorch CPU + NVIDIA CUDA GPU synthesis (~4–12 ms/scene for 4×256×250 FMCW radar on RTX 2080 SUPER, <190 MB VRAM).
- **Built-In Radar DSP & Phase-Invariant Codebooks:** `range_angle_map`, `range_doppler_map`, Hann/Blackman windowing, MTI clutter suppression, 2D CA-CFAR, `DFTCodebook`, `MeasuredPatternCodebook`, and datasheet-accurate TI AWR2243 / AWR1843 presets.
- **Zero-Boilerplate Lazy `Dataset`:** Instant `dv.open()` (works even with *no config file yet*), zero `tx`/`rx` clutter in single-BS/UE scenarios, zero-reload parameter sweeps (`cache_paths().sweep()`), one-line resumable sharded `.h5`/`.npz` exports, leak-free temporal splits, gap-aware sequence windows, and native PyTorch `DataLoader` support.

---

## Installation

Requires **Python 3.10+**.

### 1. Standard Lightweight Install (NumPy / SciPy / Pydantic)
Works everywhere with zero heavy dependencies:
```bash
pip install DeepVerse
```

### 2. Recommended: NVIDIA CUDA GPU Install (up to 900× faster radar synthesis)
> On Windows and Linux, install CUDA-enabled PyTorch first (plain `pip install torch` on Windows installs CPU-only PyTorch), then install DeepVerse with HDF5 shard & visualization support:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "DeepVerse[io,vis]"
```

### 3. Fast Multi-Threaded CPU Install (5× faster FMCW radar without a GPU)
```bash
pip install "DeepVerse[gpu,io,vis]"
```
> Pass `device="cpu", backend="torch"` to use multi-threaded PyTorch CPU synthesis (by default `device="cpu", backend="auto"` uses lightweight NumPy CPU without importing PyTorch). Use `DeepVerse[vis]` for RGB camera loading (`pillow`), `matplotlib` plots, and optional `open3d` fallback.

### 4. Developer / Editable Install from Source
```bash
git clone https://github.com/wireless-intelligence-lab/DeepVerse6G-python.git
cd DeepVerse6G-python
pip install -e ".[io,vis,dev,docs]"
```

---

## 60-Second Quickstart

### Open Any Scenario (Works Even With No Config File)
Download and extract any scenario from [deepverse6g.net](https://deepverse6g.net/) (e.g., `scenarios/DT31/`):

```python
import deepverse as dv

# Instant lazy open (<10 ms, zero eager compute) — works on raw .mat folders,
# YAML/JSON/legacy config.m files, OR pre-exported sharded datasets:
with dv.open(
    "scenarios/DT31",
    radar="TI_AWR2243_DEEPSENSE_S31",
    comm="DEEPSENSE_60GHZ_16X4",
    codebook=dv.DFTCodebook(num_antennas=16, num_beams=64),
    device="auto",
) as ds:
    print(ds.summary())

    # Zero tx/rx boilerplate (defaults to monostatic BS 0 & UE 0):
    cube = ds.radar[100]          # (4, 1, 256, 250) complex FMCW IF cube
    ra   = ds.range_angle[100]    # (256, 64) Range-Angle power map
    rd   = ds.range_doppler[100]  # (256, 250) Range-Doppler power map
    axes = ds.radar_axes()        # {'range_m', 'velocity_mps', 'angle_deg'} auto-bound to phase_sign
    H    = ds.comm[100]           # (1, 16, 512) 60 GHz 16x4 elevation-combined OFDM channel
    beam = ds.best_beam[100]      # phase-invariant optimal beam index (0..63)
    pts  = ds.lidar[100]          # (N_pts, 3+) LiDAR point cloud (pure NumPy)
    mob  = ds.mobility[100]       # moving object states at scene 100
```

### Soft In-Code Configuration → Hard Saved `config.yaml`
```python
ds = (
    dv.open("scenarios/DT31", device="auto")
    .with_radar("TI_AWR2243_DEEPSENSE_S31", enable_noise=True)
    .with_comm("DEEPSENSE_60GHZ_16X4", rotation=(0.0, 0.0, -48.0))
    .with_codebook(dv.DFTCodebook(num_antennas=16, num_beams=64))
    .with_dsp(n_angle_fft=64, mti=True)
)

# Optionally persist this validated DeepVerseConfig to scenarios/DT31/param/config.yaml:
ds.save_config()
```

### One-Line Sharded Export & Zero-Compute Reload
```python
# Synthesize all scenes once into resumable sliceable shards (500 scenes/shard):
# Co-exported modalities share radar/comm synthesis automatically (computed once per scene):
ds.export("exports/dt31_awr2243", modalities=["range_angle", "best_beam"], shard_size=500)
# Or export a single modality:
ds.radar.export("exports/dt31_radar_iq", shard_size=500)

# Re-open with the exact same API — zero re-synthesis during ML training:
ds_fast = dv.open("exports/dt31_awr2243")
```

### Rapid Antenna / Parameter Sweeps (Zero `.mat` Reloads)
```python
sub = ds[0:200].cache_paths()  # Pin raw global-frame Paths in RAM once
for rot, view in sub.sweep("radar.rotation", [(0, 0, -45), (0, 0, -90)]):
    ra_maps = view.range_angle.compute(max_mem_gb=4.0)
```

### Leak-Free Splits, Sequence Windowing & PyTorch `DataLoader`
```python
# Contiguous temporal split with 10-frame buffer gap (or strategy="episode" on scene gaps):
train, val, test = ds_fast.split((0.7, 0.15, 0.15), strategy="temporal", gap=10)

# Gap-aware sequence windows (past 5 Range-Angle maps -> next-frame best beam):
seq = train.window(history=5, horizon=1, inputs=["range_angle"], targets=["best_beam"])
loader = seq.dataloader(batch_size=32, shuffle=True, num_workers=2)

for batch in loader:
    x_ra, y_beam = batch["range_angle"], batch["best_beam"]  # (32, 5, 256, 64), (32,)
```

### Multi-BS / Multi-UE Scenarios
```python
ds_bs2 = ds.select(bs=1, ue=3)                # Bind BS 1 -> UE 3 once (0-based)
ds_bis = ds.select(radar_link=(0, 1))         # Bistatic radar: BS 0 Tx -> BS 1 Rx
```

### Hardware-Calibrated Digital Twin Config (`DT31` ↔ DeepSense 6G Scenario 31)
A ready-to-use, hardware-validated YAML config is included in [`configs/dt31_deepsense_s31.yaml`](configs/dt31_deepsense_s31.yaml) (combining the 60 GHz Sivers 16×4 → 16-port array at yaw `-48.0°` and `TI_AWR2243_DEEPSENSE_S31` 77 GHz FMCW radar at yaw `-57.2°`). Drop it into `DT31/param/config.yaml`, or open it directly with `dv.open("configs/dt31_deepsense_s31.yaml")` when `dataset_folder` matches your local `scenarios/` path.

### Interactive Notebooks & Documentation
- **Tutorials ([`tutorial/`](tutorial/)):**
  - [`deepverse_physics_sandbox.ipynb`](tutorial/deepverse_physics_sandbox.ipynb) — **Zero-download interactive sandbox** (runs out-of-the-box in seconds: 77 GHz FMCW radar, 2D CA-CFAR, RF noise/IF-HPF/ADC ablation, 3×4 TDM-MIMO Doppler compensation, 5 radiation patterns, and 60 GHz 16×4 UPA beamforming).
  - [`deepverse_tutorial.ipynb`](tutorial/deepverse_tutorial.ipynb) — Full multi-modal quickstart (RGB camera, LiDAR BEV, mobility, radar/comm, sweeps, sharded exports, and PyTorch `DataLoader`).
  - [`deepverse_isac_demo.ipynb`](tutorial/deepverse_isac_demo.ipynb) — Integrated Sensing & Communication (ISAC): MTI, multi-look 2D CA-CFAR, 8-element TDM-MIMO virtual ULA vs 4-element SIMO, and 60 GHz beamforming.
  - [`deepverse_dt_beam_pred_demo.ipynb`](tutorial/deepverse_dt_beam_pred_demo.ipynb) — DT31 ↔ DeepSense Scenario 31 digital twin calibration + end-to-end PyTorch Radar-to-Beam Predictor (Top-1/Top-3/Top-5 & MABE).
- **Sphinx Documentation ([`docs/source/`](docs/source/)):** Quickstart, Hardware Presets & Config, Physics & Radar DSP, ML Workflows, Digital Twin Calibration Guide, CLI Reference, `0.0.4a → 1.0` Migration Guide, FAQ, and full API Reference.

---

## Command-Line Interface (`deepverse`)

```bash
# Inspect any scenario folder, config file, packed store, or exported dataset:
deepverse info scenarios/DT31

# Generate a validated param/config.yaml (add -i for guided interactive setup):
deepverse init scenarios/DT31 --preset TI_AWR2243_DEEPSENSE_S31

# Optional: pack raw per-scene .mat files into compact sliceable CSR shards (~2x smaller):
deepverse pack scenarios/DT31 packed/DT31 --shard-size 500

# One-command GPU/CPU synthesis & resumable sharded export:
deepverse export scenarios/DT31 exports/dt31_isac -m range_angle best_beam \
    --radar TI_AWR2243_DEEPSENSE_S31 --comm DEEPSENSE_60GHZ_16X4
```

---

## Example Scenarios

Explore and download scenarios from [https://deepverse6g.net/](https://deepverse6g.net/):
- **Outdoor 1 (O1):** https://deepverse6g.net/scenario/O1
- **Indoor 1 (I1):** https://deepverse6g.net/scenario/I1
- **Carla Town 1:** https://deepverse6g.net/scenario/Carla-Town1
- **Carla Town 5:** https://deepverse6g.net/scenario/Carla-Town5
- **Digital Twin 1 (DT1):** https://deepverse6g.net/scenario/DT1 ↔ [DeepSense Scenario 1](https://www.deepsense6g.net/scenarios/scenario-1/)
- **Digital Twin 31 (DT31):** https://deepverse6g.net/scenario/DT31 ↔ [DeepSense Scenario 31](https://www.deepsense6g.net/scenarios/scenario-31/)

---

## License & Citation

This repository is licensed under [`Attribution-NonCommercial-ShareAlike 4.0 International`](https://creativecommons.org/licenses/by-nc-sa/4.0/) (see [LICENSE.md](LICENSE.md)).

If you use the DeepVerse 6G dataset or framework in your research, please cite:

1. **DeepVerse 6G Paper:**
   U. Demirhan, A. Taha, S. Jiang, and A. Alkhateeb, "DeepVerse 6G: A Dataset Generation Framework for Multi-Modal Sensing and Communication Digital Twins," *preprint*, Feb. 2025.
   ```bibtex
   @article{DeepVerse,
     author  = {Demirhan, U. and Taha, A. and Jiang, S. and Alkhateeb, A.},
     title   = {{DeepVerse 6G}: A Dataset Generation Framework for Multi-Modal Sensing and Communication Digital Twins},
     journal = {preprint},
     year    = {2025},
     month   = {Feb}
   }
   ```

2. **Ray-Tracing Software:**
   Remcom, Wireless InSite: https://www.remcom.com/wireless-insite
   ```bibtex
   @article{Remcom,
     author = {Remcom},
     title  = {{Wireless InSite}},
     note   = {\url{https://www.remcom.com/wireless-insite}}
   }
   ```
