# FiduForge  v0.3

**Synthetic Fiducial Marker Generation, PSF Calibration & ML-based Particle Tracking Velocimetry for Confocal Microscopy**

FiduForge is a three-part software suite for traction force microscopy (TFM) researchers using Nikon Ti-2 Eclipse inverted point-scanning fluorescence confocal microscopes with AX and NSPARC detectors.

---

## Changelog

### v0.3 — Training Robustness & Precision Enhancements

**New training features (all 5 audit recommendations implemented):**

1. **Validation split** — A held-out synthetic validation batch is evaluated (without gradients) at the end of every epoch. Both `loss` and `val_loss` are logged in the training history, enabling early detection of over-fitting. Controlled via the `val_batches` parameter (default: 2).

2. **LR warmup** — Linear learning-rate warmup over the first `warmup_epochs` (default: 5) from near-zero to the target LR, followed by cosine annealing for the remaining epochs. This stabilises early gradient updates when model weights are randomly initialised and prevents the large initial loss from causing destructive parameter updates.

3. **Data augmentation** — Random 3D flips (per-axis, independent), 90° XY rotations, and multiplicative intensity jitter are applied on-the-fly to every training batch. Offset targets are transformed consistently (flips negate the corresponding offset component, rotations swap and negate as needed). Controlled via `augment`, `intensity_jitter`, `flip_prob`, and `rot90_prob` parameters.

4. **BatchNorm momentum reduction** — All `BatchNorm3d` layers now use `momentum=0.01` (previously PyTorch default of 0.1). This produces more stable running statistics when training with small batch sizes (4–8 samples), which is typical for 3D volumetric data that is memory-constrained.

5. **Optional Z-axis upsampling** — The `UpsamplingModule` can now upsample the axial dimension via a learned transposed convolution (`upsample_z=True`, `z_factor=2`). For confocal data where the Z-step is typically 2–3× the lateral pixel size, this finer axial output grid improves localization precision in the depth direction.

**Bug fixes (15 issues from v0.2 audit, all resolved):**

- **Critical**: Double-sigmoid removed from loss computation (model now returns raw logits; sigmoid applied only at inference)
- **Critical**: Context aggregation module now uses true DenseNet-style connectivity (each block receives all prior features)
- **Critical**: Offset regression targets are now position-aware (each voxel's offset points from that voxel toward the bead center)
- Calibration pipeline (`_measured_calibration`) fully wired into `SyntheticVolumeGenerator.generate()`
- Jaccard index edge cases return correct precision/recall for empty predictions vs empty ground truth
- PixelShuffle3D verified correct (no fix needed)
- Training target interpolation uses trilinear (detection) + nearest (offsets) instead of nearest-only
- Physics layer vectorised (all beads computed simultaneously via broadcasting, no Python loop)
- Dropout3d (10%) added to refinement module per DeepSTORM3D/Kratz et al. recommendations
- Richardson-Lucy deconvolution flips all 3 PSF axes (was only flipping 2)
- OME-TIFF extension detection order fixed (`.ome.tif` checked before generic `.tif`)
- Greedy tracking uses O(1) endpoint lookup instead of O(N²) track scanning
- Classical detection threshold slider maps [0,1] → [90,100] percentile (was [0,100])
- Greedy assignment returns consistent integer dtype
- `_on_evaluate` shape extraction uses `[-3:]` for robustness

---

## Overview

### Part 1: Synthetic Fiducial Marker Volumetric Image Dataset Generation

An interactive pipeline to create synthetic 3D volumetric datasets of fiducial markers (~0.2 µm fluorescent beads) that accurately replicate the physics of inverted point-scanning fluorescence confocal microscopy. Calibration data produced by Part 3 can be loaded to auto-fill all parameters so the synthetic data matches your real optical system exactly.

**Physics modeled:**
- Born & Wolf scalar diffraction PSF for excitation and emission
- Confocal effective PSF: PSF_ex · (PSF_em ⊗ PH), where PH is the pinhole function
- NSPARC / ISM pixel reassignment with 5×5 SPPC array (~1.3× resolution gain)
- Depth-dependent spherical aberration through refractive index mismatch (glass → gel → medium)
- Beer-Lambert light scattering/attenuation through polyacrylamide gel
- Poisson photon shot noise + Gaussian read noise
- Galvano vs resonance scanner noise models
- 12/16-bit quantization
- **Empirically measured PSF σ from real bead stacks** (when Part 3 calibration is loaded)

**GUI Features:**
- PyDracula-themed PySide6 interface
- Microscope Setup tab (objective, NA, wavelengths, pinhole, detector mode)
- Imaging Setup tab (pixel count, pixel size, Z-step, scan mode, dwell time, noise)
- TFM Gel Setup tab (thickness, bead diameter, concentration, clustering, scattering, bead cap)
- Post-Analysis tab (denoising, normalization, background subtraction, deconvolution, thresholding)
- Orthogonal volume viewer: XY (main) + XZ/YZ side views
- Mouse wheel Z-slice navigation, Shift+wheel zoom, click-drag pan
- Named parameter list save/load (JSON) with auto-embedded filenames
- **Load Calibration JSON** button — applies all Part 3 measured parameters instantly
- Live bead-count estimate with cap warning + SNR readout
- Export as multi-page TIFF stack, TIFF series, or ND2-compatible format

### Part 2: ML-based Particle Tracking Velocimetry

A PySide6 GUI for training and running ML models for bead detection and tracking in experimental or synthetic confocal volumes.

**ML Architecture (DeepSTORM3D-inspired, Nehme et al. 2020):**
- Context aggregation module: 5 dilated conv layers (d=1,2,4,8,16) with **true DenseNet connectivity** (v0.3)
- Upsampling module: Conv3D + PixelShuffle3D (sub-voxel resolution) + **optional Z upsampling** (v0.3)
- Refinement module: detection head (logits→sigmoid at inference) + offset head (3D sub-voxel regression) + **Dropout3d 10%** (v0.3)
- Differentiable physics layer (learnable PSF parameters, **vectorised** v0.3)
- Vacancy grid output → threshold → NMS → local average post-processing
- Jaccard index evaluation with Hungarian matching
- **Validation split with val_loss tracking** (v0.3)
- **LR warmup + cosine annealing** (v0.3)
- **On-the-fly data augmentation** (3D flips, rotations, intensity jitter) (v0.3)
- **BatchNorm momentum=0.01** for small-batch stability (v0.3)

**Training Modes:**
- **User-Defined Training**: Click to mark bead centroids (green crosses in X,Y,Z)
- **User-Verified Training**: Model predicts, user corrects (left/middle/right click)
- **Simulation Training**: Synthetic volumes generated on-the-fly during training
- Model export/import for continued training across sessions

### Part 3: PSF & Bead Calibration Studio *(new in v0.2)*

An interactive calibration engine that extracts physically accurate PSF and bead parameters from real fluorescent bead TIFF stacks.  Results are saved as a JSON file that Part 1 can load to produce synthetic data matched to the real system.

---

## Installation

```bash
# Basic (core + scipy)
pip install -e .

# Full installation (GUI + I/O + ML)
pip install -e ".[full]"

# Or install components individually
pip install -e ".[gui]"     # PySide6
pip install -e ".[io]"      # tifffile, nd2, Pillow
pip install -e ".[ml]"      # PyTorch
pip install -e ".[plots]"   # matplotlib (required for Part 3)
```

### Requirements

- Python ≥ 3.9
- NumPy ≥ 1.22
- SciPy ≥ 1.8
- PySide6 ≥ 6.4 (for GUI)
- tifffile (for TIFF I/O)
- nd2 (for ND2 file reading)
- PyTorch ≥ 2.0 (for ML training)
- matplotlib ≥ 3.6 (for Part 3 plots)

---

## Usage

### Launch the GUI

```bash
# Via entry point
fiduforge

# Or as module
python -m fiduforge
```

### Programmatic API

```python
# ── Synthetic generation (Part 1) ──────────────────────────────────
from fiduforge.core.psf_engine import MicroscopeConfig, ImagingConfig, GelConfig
from fiduforge.core.volume_generator import SyntheticVolumeGenerator

micro   = MicroscopeConfig(NA=0.8, excitation_wavelength_um=0.640,
                            emission_wavelength_um=0.677, detector_mode="nsparc")
imaging = ImagingConfig(pixel_size_um=0.143548, z_step_um=0.3)
gel     = GelConfig(gel_thickness_um=20.0, bead_diameter_um=0.2,
                    bead_concentration=0.0007)

gen    = SyntheticVolumeGenerator(micro, imaging, gel)
volume, bead_field = gen.generate(peak_signal_adu=164, bead_cap=50000)

from fiduforge.utils.file_io import save_tiff_stack
save_tiff_stack(volume, "synthetic_beads.tif")


# ── ML training with v0.3 enhancements ────────────────────────────
from fiduforge.ml.ptv_model import BeadTracker

tracker = BeadTracker(upsampling_factor=2, base_filters=32,
                      upsample_z=False)  # set True for axial upsampling
tracker.train(
    epochs=50,
    learning_rate=1e-3,
    batch_size=4,
    use_simulation=True,
    # v0.3 parameters:
    warmup_epochs=5,        # linear LR warmup
    val_batches=2,          # validation split
    augment=True,           # 3D augmentation
    intensity_jitter=0.15,  # ±15% intensity variation
)

# Check training history for over-fitting
for h in tracker._training_history[-5:]:
    print(f"Epoch {h['epoch']}: loss={h['loss']:.4f}  "
          f"val_loss={h['val_loss']:.4f}  lr={h['lr']:.6f}")

tracker.save_model("ptv_model_v03.pt")


# ── Load calibration into Part 1 generator ─────────────────────────
from fiduforge.core.calibration import MeasuredPSFCalibration
calib = MeasuredPSFCalibration.load("my_calibration.json")

gen2 = SyntheticVolumeGenerator(micro, imaging, gel)
gen2._measured_calibration = calib             # inject real PSF
volume2, _ = gen2.generate(
    peak_signal_adu = calib.bead_peak_p50,
    bead_cap        = 50000,
)
```

---

## Project Structure

```
fiduforge/
├── fiduforge/
│   ├── __init__.py
│   ├── __main__.py                  # Entry point
│   ├── core/
│   │   ├── psf_engine.py            # Confocal PSF physics (Born & Wolf, NSPARC ISM)
│   │   ├── bead_engine.py           # Bead placement with clustering + estimate_bead_count()
│   │   ├── volume_generator.py      # Synthetic volume pipeline (calibration-aware)
│   │   ├── parameter_list.py        # Named config save/load
│   │   └── calibration.py           # PSF calibration: batch + incremental trainer
│   ├── gui/
│   │   ├── dracula_theme.py         # PyDracula stylesheet
│   │   ├── volume_viewer.py         # XY/XZ/YZ orthogonal viewer widget
│   │   ├── part1_window.py          # Synthetic generation GUI
│   │   ├── part2_window.py          # ML PTV training & tracking GUI
│   │   ├── calibration_window.py    # Part 3: PSF Calibration Studio
│   │   └── launcher.py              # Main launcher
│   ├── ml/
│   │   └── ptv_model.py             # DeepSTORM3D-inspired 3D network v0.3
│   └── utils/
│       └── file_io.py               # TIFF / ND2 import/export
└── README.md
```

---

## Scientific References

1. **NSPARC / ISM optics**: Ohkawa, Komoriya & Kusui – "Confocal Super-Resolution Imaging using SPPC Array Detector" (Nikon Research Report Vol.5, 2023)
2. **Ti-2 Eclipse specifications**: Nikon ECLIPSE Ti2 Inverted Research Microscope technical documentation
3. **ML-TFM**: Kratz, Möllerherm & Kierfeld – "Enhancing robustness, precision, and speed of traction force microscopy with machine learning" (Biophysical Journal 122, 2023)
4. **3D TFM with PTV**: Hazlett, Landauer et al. – "Epifluorescence-based three-dimensional traction force microscopy" (Scientific Reports 10, 2020)
5. **DeepSTORM3D**: Nehme, Freedman et al. – "DeepSTORM3D: dense 3D localization microscopy and PSF design by deep learning" (Nature Methods 17, 2020)
6. **Online variance algorithm**: Welford, B.P. – "Note on a method for calculating corrected sums of squares and products" (Technometrics 4(3), 1962)

---

## License

MIT License
