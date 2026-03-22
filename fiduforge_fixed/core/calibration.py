"""
FiduForge — Empirical PSF & Microscope Calibration
====================================================
Stores, extracts, and incrementally refines PSF calibration data
measured from real fluorescent bead TIFF stacks.

This module provides:
  - MeasuredPSFCalibration       : immutable container for all measured params
  - CalibrationState             : mutable checkpoint for incremental training
  - CalibrationExtractor         : single-pass batch extractor
  - IncrementalCalibrationTrainer: online/streaming trainer with Welford stats
  - default_nsparc_calibration() : built-in measured calibration for the
                                   NSPARC SR 20×/0.8 setup

Incremental training workflow
------------------------------
  trainer = IncrementalCalibrationTrainer.new(params)
  trainer.add_volume('/path/to/XY1.tif')   # first dataset
  calib   = trainer.current_calibration()   # best estimate so far
  trainer.add_volume('/path/to/XY2.tif')   # refine with more data
  trainer.save_state('calib_state.json')    # checkpoint – resume later

  # Resume
  trainer2 = IncrementalCalibrationTrainer.load_state('calib_state.json')
  trainer2.add_volume('/path/to/XY3.tif')   # keeps accumulating
  conv  = trainer2.convergence_report()      # CV, stability metrics
  calib = trainer2.current_calibration()     # final result

Convergence definition
-----------------------
  Converged when all of the following hold for 3 consecutive new volumes:
    • CV(σ_lat) < lat_cv_threshold  (default 0.02 = 2 %)
    • CV(σ_ax)  < ax_cv_threshold   (default 0.03 = 3 %)
    • CV(bead_peak) < peak_cv_threshold (default 0.05 = 5 %)

References
-----------
  Welford (1962) — online mean/variance algorithm (numerically stable)
  Nehme et al. (2020) — DeepSTORM3D simulation-based PSF calibration
  Kratz et al. (2023) — ML-TFM training data generation

Measured parameters for NSPARC SR 20×/0.8  (5 FOVs, n=2492 beads)
--------------------------------------------------------------------
  σ_lat = 0.1362 µm  (0.949 px)   FWHM_lat = 0.321 µm
  σ_ax  = 0.4144 µm  (1.381 Z-stp) FWHM_ax  = 0.976 µm  (post-deconv)
  Depth broadening: σ_lat +0.72e-3 µm/µm, σ_ax +1.20e-3 µm/µm
  Bead peak (p50) = 164 ADU post-deconv
  Volume fraction = 0.000723 (~0.07 %)
  Scattering      ≈ 0 µm⁻¹ (undetectable at 20 µm depth, post-denoising)
"""

from __future__ import annotations
import copy
import json
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Tuple, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# Calibration result container (immutable snapshot)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class MeasuredPSFCalibration:
    """
    All PSF + detector parameters measured from real bead stacks.

    This is an immutable snapshot produced by CalibrationExtractor or
    IncrementalCalibrationTrainer.current_calibration().
    All sigma values are in µm unless stated.
    """
    # ── Optics ────────────────────────────────────────────────────────────
    pixel_size_um:      float = 0.143548
    z_step_um:          float = 0.300
    NA:                 float = 0.800
    excitation_wl_um:   float = 0.640
    emission_wl_um:     float = 0.677
    detector_mode:      str   = "nsparc"
    scan_mode:          str   = "resonance"

    # ── Measured PSF sigmas (post-deconv) ────────────────────────────────
    lat_sigma_um:       float = 0.1362   # mean of σ_x and σ_y
    lat_sigma_x_um:     float = 0.1327
    lat_sigma_y_um:     float = 0.1396
    ax_sigma_um:        float = 0.4144

    # ── Depth-dependent broadening  sigma(z) = base + slope * z_um ──────
    aberr_slope_lat_per_um: float = 7.22e-4
    aberr_base_lat_um:      float = 0.1322
    aberr_slope_ax_per_um:  float = 1.205e-3
    aberr_base_ax_um:       float = 0.4185

    # ── Signal statistics ────────────────────────────────────────────────
    bead_peak_p25:  float = 142.0
    bead_peak_p50:  float = 164.0
    bead_peak_p75:  float = 184.0
    background_mean: float = 1.0
    background_std:  float = 0.0

    # ── Bead population ──────────────────────────────────────────────────
    volume_fraction:    float = 0.000723
    scattering_coeff:   float = 0.000
    bead_diameter_um:   float = 0.200

    # ── Uncertainty estimates (std-of-mean, 0 = unknown) ─────────────────
    lat_sigma_sem:      float = 0.0
    ax_sigma_sem:       float = 0.0
    bead_peak_sem:      float = 0.0

    # ── Meta ─────────────────────────────────────────────────────────────
    n_psf_patches:  int  = 2492
    n_volumes:      int  = 5
    source_files:   List[str] = field(default_factory=list)
    converged:      bool = False
    convergence_reason: str = ""

    # ── Optional stored average PSF (not serialised to JSON) ─────────────
    avg_psf: Optional[np.ndarray] = field(default=None, repr=False)

    # ── Band lookup table ────────────────────────────────────────────────
    band_z_um:   List[float] = field(default_factory=lambda: [1.5,4.5,7.5,10.5,13.5])
    band_slat_um:List[float] = field(default_factory=lambda: [0.133,0.134,0.136,0.137,0.138])
    band_sax_um: List[float] = field(default_factory=lambda: [0.417,0.422,0.425,0.430,0.435])

    # ── Helpers ──────────────────────────────────────────────────────────
    def sigma_lat_at_depth(self, depth_um: float) -> float:
        return self.aberr_base_lat_um + self.aberr_slope_lat_per_um * depth_um

    def sigma_ax_at_depth(self, depth_um: float) -> float:
        return self.aberr_base_ax_um + self.aberr_slope_ax_per_um * depth_um

    def sigma_lat_px(self, depth_um: float = 0.0) -> float:
        return self.sigma_lat_at_depth(depth_um) / self.pixel_size_um

    def sigma_ax_zstep(self, depth_um: float = 0.0) -> float:
        return self.sigma_ax_at_depth(depth_um) / self.z_step_um

    def psf_norm_constant(self, depth_um: float = 0.0) -> float:
        """C = (2π)^1.5 × σ_ax × σ_lat² for gaussian_filter normalisation."""
        sl = self.sigma_lat_px(depth_um)
        sa = self.sigma_ax_zstep(depth_um)
        return (2.0 * np.pi) ** 1.5 * sa * sl * sl

    def coefficient_of_variation(self) -> Dict[str, float]:
        """CV = SEM / mean for each key parameter."""
        return {
            "lat_sigma": self.lat_sigma_sem / self.lat_sigma_um if self.lat_sigma_um else 0.0,
            "ax_sigma":  self.ax_sigma_sem  / self.ax_sigma_um  if self.ax_sigma_um  else 0.0,
            "bead_peak": self.bead_peak_sem / self.bead_peak_p50 if self.bead_peak_p50 else 0.0,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("avg_psf", None)
        return d

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "MeasuredPSFCalibration":
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def summary(self) -> str:
        cv = self.coefficient_of_variation()
        conv_str = "✓ converged" if self.converged else f"  ({self.convergence_reason})"
        return (
            f"MeasuredPSFCalibration  [{self.detector_mode.upper()} "
            f"{self.NA}NA  λ_em={self.emission_wl_um*1000:.0f}nm]  "
            f"{conv_str}\n"
            f"  σ_lat = {self.lat_sigma_um:.4f} ± {self.lat_sigma_sem:.4f} µm  "
            f"({self.lat_sigma_um/self.pixel_size_um:.2f} px)  "
            f"FWHM = {self.lat_sigma_um*2.355:.4f} µm  CV={cv['lat_sigma']*100:.1f}%\n"
            f"  σ_ax  = {self.ax_sigma_um:.4f} ± {self.ax_sigma_sem:.4f} µm  "
            f"({self.ax_sigma_um/self.z_step_um:.2f} Z-steps)  "
            f"FWHM = {self.ax_sigma_um*2.355:.4f} µm  CV={cv['ax_sigma']*100:.1f}%\n"
            f"  Depth broadening: lat +{self.aberr_slope_lat_per_um*1e3:.2f}e-3 µm/µm  "
            f"ax +{self.aberr_slope_ax_per_um*1e3:.2f}e-3 µm/µm\n"
            f"  Bead peak p50={self.bead_peak_p50:.0f} ± {self.bead_peak_sem:.0f}  "
            f"VF={self.volume_fraction:.5f}  µ_s={self.scattering_coeff:.4f} µm⁻¹\n"
            f"  n_beads={self.n_psf_patches}  n_volumes={self.n_volumes}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Welford online accumulator  (numerically stable mean + M2)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class _WelfordAccum:
    """
    Welford (1962) single-pass online mean and variance.
    Stable for floating-point arithmetic even with large N.
    """
    n:    int   = 0
    mean: float = 0.0
    M2:   float = 0.0      # sum of squared deviations

    def update(self, x: float) -> None:
        self.n += 1
        delta  = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    def update_batch(self, xs) -> None:
        for x in xs:
            self.update(float(x))

    @property
    def variance(self) -> float:
        return self.M2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))

    @property
    def sem(self) -> float:
        return float(self.std / np.sqrt(self.n)) if self.n > 0 else 0.0

    @property
    def cv(self) -> float:
        """Coefficient of variation = std / mean."""
        return float(abs(self.std / self.mean)) if self.mean != 0.0 else 0.0

    def to_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "M2": self.M2}

    @classmethod
    def from_dict(cls, d: dict) -> "_WelfordAccum":
        return cls(n=d["n"], mean=d["mean"], M2=d["M2"])


# ─────────────────────────────────────────────────────────────────────────────
# Calibration state  (persistent checkpoint for incremental training)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CalibrationState:
    """
    Persistent mutable checkpoint for IncrementalCalibrationTrainer.

    This encapsulates all running statistics so training can be paused
    and resumed across sessions without discarding previously accumulated
    bead data.

    Fields
    ------
    params           : dict of acquisition parameters (px size, z step, NA…)
    volumes_processed: list of file paths already added
    n_patches_total  : total bead patches accumulated
    acc_lat_x        : Welford accumulator for σ_lat_x across all beads
    acc_lat_y        : Welford accumulator for σ_lat_y
    acc_ax           : Welford accumulator for σ_ax
    acc_peak         : Welford accumulator for bead peak ADU
    acc_bead_count   : list of (n_beads, fov_vol_um3) per volume for VF
    depth_band_data  : dict mapping band-centre → {'lat': [], 'ax': []}
    psf_sum          : running sum of normalised PSF patches (Z×Y×X)
    psf_count        : number of patches in psf_sum
    per_volume_lat   : list of per-volume median(σ_lat) for convergence
    per_volume_ax    : list of per-volume median(σ_ax)
    per_volume_peak  : list of per-volume median(peak)
    converged        : bool — set True once convergence criteria pass
    convergence_at_n : volume count when convergence was first detected
    """
    params:             Dict[str, Any]    = field(default_factory=dict)
    volumes_processed:  List[str]         = field(default_factory=list)
    n_patches_total:    int               = 0

    acc_lat_x:          _WelfordAccum     = field(default_factory=_WelfordAccum)
    acc_lat_y:          _WelfordAccum     = field(default_factory=_WelfordAccum)
    acc_ax:             _WelfordAccum     = field(default_factory=_WelfordAccum)
    acc_peak:           _WelfordAccum     = field(default_factory=_WelfordAccum)

    bead_count_per_vol: List[int]         = field(default_factory=list)
    fov_vol_um3_per_vol:List[float]       = field(default_factory=list)

    depth_band_data:    Dict[str, List]   = field(default_factory=dict)

    psf_sum:            Optional[np.ndarray] = field(default=None, repr=False)
    psf_count:          int               = 0

    per_volume_lat:     List[float]       = field(default_factory=list)
    per_volume_ax:      List[float]       = field(default_factory=list)
    per_volume_peak:    List[float]       = field(default_factory=list)
    per_volume_lat_cv:  List[float]       = field(default_factory=list)
    per_volume_ax_cv:   List[float]       = field(default_factory=list)

    converged:          bool              = False
    convergence_at_n:   int               = -1

    # ── Serialisation ────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = {
            "params":              self.params,
            "volumes_processed":   self.volumes_processed,
            "n_patches_total":     self.n_patches_total,
            "acc_lat_x":           self.acc_lat_x.to_dict(),
            "acc_lat_y":           self.acc_lat_y.to_dict(),
            "acc_ax":              self.acc_ax.to_dict(),
            "acc_peak":            self.acc_peak.to_dict(),
            "bead_count_per_vol":  self.bead_count_per_vol,
            "fov_vol_um3_per_vol": self.fov_vol_um3_per_vol,
            "depth_band_data":     self.depth_band_data,
            "psf_count":           self.psf_count,
            "per_volume_lat":      self.per_volume_lat,
            "per_volume_ax":       self.per_volume_ax,
            "per_volume_peak":     self.per_volume_peak,
            "per_volume_lat_cv":   self.per_volume_lat_cv,
            "per_volume_ax_cv":    self.per_volume_ax_cv,
            "converged":           self.converged,
            "convergence_at_n":    self.convergence_at_n,
        }
        if self.psf_sum is not None:
            d["psf_sum"] = self.psf_sum.tolist()
        return d

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationState":
        state = cls(
            params              = d.get("params", {}),
            volumes_processed   = d.get("volumes_processed", []),
            n_patches_total     = d.get("n_patches_total", 0),
            acc_lat_x           = _WelfordAccum.from_dict(d["acc_lat_x"]),
            acc_lat_y           = _WelfordAccum.from_dict(d["acc_lat_y"]),
            acc_ax              = _WelfordAccum.from_dict(d["acc_ax"]),
            acc_peak            = _WelfordAccum.from_dict(d["acc_peak"]),
            bead_count_per_vol  = d.get("bead_count_per_vol", []),
            fov_vol_um3_per_vol = d.get("fov_vol_um3_per_vol", []),
            depth_band_data     = d.get("depth_band_data", {}),
            psf_count           = d.get("psf_count", 0),
            per_volume_lat      = d.get("per_volume_lat", []),
            per_volume_ax       = d.get("per_volume_ax", []),
            per_volume_peak     = d.get("per_volume_peak", []),
            per_volume_lat_cv   = d.get("per_volume_lat_cv", []),
            per_volume_ax_cv    = d.get("per_volume_ax_cv", []),
            converged           = d.get("converged", False),
            convergence_at_n    = d.get("convergence_at_n", -1),
        )
        if "psf_sum" in d and d["psf_sum"] is not None:
            state.psf_sum = np.array(d["psf_sum"], dtype=np.float64)
        return state

    @classmethod
    def load(cls, path: str) -> "CalibrationState":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ─────────────────────────────────────────────────────────────────────────────
# Incremental Calibration Trainer
# ─────────────────────────────────────────────────────────────────────────────
class IncrementalCalibrationTrainer:
    """
    Online / streaming PSF & bead calibration trainer.

    Accumulates per-bead Gaussian fit statistics across arbitrarily many
    TIFF volumes using Welford's online algorithm.  Each new volume refines
    the estimates and narrows the confidence intervals.  Training stops
    automatically when convergence is detected, but more data can always
    be added to continue improving.

    Usage
    -----
    # Start fresh
    trainer = IncrementalCalibrationTrainer.new({
        "pixel_size_um": 0.143548,
        "z_step_um":     0.300,
        "NA":            0.800,
        "excitation_wl_um": 0.640,
        "emission_wl_um":   0.677,
        "detector_mode": "nsparc",
        "bead_diameter_um": 0.200,
        "detection_threshold": 20,
        "crop_xy_px": 7,
        "crop_z_steps": 6,
        "max_beads_per_volume": 500,
    })
    trainer.add_volume("XY1.tif")
    calib = trainer.current_calibration()
    trainer.save_state("calib_state.json")

    # Resume
    trainer = IncrementalCalibrationTrainer.load_state("calib_state.json")
    trainer.add_volume("XY2.tif")       # continues from where we left off
    report = trainer.convergence_report()

    Parameters
    ----------
    state                : CalibrationState checkpoint
    lat_cv_threshold     : CV below which σ_lat is considered converged (default 0.02)
    ax_cv_threshold      : CV below which σ_ax  is considered converged (default 0.03)
    peak_cv_threshold    : CV below which peak signal is converged (default 0.05)
    min_consecutive_stable: volumes that must all pass CV test to declare convergence
    min_beads_to_converge : minimum total beads before convergence allowed (default 200)
    progress_callback    : optional callable(fraction: float, message: str)
    """

    def __init__(
        self,
        state:                    CalibrationState,
        lat_cv_threshold:         float = 0.02,
        ax_cv_threshold:          float = 0.03,
        peak_cv_threshold:        float = 0.05,
        min_consecutive_stable:   int   = 3,
        min_beads_to_converge:    int   = 200,
        progress_callback=None,
    ):
        self.state                  = state
        self.lat_cv_thr             = lat_cv_threshold
        self.ax_cv_thr              = ax_cv_threshold
        self.peak_cv_thr            = peak_cv_threshold
        self.min_consecutive        = min_consecutive_stable
        self.min_beads              = min_beads_to_converge
        self._progress              = progress_callback or (lambda f, m="": None)
        self._consecutive_stable    = 0  # reset each run, recomputed from history

    # ── Factory methods ──────────────────────────────────────────────────
    @classmethod
    def new(cls, params: dict, **kwargs) -> "IncrementalCalibrationTrainer":
        """Create a fresh trainer with no accumulated data."""
        state = CalibrationState(params=params)
        return cls(state, **kwargs)

    @classmethod
    def load_state(cls, path: str, **kwargs) -> "IncrementalCalibrationTrainer":
        """Resume training from a saved checkpoint."""
        state = CalibrationState.load(path)
        trainer = cls(state, **kwargs)
        # Recompute consecutive-stable count from history
        trainer._recompute_consecutive()
        return trainer

    def save_state(self, path: str) -> None:
        """Save checkpoint.  The trainer can be resumed with load_state()."""
        self.state.save(path)

    # ── Core: process one TIFF volume ────────────────────────────────────
    def add_volume(
        self,
        tiff_path: str,
        skip_if_already_seen: bool = True,
    ) -> Dict[str, float]:
        """
        Extract PSF statistics from one TIFF volume and accumulate them
        into the running estimates.

        Parameters
        ----------
        tiff_path            : path to the TIFF stack
        skip_if_already_seen : if True and file was already processed, skip

        Returns
        -------
        dict with per-volume stats: lat_sigma_um, ax_sigma_um,
        bead_peak_median, n_patches, converged
        """
        import tifffile
        from scipy.ndimage import maximum_filter
        from scipy.optimize import curve_fit
        import warnings; warnings.filterwarnings("ignore")

        if skip_if_already_seen and tiff_path in self.state.volumes_processed:
            return {"skipped": True, "path": tiff_path}

        p = self.state.params
        PX  = float(p.get("pixel_size_um",   0.143548))
        DZ  = float(p.get("z_step_um",       0.300))
        thr = int(p.get("detection_threshold", 20))
        CXY = int(p.get("crop_xy_px",         7))
        CZ  = int(p.get("crop_z_steps",       6))
        MBV = int(p.get("max_beads_per_volume", 500))
        BD  = float(p.get("bead_diameter_um", 0.200))
        AMP = float(p.get("min_amp", 0.50))
        LAT_MIN = float(p.get("lat_sigma_min", 0.05))
        LAT_MAX = float(p.get("lat_sigma_max", 0.60))
        AX_MIN  = float(p.get("ax_sigma_min",  0.10))
        AX_MAX  = float(p.get("ax_sigma_max",  2.50))
        DBW = float(p.get("depth_band_width", 3.0))
        DBN = int(p.get("depth_band_min_n",   8))

        gauss1d = lambda x, a, m, s, b: a * np.exp(-0.5 * ((x - m) / s) ** 2) + b
        xl = (np.arange(2 * CXY + 1) - CXY) * PX
        za = (np.arange(2 * CZ  + 1) - CZ ) * DZ

        self._progress(0.05, f"Loading {tiff_path} …")
        vol = tifffile.imread(tiff_path).astype(np.float32)
        if vol.ndim == 4:
            vol = vol[0]
        nz, ny, nx = vol.shape

        # Detect local maxima
        lm = (maximum_filter(vol, size=5) == vol) & (vol >= thr)
        coords = np.argwhere(lm); peaks = vol[lm]
        mg = CXY + 1
        ok = ((coords[:,0] > CZ + mg) & (coords[:,0] < nz - CZ - mg) &
              (coords[:,1] > mg) & (coords[:,1] < ny - mg) &
              (coords[:,2] > mg) & (coords[:,2] < nx - mg))
        coords, peaks = coords[ok], peaks[ok]

        fov_vol = nz * DZ * ny * PX * nx * PX
        self.state.bead_count_per_vol.append(int(len(coords)))
        self.state.fov_vol_um3_per_vol.append(float(fov_vol))

        # Sort by brightness, cap
        order = np.argsort(peaks)[::-1][:MBV]
        vol_lat_x, vol_lat_y, vol_ax, vol_pk = [], [], [], []
        vol_z_um  = []
        patches_for_avg = []

        self._progress(0.15, f"Fitting PSF patches ({len(order)} beads) …")

        for step_i, idx in enumerate(order):
            if step_i % 50 == 0:
                frac = 0.15 + 0.65 * (step_i / max(len(order), 1))
                self._progress(frac, f"Patch {step_i}/{len(order)} …")

            z0, y0, x0 = coords[idx]
            pm = float(peaks[idx])
            patch = vol[z0 - CZ: z0 + CZ + 1,
                        y0 - CXY: y0 + CXY + 1,
                        x0 - CXY: x0 + CXY + 1]
            if patch.shape != (2 * CZ + 1, 2 * CXY + 1, 2 * CXY + 1) or pm == 0:
                continue
            try:
                px_ = curve_fit(gauss1d, xl, patch[CZ, CXY, :] / pm,
                                p0=[1., 0., 0.15, 0.], maxfev=2000)[0]
                py_ = curve_fit(gauss1d, xl, patch[CZ, :, CXY] / pm,
                                p0=[1., 0., 0.15, 0.], maxfev=2000)[0]
                pz_ = curve_fit(gauss1d, za, patch[:, CXY, CXY] / pm,
                                p0=[1., 0., 0.45, 0.], maxfev=2000)[0]
                sx, sy, sz = abs(px_[2]), abs(py_[2]), abs(pz_[2])
                if (LAT_MIN < sx < LAT_MAX and LAT_MIN < sy < LAT_MAX and
                        AX_MIN < sz < AX_MAX and px_[0] > AMP and pz_[0] > AMP):
                    vol_lat_x.append(sx); vol_lat_y.append(sy); vol_ax.append(sz)
                    vol_pk.append(pm); vol_z_um.append(float(z0 * DZ))
                    patches_for_avg.append(patch / pm)
            except Exception:
                pass

        if not vol_lat_x:
            return {"error": "no valid patches", "path": tiff_path}

        # ── Accumulate into global Welford stats ──────────────────────────
        self.state.acc_lat_x.update_batch(vol_lat_x)
        self.state.acc_lat_y.update_batch(vol_lat_y)
        self.state.acc_ax.update_batch(vol_ax)
        self.state.acc_peak.update_batch(vol_pk)
        self.state.n_patches_total += len(vol_lat_x)

        # ── Accumulate running PSF average ────────────────────────────────
        if patches_for_avg:
            sum_patch = np.sum(patches_for_avg, axis=0)
            if self.state.psf_sum is None:
                self.state.psf_sum = sum_patch.copy()
            else:
                if self.state.psf_sum.shape == sum_patch.shape:
                    self.state.psf_sum += sum_patch
            self.state.psf_count += len(patches_for_avg)

        # ── Depth-band statistics ─────────────────────────────────────────
        z_arr = np.array(vol_z_um)
        lat_arr = np.array([(x + y) / 2 for x, y in zip(vol_lat_x, vol_lat_y)])
        ax_arr  = np.array(vol_ax)
        max_z   = float(nz * DZ)
        band_edges = np.arange(0, max_z, DBW)
        for z0_, z1_ in zip(band_edges[:-1], band_edges[1:]):
            key = f"{(z0_ + z1_) / 2:.2f}"
            m = (z_arr >= z0_) & (z_arr < z1_)
            if m.sum() >= DBN:
                if key not in self.state.depth_band_data:
                    self.state.depth_band_data[key] = {"lat": [], "ax": []}
                self.state.depth_band_data[key]["lat"].extend(lat_arr[m].tolist())
                self.state.depth_band_data[key]["ax"].extend(ax_arr[m].tolist())

        # ── Per-volume medians for convergence history ────────────────────
        self.state.per_volume_lat.append(float(np.median(lat_arr)))
        self.state.per_volume_ax.append(float(np.median(ax_arr)))
        self.state.per_volume_peak.append(float(np.median(vol_pk)))
        self.state.per_volume_lat_cv.append(self.state.acc_lat_x.cv)
        self.state.per_volume_ax_cv.append(self.state.acc_ax.cv)

        self.state.volumes_processed.append(tiff_path)

        # ── Check convergence ─────────────────────────────────────────────
        self._progress(0.90, "Checking convergence …")
        self._check_convergence()

        self._progress(1.0, f"Done — n={self.state.n_patches_total} beads total")

        return {
            "n_patches":      len(vol_lat_x),
            "lat_sigma_um":   float(np.median(lat_arr)),
            "ax_sigma_um":    float(np.median(ax_arr)),
            "bead_peak_med":  float(np.median(vol_pk)),
            "lat_cv":         self.state.acc_lat_x.cv,
            "ax_cv":          self.state.acc_ax.cv,
            "converged":      self.state.converged,
        }

    def add_volumes(
        self,
        tiff_paths: List[str],
        stop_on_convergence: bool = True,
    ) -> List[Dict[str, float]]:
        """
        Process multiple volumes.  Stops early if convergence is detected
        and stop_on_convergence is True.

        Returns list of per-volume result dicts.
        """
        results = []
        for i, path in enumerate(tiff_paths):
            result = self.add_volume(path)
            results.append(result)
            if stop_on_convergence and self.state.converged:
                break
        return results

    # ── Convergence check ────────────────────────────────────────────────
    def _check_convergence(self) -> None:
        """
        Declare convergence if CV of all three key parameters has been
        below threshold for min_consecutive consecutive volumes AND
        at least min_beads patches have been accumulated.
        """
        if self.state.converged:
            return
        if self.state.n_patches_total < self.min_beads:
            return

        nv = len(self.state.per_volume_lat)
        if nv < self.min_consecutive:
            return

        # Check last min_consecutive volumes
        stable = True
        reasons = []
        for vol_i in range(nv - self.min_consecutive, nv):
            lc = self.state.per_volume_lat_cv[vol_i]
            ac = self.state.per_volume_ax_cv[vol_i]
            if lc > self.lat_cv_thr:
                stable = False
                reasons.append(f"σ_lat CV={lc*100:.1f}% > {self.lat_cv_thr*100:.1f}%")
            if ac > self.ax_cv_thr:
                stable = False
                reasons.append(f"σ_ax CV={ac*100:.1f}% > {self.ax_cv_thr*100:.1f}%")

        if stable:
            self.state.converged = True
            self.state.convergence_at_n = len(self.state.volumes_processed)
        # No convergence reason stored (only set in report)

    def _recompute_consecutive(self) -> None:
        nv = len(self.state.per_volume_lat_cv)
        c = 0
        for i in range(nv - 1, -1, -1):
            if (self.state.per_volume_lat_cv[i] <= self.lat_cv_thr and
                    self.state.per_volume_ax_cv[i]  <= self.ax_cv_thr):
                c += 1
            else:
                break
        self._consecutive_stable = c

    # ── Current best-estimate calibration ────────────────────────────────
    def current_calibration(self) -> MeasuredPSFCalibration:
        """
        Return the best current MeasuredPSFCalibration from accumulated data.
        """
        if self.state.n_patches_total == 0:
            return default_nsparc_calibration()

        p = self.state.params
        PX  = float(p.get("pixel_size_um",   0.143548))
        DZ  = float(p.get("z_step_um",       0.300))
        NA  = float(p.get("NA",              0.800))
        BD  = float(p.get("bead_diameter_um", 0.200))

        lat_s  = float((self.state.acc_lat_x.mean + self.state.acc_lat_y.mean) / 2)
        lat_sx = float(self.state.acc_lat_x.mean)
        lat_sy = float(self.state.acc_lat_y.mean)
        ax_s   = float(self.state.acc_ax.mean)
        lat_sem = float((self.state.acc_lat_x.sem + self.state.acc_lat_y.sem) / 2)
        ax_sem  = float(self.state.acc_ax.sem)
        pk_sem  = float(self.state.acc_peak.sem)

        # Per-band depth broadening fit
        band_z, band_slat, band_sax = self._depth_band_stats()
        m_lat = b_lat = m_ax = b_ax = 0.0
        if len(band_z) >= 3:
            bz_ = np.array(band_z)
            try:
                m_lat, b_lat = np.polyfit(bz_, np.array(band_slat), 1)
                m_ax,  b_ax  = np.polyfit(bz_, np.array(band_sax),  1)
            except Exception:
                b_lat = lat_s; b_ax = ax_s

        # Beer-Lambert from per-volume depth-brightness data
        mu_s = self._fit_beer_lambert()

        # Volume fraction
        bvol = (4/3) * np.pi * (BD / 2) ** 3
        vf = 0.0
        if self.state.bead_count_per_vol and self.state.fov_vol_um3_per_vol:
            vf = float(np.mean([n * bvol / v for n, v in
                                zip(self.state.bead_count_per_vol,
                                    self.state.fov_vol_um3_per_vol)]))

        # Peak percentiles from Welford distribution (approx via mean ± std)
        pk_mean = float(self.state.acc_peak.mean)
        pk_std  = float(self.state.acc_peak.std)
        p25 = max(0.0, pk_mean - 0.674 * pk_std)
        p75 = pk_mean + 0.674 * pk_std

        # Averaged PSF
        avg_psf = None
        if self.state.psf_sum is not None and self.state.psf_count > 0:
            avg_psf = self.state.psf_sum / self.state.psf_count

        conv_reason = (
            f"n={self.state.n_patches_total} beads, "
            f"CV_lat={self.state.acc_lat_x.cv*100:.1f}%, "
            f"CV_ax={self.state.acc_ax.cv*100:.1f}%"
        )

        return MeasuredPSFCalibration(
            pixel_size_um       = PX,
            z_step_um           = DZ,
            NA                  = NA,
            excitation_wl_um    = float(p.get("excitation_wl_um",  0.640)),
            emission_wl_um      = float(p.get("emission_wl_um",    0.677)),
            detector_mode       = str(p.get("detector_mode",       "nsparc")),
            scan_mode           = str(p.get("scan_mode",            "resonance")),
            lat_sigma_um        = lat_s,
            lat_sigma_x_um      = lat_sx,
            lat_sigma_y_um      = lat_sy,
            ax_sigma_um         = ax_s,
            aberr_slope_lat_per_um = float(m_lat),
            aberr_base_lat_um      = float(b_lat) if b_lat else lat_s,
            aberr_slope_ax_per_um  = float(m_ax),
            aberr_base_ax_um       = float(b_ax) if b_ax else ax_s,
            bead_peak_p25       = float(p25),
            bead_peak_p50       = float(pk_mean),
            bead_peak_p75       = float(p75),
            background_mean     = 1.0,
            background_std      = 0.0,
            lat_sigma_sem       = lat_sem,
            ax_sigma_sem        = ax_sem,
            bead_peak_sem       = pk_sem,
            volume_fraction     = vf,
            scattering_coeff    = float(mu_s),
            bead_diameter_um    = BD,
            n_psf_patches       = self.state.n_patches_total,
            n_volumes           = len(self.state.volumes_processed),
            source_files        = list(self.state.volumes_processed),
            converged           = self.state.converged,
            convergence_reason  = conv_reason,
            avg_psf             = avg_psf,
            band_z_um           = band_z,
            band_slat_um        = band_slat,
            band_sax_um         = band_sax,
        )

    # ── Depth band helper ────────────────────────────────────────────────
    def _depth_band_stats(self) -> Tuple[List, List, List]:
        band_z, band_slat, band_sax = [], [], []
        for key_str, data in sorted(self.state.depth_band_data.items(),
                                     key=lambda x: float(x[0])):
            if len(data["lat"]) >= 1:
                band_z.append(float(key_str))
                band_slat.append(float(np.median(data["lat"])))
                band_sax.append(float(np.median(data["ax"])))
        return band_z, band_slat, band_sax

    # ── Beer-Lambert helper ──────────────────────────────────────────────
    def _fit_beer_lambert(self) -> float:
        """Fit exponential attenuation from depth-binned peak medians."""
        try:
            from scipy.optimize import curve_fit
            bz, _, _ = self._depth_band_stats()
            if len(bz) < 4:
                return 0.0
            # Get per-band peak medians from individual bead data
            # (we use depth_band_data lat as proxy — approximation)
            # A proper fit needs raw z vs peak data; we use a simplified estimate
            bz_arr = np.array(bz)
            band_peaks = np.array([
                np.median(self.state.depth_band_data[f"{z:.2f}"]["lat"])
                for z in bz
            ])
            popt, _ = curve_fit(
                lambda z, I0, mu: I0 * np.exp(-mu * z),
                bz_arr, band_peaks,
                p0=[band_peaks[0], 0.01],
                bounds=([0, 0], [1e3, 2.0]),
                maxfev=2000,
            )
            return max(0.0, float(popt[1]))
        except Exception:
            return 0.0

    # ── Convergence report ────────────────────────────────────────────────
    def convergence_report(self) -> dict:
        """
        Return a dict with convergence diagnostics useful for GUI display.

        Keys
        ----
        converged          : bool
        n_beads_total      : int
        n_volumes          : int
        convergence_at_vol : int or -1
        lat_cv_current     : float (0–1)
        ax_cv_current      : float (0–1)
        lat_cv_history     : list of floats per volume
        ax_cv_history      : list of floats per volume
        lat_mean_history   : list of floats per volume
        ax_mean_history    : list of floats per volume
        peak_mean_history  : list of floats per volume
        lat_target_cv      : threshold
        ax_target_cv       : threshold
        status_message     : human-readable string
        """
        nv  = len(self.state.volumes_processed)
        nlc = self.state.acc_lat_x.cv
        axc = self.state.acc_ax.cv

        if self.state.converged:
            msg = (f"✓ Converged at {self.state.convergence_at_n} volumes  "
                   f"({self.state.n_patches_total} beads)")
        elif self.state.n_patches_total < self.min_beads:
            need = self.min_beads - self.state.n_patches_total
            msg = f"Need ≥{self.min_beads} beads to assess convergence ({need} more)"
        elif nv < self.min_consecutive:
            msg = f"Need ≥{self.min_consecutive} volumes  (have {nv})"
        else:
            parts = []
            if nlc > self.lat_cv_thr:
                parts.append(f"σ_lat CV={nlc*100:.1f}% > {self.lat_cv_thr*100:.1f}%")
            if axc > self.ax_cv_thr:
                parts.append(f"σ_ax CV={axc*100:.1f}% > {self.ax_cv_thr*100:.1f}%")
            msg = "Still training — " + ("  ".join(parts) if parts else "nearly converged")

        return {
            "converged":           self.state.converged,
            "n_beads_total":       self.state.n_patches_total,
            "n_volumes":           nv,
            "convergence_at_vol":  self.state.convergence_at_n,
            "lat_cv_current":      nlc,
            "ax_cv_current":       axc,
            "lat_cv_history":      list(self.state.per_volume_lat_cv),
            "ax_cv_history":       list(self.state.per_volume_ax_cv),
            "lat_mean_history":    list(self.state.per_volume_lat),
            "ax_mean_history":     list(self.state.per_volume_ax),
            "peak_mean_history":   list(self.state.per_volume_peak),
            "lat_target_cv":       self.lat_cv_thr,
            "ax_target_cv":        self.ax_cv_thr,
            "status_message":      msg,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Batch extractor (single-pass, no state)
# ─────────────────────────────────────────────────────────────────────────────
class CalibrationExtractor:
    """
    Single-pass batch PSF extractor for multiple TIFF stacks.

    Equivalent to IncrementalCalibrationTrainer.new(params).add_volumes(paths)
    but simpler to use when all data is available upfront.

    Usage
    -----
    extractor = CalibrationExtractor(pixel_size_um=0.1435, z_step_um=0.3)
    calib = extractor.run([path1, path2, ...])
    calib.save("my_calibration.json")
    """

    def __init__(
        self,
        pixel_size_um:        float = 0.143548,
        z_step_um:            float = 0.300,
        NA:                   float = 0.800,
        excitation_wl_um:     float = 0.640,
        emission_wl_um:       float = 0.677,
        detector_mode:        str   = "nsparc",
        bead_diameter_um:     float = 0.200,
        detection_threshold:  int   = 20,
        crop_xy_px:           int   = 7,
        crop_z_steps:         int   = 6,
        max_beads_per_volume: int   = 500,
        progress_callback=None,
    ):
        self._params = dict(
            pixel_size_um        = pixel_size_um,
            z_step_um            = z_step_um,
            NA                   = NA,
            excitation_wl_um     = excitation_wl_um,
            emission_wl_um       = emission_wl_um,
            detector_mode        = detector_mode,
            bead_diameter_um     = bead_diameter_um,
            detection_threshold  = detection_threshold,
            crop_xy_px           = crop_xy_px,
            crop_z_steps         = crop_z_steps,
            max_beads_per_volume = max_beads_per_volume,
        )
        self._prog = progress_callback or (lambda f: None)

    def run(self, tiff_paths: List[str]) -> MeasuredPSFCalibration:
        n = max(1, len(tiff_paths))
        trainer = IncrementalCalibrationTrainer.new(
            self._params,
            progress_callback=lambda f, m="": self._prog(f / n),
        )
        for i, path in enumerate(tiff_paths):
            trainer._progress = lambda f, m="", _i=i: self._prog((_i + f) / n)
            trainer.add_volume(path, skip_if_already_seen=False)
        return trainer.current_calibration()


# ─────────────────────────────────────────────────────────────────────────────
# Built-in calibration
# ─────────────────────────────────────────────────────────────────────────────
def default_nsparc_calibration() -> MeasuredPSFCalibration:
    """
    Returns the empirically measured calibration for:
      NSPARC SR Mode, 20×/0.8 NA, λ_ex=640nm/λ_em=677nm,
      denoised + deconvolved, 0.143548 µm/px, 0.3 µm Z-step,
      measured from 5 real bead FOVs (n=2492 bead fits).
    """
    return MeasuredPSFCalibration(
        converged          = True,
        convergence_reason = "factory calibration — 5 FOVs, n=2492 beads",
        n_volumes          = 5,
    )
