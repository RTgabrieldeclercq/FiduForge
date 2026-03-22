"""
FiduForge – Synthetic Volume Generator  v0.3
==============================================
Fast, parameter‑accurate synthetic confocal bead volume generation
with DeepSTORM3D‑style bead signal identification.

Generation strategy
-------------------
1.  Bead positions are placed by bead_engine (clustering, hard cap, etc.)
2.  Each bead is assigned a unique integer signal ID and a depth‑dependent
    peak intensity (in ADU), enabling per‑bead ground‑truth bookkeeping
    identical to the DeepSTORM3D training pipeline.
3.  Bead impulses are scattered into a float64 volume using the
    **peak‑normalised** PSF integral constant, so that after Gaussian
    PSF convolution the bead center pixel equals the target peak_signal_adu.
4.  The impulse volume is convolved with a depth‑slab Gaussian PSF
    (sigmas derived analytically from microscope params) via
    scipy.ndimage.gaussian_filter – O(N log N) via FFT under the hood.
5.  Shot noise (Poisson) + read noise (Gaussian) applied.
6.  Result clipped and quantised to configured bit depth.

v0.3 changes
-------------
  • _measured_calibration attribute: when set to a MeasuredPSFCalibration
    object (from Part 3), generate() overrides theoretical PSF sigmas
    and peak signal with empirically measured values.  This closes the
    Part 3 → Part 1 → Part 2 calibration pipeline.
  • Richardson‑Lucy deconvolution now flips all 3 PSF axes (was 2).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List

from .psf_engine import PSFGenerator, MicroscopeConfig, ImagingConfig, GelConfig
from .bead_engine import generate_bead_positions, BeadField


# ---------------------------------------------------------------------------
# Extended BeadField with signal IDs  (DeepSTORM3D‑style)
# ---------------------------------------------------------------------------
@dataclass
class BeadFieldWithSignals:
    """
    Bead positions annotated with per‑bead signal information –
    mirrors the ground‑truth format used in DeepSTORM3D training data.

    Attributes
    ----------
    positions       : (N, 3) float64  [x_µm, y_µm, z_µm]
    signal_ids      : (N,)   int32    unique integer ID per bead  (0 … N‑1)
    peak_adu        : (N,)   float64  expected peak signal in ADU at bead centre
    depth_bins      : (N,)   int32    depth‑slab index (for PSF look‑up)
    n_total         : int
    n_homogeneous   : int
    n_clustered     : int
    fov_um          : (Lx, Ly, Lz)
    """
    positions: np.ndarray
    signal_ids: np.ndarray
    peak_adu: np.ndarray
    depth_bins: np.ndarray
    n_total: int
    n_homogeneous: int
    n_clustered: int
    fov_um: Tuple[float, float, float]

    @classmethod
    def from_bead_field(
        cls,
        bf: BeadField,
        peak_signal_adu: float,
        scattering_coeff: float,
        z_step_um: float,
        depth_bin_size_um: float = 5.0,
    ) -> "BeadFieldWithSignals":
        N = bf.n_total
        ids = np.arange(N, dtype=np.int32)
        atten = np.exp(-scattering_coeff * bf.positions[:, 2])
        peak = peak_signal_adu * atten
        bins = np.maximum(0, (bf.positions[:, 2] / depth_bin_size_um).astype(np.int32))
        return cls(
            positions=bf.positions,
            signal_ids=ids,
            peak_adu=peak,
            depth_bins=bins,
            n_total=N,
            n_homogeneous=bf.n_homogeneous,
            n_clustered=bf.n_clustered,
            fov_um=bf.fov_um,
        )

    def summary(self) -> str:
        return (
            f"BeadFieldWithSignals: {self.n_total} beads "
            f"({self.n_homogeneous} homogeneous + {self.n_clustered} clustered)\n"
            f"  Peak ADU range: [{self.peak_adu.min():.1f}, {self.peak_adu.max():.1f}]\n"
            f"  Depth bins: {self.depth_bins.min()} – {self.depth_bins.max()}\n"
            f"  FOV: {self.fov_um[0]:.1f} × {self.fov_um[1]:.1f} × "
            f"{self.fov_um[2]:.1f} µm"
        )


class SyntheticVolumeGenerator:
    """End‑to‑end synthetic confocal bead volume generator."""

    def __init__(
        self,
        micro: MicroscopeConfig,
        imaging: ImagingConfig,
        gel: GelConfig,
    ):
        self.micro = micro
        self.imaging = imaging
        self.gel = gel
        self.psf_gen = PSFGenerator(micro, imaging)
        # Optional: inject a MeasuredPSFCalibration (from Part 3) to override
        # theoretical PSF sigmas with empirically measured values.
        self._measured_calibration = None

    # ------------------------------------------------------------------
    # Shape helpers
    # ------------------------------------------------------------------
    @property
    def n_z_slices(self) -> int:
        return max(1, int(np.ceil(
            self.gel.gel_thickness_um / self.imaging.z_step_um)))

    @property
    def volume_shape(self) -> Tuple[int, int, int]:
        return (self.n_z_slices,
                self.imaging.pixel_count_xy,
                self.imaging.pixel_count_xy)

    @property
    def fov_um(self) -> Tuple[float, float, float]:
        lxy = self.imaging.pixel_count_xy * self.imaging.pixel_size_um
        return (lxy, lxy, self.gel.gel_thickness_um)

    # ------------------------------------------------------------------
    # PSF normalisation constant
    # ------------------------------------------------------------------
    def _psf_norm_constant(
        self, lat_sigma_px: float, axial_sigma_px: float
    ) -> float:
        """
        Multiply impulse values by this constant before gaussian_filter so
        that the bead centre pixel equals the desired peak signal after
        filtering.

        Derivation: scipy gaussian_filter is sum‑normalised.
        For a 3D Gaussian kernel the central pixel value ≈
            K_peak = 1 / ((2π)^1.5 × σ_ax × σ_lat²)
        so impulse_value = target_peak / K_peak = target_peak × C
        where C = (2π)^1.5 × σ_ax × σ_lat².
        """
        return (2.0 * np.pi) ** 1.5 * axial_sigma_px * lat_sigma_px * lat_sigma_px

    # ------------------------------------------------------------------
    # Main generation entry point
    # ------------------------------------------------------------------
    def generate(
        self,
        bead_field=None,
        peak_signal_adu: float = 5000.0,
        background_level: float = 200.0,
        read_noise_std: float = 10.0,
        rng_seed=None,
        progress_callback=None,
        bead_cap: int = 50_000,
    ):
        """
        Generate a synthetic confocal bead volume.

        Parameters
        ----------
        peak_signal_adu : float
            Target peak signal at the centre of a bead at z=0 (no attenuation)
            in ADU. Deeper beads are attenuated by Beer‑Lambert.
            Typical: 3 000–10 000 for a clearly visible bead at 16‑bit.
        background_level : float
            Uniform fluorescence background in ADU (default 200).
        read_noise_std : float
            Gaussian read noise standard deviation in ADU (default 10).

        Returns
        -------
        volume     : np.ndarray  uint16  (Nz, Ny, Nx)
        bead_data  : BeadFieldWithSignals  – positions + per‑bead signal IDs
        """
        rng = np.random.default_rng(rng_seed)
        nz, ny, nx = self.volume_shape
        fov = self.fov_um

        # ── 1. Bead positions ────────────────────────────────────────
        if progress_callback:
            progress_callback(0.05)

        if bead_field is None:
            bead_field = generate_bead_positions(
                fov_x_um=fov[0],
                fov_y_um=fov[1],
                fov_z_um=fov[2],
                bead_diameter_um=self.gel.bead_diameter_um,
                volume_fraction=self.gel.bead_concentration,
                cluster_fraction=self.gel.cluster_fraction,
                cluster_size_range=self.gel.cluster_size_range,
                rng_seed=rng_seed,
                max_beads=bead_cap,
            )

        # ── 2. Annotate with signal IDs ──────────────────────────────
        bead_data = BeadFieldWithSignals.from_bead_field(
            bead_field,
            peak_signal_adu=peak_signal_adu,
            scattering_coeff=self.gel.scattering_coeff,
            z_step_um=self.imaging.z_step_um,
        )

        if progress_callback:
            progress_callback(0.15)

        # ── 3. Compute PSF σ ─────────────────────────────────────────
        if self._measured_calibration is not None:
            # Use empirically measured PSF sigmas from Part 3 calibration
            cal = self._measured_calibration
            lat_s = cal.lat_sigma_um / self.imaging.pixel_size_um
            ax_s = cal.ax_sigma_um / self.imaging.z_step_um
            # Override peak signal and scattering from calibration
            if peak_signal_adu == 5000.0:  # default wasn't overridden
                peak_signal_adu = cal.bead_peak_p50
                # Recompute bead_data peak_adu with calibrated signal
                bead_data = BeadFieldWithSignals.from_bead_field(
                    bead_field if bead_field is not None else
                        bead_data,  # use original bead_field
                    peak_signal_adu=peak_signal_adu,
                    scattering_coeff=cal.scattering_coeff,
                    z_step_um=self.imaging.z_step_um,
                )
        else:
            lat_s, ax_s = self.psf_gen.psf_gaussian_sigmas()
        # Normalisation constant to counteract sum-normalised gaussian_filter
        C = self._psf_norm_constant(lat_s, ax_s)

        # ── 4. Scatter impulses with corrected amplitude ─────────────
        positions = bead_data.positions
        px = self.imaging.pixel_size_um
        zs = self.imaging.z_step_um

        ix = np.round(positions[:, 0] / px).astype(np.int32)
        iy = np.round(positions[:, 1] / px).astype(np.int32)
        iz = np.round(positions[:, 2] / zs).astype(np.int32)

        valid = (
            (ix >= 0) & (ix < nx) &
            (iy >= 0) & (iy < ny) &
            (iz >= 0) & (iz < nz)
        )
        ix_v, iy_v, iz_v = ix[valid], iy[valid], iz[valid]
        # Peak signal per bead × normalisation constant so after
        # gaussian_filter the centre pixel == peak_adu[bead]
        impulse_vals = bead_data.peak_adu[valid] * C

        impulse = np.zeros((nz, ny, nx), dtype=np.float64)
        np.add.at(impulse, (iz_v, iy_v, ix_v), impulse_vals)

        if progress_callback:
            progress_callback(0.30)

        # ── 5. PSF convolution (depth‑dependent Gaussian slabs) ──────
        volume = self._apply_psf_slabs(
            impulse, lat_s, ax_s,
            progress_callback=progress_callback,
        )

        if progress_callback:
            progress_callback(0.82)

        # ── 6. Background + noise ────────────────────────────────────
        volume += background_level
        volume = self._apply_noise(volume, read_noise_std, rng)

        # ── 7. Clip + quantise ───────────────────────────────────────
        max_val = 2 ** self.imaging.bit_depth - 1
        volume = np.clip(volume, 0, max_val).astype(np.uint16)

        if progress_callback:
            progress_callback(1.0)

        return volume, bead_data

    # ------------------------------------------------------------------
    # PSF application – depth‑dependent Gaussian slabs
    # ------------------------------------------------------------------
    def _apply_psf_slabs(
        self,
        impulse: np.ndarray,
        lat_sigma_px: float,
        axial_sigma_px: float,
        n_slabs: int = 8,
        progress_callback=None,
    ) -> np.ndarray:
        """
        Apply depth‑dependent PSF broadening by dividing Z into n_slabs.
        Each slab uses a Gaussian PSF whose σ increases with depth
        (aberration + scattering broadening).
        """
        from scipy.ndimage import gaussian_filter

        nz = impulse.shape[0]
        result = np.zeros_like(impulse)

        if nz <= 4 or n_slabs <= 1:
            blurred = gaussian_filter(impulse,
                sigma=[axial_sigma_px, lat_sigma_px, lat_sigma_px])
            return blurred

        slab_edges = np.linspace(0, nz, n_slabs + 1, dtype=int)
        depths_um = (slab_edges[:-1] + slab_edges[1:]) / 2.0 * self.imaging.z_step_um
        weight_total = np.zeros_like(impulse)

        for i, (z0, z1) in enumerate(zip(slab_edges[:-1], slab_edges[1:])):
            depth_um = depths_um[i]
            # Aberration broadening grows linearly with depth
            aberr = 1.0 + 0.015 * depth_um
            ls = lat_sigma_px * aberr
            az = axial_sigma_px * aberr

            pad = max(int(np.ceil(4.0 * az)), 2)
            z0p = max(0, z0 - pad)
            z1p = min(nz, z1 + pad)

            blurred_sub = gaussian_filter(
                impulse[z0p:z1p],
                sigma=[az, ls, ls],
            )

            # Triangular blend weight
            w = np.zeros(nz)
            w[z0:z1] = 1.0
            if z0 > 0:
                taper = min(pad, z0)
                w[z0 - taper:z0] = np.linspace(0, 1, taper)
            if z1 < nz:
                taper = min(pad, nz - z1)
                w[z1:z1 + taper] = np.linspace(1, 0, taper)
            w_sub = w[z0p:z1p, np.newaxis, np.newaxis]

            result[z0p:z1p] += blurred_sub * w_sub
            weight_total[z0p:z1p] += w_sub

            if progress_callback:
                progress_callback(0.30 + 0.52 * (i + 1) / n_slabs)

        nz_mask = weight_total > 0
        result[nz_mask] /= weight_total[nz_mask]
        return result

    # ------------------------------------------------------------------
    # Noise model
    # ------------------------------------------------------------------
    def _apply_noise(
        self,
        volume: np.ndarray,
        read_noise_std: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        positive = np.maximum(volume, 0)
        noisy = rng.poisson(positive).astype(np.float64)
        if read_noise_std > 0:
            noisy += rng.normal(0.0, read_noise_std, size=volume.shape)
        if self.imaging.scan_mode == "resonance":
            line_fluct = rng.normal(
                1.0, 0.02, size=(volume.shape[0], volume.shape[1], 1))
            noisy *= line_fluct
        return noisy

    # ------------------------------------------------------------------
    # Convenience: expected SNR for a bead at the surface
    # ------------------------------------------------------------------
    def expected_snr(
        self, peak_signal_adu: float, background_level: float, read_noise_std: float
    ) -> float:
        """SNR = (peak - bg) / sqrt(peak + read_noise²)."""
        sig = peak_signal_adu - background_level
        noise = np.sqrt(peak_signal_adu + read_noise_std ** 2)
        return sig / noise if noise > 0 else 0.0


# ---------------------------------------------------------------------------
# Post‑processing utilities (unchanged)
# ---------------------------------------------------------------------------
class PostProcessor:
    @staticmethod
    def gaussian_blur(volume: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(volume.astype(np.float64), sigma=sigma).astype(volume.dtype)

    @staticmethod
    def normalize(volume: np.ndarray) -> np.ndarray:
        v = volume.astype(np.float64)
        vmin, vmax = v.min(), v.max()
        if vmax > vmin:
            v = (v - vmin) / (vmax - vmin)
        return (v * np.iinfo(np.uint16).max).astype(np.uint16)

    @staticmethod
    def background_subtraction(volume: np.ndarray, method: str = "rolling_ball",
                                radius: int = 50) -> np.ndarray:
        from scipy.ndimage import median_filter, uniform_filter
        v = volume.astype(np.float64)
        bg = median_filter(v, size=radius) if method == "median" \
             else uniform_filter(v, size=radius)
        return np.clip(v - bg, 0, None).astype(volume.dtype)

    @staticmethod
    def denoise(volume: np.ndarray, method: str = "gaussian", **kwargs) -> np.ndarray:
        if method == "gaussian":
            return PostProcessor.gaussian_blur(volume, sigma=kwargs.get("sigma", 1.0))
        elif method == "median":
            from scipy.ndimage import median_filter
            return median_filter(volume, size=kwargs.get("size", 3)).astype(volume.dtype)
        return volume

    @staticmethod
    def threshold(volume: np.ndarray, method: str = "otsu") -> np.ndarray:
        v = volume.astype(np.float64)
        if method == "otsu":
            hist, bin_edges = np.histogram(v.ravel(), bins=256)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            total = hist.sum()
            current_max = 0.0
            threshold_val = 0.0
            sum_total = np.dot(bin_centers, hist)
            sum_bg, weight_bg = 0.0, 0
            for count, center in zip(hist, bin_centers):
                weight_bg += count
                if weight_bg == 0:
                    continue
                weight_fg = total - weight_bg
                if weight_fg == 0:
                    break
                sum_bg += count * center
                mean_bg = sum_bg / weight_bg
                mean_fg = (sum_total - sum_bg) / weight_fg
                variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
                if variance > current_max:
                    current_max = variance
                    threshold_val = center
        else:
            threshold_val = float(method)
        return (v > threshold_val).astype(np.uint16) * np.iinfo(np.uint16).max

    @staticmethod
    def deconvolve_richardson_lucy(volume: np.ndarray, psf: np.ndarray,
                                    iterations: int = 10) -> np.ndarray:
        from scipy.signal import fftconvolve
        v = np.maximum(volume.astype(np.float64), 1e-12)
        psf_norm = psf / psf.sum()
        psf_flip = psf_norm[::-1, ::-1, ::-1]  # flip all 3 axes for 3D
        estimate = v.copy()
        for _ in range(iterations):
            ratio = v / np.maximum(
                fftconvolve(estimate, psf_norm, mode="same"), 1e-12)
            estimate *= fftconvolve(ratio, psf_flip, mode="same")
        return np.clip(estimate, 0, np.iinfo(np.uint16).max).astype(np.uint16)
