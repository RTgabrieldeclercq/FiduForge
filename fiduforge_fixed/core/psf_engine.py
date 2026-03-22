"""
FiduForge – Point Spread Function (PSF) Engine
================================================
Physically‑accurate 3‑D PSF generation for inverted point‑scanning
fluorescence confocal microscopy on a Nikon Ti‑2 Eclipse with
AX / NSPARC detectors.

Physics modelled
-----------------
* Scalar diffraction – Born & Wolf model for excitation PSF_ex
* Detection PSF_em  – same model at emission wavelength
* Effective confocal PSF_eff = PSF_ex · (PSF_em ⊗ PH)
  where PH is the pinhole function (Airy unit)
* NSPARC / ISM mode  – pixel reassignment with 5×5 SPPC array,
  effective PSF_eff per pixel with peak‑shift correction
* Depth‑dependent spherical aberration through refractive‑index
  mismatch (glass → gel → medium)
* Light scattering / attenuation through polyacrylamide gel
  (Beer‑Lambert exponential decay with depth)
* Galvano vs resonance scanner pixel dwell‑time noise model
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Physical constants & helpers
# ---------------------------------------------------------------------------
def _airy_radius(wavelength_um: float, NA: float) -> float:
    return 0.61 * wavelength_um / NA


def _airy_unit(wavelength_um: float, NA: float) -> float:
    return 1.22 * wavelength_um / NA


# ---------------------------------------------------------------------------
# Data‑classes for microscope / imaging / gel configuration
# ---------------------------------------------------------------------------
@dataclass
class MicroscopeConfig:
    """Parameters of the objective & optical path."""
    objective_mag: float = 60.0
    NA: float = 1.42
    n_immersion: float = 1.515
    n_gel: float = 1.34
    n_medium: float = 1.337
    excitation_wavelength_um: float = 0.488
    emission_wavelength_um: float = 0.525
    pinhole_AU: float = 1.0
    detector_mode: str = "standard"   # "standard" | "nsparc"
    nsparc_array_size: int = 5


@dataclass
class ImagingConfig:
    """Acquisition / scanning parameters."""
    pixel_count_xy: int = 512
    pixel_size_um: float = 0.1
    z_step_um: float = 0.3
    n_z_slices: int = 50             # legacy field – overridden by gel thickness
    scan_mode: str = "galvano"
    dwell_time_us: float = 2.0
    line_average: int = 1
    bit_depth: int = 16


@dataclass
class GelConfig:
    """Traction force microscopy gel / bead parameters."""
    gel_thickness_um: float = 80.0
    bead_diameter_um: float = 0.2
    bead_concentration: float = 0.0005   # volume fraction (~0.05 %) – realistic TFM
    cluster_fraction: float = 0.05
    cluster_size_range: Tuple[int, int] = (2, 5)
    scattering_coeff: float = 0.5


# ---------------------------------------------------------------------------
# PSF computation
# ---------------------------------------------------------------------------
class PSFGenerator:
    """
    Generate physically motivated 3‑D point spread functions.

    _born_wolf_psf_slice is fully vectorised with NumPy broadcasting –
    no Python loops over integration points.
    """

    def __init__(self, micro: MicroscopeConfig, imaging: ImagingConfig):
        self.micro = micro
        self.imaging = imaging

    def _lateral_grid(self, n_pixels: int, pixel_size_um: float):
        half = n_pixels // 2
        coords = (np.arange(n_pixels) - half) * pixel_size_um
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        return xx, yy

    def _born_wolf_psf_slice(
        self,
        wavelength_um: float,
        defocus_um: float,
        n_pixels: int,
        pixel_size_um: float,
        n_medium: float,
        NA: float,
        n_integration: int = 64,
    ) -> np.ndarray:
        """
        Fully‑vectorised Born & Wolf scalar PSF slice via Debye integral.

        All n_integration theta values are computed simultaneously using
        NumPy broadcasting – no Python for‑loop over theta.
        """
        k = 2.0 * np.pi * n_medium / wavelength_um
        alpha = np.arcsin(min(NA / n_medium, 1.0 - 1e-9))

        xx, yy = self._lateral_grid(n_pixels, pixel_size_um)
        rr = np.sqrt(xx ** 2 + yy ** 2)  # (H, W)

        # Integration variable θ from 0 to α  →  shape (T,)
        theta = np.linspace(0, alpha, n_integration)
        sin_t = np.sin(theta)   # (T,)
        cos_t = np.cos(theta)   # (T,)

        # Bessel argument: shape (T, H, W)
        bessel_arg = k * rr[np.newaxis] * sin_t[:, np.newaxis, np.newaxis]

        # J_0 – use scipy if available (fast UFUNC), else Abramowitz & Stegun
        try:
            from scipy.special import j0 as scipy_j0
            j0 = scipy_j0(bessel_arg)
        except ImportError:
            j0 = self._j0_approx(bessel_arg)

        # Phase term: shape (T, 1, 1) for broadcast
        phase = (k * defocus_um * cos_t)[:, np.newaxis, np.newaxis]

        # Integrand: weight(T) × J0(T,H,W) × exp(i·phase(T))
        weight = (np.sqrt(cos_t) * sin_t)[:, np.newaxis, np.newaxis]
        integrand = weight * j0 * np.exp(1j * phase)  # (T, H, W)

        # Trapezoidal integration along theta axis
        try:
            amplitude = np.trapezoid(integrand, theta, axis=0)   # NumPy ≥ 2.0
        except AttributeError:
            amplitude = np.trapz(integrand, theta, axis=0)       # NumPy < 2.0

        intensity = np.abs(amplitude) ** 2
        peak = intensity.max()
        if peak > 0:
            intensity /= peak
        return intensity.astype(np.float32)

    @staticmethod
    def _j0_approx(x: np.ndarray) -> np.ndarray:
        """Bessel J_0 rational approximation (Abramowitz & Stegun)."""
        out = np.empty_like(x, dtype=np.float64)
        small = np.abs(x) <= 3.0
        t = (x[small] / 3.0) ** 2
        out[small] = (
            1 - 2.2499997*t + 1.2656208*t**2 - 0.3163866*t**3
            + 0.0444479*t**4 - 0.0039444*t**5 + 0.0002100*t**6
        )
        big = ~small
        t2 = 3.0 / x[big]
        theta0 = (x[big] - 0.78539816 - 0.04166397*t2 - 0.00003954*t2**2
                  + 0.00262573*t2**3 - 0.00054125*t2**4
                  - 0.00029333*t2**5 + 0.00013558*t2**6)
        f0 = (0.79788456 - 0.00000077*t2 - 0.00552740*t2**2 - 0.00009512*t2**3
              + 0.00137237*t2**4 - 0.00072805*t2**5 + 0.00014476*t2**6)
        out[big] = f0 / np.sqrt(x[big]) * np.cos(theta0)
        return out

    def _aberration_phase(self, depth_um: float) -> float:
        alpha = np.arcsin(min(self.micro.NA / self.micro.n_immersion, 1.0 - 1e-9))
        opd = depth_um * (self.micro.n_gel - self.micro.n_immersion * np.cos(alpha))
        return opd / self.micro.excitation_wavelength_um

    def _scattering_factor(self, depth_um: float, mu_s: float) -> float:
        return np.exp(-mu_s * depth_um)

    def _pinhole_kernel(self, n_pixels: int, pixel_size_um: float) -> np.ndarray:
        au_um = _airy_unit(self.micro.emission_wavelength_um, self.micro.NA)
        pinhole_radius_um = 0.5 * self.micro.pinhole_AU * au_um
        sigma = max(pinhole_radius_um / 2.35, 1e-6)
        xx, yy = self._lateral_grid(n_pixels, pixel_size_um)
        rr2 = xx ** 2 + yy ** 2
        kernel = np.exp(-rr2 / (2 * sigma ** 2))
        kernel /= kernel.sum()
        return kernel

    def confocal_psf_slice(
        self,
        z_focus_um: float,
        depth_in_gel_um: float = 0.0,
        scattering_coeff: float = 0.0,
        psf_size_px: int = 32,
    ) -> np.ndarray:
        """
        Compute a single confocal PSF slice (vectorised Born & Wolf).
        PSF_eff = PSF_ex(z) · [PSF_em(z) ⊗ PH]
        """
        px = self.imaging.pixel_size_um

        psf_ex = self._born_wolf_psf_slice(
            self.micro.excitation_wavelength_um, z_focus_um,
            psf_size_px, px, self.micro.n_immersion, self.micro.NA,
        )
        psf_em = self._born_wolf_psf_slice(
            self.micro.emission_wavelength_um, z_focus_um,
            psf_size_px, px, self.micro.n_immersion, self.micro.NA,
        )
        pinhole = self._pinhole_kernel(psf_size_px, px)
        from scipy.signal import fftconvolve
        psf_em_ph = fftconvolve(psf_em.astype(np.float64),
                                 pinhole.astype(np.float64), mode="same")
        psf_eff = psf_ex.astype(np.float64) * psf_em_ph

        if self.micro.detector_mode == "nsparc":
            psf_eff = self._apply_nsparc_reassignment(psf_eff, psf_size_px, px)

        aberration_waves = self._aberration_phase(depth_in_gel_um)
        if abs(aberration_waves) > 0.05:
            from scipy.ndimage import gaussian_filter
            sigma_aberr = abs(aberration_waves) * 0.1
            psf_eff = gaussian_filter(psf_eff, sigma=sigma_aberr)

        atten = self._scattering_factor(depth_in_gel_um, scattering_coeff)
        psf_eff *= atten

        peak = psf_eff.max()
        if peak > 0:
            psf_eff /= peak
        return psf_eff.astype(np.float32)

    def _apply_nsparc_reassignment(
        self, psf: np.ndarray, n_px: int, pixel_size_um: float
    ) -> np.ndarray:
        from scipy.ndimage import shift as ndi_shift
        n_det = self.micro.nsparc_array_size
        au_um = _airy_unit(self.micro.emission_wavelength_um, self.micro.NA)
        det_pitch_um = (1.0 / n_det) * au_um
        accumulated = np.zeros_like(psf)
        half = n_det // 2
        for iy in range(n_det):
            for ix in range(n_det):
                dx_um = (ix - half) * det_pitch_um
                dy_um = (iy - half) * det_pitch_um
                shift_px = np.array([
                    -dy_um / (2.0 * pixel_size_um),
                    -dx_um / (2.0 * pixel_size_um),
                ])
                shifted = ndi_shift(psf, shift_px, order=1, mode="constant")
                accumulated += shifted
        peak = accumulated.max()
        if peak > 0:
            accumulated /= peak
        return accumulated

    def psf_gaussian_sigmas(self) -> Tuple[float, float]:
        """
        Return (lateral_sigma_px, axial_sigma_px) for a Gaussian PSF
        approximation derived from the microscope parameters.
        Used by the fast volume generator.
        """
        # Lateral: Abbe resolution limit → σ = 0.21λ/NA
        lat_um = 0.21 * self.micro.emission_wavelength_um / self.micro.NA
        # NSPARC gives ~1.3× resolution improvement
        if self.micro.detector_mode == "nsparc":
            lat_um /= 1.3
        lat_px = lat_um / self.imaging.pixel_size_um

        # Axial: Born & Wolf axial FWHM → σ = axial_fwhm/2.35
        axial_fwhm_um = (2.0 * self.micro.emission_wavelength_um
                         * self.micro.n_immersion / self.micro.NA ** 2)
        axial_px = (axial_fwhm_um / 2.35) / self.imaging.z_step_um

        return float(lat_px), float(axial_px)

    def generate_3d_psf(
        self,
        depth_in_gel_um: float = 0.0,
        scattering_coeff: float = 0.0,
        psf_size_px: int = 32,
    ) -> np.ndarray:
        """Full 3‑D confocal PSF volume for visualisation."""
        nz = self.imaging.n_z_slices
        z_positions = (np.arange(nz) - nz // 2) * self.imaging.z_step_um
        volume = np.zeros((nz, psf_size_px, psf_size_px), dtype=np.float32)
        for i, z in enumerate(z_positions):
            volume[i] = self.confocal_psf_slice(
                z, depth_in_gel_um, scattering_coeff, psf_size_px)
        return volume
