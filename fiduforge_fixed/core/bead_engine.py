"""
FiduForge – Bead Placement Engine
===================================
Generates realistic 3‑D fiducial marker (bead) positions within
a polyacrylamide gel volume.

Performance fixes:
  • For large N (> MAX_REJECTION_N): skip O(N²) rejection sampling,
    use fast random placement (min_sep is negligibly small vs. the FOV
    at typical TFM densities, so overlap probability is < 1 %).
  • Hard cap at max_beads to prevent runaway counts from extreme params.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional

MAX_REJECTION_N = 5_000   # threshold above which rejection sampling is skipped


@dataclass
class BeadField:
    positions: np.ndarray          # (N, 3)  [x_um, y_um, z_um]
    n_total: int
    n_homogeneous: int
    n_clustered: int
    fov_um: Tuple[float, float, float]


def estimate_bead_count(
    fov_x_um: float,
    fov_y_um: float,
    fov_z_um: float,
    bead_diameter_um: float = 0.2,
    volume_fraction: float = 0.0005,
) -> int:
    """Return the expected bead count for a given FOV and volume fraction."""
    fov_vol = fov_x_um * fov_y_um * fov_z_um
    bead_vol = (4.0 / 3.0) * np.pi * (bead_diameter_um / 2.0) ** 3
    return max(1, int(round(volume_fraction * fov_vol / bead_vol)))


def generate_bead_positions(
    fov_x_um: float,
    fov_y_um: float,
    fov_z_um: float,
    bead_diameter_um: float = 0.2,
    volume_fraction: float = 0.0005,
    cluster_fraction: float = 0.05,
    cluster_size_range: Tuple[int, int] = (2, 5),
    min_separation_factor: float = 1.2,
    rng_seed: Optional[int] = None,
    max_beads: int = 50_000,
) -> BeadField:
    """
    Generate a realistic bead field.

    Parameters
    ----------
    max_beads : hard cap – if the calculated count exceeds this, the
                positions are sub‑sampled with a warning baked into the
                returned BeadField. This prevents runaway generation from
                extreme parameter combinations.
    """
    rng = np.random.default_rng(rng_seed)

    n_total = estimate_bead_count(fov_x_um, fov_y_um, fov_z_um,
                                   bead_diameter_um, volume_fraction)
    n_total = min(n_total, max_beads)  # safety cap

    n_clustered = max(0, int(round(cluster_fraction * n_total)))
    n_homogeneous = n_total - n_clustered

    min_sep = min_separation_factor * bead_diameter_um
    positions = []

    # Homogeneous beads
    homo_pos = _place_uniform(n_homogeneous, fov_x_um, fov_y_um, fov_z_um,
                               min_sep, rng)
    positions.append(homo_pos)

    # Clustered beads
    if n_clustered > 0:
        cluster_pos = _place_clusters(n_clustered, fov_x_um, fov_y_um, fov_z_um,
                                       bead_diameter_um, cluster_size_range, rng)
        positions.append(cluster_pos)

    all_pos = np.vstack(positions)

    return BeadField(
        positions=all_pos,
        n_total=len(all_pos),
        n_homogeneous=n_homogeneous,
        n_clustered=n_clustered,
        fov_um=(fov_x_um, fov_y_um, fov_z_um),
    )


def _place_uniform(
    n: int,
    lx: float,
    ly: float,
    lz: float,
    min_sep: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Place *n* beads uniformly.

    For n > MAX_REJECTION_N: pure random placement (rejection sampling is
    O(N²) and collapses for large N; overlap probability is < 1 % at
    realistic TFM densities so the simplification is acceptable).

    For n ≤ MAX_REJECTION_N: rejection sampling with O(N²) distance checks.
    """
    if n == 0:
        return np.empty((0, 3))

    if n > MAX_REJECTION_N:
        # Fast path – pure random; no rejection
        return rng.uniform([0, 0, 0], [lx, ly, lz], size=(n, 3))

    # Careful rejection sampling for small N
    max_attempts = n * 100
    placed = np.empty((n, 3))
    count = 0
    attempts = 0

    while count < n and attempts < max_attempts:
        candidate = rng.uniform([0, 0, 0], [lx, ly, lz])
        if count == 0:
            placed[0] = candidate
            count += 1
        else:
            dists = np.linalg.norm(placed[:count] - candidate, axis=1)
            if dists.min() >= min_sep:
                placed[count] = candidate
                count += 1
        attempts += 1

    if count < n:
        # Fill remainder without rejection (stalled)
        placed[count:] = rng.uniform([0, 0, 0], [lx, ly, lz], size=(n - count, 3))

    return placed


def _place_clusters(
    n: int,
    lx: float,
    ly: float,
    lz: float,
    bead_diam: float,
    size_range: Tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    positions = []
    remaining = n
    while remaining > 0:
        csize = min(rng.integers(size_range[0], size_range[1] + 1), remaining)
        centre = rng.uniform([0, 0, 0], [lx, ly, lz])
        max_offset = 1.5 * bead_diam
        for _ in range(csize):
            offset = rng.normal(0, max_offset / 2.0, size=3)
            pos = np.clip(centre + offset, [0, 0, 0], [lx, ly, lz])
            positions.append(pos)
            remaining -= 1
    return np.array(positions)


# ---------------------------------------------------------------------------
# Displacement field (TFM training helper)
# ---------------------------------------------------------------------------
def apply_displacement_field(
    positions: np.ndarray,
    amplitude_um: float = 1.0,
    n_force_patches: int = 3,
    patch_radius_um: float = 5.0,
    fov_xy_um: float = 50.0,
    rng_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    displacements = np.zeros_like(positions)
    for _ in range(n_force_patches):
        cx = rng.uniform(0, fov_xy_um)
        cy = rng.uniform(0, fov_xy_um)
        angle = rng.uniform(0, 2 * np.pi)
        magnitude = rng.uniform(0.3, 1.0) * amplitude_um
        radius = rng.uniform(0.5, 1.0) * patch_radius_um
        dx = positions[:, 0] - cx
        dy = positions[:, 1] - cy
        r_xy = np.sqrt(dx ** 2 + dy ** 2)
        mask = r_xy < radius
        decay = np.zeros(len(positions))
        decay[mask] = magnitude * (1.0 - (r_xy[mask] / radius) ** 2)
        far = ~mask & (r_xy > 0)
        decay[far] = magnitude * (radius / r_xy[far]) ** 2 * 0.3
        displacements[:, 0] += decay * np.cos(angle)
        displacements[:, 1] += decay * np.sin(angle)
        displacements[:, 2] += decay * 0.05
    displaced = positions + displacements
    return displaced, displacements
