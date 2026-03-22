"""
FiduForge – ML Particle Tracking Velocimetry (PTV) Module  v0.3
=================================================================
Deep learning–based 3‑D bead detection and tracking engine,
incorporating architectural principles from:

  • Nehme et al. 2020 (Nature Methods) – DeepSTORM3D:
    - Multiscale context aggregation via dilated convolutions
    - Differentiable physical simulation layer for in‑silico training
    - 3‑D vacancy‑grid output with post‑processing pipeline
      (thresholding → local‑maximum finding → local averaging)
    - Jaccard index evaluation with Hungarian‑algorithm matching
    - End‑to‑end co‑design of encoding (PSF) and decoding (CNN)

  • Kratz et al. 2023 – ML‑enhanced TFM (synthetic training data)
  • Hazlett et al. 2020 – Topology‑based single‑particle tracking

Adaptation for FiduForge
-------------------------
DeepSTORM3D operates in a 2‑D → 3‑D regime (engineered PSF
encodes depth into a single camera frame).  FiduForge operates
on confocal volumetric stacks (3‑D input → 3‑D detection grid),
so we adapt the architecture to:
  • Accept a 3‑D volumetric patch (or full volume)
  • Use 3‑D dilated convolutions for context aggregation
  • Output a high‑resolution 3‑D vacancy grid
  • Apply the same post‑processing pipeline

Training modes (per FiduForge spec):
  1. User‑defined training – user clicks to mark centroids manually
  2. User‑verified training – model predicts, user corrects with
     left/middle/right mouse clicks
  3. Simulation‑based training – leverage Part 1 synthetic generator
     for arbitrarily large datasets with known ground truth
     (key insight from DeepSTORM3D: "it is possible to build a
     robust network entirely in silico")

v0.3 enhancements (post‑audit recommendations)
------------------------------------------------
  • Validation split: held‑out synthetic batch evaluated every epoch
    to detect over‑fitting; val_loss logged alongside training loss
  • LR warmup: linear warmup over first `warmup_epochs` followed by
    cosine annealing — stabilises early training gradients
  • Data augmentation: random 3‑D flips, 90° rotations, and
    intensity jitter applied on‑the‑fly during training
  • BatchNorm momentum reduced from 0.1 → 0.01 for small batches
  • Optional Z‑axis upsampling via 3‑D PixelShuffle (full‑volume
    mode) for improved axial localisation precision
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import json
import os


# ═══════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════
@dataclass
class BeadAnnotation:
    """A single annotated bead centroid with status."""
    x: float      # sub‑pixel X position
    y: float      # sub‑pixel Y position
    z: float      # sub‑pixel Z position
    status: str = "confirmed"  # "confirmed" | "false_positive" | "inaccurate" | "missed"
    confidence: float = 1.0


@dataclass
class TrainingDataset:
    """Collection of annotated volumes for training."""
    volumes: List[np.ndarray] = field(default_factory=list)
    annotations: List[List[BeadAnnotation]] = field(default_factory=list)
    parameter_list_name: str = ""

    def add_sample(self, volume: np.ndarray, annots: List[BeadAnnotation]):
        self.volumes.append(volume)
        self.annotations.append(annots)

    def __len__(self):
        return len(self.volumes)


@dataclass
class LocalizationResult:
    """Output of the detection pipeline."""
    positions: List[Tuple[float, float, float]]  # (x, y, z) centroids
    confidences: List[float]
    vacancy_grid: Optional[np.ndarray] = None    # raw 3D output grid


# ═══════════════════════════════════════════════════════════════════
# Evaluation metrics  (DeepSTORM3D §Supplementary Note 6)
# ═══════════════════════════════════════════════════════════════════
def jaccard_index(
    pred: List[Tuple[float, float, float]],
    gt: List[Tuple[float, float, float]],
    threshold_px: float = 3.0,
) -> Tuple[float, float, float, List[Tuple[int, int]]]:
    """
    Compute the Jaccard index between predicted and ground‑truth
    localizations, following the SMLM challenge protocol used in
    DeepSTORM3D.

    Matching uses the Hungarian algorithm with a distance threshold.

    Jaccard = TP / (TP + FP + FN)

    Parameters
    ----------
    pred       : list of (x, y, z) predicted positions
    gt         : list of (x, y, z) ground‑truth positions
    threshold_px : maximum matching distance (pixels)

    Returns
    -------
    (jaccard, precision, recall, matches)
    where matches is a list of (gt_idx, pred_idx) pairs
    """
    if len(pred) == 0 and len(gt) == 0:
        return 1.0, 1.0, 1.0, []
    if len(pred) == 0:
        # No predictions: precision undefined (0 by convention), recall = 0
        return 0.0, 1.0, 0.0, []  # precision=1 (no false positives), recall=0
    if len(gt) == 0:
        # No ground truth: precision = 0 (all are false positives), recall undefined
        return 0.0, 0.0, 1.0, []  # precision=0, recall=1 (no misses)

    pred_arr = np.array(pred)
    gt_arr = np.array(gt)

    # Cost matrix: pairwise Euclidean distances
    # shape: (n_gt, n_pred)
    diff = gt_arr[:, np.newaxis, :] - pred_arr[np.newaxis, :, :]
    cost = np.sqrt((diff ** 2).sum(axis=2))

    # Apply threshold: unmatched pairs get very high cost
    cost_thresholded = cost.copy()
    cost_thresholded[cost_thresholded > threshold_px] = 1e6

    # Hungarian algorithm assignment
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_thresholded)
    except ImportError:
        # Greedy fallback
        row_ind, col_ind = _greedy_assignment(cost_thresholded)

    # Count true positives (matched within threshold)
    matches = []
    tp = 0
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= threshold_px:
            tp += 1
            matches.append((int(r), int(c)))

    fp = len(pred) - tp
    fn = len(gt) - tp

    jaccard = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return jaccard, precision, recall, matches


def localization_rmse(
    pred: List[Tuple[float, float, float]],
    gt: List[Tuple[float, float, float]],
    matches: List[Tuple[int, int]],
) -> Tuple[float, float]:
    """
    Compute lateral and axial RMSE for matched localizations.

    Returns (lateral_rmse, axial_rmse) in same units as input.
    """
    if len(matches) == 0:
        return float('inf'), float('inf')

    pred_arr = np.array(pred)
    gt_arr = np.array(gt)

    lateral_sq = []
    axial_sq = []
    for gi, pi in matches:
        dx = pred_arr[pi, 0] - gt_arr[gi, 0]
        dy = pred_arr[pi, 1] - gt_arr[gi, 1]
        dz = pred_arr[pi, 2] - gt_arr[gi, 2]
        lateral_sq.append(dx ** 2 + dy ** 2)
        axial_sq.append(dz ** 2)

    lateral_rmse = np.sqrt(np.mean(lateral_sq))
    axial_rmse = np.sqrt(np.mean(axial_sq))
    return lateral_rmse, axial_rmse


def _greedy_assignment(cost: np.ndarray):
    """Greedy nearest‑neighbour assignment fallback."""
    n_rows, n_cols = cost.shape
    row_ind, col_ind = [], []
    used_cols = set()
    flat = [(cost[r, c], r, c) for r in range(n_rows) for c in range(n_cols)]
    flat.sort()
    used_rows = set()
    for _, r, c in flat:
        if r not in used_rows and c not in used_cols:
            row_ind.append(r)
            col_ind.append(c)
            used_rows.add(r)
            used_cols.add(c)
    return np.array(row_ind, dtype=np.intp), np.array(col_ind, dtype=np.intp)


# ═══════════════════════════════════════════════════════════════════
# DeepSTORM3D‑inspired CNN architecture  (adapted for 3‑D input)
# ═══════════════════════════════════════════════════════════════════
def _build_deepstorm3d_model(
    upsampling_factor: int = 2,
    base_filters: int = 32,
    upsample_z: bool = False,
    z_factor: int = 2,
):
    """
    Build a DeepSTORM3D‑inspired localization network adapted for
    3‑D volumetric input (confocal stack → 3‑D vacancy grid).

    Architecture (following Nehme et al. 2020, Supplementary Note 2):
    ─────────────────────────────────────────────────────────────────
    Module 1 – Multiscale Context Aggregation
        Series of 3‑D dilated convolutions with exponentially
        increasing dilation rates (1, 2, 4, 8, 16).  Each layer
        has a growing receptive field without losing spatial
        resolution (no pooling / strided convolutions).

    Module 2 – Upsampling
        Sub‑voxel convolution (pixel‑shuffle in 3‑D) to increase
        the output grid resolution by `upsampling_factor` in XY.
        This produces the high‑resolution vacancy grid.

    Module 3 – Refinement
        Additional convolution layers that refine the depth and
        lateral position of the emitters and output the predicted
        vacancy grid.

    Returns a PyTorch nn.Module or None if torch unavailable.
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return None

    class PixelShuffle3D(nn.Module):
        """
        3‑D extension of PyTorch PixelShuffle.
        Rearranges (B, C·r², D, H, W) → (B, C, D, H·r, W·r)
        for XY‑only upsampling (Z is kept unchanged).
        """
        def __init__(self, upscale_xy: int = 2):
            super().__init__()
            self.r = upscale_xy

        def forward(self, x):
            B, C, D, H, W = x.shape
            r = self.r
            assert C % (r * r) == 0, f"Channels {C} must be divisible by {r*r}"
            c_out = C // (r * r)
            x = x.view(B, c_out, r, r, D, H, W)
            x = x.permute(0, 1, 4, 5, 2, 6, 3)  # (B, c_out, D, H, r, W, r)
            x = x.contiguous().view(B, c_out, D, H * r, W * r)
            return x

    class DilatedConvBlock3D(nn.Module):
        """
        Single dilated convolution block:
        Conv3D(dilation=d) → BatchNorm(momentum=0.01) → ReLU

        Maintains spatial resolution via padding = dilation.
        The growing dilation rates provide an exponentially
        increasing receptive field without downsampling—the
        key idea behind the DeepSTORM3D context aggregation.

        v0.3: BN momentum reduced from default 0.1 → 0.01 to
        stabilise running statistics with small batch sizes (4–8).
        """
        def __init__(self, in_ch, out_ch, dilation=1, bn_momentum=0.01):
            super().__init__()
            self.conv = nn.Conv3d(
                in_ch, out_ch,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            )
            self.bn = nn.BatchNorm3d(out_ch, momentum=bn_momentum)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class ContextAggregation(nn.Module):
        """
        Module 1: Multiscale context aggregation via dilated convolutions.

        A chain of dilated convolutions with dilation rates [1, 2, 4, 8, 16]
        that builds a large receptive field while preserving full spatial
        resolution.  All intermediate feature maps are concatenated
        (DenseNet‑style) then compressed via 1×1×1 convolution.

        DenseNet connectivity: each block receives the concatenation of
        the original input AND all previous block outputs, so information
        from all scales is available at every stage.
        """
        def __init__(self, in_ch=1, base_f=32):
            super().__init__()
            self.dilations = [1, 2, 4, 8, 16]
            self.blocks = nn.ModuleList()

            # DenseNet‑style: block i receives (in_ch + i * base_f) channels
            current_ch = in_ch
            for i, d in enumerate(self.dilations):
                self.blocks.append(DilatedConvBlock3D(current_ch, base_f, dilation=d))
                current_ch += base_f  # accumulate channels for next block

            # 1×1×1 conv to compress concatenated multi‑scale features
            # Total channels = in_ch + base_f * len(dilations)
            self.compress = nn.Sequential(
                nn.Conv3d(current_ch, base_f * 2, 1),
                nn.BatchNorm3d(base_f * 2, momentum=0.01),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            h = x
            for block in self.blocks:
                out = block(h)
                # DenseNet: concatenate input with output for next block
                h = torch.cat([h, out], dim=1)
            # h now contains [input, feat_d1, feat_d2, feat_d4, feat_d8, feat_d16]
            return self.compress(h)

    class UpsamplingModule(nn.Module):
        """
        Module 2: Sub‑voxel upsampling.

        Increases resolution by `factor` using learnable 3‑D pixel shuffle.
        This produces a finer output vacancy grid than the input, following
        the DeepSTORM3D strategy of outputting a high‑resolution 3D grid.

        v0.3 enhancement (Rec 5): optional Z‑axis upsampling.
        When `upsample_z=True`, the module additionally upsamples the
        axial dimension by `z_factor` using learned transposed convolution
        + interpolation.  Useful for confocal data where z‑step is
        typically 2–3× the lateral pixel size, so axial localisation
        benefits from a finer output grid.
        """
        def __init__(self, in_ch, factor=2, upsample_z=False, z_factor=2):
            super().__init__()
            expand_ch = in_ch * factor * factor
            self.conv = nn.Conv3d(in_ch, expand_ch, kernel_size=3, padding=1)
            self.shuffle = PixelShuffle3D(upscale_xy=factor)
            self.bn = nn.BatchNorm3d(in_ch, momentum=0.01)
            self.relu = nn.ReLU(inplace=True)

            # Optional Z‑axis upsampling via learned transposed convolution
            self.upsample_z = upsample_z
            self.z_factor = z_factor
            if upsample_z and z_factor > 1:
                self.z_up = nn.Sequential(
                    nn.ConvTranspose3d(
                        in_ch, in_ch,
                        kernel_size=(z_factor, 1, 1),
                        stride=(z_factor, 1, 1),
                        bias=False,
                    ),
                    nn.BatchNorm3d(in_ch, momentum=0.01),
                    nn.ReLU(inplace=True),
                )

        def forward(self, x):
            h = self.relu(self.bn(self.shuffle(self.conv(x))))
            if self.upsample_z and self.z_factor > 1:
                h = self.z_up(h)
            return h

    class RefinementModule(nn.Module):
        """
        Module 3: Output refinement.

        Two additional conv layers refine the vacancy grid.
        Two output heads:
          - Detection head: single‑channel probability map (sigmoid)
            where each voxel value ∈ [0,1] indicates bead presence
          - Offset head: 3‑channel sub‑voxel centroid offsets (Δx,Δy,Δz)
        """
        def __init__(self, in_ch, mid_ch=32, dropout_p=0.1):
            super().__init__()
            self.refine = nn.Sequential(
                nn.Conv3d(in_ch, mid_ch, 3, padding=1),
                nn.BatchNorm3d(mid_ch, momentum=0.01),
                nn.ReLU(inplace=True),
                nn.Dropout3d(p=dropout_p),  # regularisation (Kratz 2023: 10%)
                nn.Conv3d(mid_ch, mid_ch, 3, padding=1),
                nn.BatchNorm3d(mid_ch, momentum=0.01),
                nn.ReLU(inplace=True),
            )
            self.detection_head = nn.Conv3d(mid_ch, 1, 1)
            self.offset_head = nn.Conv3d(mid_ch, 3, 1)

        def forward(self, x):
            h = self.refine(x)
            # Return raw logits for detection head — sigmoid is applied:
            #   • During training: inside BCEWithLogits loss (numerically stable)
            #   • During inference: explicitly in detect_ml() before post‑processing
            # This avoids the double‑sigmoid bug where torch.sigmoid() here
            # + F.binary_cross_entropy_with_logits() in the loss would compute
            # BCE(sigmoid(sigmoid(logits)), target) — severely distorting gradients.
            detection_logits = self.detection_head(h)
            offsets = self.offset_head(h)  # raw sub‑voxel offsets
            return detection_logits, offsets

    class FiduForgeNet(nn.Module):
        """
        FiduForge Localization Network  v0.3
        ═════════════════════════════════════
        DeepSTORM3D‑inspired architecture adapted for 3‑D confocal
        volumetric bead detection in TFM datasets.

        Input:  (B, 1, D, H, W)  – normalised 3‑D volumetric patch
        Output: detection  (B, 1, D', H·r, W·r) – vacancy grid logits
                offsets    (B, 3, D', H·r, W·r) – sub‑voxel (Δx,Δy,Δz)
                where D' = D·z_factor if upsample_z else D

        Architecture:
        ┌──────────────────────────────────────────────┐
        │  Module 1: Context Aggregation               │
        │  5× dilated conv3d (d=1,2,4,8,16)            │
        │  DenseNet‑style concat → 1×1 compress        │
        │  BN momentum = 0.01 (v0.3)                   │
        ├──────────────────────────────────────────────┤
        │  Module 2: Upsampling                        │
        │  3‑D PixelShuffle (r× in XY)                 │
        │  + optional Z transposed conv (v0.3)         │
        ├──────────────────────────────────────────────┤
        │  Module 3: Refinement                        │
        │  Conv3D × 2 + Dropout3d(10%)                 │
        │  → detection head (logits)                   │
        │  → offset head (linear)                      │
        └──────────────────────────────────────────────┘
        """
        def __init__(self, upsampling_factor=2, base_filters=32,
                     upsample_z=False, z_factor=2):
            super().__init__()
            self.context = ContextAggregation(in_ch=1, base_f=base_filters)
            out_context = base_filters * 2

            self.upsample_z = upsample_z
            self.z_factor = z_factor if upsample_z else 1

            if upsampling_factor > 1 or upsample_z:
                self.upsample = UpsamplingModule(
                    out_context, factor=max(upsampling_factor, 1),
                    upsample_z=upsample_z, z_factor=z_factor)
                out_up = out_context
            else:
                self.upsample = nn.Identity()
                out_up = out_context

            self.refine = RefinementModule(out_up, mid_ch=base_filters)
            self.upsampling_factor = upsampling_factor

        def forward(self, x):
            # Module 1: multiscale context aggregation
            ctx = self.context(x)
            # Module 2: upsampling to finer grid
            up = self.upsample(ctx)
            # Module 3: refinement → detection + offsets
            detection, offsets = self.refine(up)
            return detection, offsets

    return FiduForgeNet(
        upsampling_factor=upsampling_factor,
        base_filters=base_filters,
        upsample_z=upsample_z,
        z_factor=z_factor,
    )


# ═══════════════════════════════════════════════════════════════════
# Differentiable Physical Simulation Layer
# (DeepSTORM3D §Supplementary Note 3)
# ═══════════════════════════════════════════════════════════════════
def _build_physics_layer():
    """
    Differentiable physical simulation layer that generates
    synthetic confocal images from 3‑D bead positions.

    In DeepSTORM3D this layer encodes 3‑D point sources into
    their 2‑D camera image via a parameterised phase mask.

    For FiduForge (confocal) we encode 3‑D bead positions into
    a 3‑D volumetric image via the confocal PSF model, enabling:
      1. Fully differentiable training‑data generation
      2. Backpropagation through the imaging model
      3. Potential end‑to‑end optimisation of imaging parameters

    This is the key enabler for building a robust network
    entirely in silico.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None

    class ConfocalPhysicsLayer(nn.Module):
        """
        Differentiable confocal image formation model.

        Given bead positions and intensities, generates the expected
        confocal volume by convolving point sources with a (possibly
        learnable) Gaussian PSF kernel and adding noise.

        Parameters
        ----------
        psf_sigma_xy : float – lateral PSF width (σ, pixels)
        psf_sigma_z  : float – axial PSF width (σ, pixels)
        learnable_psf : bool – if True, PSF params are optimised
                        jointly with the CNN (co‑design mode)
        """
        def __init__(
            self,
            psf_sigma_xy: float = 1.5,
            psf_sigma_z: float = 2.5,
            volume_shape: tuple = (32, 64, 64),
            learnable_psf: bool = False,
        ):
            super().__init__()
            self.volume_shape = volume_shape

            if learnable_psf:
                self.log_sigma_xy = nn.Parameter(
                    torch.tensor(np.log(psf_sigma_xy), dtype=torch.float32))
                self.log_sigma_z = nn.Parameter(
                    torch.tensor(np.log(psf_sigma_z), dtype=torch.float32))
            else:
                self.register_buffer('log_sigma_xy',
                    torch.tensor(np.log(psf_sigma_xy), dtype=torch.float32))
                self.register_buffer('log_sigma_z',
                    torch.tensor(np.log(psf_sigma_z), dtype=torch.float32))

        @property
        def sigma_xy(self):
            return torch.exp(self.log_sigma_xy)

        @property
        def sigma_z(self):
            return torch.exp(self.log_sigma_z)

        def forward(self, positions, intensities, background=0.0):
            """
            Render a volume from bead positions (vectorised).

            positions   : (N, 3) tensor of (x, y, z) in voxel units
            intensities : (N,) tensor of bead intensities
            background  : scalar background level

            Returns (1, 1, D, H, W) tensor.
            """
            D, H, W = self.volume_shape
            device = positions.device
            N = positions.shape[0]

            if N == 0:
                return torch.full(
                    (1, 1, D, H, W), background,
                    device=device, dtype=torch.float32)

            zz = torch.arange(D, device=device, dtype=torch.float32)
            yy = torch.arange(H, device=device, dtype=torch.float32)
            xx = torch.arange(W, device=device, dtype=torch.float32)
            # Grid: each (D, H, W)
            grid_z, grid_y, grid_x = torch.meshgrid(zz, yy, xx, indexing='ij')

            sx, sz = self.sigma_xy, self.sigma_z

            # Vectorise over all beads:
            # positions: (N, 3) → px(N,1,1,1), py(N,1,1,1), pz(N,1,1,1)
            px = positions[:, 0].view(N, 1, 1, 1)
            py = positions[:, 1].view(N, 1, 1, 1)
            pz = positions[:, 2].view(N, 1, 1, 1)
            ints = intensities.view(N, 1, 1, 1)

            # grid_x: (D, H, W) broadcast with (N, 1, 1, 1) → (N, D, H, W)
            gauss = ints * torch.exp(
                -0.5 * (((grid_x - px) / sx) ** 2 +
                        ((grid_y - py) / sx) ** 2 +
                        ((grid_z - pz) / sz) ** 2))

            # Sum over beads and add background
            volume = gauss.sum(dim=0, keepdim=True).unsqueeze(0) + background
            return volume

    return ConfocalPhysicsLayer


# ═══════════════════════════════════════════════════════════════════
# Loss function  (DeepSTORM3D §Supplementary Note 4.2)
# ═══════════════════════════════════════════════════════════════════
def _build_loss_function():
    """
    Combined loss for training the localization network.

    Two components following DeepSTORM3D:
    1. Weighted binary cross‑entropy for the detection grid
       (weighted to handle extreme class imbalance: beads are sparse)
    2. Smooth L1 loss on sub‑voxel offsets (only at true bead locations)
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        return None

    class LocalizationLoss(nn.Module):
        """
        L = α · BCE_weighted(det_pred, det_target)
          + β · SmoothL1(offset_pred, offset_target)  [at bead locations only]

        The weighted BCE upweights positive voxels (bead centres) to
        counteract the extreme class imbalance in the vacancy grid.
        """
        def __init__(self, alpha=1.0, beta=0.5, pos_weight=50.0):
            super().__init__()
            self.alpha = alpha
            self.beta = beta
            self.pos_weight = pos_weight

        def forward(self, det_pred, det_target, off_pred, off_target):
            # Weighted BCE for detection
            pw = torch.tensor([self.pos_weight], device=det_pred.device)
            bce = F.binary_cross_entropy_with_logits(
                det_pred.clamp(-10, 10),
                det_target,
                pos_weight=pw,
                reduction='mean')

            # Smooth L1 for offsets, masked to bead locations
            mask = (det_target > 0.5).float()
            n_pos = mask.sum().clamp(min=1)
            offset_loss = (
                F.smooth_l1_loss(off_pred * mask, off_target * mask, reduction='sum')
                / n_pos)

            return self.alpha * bce + self.beta * offset_loss

    return LocalizationLoss


# ═══════════════════════════════════════════════════════════════════
# Post‑processing pipeline
# (DeepSTORM3D §Supplementary Note 5: threshold → local max → avg)
# ═══════════════════════════════════════════════════════════════════
def vacancy_grid_to_localizations(
    detection_grid: np.ndarray,
    offset_grid: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    min_distance_px: int = 3,
    local_avg_radius: int = 1,
) -> LocalizationResult:
    """
    Convert the raw 3‑D vacancy grid from the CNN into a list
    of bead centroid positions.

    Pipeline (following DeepSTORM3D Supplementary Note 5):
    ──────────────────────────────────────────────────────
    Step 1: Threshold the detection probability grid
    Step 2: Find local maxima (non‑maximum suppression)
    Step 3: Local averaging around each maximum for sub‑voxel
            refinement (or use offset head if available)
    """
    from scipy.ndimage import maximum_filter, label

    # Step 1: Threshold
    binary = detection_grid > threshold

    # Step 2: Local maxima via non‑maximum suppression
    footprint_size = 2 * min_distance_px + 1
    local_max = maximum_filter(detection_grid, size=footprint_size)
    peaks = (detection_grid == local_max) & binary

    labeled, n_peaks = label(peaks)
    if n_peaks == 0:
        return LocalizationResult(positions=[], confidences=[],
                                  vacancy_grid=detection_grid)

    # Step 3: Refine positions
    positions = []
    confidences = []

    for peak_id in range(1, n_peaks + 1):
        peak_mask = labeled == peak_id
        peak_coords = np.argwhere(peak_mask)
        if len(peak_coords) == 0:
            continue

        # Highest‑probability voxel in this peak
        probs = detection_grid[peak_mask]
        best_idx = probs.argmax()
        best_voxel = peak_coords[best_idx]
        confidence = probs[best_idx]
        iz, iy, ix = best_voxel

        # Sub‑voxel refinement
        if offset_grid is not None:
            # Use CNN offset head predictions
            if (0 <= iz < offset_grid.shape[1] and
                0 <= iy < offset_grid.shape[2] and
                0 <= ix < offset_grid.shape[3]):
                dx = offset_grid[0, iz, iy, ix]
                dy = offset_grid[1, iz, iy, ix]
                dz = offset_grid[2, iz, iy, ix]
                refined_x = float(ix) + float(dx)
                refined_y = float(iy) + float(dy)
                refined_z = float(iz) + float(dz)
            else:
                refined_x, refined_y, refined_z = float(ix), float(iy), float(iz)
        else:
            # Local weighted averaging (DeepSTORM3D default)
            r = local_avg_radius
            z0, z1 = max(0, iz - r), min(detection_grid.shape[0], iz + r + 1)
            y0, y1 = max(0, iy - r), min(detection_grid.shape[1], iy + r + 1)
            x0, x1 = max(0, ix - r), min(detection_grid.shape[2], ix + r + 1)

            patch = detection_grid[z0:z1, y0:y1, x0:x1]
            total = patch.sum()
            if total > 0:
                zz, yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1], :patch.shape[2]]
                refined_z = float(z0) + float((zz * patch).sum() / total)
                refined_y = float(y0) + float((yy * patch).sum() / total)
                refined_x = float(x0) + float((xx * patch).sum() / total)
            else:
                refined_x, refined_y, refined_z = float(ix), float(iy), float(iz)

        positions.append((refined_x, refined_y, refined_z))
        confidences.append(float(confidence))

    return LocalizationResult(
        positions=positions, confidences=confidences,
        vacancy_grid=detection_grid)


# ═══════════════════════════════════════════════════════════════════
# Data augmentation  (v0.3 – Recommendation 3)
# ═══════════════════════════════════════════════════════════════════
def augment_batch(
    volumes: np.ndarray,
    det_targets: np.ndarray,
    off_targets: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    flip_prob: float = 0.5,
    rot90_prob: float = 0.5,
    intensity_jitter: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply random 3‑D augmentations to a training batch in‑place.

    Augmentations (v0.3):
    ─────────────────────
    1. Random flips along each spatial axis (D, H, W) independently
       with probability `flip_prob` per axis.
    2. Random 90° rotations in the XY plane with probability `rot90_prob`.
    3. Intensity jitter: multiplicative gain ∈ [1 − j, 1 + j] applied
       uniformly to each sample's input volume.

    Offset targets are transformed consistently: flips negate the
    corresponding offset component, rotations swap and negate as needed.

    Parameters
    ----------
    volumes     : (B, 1, D, H, W) float32 – input volumes
    det_targets : (B, 1, D, H', W') float32 – detection targets
    off_targets : (B, 3, D, H', W') float32 – offset targets [dx, dy, dz]
    rng         : numpy random generator
    flip_prob   : probability of flipping each axis
    rot90_prob  : probability of a 90° XY rotation
    intensity_jitter : max fractional intensity perturbation

    Returns
    -------
    (volumes, det_targets, off_targets) – augmented copies
    """
    if rng is None:
        rng = np.random.default_rng()

    B = volumes.shape[0]
    vol_out = volumes.copy()
    det_out = det_targets.copy()
    off_out = off_targets.copy()

    for b in range(B):
        # ── 1. Random flips ──────────────────────────────────────
        # Flip along Z (depth axis = 2 in BCDHW)
        if rng.random() < flip_prob:
            vol_out[b] = vol_out[b, :, ::-1, :, :]
            det_out[b] = det_out[b, :, ::-1, :, :]
            off_out[b, 2] = -off_out[b, 2, ::-1, :, :]  # negate dz
            off_out[b, 0] = off_out[b, 0, ::-1, :, :]
            off_out[b, 1] = off_out[b, 1, ::-1, :, :]

        # Flip along H (axis 3 in BCDHW)
        if rng.random() < flip_prob:
            vol_out[b] = vol_out[b, :, :, ::-1, :]
            det_out[b] = det_out[b, :, :, ::-1, :]
            off_out[b, 1] = -off_out[b, 1, :, ::-1, :]  # negate dy
            off_out[b, 0] = off_out[b, 0, :, ::-1, :]
            off_out[b, 2] = off_out[b, 2, :, ::-1, :]

        # Flip along W (axis 4 in BCDHW)
        if rng.random() < flip_prob:
            vol_out[b] = vol_out[b, :, :, :, ::-1]
            det_out[b] = det_out[b, :, :, :, ::-1]
            off_out[b, 0] = -off_out[b, 0, :, :, ::-1]  # negate dx
            off_out[b, 1] = off_out[b, 1, :, :, ::-1]
            off_out[b, 2] = off_out[b, 2, :, :, ::-1]

        # ── 2. Random 90° XY rotation ───────────────────────────
        # Only applicable when H == W (square XY planes)
        vol_h, vol_w = vol_out.shape[3], vol_out.shape[4]
        det_h, det_w = det_out.shape[3], det_out.shape[4]
        if rng.random() < rot90_prob and vol_h == vol_w and det_h == det_w:
            k = rng.integers(1, 4)  # 1, 2, or 3 quarter turns
            # After indexing [b], shapes are (1,D,H,W) and (3,D,H,W)
            # Rotate last two axes (H=2, W=3 in CDHW)
            vol_out[b] = np.rot90(vol_out[b], k=k, axes=(2, 3)).copy()
            det_out[b] = np.rot90(det_out[b], k=k, axes=(2, 3)).copy()
            # Transform offset components: rot90 swaps x↔y with sign changes
            for _ in range(k):
                old_dx = off_out[b, 0].copy()
                old_dy = off_out[b, 1].copy()
                # 90° CCW: new_dx = dy, new_dy = -dx
                off_out[b, 0] = np.rot90(old_dy, k=1, axes=(1, 2))
                off_out[b, 1] = np.rot90(-old_dx, k=1, axes=(1, 2))
            off_out[b, 2] = np.rot90(off_out[b, 2], k=k, axes=(1, 2)).copy()

        # ── 3. Intensity jitter ──────────────────────────────────
        if intensity_jitter > 0:
            gain = 1.0 + rng.uniform(-intensity_jitter, intensity_jitter)
            vol_out[b] = np.clip(vol_out[b] * gain, 0.0, 1.0)

    # Ensure C-contiguous after flips/rotations
    return np.ascontiguousarray(vol_out), \
           np.ascontiguousarray(det_out), \
           np.ascontiguousarray(off_out)


# ═══════════════════════════════════════════════════════════════════
# Training target generation
# ═══════════════════════════════════════════════════════════════════
def create_training_targets(
    volume_shape: Tuple[int, ...],
    annotations: List[BeadAnnotation],
    sigma: float = 1.5,
    upsampling_factor: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create detection and offset target maps from bead annotations.

    Detection target: Gaussian blobs at each annotated centroid,
    projecting continuous positions onto a fine grid (following
    the DeepSTORM3D approach).

    Offset target: sub‑voxel displacement from each voxel centre
    to the true continuous bead position.
    """
    D, H, W = volume_shape
    Ho = H * upsampling_factor
    Wo = W * upsampling_factor

    det = np.zeros((D, Ho, Wo), dtype=np.float32)
    off = np.zeros((3, D, Ho, Wo), dtype=np.float32)

    for ann in annotations:
        if ann.status == "false_positive":
            continue

        # Scale positions to output grid
        ax = ann.x * upsampling_factor
        ay = ann.y * upsampling_factor
        az = ann.z  # Z is not upsampled

        ix, iy, iz = int(round(ax)), int(round(ay)), int(round(az))
        dx, dy, dz = ax - ix, ay - iy, az - iz

        # Gaussian blob in detection target
        r = int(np.ceil(3 * sigma))
        sigma_xy = sigma * upsampling_factor
        sigma_z = sigma

        for ddz in range(-r, r + 1):
            for ddy in range(-r * upsampling_factor, r * upsampling_factor + 1):
                for ddx in range(-r * upsampling_factor, r * upsampling_factor + 1):
                    zz, yy, xx = iz + ddz, iy + ddy, ix + ddx
                    if 0 <= zz < D and 0 <= yy < Ho and 0 <= xx < Wo:
                        val = np.exp(-(
                            ddx ** 2 / (2 * sigma_xy ** 2) +
                            ddy ** 2 / (2 * sigma_xy ** 2) +
                            ddz ** 2 / (2 * sigma_z ** 2)))
                        det[zz, yy, xx] = max(det[zz, yy, xx], val)
                        # Offset: displacement from THIS voxel to the true
                        # bead position, not from the centre voxel.
                        # Each voxel learns its own correction vector.
                        if abs(ddx) <= 1 and abs(ddy) <= 1 and abs(ddz) <= 1:
                            off[0, zz, yy, xx] = ax - float(xx)
                            off[1, zz, yy, xx] = ay - float(yy)
                            off[2, zz, yy, xx] = az - float(zz)

    return det, off


# ═══════════════════════════════════════════════════════════════════
# Main Bead Tracker class
# ═══════════════════════════════════════════════════════════════════
class BeadTracker:
    """
    PTV‑focused bead detection and tracking engine.

    Implements three detection strategies:
    ───────────────────────────────────────
    1. Classical: local maxima + Gaussian sub‑pixel fitting
    2. ML (DeepSTORM3D‑inspired): multiscale dilated‑conv CNN
       that outputs a 3‑D vacancy grid
    3. Simulation‑based training: uses FiduForge Part 1 synthetic
       generator for unlimited training data with known ground truth

    Tracking:
    ─────────
    Frame‑to‑frame linking via Hungarian algorithm with
    maximum displacement constraint.
    """

    def __init__(self, upsampling_factor: int = 2, base_filters: int = 32,
                 upsample_z: bool = False, z_factor: int = 2):
        self.model = None
        self._model_trained = False
        self.training_data = TrainingDataset()
        self.upsampling_factor = upsampling_factor
        self.base_filters = base_filters
        self.upsample_z = upsample_z
        self.z_factor = z_factor
        self._physics_layer = None
        self._loss_fn = None
        self._training_history: List[Dict[str, float]] = []

    # ── Classical detection ──────────────────────────────────────
    @staticmethod
    def detect_classical(
        volume: np.ndarray,
        threshold_percentile: float = 95.0,
        min_distance_px: int = 3,
        subpixel: bool = True,
    ) -> List[Tuple[float, float, float]]:
        """
        Detect beads using local maxima + Gaussian sub‑pixel
        refinement.  Returns list of (x, y, z) centroids.
        """
        from scipy.ndimage import maximum_filter, label, center_of_mass
        from scipy.ndimage import gaussian_filter

        smoothed = gaussian_filter(volume.astype(np.float64), sigma=1.0)
        thresh = np.percentile(smoothed, threshold_percentile)
        binary = smoothed > thresh

        footprint_size = min_distance_px * 2 + 1
        local_max = maximum_filter(smoothed, size=footprint_size)
        peaks = (smoothed == local_max) & binary

        labeled, n_features = label(peaks)
        if n_features == 0:
            return []

        centroids = center_of_mass(smoothed, labeled, range(1, n_features + 1))

        if subpixel:
            refined = []
            for cz, cy, cx in centroids:
                iz, iy, ix = int(round(cz)), int(round(cy)), int(round(cx))
                r = 2
                z0, z1 = max(0, iz - r), min(volume.shape[0], iz + r + 1)
                y0, y1 = max(0, iy - r), min(volume.shape[1], iy + r + 1)
                x0, x1 = max(0, ix - r), min(volume.shape[2], ix + r + 1)
                patch = smoothed[z0:z1, y0:y1, x0:x1].astype(np.float64)
                if patch.size == 0 or patch.max() == 0:
                    refined.append((cx, cy, cz))
                    continue
                total = patch.sum()
                zz, yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1], :patch.shape[2]]
                sub_z = (zz * patch).sum() / total + z0
                sub_y = (yy * patch).sum() / total + y0
                sub_x = (xx * patch).sum() / total + x0
                refined.append((sub_x, sub_y, sub_z))
            return refined
        else:
            return [(cx, cy, cz) for cz, cy, cx in centroids]

    # ── Model initialisation ─────────────────────────────────────
    def init_model(self):
        """Initialise the DeepSTORM3D‑inspired localization network."""
        self.model = _build_deepstorm3d_model(
            upsampling_factor=self.upsampling_factor,
            base_filters=self.base_filters,
            upsample_z=self.upsample_z,
            z_factor=self.z_factor)
        if self.model is None:
            print("Warning: PyTorch not available. Using classical detection only.")
            return

        LossClass = _build_loss_function()
        if LossClass is not None:
            self._loss_fn = LossClass()

        PhysicsClass = _build_physics_layer()
        if PhysicsClass is not None:
            self._physics_layer = PhysicsClass

        self._training_history = []
        print(f"Initialised FiduForgeNet: "
              f"upsampling={self.upsampling_factor}×, "
              f"base_filters={self.base_filters}")

    # ── Simulation‑based training data generation ────────────────
    def generate_training_batch(
        self,
        batch_size: int = 8,
        volume_shape: Tuple[int, int, int] = (32, 64, 64),
        n_beads_range: Tuple[int, int] = (5, 30),
        photon_range: Tuple[float, float] = (200, 2000),
        background: float = 100.0,
        noise_std: float = 5.0,
        psf_sigma_xy: float = 1.5,
        psf_sigma_z: float = 2.5,
        rng_seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[Tuple[float, float, float]]]]:
        """
        Generate a batch of synthetic training volumes with known
        ground truth—the DeepSTORM3D approach of building a robust
        network entirely in silico.

        This replaces the need for manual annotation for initial
        training and can produce arbitrarily large datasets.

        Returns (volumes, det_targets, off_targets, gt_positions).
        """
        rng = np.random.default_rng(rng_seed)
        D, H, W = volume_shape
        Ho = H * self.upsampling_factor
        Wo = W * self.upsampling_factor

        volumes = np.zeros((batch_size, 1, D, H, W), dtype=np.float32)
        det_targets = np.zeros((batch_size, 1, D, Ho, Wo), dtype=np.float32)
        off_targets = np.zeros((batch_size, 3, D, Ho, Wo), dtype=np.float32)
        all_positions = []

        for b in range(batch_size):
            n_beads = rng.integers(n_beads_range[0], n_beads_range[1] + 1)
            positions = []
            annotations = []

            vol = np.full((D, H, W), background, dtype=np.float64)

            for _ in range(n_beads):
                bx = rng.uniform(2, W - 2)
                by = rng.uniform(2, H - 2)
                bz = rng.uniform(1, D - 1)
                intensity = rng.uniform(photon_range[0], photon_range[1])

                positions.append((bx, by, bz))
                annotations.append(BeadAnnotation(x=bx, y=by, z=bz))

                # Stamp Gaussian PSF into volume
                ix, iy, iz = int(round(bx)), int(round(by)), int(round(bz))
                r_xy = int(np.ceil(3 * psf_sigma_xy))
                r_z = int(np.ceil(3 * psf_sigma_z))

                for dz in range(-r_z, r_z + 1):
                    for dy in range(-r_xy, r_xy + 1):
                        for dx in range(-r_xy, r_xy + 1):
                            zz, yy, xx = iz + dz, iy + dy, ix + dx
                            if 0 <= zz < D and 0 <= yy < H and 0 <= xx < W:
                                val = intensity * np.exp(-(
                                    (xx - bx) ** 2 / (2 * psf_sigma_xy ** 2) +
                                    (yy - by) ** 2 / (2 * psf_sigma_xy ** 2) +
                                    (zz - bz) ** 2 / (2 * psf_sigma_z ** 2)))
                                vol[zz, yy, xx] += val

            # Add noise (Poisson + Gaussian)
            vol = np.maximum(vol, 0)
            vol = rng.poisson(vol).astype(np.float64)
            vol += rng.normal(0, noise_std, vol.shape)

            vmax = vol.max()
            if vmax > 0:
                vol /= vmax

            volumes[b, 0] = vol.astype(np.float32)

            det, off = create_training_targets(
                volume_shape, annotations,
                sigma=1.5, upsampling_factor=self.upsampling_factor)
            det_targets[b, 0] = det
            off_targets[b] = off
            all_positions.append(positions)

        return volumes, det_targets, off_targets, all_positions

    # ── Training ─────────────────────────────────────────────────
    def train(
        self,
        epochs: int = 50,
        learning_rate: float = 1e-3,
        batch_size: int = 4,
        n_batches_per_epoch: int = 10,
        use_simulation: bool = True,
        volume_shape: Tuple[int, int, int] = (32, 64, 64),
        progress_callback=None,
        # ── v0.3 new parameters ──────────────────────────────────
        warmup_epochs: int = 5,
        val_batches: int = 2,
        augment: bool = True,
        intensity_jitter: float = 0.15,
    ):
        """
        Train the localization network.

        Two data sources:
        1. Simulation‑based (default): generates fresh synthetic
           training data each epoch (DeepSTORM3D approach)
        2. Manual annotations: uses accumulated training_data

        v0.3 enhancements
        ──────────────────
        warmup_epochs : int
            Number of epochs for linear LR warmup from 0 → learning_rate
            before cosine annealing begins.  Stabilises early gradient
            updates when weights are randomly initialised (Rec 2).
        val_batches : int
            Number of held‑out synthetic validation batches evaluated
            (without gradient) at the end of each epoch.  val_loss is
            logged alongside train_loss to detect over‑fitting (Rec 1).
        augment : bool
            Apply random 3‑D flips, 90° rotations, and intensity jitter
            to training batches on‑the‑fly (Rec 3).
        intensity_jitter : float
            Max fractional intensity perturbation, e.g. 0.15 → ±15%.
        """
        if self.model is None:
            self.init_model()
        if self.model is None:
            raise RuntimeError("PyTorch required for ML training")

        import torch
        import torch.optim as optim

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # ── Rec 2: LR warmup + cosine annealing ─────────────────
        # Linear warmup for `warmup_epochs`, then cosine decay
        # for the remaining epochs.
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # Linear warmup: 0 → 1 over warmup_epochs
                return max(1e-3, epoch / max(warmup_epochs, 1))
            else:
                # Cosine annealing over remaining epochs
                progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
                return 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        if self._loss_fn is None:
            LossClass = _build_loss_function()
            self._loss_fn = LossClass()
        self._loss_fn.to(device)

        self._training_history = []
        aug_rng = np.random.default_rng()

        for epoch in range(epochs):
            # ── Training phase ───────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            n_steps = 0

            if use_simulation:
                for _ in range(n_batches_per_epoch):
                    vols, det_t, off_t, _ = self.generate_training_batch(
                        batch_size=batch_size,
                        volume_shape=volume_shape)

                    # ── Rec 3: Data augmentation ─────────────────
                    if augment:
                        vols, det_t, off_t = augment_batch(
                            vols, det_t, off_t, rng=aug_rng,
                            intensity_jitter=intensity_jitter)

                    x = torch.from_numpy(vols).to(device)
                    det_target = torch.from_numpy(det_t).to(device)
                    off_target = torch.from_numpy(off_t).to(device)

                    det_pred, off_pred = self.model(x)

                    # Handle dimension mismatches from upsampling
                    if det_pred.shape != det_target.shape:
                        import warnings
                        warnings.warn(
                            f"Target shape {det_target.shape} != prediction shape "
                            f"{det_pred.shape}. Interpolating targets — this may "
                            f"reduce localization precision. Check upsampling_factor.",
                            stacklevel=2)
                        det_target = torch.nn.functional.interpolate(
                            det_target, size=det_pred.shape[2:], mode='trilinear',
                            align_corners=False)
                        off_target = torch.nn.functional.interpolate(
                            off_target, size=off_pred.shape[2:], mode='nearest')

                    loss = self._loss_fn(det_pred, det_target, off_pred, off_target)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_steps += 1
            else:
                # ── Manual annotation–based training ──
                n_samples = len(self.training_data)
                if n_samples == 0:
                    raise ValueError("No training data available")

                for i in range(n_samples):
                    vol = self.training_data.volumes[i]
                    annots = self.training_data.annotations[i]

                    det, off = create_training_targets(
                        vol.shape, annots, sigma=1.5,
                        upsampling_factor=self.upsampling_factor)

                    v = vol.astype(np.float32)
                    vmax = v.max()
                    if vmax > 0:
                        v /= vmax

                    vols_np = v[np.newaxis, np.newaxis]
                    det_np = det[np.newaxis, np.newaxis]
                    off_np = off[np.newaxis]

                    # Augment annotation data too
                    if augment:
                        vols_np, det_np, off_np = augment_batch(
                            vols_np, det_np, off_np, rng=aug_rng,
                            intensity_jitter=intensity_jitter)

                    x = torch.from_numpy(vols_np).to(device)
                    det_target = torch.from_numpy(det_np).to(device)
                    off_target = torch.from_numpy(off_np).to(device)

                    det_pred, off_pred = self.model(x)

                    if det_pred.shape != det_target.shape:
                        det_target = torch.nn.functional.interpolate(
                            det_target, size=det_pred.shape[2:], mode='trilinear',
                            align_corners=False)
                        off_target = torch.nn.functional.interpolate(
                            off_target, size=off_pred.shape[2:], mode='nearest')

                    loss = self._loss_fn(det_pred, det_target, off_pred, off_target)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_steps += 1

            # ── Rec 1: Validation phase ──────────────────────────
            val_loss = 0.0
            if use_simulation and val_batches > 0:
                self.model.eval()
                with torch.no_grad():
                    for _ in range(val_batches):
                        vols_v, det_v, off_v, _ = self.generate_training_batch(
                            batch_size=batch_size,
                            volume_shape=volume_shape)
                        xv = torch.from_numpy(vols_v).to(device)
                        dtv = torch.from_numpy(det_v).to(device)
                        otv = torch.from_numpy(off_v).to(device)
                        dp, op = self.model(xv)
                        if dp.shape != dtv.shape:
                            dtv = torch.nn.functional.interpolate(
                                dtv, size=dp.shape[2:], mode='trilinear',
                                align_corners=False)
                            otv = torch.nn.functional.interpolate(
                                otv, size=op.shape[2:], mode='nearest')
                        vl = self._loss_fn(dp, dtv, op, otv)
                        val_loss += vl.item()
                val_loss /= max(val_batches, 1)

            scheduler.step()
            avg_loss = epoch_loss / max(n_steps, 1)
            current_lr = optimizer.param_groups[0]['lr']

            self._training_history.append({
                "epoch": epoch, "loss": avg_loss, "val_loss": val_loss,
                "lr": current_lr})

            if progress_callback:
                progress_callback(epoch / epochs, avg_loss)

        self._model_trained = True

    # ── ML detection ─────────────────────────────────────────────
    def detect_ml(
        self,
        volume: np.ndarray,
        threshold: float = 0.5,
        min_distance_px: int = 3,
    ) -> List[Tuple[float, float, float]]:
        """
        Detect beads using the trained network.

        Pipeline:
        1. Feed volume through CNN → detection grid + offset grid
        2. Post‑process: threshold → local max → local avg
        3. Return refined centroid positions
        """
        if self.model is None or not self._model_trained:
            print("Model not trained; falling back to classical detection")
            return self.detect_classical(volume)

        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.eval()

        v = volume.astype(np.float32)
        vmax = v.max()
        if vmax > 0:
            v /= vmax

        with torch.no_grad():
            x = torch.from_numpy(v[np.newaxis, np.newaxis]).to(device)
            det_logits, off_pred = self.model(x)
            # Apply sigmoid here at inference (model returns raw logits)
            det_grid = torch.sigmoid(det_logits)[0, 0].cpu().numpy()
            off_grid = off_pred[0].cpu().numpy()

        result = vacancy_grid_to_localizations(
            detection_grid=det_grid,
            offset_grid=off_grid,
            threshold=threshold,
            min_distance_px=min_distance_px)

        return result.positions

    def detect_and_evaluate(
        self,
        volume: np.ndarray,
        ground_truth: List[Tuple[float, float, float]],
        threshold: float = 0.5,
        match_threshold_px: float = 3.0,
    ) -> Dict[str, Any]:
        """
        Detect beads and evaluate against ground truth using the
        Jaccard index and RMSE metrics from DeepSTORM3D.
        """
        predicted = self.detect_ml(volume, threshold=threshold)

        jacc, prec, rec, matches = jaccard_index(
            predicted, ground_truth, threshold_px=match_threshold_px)
        lat_rmse, ax_rmse = localization_rmse(predicted, ground_truth, matches)

        return {
            "jaccard": jacc, "precision": prec, "recall": rec,
            "lateral_rmse": lat_rmse, "axial_rmse": ax_rmse,
            "n_detected": len(predicted),
            "n_ground_truth": len(ground_truth),
            "n_true_positive": len(matches),
            "n_false_positive": len(predicted) - len(matches),
            "n_false_negative": len(ground_truth) - len(matches),
        }

    # ── Model persistence ────────────────────────────────────────
    def save_model(self, filepath: str):
        """Export trained model with config and training history."""
        if self.model is None:
            raise RuntimeError("No model to save")
        import torch
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "trained": self._model_trained,
            "upsampling_factor": self.upsampling_factor,
            "base_filters": self.base_filters,
            "upsample_z": self.upsample_z,
            "z_factor": self.z_factor,
            "training_history": self._training_history,
            "version": "0.3",
        }, filepath)

    def load_model(self, filepath: str):
        """Load a previously trained model (backward‑compatible with v0.2 checkpoints)."""
        import torch
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        self.upsampling_factor = checkpoint.get("upsampling_factor", 2)
        self.base_filters = checkpoint.get("base_filters", 32)
        self.upsample_z = checkpoint.get("upsample_z", False)
        self.z_factor = checkpoint.get("z_factor", 2)
        self.init_model()
        if self.model is None:
            raise RuntimeError("PyTorch required")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self._model_trained = checkpoint.get("trained", True)
        self._training_history = checkpoint.get("training_history", [])

    # ── Frame‑to‑frame tracking (Hungarian algorithm) ────────────
    @staticmethod
    def track_frames(
        detections_per_frame: List[List[Tuple[float, float, float]]],
        max_displacement_px: float = 10.0,
    ) -> Dict[int, List[Tuple[int, int]]]:
        """
        Link detections across time frames using the Hungarian
        algorithm—the same assignment method used in DeepSTORM3D
        for matching predictions to ground truth, here applied
        temporally for particle tracking.
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            return BeadTracker._track_greedy(
                detections_per_frame, max_displacement_px)

        tracks: Dict[int, List[Tuple[int, int]]] = {}
        next_track_id = 0

        if len(detections_per_frame) == 0:
            return tracks

        for j in range(len(detections_per_frame[0])):
            tracks[next_track_id] = [(0, j)]
            next_track_id += 1

        for t in range(1, len(detections_per_frame)):
            curr_dets = detections_per_frame[t]
            if len(curr_dets) == 0:
                continue

            active = {}
            for tid, tdata in tracks.items():
                if tdata[-1][0] == t - 1:
                    frame_idx, det_idx = tdata[-1]
                    active[tid] = np.array(
                        detections_per_frame[frame_idx][det_idx])

            if len(active) == 0:
                for j in range(len(curr_dets)):
                    tracks[next_track_id] = [(t, j)]
                    next_track_id += 1
                continue

            active_ids = list(active.keys())
            prev_pos = np.array([active[tid] for tid in active_ids])
            curr_pos = np.array(curr_dets)

            cost = np.linalg.norm(
                prev_pos[:, np.newaxis] - curr_pos[np.newaxis, :], axis=2)
            cost[cost > max_displacement_px] = 1e6

            row_ind, col_ind = linear_sum_assignment(cost)

            matched_curr = set()
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= max_displacement_px:
                    tid = active_ids[r]
                    tracks[tid].append((t, c))
                    matched_curr.add(c)

            for j in range(len(curr_dets)):
                if j not in matched_curr:
                    tracks[next_track_id] = [(t, j)]
                    next_track_id += 1

        return tracks

    @staticmethod
    def _track_greedy(detections_per_frame, max_disp):
        """Greedy nearest‑neighbour tracking fallback."""
        tracks = {}
        tid = 0
        if len(detections_per_frame) == 0:
            return tracks
        # endpoint_map: (frame, det_idx) → track_id for O(1) lookup
        endpoint_map = {}
        for j in range(len(detections_per_frame[0])):
            tracks[tid] = [(0, j)]
            endpoint_map[(0, j)] = tid
            tid += 1
        for t in range(1, len(detections_per_frame)):
            prev = detections_per_frame[t - 1]
            curr = detections_per_frame[t]
            prev_arr = np.array(prev) if prev else np.empty((0, 3))
            matched_prev = set()
            for j, c in enumerate(curr):
                if len(prev_arr) > 0:
                    dists = np.linalg.norm(prev_arr - np.array(c), axis=1)
                    best = int(dists.argmin())
                    if dists[best] < max_disp and best not in matched_prev:
                        # O(1) lookup instead of scanning all tracks
                        key = (t - 1, best)
                        if key in endpoint_map:
                            tk = endpoint_map[key]
                            tracks[tk].append((t, j))
                            del endpoint_map[key]
                            endpoint_map[(t, j)] = tk
                            matched_prev.add(best)
                        else:
                            tracks[tid] = [(t, j)]
                            endpoint_map[(t, j)] = tid
                            tid += 1
                    else:
                        tracks[tid] = [(t, j)]
                        endpoint_map[(t, j)] = tid
                        tid += 1
                else:
                    tracks[tid] = [(t, j)]
                    endpoint_map[(t, j)] = tid
                    tid += 1
        return tracks

    # ── Compute MSD for tracked beads ────────────────────────────
    @staticmethod
    def compute_msd(
        track: List[Tuple[int, int]],
        detections_per_frame: List[List[Tuple[float, float, float]]],
        pixel_size_um: float = 0.1,
        frame_interval_s: float = 0.1,
        max_lag: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Mean Squared Displacement (MSD) for a single track,
        as demonstrated in DeepSTORM3D Fig. 6d for telomere diffusion.

        Returns (lag_times, msd_values) in physical units.
        """
        positions = []
        for frame_idx, det_idx in track:
            pos = detections_per_frame[frame_idx][det_idx]
            positions.append(np.array(pos) * pixel_size_um)
        positions = np.array(positions)

        n = len(positions)
        max_lag = min(max_lag, n - 1)
        lag_times = np.arange(1, max_lag + 1) * frame_interval_s
        msd = np.zeros(max_lag)

        for lag in range(1, max_lag + 1):
            displacements = positions[lag:] - positions[:-lag]
            msd[lag - 1] = np.mean(np.sum(displacements ** 2, axis=1))

        return lag_times, msd
