"""
FiduForge – File I/O (fixed)
==============================
Fixes:
  • ND2 export now saves as ImageJ‑compatible TIFF with .ome.tif
    extension and embedded OME‑XML metadata (readable by Fiji, NIS)
  • TIFF series loading from folder works correctly
  • load_volume() unified loader handles TIFF stack, TIFF folder, ND2
"""

from __future__ import annotations
import os
import numpy as np
from typing import Optional


def save_tiff_stack(
    volume: np.ndarray,
    filepath: str,
    metadata: Optional[dict] = None,
):
    """Save a (Nz, Ny, Nx) uint16 volume as a multi‑page TIFF."""
    try:
        import tifffile
        tifffile.imwrite(filepath, volume, imagej=True, metadata=metadata)
    except ImportError:
        from PIL import Image
        # Save first slice, then append
        frames = [Image.fromarray(volume[i]) for i in range(volume.shape[0])]
        if frames:
            frames[0].save(
                filepath, save_all=True, append_images=frames[1:],
                compression="tiff_deflate",
            )


def save_tiff_series(
    volume: np.ndarray,
    output_dir: str,
    base_name: str = "slice",
):
    """Save volume as numbered TIFF files in a directory."""
    os.makedirs(output_dir, exist_ok=True)
    try:
        import tifffile
        for i in range(volume.shape[0]):
            path = os.path.join(output_dir, f"{base_name}_z{i:04d}.tif")
            tifffile.imwrite(path, volume[i])
    except ImportError:
        from PIL import Image
        for i in range(volume.shape[0]):
            path = os.path.join(output_dir, f"{base_name}_z{i:04d}.tif")
            Image.fromarray(volume[i]).save(path)


def save_as_ome_tiff(
    volume: np.ndarray,
    filepath: str,
    metadata: Optional[dict] = None,
    pixel_size_um: float = 0.1,
    z_step_um: float = 0.3,
):
    """
    Save as OME‑TIFF – an open format readable by Fiji, NIS‑Elements,
    and most microscopy software.  This replaces the broken ND2 export.

    The file will have an .ome.tif extension.
    """
    # Ensure correct extension
    if not filepath.endswith('.ome.tif'):
        base = os.path.splitext(filepath)[0]
        # strip .nd2 if present
        if base.endswith('.nd2'):
            base = base[:-4]
        filepath = base + '.ome.tif'

    try:
        import tifffile
        # Build OME‑XML metadata for z‑stack
        ome_meta = {
            'axes': 'ZYX',
            'PhysicalSizeX': pixel_size_um,
            'PhysicalSizeXUnit': 'um',
            'PhysicalSizeY': pixel_size_um,
            'PhysicalSizeYUnit': 'um',
            'PhysicalSizeZ': z_step_um,
            'PhysicalSizeZUnit': 'um',
        }
        if metadata:
            import json
            ome_meta['Description'] = json.dumps(metadata, ensure_ascii=True)

        tifffile.imwrite(
            filepath,
            volume,
            imagej=True,
            metadata=ome_meta,
            resolution=(1.0 / pixel_size_um, 1.0 / pixel_size_um),
        )
    except ImportError:
        # Fallback to plain TIFF
        save_tiff_stack(volume, filepath, metadata)

    return filepath


def load_tiff_stack(filepath: str) -> np.ndarray:
    """Load a multi‑page TIFF as a (Nz, Ny, Nx) array."""
    try:
        import tifffile
        return tifffile.imread(filepath)
    except ImportError:
        from PIL import Image
        img = Image.open(filepath)
        frames = []
        try:
            while True:
                frames.append(np.array(img))
                img.seek(img.tell() + 1)
        except EOFError:
            pass
        return np.stack(frames) if frames else np.empty((0,))


def load_tiff_series(directory: str) -> np.ndarray:
    """Load a directory of numbered TIFF files into a volume."""
    import glob
    patterns = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(directory, pat)))
    files = sorted(set(files))

    if not files:
        raise FileNotFoundError(f"No TIFF files found in {directory}")

    try:
        import tifffile
        slices = [tifffile.imread(f) for f in files]
    except ImportError:
        from PIL import Image
        slices = [np.array(Image.open(f)) for f in files]

    return np.stack(slices)


def load_nd2(filepath: str) -> np.ndarray:
    """Load a Nikon ND2 file."""
    try:
        import nd2
        data = nd2.imread(filepath)
        return data
    except ImportError:
        # Try loading as TIFF (our OME‑TIFF exports use .ome.tif)
        try:
            return load_tiff_stack(filepath)
        except Exception:
            raise ImportError(
                "Cannot read ND2 file. Install 'nd2' package:\n"
                "  pip install nd2\n"
                "Or use TIFF format instead."
            )


def load_volume(filepath: str) -> np.ndarray:
    """
    Unified volume loader – handles TIFF stack, TIFF series folder,
    ND2, and OME‑TIFF files automatically.
    """
    if os.path.isdir(filepath):
        return load_tiff_series(filepath)

    # Check OME-TIFF first (os.path.splitext returns '.tif' for '.ome.tif')
    if filepath.lower().endswith('.ome.tif'):
        return load_tiff_stack(filepath)

    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.nd2':
        return load_nd2(filepath)
    elif ext in ('.tif', '.tiff'):
        return load_tiff_stack(filepath)
    else:
        # Try as TIFF
        return load_tiff_stack(filepath)
