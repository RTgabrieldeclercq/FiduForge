"""
FiduForge – Parameter List Manager
====================================
Save / load named parameter lists containing all settings from
microscope, imaging, gel, and post‑processing tabs.

Format: JSON with metadata header.
"""

from __future__ import annotations
import json
import os
from datetime import datetime
from dataclasses import asdict
from typing import Dict, Any, Optional

from .psf_engine import MicroscopeConfig, ImagingConfig, GelConfig


def _config_to_dict(micro: MicroscopeConfig, imaging: ImagingConfig, gel: GelConfig) -> Dict[str, Any]:
    return {
        "microscope": asdict(micro),
        "imaging": asdict(imaging),
        "gel": asdict(gel),
    }


def _dict_to_configs(d: Dict[str, Any]):
    # Robust loading: only pass keys that match dataclass fields
    from dataclasses import fields as dc_fields

    micro_keys = {f.name for f in dc_fields(MicroscopeConfig)}
    micro_data = {k: v for k, v in d.get("microscope", {}).items() if k in micro_keys}
    micro = MicroscopeConfig(**micro_data)

    imaging_keys = {f.name for f in dc_fields(ImagingConfig)}
    imaging_data = {k: v for k, v in d.get("imaging", {}).items() if k in imaging_keys}
    imaging = ImagingConfig(**imaging_data)

    gel_data = {k: v for k, v in d.get("gel", {}).items()}
    if "cluster_size_range" in gel_data and isinstance(gel_data["cluster_size_range"], list):
        gel_data["cluster_size_range"] = tuple(gel_data["cluster_size_range"])
    gel_keys = {f.name for f in dc_fields(GelConfig)}
    gel_data = {k: v for k, v in gel_data.items() if k in gel_keys}
    gel = GelConfig(**gel_data)

    return micro, imaging, gel


class ParameterList:
    """Named, serialisable parameter list."""

    def __init__(
        self,
        name: str,
        micro: MicroscopeConfig,
        imaging: ImagingConfig,
        gel: GelConfig,
        post_processing: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.micro = micro
        self.imaging = imaging
        self.gel = gel
        self.post_processing = post_processing or {}
        self.created = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        d = _config_to_dict(self.micro, self.imaging, self.gel)
        d["name"] = self.name
        d["created"] = self.created
        d["post_processing"] = self.post_processing
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParameterList":
        micro, imaging, gel = _dict_to_configs(d)
        return cls(
            name=d.get("name", "unnamed"),
            micro=micro,
            imaging=imaging,
            gel=gel,
            post_processing=d.get("post_processing", {}),
        )

    def save(self, filepath: str):
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "ParameterList":
        with open(filepath, "r") as f:
            d = json.load(f)
        return cls.from_dict(d)

    def generate_filename(self, extension: str = "json") -> str:
        """Generate a filename embedding the parameter list name."""
        safe_name = self.name.replace(" ", "_").replace("/", "_")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"FiduForge_{safe_name}_{ts}.{extension}"
