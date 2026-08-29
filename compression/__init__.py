"""Causal geometry and appearance compression for explicit 3D Gaussians."""

from .causal_geometry_residuals import GeometryResidualConfig
from .causal_sh_residuals import CausalSHResidualQAT, SHResidualConfig
from .scene_codec import (
    MAGIC,
    SceneCodecConfig,
    decode_scene,
    encode_scene,
    inspect_scene,
)

__all__ = [
    "CausalSHResidualQAT",
    "GeometryResidualConfig",
    "MAGIC",
    "SHResidualConfig",
    "SceneCodecConfig",
    "decode_scene",
    "encode_scene",
    "inspect_scene",
]
