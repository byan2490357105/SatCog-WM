"""Continuous-physics 3D wildfire, spotting ember, and dynamic bulldozer firebreak simulator."""

from .rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    EmberParticle,
    SmokeParcel,
    TerrainSpec,
    build_california_palisades_terrain,
)

__all__ = [
    "BulldozerCrew",
    "ContinuousWildfirePhysics",
    "EmberParticle",
    "SmokeParcel",
    "TerrainSpec",
    "build_california_palisades_terrain",
]
