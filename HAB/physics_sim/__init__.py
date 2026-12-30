"""Continuous two-layer hydro-buoyancy PDE simulator for SatHAB-WM."""

from .hydro_buoyancy_solver import (
    ContinuousHABPhysics,
    DiversionGate,
    HABInterventionSpec,
    HABPhysicsParams,
    HABSatelliteFrame,
    LakeSpec,
    SkimmerFleet,
    build_chaohu_west_basin,
    build_erie_west_basin,
    build_taihu_north_basin,
    build_uniform_open_basin,
    lake_to_static_ctx,
)

__all__ = [
    "ContinuousHABPhysics",
    "DiversionGate",
    "HABInterventionSpec",
    "HABPhysicsParams",
    "HABSatelliteFrame",
    "LakeSpec",
    "SkimmerFleet",
    "build_chaohu_west_basin",
    "build_erie_west_basin",
    "build_taihu_north_basin",
    "build_uniform_open_basin",
    "lake_to_static_ctx",
]
