"""Core <10M PyTorch JEPA/RSSM world model & datasets for SatHAB-WM."""

from .datasets import (
    HABSyntheticSmokeDataset,
    SatHABPairedPhysicsDataset,
    SatHABRealTSDataset,
)
from .model import (
    CloudWindGatedEncoder,
    ConvBlock,
    OnnxHABStepWrapper,
    SatHABJEPALoss,
    SatHABJEPAWorldModel,
    SparsePointToFieldAssimilator,
    TwoLayerHydroProbeHead,
    VerticalBuoyancyAdvectionTransition,
    select_top_k_probes,
)

__all__ = [
    "CloudWindGatedEncoder",
    "ConvBlock",
    "HABSyntheticSmokeDataset",
    "OnnxHABStepWrapper",
    "SatHABJEPALoss",
    "SatHABJEPAWorldModel",
    "SatHABPairedPhysicsDataset",
    "SatHABRealTSDataset",
    "SparsePointToFieldAssimilator",
    "TwoLayerHydroProbeHead",
    "VerticalBuoyancyAdvectionTransition",
    "select_top_k_probes",
]
