"""Linux GPU-ready PyTorch JEPA/RSSM Neural World Model for SatFire-WM."""

from .model import (
    MultiScaleAssimilationEncoder,
    OnnxStepWrapper,
    PhysicalProbeHead,
    SatFireJEPALoss,
    SatFireJEPAWorldModel,
    SpottingAwareCounterfactualTransition,
)
from .datasets import (
    NIFCFirelineEvaluator,
    SatFireSimCFDataset,
    WildfireSpreadTSDataset,
)

__all__ = [
    "MultiScaleAssimilationEncoder",
    "SpottingAwareCounterfactualTransition",
    "PhysicalProbeHead",
    "SatFireJEPAWorldModel",
    "SatFireJEPALoss",
    "OnnxStepWrapper",
    "SatFireSimCFDataset",
    "WildfireSpreadTSDataset",
    "NIFCFirelineEvaluator",
]
