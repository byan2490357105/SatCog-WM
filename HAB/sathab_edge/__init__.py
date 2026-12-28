"""On-board dual-brain satellite world model prototype for Lake Taihu HAB & drinking-water intake defense."""

from .edge_agents import (
    BloomPerceptionAgent,
    DownlinkWaterCommanderAgent,
    IntakeDefensePlannerAgent,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainHABSatellite,
)
from .satellite_sensor import HABSatelliteObservation, LakeSatelliteDegradationOperator
from .swap_profiler import SatelliteSWaPProfiler
from .taihu_lake_sim import HABInterventionAction, TaihuBloomEnv, TaihuLakeBasin
from .world_model import CounterfactualHABPlan, EdgeHABWorldModel

__all__ = [
    "BloomPerceptionAgent",
    "CounterfactualHABPlan",
    "DownlinkWaterCommanderAgent",
    "EdgeHABWorldModel",
    "HABInterventionAction",
    "HABSatelliteObservation",
    "IntakeDefensePlannerAgent",
    "LakeSatelliteDegradationOperator",
    "LocalEdgeSLMBackend",
    "OllamaEdgeLLMBackend",
    "OnBoardDualBrainHABSatellite",
    "SatelliteSWaPProfiler",
    "TaihuBloomEnv",
    "TaihuLakeBasin",
]
