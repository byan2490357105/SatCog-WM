"""On-board dual-brain satellite world model prototype for 40N temperate forest pest containment."""

from .edge_agents import (
    CanopyPerceptionAgent,
    DownlinkForestryCommanderAgent,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainPestSatellite,
    SanitationPlannerAgent,
)
from .satellite_sensor import (
    ForestSatelliteDegradationOperator,
    PestSatelliteObservation,
)
from .swap_profiler import SatelliteSWaPProfiler
from .temperate_forest_sim import (
    PestInterventionAction,
    TemperateForestTerrain,
    TemperatePestEnv,
    compute_degree_day_step,
)
from .world_model import CounterfactualPestPlan, EdgePestWorldModel

__all__ = [
    "CanopyPerceptionAgent",
    "CounterfactualPestPlan",
    "DownlinkForestryCommanderAgent",
    "EdgePestWorldModel",
    "ForestSatelliteDegradationOperator",
    "LocalEdgeSLMBackend",
    "OllamaEdgeLLMBackend",
    "OnBoardDualBrainPestSatellite",
    "PestInterventionAction",
    "PestSatelliteObservation",
    "SanitationPlannerAgent",
    "SatelliteSWaPProfiler",
    "TemperateForestTerrain",
    "TemperatePestEnv",
    "compute_degree_day_step",
]
