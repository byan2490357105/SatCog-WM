"""SatFire-WM On-Board Dual-Brain Edge Cognitive Multi-Agent Prototype."""

from .california_sim import (
    CaliforniaLandscape,
    CaliforniaWildfireEnv,
    FirebreakAction,
    rasterize_polyline,
)
from .satellite_sensor import SatelliteDegradationOperator, SatelliteObservation
from .world_model import (
    EdgeLatentWorldModel,
    GroundSensorNetwork,
    GroundSensorObservation,
    PlanEvaluation,
)
from .edge_agents import (
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainSatellite,
)
from .swap_profiler import SatelliteSWaPProfiler

__all__ = [
    "CaliforniaLandscape",
    "CaliforniaWildfireEnv",
    "FirebreakAction",
    "rasterize_polyline",
    "SatelliteDegradationOperator",
    "SatelliteObservation",
    "EdgeLatentWorldModel",
    "GroundSensorNetwork",
    "GroundSensorObservation",
    "PlanEvaluation",
    "LocalEdgeSLMBackend",
    "OllamaEdgeLLMBackend",
    "OnBoardDualBrainSatellite",
    "SatelliteSWaPProfiler",
]
