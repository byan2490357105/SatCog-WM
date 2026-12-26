"""2024 Noto Peninsula post-earthquake landslide, barrier-lake breach, and lifeline cascade simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class GeoInterventionAction:
    """Scarce heavy-machinery cascade-breaking dispatch action."""

    name: str
    target_task: str  # "EXCAVATE_SPILLWAY", "CLEAR_ROUTE249", "CLEAR_INLAND_DETOUR", "NONE"
    issued_step: int
    lead_time_steps: int
    rationale: str = ""


@dataclass
class NotoPeninsulaTerrain:
    """64x64 Noto Peninsula coastal canyon & mountain road network (250 m/cell)."""

    size: int = 64
    cell_size_km: float = 0.25
    elevation: np.ndarray = field(init=False)
    route249_mask: np.ndarray = field(init=False)
    inland_detour_mask: np.ndarray = field(init=False)
    barrier_lake_mask: np.ndarray = field(init=False)
    downstream_mask: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.size
        rr, cc = np.mgrid[0:n, 0:n]
        # Rugged mountainous interior (SE/E) sloping toward coastal highway (NW/N) & Wajima valley (SW).
        mountain = np.clip(0.25 + 0.65 * (rr / n) + 0.18 * np.sin(0.18 * cc), 0.05, 1.0)
        valley = 0.32 * np.exp(-((rr - (48 - 0.55 * cc)) ** 2) / 26.0)
        self.elevation = np.clip(mountain - valley, 0.05, 1.0)

        # Coastal National Route 249 (short direct path along steep unstable coastal cliffs).
        self.route249_mask = np.zeros((n, n), dtype=bool)
        for c in range(8, 56):
            r = int(round(14 + 0.12 * c))
            self.route249_mask[max(0, r - 1) : min(n, r + 2), c] = True

        # Inland Detour (longer ridge-hugging route avoiding unstable coastal cliff).
        self.inland_detour_mask = np.zeros((n, n), dtype=bool)
        for c in range(8, 56):
            r = int(round(32 + 6.0 * np.sin(0.09 * (c - 8))))
            self.inland_detour_mask[max(0, r - 1) : min(n, r + 2), c] = True

        # Barrier lake impoundment zone upstream of landslide dam at (30, 38).
        self.barrier_lake_mask = ((rr - 32) ** 2 + (cc - 42) ** 2) <= 32.0
        # Downstream Wajima settlements along lower river mouth.
        self.downstream_mask = ((rr - 48) ** 2 + (cc - 14) ** 2) <= 64.0


def noto_aftershock_weather_schedule(step: int) -> Tuple[float, float, float]:
    """Return (seismic_pga_g, rain_snowmelt_mmh, snowfall_intensity) over 16 steps (3h cadence = 48h).

    - Steps 0..4 (0-15h): minor aftershocks (0.06-0.09g), winter snow flurries (causes false SAR decorr).
    - Steps 5..6 (15-21h): Major Mw 6.2 Aftershock (0.34g) + warm rain/snowmelt (26 mm/h)!
    - Steps 7..15 (21-48h): ongoing snow flurries & steady river inflow filling the barrier lake.
    """
    if step <= 4:
        pga = 0.06 + 0.01 * (step % 2)
        rain = 7.0
        snow = 0.65 if step in (2, 3) else 0.15
    elif step in (5, 6):
        pga = 0.34 if step == 5 else 0.24
        rain = 26.0
        snow = 0.20
    else:
        pga = 0.07 + 0.02 * (step % 3 == 0)
        rain = 8.0
        snow = 0.72 if step in (9, 10, 13) else 0.20
    return float(pga), float(rain), float(snow)


class NotoCascadeEnv:
    """Coupled slope Factor-of-Safety (Newmark), barrier-lake breach, and lifeline rescue simulator."""

    SLOPE_NAMES = ("Slope_R249_Unstable", "Slope_Detour_Stable", "Slope_Dam_Crest", "Slope_Coastal_Cliff")

    def __init__(self, terrain: NotoPeninsulaTerrain, seed: int = 42) -> None:
        self.terrain = terrain
        self.rng = np.random.default_rng(seed)
        self.step_idx = 0

        # True hidden slope Factors of Safety (FS < 1.0 => catastrophic collapse!).
        # Slope_R249_Unstable is critically weakened by the Mw 7.6 mainshock (FS=1.18).
        self.slope_fs = np.array([1.18, 1.85, 1.48, 1.32], dtype=float)
        self.slope_collapsed = np.zeros(4, dtype=bool)

        # Barrier lake physics (dam_crest = 24.0 m, breach_threshold = 21.5 m).
        self.lake_level_m = 13.8
        self.dam_seepage = 0.15
        self.dam_breached = False
        self.spillway_completed = False

        # Lifeline status: both roads start blocked by mainshock landslides.
        self.route249_open = False
        self.inland_detour_open = False
        self.isolated_rescued_pct = 0.0
        self.crew_trapped_events = 0

        # Single scarce heavy-machinery fleet tracker.
        self.current_task: Optional[GeoInterventionAction] = None
        self.task_progress_steps = 0
        self.completed_tasks: List[str] = []
        self.history: List[Dict[str, float]] = []

    def dispatch_action(self, action: GeoInterventionAction) -> None:
        if action.target_task == "NONE":
            return
        if self.current_task is not None and self.current_task.target_task == action.target_task:
            return
        self.current_task = action
        self.task_progress_steps = 0

    def step(self) -> Dict[str, float]:
        pga, rain_mmh, snow = noto_aftershock_weather_schedule(self.step_idx)

        # 1) Advance heavy-machinery engineering task.
        if self.current_task is not None:
            self.task_progress_steps += 1
            if self.task_progress_steps >= self.current_task.lead_time_steps:
                tname = self.current_task.target_task
                self.completed_tasks.append(tname)
                if tname == "EXCAVATE_SPILLWAY":
                    self.spillway_completed = True
                elif tname == "CLEAR_ROUTE249":
                    self.route249_open = True
                elif tname == "CLEAR_INLAND_DETOUR":
                    self.inland_detour_open = True
                self.current_task = None
                self.task_progress_steps = 0

        # 2) Evolve hidden slope Factors of Safety via Newmark seismic drop + pore-water infiltration.
        seismic_drop = np.array([0.52, 0.14, 0.28, 0.32]) * pga
        pore_drop = np.array([0.0022, 0.0006, 0.0012, 0.0014]) * rain_mmh
        self.slope_fs = np.clip(self.slope_fs - seismic_drop - pore_drop + self.rng.normal(0, 0.008, 4), 0.55, 2.5)

        for i in range(4):
            if not self.slope_collapsed[i] and self.slope_fs[i] < 1.0:
                self.slope_collapsed[i] = True
                if i == 0:
                    # Secondary collapse on Slope_R249_Unstable re-buries Route 249 and traps crew!
                    working_on_r249 = (
                        self.current_task is not None and self.current_task.target_task == "CLEAR_ROUTE249"
                    )
                    if self.route249_open or working_on_r249:
                        self.crew_trapped_events += 1
                    self.route249_open = False
                    if working_on_r249:
                        self.current_task = None
                        self.task_progress_steps = 0

        # 3) Barrier lake water balance & seepage/breach dynamics.
        inflow_m = 0.52 + 0.032 * rain_mmh + (0.25 if self.slope_collapsed[2] else 0.0)
        outflow_m = 0.92 if self.spillway_completed else 0.10
        self.lake_level_m = float(np.clip(self.lake_level_m + inflow_m - outflow_m, 8.0, 25.0))
        self.dam_seepage = float(np.clip(self.dam_seepage + 0.18 * pga + 0.02 * max(0.0, self.lake_level_m - 17.5), 0.0, 1.0))

        if not self.dam_breached and (self.lake_level_m >= 21.5 or (self.lake_level_m >= 20.2 and self.dam_seepage > 0.72)):
            self.dam_breached = True

        # 4) Isolated community rescue progress when a safe lifeline is open.
        if self.route249_open or self.inland_detour_open:
            rate = 24.0 if self.inland_detour_open else 22.0
            self.isolated_rescued_pct = float(min(100.0, self.isolated_rescued_pct + rate))

        self.step_idx += 1
        metrics = self.get_metrics(pga, rain_mmh, snow)
        self.history.append(metrics)
        return metrics

    def get_metrics(
        self, pga: Optional[float] = None, rain: Optional[float] = None, snow: Optional[float] = None
    ) -> Dict[str, float]:
        if pga is None or rain is None or snow is None:
            pga, rain, snow = noto_aftershock_weather_schedule(max(0, self.step_idx - 1))
        downstream_prot = 0.0 if self.dam_breached else 100.0
        crew_safety = 0.0 if self.crew_trapped_events > 0 else 100.0
        composite_prot = 0.55 * downstream_prot + 0.35 * self.isolated_rescued_pct + 0.10 * crew_safety
        return {
            "step": float(self.step_idx),
            "time_hr": float(self.step_idx * 3),
            "pga_g": float(pga),
            "rain_mmh": float(rain),
            "snowfall": float(snow),
            "fs_r249": float(self.slope_fs[0]),
            "fs_detour": float(self.slope_fs[1]),
            "lake_level_m": float(self.lake_level_m),
            "dam_breached": 1.0 if self.dam_breached else 0.0,
            "spillway_completed": 1.0 if self.spillway_completed else 0.0,
            "route249_open": 1.0 if self.route249_open else 0.0,
            "inland_detour_open": 1.0 if self.inland_detour_open else 0.0,
            "isolated_rescued_pct": float(self.isolated_rescued_pct),
            "crew_trapped_events": float(self.crew_trapped_events),
            "composite_protection_pct": float(composite_prot),
        }
