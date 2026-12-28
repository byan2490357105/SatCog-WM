"""40N Temperate Monsoon/Maritime Conifer Forest Pest Simulator (S-G-R-D + PHENIPS Degree-Day + Wind Vector Dispersal)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class PestInterventionAction:
    name: str
    mode: str  # "none", "targeted_pre_emergence", "reactive_red_attack", "blind_wide_clearcut"
    target_mask: Optional[np.ndarray] = None
    trap_line_col: Optional[int] = None
    issued_step: int = 0
    lead_time_steps: int = 1  # 1 step = 2 days crew mobilization
    rationale: str = ""


class TemperateForestTerrain:
    """64x64 grid (100 m/cell -> 6.4 km x 6.4 km) representing a ~40N conifer forest belt."""

    def __init__(self, size: int = 64):
        self.size = size
        rr, cc = np.mgrid[0:size, 0:size]
        self.elevation_m = 420.0 + 180.0 * np.sin(rr / 14.0) * np.cos(cc / 18.0)

        # Conifer host density across the landscape (with small valley/river gaps)
        river_band = np.exp(-0.5 * ((rr - (28.0 + 4.0 * np.sin(cc / 9.0))) / 2.2) ** 2)
        self.conifer_density = np.clip(0.92 - 0.35 * river_band, 0.45, 0.98)

        # High-value old-growth protected conifer core lies downwind (central-east: c=26..58, r=10..54)
        core_r = np.exp(-0.5 * ((rr - 32.0) / 14.5) ** 2)
        core_c = np.exp(-0.5 * ((cc - 42.0) / 12.5) ** 2)
        raw_val = (0.18 + 1.85 * core_r * core_c) * self.conifer_density
        self.forest_value = raw_val / float(np.sum(raw_val))

        # Initial hidden Green-Attack pocket upwind (west side: r=22..40, c=10..20)
        upwind_r = np.exp(-0.5 * ((rr - 31.0) / 5.5) ** 2)
        upwind_c = np.exp(-0.5 * ((cc - 15.0) / 3.5) ** 2)
        self.initial_green_pocket = 0.52 * upwind_r * upwind_c


def compute_degree_day_step(ambient_temp_c: float, base_temp_c: float = 8.0, dt_days: float = 2.0) -> float:
    """PHENIPS-style effective thermal accumulation (degree-days) per 2-day step."""
    return max(0.0, ambient_temp_c - base_temp_c) * dt_days


class TemperatePestEnv:
    """Coupled S-G-R-D epidemiological & PHENIPS degree-day pest spread environment."""

    def __init__(self, terrain: TemperateForestTerrain, seed: int = 42):
        self.terrain = terrain
        self.rng = np.random.default_rng(seed)
        self.size = terrain.size

        # Compartments per cell (sum <= 1.0): S (susceptible), G (hidden Green-Attack),
        # R (visible Red-Attack), D_pest (killed by pest), D_cut_healthy (felled healthy trees)
        self.G = np.clip(terrain.initial_green_pocket.copy(), 0.0, 0.85)
        self.R = np.clip(0.015 * terrain.initial_green_pocket.copy(), 0.0, 0.1)
        self.D_pest = np.zeros((self.size, self.size), dtype=np.float64)
        self.D_cut_healthy = np.zeros((self.size, self.size), dtype=np.float64)
        self.D_cut_infected = np.zeros((self.size, self.size), dtype=np.float64)
        self.S = np.clip(1.0 - self.G - self.R, 0.0, 1.0)

        # PHENIPS thermal state
        self.degree_days = 275.0
        self.dd_crit = 365.0
        self.ambient_temp_c = 14.0
        self.wind_u = 1.2  # eastward (col+)
        self.wind_v = -0.2  # slight northward (row-)

        self.step_idx = 0
        self.scheduled_actions: list[PestInterventionAction] = []
        self.applied_action_names: list[str] = []
        self.trap_barrier_col: Optional[int] = None
        self.crew_budget_cells = 220

    def schedule_action(self, action: PestInterventionAction) -> None:
        self.scheduled_actions.append(action)

    def _weather_at_step(self, t: int) -> Tuple[float, float, float]:
        """Steps 0..4: cool spring; steps 5..15: unseasonal warm-dry heatwave + monsoon/maritime westerly."""
        if t < 5:
            temp = 13.8 + 0.4 * t + float(self.rng.normal(0.0, 0.35))
            wu = 1.1 + float(self.rng.normal(0.0, 0.15))
            wv = -0.15 + float(self.rng.normal(0.0, 0.1))
        else:
            temp = 20.8 + 0.35 * min(t - 5, 6) + float(self.rng.normal(0.0, 0.4))
            wu = 3.8 + 0.12 * min(t - 5, 6) + float(self.rng.normal(0.0, 0.25))
            wv = -0.35 + float(self.rng.normal(0.0, 0.15))
        return temp, wu, wv

    def _apply_intervention(self, action: PestInterventionAction) -> None:
        if action.mode == "none" or action.name in self.applied_action_names:
            return
        self.applied_action_names.append(action.name)

        if action.mode == "blind_wide_clearcut":
            # Broad indiscriminate corridor cut regardless of exact hidden hotspot
            mask = np.zeros((self.size, self.size), dtype=bool)
            mask[8:56, 12:34] = True
            # Removes 92% of trees in corridor -> destroys healthy S as well as G/R
            cut_s = 0.88 * self.S[mask]
            cut_g = 0.92 * self.G[mask]
            cut_r = 0.92 * self.R[mask]
            self.S[mask] -= cut_s
            self.G[mask] -= cut_g
            self.R[mask] -= cut_r
            self.D_cut_healthy[mask] += cut_s
            self.D_cut_infected[mask] += cut_g + cut_r
            return

        if action.target_mask is not None:
            mask = action.target_mask.astype(bool)
            # Enforce crew budget on cell count
            idx = np.argwhere(mask)
            if len(idx) > self.crew_budget_cells:
                # Prioritize highest suspected/visible signal if oversized
                scores = self.G[mask] + self.R[mask]
                keep = np.argsort(scores)[-self.crew_budget_cells :]
                new_mask = np.zeros_like(mask)
                chosen = idx[keep]
                new_mask[chosen[:, 0], chosen[:, 1]] = True
                mask = new_mask

            # Surgical sanitation removes 88% of G/R in targeted hotspot cells,
            # while only felling a small local healthy fraction (18% of residual S in those infested cells)
            cut_g = 0.88 * self.G[mask]
            cut_r = 0.88 * self.R[mask]
            cut_s = 0.18 * self.S[mask]
            self.G[mask] -= cut_g
            self.R[mask] -= cut_r
            self.S[mask] -= cut_s
            self.D_cut_infected[mask] += cut_g + cut_r
            self.D_cut_healthy[mask] += cut_s

        if action.trap_line_col is not None:
            self.trap_barrier_col = int(np.clip(action.trap_line_col, 2, self.size - 3))

    def step(self) -> Dict:
        # Execute any ready scheduled actions
        for act in self.scheduled_actions:
            if self.step_idx >= act.issued_step + act.lead_time_steps:
                self._apply_intervention(act)

        # Update weather & PHENIPS degree-days
        self.ambient_temp_c, self.wind_u, self.wind_v = self._weather_at_step(self.step_idx)
        self.degree_days += compute_degree_day_step(self.ambient_temp_c, base_temp_c=8.0, dt_days=2.0)
        emergence_active = self.degree_days >= self.dd_crit

        # Vector source pressure: pre-emergence weak local creep; post-emergence strong flight dispersal
        if not emergence_active:
            source = 0.06 * self.G + 0.03 * self.R
            local_spread = gaussian_filter(source, sigma=1.1, mode="constant")
            advected = local_spread
        else:
            # Emerging adults fly aggressively from G and fresh R downwind into old-growth core
            source = 1.85 * self.G + 1.05 * self.R
            # Wind-advected dispersal kernel via shifted Gaussian plumes
            advected = np.zeros_like(source)
            for frac, sigma in [(0.35, 1.3), (0.40, 2.0), (0.25, 2.8)]:
                dr = int(round(self.wind_v * (0.9 + sigma * 0.4)))
                dc = int(round(self.wind_u * (0.9 + sigma * 0.45)))
                blurred = gaussian_filter(source, sigma=sigma, mode="constant")
                shifted = np.roll(blurred, shift=(dr, dc), axis=(0, 1))
                if dc > 0:
                    shifted[:, :dc] = 0.0
                elif dc < 0:
                    shifted[:, dc:] = 0.0
                if dr > 0:
                    shifted[:dr, :] = 0.0
                elif dr < 0:
                    shifted[dr:, :] = 0.0
                advected += frac * shifted

            # Pheromone trap barrier intercepts ~85% of vectors crossing east of trap_barrier_col
            if self.trap_barrier_col is not None:
                c0 = self.trap_barrier_col
                advected[:, c0:] *= 0.15

        # Compartment transitions
        beta = 1.55 if emergence_active else 0.22
        new_green = np.clip(beta * self.terrain.conifer_density * self.S * advected, 0.0, self.S)
        # Slow G -> R transition so RGB Red-Attack lags emergence!
        gamma_gr = 0.14 if self.step_idx < 6 else 0.18
        new_red = np.clip(gamma_gr * self.G, 0.0, self.G)
        new_dead = np.clip(0.18 * self.R, 0.0, self.R)

        self.S = np.clip(self.S - new_green, 0.0, 1.0)
        self.G = np.clip(self.G + new_green - new_red, 0.0, 1.0)
        self.R = np.clip(self.R + new_red - new_dead, 0.0, 1.0)
        self.D_pest = np.clip(self.D_pest + new_dead, 0.0, 1.0)

        self.step_idx += 1
        return self.get_metrics()

    def get_metrics(self) -> Dict:
        v = self.terrain.forest_value
        pest_damage_pct = float(100.0 * np.sum(v * (self.D_pest + self.R + 0.85 * self.G)))
        felling_cost_pct = float(100.0 * np.sum(v * self.D_cut_healthy))
        net_prot = float(max(0.0, 100.0 - pest_damage_pct - felling_cost_pct))

        # 1 cell = 100m x 100m = 1 hectare (ha)
        hidden_green_ha = float(np.sum(self.G > 0.08))
        visible_red_ha = float(np.sum(self.R > 0.10))

        return {
            "step": self.step_idx,
            "day": self.step_idx * 2,
            "degree_days": round(self.degree_days, 1),
            "emergence_active": bool(self.degree_days >= self.dd_crit),
            "pest_damage_pct": round(pest_damage_pct, 2),
            "felling_cost_pct": round(felling_cost_pct, 2),
            "net_forest_protection_pct": round(net_prot, 2),
            "hidden_green_attack_ha": round(hidden_green_ha, 1),
            "visible_red_attack_ha": round(visible_red_ha, 1),
            "trap_barrier_col": self.trap_barrier_col,
            "applied_actions": list(self.applied_action_names),
        }
