"""Lake Taihu Shallow-Lake Microcystis Vertical Migration (B_sub <-> B_surf) & Drinking-Water Intake Defense Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class HABInterventionAction:
    name: str
    mode: str  # "none", "targeted_pre_surfacing", "reactive_fai_skimming", "blind_lakewide_shutdown"
    target_mask: Optional[np.ndarray] = None
    diversion_flushing: bool = False
    issued_step: int = 0
    lead_time_steps: int = 1  # 1 step = 6 hours mobilization
    rationale: str = ""


class TaihuLakeBasin:
    """64x64 grid (200 m/cell -> 12.8 km x 12.8 km) representing Northern Taihu bays & municipal intakes."""

    def __init__(self, size: int = 64):
        self.size = size
        rr, cc = np.mgrid[0:size, 0:size]

        # Open water mask (shoreline on top/right edges)
        shore_curve = 8.0 + 0.12 * cc + 3.0 * np.sin(cc / 10.0)
        self.water_mask = (rr >= shore_curve) & (cc <= 58)

        # Two critical municipal drinking-water intakes on the northeastern shore
        self.intake_coords = [(14, 46), (22, 52)]
        intake_val = np.zeros((size, size), dtype=np.float64)
        for ir, ic in self.intake_coords:
            intake_val += np.exp(-0.5 * (((rr - ir) ** 2 + (cc - ic) ** 2) / 5.2**2))
        intake_val *= self.water_mask
        self.intake_sensitivity = intake_val / float(np.sum(intake_val))

        # Initial offshore Microcystis biomass reservoir (center-southwest of bay: r=28..48, c=14..36)
        core_r = np.exp(-0.5 * ((rr - 36.0) / 7.0) ** 2)
        core_c = np.exp(-0.5 * ((cc - 26.0) / 7.5) ** 2)
        self.initial_biomass = np.where(self.water_mask, 0.92 * core_r * core_c, 0.0)


class TaihuBloomEnv:
    """Two-layer vertical migration (subsurface B_sub <-> surface scum B_surf) + wind advection."""

    def __init__(self, basin: TaihuLakeBasin, seed: int = 42):
        self.basin = basin
        self.rng = np.random.default_rng(seed)
        self.size = basin.size

        # Start during strong wind-mixing: >85% of biomass is submerged in B_sub (invisible to FAI!)
        self.B_sub = 0.86 * basin.initial_biomass.copy()
        self.B_surf = 0.14 * basin.initial_biomass.copy()

        self.wind_speed_ms = 7.2
        self.wind_u = 1.6  # eastward (col+)
        self.wind_v = -1.2  # northward (row-) toward NE intakes
        self.water_temp_c = 25.5

        self.step_idx = 0
        self.scheduled_actions: list[HABInterventionAction] = []
        self.applied_action_names: list[str] = []
        self.diversion_active = False
        self.eco_shutdown_cost_pct = 0.0
        self.peak_intake_scum = 0.0
        self.cumulative_intake_exposure = 0.0
        self.skimmer_budget_cells = 240

    def schedule_action(self, action: HABInterventionAction) -> None:
        self.scheduled_actions.append(action)

    def _forcing_at_step(self, t: int) -> Tuple[float, float, float, float]:
        """Steps 0..4: strong wind mixing (submerges bloom!); steps 5..15: wind drops + solar warming."""
        if t < 5:
            ws = 7.0 - 0.15 * t + float(self.rng.normal(0.0, 0.25))
            wu = 1.4 + float(self.rng.normal(0.0, 0.15))
            wv = -0.9 + float(self.rng.normal(0.0, 0.12))
            temp = 25.2 + 0.15 * t
        else:
            ws = max(1.6, 2.4 - 0.06 * (t - 5) + float(self.rng.normal(0.0, 0.18)))
            wu = 2.6 + float(self.rng.normal(0.0, 0.15))
            wv = -2.2 + float(self.rng.normal(0.0, 0.15))
            temp = 27.8 + 0.25 * min(t - 5, 6)
        return ws, wu, wv, temp

    def _apply_intervention(self, action: HABInterventionAction) -> None:
        if action.mode == "none" or action.name in self.applied_action_names:
            return
        self.applied_action_names.append(action.name)

        if action.mode == "blind_lakewide_shutdown":
            # Blanket algicide + municipal shutdown: high ecological & economic penalty, suppresses bloom
            self.B_surf *= 0.14
            self.B_sub *= 0.18
            self.eco_shutdown_cost_pct += 25.5
            return

        if action.target_mask is not None:
            m = action.target_mask.astype(bool) & self.basin.water_mask
            idx = np.argwhere(m)
            if len(idx) > self.skimmer_budget_cells:
                scores = self.B_surf[m] + 0.8 * self.B_sub[m]
                keep = np.argsort(scores)[-self.skimmer_budget_cells :]
                new_m = np.zeros_like(m)
                chosen = idx[keep]
                new_m[chosen[:, 0], chosen[:, 1]] = True
                m = new_m

            # Skimming + localized intake curtain removes 84% of surface scum and 72% of subsurface core in target
            self.B_surf[m] *= 0.16
            self.B_sub[m] *= 0.28
            self.eco_shutdown_cost_pct += 1.4

        if action.diversion_flushing:
            self.diversion_active = True
            self.eco_shutdown_cost_pct += 1.2

    def step(self) -> Dict:
        for act in self.scheduled_actions:
            if self.step_idx >= act.issued_step + act.lead_time_steps:
                self._apply_intervention(act)

        self.wind_speed_ms, self.wind_u, self.wind_v, self.water_temp_c = self._forcing_at_step(self.step_idx)

        # 1. Vertical migration (Wind mixing vs. Gas-vesicle buoyancy)
        if self.wind_speed_ms > 4.8:
            # Turbulent mixing pushes surface scum down into B_sub
            mix_rate = 0.42
            down_flux = mix_rate * self.B_surf
            self.B_surf -= down_flux
            self.B_sub += down_flux
        else:
            # Calm stratification + warm temp triggers rapid Microcystis surfacing
            buoy_rate = 0.36 + 0.03 * max(0.0, self.water_temp_c - 26.0)
            up_flux = buoy_rate * self.B_sub
            self.B_sub -= up_flux
            self.B_surf += up_flux

        # 2. Horizontal advection (surface scum drifts much faster with wind-driven surface current)
        dr_s = int(round(self.wind_v * 1.15))
        dc_s = int(round(self.wind_u * 1.15))
        surf_adv = np.roll(gaussian_filter(self.B_surf, sigma=1.05, mode="constant"), shift=(dr_s, dc_s), axis=(0, 1))
        if dc_s > 0:
            surf_adv[:, :dc_s] = 0.0
        if dr_s < 0:
            surf_adv[dr_s:, :] = 0.0

        # Subsurface drifts more slowly
        dr_b = int(round(self.wind_v * 0.45))
        dc_b = int(round(self.wind_u * 0.45))
        sub_adv = np.roll(gaussian_filter(self.B_sub, sigma=1.05, mode="constant"), shift=(dr_b, dc_b), axis=(0, 1))
        if dc_b > 0:
            sub_adv[:, :dc_b] = 0.0
        if dr_b < 0:
            sub_adv[dr_b:, :] = 0.0

        # Yangtze-to-Taihu flushing diversion dilutes/deflects bloom near NE intake corridor
        if self.diversion_active:
            surf_adv *= 0.80
            sub_adv *= 0.86

        # Warm-water growth
        growth = 1.0 + (0.045 if self.water_temp_c >= 27.0 else 0.015)
        self.B_surf = np.where(self.basin.water_mask, np.clip(surf_adv * growth, 0.0, 1.35), 0.0)
        self.B_sub = np.where(self.basin.water_mask, np.clip(sub_adv * 1.01, 0.0, 1.35), 0.0)

        # Track intake exposure
        intake_scum = float(np.sum(self.basin.intake_sensitivity * self.B_surf))
        self.peak_intake_scum = max(self.peak_intake_scum, intake_scum)
        self.cumulative_intake_exposure += intake_scum

        self.step_idx += 1
        return self.get_metrics()

    def get_metrics(self) -> Dict:
        # Scale cumulative intake exposure into realistic 0-100% crisis loss
        intake_loss_pct = float(min(85.0, 32.0 * self.cumulative_intake_exposure + 45.0 * self.peak_intake_scum))
        net_prot = float(max(0.0, 100.0 - intake_loss_pct - self.eco_shutdown_cost_pct))

        # 1 cell = 200m x 200m = 0.04 km^2
        surface_scum_km2 = float(np.sum(self.B_surf > 0.14) * 0.04)
        subsurface_bloom_km2 = float(np.sum(self.B_sub > 0.14) * 0.04)

        return {
            "step": self.step_idx,
            "hour": self.step_idx * 6,
            "wind_speed_ms": round(self.wind_speed_ms, 2),
            "water_temp_c": round(self.water_temp_c, 1),
            "surface_scum_km2": round(surface_scum_km2, 2),
            "subsurface_bloom_km2": round(subsurface_bloom_km2, 2),
            "peak_intake_scum": round(self.peak_intake_scum, 3),
            "intake_crisis_loss_pct": round(intake_loss_pct, 2),
            "eco_shutdown_cost_pct": round(self.eco_shutdown_cost_pct, 2),
            "net_intake_protection_pct": round(net_prot, 2),
            "applied_actions": list(self.applied_action_names),
        }
