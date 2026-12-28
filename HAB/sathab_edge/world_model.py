"""System 1 (<50M-class) Two-Layer Subsurface-Surface Buoyancy World Model for Lake Taihu HAB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from .satellite_sensor import HABSatelliteObservation
from .taihu_lake_sim import TaihuLakeBasin


@dataclass
class CounterfactualHABPlan:
    plan_name: str
    mode: str
    target_mask: Optional[np.ndarray]
    diversion_flushing: bool
    expected_net_protection_pct: float
    expected_intake_loss_pct: float
    expected_eco_cost_pct: float
    rationale: str


class EdgeHABWorldModel:
    """Two-layer ensemble world model tracking hidden subsurface B_sub during wind mixing."""

    def __init__(self, basin: TaihuLakeBasin, n_particles: int = 12, seed: int = 2026):
        self.basin = basin
        self.size = basin.size
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)

        # Initialize with prior knowledge of chronic offshore cyanobacterial seed bank + early FAI
        prior = 0.72 * basin.initial_biomass
        self.B_sub_ens = np.repeat(prior[None, :, :], n_particles, axis=0) + self.rng.normal(0.0, 0.02, (n_particles, self.size, self.size))
        self.B_sub_ens = np.where(basin.water_mask[None, :, :], np.clip(self.B_sub_ens, 0.0, 1.35), 0.0)
        self.B_surf_ens = 0.16 * self.B_sub_ens.copy()

        self.prev_wind_ms = 7.2
        self.intervention_active = False
        self.diversion_active = False

    def register_intervention(self, mode: str, target_mask: Optional[np.ndarray], diversion_flushing: bool) -> None:
        if mode == "targeted_pre_surfacing":
            self.intervention_active = True
            self.diversion_active = diversion_flushing
            if target_mask is not None:
                m = target_mask.astype(bool) & self.basin.water_mask
                self.B_surf_ens[:, m] *= 0.16
                self.B_sub_ens[:, m] *= 0.28

    def update(self, obs: HABSatelliteObservation) -> Dict:
        mean_wst = float(np.nanmean(obs.wst_c)) if np.any(~np.isnan(obs.wst_c)) else 26.5

        # 1. Forward two-layer vertical migration + horizontal drift
        if obs.sar_wind_speed_ms > 4.8:
            flux = 0.42 * self.B_surf_ens
            self.B_surf_ens -= flux
            self.B_sub_ens += flux
        else:
            buoy = 0.36 + 0.03 * max(0.0, mean_wst - 26.0)
            flux = buoy * self.B_sub_ens
            self.B_sub_ens -= flux
            self.B_surf_ens += flux

        dr_s = int(round(obs.sar_wind_v * 1.15))
        dc_s = int(round(obs.sar_wind_u * 1.15))
        dr_b = int(round(obs.sar_wind_v * 0.45))
        dc_b = int(round(obs.sar_wind_u * 0.45))

        for k in range(self.n_particles):
            sa = np.roll(gaussian_filter(self.B_surf_ens[k], sigma=1.05, mode="constant"), shift=(dr_s, dc_s), axis=(0, 1))
            sb = np.roll(gaussian_filter(self.B_sub_ens[k], sigma=1.05, mode="constant"), shift=(dr_b, dc_b), axis=(0, 1))
            if self.diversion_active:
                sa *= 0.80
                sb *= 0.86
            self.B_surf_ens[k] = np.where(self.basin.water_mask, np.clip(sa * 1.03, 0.0, 1.35), 0.0)
            self.B_sub_ens[k] = np.where(self.basin.water_mask, np.clip(sb * 1.01, 0.0, 1.35), 0.0)

        # 2. Assimilate cloud-masked optical FAI into B_surf ONLY (respecting optical blindness to B_sub!)
        valid_fai = (~obs.optical_cloud_mask) & self.basin.water_mask
        if np.any(valid_fai):
            fai_obs = np.where(valid_fai, np.clip(obs.fai_surface, 0.0, 1.5), np.mean(self.B_surf_ens, axis=0))
            gain = np.where(valid_fai, 0.68, 0.0)
            self.B_surf_ens = np.clip(self.B_surf_ens + gain[None, :, :] * (fai_obs[None, :, :] - self.B_surf_ens), 0.0, 1.35)

            # During calm stratification, surface FAI anomaly also updates subsurface residual via buoyancy coupling
            if obs.sar_wind_speed_ms <= 4.8:
                res = fai_obs - np.mean(self.B_surf_ens, axis=0)
                self.B_sub_ens = np.clip(self.B_sub_ens + 0.25 * gain[None, :, :] * res[None, :, :], 0.0, 1.35)

        est_B_surf = np.mean(self.B_surf_ens, axis=0)
        est_B_sub = np.mean(self.B_sub_ens, axis=0)
        est_surf_km2 = float(np.sum(est_B_surf > 0.14) * 0.04)
        est_sub_km2 = float(np.sum(est_B_sub > 0.14) * 0.04)

        # 3. Predictive-Coding Surprise S_t:
        # Spikes sharply when SAR wind drops below mixing threshold (<4.8 m/s) while hidden B_sub is large!
        wind_drop = max(0.0, self.prev_wind_ms - obs.sar_wind_speed_ms)
        strat_regime = 1.0 if obs.sar_wind_speed_ms <= 4.8 else 0.0
        intake_threat = float(np.sum(self.basin.intake_sensitivity * (est_B_surf + 0.65 * est_B_sub)))

        if not self.intervention_active:
            surprise = 0.55 + 1.55 * strat_regime * min(1.3, est_sub_km2 / 8.0) + 0.45 * wind_drop + 2.8 * intake_threat
        else:
            # Post-intervention: stays calm unless high residual scum threatens intakes
            surprise = 0.60 + 8.5 * float(np.sum(self.basin.intake_sensitivity * (est_B_surf + 0.5 * est_B_sub)))

        self.prev_wind_ms = obs.sar_wind_speed_ms

        hot_idx = np.argwhere((est_B_sub + est_B_surf) > 0.18)
        if len(hot_idx) > 0:
            r0, c0 = hot_idx.min(axis=0)
            r1, c1 = hot_idx.max(axis=0)
        else:
            r0, c0, r1, c1 = 26, 18, 42, 34

        return {
            "step": obs.step,
            "est_B_surf": est_B_surf,
            "est_B_sub": est_B_sub,
            "est_surf_km2": est_surf_km2,
            "est_sub_km2": est_sub_km2,
            "sar_wind_speed_ms": obs.sar_wind_speed_ms,
            "mean_wst_c": mean_wst,
            "intake_threat": intake_threat,
            "surprise_score": float(surprise),
            "bloom_bbox": (int(r0), int(c0), int(r1), int(c1)),
            "cloud_fraction": obs.cloud_fraction,
        }

    def _rollout_plan(
        self,
        est_surf: np.ndarray,
        est_sub: np.ndarray,
        obs: HABSatelliteObservation,
        mode: str,
        target_mask: Optional[np.ndarray],
        diversion: bool,
        horizon: int = 8,
    ) -> Tuple[float, float, float]:
        bs = est_surf.copy()
        bb = est_sub.copy()
        eco_cost = 0.0
        div_on = False
        cum_exp = 0.0
        peak_scum = 0.0

        for h in range(horizon):
            if h == 1:
                if mode == "targeted_pre_surfacing" and target_mask is not None:
                    m = target_mask.astype(bool) & self.basin.water_mask
                    bs[m] *= 0.16
                    bb[m] *= 0.28
                    eco_cost += 1.4
                    if diversion:
                        div_on = True
                        eco_cost += 1.2
                elif mode == "blind_lakewide_shutdown":
                    bs *= 0.28
                    bb *= 0.42
                    eco_cost += 25.5

            flux = 0.42 * bb
            bb -= flux
            bs += flux
            dr_s = int(round(obs.sar_wind_v * 1.15))
            dc_s = int(round(obs.sar_wind_u * 1.15))
            bs = np.roll(gaussian_filter(bs, sigma=1.05, mode="constant"), shift=(dr_s, dc_s), axis=(0, 1))
            if div_on:
                bs *= 0.80
                bb *= 0.86
            bs = np.where(self.basin.water_mask, np.clip(bs * 1.03, 0.0, 1.35), 0.0)
            scum = float(np.sum(self.basin.intake_sensitivity * bs))
            peak_scum = max(peak_scum, scum)
            cum_exp += scum

        loss = float(min(85.0, 32.0 * cum_exp + 45.0 * peak_scum))
        net = float(max(0.0, 100.0 - loss - eco_cost))
        return net, loss, eco_cost

    def plan_counterfactual_intervention(
        self,
        wm_state: Dict,
        obs: HABSatelliteObservation,
        skimmer_budget: int = 240,
    ) -> List[CounterfactualHABPlan]:
        est_surf = wm_state["est_B_surf"]
        est_sub = wm_state["est_B_sub"]

        # Weight subsurface + surface biomass along intake approach corridor
        priority = (est_surf + 0.9 * est_sub) * (0.4 + 2.5 * self.basin.intake_sensitivity / max(1e-6, float(np.max(self.basin.intake_sensitivity))))
        flat_idx = np.argsort(priority.ravel())[-skimmer_budget:]
        surgical_mask = np.zeros_like(priority, dtype=bool)
        surgical_mask.ravel()[flat_idx] = True

        candidates = [
            (
                "Targeted_PreSurfacing_Skimming_Plus_Diversion",
                "targeted_pre_surfacing",
                surgical_mask,
                True,
                f"Deploy skimmer fleet on top {skimmer_budget} surfacing hotspot cells + Yangtze-Taihu intake flushing.",
            ),
            (
                "Blind_Lakewide_Algicide_Shutdown",
                "blind_lakewide_shutdown",
                None,
                False,
                "Blanket chemical algicide & municipal water shutdown.",
            ),
            (
                "No_Intervention",
                "none",
                None,
                False,
                "Allow wind-calm surfacing & onshore intake drift.",
            ),
        ]

        plans: List[CounterfactualHABPlan] = []
        for name, mode, mask, div, rat in candidates:
            net_p, loss, cost = self._rollout_plan(est_surf, est_sub, obs, mode, mask, div)
            plans.append(
                CounterfactualHABPlan(
                    plan_name=name,
                    mode=mode,
                    target_mask=mask,
                    diversion_flushing=div,
                    expected_net_protection_pct=round(net_p, 2),
                    expected_intake_loss_pct=round(loss, 2),
                    expected_eco_cost_pct=round(cost, 2),
                    rationale=rat,
                )
            )
        plans.sort(key=lambda p: p.expected_net_protection_pct, reverse=True)
        return plans
