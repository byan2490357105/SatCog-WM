"""System 1 (<50M-class) On-Board Latent S-G-R-D + PHENIPS Degree-Day World Model for 40N Forest Pest Containment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from .satellite_sensor import PestSatelliteObservation
from .temperate_forest_sim import (
    PestInterventionAction,
    TemperateForestTerrain,
    compute_degree_day_step,
)


@dataclass
class CounterfactualPestPlan:
    plan_name: str
    mode: str
    target_mask: Optional[np.ndarray]
    trap_line_col: Optional[int]
    expected_net_protection_pct: float
    expected_pest_damage_pct: float
    expected_felling_cost_pct: float
    rationale: str


class EdgePestWorldModel:
    """Lightweight ensemble latent world model reconstructing hidden Green-Attack G_t and emergence risk."""

    def __init__(self, terrain: TemperateForestTerrain, n_particles: int = 12, seed: int = 2026):
        self.terrain = terrain
        self.size = terrain.size
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)

        # Ensemble latent states
        self.G_ens = np.full((n_particles, self.size, self.size), 0.01, dtype=np.float64)
        self.R_ens = np.full((n_particles, self.size, self.size), 0.005, dtype=np.float64)
        self.S_ens = 1.0 - self.G_ens - self.R_ens
        self.D_ens = np.zeros((n_particles, self.size, self.size), dtype=np.float64)
        self.DD_ens = np.full(n_particles, 275.0, dtype=np.float64) + self.rng.normal(0.0, 2.0, size=n_particles)
        self.dd_crit = 365.0

        self.prev_est_dd = 275.0
        self.prev_green_ha = 0.0
        self.intervention_active = False
        self.trap_barrier_col: Optional[int] = None

    def register_intervention(self, action: PestInterventionAction) -> None:
        if action.mode == "targeted_pre_emergence":
            self.intervention_active = True
            self.trap_barrier_col = action.trap_line_col
            if action.target_mask is not None:
                m = action.target_mask.astype(bool)
                self.G_ens[:, m] *= 0.14
                self.R_ens[:, m] *= 0.14
                self.S_ens[:, m] *= 0.82

    def update(self, obs: PestSatelliteObservation) -> Dict:
        # 1. Propagate PHENIPS degree-days
        dd_inc = compute_degree_day_step(obs.ambient_temp_c, base_temp_c=8.0, dt_days=2.0)
        self.DD_ens += dd_inc + self.rng.normal(0.0, 0.8, size=self.n_particles)

        # 2. Propagate lightweight S-G-R-D latent prior
        emergence = float(np.mean(self.DD_ens)) >= self.dd_crit
        G_mean = np.mean(self.G_ens, axis=0)
        R_mean = np.mean(self.R_ens, axis=0)
        prior_spread = gaussian_filter(0.05 * G_mean + 0.03 * R_mean, sigma=1.2)
        if emergence:
            dr = int(round(obs.est_wind_v * 2.0))
            dc = int(round(obs.est_wind_u * 2.0))
            adv = np.roll(gaussian_filter(0.35 * G_mean + 0.20 * R_mean, sigma=2.0), shift=(dr, dc), axis=(0, 1))
            if self.trap_barrier_col is not None:
                adv[:, self.trap_barrier_col :] *= 0.22
            prior_spread = 0.55 * adv

        self.G_ens = np.clip(self.G_ens + 0.22 * self.S_ens * prior_spread[None, :, :] - 0.14 * self.G_ens, 0.0, 1.0)
        self.R_ens = np.clip(self.R_ens + 0.14 * self.G_ens - 0.16 * self.R_ens, 0.0, 1.0)
        self.S_ens = np.clip(1.0 - self.G_ens - self.R_ens - self.D_ens, 0.0, 1.0)

        # 3. Assimilate cloud-masked RGB, Red-Edge NDRE, and thin-cloud-penetrating Thermal LST
        valid_opt = ~obs.optical_cloud_mask
        valid_lst = ~obs.lst_cloud_mask

        # Update visible Red-Attack R from RGB where clear
        if np.any(valid_opt):
            rgb_obs = np.where(valid_opt, np.clip(obs.rgb_red_index, 0.0, 1.0), R_mean)
            gain_r = np.where(valid_opt, 0.65, 0.0)
            self.R_ens = np.clip(self.R_ens + gain_r[None, :, :] * (rgb_obs[None, :, :] - self.R_ens), 0.0, 1.0)

        # Infer hidden Green-Attack G from Red-Edge NDRE (sees 0.88 G + 1.0 R) and LST (sees 3.4 G + 1.9 R)
        R_post = np.mean(self.R_ens, axis=0)
        inferred_G_ndre = np.clip((obs.ndre_stress - R_post) / 0.88, 0.0, 1.0)
        inferred_G_lst = np.clip((obs.lst_anomaly_c - 1.9 * R_post) / 3.4, 0.0, 1.0)

        # Fuse NDRE (high SNR when optical clear) + LST (works even under thin optical clouds)
        target_G = np.mean(self.G_ens, axis=0).copy()
        gain_G = np.zeros_like(target_G)

        both_clear = valid_opt & valid_lst
        only_lst = (~valid_opt) & valid_lst
        only_opt = valid_opt & (~valid_lst)

        target_G[both_clear] = 0.62 * inferred_G_ndre[both_clear] + 0.38 * inferred_G_lst[both_clear]
        gain_G[both_clear] = 0.72
        target_G[only_lst] = inferred_G_lst[only_lst]
        gain_G[only_lst] = 0.45
        target_G[only_opt] = inferred_G_ndre[only_opt]
        gain_G[only_opt] = 0.60

        self.G_ens = np.clip(
            self.G_ens + gain_G[None, :, :] * (target_G[None, :, :] - self.G_ens),
            0.0,
            1.0,
        )
        self.S_ens = np.clip(1.0 - self.G_ens - self.R_ens - self.D_ens, 0.0, 1.0)

        est_G = np.mean(self.G_ens, axis=0)
        est_R = np.mean(self.R_ens, axis=0)
        est_DD = float(np.mean(self.DD_ens))
        est_green_ha = float(np.sum(est_G > 0.08))
        est_red_ha = float(np.sum(est_R > 0.10))

        # 4. Predictive-Coding Surprise S_t:
        # Spikes sharply when heatwave pushes DD near/past emergence AND unmitigated hidden Green-Attack threatens core
        dd_rate = max(0.0, est_DD - self.prev_est_dd)
        dd_proximity = float(np.exp(-0.5 * ((max(0.0, self.dd_crit - est_DD)) / 38.0) ** 2))
        unmitigated_green = float(np.sum(est_G > 0.12))
        green_growth = max(0.0, est_green_ha - self.prev_green_ha)

        if not self.intervention_active:
            surprise = 0.55 + 0.045 * dd_rate + 1.45 * dd_proximity * min(1.3, unmitigated_green / 60.0) + 0.02 * green_growth
        else:
            # Post-intervention: stays calm unless emergence just crossed DD_crit or large escape flare-up occurs
            escape_green = float(np.sum(est_G[:, (self.trap_barrier_col or 24) :] > 0.12))
            emergence_pulse = 0.75 if (self.dd_crit <= est_DD <= self.dd_crit + 24.0) else 0.0
            surprise = 0.65 + emergence_pulse + 0.015 * escape_green + 0.015 * green_growth

        # Bounding box of primary hidden Green-Attack hotspot
        hot_idx = np.argwhere(est_G > 0.12)
        if len(hot_idx) > 0:
            r_min, c_min = hot_idx.min(axis=0)
            r_max, c_max = hot_idx.max(axis=0)
            center_r = int(round(float(hot_idx[:, 0].mean())))
            center_c = int(round(float(hot_idx[:, 1].mean())))
        else:
            r_min, c_min, r_max, c_max, center_r, center_c = 25, 10, 38, 22, 31, 16

        days_to_emergence = max(0.0, (self.dd_crit - est_DD) / max(0.5, dd_rate / 2.0))

        self.prev_est_dd = est_DD
        self.prev_green_ha = est_green_ha

        return {
            "step": obs.step,
            "est_G_map": est_G,
            "est_R_map": est_R,
            "est_DD": est_DD,
            "dd_rate": dd_rate,
            "days_to_emergence": days_to_emergence,
            "est_green_attack_ha": est_green_ha,
            "est_red_attack_ha": est_red_ha,
            "surprise_score": float(surprise),
            "hotspot_bbox": (int(r_min), int(c_min), int(r_max), int(c_max)),
            "hotspot_center": (center_r, center_c),
            "cloud_fraction": obs.cloud_fraction,
        }

    def _rollout_plan(
        self,
        est_G: np.ndarray,
        est_R: np.ndarray,
        est_S: np.ndarray,
        est_DD: float,
        wind_u: float,
        wind_v: float,
        mode: str,
        target_mask: Optional[np.ndarray],
        trap_line_col: Optional[int],
        horizon_steps: int = 8,
    ) -> Tuple[float, float, float]:
        """Fast counterfactual forward rollout to quantify Pest Damage vs Healthy-Tree Felling Cost."""
        G = est_G.copy()
        R = est_R.copy()
        S = est_S.copy()
        D_pest = np.zeros_like(G)
        D_cut_healthy = np.zeros_like(G)
        DD = est_DD
        active_trap = None

        for h in range(horizon_steps):
            if h == 1:  # 1-step mobilization lead time
                if mode == "targeted_pre_emergence" and target_mask is not None:
                    m = target_mask.astype(bool)
                    D_cut_healthy[m] += 0.18 * S[m]
                    S[m] *= 0.82
                    G[m] *= 0.12
                    R[m] *= 0.12
                    active_trap = trap_line_col
                elif mode == "blind_wide_clearcut":
                    m = np.zeros_like(G, dtype=bool)
                    m[8:56, 12:34] = True
                    D_cut_healthy[m] += 0.88 * S[m]
                    S[m] *= 0.12
                    G[m] *= 0.08
                    R[m] *= 0.08

            DD += 22.0
            emerg = DD >= self.dd_crit
            if not emerg:
                adv = gaussian_filter(0.045 * G + 0.02 * R, sigma=1.1, mode="constant")
            else:
                src = 1.85 * G + 1.05 * R
                dr = int(round(wind_v * 1.8))
                dc = int(round(wind_u * 1.8))
                adv = np.roll(gaussian_filter(src, sigma=2.0, mode="constant"), shift=(dr, dc), axis=(0, 1))
                if dc > 0:
                    adv[:, :dc] = 0.0
                if active_trap is not None:
                    adv[:, active_trap:] *= 0.15

            beta = 1.55 if emerg else 0.22
            ng = np.clip(beta * self.terrain.conifer_density * S * adv, 0.0, S)
            nr = np.clip(0.18 * G, 0.0, G)
            nd = np.clip(0.18 * R, 0.0, R)
            S = np.clip(S - ng, 0.0, 1.0)
            G = np.clip(G + ng - nr, 0.0, 1.0)
            R = np.clip(R + nr - nd, 0.0, 1.0)
            D_pest = np.clip(D_pest + nd, 0.0, 1.0)

        v = self.terrain.forest_value
        pest_dmg = float(100.0 * np.sum(v * (D_pest + R + 0.85 * G)))
        fell_cost = float(100.0 * np.sum(v * D_cut_healthy))
        net_prot = float(max(0.0, 100.0 - pest_dmg - fell_cost))
        return net_prot, pest_dmg, fell_cost

    def plan_counterfactual_intervention(
        self,
        wm_state: Dict,
        obs: PestSatelliteObservation,
        crew_budget: int = 220,
    ) -> List[CounterfactualPestPlan]:
        est_G = wm_state["est_G_map"]
        est_R = wm_state["est_R_map"]
        est_S = np.clip(1.0 - est_G - est_R, 0.0, 1.0)
        est_DD = wm_state["est_DD"]

        # Build surgical target mask: top crew_budget cells ranked by (est_G + 0.7 * est_R)
        score = est_G + 0.7 * est_R
        flat_idx = np.argsort(score.ravel())[-crew_budget:]
        surgical_mask = np.zeros_like(score, dtype=bool)
        surgical_mask.ravel()[flat_idx] = True

        # Place pheromone trap line just east of the primary hidden Green-Attack front
        r0, c0, r1, c1 = wm_state["hotspot_bbox"]
        trap_col = int(np.clip(c1 + 2, 18, 30))

        candidates = [
            (
                "Targeted_PreEmergence_Sanitation_Plus_Pheromone",
                "targeted_pre_emergence",
                surgical_mask,
                trap_col,
                f"Surgical felling of top {crew_budget} hidden Green-Attack cells + pheromone line at col={trap_col}.",
            ),
            (
                "Blind_Wide_ClearCut",
                "blind_wide_clearcut",
                None,
                None,
                "Indiscriminate corridor clear-cut (r=8..56, c=12..34).",
            ),
            (
                "No_Intervention",
                "none",
                None,
                None,
                "Allow natural degree-day emergence & downwind vector spread.",
            ),
        ]

        plans: List[CounterfactualPestPlan] = []
        for name, mode, mask, tcol, rat in candidates:
            net_p, dmg, cost = self._rollout_plan(
                est_G, est_R, est_S, est_DD, obs.est_wind_u, obs.est_wind_v, mode, mask, tcol
            )
            plans.append(
                CounterfactualPestPlan(
                    plan_name=name,
                    mode=mode,
                    target_mask=mask,
                    trap_line_col=tcol,
                    expected_net_protection_pct=round(net_p, 2),
                    expected_pest_damage_pct=round(dmg, 2),
                    expected_felling_cost_pct=round(cost, 2),
                    rationale=rat,
                )
            )

        plans.sort(key=lambda p: p.expected_net_protection_pct, reverse=True)
        return plans
