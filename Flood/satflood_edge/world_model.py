"""System 1: Always-on lightweight Hydro-Graph + 2D Floodplain Latent World Model."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .satellite_sensor import FloodSatelliteObservation
from .valencia_sim import FloodGateAction, ValenciaWatershed


@dataclass
class HydroPlanEvaluation:
    """Counterfactual hydrological rollout summary for a candidate gate/diversion policy."""

    action: Optional[FloodGateAction]
    expected_urban_loss_pct: float
    cvar85_urban_loss_pct: float
    urban_saved_pct: float
    predicted_peak_m3s: float
    overtopping_risk_pct: float
    predicted_eta_min: Optional[int]
    score: float


class EdgeHydroWorldModel:
    """Coupled 1D-graph + 2D-floodplain ensemble world model running on satellite edge."""

    def __init__(self, watershed: ValenciaWatershed, n_particles: int = 16, seed: int = 17) -> None:
        self.ws = watershed
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)
        self.dt_sec = 1800.0

        # Ensemble latent hydro-graph state.
        self.reach_q = np.tile(np.array([120.0, 180.0, 210.0, 240.0, 250.0, 240.0]), (n_particles, 1))
        self.soil_sat = np.full(n_particles, 0.55, dtype=float)
        self.res_vol = np.full(n_particles, 4_200_000.0, dtype=float)
        self.ret_vol = np.zeros((n_particles, 2), dtype=float)
        self.est_flood_fraction = np.zeros(n_particles, dtype=float)

        # Online convective runoff belief (starts nominal 1.0; adapts on DANA surge surprise).
        self.est_convective_scale = 1.0
        self.prior_upland_rain = 45.0
        self.prior_q4_mean = 250.0
        self.prior_q4_std = 40.0
        self.last_upland_rain = 45.0
        self.gauge_was_alive = True

    def _step_hydro_ensemble(
        self,
        reach_q: np.ndarray,
        soil_sat: np.ndarray,
        res_vol: np.ndarray,
        ret_vol: np.ndarray,
        flood_frac: np.ndarray,
        upland_rain: np.ndarray,
        policy: FloodGateAction,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized counterfactual hydro-graph + overtopping transition across N_p particles."""
        np_cnt = reach_q.shape[0]
        next_soil = np.clip(soil_sat + 0.0022 * upland_rain - 0.015, 0.25, 0.99)
        runoff_coeff = 0.25 + 0.68 * (next_soil ** 1.4)
        inflow = (upland_rain / 1000.0 / 3600.0) * 88_000_000.0 * runoff_coeff

        q_new = np.zeros_like(reach_q)
        q_new[:, 0] = 0.42 * reach_q[:, 0] + 0.58 * np.maximum(40.0, inflow)
        q_new[:, 1] = 0.35 * reach_q[:, 1] + 0.65 * q_new[:, 0]

        next_res = res_vol + q_new[:, 1] * self.dt_sec
        des_rel = policy.reservoir_release_ratio * (next_res / self.dt_sec) * 0.52
        overflow = np.maximum(0.0, (next_res - self.ws.reservoir_cap_m3) / self.dt_sec)
        des_rel = np.where(next_res > self.ws.reservoir_cap_m3, np.maximum(des_rel, overflow + 500.0), des_rel)
        act_rel = np.minimum(des_rel, next_res / self.dt_sec)
        next_res = np.maximum(0.0, next_res - act_rel * self.dt_sec)
        q_new[:, 2] = act_rel

        trib = 0.48 * inflow
        q_mid_gross = 0.30 * reach_q[:, 3] + 0.70 * (q_new[:, 2] + trib)

        next_ret = ret_vol.copy()
        div_n_req = q_mid_gross * policy.diversion_north
        rem_n = np.maximum(0.0, self.ws.retention_caps_m3[0] - next_ret[:, 0])
        div_n = np.minimum(div_n_req, rem_n / self.dt_sec)
        next_ret[:, 0] += div_n * self.dt_sec

        div_s_req = q_mid_gross * policy.diversion_south
        rem_s = np.maximum(0.0, self.ws.retention_caps_m3[1] - next_ret[:, 1])
        div_s = np.minimum(div_s_req, rem_s / self.dt_sec)
        next_ret[:, 1] += div_s * self.dt_sec

        q_new[:, 3] = np.maximum(20.0, q_mid_gross - div_n - div_s)
        q_new[:, 4] = 0.25 * reach_q[:, 4] + 0.75 * q_new[:, 3]
        q_new[:, 5] = 0.20 * reach_q[:, 5] + 0.80 * q_new[:, 4]

        excess_q = np.maximum(0.0, q_new[:, 5] - self.ws.channel_capacity_m3s)
        next_flood = np.clip(flood_frac * 0.92 + (excess_q / 2200.0) * 0.35, 0.0, 1.0)
        return q_new, next_soil, next_res, next_ret, next_flood

    def predict_prior_step(self, active_policy: FloodGateAction) -> None:
        """Advance prior hydrological state by one 30-min step before observing next frame."""
        rain_samples = np.clip(
            self.rng.normal(self.last_upland_rain * 0.88 * self.est_convective_scale, 18.0, size=self.n_particles),
            5.0,
            240.0,
        )
        self.reach_q, self.soil_sat, self.res_vol, self.ret_vol, self.est_flood_fraction = (
            self._step_hydro_ensemble(
                self.reach_q,
                self.soil_sat,
                self.res_vol,
                self.ret_vol,
                self.est_flood_fraction,
                rain_samples,
                active_policy,
            )
        )
        self.prior_upland_rain = float(rain_samples.mean())
        self.prior_q4_mean = float(self.reach_q[:, 4].mean())
        self.prior_q4_std = float(self.reach_q[:, 4].std() + 60.0)

    def assimilate_and_compute_surprise(self, obs: FloodSatelliteObservation) -> Dict[str, float]:
        """Assimilate coarse GPM rain + cloud-penetrating SAR + optional gauge; return surprise S_t."""
        upland_gpm = float(obs.gpm_rain_coarse[:4, :4].mean() / 0.92)
        rain_innov = abs(upland_gpm - self.prior_upland_rain) / 32.0

        sar_swollen = 0.0
        if obs.sar_water_obs is not None:
            sar_swollen = float(obs.sar_water_obs[10:28, 10:28].mean())
        sar_expected = float(np.clip((self.prior_q4_mean - 300.0) / 1400.0, 0.0, 1.0) * 0.35)
        sar_innov = abs(sar_swollen - sar_expected) * 4.5 if obs.sar_water_obs is not None else 0.0

        gauge_lost_shock = 0.0
        if self.gauge_was_alive and obs.ground_gauge_m3s is None:
            gauge_lost_shock = 1.85  # Gauge destroyed by extreme surge!
            self.gauge_was_alive = False

        gauge_innov = 0.0
        if obs.ground_gauge_m3s is not None:
            gauge_innov = abs(obs.ground_gauge_m3s - self.prior_q4_mean) / (self.prior_q4_std + 80.0)

        surprise_score = float(0.55 * rain_innov + 0.30 * sar_innov + 0.25 * gauge_innov + gauge_lost_shock)

        # Online belief update: adapt convective scale & hydrological discharge to observed GPM/SAR/gauge.
        if surprise_score > 1.35 and upland_gpm > 90.0:
            self.est_convective_scale = float(np.clip(upland_gpm / max(40.0, self.prior_upland_rain), 1.0, 1.45))
        else:
            self.est_convective_scale = 0.85 * self.est_convective_scale + 0.15 * 1.0

        self.last_upland_rain = upland_gpm
        if obs.ground_gauge_m3s is not None:
            corr = 0.55 * (obs.ground_gauge_m3s - self.reach_q[:, 4])
            self.reach_q[:, 4] = np.clip(self.reach_q[:, 4] + corr, 20.0, 6000.0)
            self.reach_q[:, 5] = np.clip(0.35 * self.reach_q[:, 5] + 0.65 * self.reach_q[:, 4], 20.0, 6000.0)
        elif obs.sar_water_obs is not None:
            # Gauge is dead: infer midstream discharge directly from cloud-penetrating SAR extent.
            inferred_q4 = 350.0 + sar_swollen * 2800.0
            self.reach_q[:, 4] = np.clip(0.45 * self.reach_q[:, 4] + 0.55 * inferred_q4, 20.0, 6000.0)

        return {
            "surprise_score": surprise_score,
            "est_upland_rain_mmh": upland_gpm,
            "cloud_cover_pct": obs.optical_cloud_cover_pct,
            "est_q_m3s": float(self.reach_q[:, 5].mean()),
            "gauge_alive": 1.0 if obs.ground_gauge_m3s is not None else 0.0,
        }

    def plan_hydro_interventions(
        self,
        candidates: List[FloodGateAction],
        current_step: int,
        horizon: int = 8,
    ) -> Tuple[List[HydroPlanEvaluation], float]:
        """Run fast counterfactual hydro-graph rollouts & compute downstream urban ETA."""
        t0 = time.perf_counter()

        def rollout_policy(pol: FloodGateAction) -> Tuple[np.ndarray, float, float, Optional[int]]:
            rq = self.reach_q.copy()
            ss = self.soil_sat.copy()
            rv = self.res_vol.copy()
            rt = self.ret_vol.copy()
            ff = self.est_flood_fraction.copy()

            peak_q = float(rq[:, 5].mean())
            eta_step: Optional[int] = None
            base_rain = max(self.last_upland_rain, 120.0 if self.est_convective_scale > 1.05 else self.last_upland_rain)

            for k in range(horizon):
                rain_k = np.clip(
                    self.rng.normal(base_rain * (0.94 ** k), 16.0, size=self.n_particles),
                    15.0,
                    220.0,
                )
                rq, ss, rv, rt, ff = self._step_hydro_ensemble(rq, ss, rv, rt, ff, rain_k, pol)
                mean_q5 = float(rq[:, 5].mean())
                peak_q = max(peak_q, mean_q5)
                if eta_step is None and mean_q5 > self.ws.channel_capacity_m3s:
                    eta_step = (k + 1) * 30  # minutes until overtopping wave arrives

            losses = np.clip(ff * 100.0, 0.0, 100.0)
            overtop_risk = float((rq[:, 5] > self.ws.channel_capacity_m3s).mean() * 100.0)
            return losses, peak_q, overtop_risk, eta_step

        no_act = FloodGateAction("No_Action", 0.65, 0.0, 0.0, current_step, 0)
        no_act_losses, _, _, _ = rollout_policy(no_act)
        no_act_mean = float(no_act_losses.mean())

        evals: List[HydroPlanEvaluation] = []
        for cand in candidates:
            losses, peak_q, overtop_risk, eta_min = rollout_policy(cand)
            mean_loss = float(losses.mean())
            cvar85 = float(np.percentile(losses, 85))
            saved = max(0.0, no_act_mean - mean_loss)
            # Penalize peak-stacking surges and extreme CVaR tail inundation.
            score = mean_loss + 0.40 * cvar85 + 0.012 * max(0.0, peak_q - self.ws.channel_capacity_m3s)
            evals.append(
                HydroPlanEvaluation(
                    action=cand,
                    expected_urban_loss_pct=mean_loss,
                    cvar85_urban_loss_pct=cvar85,
                    urban_saved_pct=saved,
                    predicted_peak_m3s=peak_q,
                    overtopping_risk_pct=overtop_risk,
                    predicted_eta_min=eta_min,
                    score=score,
                )
            )

        evals.sort(key=lambda e: e.score)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return evals, latency_ms
