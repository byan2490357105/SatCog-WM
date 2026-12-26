"""System 1: Always-on lightweight Moving Asymmetric Vortex & Storm-Surge World Model."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .satellite_sensor import TyphoonSatelliteObservation
from .yagi_sim import CoastalCorridor, CoastalDefenseAction, holland_asymmetric_wind_and_surge


@dataclass
class CoastalPlanEvaluation:
    """Counterfactual rollout summary for a sectorized coastal defense policy."""

    action: CoastalDefenseAction
    expected_infra_damage_pct: float
    cvar85_infra_damage_pct: float
    expected_lockdown_loss_pct: float
    expected_net_protection_pct: float
    predicted_surges_m: Tuple[float, float, float]
    score: float


class EdgeTyphoonWorldModel:
    """Ensemble latent Holland-vortex + storm-surge world model running on satellite edge."""

    def __init__(self, corridor: CoastalCorridor, n_particles: int = 16, seed: int = 33) -> None:
        self.corridor = corridor
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)

        # Vortex ensemble initialized to stale NWP forecast (headed toward Sector_S, no RI).
        self.eye_r = np.full(n_particles, 42.0, dtype=float)
        self.eye_c = np.full(n_particles, 52.0, dtype=float)
        self.vel_r = np.full(n_particles, 0.15, dtype=float)
        self.vel_c = np.full(n_particles, -2.4, dtype=float)
        self.vmax_kt = np.full(n_particles, 88.0, dtype=float)
        self.p_min_hpa = np.full(n_particles, 964.0, dtype=float)
        self.ri_rate = np.full(n_particles, 1.0, dtype=float)

        self.prior_tb_k = 232.0 - 0.30 * 88.0
        self.prior_eye_r = 42.0
        self.prior_eye_c = 52.0

    def predict_prior_step(self) -> None:
        """Advance latent vortex ensemble by 2 hours."""
        noise_r = self.rng.normal(0.0, 0.35, size=self.n_particles)
        noise_c = self.rng.normal(0.0, 0.35, size=self.n_particles)
        self.eye_r = np.clip(self.eye_r + self.vel_r + noise_r, 6.0, 58.0)
        self.eye_c = np.clip(self.eye_c + self.vel_c + noise_c, 4.0, 60.0)

        over_sea = self.eye_c > self.corridor.coast_col
        self.vmax_kt = np.where(
            over_sea,
            np.clip(self.vmax_kt + self.ri_rate + self.rng.normal(0.0, 2.0, self.n_particles), 45.0, 160.0),
            np.clip(self.vmax_kt - 15.0, 45.0, 160.0),
        )
        self.p_min_hpa = np.clip(1010.0 - 0.68 * self.vmax_kt, 902.0, 995.0)
        self.prior_tb_k = float(232.0 - 0.30 * self.vmax_kt.mean())
        self.prior_eye_r = float(self.eye_r.mean())
        self.prior_eye_c = float(self.eye_c.mean())

    def assimilate_and_compute_surprise(self, obs: TyphoonSatelliteObservation) -> Dict[str, float]:
        """Bypass scatterometer saturation via Himawari IR Tb cooling + SAR core wind."""
        # Invert Himawari IR eyewall Tb to latent wind intensity.
        ir_inferred_vmax = float(np.clip((232.0 - obs.himawari_eyewall_tb_k) / 0.30, 40.0, 165.0))
        if obs.sar_core_vmax_kt is not None:
            fused_vmax = 0.45 * ir_inferred_vmax + 0.55 * obs.sar_core_vmax_kt
        else:
            # Trust IR over saturated scatterometer when scatterometer hits >=72 kt ceiling.
            fused_vmax = ir_inferred_vmax if obs.scatterometer_vmax_kt >= 72.0 else 0.5 * (ir_inferred_vmax + obs.scatterometer_vmax_kt)

        tb_innov = max(0.0, self.prior_tb_k - obs.himawari_eyewall_tb_k) / 2.2
        track_innov = float(np.hypot(obs.himawari_eye_rc[0] - self.prior_eye_r, obs.himawari_eye_rc[1] - self.prior_eye_c)) / 0.9
        sar_innov = abs(obs.sar_core_vmax_kt - float(self.vmax_kt.mean())) / 14.0 if obs.sar_core_vmax_kt is not None else 0.0

        surprise_score = float(0.45 * tb_innov + 0.45 * track_innov + 0.35 * sar_innov)

        # Online adaptation of RI rate & northward drift velocity when surprise spikes.
        dr_obs = obs.himawari_eye_rc[0] - self.prior_eye_r
        if surprise_score > 1.35:
            if dr_obs < -0.5:
                self.vel_r = np.clip(self.vel_r + 0.65 * dr_obs, -2.1, 1.0)
            dv = fused_vmax - float(self.vmax_kt.mean())
            if dv > 4.0:
                self.ri_rate = np.clip(self.ri_rate + 0.45 * dv, 1.0, 10.5)

        self.eye_r = 0.35 * self.eye_r + 0.65 * obs.himawari_eye_rc[0]
        self.eye_c = 0.35 * self.eye_c + 0.65 * obs.himawari_eye_rc[1]
        self.vmax_kt = 0.35 * self.vmax_kt + 0.65 * fused_vmax
        self.p_min_hpa = np.clip(1010.0 - 0.68 * self.vmax_kt, 902.0, 995.0)

        return {
            "surprise_score": surprise_score,
            "est_vmax_kt": float(self.vmax_kt.mean()),
            "scat_vmax_kt": obs.scatterometer_vmax_kt,
            "est_p_min_hpa": float(self.p_min_hpa.mean()),
            "est_vel_r": float(self.vel_r.mean()),
            "est_ri_rate": float(self.ri_rate.mean()),
            "tb_k": obs.himawari_eyewall_tb_k,
        }

    def plan_coastal_defense(
        self,
        candidates: List[CoastalDefenseAction],
        current_levels: List[int],
        current_step: int,
        horizon: int = 8,
    ) -> Tuple[List[CoastalPlanEvaluation], float]:
        """Fast parallel counterfactual rollouts of moving Holland vortex & sectorized defense."""
        t0 = time.perf_counter()
        rr, cc = np.mgrid[0 : self.corridor.size, 0 : self.corridor.size]
        c_col = self.corridor.coast_col
        w = np.array(self.corridor.asset_weights)
        evals: List[CoastalPlanEvaluation] = []

        for cand in candidates:
            er = self.eye_r.copy()
            ec = self.eye_c.copy()
            vr = self.vel_r.copy() + self.rng.normal(0.0, 0.20, self.n_particles)
            vc = self.vel_c.copy()
            vm = self.vmax_kt.copy()
            pm = self.p_min_hpa.copy()

            infra_dmg = np.zeros((self.n_particles, 3), dtype=float)
            lock_cost = np.zeros((self.n_particles, 3), dtype=float)
            peak_surge = np.zeros((self.n_particles, 3), dtype=float)

            for k in range(horizon):
                er = np.clip(er + vr, 6.0, 58.0)
                ec = np.clip(ec + vc, 4.0, 60.0)
                over_sea = ec > c_col
                vm = np.where(over_sea, np.clip(vm + self.ri_rate, 45.0, 155.0), np.clip(vm - 15.0, 45.0, 155.0))
                pm = np.clip(1010.0 - 0.68 * vm, 905.0, 995.0)

                levels = cand.sector_levels if k >= cand.lead_time_steps else tuple(current_levels)
                for p in range(self.n_particles):
                    w_kt, s_m = holland_asymmetric_wind_and_surge(er[p], ec[p], vm[p], pm[p], vr[p], vc[p], rr, cc)
                    for s_idx, (r0, r1) in enumerate(self.corridor.sector_rows):
                        sw = float(w_kt[r0:r1, c_col - 2 : c_col + 2].max())
                        ss = float(s_m[r0:r1, c_col - 1 : c_col + 2].max())
                        peak_surge[p, s_idx] = max(peak_surge[p, s_idx], ss)
                        lvl = levels[s_idx]
                        mit = {0: 1.0, 1: 0.52, 2: 0.16}[lvl]
                        wall_h = self.corridor.seawall_heights_m[s_idx]
                        s_ex = max(0.0, ss - wall_h * (1.0 if lvl == 0 else 1.28 if lvl == 1 else 1.60))
                        w_ex = max(0.0, sw - 78.0) / 70.0
                        infra_dmg[p, s_idx] = min(1.0, infra_dmg[p, s_idx] + mit * (0.48 * s_ex + 0.34 * (w_ex ** 1.4)))
                        lock_cost[p, s_idx] = min(0.35, lock_cost[p, s_idx] + {0: 0.0, 1: 0.006, 2: 0.014}[lvl])

            tot_dmg = (infra_dmg * w[None, :]).sum(axis=1) * 100.0
            tot_lock = (lock_cost * w[None, :]).sum(axis=1) * 100.0
            net_prot = np.maximum(0.0, 100.0 - tot_dmg - tot_lock)
            mean_dmg = float(tot_dmg.mean())
            cvar85 = float(np.percentile(tot_dmg, 85))
            mean_lock = float(tot_lock.mean())
            mean_net = float(net_prot.mean())
            mean_surges = tuple(float(x) for x in peak_surge.mean(axis=0))
            score = mean_dmg + 0.40 * cvar85 + 1.15 * mean_lock

            evals.append(
                CoastalPlanEvaluation(
                    action=cand,
                    expected_infra_damage_pct=mean_dmg,
                    cvar85_infra_damage_pct=cvar85,
                    expected_lockdown_loss_pct=mean_lock,
                    expected_net_protection_pct=mean_net,
                    predicted_surges_m=(mean_surges[0], mean_surges[1], mean_surges[2]),
                    score=score,
                )
            )

        evals.sort(key=lambda e: e.score)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return evals, latency_ms
