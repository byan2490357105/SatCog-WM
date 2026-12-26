"""System 1: Always-on lightweight Geotechnical-Cascade Latent World Model."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .noto_sim import GeoInterventionAction
from .satellite_sensor import GeoSatelliteObservation


@dataclass
class CascadePlanEvaluation:
    """Counterfactual rollout summary for a phased landslide-dam & lifeline plan."""

    plan_name: str
    first_action: GeoInterventionAction
    second_action: Optional[GeoInterventionAction]
    breach_risk_pct: float
    time_to_breach_hr: Optional[float]
    secondary_collapse_trap_risk_pct: float
    expected_protection_pct: float
    cvar85_loss_pct: float
    score: float


class EdgeGeoCascadeWorldModel:
    """Ensemble geotechnical world model inferring hidden FS_t and barrier-lake cascade risk."""

    def __init__(self, n_particles: int = 16, seed: int = 99) -> None:
        self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)

        # Latent particles: hidden FS[4], lake_level_m, dam_seepage, spillway_done, route249_open, detour_open
        self.fs = np.tile(np.array([1.22, 1.85, 1.48, 1.32]), (n_particles, 1))
        self.lake_m = np.full(n_particles, 13.8, dtype=float)
        self.seepage = np.full(n_particles, 0.15, dtype=float)
        self.spillway_done = np.zeros(n_particles, dtype=bool)
        self.r249_open = np.zeros(n_particles, dtype=bool)
        self.detour_open = np.zeros(n_particles, dtype=bool)

        self.prior_lake_m = 13.8
        self.prior_creep_r249 = 5.5

    def _step_particles(
        self,
        fs: np.ndarray,
        lake_m: np.ndarray,
        seepage: np.ndarray,
        sp_done: np.ndarray,
        r249_open: np.ndarray,
        det_open: np.ndarray,
        pga: np.ndarray,
        rain: np.ndarray,
        active_task: Optional[str],
        task_done_now: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp_next = sp_done.copy()
        r249_next = r249_open.copy()
        det_next = det_open.copy()
        if task_done_now and active_task is not None:
            if active_task == "EXCAVATE_SPILLWAY":
                sp_next[:] = True
            elif active_task == "CLEAR_ROUTE249":
                r249_next[:] = True
            elif active_task == "CLEAR_INLAND_DETOUR":
                det_next[:] = True

        s_drop = pga[:, None] * np.array([0.52, 0.14, 0.28, 0.32])[None, :]
        p_drop = rain[:, None] * np.array([0.0022, 0.0006, 0.0012, 0.0014])[None, :]
        next_fs = np.clip(fs - s_drop - p_drop, 0.55, 2.5)

        collapsed_r249 = next_fs[:, 0] < 1.0
        trap_hit = collapsed_r249 & (r249_next | (active_task == "CLEAR_ROUTE249"))
        r249_next = r249_next & (~collapsed_r249)

        inflow = 0.52 + 0.032 * rain + np.where(next_fs[:, 2] < 1.0, 0.25, 0.0)
        outflow = np.where(sp_next, 0.92, 0.10)
        next_lake = np.clip(lake_m + inflow - outflow, 8.0, 25.0)
        next_seep = np.clip(seepage + 0.18 * pga + 0.02 * np.maximum(0.0, next_lake - 17.5), 0.0, 1.0)
        return next_fs, next_lake, next_seep, sp_next, r249_next, det_next, trap_hit

    def predict_prior_step(self, current_task: Optional[GeoInterventionAction], task_progress: int) -> None:
        pga_s = np.clip(self.rng.normal(0.08, 0.02, size=self.n_particles), 0.02, 0.5)
        rain_s = np.clip(self.rng.normal(8.0, 2.0, size=self.n_particles), 1.0, 35.0)
        t_name = current_task.target_task if current_task is not None else None
        done_now = current_task is not None and (task_progress + 1 >= current_task.lead_time_steps)
        self.fs, self.lake_m, self.seepage, self.spillway_done, self.r249_open, self.detour_open, _ = (
            self._step_particles(
                self.fs,
                self.lake_m,
                self.seepage,
                self.spillway_done,
                self.r249_open,
                self.detour_open,
                pga_s,
                rain_s,
                t_name,
                done_now,
            )
        )
        self.prior_lake_m = float(self.lake_m.mean())
        self.prior_creep_r249 = float(1.8 * np.exp(2.6 * np.clip(1.65 - self.fs[:, 0].mean(), 0.0, 1.1)))

    def assimilate_and_compute_surprise(self, obs: GeoSatelliteObservation) -> Dict[str, float]:
        """Snow-filtered polarimetric coherence + InSAR creep -> latent FS_t update & surprise S_t."""
        # Filter winter snow decorrelation using polarimetric snow score.
        snow_filtered_decorr = max(0.0, obs.raw_sar_coherence_drop - 0.85 * obs.pol_snow_filter_score)

        # Invert surface InSAR creep velocity to latent Factor of Safety FS_t.
        inferred_fs = np.clip(1.65 - np.log(np.maximum(obs.insar_creep_mm_hr, 1.8) / 1.8) / 2.6, 0.60, 2.2)
        self.fs = 0.45 * self.fs + 0.55 * inferred_fs[None, :]

        # Invert SAR lake area to water level.
        inferred_lake_m = float(8.0 + (obs.sar_lake_area_km2 / 0.35) ** (1.0 / 1.35))
        self.lake_m = np.clip(0.45 * self.lake_m + 0.55 * inferred_lake_m, 8.0, 25.0)

        creep_innov = abs(float(obs.insar_creep_mm_hr[0]) - self.prior_creep_r249) / 6.5
        lake_innov = abs(inferred_lake_m - self.prior_lake_m) / 0.9
        seismic_shock = 1.65 if obs.seismic_pga_g >= 0.22 else 0.0
        geo_decorr_shock = 0.85 * snow_filtered_decorr

        surprise_score = float(0.45 * creep_innov + 0.40 * lake_innov + seismic_shock + geo_decorr_shock)
        return {
            "surprise_score": surprise_score,
            "est_fs_r249": float(self.fs[:, 0].mean()),
            "est_fs_detour": float(self.fs[:, 1].mean()),
            "est_lake_m": float(self.lake_m.mean()),
            "snow_filtered_decorr": snow_filtered_decorr,
            "raw_coherence_drop": obs.raw_sar_coherence_drop,
        }

    def plan_cascade_intervention(
        self,
        plans: List[Tuple[str, GeoInterventionAction, Optional[GeoInterventionAction]]],
        horizon: int = 10,
    ) -> Tuple[List[CascadePlanEvaluation], float]:
        """Evaluate multi-phase cascade-breaking engineering sequences in latent space."""
        t0 = time.perf_counter()
        evals: List[CascadePlanEvaluation] = []

        for plan_name, act1, act2 in plans:
            fs = self.fs.copy()
            lake = self.lake_m.copy()
            seep = self.seepage.copy()
            sp = self.spillway_done.copy()
            r249 = self.r249_open.copy()
            det = self.detour_open.copy()

            breached = np.zeros(self.n_particles, dtype=bool)
            trapped = np.zeros(self.n_particles, dtype=bool)
            rescued = np.zeros(self.n_particles, dtype=float)
            ttb_steps: List[int] = []

            # Simulate plausible aftershock risk weighted by low FS_r249.
            pga_base = np.where(self.rng.random(self.n_particles) < 0.65, 0.30, 0.08)

            prog = 0
            cur_act: Optional[GeoInterventionAction] = act1
            phase = 1

            for k in range(horizon):
                pga_k = np.where(k == 2, pga_base, np.full(self.n_particles, 0.07))
                rain_k = np.full(self.n_particles, 24.0 if k == 2 else 8.0)
                t_name = cur_act.target_task if cur_act is not None and cur_act.target_task != "NONE" else None
                prog_next = prog + 1
                done_now = cur_act is not None and t_name is not None and prog_next >= cur_act.lead_time_steps

                fs, lake, seep, sp, r249, det, hit = self._step_particles(
                    fs, lake, seep, sp, r249, det, pga_k, rain_k, t_name, done_now
                )
                trapped |= hit
                newly_breached = (~breached) & ((lake >= 21.5) | ((lake >= 20.2) & (seep > 0.72)))
                if np.any(newly_breached):
                    ttb_steps.append((k + 1) * 3)
                breached |= newly_breached
                rescued = np.where(r249 | det, np.minimum(100.0, rescued + 24.0), rescued)

                if done_now:
                    prog = 0
                    if phase == 1 and act2 is not None:
                        cur_act = act2
                        phase = 2
                    else:
                        cur_act = None
                else:
                    prog = prog_next

            downstream_prot = np.where(breached, 0.0, 100.0)
            crew_safe = np.where(trapped, 0.0, 100.0)
            prot = 0.55 * downstream_prot + 0.35 * rescued + 0.10 * crew_safe
            losses = 100.0 - prot
            mean_prot = float(prot.mean())
            cvar85_loss = float(np.percentile(losses, 85))
            breach_risk = float(breached.mean() * 100.0)
            trap_risk = float(trapped.mean() * 100.0)
            ttb_hr = float(np.mean(ttb_steps)) if ttb_steps else None
            score = float(losses.mean()) + 0.45 * cvar85_loss + 0.25 * trap_risk

            evals.append(
                CascadePlanEvaluation(
                    plan_name=plan_name,
                    first_action=act1,
                    second_action=act2,
                    breach_risk_pct=breach_risk,
                    time_to_breach_hr=ttb_hr,
                    secondary_collapse_trap_risk_pct=trap_risk,
                    expected_protection_pct=mean_prot,
                    cvar85_loss_pct=cvar85_loss,
                    score=score,
                )
            )

        evals.sort(key=lambda e: e.score)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return evals, latency_ms
