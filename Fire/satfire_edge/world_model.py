"""System 1: Always-on lightweight latent world model (<50M class) with predictive-coding surprise."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from .california_sim import CaliforniaLandscape, FirebreakAction
from .satellite_sensor import SatelliteObservation


@dataclass
class GroundSensorObservation:
    """Degraded local ground-sensor network observation (subject to wildland blind zones & outage)."""

    step: int
    detected_fire_mask: np.ndarray  # (H, W) bool
    observed_wind_mph: Optional[float]
    observed_wind_dir: Optional[Tuple[float, float]]
    any_ignition_detected: bool
    surviving_count: int


class GroundSensorNetwork:
    """Fixed terrestrial weather/thermal sensor network with realistic WUI concentration & outages."""

    def __init__(
        self,
        landscape: CaliforniaLandscape,
        n_stations: int = 24,
        outage_frac: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.shape = (landscape.size, landscape.size)
        rng = np.random.default_rng(seed)
        # Stations cluster realistically near WUI & roads; deep NE backcountry canyons are sparse.
        rr, cc = np.mgrid[0:landscape.size, 0:landscape.size]
        prob_map = 0.05 + 2.5 * landscape.wui_value + 0.45 * landscape.existing_road.astype(float)
        prob_map = np.where((rr < 24) & (cc > 36), prob_map * 0.15, prob_map)
        prob_flat = (prob_map / prob_map.sum()).ravel()
        chosen = rng.choice(landscape.size * landscape.size, size=n_stations, replace=False, p=prob_flat)
        all_coords = [(int(idx // landscape.size), int(idx % landscape.size)) for idx in chosen]

        n_down = int(round(n_stations * np.clip(outage_frac, 0.0, 1.0)))
        down_indices = set(rng.choice(n_stations, size=n_down, replace=False).tolist()) if n_down > 0 else set()
        self.active_stations = [pt for i, pt in enumerate(all_coords) if i not in down_indices]

        self.coverage_mask = np.zeros(self.shape, dtype=bool)
        for r, c in self.active_stations:
            r0, r1 = max(0, r - 3), min(landscape.size, r + 4)
            c0, c1 = max(0, c - 3), min(landscape.size, c + 4)
            self.coverage_mask[r0:r1, c0:c1] = True

    def observe(
        self,
        active_fire: np.ndarray,
        wind_mph: float,
        wind_dir: Tuple[float, float],
        step: int,
    ) -> GroundSensorObservation:
        detected = active_fire & self.coverage_mask
        any_det = bool(np.any(detected))
        # Wind telemetry only available if surviving stations remain near the fire or WUI.
        has_wind = len(self.active_stations) > 0 and any_det
        return GroundSensorObservation(
            step=step,
            detected_fire_mask=detected,
            observed_wind_mph=float(wind_mph) if has_wind else None,
            observed_wind_dir=wind_dir if has_wind else None,
            any_ignition_detected=any_det,
            surviving_count=len(self.active_stations),
        )


@dataclass
class PlanEvaluation:
    """Counterfactual rollout summary for a candidate firebreak action."""

    action: Optional[FirebreakAction]
    expected_wui_loss_pct: float
    cvar85_wui_loss_pct: float
    wui_saved_pct: float
    wui_saved_per_km: float
    breach_risk_pct: float
    score: float


class EdgeLatentWorldModel:
    """Vectorized ensemble latent world model running continuously on satellite edge compute."""

    def __init__(
        self,
        landscape: CaliforniaLandscape,
        n_particles: int = 16,
        coarse_factor: int = 8,
        seed: int = 7,
    ) -> None:
        self.landscape = landscape
        self.n_particles = n_particles
        self.coarse_factor = coarse_factor
        self.shape = (landscape.size, landscape.size)
        self.rng = np.random.default_rng(seed)

        # Latent physical ensemble state: (N_p, H, W) continuous burn probability & active intensity.
        self.latent_burned = np.zeros((n_particles, *self.shape), dtype=np.float32)
        self.latent_active = np.zeros((n_particles, *self.shape), dtype=np.float32)
        self.latent_burned[:, 13:17, 43:47] = 1.0
        self.latent_active[:, 13:17, 43:47] = 0.95

        # Online belief over exogenous wind (initially nominal 35 mph NE, unaware of Santa Ana surge).
        self.est_wind_mph: float = 35.0
        self.est_wind_dir: Tuple[float, float] = (0.65, -0.76)
        self.prior_goes_mean: Optional[np.ndarray] = None
        self.prior_goes_std: Optional[np.ndarray] = None

        # Precompute 3x3 neighbor offsets for fast vectorized propagation.
        self._offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def _project_to_goes(self, active_ensemble: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Forward observation operator mapping latent 30m/250m fire state -> 2km GOES space."""
        c = self.shape[0] // self.coarse_factor
        f = self.coarse_factor
        preds = np.empty((self.n_particles, c, c), dtype=np.float32)
        for p in range(self.n_particles):
            blurred = gaussian_filter(active_ensemble[p], sigma=1.8)
            preds[p] = blurred.reshape(c, f, c, f).mean(axis=(1, 3))
        return preds.mean(axis=0), preds.std(axis=0) + 0.015

    def _step_latent_ensemble(
        self,
        burned: np.ndarray,
        active: np.ndarray,
        fb_masks_active: np.ndarray,
        wind_mph: np.ndarray,
        wind_dir: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized counterfactual transition across N_p particles (surface + spotting bypass)."""
        w_r, w_c = wind_dir
        wind_factor = (wind_mph / 40.0)[:, None, None]  # (N_p, 1, 1)
        fuel = self.landscape.fuel[None, :, :]
        elev = self.landscape.elevation

        spread_drive = np.zeros_like(active)
        for dr, dc in self._offsets:
            dist = float(np.hypot(dr, dc))
            u_r, u_c = dr / dist, dc / dist
            align = max(0.0, u_r * w_r + u_c * w_c)
            # Shift source active map into target cell (neighbor -> center).
            src = np.roll(active, shift=(dr, dc), axis=(1, 2))
            if dr > 0:
                src[:, :dr, :] = 0.0
            elif dr < 0:
                src[:, dr:, :] = 0.0
            if dc > 0:
                src[:, :, :dc] = 0.0
            elif dc < 0:
                src[:, :, dc:] = 0.0

            elev_src = np.roll(elev, shift=(dr, dc), axis=(0, 1))
            slope_boost = np.maximum(0.0, (elev - elev_src) * 2.2)[None, :, :]
            rate = (0.42 / dist) * (0.50 + 1.35 * wind_factor * align) * (1.0 + slope_boost)
            spread_drive += src * rate

        # Surface spread is gated by active firebreaks.
        surface_gain = spread_drive * fuel * (1.0 - fb_masks_active)

        # Spotting bypass: high wind launches embers 4 cells downwind, jumping narrow lines.
        spot_gain = np.zeros_like(active)
        high_wind = (wind_mph > 60.0)[:, None, None]
        if np.any(high_wind):
            sr = int(round(4.0 * w_r))
            sc = int(round(4.0 * w_c))
            spot_src = np.roll(active, shift=(sr, sc), axis=(1, 2))
            # Wide firebreak (>1 cell dilated) suppresses spotting landing; narrow line gets jumped.
            spot_prob = 0.24 * (wind_mph / 85.0)[:, None, None] * high_wind
            spot_gain = spot_src * spot_prob * fuel * (1.0 - 0.78 * fb_masks_active)

        total_inc = np.clip((surface_gain + spot_gain) * (1.0 - burned), 0.0, 0.98)
        next_burned = np.clip(burned + total_inc * 0.85, 0.0, 1.0)
        next_active = np.clip(active * 0.75 + total_inc * 0.92, 0.0, 1.0)
        return next_burned, next_active

    def predict_prior_step(self, active_actions: List[FirebreakAction], current_step: int) -> None:
        """Advance internal world model prior by one 15-min step."""
        fb_mask = np.zeros(self.shape, dtype=np.float32)
        for act in active_actions:
            if current_step >= act.issued_step + act.lead_time_steps:
                # Width >= 2 provides stronger spotting attenuation.
                eff = 1.0 if act.width_cells >= 2 else 0.78
                fb_mask = np.maximum(fb_mask, act.mask(self.shape).astype(np.float32) * eff)

        wind_samples = np.clip(
            self.rng.normal(self.est_wind_mph, 8.0, size=self.n_particles), 15.0, 115.0
        ).astype(np.float32)
        self.latent_burned, self.latent_active = self._step_latent_ensemble(
            self.latent_burned,
            self.latent_active,
            fb_mask[None, :, :],
            wind_samples,
            self.est_wind_dir,
        )
        self.prior_goes_mean, self.prior_goes_std = self._project_to_goes(self.latent_active)

    def assimilate_and_compute_surprise(self, obs: SatelliteObservation) -> Dict[str, float]:
        """Assimilate GOES + optional VIIRS observation and compute predictive-coding surprise S_t."""
        if self.prior_goes_mean is None or self.prior_goes_std is None:
            self.prior_goes_mean, self.prior_goes_std = self._project_to_goes(self.latent_active)

        unoccluded = ~obs.smoke_mask_coarse
        if not np.any(unoccluded):
            unoccluded = np.ones_like(obs.smoke_mask_coarse, dtype=bool)

        # Predictive-coding surprise: normalized KL-like innovation on unoccluded GOES pixels.
        innovation = obs.goes_thermal_coarse - self.prior_goes_mean
        z_err = np.abs(innovation[unoccluded]) / (self.prior_goes_std[unoccluded] + 0.02)
        surprise_score = float(np.mean(z_err ** 2) * 0.65 + np.max(z_err) * 0.35)

        # Check unoccluded downwind advance / positive innovation to detect Santa Ana wind surge.
        pos_innov = float(np.maximum(0.0, innovation)[unoccluded].mean())
        c_dim = self.prior_goes_mean.shape[0]
        rr_c, cc_c = np.mgrid[0:c_dim, 0:c_dim]
        obs_unocc = np.where(unoccluded, np.maximum(0.0, obs.goes_thermal_coarse), 0.0)
        pri_unocc = np.where(unoccluded, np.maximum(0.0, self.prior_goes_mean), 0.0)
        obs_sum = float(obs_unocc.sum())
        pri_sum = float(pri_unocc.sum())
        downwind_shift = 0.0
        if obs_sum > 1e-4 and pri_sum > 1e-4:
            dr_cent = float((obs_unocc * rr_c).sum() / obs_sum - (pri_unocc * rr_c).sum() / pri_sum)
            dc_cent = float((obs_unocc * cc_c).sum() / obs_sum - (pri_unocc * cc_c).sum() / pri_sum)
            downwind_shift = dr_cent * self.est_wind_dir[0] + dc_cent * self.est_wind_dir[1]

        if surprise_score > 1.35 and (pos_innov > 0.006 or downwind_shift > 0.12):
            # Online wind belief adaptation (predictive coding updates hidden forcing).
            self.est_wind_mph = float(min(98.0, self.est_wind_mph + 25.0))
            self.est_wind_dir = (0.72, -0.69)

        # Upsample unoccluded GOES innovation to gently correct fine latent belief.
        f = self.coarse_factor
        fine_innov = np.repeat(np.repeat(innovation, f, axis=0), f, axis=1)
        fine_innov = gaussian_filter(fine_innov, sigma=2.0)
        unocc_fine = ~obs.smoke_mask_fine
        correction = np.where(unocc_fine, np.clip(fine_innov * 1.4, -0.25, 0.35), 0.0)
        self.latent_active = np.clip(self.latent_active + correction[None, :, :], 0.0, 1.0)
        self.latent_burned = np.clip(np.maximum(self.latent_burned, self.latent_active * 0.85), 0.0, 1.0)

        # If asynchronous VIIRS 375 m pass is available, fuse high-res active anchor.
        if obs.viirs_fire_375m is not None:
            viirs_up = np.repeat(np.repeat(obs.viirs_fire_375m, 2, axis=0), 2, axis=1)
            self.latent_active = np.clip(0.65 * self.latent_active + 0.35 * viirs_up[None, :, :], 0.0, 1.0)
            self.latent_burned = np.clip(np.maximum(self.latent_burned, viirs_up[None, :, :] * 0.9), 0.0, 1.0)

        smoke_frac = float(obs.smoke_mask_fine.mean())
        return {
            "surprise_score": surprise_score,
            "est_wind_mph": self.est_wind_mph,
            "smoke_occlusion_pct": smoke_frac * 100.0,
            "pos_innovation": pos_innov,
        }

    def assimilate_ground_sensors(self, ground_obs: GroundSensorObservation) -> Dict[str, float]:
        """Assimilate surviving ground-sensor detections into the identical latent world model."""
        if ground_obs.observed_wind_mph is not None:
            self.est_wind_mph = ground_obs.observed_wind_mph
        if ground_obs.observed_wind_dir is not None:
            self.est_wind_dir = ground_obs.observed_wind_dir
        if ground_obs.any_ignition_detected:
            det = ground_obs.detected_fire_mask.astype(np.float32)[None, :, :]
            self.latent_active = np.clip(np.maximum(self.latent_active, det * 0.95), 0.0, 1.0)
            self.latent_burned = np.clip(np.maximum(self.latent_burned, det * 0.95), 0.0, 1.0)
        return {
            "surprise_score": 1.60 if ground_obs.any_ignition_detected else 0.0,
            "est_wind_mph": self.est_wind_mph,
            "smoke_occlusion_pct": 0.0,
        }

    def plan_firebreak_cem(
        self,
        candidates: List[FirebreakAction],
        existing_actions: List[FirebreakAction],
        current_step: int,
        horizon: int = 8,
    ) -> Tuple[List[PlanEvaluation], float]:
        """Run fast parallel counterfactual rollouts in latent space and rank interventions."""
        t0 = time.perf_counter()
        wui = self.landscape.wui_value[None, :, :]

        # Base mask from already-committed firebreaks.
        base_fb = np.zeros(self.shape, dtype=np.float32)
        for act in existing_actions:
            eff = 1.0 if act.width_cells >= 2 else 0.78
            base_fb = np.maximum(base_fb, act.mask(self.shape).astype(np.float32) * eff)

        def rollout_candidate(cand: Optional[FirebreakAction]) -> Tuple[np.ndarray, float]:
            b = self.latent_burned.copy()
            a = self.latent_active.copy()
            wind_samples = np.clip(
                self.rng.normal(self.est_wind_mph, 10.0, size=self.n_particles), 20.0, 115.0
            ).astype(np.float32)

            breach_accum = 0.0
            cand_mask = cand.mask(self.shape).astype(np.float32) if cand is not None else None
            cand_eff = (1.0 if cand.width_cells >= 2 else 0.72) if cand is not None else 0.0

            for k in range(horizon):
                step_k = current_step + k
                fb = base_fb.copy()
                if cand is not None and cand_mask is not None and step_k >= cand.issued_step + cand.lead_time_steps:
                    # Only unburned cells at completion time become effective.
                    mean_unburned = (1.0 - b.mean(axis=0)) > 0.45
                    fb = np.maximum(fb, cand_mask * mean_unburned * cand_eff)
                b, a = self._step_latent_ensemble(b, a, fb[None, :, :], wind_samples, self.est_wind_dir)
                if cand is not None and cand_mask is not None:
                    # Measure fire intensity penetrating onto or just behind the candidate line.
                    breach_accum = max(breach_accum, float((a.mean(axis=0) * cand_mask).max()))

            wui_losses = (b * wui).sum(axis=(1, 2)) * 100.0
            # Spotting risk penalty for narrow lines under strong wind.
            if cand is not None and cand.width_cells == 1 and self.est_wind_mph > 60.0:
                breach_risk = min(95.0, 48.0 + 40.0 * breach_accum)
            elif cand is not None:
                breach_risk = min(85.0, 12.0 + 35.0 * breach_accum)
            else:
                breach_risk = 100.0
            return wui_losses, breach_risk

        no_act_losses, _ = rollout_candidate(None)
        no_act_mean = float(no_act_losses.mean())

        evals: List[PlanEvaluation] = []
        for cand in candidates:
            losses, breach_risk = rollout_candidate(cand)
            mean_loss = float(losses.mean())
            cvar85 = float(np.percentile(losses, 85))
            saved = max(0.0, no_act_mean - mean_loss)
            saved_per_km = saved / max(0.5, cand.length_km)
            # Risk-sensitive objective: expected WUI loss + CVaR tail + spotting breach + cost.
            score = mean_loss + 0.35 * cvar85 + 0.08 * breach_risk + 0.15 * cand.length_km
            evals.append(
                PlanEvaluation(
                    action=cand,
                    expected_wui_loss_pct=mean_loss,
                    cvar85_wui_loss_pct=cvar85,
                    wui_saved_pct=saved,
                    wui_saved_per_km=saved_per_km,
                    breach_risk_pct=breach_risk,
                    score=score,
                )
            )

        evals.sort(key=lambda e: e.score)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return evals, latency_ms
