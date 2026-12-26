"""Valencia DANA (Barranco del Poyo) coupled 1D hydrograph + 2D floodplain simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class FloodGateAction:
    """Topological reservoir release & midstream retention-basin diversion policy."""

    name: str
    reservoir_release_ratio: float  # 0.2 (hold/stagger) .. 1.0 (full dump)
    diversion_north: float          # 0.0 .. 0.45 fraction diverted to North retention basin
    diversion_south: float          # 0.0 .. 0.45 fraction diverted to South retention basin
    issued_step: int
    lead_time_steps: int = 1
    rationale: str = ""


@dataclass
class ValenciaWatershed:
    """64x64 Valencia Barranco del Poyo ravine-to-coastal-plain watershed (250 m/cell)."""

    size: int = 64
    cell_size_km: float = 0.25
    channel_capacity_m3s: float = 800.0
    reservoir_cap_m3: float = 32_000_000.0
    retention_caps_m3: Tuple[float, float] = (14_000_000.0, 14_000_000.0)

    elevation: np.ndarray = field(init=False)
    upland_mask: np.ndarray = field(init=False)
    channel_mask: np.ndarray = field(init=False)
    retention_north_mask: np.ndarray = field(init=False)
    retention_south_mask: np.ndarray = field(init=False)
    urban_value: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.size
        rr, cc = np.mgrid[0:n, 0:n]

        # Steep NW upland plateau sloping down toward SE coastal plain.
        base_slope = np.clip(1.0 - (0.55 * rr + 0.45 * cc) / (1.05 * n), 0.02, 1.0)
        # Carve Barranco del Poyo main ravine diagonal from (10,10) -> (52,52).
        ravine_dist = np.abs((rr - cc) - 2.0 * np.sin(0.14 * rr))
        ravine_carve = 0.14 * np.exp(-(ravine_dist ** 2) / 5.0)
        self.elevation = np.clip(base_slope - ravine_carve, 0.01, 1.0)

        self.upland_mask = (rr + cc) < 42
        self.channel_mask = (ravine_dist <= 1.6) & (rr >= 8) & (rr <= 58) & (cc >= 8) & (cc <= 58)

        # Two off-channel agricultural retention basins flanking midstream reaches.
        self.retention_north_mask = ((rr - 24) ** 2 + (cc - 35) ** 2) <= 22.0
        self.retention_south_mask = ((rr - 36) ** 2 + (cc - 23) ** 2) <= 22.0

        # Downstream rain-free urban plain: Torrent, Paiporta, Catarroja (SE/S corridor).
        paiporta = np.exp(-(((rr - 46) ** 2) / 55.0 + ((cc - 46) ** 2) / 65.0))
        torrent = np.exp(-(((rr - 39) ** 2) / 38.0 + ((cc - 39) ** 2) / 42.0))
        catarroja = np.exp(-(((rr - 53) ** 2) / 42.0 + ((cc - 52) ** 2) / 48.0))
        self.urban_value = 0.50 * paiporta + 0.30 * torrent + 0.20 * catarroja
        self.urban_value[self.urban_value < 0.08] = 0.0
        self.urban_value /= self.urban_value.sum() + 1e-8


def dana_rainfall_schedule(step: int) -> Tuple[float, float]:
    """Return (upland_mm_h, downstream_urban_mm_h) over 16 steps (30-min cadence, 12:00-20:00).

    Models the Oct 29, 2024 Valencia DANA paradox:
    - Steps 0..3 (12:00-14:00): Moderate upland rain (48 mm/h)
    - Steps 4..5 (14:00-15:00): Deceptive lull (16 mm/h)
    - Steps 6..11 (15:00-18:00): Extreme DANA cloudburst (170-188 mm/h upland, ~5 mm/h urban!)
    - Steps 12..15 (18:00-20:00): Tapering upland rain while peak flood wave hits Paiporta.
    """
    if step <= 3:
        return 48.0 + 4.0 * step, 2.0
    if step <= 5:
        return 16.0, 1.0
    if step <= 11:
        burst = [135.0, 172.0, 188.0, 182.0, 155.0, 115.0][step - 6]
        return burst, 5.0
    return max(20.0, 80.0 - 18.0 * (step - 12)), 2.5


class ValenciaFloodEnv:
    """Coupled 6-reach 1D hydrograph routing + 2D levee overtopping simulator."""

    def __init__(self, watershed: ValenciaWatershed, seed: int = 42) -> None:
        self.ws = watershed
        self.rng = np.random.default_rng(seed)
        self.shape = (watershed.size, watershed.size)
        self.step_idx = 0
        self.dt_sec = 1800.0  # 30-minute step

        # 6 sequential reaches from upland (0..1) -> reservoir (2) -> midstream (3..4) -> urban plain (5).
        self.reach_q = np.array([120.0, 180.0, 210.0, 240.0, 250.0, 240.0], dtype=float)
        self.upland_soil_sat = 0.55
        self.reservoir_vol = 4_200_000.0
        self.retention_vol = np.array([0.0, 0.0], dtype=float)

        self.flood_depth = np.zeros(self.shape, dtype=float)
        self.gauge_alive = True
        self.peak_discharge_m3s = float(self.reach_q[-1])
        self.first_urban_flood_step: Optional[int] = None

        self.active_policy = FloodGateAction(
            name="Default_Open",
            reservoir_release_ratio=0.65,
            diversion_north=0.0,
            diversion_south=0.0,
            issued_step=0,
            lead_time_steps=0,
        )
        self.pending_policies: List[FloodGateAction] = []
        self.history: List[Dict[str, float]] = []

    def schedule_action(self, action: FloodGateAction) -> None:
        self.pending_policies.append(action)

    def _activate_policies(self) -> None:
        for act in self.pending_policies:
            if self.step_idx >= act.issued_step + act.lead_time_steps:
                self.active_policy = act

    def step(self) -> Dict[str, float]:
        self._activate_policies()
        upland_rain, urban_rain = dana_rainfall_schedule(self.step_idx)

        # 1) Nonlinear upland runoff generation (soil saturation + convective burst).
        self.upland_soil_sat = float(np.clip(self.upland_soil_sat + 0.0022 * upland_rain - 0.015, 0.25, 0.99))
        eff_runoff_coeff = 0.25 + 0.68 * (self.upland_soil_sat ** 1.4)
        # Catchment area ~ 88 km2 steep upper ravine feeding Barranco del Poyo.
        inflow_upland = (upland_rain / 1000.0 / 3600.0) * 88_000_000.0 * eff_runoff_coeff
        inflow_upland *= float(self.rng.normal(1.0, 0.04))

        # 2) Reach 0 -> Reach 1 routing.
        q_new = np.zeros_like(self.reach_q)
        q_new[0] = 0.42 * self.reach_q[0] + 0.58 * max(40.0, inflow_upland)
        q_new[1] = 0.35 * self.reach_q[1] + 0.65 * q_new[0]

        # 3) Upstream reservoir buffering & gate release (Reach 2).
        res_in_vol = q_new[1] * self.dt_sec
        self.reservoir_vol += res_in_vol
        desired_release_q = (
            self.active_policy.reservoir_release_ratio * (self.reservoir_vol / self.dt_sec) * 0.52
        )
        # Emergency spillway safety if reservoir exceeds capacity.
        if self.reservoir_vol > self.ws.reservoir_cap_m3:
            overflow_q = (self.reservoir_vol - self.ws.reservoir_cap_m3) / self.dt_sec
            desired_release_q = max(desired_release_q, overflow_q + 500.0)
        actual_release_q = min(desired_release_q, self.reservoir_vol / self.dt_sec)
        self.reservoir_vol = max(0.0, self.reservoir_vol - actual_release_q * self.dt_sec)
        q_new[2] = actual_release_q

        # 4) Tributary lateral inflow enters midstream Reach 3 (creates peak-stacking hazard!).
        trib_inflow = 0.48 * inflow_upland
        q_mid_gross = 0.30 * self.reach_q[3] + 0.70 * (q_new[2] + trib_inflow)

        # 5) Midstream North & South retention-basin diversion gates (capped by remaining storage).
        div_n_req = q_mid_gross * self.active_policy.diversion_north
        rem_n = max(0.0, self.ws.retention_caps_m3[0] - self.retention_vol[0])
        div_n_actual = min(div_n_req, rem_n / self.dt_sec)
        self.retention_vol[0] += div_n_actual * self.dt_sec

        div_s_req = q_mid_gross * self.active_policy.diversion_south
        rem_s = max(0.0, self.ws.retention_caps_m3[1] - self.retention_vol[1])
        div_s_actual = min(div_s_req, rem_s / self.dt_sec)
        self.retention_vol[1] += div_s_actual * self.dt_sec

        q_new[3] = max(20.0, q_mid_gross - div_n_actual - div_s_actual)
        q_new[4] = 0.25 * self.reach_q[4] + 0.75 * q_new[3]
        q_new[5] = 0.20 * self.reach_q[5] + 0.80 * q_new[4]
        self.reach_q = q_new

        # Ground gauge destruction once midstream flow exceeds 2,100 m3/s.
        if self.gauge_alive and self.reach_q[4] > 2100.0:
            self.gauge_alive = False

        self.peak_discharge_m3s = max(self.peak_discharge_m3s, float(self.reach_q[5]))

        # 6) 2D Floodplain Overtopping & Gravity Spread when downstream Q > 800 m3/s.
        excess_q = max(0.0, float(self.reach_q[5]) - self.ws.channel_capacity_m3s)
        if excess_q > 0.0:
            # Spread overtopping volume onto downstream urban floodplain cells.
            overtop_vol = excess_q * self.dt_sec
            downstream_zone = (np.arange(self.shape[0])[:, None] >= 33) & (
                np.arange(self.shape[1])[None, :] >= 30
            )
            inundation_weights = np.where(
                downstream_zone, np.exp(-3.5 * self.ws.elevation), 0.0
            )
            inundation_weights /= inundation_weights.sum() + 1e-8
            cell_area_m2 = (self.ws.cell_size_km * 1000.0) ** 2
            added_depth = (overtop_vol * inundation_weights) / cell_area_m2
            self.flood_depth = np.clip(self.flood_depth * 0.94 + added_depth * 1.15, 0.0, 3.8)
            self.flood_depth = gaussian_filter(self.flood_depth, sigma=0.9)
        else:
            self.flood_depth *= 0.92

        # Minor local urban rain accumulation (negligible compared to overtopping).
        self.flood_depth += (urban_rain / 1000.0) * 0.05

        if self.first_urban_flood_step is None and float((self.flood_depth > 0.30).sum()) > 12:
            self.first_urban_flood_step = self.step_idx

        self.step_idx += 1
        metrics = self.get_metrics(upland_rain, urban_rain)
        self.history.append(metrics)
        return metrics

    def get_metrics(
        self, upland_rain: Optional[float] = None, urban_rain: Optional[float] = None
    ) -> Dict[str, float]:
        if upland_rain is None or urban_rain is None:
            upland_rain, urban_rain = dana_rainfall_schedule(max(0, self.step_idx - 1))
        # Urban damage saturates nonlinearly above 0.3 m flood depth (cars/basements/ground floors).
        damage_ratio = np.clip((self.flood_depth - 0.15) / 1.15, 0.0, 1.0)
        urban_loss = float((damage_ratio * self.ws.urban_value).sum())
        protected_urban = float(1.0 - urban_loss)
        total_ret_cap = sum(self.ws.retention_caps_m3)
        ret_used_pct = float(self.retention_vol.sum() / max(1.0, total_ret_cap) * 100.0)
        return {
            "step": float(self.step_idx),
            "upland_rain_mmh": float(upland_rain),
            "urban_rain_mmh": float(urban_rain),
            "current_discharge_m3s": float(self.reach_q[5]),
            "peak_discharge_m3s": float(self.peak_discharge_m3s),
            "protected_urban_pct": protected_urban * 100.0,
            "urban_loss_pct": urban_loss * 100.0,
            "max_urban_depth_m": float(self.flood_depth.max()),
            "retention_used_pct": ret_used_pct,
            "gauge_alive": 1.0 if self.gauge_alive else 0.0,
        }
