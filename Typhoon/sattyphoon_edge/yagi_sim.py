"""2024 Super Typhoon Yagi asymmetric Holland vortex, Nearshore RI, and coastal surge/grid simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class CoastalDefenseAction:
    """Sectorized coastal floodgate closure & HV grid islanding action (N, C, S)."""

    name: str
    sector_levels: Tuple[int, int, int]  # 0=OPEN, 1=PARTIAL, 2=FULL_LOCKDOWN_AND_ISLANDING
    issued_step: int
    lead_time_steps: int = 2  # 4 hours required to close storm gates & island HV substations
    rationale: str = ""


@dataclass
class CoastalCorridor:
    """64x64 Gulf of Tonkin / South China Sea approach corridor (10 km/cell -> 640x640 km)."""

    size: int = 64
    cell_size_km: float = 10.0
    coast_col: int = 16
    sector_rows: Tuple[Tuple[int, int], ...] = ((8, 24), (24, 40), (40, 56))
    sector_names: Tuple[str, ...] = ("Sector_N_QuangNinh", "Sector_C_HaiPhong", "Sector_S_RedRiver")
    seawall_heights_m: Tuple[float, ...] = (3.0, 3.2, 2.9)
    asset_weights: Tuple[float, ...] = (0.38, 0.40, 0.22)
    sst_c: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.size
        rr, cc = np.mgrid[0:n, 0:n]
        # Warm >30.6 C coastal pool offshore of Sector N & Sector C fueling Nearshore RI.
        warm_pool = 1.6 * np.exp(-(((rr - 24) ** 2) / 140.0 + ((cc - 30) ** 2) / 160.0))
        self.sst_c = np.where(cc > self.coast_col, 29.2 + warm_pool, 26.0)


def holland_asymmetric_wind_and_surge(
    cx_r: float,
    cy_c: float,
    vmax_kt: float,
    p_min_hpa: float,
    vel_r: float,
    vel_c: float,
    rr: np.ndarray,
    cc: np.ndarray,
    rmw_cells: float = 4.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Holland radial wind (kt) with NH right-front dangerous semicircle & surge proxy."""
    dr = rr - cx_r
    dc = cc - cy_c
    dist = np.hypot(dr, dc) + 0.35
    b_param = 1.45

    # Holland radial wind profile.
    ratio = np.clip(rmw_cells / dist, 0.05, 8.0)
    v_rad = vmax_kt * np.sqrt((ratio ** b_param) * np.exp(1.0 - ratio ** b_param))

    # Northern Hemisphere counterclockwise tangential direction: (-dc, dr) / dist?
    # Wait: in (row=south+, col=east+) coords, CCW tangent at north of eye (dr<0, dc=0) points WEST (dc<0):
    # tangent = (dc/dist, -dr/dist) -> north (dr<0, dc=0) gives (0, +1)? Let's verify:
    # Actually at east (dr=0, dc>0), CCW points NORTH (dr<0, dc=0) => (-dc/dist, dr/dist) gives (-1, 0) = NORTH!
    # At north (dr<0, dc=0), (-dc/dist, dr/dist) gives (0, -1) = WEST! Correct CCW!
    t_r = -dc / dist
    t_c = dr / dist
    v_vec_r = v_rad * t_r + 0.65 * vel_r
    v_vec_c = v_rad * t_c + 0.65 * vel_c
    wind_kt = np.hypot(v_vec_r, v_vec_c)

    # Storm surge driven by onshore wind stress + inverse barometer pressure deficit.
    p_def_hpa = max(0.0, 1010.0 - p_min_hpa)
    surge_m = 0.028 * p_def_hpa * np.exp(-dist / 10.5) + 0.00048 * (wind_kt ** 2) * np.exp(-dist / 13.0)
    return wind_kt, surge_m


class YagiTyphoonEnv:
    """16-step (32h, 2h/step) Super Typhoon Yagi Nearshore RI & Coastal Surge/Grid Simulator."""

    def __init__(self, corridor: CoastalCorridor, seed: int = 42) -> None:
        self.corridor = corridor
        self.rng = np.random.default_rng(seed)
        self.step_idx = 0

        # Initial approach aimed toward Sector_S (matching stale NWP forecast).
        self.eye_r = 42.0
        self.eye_c = 52.0
        self.vel_r = 0.15
        self.vel_c = -2.4
        self.vmax_kt = 88.0
        self.p_min_hpa = 964.0

        self.active_levels = [0, 0, 0]
        self.pending_actions: List[CoastalDefenseAction] = []

        self.sector_peak_wind = np.zeros(3, dtype=float)
        self.sector_peak_surge = np.zeros(3, dtype=float)
        self.sector_infra_damage = np.zeros(3, dtype=float)
        self.sector_lockdown_cost = np.zeros(3, dtype=float)
        self.track_history: List[Tuple[float, float, float, float]] = [(self.eye_r, self.eye_c, self.vmax_kt, self.p_min_hpa)]
        self.history: List[Dict[str, float]] = []

    def schedule_action(self, action: CoastalDefenseAction) -> None:
        self.pending_actions.append(action)

    def _activate_actions(self) -> None:
        for act in self.pending_actions:
            if self.step_idx >= act.issued_step + act.lead_time_steps:
                self.active_levels = list(act.sector_levels)

    def step(self) -> Dict[str, float]:
        self._activate_actions()

        # Nearshore RI + Northward Dangerous-Semicircle Track Wobble during steps 4..10!
        if 4 <= self.step_idx <= 10 and self.eye_c > self.corridor.coast_col:
            self.vel_r = -1.65  # Wobbles northward toward Sector_N & Sector_C!
            self.vel_c = -2.45
            self.vmax_kt = min(150.0, self.vmax_kt + 9.2 + float(self.rng.normal(0, 1.2)))
            self.p_min_hpa = max(907.0, self.p_min_hpa - 8.5)
        elif self.eye_c <= self.corridor.coast_col:
            # Post-landfall friction weakening.
            self.vmax_kt = max(55.0, self.vmax_kt - 16.0)
            self.p_min_hpa = min(985.0, self.p_min_hpa + 14.0)
        else:
            self.vmax_kt = min(95.0, self.vmax_kt + 1.5)
            self.p_min_hpa = max(958.0, self.p_min_hpa - 1.5)

        self.eye_r = float(np.clip(self.eye_r + self.vel_r, 6.0, 58.0))
        self.eye_c = float(np.clip(self.eye_c + self.vel_c, 4.0, 60.0))
        self.track_history.append((self.eye_r, self.eye_c, self.vmax_kt, self.p_min_hpa))

        rr, cc = np.mgrid[0 : self.corridor.size, 0 : self.corridor.size]
        wind_kt, surge_m = holland_asymmetric_wind_and_surge(
            self.eye_r, self.eye_c, self.vmax_kt, self.p_min_hpa, self.vel_r, self.vel_c, rr, cc
        )

        # Evaluate wind/surge damage & economic lockdown cost per coastal sector.
        c_col = self.corridor.coast_col
        for s_idx, (r0, r1) in enumerate(self.corridor.sector_rows):
            s_wind = float(wind_kt[r0:r1, c_col - 2 : c_col + 2].max())
            s_surge = float(surge_m[r0:r1, c_col - 1 : c_col + 2].max())
            self.sector_peak_wind[s_idx] = max(self.sector_peak_wind[s_idx], s_wind)
            self.sector_peak_surge[s_idx] = max(self.sector_peak_surge[s_idx], s_surge)

            lvl = self.active_levels[s_idx]
            # Mitigation factors: Level 2 closes seawall gates & islands HV substations (-82% damage).
            mit = {0: 1.0, 1: 0.52, 2: 0.16}[lvl]
            wall_h = self.corridor.seawall_heights_m[s_idx]
            surge_excess = max(0.0, s_surge - wall_h * (1.0 if lvl == 0 else 1.28 if lvl == 1 else 1.60))
            wind_excess = max(0.0, s_wind - 78.0) / 70.0
            step_dmg = mit * (0.48 * surge_excess + 0.34 * (wind_excess ** 1.4))
            self.sector_infra_damage[s_idx] = min(1.0, self.sector_infra_damage[s_idx] + step_dmg)

            # Economic lockdown penalty per step when shutting down ports/grids.
            step_econ = {0: 0.0, 1: 0.006, 2: 0.014}[lvl]
            self.sector_lockdown_cost[s_idx] = min(0.35, self.sector_lockdown_cost[s_idx] + step_econ)

        self.step_idx += 1
        metrics = self.get_metrics()
        self.history.append(metrics)
        return metrics

    def get_metrics(self) -> Dict[str, float]:
        w = np.array(self.corridor.asset_weights)
        infra_dmg_pct = float((self.sector_infra_damage * w).sum() * 100.0)
        econ_loss_pct = float((self.sector_lockdown_cost * w).sum() * 100.0)
        net_prot_pct = float(max(0.0, 100.0 - infra_dmg_pct - econ_loss_pct))
        return {
            "step": float(self.step_idx),
            "time_hr": float(self.step_idx * 2),
            "eye_r": float(self.eye_r),
            "eye_c": float(self.eye_c),
            "vmax_kt": float(self.vmax_kt),
            "p_min_hpa": float(self.p_min_hpa),
            "max_surge_m": float(self.sector_peak_surge.max()),
            "surge_n_m": float(self.sector_peak_surge[0]),
            "surge_c_m": float(self.sector_peak_surge[1]),
            "surge_s_m": float(self.sector_peak_surge[2]),
            "infra_damage_pct": infra_dmg_pct,
            "lockdown_econ_loss_pct": econ_loss_pct,
            "net_coastal_protection_pct": net_prot_pct,
        }
