"""Dimensional Continuous Two-Layer Hydro-Buoyancy PDE Solver for Lake Cyanobacterial Blooms.

Models the subsurface-surface vertical migration paradox of Microcystis CyanoHABs:
  1. Exact mass-conserving analytical vertical exchange between B_surf (surface scum, visible to
     optical FAI) and B_sub (subsurface water-column bloom, optically invisible during wind mixing).
  2. Conservative finite-volume upwind advection + face-masked turbulent diffusion with automatic
     CFL substepping and zero-flux water-land boundaries (shoreline scum piling & mass conservation).
  3. Differentiable-style wind-driven shear: surface scum drifts at ~2.5% of 10 m wind speed while
     subsurface drifts at ~0.8% (~0.32x lag ratio), both deflected by diversion flushing and booms.
  4. Realistic interventions: mobile SkimmerFleet, floating boom curtain, Yangtze-Taihu DiversionGate,
     and blind lakewide shutdown.

Coordinate convention:
  - Grid index (r, c): r increases southward (+row = south), c increases eastward (+col = east).
  - Wind components (wind_u, wind_v): meteorological eastward (+east) and northward (+north) in m/s.
    Thus SW wind (wind_u > 0, wind_v > 0) blows from SW to NE (toward r -> 0, c -> N-1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


@dataclass
class HABPhysicsParams:
    """Physical parameters for shallow-lake Microcystis buoyancy-mixing-advection."""

    dt_hours: float = 1.0
    cfl_limit: float = 0.35
    alpha_surf_wind: float = 0.025  # Surface wind drift factor (2.5% of W10)
    alpha_sub_wind: float = 0.008   # Subsurface drift factor (0.8% of W10 -> 0.32x surface)
    diff_surf_m2_s: float = 1.8     # Horizontal eddy diffusivity (surface)
    diff_sub_m2_s: float = 1.0      # Horizontal eddy diffusivity (subsurface)
    w_crit_ref_ms: float = 3.8      # Critical wind speed at reference depth h_ref = 2.0 m
    h_ref_m: float = 2.0            # Reference shallow-lake depth (m)
    w_transition_ms: float = 0.45   # Sigmoid sharpness width around W_crit (m/s)
    k_mix_base_hr: float = 0.095    # Baseline turbulent mixing rate at W = W_ref (1/hr)
    w_mix_ref_ms: float = 5.0       # Reference wind speed for quadratic mixing scaling (m/s)
    v_buoy_25c_m_hr: float = 0.44   # Gas-vesicle positive buoyancy velocity at 25 C (m/hr)
    q10_buoy: float = 2.0           # Thermal Q10 acceleration factor for buoyancy velocity
    growth_max_hr: float = 0.0085   # Maximum net logistic growth rate at optimal temp (1/hr)
    growth_opt_temp_c: float = 29.0
    carrying_capacity: float = 1.45 # Max dimensionless normalized bloom biomass density
    boom_transmission: float = 0.15 # Remaining advective transmission through floating boom (1 - 0.85)
    skimmer_eco_cost_pct: float = 1.4
    diversion_eco_cost_pct: float = 1.2
    shutdown_eco_cost_pct: float = 25.5


@dataclass
class LakeSpec:
    """Static bathymetry, shoreline geometry, drinking-water intakes, and chronic seed bank."""

    name: str
    size: int
    cell_size_m: float
    water_mask: np.ndarray          # (N, N) bool
    depth_m: np.ndarray             # (N, N) float32, water depth (m), 0 on land
    shore_dist_m: np.ndarray        # (N, N) float32, distance to nearest land cell (m)
    intake_coords: List[Tuple[int, int]]
    intake_sensitivity: np.ndarray  # (N, N) float32, sums to 1 over water
    chronic_bloom_prior: np.ndarray # (N, N) float32, chronic offshore seed bank
    diversion_origin_rc: Tuple[int, int]
    diversion_dir_en: Tuple[float, float]  # unit (east, north) flushing direction
    nominal_depth_m: float = 2.0
    closed_walls: bool = True


@dataclass
class SkimmerFleet:
    """Mobile emergency algal-skimming vessel fleet with finite speed and capacity."""

    name: str
    waypoints: List[Tuple[int, int]]
    radius_cells: float = 2.5
    speed_cells_per_hr: float = 1.8
    surf_removal_frac_hr: float = 0.55
    sub_removal_frac_hr: float = 0.30
    start_hour: int = 0
    max_budget_cells: int = 260
    _path: List[Tuple[int, int]] = field(default_factory=list, init=False, repr=False)
    _total_treated: set = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self._path = self._interpolate_waypoints(self.waypoints)

    @staticmethod
    def _interpolate_waypoints(waypoints: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        if len(waypoints) <= 1:
            return list(waypoints)
        path: List[Tuple[int, int]] = []
        for i in range(len(waypoints) - 1):
            r0, c0 = waypoints[i]
            r1, c1 = waypoints[i + 1]
            steps = max(1, int(np.ceil(np.hypot(r1 - r0, c1 - c0))))
            for s in range(steps):
                t = s / float(steps)
                pt = (int(round(r0 + t * (r1 - r0))), int(round(c0 + t * (c1 - c0))))
                if not path or path[-1] != pt:
                    path.append(pt)
        if not path or path[-1] != waypoints[-1]:
            path.append(waypoints[-1])
        return path

    def active_mask(self, hour_idx: int, shape: Tuple[int, int], water_mask: np.ndarray) -> np.ndarray:
        mask = np.zeros(shape, dtype=bool)
        if hour_idx < self.start_hour or not self._path:
            return mask
        elapsed = hour_idx - self.start_hour
        head_idx = min(len(self._path) - 1, int(np.floor(elapsed * self.speed_cells_per_hr)))
        prev_idx = min(len(self._path) - 1, max(0, int(np.floor((elapsed - 1) * self.speed_cells_per_hr))))
        rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
        r_sq = self.radius_cells ** 2
        for idx in range(prev_idx, head_idx + 1):
            pr, pc = self._path[idx]
            disk = ((rr - pr) ** 2 + (cc - pc) ** 2) <= r_sq
            mask |= (disk & water_mask)
        return mask

    def full_corridor_mask(self, shape: Tuple[int, int], water_mask: np.ndarray) -> np.ndarray:
        mask = np.zeros(shape, dtype=bool)
        rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
        r_sq = self.radius_cells ** 2
        for pr, pc in self._path:
            mask |= (((rr - pr) ** 2 + (cc - pc) ** 2) <= r_sq) & water_mask
        return mask


@dataclass
class DiversionGate:
    """Flushing water diversion gate (e.g., Yangtze-to-Taihu) generating localized clean jet."""

    name: str
    origin_rc: Tuple[int, int]
    dir_en: Tuple[float, float]
    peak_speed_ms: float = 0.22
    plume_radius_cells: float = 9.0
    dilution_rate_hr: float = 0.045
    start_hour: int = 0


@dataclass
class HABInterventionSpec:
    """Structured intervention bundle for counterfactual control evaluations."""

    name: str
    mode: str = "none"  # "none", "targeted_pre_surfacing", "reactive_fai_skimming", "blind_lakewide_shutdown"
    skimmer: Optional[SkimmerFleet] = None
    boom_mask: Optional[np.ndarray] = None  # (N, N) float32 in [0, 1]
    diversion: Optional[DiversionGate] = None
    lead_time_hours: int = 2
    issued_hour: int = 0
    rationale: str = ""


@dataclass
class HABSatelliteFrame:
    """Degraded multi-modal satellite observation (surface-only FAI + cloud-penetrating SAR wind)."""

    hour: int
    fai_obs: np.ndarray        # (N, N) float32, NaN under cloud; blind to B_sub
    wst_obs: np.ndarray        # (N, N) float32, NaN under thick cloud
    cloud_mask: np.ndarray     # (N, N) float32, 1=clouded/invalid, 0=clear
    sar_wind_speed_ms: float
    sar_wind_u: float
    sar_wind_v: float
    cloud_fraction: float


def _finalize_lake_spec(
    name: str,
    water_mask: np.ndarray,
    depth_m: np.ndarray,
    intake_coords: List[Tuple[int, int]],
    prior_center: Tuple[float, float],
    prior_sigma: Tuple[float, float],
    diversion_origin_rc: Tuple[int, int],
    diversion_dir_en: Tuple[float, float],
    cell_size_m: float = 250.0,
    nominal_depth_m: float = 2.0,
    closed_walls: bool = True,
) -> LakeSpec:
    size = water_mask.shape[0]
    rr, cc = np.mgrid[0:size, 0:size]
    water_mask = water_mask.astype(bool)
    depth_out = np.where(water_mask, depth_m, 0.0).astype(np.float32)

    shore_dist_cells = distance_transform_edt(water_mask)
    shore_dist_m = (shore_dist_cells * cell_size_m).astype(np.float32)

    intake_val = np.zeros((size, size), dtype=np.float64)
    for ir, ic in intake_coords:
        intake_val += np.exp(-0.5 * (((rr - ir) ** 2 + (cc - ic) ** 2) / 4.8**2))
    intake_val *= water_mask
    if float(intake_val.sum()) <= 1e-8:
        intake_val = water_mask.astype(np.float64)
    intake_sensitivity = (intake_val / float(intake_val.sum())).astype(np.float32)

    pr, pc = prior_center
    sr, sc = prior_sigma
    prior = np.exp(-0.5 * (((rr - pr) / sr) ** 2 + ((cc - pc) / sc) ** 2))
    prior = np.where(water_mask, 0.90 * prior, 0.0).astype(np.float32)

    dn = float(np.hypot(diversion_dir_en[0], diversion_dir_en[1])) + 1e-8
    dir_unit = (float(diversion_dir_en[0] / dn), float(diversion_dir_en[1] / dn))

    return LakeSpec(
        name=name,
        size=size,
        cell_size_m=cell_size_m,
        water_mask=water_mask,
        depth_m=depth_out,
        shore_dist_m=shore_dist_m,
        intake_coords=intake_coords,
        intake_sensitivity=intake_sensitivity,
        chronic_bloom_prior=prior,
        diversion_origin_rc=diversion_origin_rc,
        diversion_dir_en=dir_unit,
        nominal_depth_m=nominal_depth_m,
        closed_walls=closed_walls,
    )


def build_taihu_north_basin(size: int = 64) -> LakeSpec:
    """Northern Lake Taihu (Meiliang & Gonghu bays, shallow h~2.0 m, NE municipal intakes)."""
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)
    shore_n = 0.13 + 0.08 * cn + 0.055 * np.sin(cn * 2.0 * np.pi * 1.4)
    shore_e = 0.91 - 0.05 * np.sin(rn * np.pi)
    water = (rn >= shore_n) & (cn <= shore_e) & (cn >= 0.03) & (rn <= 0.97)
    # Shallow bays deepening gently toward open central lake (1.2 m -> 2.7 m)
    dist = distance_transform_edt(water)
    dist_n = dist / max(1.0, float(dist.max()))
    depth = 1.2 + 1.5 * np.sqrt(dist_n)
    intakes = [(int(round(0.22 * size)), int(round(0.70 * size))), (int(round(0.35 * size)), int(round(0.81 * size)))]
    return _finalize_lake_spec(
        name="TAIHU_NORTH",
        water_mask=water,
        depth_m=depth,
        intake_coords=intakes,
        prior_center=(0.60 * size, 0.39 * size),
        prior_sigma=(0.11 * size, 0.12 * size),
        diversion_origin_rc=(int(round(0.30 * size)), int(round(0.85 * size))),
        diversion_dir_en=(-0.85, -0.52),
        cell_size_m=16_000.0 / float(size),
        nominal_depth_m=2.0,
        closed_walls=True,
    )


def build_chaohu_west_basin(size: int = 64) -> LakeSpec:
    """Western Lake Chaohu (shallow h~2.5 m, NW Hefei drinking-water intakes)."""
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)
    # Elliptical western half of Chaohu curving along NW Hefei shoreline
    ell = ((rn - 0.56) / 0.38) ** 2 + ((cn - 0.55) / 0.44) ** 2
    water = (ell <= 1.0) & (rn >= 0.16)
    dist = distance_transform_edt(water)
    dist_n = dist / max(1.0, float(dist.max()))
    depth = 1.5 + 1.9 * np.sqrt(dist_n)
    intakes = [(int(round(0.27 * size)), int(round(0.35 * size))), (int(round(0.23 * size)), int(round(0.52 * size)))]
    return _finalize_lake_spec(
        name="CHAOHU_WEST",
        water_mask=water,
        depth_m=depth,
        intake_coords=intakes,
        prior_center=(0.64 * size, 0.58 * size),
        prior_sigma=(0.11 * size, 0.12 * size),
        diversion_origin_rc=(int(round(0.34 * size)), int(round(0.20 * size))),
        diversion_dir_en=(0.85, -0.52),
        cell_size_m=16_000.0 / float(size),
        nominal_depth_m=2.5,
        closed_walls=True,
    )


def build_erie_west_basin(size: int = 64) -> LakeSpec:
    """Western Lake Erie OOD Basin (deeper h~7.4 m, SW Toledo intake, Maumee River plume)."""
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)
    north_shore = 0.12 + 0.05 * np.sin(cn * 2.0 * np.pi)
    south_shore = 0.88 - 0.10 * np.exp(-((cn - 0.18) ** 2) / 0.04)
    west_shore = 0.12 + 0.06 * np.sin(rn * np.pi)
    water = (rn >= north_shore) & (rn <= south_shore) & (cn >= west_shore) & (cn <= 0.96)
    dist = distance_transform_edt(water)
    dist_n = dist / max(1.0, float(dist.max()))
    depth = 4.2 + 5.2 * np.sqrt(dist_n)
    intakes = [(int(round(0.68 * size)), int(round(0.32 * size))), (int(round(0.76 * size)), int(round(0.46 * size)))]
    return _finalize_lake_spec(
        name="ERIE_WEST",
        water_mask=water,
        depth_m=depth,
        intake_coords=intakes,
        prior_center=(0.45 * size, 0.56 * size),
        prior_sigma=(0.12 * size, 0.13 * size),
        diversion_origin_rc=(int(round(0.80 * size)), int(round(0.20 * size))),
        diversion_dir_en=(0.78, 0.62),
        cell_size_m=16_000.0 / float(size),
        nominal_depth_m=7.4,
        closed_walls=True,
    )


def build_uniform_open_basin(
    size: int = 64,
    depth_m: float = 2.0,
    cell_size_m: float = 250.0,
    closed_walls: bool = True,
) -> LakeSpec:
    """Flat-bottomed uniform test basin for exact physical-law verification."""
    water = np.ones((size, size), dtype=bool)
    if closed_walls:
        water[0, :] = False
        water[-1, :] = False
        water[:, 0] = False
        water[:, -1] = False
    depth = np.full((size, size), depth_m, dtype=np.float32)
    return _finalize_lake_spec(
        name="UNIFORM_TEST",
        water_mask=water,
        depth_m=depth,
        intake_coords=[(size // 4, 3 * size // 4)],
        prior_center=(size * 0.5, size * 0.5),
        prior_sigma=(size * 0.10, size * 0.10),
        diversion_origin_rc=(size // 2, size - 2),
        diversion_dir_en=(-1.0, 0.0),
        cell_size_m=cell_size_m,
        nominal_depth_m=depth_m,
        closed_walls=closed_walls,
    )


def lake_to_static_ctx(lake: LakeSpec) -> np.ndarray:
    """Encode lake geometry into normalized (5, H, W) float32 static_ctx for neural world models."""
    wm = lake.water_mask.astype(np.float32)
    depth_norm = np.clip(lake.depth_m / 10.0, 0.0, 1.0).astype(np.float32)
    shore_norm = np.clip(lake.shore_dist_m / 4000.0, 0.0, 1.0).astype(np.float32)
    intake_max = float(lake.intake_sensitivity.max()) + 1e-8
    intake_norm = (lake.intake_sensitivity / intake_max).astype(np.float32)
    prior_norm = np.clip(lake.chronic_bloom_prior, 0.0, 1.0).astype(np.float32)
    return np.stack([wm, depth_norm, shore_norm, intake_norm, prior_norm], axis=0)


class ContinuousHABPhysics:
    """Conservative two-layer shallow-lake Microcystis PDE simulator."""

    def __init__(
        self,
        lake: LakeSpec,
        params: Optional[HABPhysicsParams] = None,
        seed: int = 42,
        initial_surf: Optional[np.ndarray] = None,
        initial_sub: Optional[np.ndarray] = None,
        init_sub_fraction: float = 0.86,
        constant_wind: Optional[Tuple[float, float]] = None,  # (wind_u_east, wind_v_north) m/s
        constant_temp_c: Optional[float] = None,
        wind_drop_hour: int = 30,
        wind_dir_deg_east_ccw: float = 40.0,  # blowing toward NE (~40 deg CCW from East)
        enable_vertical_exchange: bool = True,
        enable_growth: bool = True,
        enable_diffusion: bool = True,
    ) -> None:
        self.lake = lake
        self.params = params or HABPhysicsParams()
        self.rng = np.random.default_rng(seed)
        self.size = lake.size
        self.dx = lake.cell_size_m

        self.constant_wind = constant_wind
        self.constant_temp_c = constant_temp_c
        self.wind_drop_hour = wind_drop_hour
        self.wind_dir_rad = float(np.deg2rad(wind_dir_deg_east_ccw))
        self.enable_vertical_exchange = enable_vertical_exchange
        self.enable_growth = enable_growth
        self.enable_diffusion = enable_diffusion

        base = lake.chronic_bloom_prior.astype(np.float64)
        if initial_sub is not None:
            self.B_sub = np.where(lake.water_mask, np.clip(initial_sub.astype(np.float64), 0.0, 2.0), 0.0)
        else:
            self.B_sub = np.where(lake.water_mask, init_sub_fraction * base, 0.0)

        if initial_surf is not None:
            self.B_surf = np.where(lake.water_mask, np.clip(initial_surf.astype(np.float64), 0.0, 2.0), 0.0)
        else:
            self.B_surf = np.where(lake.water_mask, (1.0 - init_sub_fraction) * base, 0.0)

        self.hour_idx = 0
        self.wind_u = 0.0
        self.wind_v = 0.0
        self.wind_speed_ms = 0.0
        self.water_temp_c = 25.5
        self.solar_rad_wm2 = 420.0
        self._update_forcing(0)

        # Active intervention state
        self.scheduled_interventions: List[HABInterventionSpec] = []
        self.applied_names: set = set()
        self.active_skimmers: List[SkimmerFleet] = []
        self.active_diversions: List[DiversionGate] = []
        self.boom_mask = np.zeros((self.size, self.size), dtype=np.float64)
        self.last_action_tensor = np.zeros((3, self.size, self.size), dtype=np.float32)

        # Metrics
        self.eco_shutdown_cost_pct = 0.0
        self.peak_intake_scum = 0.0
        self.cumulative_intake_exposure = 0.0
        self.prev_winds: List[float] = [self.wind_speed_ms]

        # Precompute interior face masks (zero flux across water-land walls)
        wm = lake.water_mask
        self._face_v = (wm[:-1, :] & wm[1:, :]).astype(np.float64)  # north-south faces (N-1, N)
        self._face_h = (wm[:, :-1] & wm[:, 1:]).astype(np.float64)  # west-east faces (N, N-1)
        self._w_crit = self.params.w_crit_ref_ms * np.power(
            np.clip(np.where(wm, lake.depth_m, self.params.h_ref_m), 0.5, 20.0) / self.params.h_ref_m, 0.25
        )
        self._depth_safe = np.clip(np.where(wm, lake.depth_m, self.params.h_ref_m), 0.5, 20.0)

    def schedule_intervention(self, spec: HABInterventionSpec) -> None:
        self.scheduled_interventions.append(spec)

    def _update_forcing(self, hour: int) -> None:
        if self.constant_wind is not None:
            self.wind_u = float(self.constant_wind[0])
            self.wind_v = float(self.constant_wind[1])
            self.wind_speed_ms = float(np.hypot(self.wind_u, self.wind_v))
        else:
            if hour < self.wind_drop_hour:
                ws = 6.8 - 0.03 * hour + float(self.rng.normal(0.0, 0.18))
                ws = max(5.2, ws)
            else:
                dt_drop = hour - self.wind_drop_hour
                ws = max(1.4, 2.3 - 0.015 * dt_drop + float(self.rng.normal(0.0, 0.14)))
            self.wind_speed_ms = ws
            self.wind_u = ws * float(np.cos(self.wind_dir_rad))
            self.wind_v = ws * float(np.sin(self.wind_dir_rad))

        if self.constant_temp_c is not None:
            self.water_temp_c = float(self.constant_temp_c)
            self.solar_rad_wm2 = 520.0
        else:
            diurnal = 1.6 * float(np.sin(2.0 * np.pi * (hour - 8) / 24.0))
            base_t = 25.0 if hour < self.wind_drop_hour else 28.4 + 0.03 * min(hour - self.wind_drop_hour, 48)
            self.water_temp_c = base_t + diurnal
            self.solar_rad_wm2 = float(max(0.0, 680.0 * np.sin(np.pi * ((hour % 24) - 6) / 12.0)))

    def vertical_rates(self, wind_speed_ms: float, water_temp_c: float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute turbulent mixing rate k_mix (1/hr) and buoyancy surfacing rate k_buoy (1/hr)."""
        p = self.params
        x = np.clip((wind_speed_ms - self._w_crit) / p.w_transition_ms, -20.0, 20.0)
        sig = 1.0 / (1.0 + np.exp(-x))
        k_mix = p.k_mix_base_hr * sig * (wind_speed_ms / p.w_mix_ref_ms) ** 2
        v_buoy = p.v_buoy_25c_m_hr * (p.q10_buoy ** ((water_temp_c - 25.0) / 10.0))
        k_buoy = (v_buoy / self._depth_safe) * (1.0 - sig)
        return k_mix, k_buoy

    def _apply_vertical_exchange(self, dt_hr: float) -> None:
        """Exact mass-conserving analytical two-compartment vertical exchange over dt_hr."""
        k_mix, k_buoy = self.vertical_rates(self.wind_speed_ms, self.water_temp_c)
        k_tot = k_mix + k_buoy
        b_tot = self.B_surf + self.B_sub
        f_eq = k_buoy / (k_tot + 1e-12)
        decay = np.exp(-k_tot * dt_hr)
        new_surf = f_eq * b_tot + (self.B_surf - f_eq * b_tot) * decay
        new_sub = b_tot - new_surf
        self.B_surf = np.where(self.lake.water_mask, np.maximum(0.0, new_surf), 0.0)
        self.B_sub = np.where(self.lake.water_mask, np.maximum(0.0, new_sub), 0.0)

    def _diversion_fields(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (u_div_east, v_div_north, dilution_rate_hr) across active diversion gates."""
        u_div = np.zeros((self.size, self.size), dtype=np.float64)
        v_div = np.zeros((self.size, self.size), dtype=np.float64)
        dil = np.zeros((self.size, self.size), dtype=np.float64)
        if not self.active_diversions:
            return u_div, v_div, dil
        rr, cc = np.mgrid[0:self.size, 0:self.size]
        for gate in self.active_diversions:
            if self.hour_idx < gate.start_hour:
                continue
            gr, gc = gate.origin_rc
            w = np.exp(-0.5 * (((rr - gr) ** 2 + (cc - gc) ** 2) / (gate.plume_radius_cells ** 2)))
            w *= self.lake.water_mask
            u_div += gate.peak_speed_ms * gate.dir_en[0] * w
            v_div += gate.peak_speed_ms * gate.dir_en[1] * w
            dil += gate.dilution_rate_hr * w
        return u_div, v_div, dil

    def _advect_diffuse_conservative(
        self,
        field_arr: np.ndarray,
        u_east_ms: np.ndarray,
        v_north_ms: np.ndarray,
        diff_m2_s: float,
        dt_sec: float,
        boom_block: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Finite-volume first-order upwind advection + face-masked diffusion (strictly conservative)."""
        dx = self.dx
        wm = self.lake.water_mask
        # Convert northward velocity to +row (southward) velocity
        v_south_ms = -v_north_ms

        # Face velocities (arithmetic mean across adjacent water cells)
        u_face = 0.5 * (u_east_ms[:, :-1] + u_east_ms[:, 1:]) * self._face_h   # (N, N-1)
        v_face = 0.5 * (v_south_ms[:-1, :] + v_south_ms[1:, :]) * self._face_v # (N-1, N)

        diff_coef = diff_m2_s if self.enable_diffusion else 0.0
        h_trans = np.ones_like(self._face_h)
        v_trans = np.ones_like(self._face_v)
        if boom_block is not None:
            b_h = np.maximum(boom_block[:, :-1], boom_block[:, 1:])
            b_v = np.maximum(boom_block[:-1, :], boom_block[1:, :])
            trans = self.params.boom_transmission
            h_trans = 1.0 - (1.0 - trans) * b_h
            v_trans = 1.0 - (1.0 - trans) * b_v
            u_face *= h_trans
            v_face *= v_trans

        # Automatic CFL substepping
        max_vel = max(float(np.max(np.abs(u_face))), float(np.max(np.abs(v_face))), 1e-8)
        cfl_adv = max_vel * dt_sec / dx
        cfl_diff = 2.0 * diff_coef * dt_sec / (dx * dx)
        n_sub = max(1, int(np.ceil((cfl_adv + cfl_diff) / self.params.cfl_limit)))
        sub_dt = dt_sec / float(n_sub)

        q = np.where(wm, field_arr, 0.0).copy()
        for _ in range(n_sub):
            # Horizontal flux F_h (positive = eastward from c to c+1)
            fh_adv = np.where(u_face >= 0.0, u_face * q[:, :-1], u_face * q[:, 1:])
            fh_diff = -diff_coef * h_trans * (q[:, 1:] - q[:, :-1]) / dx
            fh = (fh_adv + fh_diff) * self._face_h

            # Vertical flux F_v (positive = southward from r to r+1)
            fv_adv = np.where(v_face >= 0.0, v_face * q[:-1, :], v_face * q[1:, :])
            fv_diff = -diff_coef * v_trans * (q[1:, :] - q[:-1, :]) / dx
            fv = (fv_adv + fv_diff) * self._face_v

            div = np.zeros_like(q)
            div[:, :-1] += fh
            div[:, 1:] -= fh
            div[:-1, :] += fv
            div[1:, :] -= fv
            q = q - (sub_dt / dx) * div
            q = np.where(wm, np.maximum(0.0, q), 0.0)
        return q

    def _activate_scheduled_interventions(self) -> None:
        self.last_action_tensor.fill(0.0)
        for spec in self.scheduled_interventions:
            if self.hour_idx < spec.issued_hour + spec.lead_time_hours:
                continue
            if spec.mode == "none":
                continue
            if spec.name not in self.applied_names:
                self.applied_names.add(spec.name)
                if spec.mode == "blind_lakewide_shutdown":
                    self.B_surf *= 0.14
                    self.B_sub *= 0.18
                    self.eco_shutdown_cost_pct += self.params.shutdown_eco_cost_pct
                else:
                    if spec.skimmer is not None:
                        self.active_skimmers.append(spec.skimmer)
                        self.eco_shutdown_cost_pct += self.params.skimmer_eco_cost_pct
                    if spec.boom_mask is not None:
                        bm = np.clip(spec.boom_mask.astype(np.float64), 0.0, 1.0) * self.lake.water_mask
                        self.boom_mask = np.maximum(self.boom_mask, bm)
                    if spec.diversion is not None:
                        self.active_diversions.append(spec.diversion)
                        self.eco_shutdown_cost_pct += self.params.diversion_eco_cost_pct

    def _apply_continuous_interventions(self, dt_hr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        skim_union = np.zeros((self.size, self.size), dtype=np.float32)
        for sk in self.active_skimmers:
            m = sk.active_mask(self.hour_idx, (self.size, self.size), self.lake.water_mask)
            if np.any(m):
                self.B_surf[m] *= float(np.exp(-sk.surf_removal_frac_hr * dt_hr))
                self.B_sub[m] *= float(np.exp(-sk.sub_removal_frac_hr * dt_hr))
                skim_union[m] = 1.0

        u_div, v_div, dil = self._diversion_fields()
        if np.any(dil > 0.0):
            fac = np.exp(-dil * dt_hr)
            self.B_surf *= fac
            self.B_sub *= np.exp(-0.55 * dil * dt_hr)

        self.last_action_tensor[0] = skim_union
        self.last_action_tensor[1] = self.boom_mask.astype(np.float32)
        self.last_action_tensor[2] = np.clip(dil / 0.06, 0.0, 1.0).astype(np.float32)
        return u_div, v_div, dil

    def step(self) -> Dict[str, object]:
        dt_hr = self.params.dt_hours
        dt_sec = dt_hr * 3600.0
        self._update_forcing(self.hour_idx)
        self.prev_winds.append(self.wind_speed_ms)
        if len(self.prev_winds) > 72:
            self.prev_winds.pop(0)

        self._activate_scheduled_interventions()
        u_div, v_div, _ = self._apply_continuous_interventions(dt_hr)

        # 1. Exact mass-conserving vertical migration (wind mixing vs. gas-vesicle buoyancy)
        if self.enable_vertical_exchange:
            self._apply_vertical_exchange(dt_hr)

        # 2. Conservative two-speed horizontal advection + face-masked diffusion
        u_surf = self.params.alpha_surf_wind * self.wind_u + u_div
        v_surf = self.params.alpha_surf_wind * self.wind_v + v_div
        u_sub = self.params.alpha_sub_wind * self.wind_u + 0.60 * u_div
        v_sub = self.params.alpha_sub_wind * self.wind_v + 0.60 * v_div

        self.B_surf = self._advect_diffuse_conservative(
            self.B_surf, u_surf, v_surf, self.params.diff_surf_m2_s, dt_sec, boom_block=self.boom_mask
        )
        self.B_sub = self._advect_diffuse_conservative(
            self.B_sub, u_sub, v_sub, self.params.diff_sub_m2_s, dt_sec, boom_block=None
        )

        # 3. Temperature-dependent logistic growth (off during pure conservation tests)
        if self.enable_growth:
            temp_fac = float(np.exp(-0.5 * ((self.water_temp_c - self.params.growth_opt_temp_c) / 7.5) ** 2))
            b_tot = self.B_surf + self.B_sub
            g_rate = self.params.growth_max_hr * temp_fac * np.maximum(0.0, 1.0 - b_tot / self.params.carrying_capacity)
            self.B_surf = np.where(self.lake.water_mask, self.B_surf * (1.0 + g_rate * dt_hr), 0.0)
            self.B_sub = np.where(self.lake.water_mask, self.B_sub * (1.0 + 0.35 * g_rate * dt_hr), 0.0)

        # 4. Track municipal intake exposure
        intake_scum = float(np.sum(self.lake.intake_sensitivity * self.B_surf))
        self.peak_intake_scum = max(self.peak_intake_scum, intake_scum)
        self.cumulative_intake_exposure += intake_scum * dt_hr

        self.hour_idx += 1
        return self.get_metrics()

    def observe_satellite(
        self,
        cloud_quantile: float = 0.72,
        sar_wind_noise_ms: float = 0.22,
        fai_noise_std: float = 0.02,
    ) -> HABSatelliteFrame:
        """Simulate cloud-masked optical FAI (blind to B_sub!) + thermal WST + cloud-penetrating SAR wind."""
        wm = self.lake.water_mask
        raw_c = self.rng.normal(0.0, 1.0, size=(self.size, self.size))
        cloud_field = gaussian_filter(raw_c, sigma=5.0)
        q_cl = float(np.clip(cloud_quantile, 0.05, 0.99))
        cloud_bool = (cloud_field > float(np.quantile(cloud_field, q_cl))) | (~wm)
        thick_bool = (cloud_field > float(np.quantile(cloud_field, min(0.99, q_cl + 0.16)))) | (~wm)

        fai_clean = np.where(
            wm, np.clip(self.B_surf + self.rng.normal(0.0, fai_noise_std, size=(self.size, self.size)), 0.0, 1.8), 0.0
        )
        fai_obs = np.where(cloud_bool, np.nan, fai_clean).astype(np.float32)

        wst_clean = self.water_temp_c + 0.55 * self.B_surf + self.rng.normal(0.0, 0.20, size=(self.size, self.size))
        wst_obs = np.where(thick_bool, np.nan, wst_clean).astype(np.float32)

        w_u_sar = float(self.wind_u + self.rng.normal(0.0, sar_wind_noise_ms))
        w_v_sar = float(self.wind_v + self.rng.normal(0.0, sar_wind_noise_ms))
        w_s_sar = float(max(0.2, np.hypot(w_u_sar, w_v_sar)))
        cloud_frac = float(np.mean(cloud_bool[wm])) if np.any(wm) else 1.0

        return HABSatelliteFrame(
            hour=self.hour_idx,
            fai_obs=fai_obs,
            wst_obs=wst_obs,
            cloud_mask=cloud_bool.astype(np.float32),
            sar_wind_speed_ms=w_s_sar,
            sar_wind_u=w_u_sar,
            sar_wind_v=w_v_sar,
            cloud_fraction=cloud_frac,
        )

    def total_biomass(self) -> float:
        return float(np.sum((self.B_surf + self.B_sub)[self.lake.water_mask]))

    def surface_biomass(self) -> float:
        return float(np.sum(self.B_surf[self.lake.water_mask]))

    def subsurface_biomass(self) -> float:
        return float(np.sum(self.B_sub[self.lake.water_mask]))

    def centroid_rc(self, layer: str = "surf") -> Tuple[float, float]:
        arr = self.B_surf if layer == "surf" else self.B_sub
        total = float(np.sum(arr)) + 1e-12
        rr, cc = np.mgrid[0:self.size, 0:self.size]
        return float(np.sum(arr * rr) / total), float(np.sum(arr * cc) / total)

    def get_met_vec(self, obs: Optional[HABSatelliteFrame] = None) -> np.ndarray:
        """Build 7-dim normalized meteorological vector aligned with neural_wm and real_hab_dataset."""
        ws = obs.sar_wind_speed_ms if obs is not None else self.wind_speed_ms
        wu = obs.sar_wind_u if obs is not None else self.wind_u
        wv = obs.sar_wind_v if obs is not None else self.wind_v
        hist = self.prev_winds[:-1] if len(self.prev_winds) > 1 else self.prev_winds
        w_prev = float(np.mean(hist[-24:])) if hist else ws
        wind_drop = max(0.0, w_prev - ws)
        return np.array(
            [
                np.clip(ws / 12.0, 0.0, 1.5),
                np.clip(wu / 12.0, -1.5, 1.5),
                np.clip(wv / 12.0, -1.5, 1.5),
                np.clip((self.water_temp_c - 10.0) / 25.0, -0.5, 1.5),
                np.clip(self.solar_rad_wm2 / 900.0, 0.0, 1.5),
                np.clip(wind_drop / 8.0, 0.0, 1.5),
                np.clip(self.lake.nominal_depth_m / 10.0, 0.0, 1.5),
            ],
            dtype=np.float32,
        )

    def get_metrics(self) -> Dict[str, object]:
        cell_km2 = (self.dx / 1000.0) ** 2
        surf_km2 = float(np.sum(self.B_surf > 0.14) * cell_km2)
        sub_km2 = float(np.sum(self.B_sub > 0.14) * cell_km2)
        intake_loss_pct = float(min(85.0, 5.8 * self.cumulative_intake_exposure + 48.0 * self.peak_intake_scum))
        net_prot = float(max(0.0, 100.0 - intake_loss_pct - self.eco_shutdown_cost_pct))
        return {
            "hour": int(self.hour_idx),
            "wind_speed_ms": round(self.wind_speed_ms, 2),
            "wind_u": round(self.wind_u, 2),
            "wind_v": round(self.wind_v, 2),
            "water_temp_c": round(self.water_temp_c, 2),
            "surface_scum_km2": round(surf_km2, 3),
            "subsurface_bloom_km2": round(sub_km2, 3),
            "total_biomass": round(self.total_biomass(), 3),
            "peak_intake_scum": round(self.peak_intake_scum, 4),
            "cumulative_intake_exposure": round(self.cumulative_intake_exposure, 4),
            "intake_crisis_loss_pct": round(intake_loss_pct, 2),
            "eco_shutdown_cost_pct": round(self.eco_shutdown_cost_pct, 2),
            "net_intake_protection_pct": round(net_prot, 2),
            "applied_actions": sorted(self.applied_names),
        }
