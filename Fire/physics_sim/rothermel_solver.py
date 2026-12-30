"""Dimensional Rothermel (1972) + Osher-Sethian Level-Set PDE + Albini (1979) 3D Spotting Wildfire Solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

KG_M2_PER_LB_FT2 = 4.882427636
FT_PER_M = 3.280839895
M_PER_FT = 0.3048
KW_M2_PER_BTU_FT2_MIN = 0.189271
MS_TO_FT_MIN = 196.850394
MPH_TO_MS = 0.44704


@dataclass(frozen=True)
class FuelModelSpec:
    """USFS Anderson-13 / Scott-Burgan FM40 fuel bed physical parameters."""

    code: str
    name: str
    w0_lb_ft2: float
    depth_ft: float
    sav_ft_inv: float
    mx_extinction: float
    heat_btu_lb: float = 8000.0
    rho_p_lb_ft3: float = 32.0
    st_total_mineral: float = 0.0555
    se_eff_mineral: float = 0.010
    waf: float = 0.40


USFS_FUEL_MODELS: Dict[str, FuelModelSpec] = {
    "FM1": FuelModelSpec(
        code="FM1",
        name="Anderson 1 - Short Grass",
        w0_lb_ft2=0.034,
        depth_ft=1.0,
        sav_ft_inv=3500.0,
        mx_extinction=0.12,
        waf=0.36,
    ),
    "FM4": FuelModelSpec(
        code="FM4",
        name="Anderson 4 - Southern California Chaparral",
        w0_lb_ft2=0.598,
        depth_ft=6.0,
        sav_ft_inv=1739.0,
        mx_extinction=0.20,
        waf=0.45,
    ),
    "SH7": FuelModelSpec(
        code="SH7",
        name="Scott-Burgan SH7 - Very High Load Dry Shrub",
        w0_lb_ft2=0.455,
        depth_ft=6.0,
        sav_ft_inv=750.0,
        mx_extinction=0.15,
        waf=0.45,
    ),
    "TU5": FuelModelSpec(
        code="TU5",
        name="Scott-Burgan TU5 - Very High Load Timber-Understory",
        w0_lb_ft2=0.367,
        depth_ft=1.0,
        sav_ft_inv=1500.0,
        mx_extinction=0.25,
        waf=0.30,
    ),
    "TL8": FuelModelSpec(
        code="TL8",
        name="Scott-Burgan TL8 - Long-Needle Litter",
        w0_lb_ft2=0.266,
        depth_ft=0.3,
        sav_ft_inv=1800.0,
        mx_extinction=0.35,
        waf=0.25,
    ),
}


def alexander_1985_lw_ratio(wind_midflame_ms: float) -> float:
    """Alexander (1985) elliptical length-to-width ratio from midflame wind speed (m/s)."""
    u = max(0.0, float(wind_midflame_ms))
    lw = 0.936 * np.exp(0.2566 * u) + 0.461 * np.exp(-0.1548 * u) - 0.397
    return float(np.clip(lw, 1.0, 8.0))


def rothermel_1972_point(
    fuel: FuelModelSpec,
    moisture: float,
    wind_midflame_ms: float = 0.0,
    slope_tan: float = 0.0,
) -> Dict[str, float]:
    """Exact USDA Forest Service INT-115 / Andrews (2018) GTR-371 Rothermel (1972) point solver."""
    w0 = max(0.0, float(fuel.w0_lb_ft2))
    delta = max(1e-4, float(fuel.depth_ft))
    sigma = max(100.0, float(fuel.sav_ft_inv))
    mx = max(1e-3, float(fuel.mx_extinction))
    mf = max(0.0, float(moisture))

    if w0 <= 1e-6 or mf >= mx:
        return {
            "r0_m_min": 0.0,
            "ros_head_m_min": 0.0,
            "phi_w": 0.0,
            "phi_s": 0.0,
            "ir_kw_m2": 0.0,
            "byram_kw_m": 0.0,
            "eta_m": 0.0,
            "residence_min": 384.0 / sigma,
            "beta": 0.0,
            "beta_op": 3.348 * (sigma ** -0.8189),
        }

    rho_b = w0 / delta
    beta = rho_b / fuel.rho_p_lb_ft3
    beta_op = 3.348 * (sigma ** -0.8189)
    beta_ratio = max(1e-4, beta / beta_op)

    sigma_15 = sigma ** 1.5
    gamma_max = sigma_15 / (495.0 + 0.0594 * sigma_15)
    a_exp = 133.0 * (sigma ** -0.7913)
    gamma_prime = gamma_max * (beta_ratio ** a_exp) * np.exp(a_exp * (1.0 - beta_ratio))

    wn = w0 * (1.0 - fuel.st_total_mineral)
    rm = min(1.0, mf / mx)
    eta_m = max(0.0, 1.0 - 2.59 * rm + 5.11 * (rm ** 2) - 3.52 * (rm ** 3))
    eta_s = min(1.0, 0.174 * (fuel.se_eff_mineral ** -0.19))

    ir_btu = gamma_prime * wn * fuel.heat_btu_lb * eta_m * eta_s
    ir_kw_m2 = ir_btu * KW_M2_PER_BTU_FT2_MIN

    xi = np.exp((0.792 + 0.681 * (sigma ** 0.5)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)
    eps = np.exp(-138.0 / sigma)
    q_ig = 250.0 + 1116.0 * mf
    r0_ft_min = (ir_btu * xi) / max(1e-6, rho_b * eps * q_ig)
    r0_m_min = r0_ft_min * M_PER_FT

    u_ft_min = max(0.0, float(wind_midflame_ms)) * MS_TO_FT_MIN
    if u_ft_min > 0.0 and ir_btu > 0.0:
        u_eff = min(u_ft_min, 0.9 * ir_btu)
        c_coef = 7.47 * np.exp(-0.133 * (sigma ** 0.55))
        b_exp = 0.02526 * (sigma ** 0.54)
        e_exp = 0.715 * np.exp(-3.59e-4 * sigma)
        phi_w = c_coef * (u_eff ** b_exp) * (beta_ratio ** (-e_exp))
    else:
        phi_w = 0.0

    tan_s = max(0.0, float(slope_tan))
    phi_s = 5.275 * (max(1e-5, beta) ** -0.3) * (tan_s ** 2)

    ros_head_ft_min = r0_ft_min * (1.0 + phi_w + phi_s)
    ros_head_m_min = ros_head_ft_min * M_PER_FT
    residence_min = 384.0 / sigma
    byram_kw_m = (ir_kw_m2 * residence_min * ros_head_m_min) / 60.0

    return {
        "r0_m_min": float(r0_m_min),
        "ros_head_m_min": float(ros_head_m_min),
        "phi_w": float(phi_w),
        "phi_s": float(phi_s),
        "ir_kw_m2": float(ir_kw_m2),
        "byram_kw_m": float(byram_kw_m),
        "eta_m": float(eta_m),
        "residence_min": float(residence_min),
        "beta": float(beta),
        "beta_op": float(beta_op),
    }


def compute_rothermel_fields(
    fuel_kg_m2: np.ndarray,
    moisture: np.ndarray,
    slope_r: np.ndarray,
    slope_c: np.ndarray,
    fuel_model: FuelModelSpec,
    wind_20ft_mph: float,
    wind_ur: float,
    wind_uc: float,
) -> Dict[str, np.ndarray]:
    """Vectorized 2D Rothermel (1972) + Finney (1998) wind-slope spread fields."""
    w0 = np.maximum(0.0, fuel_kg_m2 / KG_M2_PER_LB_FT2)
    delta = max(1e-4, fuel_model.depth_ft)
    sigma = max(100.0, fuel_model.sav_ft_inv)
    mx = max(1e-3, fuel_model.mx_extinction)
    mf = np.maximum(0.0, moisture)

    active_fuel = (w0 > 1e-4) & (mf < mx)

    rho_b = np.where(active_fuel, w0 / delta, 1e-6)
    beta = np.clip(rho_b / fuel_model.rho_p_lb_ft3, 1e-5, 0.5)
    beta_op = 3.348 * (sigma ** -0.8189)
    beta_ratio = np.clip(beta / beta_op, 1e-3, 20.0)

    sigma_15 = sigma ** 1.5
    gamma_max = sigma_15 / (495.0 + 0.0594 * sigma_15)
    a_exp = 133.0 * (sigma ** -0.7913)
    gamma_prime = gamma_max * (beta_ratio ** a_exp) * np.exp(a_exp * (1.0 - beta_ratio))

    wn = w0 * (1.0 - fuel_model.st_total_mineral)
    rm = np.clip(mf / mx, 0.0, 1.0)
    eta_m = np.maximum(0.0, 1.0 - 2.59 * rm + 5.11 * (rm ** 2) - 3.52 * (rm ** 3))
    eta_s = min(1.0, 0.174 * (fuel_model.se_eff_mineral ** -0.19))

    ir_btu = np.where(active_fuel, gamma_prime * wn * fuel_model.heat_btu_lb * eta_m * eta_s, 0.0)
    ir_kw_m2 = ir_btu * KW_M2_PER_BTU_FT2_MIN

    xi = np.exp((0.792 + 0.681 * (sigma ** 0.5)) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)
    eps = np.exp(-138.0 / sigma)
    q_ig = 250.0 + 1116.0 * mf
    r0_ft_min = np.where(active_fuel, (ir_btu * xi) / np.maximum(1e-6, rho_b * eps * q_ig), 0.0)
    r0_m_min = r0_ft_min * M_PER_FT

    u_mid_ms = max(0.0, float(wind_20ft_mph)) * MPH_TO_MS * fuel_model.waf
    u_ft_min = u_mid_ms * MS_TO_FT_MIN
    c_coef = 7.47 * np.exp(-0.133 * (sigma ** 0.55))
    b_exp = 0.02526 * (sigma ** 0.54)
    e_exp = 0.715 * np.exp(-3.59e-4 * sigma)

    if u_ft_min > 0.0:
        u_eff = np.minimum(u_ft_min, 0.9 * np.maximum(ir_btu, 1e-6))
        phi_w = np.where(active_fuel, c_coef * (u_eff ** b_exp) * (beta_ratio ** (-e_exp)), 0.0)
    else:
        phi_w = np.zeros_like(w0)

    # Upslope vector (grad elev) and Finney vector addition phi_w * u_w + phi_s * u_s
    slope_mag = np.hypot(slope_r, slope_c)
    upslope_ur = np.where(slope_mag > 1e-6, slope_r / np.maximum(slope_mag, 1e-6), 0.0)
    upslope_uc = np.where(slope_mag > 1e-6, slope_c / np.maximum(slope_mag, 1e-6), 0.0)
    phi_s = np.where(active_fuel, 5.275 * (beta ** -0.3) * (slope_mag ** 2), 0.0)

    vec_r = phi_w * wind_ur + phi_s * upslope_ur
    vec_c = phi_w * wind_uc + phi_s * upslope_uc
    phi_eff = np.hypot(vec_r, vec_c)

    head_ur = np.where(phi_eff > 1e-6, vec_r / np.maximum(phi_eff, 1e-6), wind_ur)
    head_uc = np.where(phi_eff > 1e-6, vec_c / np.maximum(phi_eff, 1e-6), wind_uc)

    ros_head_m_min = r0_m_min * (1.0 + phi_eff)
    residence_min = 384.0 / sigma
    byram_kw_m = (ir_kw_m2 * residence_min * ros_head_m_min) / 60.0

    # Equivalent midflame wind speed from phi_eff (Finney 1998) for elliptical L/W
    denom_w = np.maximum(1e-6, c_coef * (beta_ratio ** (-e_exp)))
    u_eq_ft_min = np.where(phi_eff > 1e-5, (phi_eff / denom_w) ** (1.0 / b_exp), 0.0)
    u_eq_ms = np.clip(u_eq_ft_min / MS_TO_FT_MIN, 0.0, 20.0)
    lw_ratio = np.clip(
        0.936 * np.exp(0.2566 * u_eq_ms) + 0.461 * np.exp(-0.1548 * u_eq_ms) - 0.397,
        1.0,
        8.0,
    )

    return {
        "r0_m_min": r0_m_min.astype(np.float32),
        "ros_head_m_min": ros_head_m_min.astype(np.float32),
        "phi_w": phi_w.astype(np.float32),
        "phi_s": phi_s.astype(np.float32),
        "phi_eff": phi_eff.astype(np.float32),
        "head_ur": head_ur.astype(np.float32),
        "head_uc": head_uc.astype(np.float32),
        "lw_ratio": lw_ratio.astype(np.float32),
        "ir_kw_m2": ir_kw_m2.astype(np.float32),
        "byram_kw_m": byram_kw_m.astype(np.float32),
        "residence_min": np.full_like(r0_m_min, residence_min, dtype=np.float32),
    }


@dataclass
class TerrainSpec:
    """Physical terrain & fuel substrate (supports synthetic California or real WildfireSpreadTS)."""

    size: int
    cell_size_m: float
    elevation_m: np.ndarray       # (N, N) meters above sea level
    slope_r: np.ndarray           # d(elev)/d(row_m)
    slope_c: np.ndarray           # d(elev)/d(col_m)
    fuel_kg_m2: np.ndarray        # (N, N) dry fuel load in kg/m^2
    moisture: np.ndarray          # (N, N) fuel moisture ratio (0.04..0.35)
    wui_value: np.ndarray         # (N, N) normalized community asset value (sum=1)
    wui_mask: np.ndarray          # (N, N) boolean urban interface footprint
    fuel_model: FuelModelSpec = field(default_factory=lambda: USFS_FUEL_MODELS["FM4"])


def build_california_palisades_terrain(size: int = 96) -> TerrainSpec:
    """Construct a realistic 96x96 (16 km x 16 km) Santa Monica Mountains -> Palisades WUI terrain."""
    cell_size_m = 16_000.0 / size
    rr, cc = np.mgrid[0:size, 0:size]
    rn = rr / float(size)
    cn = cc / float(size)

    # Multi-ridge coastal mountain topography sloping down toward SW coastal community.
    ridge1 = 520.0 * np.exp(-((rn - (0.62 * cn - 0.04)) ** 2) / 0.025)
    ridge2 = 380.0 * np.exp(-((rn - (0.52 * cn + 0.24)) ** 2) / 0.030)
    canyon = -180.0 * np.exp(-((rn - (0.78 * cn + 0.05)) ** 2) / 0.008)
    coastal_drop = 260.0 * (1.0 - 0.55 * rn + 0.35 * cn)
    elev_m = np.clip(coastal_drop + ridge1 + ridge2 + canyon, 15.0, 920.0).astype(np.float32)

    grad_r, grad_c = np.gradient(elev_m, cell_size_m)

    # Dense chaparral in canyons/ridges (FM4 ~2.92 kg/m^2); lighter fuel in coastal urban zone (SW).
    urban_mask = (rn >= 0.58) & (cn <= 0.44) & (elev_m < 380.0)
    corridor = np.exp(-((rn - (0.72 - 0.72 * cn)) ** 2) / 0.022)
    fuel = np.where(urban_mask, 0.95, 2.55 + 0.55 * corridor).astype(np.float32)
    moisture = np.where(urban_mask, 0.13, 0.060).astype(np.float32)

    # Coastal WUI asset concentration (Palisades-style neighborhoods).
    wui_raw = np.exp(-(((rn - 0.76) ** 2) / 0.018 + ((cn - 0.22) ** 2) / 0.022))
    wui_raw[wui_raw < 0.09] = 0.0
    wui_val = (wui_raw / (wui_raw.sum() + 1e-8)).astype(np.float32)

    return TerrainSpec(
        size=size,
        cell_size_m=cell_size_m,
        elevation_m=elev_m,
        slope_r=grad_r.astype(np.float32),
        slope_c=grad_c.astype(np.float32),
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=wui_val,
        wui_mask=wui_raw > 0.12,
        fuel_model=USFS_FUEL_MODELS["FM4"],
    )


@dataclass
class BulldozerCrew:
    """Physical firebreak construction crew scraping mineral-soil trenches along waypoints."""

    crew_id: str
    waypoints: List[Tuple[int, int]]
    width_cells: int = 2
    speed_cells_per_step: float = 2.6
    start_step: int = 4
    _path: List[Tuple[int, int]] = field(init=False, default_factory=list)
    _cursor: int = 0
    current_pos: Tuple[int, int] = (0, 0)
    completed: bool = False
    retreated: bool = False

    def _build_path(self, waypoints: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        pts: List[Tuple[int, int]] = []
        for (r0, c0), (r1, c1) in zip(waypoints[:-1], waypoints[1:]):
            n_sub = max(abs(r1 - r0), abs(c1 - c0), 1) * 2
            rs = np.round(np.linspace(r0, r1, n_sub)).astype(int)
            cs = np.round(np.linspace(c0, c1, n_sub)).astype(int)
            for r, c in zip(rs, cs):
                if not pts or pts[-1] != (int(r), int(c)):
                    pts.append((int(r), int(c)))
        return pts

    def __post_init__(self) -> None:
        self._path = self._build_path(self.waypoints)
        if self._path:
            self.current_pos = self._path[0]

    def redirect(
        self,
        new_waypoints: List[Tuple[int, int]],
        width_cells: Optional[int] = None,
        start_step: Optional[int] = None,
        speed_cells_per_step: Optional[float] = None,
    ) -> None:
        """Re-task an existing crew to a new firebreak trajectory without adding fleet budget."""
        self.waypoints = list(new_waypoints)
        self._path = self._build_path(self.waypoints)
        self._cursor = 0
        self.completed = False
        self.retreated = False
        if width_cells is not None:
            self.width_cells = int(width_cells)
        if start_step is not None:
            self.start_step = int(start_step)
        if speed_cells_per_step is not None:
            self.speed_cells_per_step = float(speed_cells_per_step)
        if self._path:
            self.current_pos = self._path[0]

    @property
    def progress_pct(self) -> float:
        if not self._path:
            return 100.0
        return float(min(100.0, 100.0 * self._cursor / max(1, len(self._path) - 1)))


@dataclass
class EmberParticle:
    """3D Lagrangian spotting ember lofted by Byram buoyancy plume and settling at terminal velocity."""

    r: float
    c: float
    z_m: float
    vr_ms: float
    vc_ms: float
    vz_ms: float
    max_z_m: float
    vt_ms: float
    heat_k: float


@dataclass
class SmokeParcel:
    """3D Lagrangian smoke parcel rising and drifting downwind."""

    r: float
    c: float
    z_m: float
    age: int = 0


class ContinuousWildfirePhysics:
    """Dimensional Rothermel (1972) + Osher-Sethian Level-Set PDE + Albini (1979) Spotting + Bulldozers."""

    STATE_UNBURNED = 0
    STATE_PREHEATING = 1
    STATE_ACTIVE = 2
    STATE_SMOLDERING = 3
    STATE_CHARRED = 4
    STATE_FIREBREAK = 5

    def __init__(
        self,
        terrain: TerrainSpec,
        dt_min: float = 3.0,
        seed: int = 42,
        fuel_model: Optional[FuelModelSpec] = None,
        ignition_rc: Optional[Tuple[int, int]] = None,
        ignition_radius_m: Optional[float] = None,
        constant_wind: Optional[Tuple[float, float, float]] = None,
        enable_spotting: bool = True,
        wind_shift: Optional[Tuple[int, float, float, float]] = None,
    ) -> None:
        self.terrain = terrain
        self.n = terrain.size
        self.dx = float(terrain.cell_size_m)
        self.dt_min = float(dt_min)
        self.dt_sec = self.dt_min * 60.0
        self.rng = np.random.default_rng(seed)
        self.step_idx = 0
        self.fuel_model = fuel_model or terrain.fuel_model
        self.constant_wind = constant_wind
        self.enable_spotting = enable_spotting
        self.wind_shift = wind_shift

        self.ambient_k = 295.0
        self.ignition_k = 575.0
        self.temp_k = np.full((self.n, self.n), self.ambient_k, dtype=np.float32)
        self.initial_fuel = terrain.fuel_kg_m2.copy().astype(np.float32)
        self.fuel = terrain.fuel_kg_m2.copy().astype(np.float32)
        self.hrr_mw = np.zeros((self.n, self.n), dtype=np.float32)
        self.state = np.full((self.n, self.n), self.STATE_UNBURNED, dtype=np.int8)
        self.firebreak_mask = np.zeros((self.n, self.n), dtype=bool)

        # Initialize continuous Level-Set signed distance field phi (meters, <= 0 is burned)
        ir, ic = ignition_rc if ignition_rc is not None else (int(0.18 * self.n), int(0.72 * self.n))
        r_init = float(ignition_radius_m) if ignition_radius_m is not None else max(1.5 * self.dx, 180.0)
        rr, cc = np.mgrid[0:self.n, 0:self.n]
        self._rr_m = (rr * self.dx).astype(np.float32)
        self._cc_m = (cc * self.dx).astype(np.float32)
        self.phi = (np.hypot((rr - ir) * self.dx, (cc - ic) * self.dx) - r_init).astype(np.float32)

        self.burned_mask = self.phi <= 0.0
        self.state[self.burned_mask] = self.STATE_ACTIVE
        self.temp_k[self.burned_mask] = 1020.0

        self.crews: List[BulldozerCrew] = []
        self.embers: List[EmberParticle] = []
        self.smoke_parcels: List[SmokeParcel] = []

        # Physical field diagnostics & coarse satellite tracking.
        self.ros_m_min = np.zeros((self.n, self.n), dtype=np.float32)
        self.byram_kw_m = np.zeros((self.n, self.n), dtype=np.float32)
        self.reaction_intensity_kw_m2 = np.zeros((self.n, self.n), dtype=np.float32)
        self.last_surprise_st = 0.25
        self.last_goes_8x8 = np.zeros((8, 8), dtype=np.float32)
        self.last_smoke_8x8 = np.zeros((8, 8), dtype=np.float32)
        self.last_smoke_pct = 0.0
        self.history: List[Dict[str, float]] = []

    def add_bulldozer_crew(self, crew: BulldozerCrew) -> None:
        self.crews.append(crew)

    def redirect_crew(
        self,
        crew_id: str,
        new_waypoints: List[Tuple[int, int]],
        width_cells: Optional[int] = None,
        start_step: Optional[int] = None,
        speed_cells_per_step: Optional[float] = None,
    ) -> Optional[BulldozerCrew]:
        """Redirect an existing bulldozer crew in-place to preserve strict equal-fleet budget."""
        for crew in self.crews:
            if crew.crew_id == crew_id:
                crew.redirect(
                    new_waypoints,
                    width_cells=width_cells,
                    start_step=start_step,
                    speed_cells_per_step=speed_cells_per_step,
                )
                return crew
        return None

    def wind_schedule(self, step: int) -> Tuple[float, float, float]:
        """Return (wind_20ft_mph, unit_dr, unit_dc). Surges to 90 mph Santa Ana after t=45 min."""
        if self.constant_wind is not None:
            mph0, dr0, dc0 = self.constant_wind
        else:
            t_min = step * self.dt_min
            if t_min < 45.0:
                mph0 = 35.0
                dr0, dc0 = 0.64, -0.77
            else:
                ramp = min(1.0, (t_min - 45.0) / 18.0)
                mph0 = 35.0 + ramp * 55.0 + 3.5 * np.sin(0.25 * step)
                dr0, dc0 = 0.71, -0.70

        if self.wind_shift is not None and step >= self.wind_shift[0]:
            s0, mph1, dr1, dc1 = self.wind_shift
            alpha = min(1.0, (step - s0 + 1) / 4.0)
            mph0 = (1.0 - alpha) * float(mph0) + alpha * float(mph1)
            dr0 = (1.0 - alpha) * float(dr0) + alpha * float(dr1)
            dc0 = (1.0 - alpha) * float(dc0) + alpha * float(dc1)

        norm = float(np.hypot(dr0, dc0))
        if norm < 1e-8:
            return float(mph0), 0.0, 1.0
        return float(mph0), float(dr0 / norm), float(dc0 / norm)

    def _advance_bulldozers(self) -> None:
        for crew in self.crews:
            if self.step_idx < crew.start_step or crew.completed or crew.retreated:
                continue
            steps_to_move = max(1, int(round(crew.speed_cells_per_step)))
            for _ in range(steps_to_move):
                if crew._cursor >= len(crew._path):
                    crew.completed = True
                    break
                r, c = crew._path[crew._cursor]
                if self.state[r, c] == self.STATE_ACTIVE or self.temp_k[r, c] > 650.0:
                    crew.retreated = True
                    break
                crew.current_pos = (r, c)
                half = max(0, crew.width_cells - 1)
                r0, r1 = max(0, r - half), min(self.n, r + half + 1)
                c0, c1 = max(0, c - half), min(self.n, c + half + 1)
                patch = np.zeros((self.n, self.n), dtype=bool)
                patch[r0:r1, c0:c1] = True
                valid = patch & (self.state != self.STATE_ACTIVE) & (~self.burned_mask)
                self.firebreak_mask |= valid
                self.fuel[valid] = 0.0
                self.temp_k[valid] = self.ambient_k
                self.state[valid] = self.STATE_FIREBREAK
                crew._cursor += 1
                if crew._cursor >= len(crew._path):
                    crew.completed = True
                    break

    def _compute_elliptical_normal_speed(self, fields: Dict[str, np.ndarray]) -> np.ndarray:
        """Richards (1990) / Mallet (2009) normal speed along outward level-set gradient."""
        padded = np.pad(self.phi, 1, mode="edge")
        dphi_dr = (padded[2:, 1:-1] - padded[:-2, 1:-1]) / (2.0 * self.dx)
        dphi_dc = (padded[1:-1, 2:] - padded[1:-1, :-2]) / (2.0 * self.dx)
        grad_norm = np.hypot(dphi_dr, dphi_dc)
        nr = np.where(grad_norm > 1e-8, dphi_dr / np.maximum(grad_norm, 1e-8), 0.0)
        nc = np.where(grad_norm > 1e-8, dphi_dc / np.maximum(grad_norm, 1e-8), 0.0)

        cos_th = np.clip(nr * fields["head_ur"] + nc * fields["head_uc"], -1.0, 1.0)
        sin2_th = np.maximum(0.0, 1.0 - cos_th ** 2)

        lw = fields["lw_ratio"]
        ecc = np.sqrt(np.maximum(0.0, 1.0 - 1.0 / (lw ** 2)))
        r_head = fields["ros_head_m_min"]
        a = r_head / (1.0 + ecc)
        c = a * ecc
        b = a / lw

        normal_speed = c * cos_th + np.sqrt((a ** 2) * (cos_th ** 2) + (b ** 2) * sin2_th)
        blocked = self.firebreak_mask | (self.fuel <= 0.05) | (self.terrain.moisture >= self.fuel_model.mx_extinction)
        return np.where(blocked, 0.0, np.maximum(0.0, normal_speed)).astype(np.float32)

    def _step_level_set(self, fields: Dict[str, np.ndarray]) -> None:
        """Monotone Osher-Sethian Godunov upwind advection with per-substep normal speed."""
        max_ros = float(np.nanmax(fields["ros_head_m_min"]))
        if max_ros <= 1e-6:
            return

        cfl_dt = 0.30 * self.dx / max_ros
        n_sub = min(400, max(1, int(np.ceil(self.dt_min / cfl_dt))))
        sub_dt = self.dt_min / float(n_sub)

        phi = self.phi.astype(np.float64)
        inv_dx = 1.0 / float(self.dx)
        for _ in range(n_sub):
            self.phi = phi.astype(np.float32)
            normal_speed = self._compute_elliptical_normal_speed(fields).astype(np.float64)
            p = np.pad(phi, 1, mode="edge")
            dx_minus = (phi - p[1:-1, :-2]) * inv_dx
            dx_plus = (p[1:-1, 2:] - phi) * inv_dx
            dy_minus = (phi - p[:-2, 1:-1]) * inv_dx
            dy_plus = (p[2:, 1:-1] - phi) * inv_dx

            grad_upwind = np.sqrt(
                np.maximum(dx_minus, 0.0) ** 2
                + np.minimum(dx_plus, 0.0) ** 2
                + np.maximum(dy_minus, 0.0) ** 2
                + np.minimum(dy_plus, 0.0) ** 2
            )
            phi = phi - sub_dt * normal_speed * grad_upwind

        self.phi = np.clip(phi, -1e6, 1e6).astype(np.float32)

    def _advance_3d_particles(self, wind_mph: float, wr: float, wc: float) -> None:
        wind_ms = max(0.0, wind_mph) * MPH_TO_MS
        active_pts = np.argwhere(self.state == self.STATE_ACTIVE)

        # 1) Albini (1979) / Manzello lofted firebrand spotting driven by Byram fireline intensity
        if self.enable_spotting and wind_mph > 45.0 and len(active_pts) > 0:
            n_spawn = min(14, len(active_pts), max(1, len(active_pts) // 16))
            picks = active_pts[self.rng.choice(len(active_pts), size=n_spawn, replace=False)]
            for r, c in picks:
                ib = float(self.byram_kw_m[r, c])
                if ib > 800.0 and self.rng.random() < 0.50:
                    max_z = float(np.clip(4.2 * (ib ** 0.36), 30.0, 240.0))
                    self.embers.append(
                        EmberParticle(
                            r=float(r),
                            c=float(c),
                            z_m=float(self.terrain.elevation_m[r, c] + 12.0),
                            vr_ms=wr * wind_ms * 0.45 + float(self.rng.normal(0.0, 1.2)),
                            vc_ms=wc * wind_ms * 0.45 + float(self.rng.normal(0.0, 1.2)),
                            vz_ms=float(self.rng.uniform(5.0, 9.0)),
                            max_z_m=float(self.terrain.elevation_m[r, c] + max_z),
                            vt_ms=float(self.rng.uniform(2.5, 4.0)),
                            heat_k=960.0,
                        )
                    )

        kept_embers: List[EmberParticle] = []
        n_ember_sub = 10
        dt_emb = self.dt_sec / float(n_ember_sub)
        for emb in self.embers:
            landed = False
            out_of_bounds = False
            for _ in range(n_ember_sub):
                emb.r += (emb.vr_ms * dt_emb) / self.dx
                emb.c += (emb.vc_ms * dt_emb) / self.dx
                if emb.z_m >= emb.max_z_m and emb.vz_ms > 0.0:
                    emb.vz_ms = -emb.vt_ms
                elif emb.vz_ms > -emb.vt_ms:
                    emb.vz_ms = max(-emb.vt_ms, emb.vz_ms - 0.35 * dt_emb)
                emb.z_m = min(emb.max_z_m, emb.z_m + emb.vz_ms * dt_emb)

                ri, ci = int(round(emb.r)), int(round(emb.c))
                if not (0 <= ri < self.n and 0 <= ci < self.n):
                    out_of_bounds = True
                    break
                ground_z = float(self.terrain.elevation_m[ri, ci])
                if emb.z_m <= ground_z and emb.vz_ms < 0.0:
                    landed = True
                    if (
                        self.state[ri, ci] in (self.STATE_UNBURNED, self.STATE_PREHEATING)
                        and self.fuel[ri, ci] > 0.20
                        and self.terrain.moisture[ri, ci] < self.fuel_model.mx_extinction
                        and not self.firebreak_mask[ri, ci]
                    ):
                        spot_r_m = emb.r * self.dx
                        spot_c_m = emb.c * self.dx
                        dist_spot = np.hypot(self._rr_m - spot_r_m, self._cc_m - spot_c_m)
                        self.phi = np.minimum(self.phi, dist_spot - 0.65 * self.dx).astype(np.float32)
                        self.burned_mask = self.phi <= 0.0
                        self.temp_k[ri, ci] = max(self.temp_k[ri, ci], 680.0)
                        self.state[ri, ci] = self.STATE_ACTIVE
                    break
            if not landed and not out_of_bounds:
                kept_embers.append(emb)
        self.embers = kept_embers[-120:]

        # 2) Buoyant 3D smoke plume parcels
        if len(active_pts) > 0:
            n_sm = min(18, len(active_pts), max(2, len(active_pts) // 12))
            picks = active_pts[self.rng.choice(len(active_pts), size=n_sm, replace=False)]
            for r, c in picks:
                self.smoke_parcels.append(
                    SmokeParcel(
                        r=float(r + self.rng.normal(0.0, 0.4)),
                        c=float(c + self.rng.normal(0.0, 0.4)),
                        z_m=float(self.terrain.elevation_m[r, c] + 45.0),
                    )
                )
        kept_smoke: List[SmokeParcel] = []
        for sp in self.smoke_parcels:
            sp.r += wr * (0.40 + 0.020 * wind_mph) + float(self.rng.normal(0.0, 0.25))
            sp.c += wc * (0.40 + 0.020 * wind_mph) + float(self.rng.normal(0.0, 0.25))
            sp.z_m += 24.0
            sp.age += 1
            if sp.age < 16 and 0 <= sp.r < self.n and 0 <= sp.c < self.n:
                kept_smoke.append(sp)
        self.smoke_parcels = kept_smoke[-320:]

    def step(self) -> Dict[str, float]:
        self._advance_bulldozers()
        wind_mph, wr, wc = self.wind_schedule(self.step_idx)

        fields = compute_rothermel_fields(
            fuel_kg_m2=self.initial_fuel,
            moisture=self.terrain.moisture,
            slope_r=self.terrain.slope_r,
            slope_c=self.terrain.slope_c,
            fuel_model=self.fuel_model,
            wind_20ft_mph=wind_mph,
            wind_ur=wr,
            wind_uc=wc,
        )
        self.ros_m_min = fields["ros_head_m_min"]
        self.byram_kw_m = fields["byram_kw_m"]
        self.reaction_intensity_kw_m2 = fields["ir_kw_m2"]

        self._step_level_set(fields)

        # Synchronize discrete physical masks & thermal/fuel states from continuous phi
        newly_burned = (self.phi <= 0.0) & (~self.burned_mask) & (~self.firebreak_mask) & (self.fuel > 0.05)
        self.burned_mask |= newly_burned
        self.state[newly_burned] = self.STATE_ACTIVE
        self.temp_k[newly_burned] = np.maximum(self.temp_k[newly_burned], 920.0)

        # Narrow radiative/convective preheating halo ahead of active front (0 < phi < 0.75*dx)
        preheat_zone = (
            (self.phi > 0.0)
            & (self.phi < 0.75 * self.dx)
            & (self.state == self.STATE_UNBURNED)
            & (~self.firebreak_mask)
            & (self.ros_m_min > 1e-3)
        )
        self.state[preheat_zone] = self.STATE_PREHEATING
        self.temp_k[preheat_zone] = np.maximum(self.temp_k[preheat_zone], 430.0)

        # Active burning consumes fuel over physical burnout duration (flaming front + coarse woody burnout)
        still_active = self.state == self.STATE_ACTIVE
        res_min = float(fields["residence_min"][0, 0])
        burnout_min = max(4.5, res_min * 15.0)
        frac_burn = min(0.65, self.dt_min / burnout_min)
        burn_amt = np.where(still_active, self.initial_fuel * frac_burn, 0.0)
        self.fuel = np.maximum(0.0, self.fuel - burn_amt)
        self.hrr_mw = np.where(still_active, self.reaction_intensity_kw_m2 * (self.dx ** 2) / 1000.0, 0.0)
        self.temp_k = np.where(
            still_active & (self.fuel > 0.12),
            np.maximum(self.temp_k, 860.0 + 180.0 * np.clip(self.fuel / 3.0, 0.0, 1.0)),
            self.temp_k,
        )

        to_smolder = still_active & (self.fuel <= 0.12)
        self.state[to_smolder] = self.STATE_SMOLDERING

        smoldering = self.state == self.STATE_SMOLDERING
        self.temp_k = np.where(smoldering, self.ambient_k + 0.72 * (self.temp_k - self.ambient_k), self.temp_k)
        to_char = smoldering & (self.temp_k < 390.0)
        self.state[to_char] = self.STATE_CHARRED

        self._advance_3d_particles(wind_mph, wr, wc)

        # Compute smoke occlusion first, then smoke-attenuated 8x8 GOES thermal view & uncheated innovation.
        prev_goes = self.last_goes_8x8.copy()
        smoke_grid = np.zeros((self.n, self.n), dtype=bool)
        for sp in self.smoke_parcels:
            ri, ci = int(round(sp.r)), int(round(sp.c))
            if 0 <= ri < self.n and 0 <= ci < self.n:
                smoke_grid[ri, ci] = True
        smoke_grid = binary_dilation(smoke_grid, iterations=2)
        self.last_smoke_pct = float(smoke_grid.mean() * 100.0)

        f = self.n // 8
        self.last_smoke_8x8 = (smoke_grid.reshape(8, f, 8, f).mean(axis=(1, 3)) > 0.45).astype(np.float32)

        blurred = gaussian_filter(np.clip((self.temp_k - 310.0) / 700.0, 0.0, 1.0), sigma=2.2)
        attenuated = np.where(smoke_grid, blurred * 0.25, blurred)
        self.last_goes_8x8 = attenuated.reshape(8, f, 8, f).mean(axis=(1, 3)).astype(np.float32)

        unocc = self.last_smoke_8x8 < 0.5
        if np.any(unocc):
            innov = float(np.mean(np.abs(self.last_goes_8x8 - prev_goes)[unocc]) * 25.0)
        else:
            innov = 0.0
        self.last_surprise_st = float(np.clip(0.25 + innov, 0.1, 4.5))

        self.step_idx += 1
        metrics = self.get_metrics(wind_mph)
        self.history.append(metrics)
        return metrics

    def get_metrics(self, wind_mph: Optional[float] = None) -> Dict[str, float]:
        if wind_mph is None:
            wind_mph, _, _ = self.wind_schedule(max(0, self.step_idx - 1))
        cell_area_km2 = (self.dx / 1000.0) ** 2
        burned_km2 = float(self.burned_mask.sum() * cell_area_km2)
        wui_loss = float((self.burned_mask * self.terrain.wui_value).sum() * 100.0)
        fb_prog = float(np.mean([c.progress_pct for c in self.crews])) if self.crews else 0.0
        return {
            "step": float(self.step_idx),
            "time_min": float(self.step_idx * self.dt_min),
            "wind_mph": float(wind_mph),
            "burned_area_km2": burned_km2,
            "wui_protected_pct": float(100.0 - wui_loss),
            "firebreak_progress_pct": fb_prog,
            "active_embers": float(len(self.embers)),
            "surprise_st": float(self.last_surprise_st),
            "smoke_occlusion_pct": float(self.last_smoke_pct),
            "max_ros_m_min": float(self.ros_m_min.max()),
            "max_byram_kw_m": float(self.byram_kw_m.max()),
        }
