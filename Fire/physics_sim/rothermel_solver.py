"""Continuous Rothermel heat-flux wildfire solver with 3D spotting embers & dynamic bulldozers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter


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

    # Dense chaparral in canyons/ridges; lighter fuel in coastal urban zone (SW).
    urban_mask = (rn >= 0.58) & (cn <= 0.44) & (elev_m < 380.0)
    corridor = np.exp(-((rn - (0.72 - 0.72 * cn)) ** 2) / 0.022)
    fuel = np.where(urban_mask, 0.75, 2.25 + 0.55 * corridor).astype(np.float32)
    moisture = np.where(urban_mask, 0.14, 0.065).astype(np.float32)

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

    def __post_init__(self) -> None:
        pts: List[Tuple[int, int]] = []
        for (r0, c0), (r1, c1) in zip(self.waypoints[:-1], self.waypoints[1:]):
            n_sub = max(abs(r1 - r0), abs(c1 - c0), 1) * 2
            rs = np.round(np.linspace(r0, r1, n_sub)).astype(int)
            cs = np.round(np.linspace(c0, c1, n_sub)).astype(int)
            for r, c in zip(rs, cs):
                if not pts or pts[-1] != (int(r), int(c)):
                    pts.append((int(r), int(c)))
        self._path = pts
        if self._path:
            self.current_pos = self._path[0]

    @property
    def progress_pct(self) -> float:
        if not self._path:
            return 100.0
        return float(min(100.0, 100.0 * self._cursor / max(1, len(self._path) - 1)))


@dataclass
class EmberParticle:
    """3D Lagrangian spotting ember lofted by convective plume and advected by wind."""

    r: float
    c: float
    z_m: float
    vr: float
    vc: float
    vz_ms: float
    heat_k: float


@dataclass
class SmokeParcel:
    """3D Lagrangian smoke parcel rising and drifting downwind."""

    r: float
    c: float
    z_m: float
    age: int = 0


class ContinuousWildfirePhysics:
    """Continuous temperature/fuel PDE + Rothermel anisotropic flux + 3D embers + bulldozers."""

    STATE_UNBURNED = 0
    STATE_PREHEATING = 1
    STATE_ACTIVE = 2
    STATE_SMOLDERING = 3
    STATE_CHARRED = 4
    STATE_FIREBREAK = 5

    def __init__(self, terrain: TerrainSpec, dt_min: float = 3.0, seed: int = 42) -> None:
        self.terrain = terrain
        self.n = terrain.size
        self.dt_min = dt_min
        self.dt_sec = dt_min * 60.0
        self.rng = np.random.default_rng(seed)
        self.step_idx = 0

        self.ambient_k = 295.0
        self.ignition_k = 575.0
        self.temp_k = np.full((self.n, self.n), self.ambient_k, dtype=np.float32)
        self.fuel = terrain.fuel_kg_m2.copy()
        self.hrr_mw = np.zeros((self.n, self.n), dtype=np.float32)
        self.state = np.full((self.n, self.n), self.STATE_UNBURNED, dtype=np.int8)
        self.firebreak_mask = np.zeros((self.n, self.n), dtype=bool)
        self.burned_mask = np.zeros((self.n, self.n), dtype=bool)

        # Ignite in NE canyon around (0.18*N, 0.72*N).
        ir, ic = int(0.18 * self.n), int(0.72 * self.n)
        rad = max(2, self.n // 32)
        self.temp_k[ir - rad : ir + rad + 1, ic - rad : ic + rad + 1] = 1040.0
        self.state[ir - rad : ir + rad + 1, ic - rad : ic + rad + 1] = self.STATE_ACTIVE
        self.burned_mask[ir - rad : ir + rad + 1, ic - rad : ic + rad + 1] = True

        self.crews: List[BulldozerCrew] = []
        self.embers: List[EmberParticle] = []
        self.smoke_parcels: List[SmokeParcel] = []

        # Telemetry & coarse satellite tracking.
        self.last_surprise_st = 0.25
        self.last_goes_8x8 = np.zeros((8, 8), dtype=np.float32)
        self.last_smoke_pct = 0.0
        self.history: List[Dict[str, float]] = []

    def add_bulldozer_crew(self, crew: BulldozerCrew) -> None:
        self.crews.append(crew)

    def wind_schedule(self, step: int) -> Tuple[float, float, float]:
        """Return (wind_mph, unit_dr, unit_dc). Surges to 90 mph Santa Ana after t=45 min."""
        t_min = step * self.dt_min
        if t_min < 45.0:
            mph = 35.0
            dr, dc = 0.64, -0.77
        else:
            ramp = min(1.0, (t_min - 45.0) / 18.0)
            mph = 35.0 + ramp * 55.0 + 3.5 * np.sin(0.25 * step)
            dr, dc = 0.71, -0.70
        norm = float(np.hypot(dr, dc))
        return float(mph), dr / norm, dc / norm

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
                # Scrape mineral-soil firebreak ribbon around (r, c).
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

    def _advance_3d_particles(self, wind_mph: float, wr: float, wc: float) -> None:
        wind_ms = wind_mph * 0.44704
        # 1) Launch new 3D embers from intense active flames under high wind.
        active_pts = np.argwhere((self.state == self.STATE_ACTIVE) & (self.temp_k > 830.0))
        if wind_mph > 58.0 and len(active_pts) > 0:
            n_spawn = min(14, max(1, len(active_pts) // 18))
            picks = active_pts[self.rng.choice(len(active_pts), size=n_spawn, replace=False)]
            for r, c in picks:
                if self.rng.random() < 0.55:
                    self.embers.append(
                        EmberParticle(
                            r=float(r),
                            c=float(c),
                            z_m=float(self.terrain.elevation_m[r, c] + 25.0),
                            vr=wr * (wind_ms * 0.09) + float(self.rng.normal(0, 0.25)),
                            vc=wc * (wind_ms * 0.09) + float(self.rng.normal(0, 0.25)),
                            vz_ms=float(self.rng.uniform(4.5, 9.0)),
                            heat_k=960.0,
                        )
                    )

        # 2) Advect embers in 3D & ignite unburned landing fuel.
        kept_embers: List[EmberParticle] = []
        for emb in self.embers:
            emb.r += emb.vr
            emb.c += emb.vc
            emb.vz_ms -= 0.45  # Buoyancy decay -> gravity settling
            emb.z_m += emb.vz_ms * 12.0
            ri, ci = int(round(emb.r)), int(round(emb.c))
            if not (0 <= ri < self.n and 0 <= ci < self.n):
                continue
            ground_z = float(self.terrain.elevation_m[ri, ci])
            if emb.z_m <= ground_z:
                # Landed! Check if unburned fuel exists (firebreak trench has fuel=0).
                if (
                    self.state[ri, ci] in (self.STATE_UNBURNED, self.STATE_PREHEATING)
                    and self.fuel[ri, ci] > 0.25
                    and not self.firebreak_mask[ri, ci]
                ):
                    self.temp_k[ri, ci] = max(self.temp_k[ri, ci], 630.0)
                    self.state[ri, ci] = self.STATE_ACTIVE
                    self.burned_mask[ri, ci] = True
            else:
                kept_embers.append(emb)
        self.embers = kept_embers[-120:]

        # 3) Spawn & advect 3D buoyant smoke parcels.
        if len(active_pts) > 0:
            n_sm = min(18, max(2, len(active_pts) // 12))
            picks = active_pts[self.rng.choice(len(active_pts), size=n_sm, replace=False)]
            for r, c in picks:
                self.smoke_parcels.append(
                    SmokeParcel(
                        r=float(r + self.rng.normal(0, 0.5)),
                        c=float(c + self.rng.normal(0, 0.5)),
                        z_m=float(self.terrain.elevation_m[r, c] + 45.0),
                    )
                )
        kept_smoke: List[SmokeParcel] = []
        for sp in self.smoke_parcels:
            sp.r += wr * (0.45 + 0.022 * wind_mph) + float(self.rng.normal(0, 0.25))
            sp.c += wc * (0.45 + 0.022 * wind_mph) + float(self.rng.normal(0, 0.25))
            sp.z_m += 24.0
            sp.age += 1
            if sp.age < 16 and 0 <= sp.r < self.n and 0 <= sp.c < self.n:
                kept_smoke.append(sp)
        self.smoke_parcels = kept_smoke[-320:]

    def step(self) -> Dict[str, float]:
        self._advance_bulldozers()
        wind_mph, wr, wc = self.wind_schedule(self.step_idx)

        # Anisotropic Rothermel surface thermal flux from active flame cells.
        active = self.state == self.STATE_ACTIVE
        flame_power = np.where(active, np.clip((self.temp_k - 520.0) / 550.0, 0.0, 1.3), 0.0)

        wind_factor = 0.55 + 1.45 * ((wind_mph / 40.0) ** 1.25)
        flux = np.zeros((self.n, self.n), dtype=np.float32)

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                dist = float(np.hypot(dr, dc))
                ur, uc = dr / dist, dc / dist
                align = max(0.0, ur * wr + uc * wc)

                src_power = np.roll(flame_power, shift=(dr, dc), axis=(0, 1))
                src_elev = np.roll(self.terrain.elevation_m, shift=(dr, dc), axis=(0, 1))
                if dr > 0:
                    src_power[:dr, :] = 0.0
                elif dr < 0:
                    src_power[dr:, :] = 0.0
                if dc > 0:
                    src_power[:, :dc] = 0.0
                elif dc < 0:
                    src_power[:, dc:] = 0.0

                slope_tan = np.clip((self.terrain.elevation_m - src_elev) / (self.terrain.cell_size_m * dist), 0.0, 1.2)
                phi_slope = 1.0 + 2.4 * (slope_tan ** 1.35)
                phi_wind = 0.35 + wind_factor * (align ** 1.3)
                flux += (src_power * phi_wind * phi_slope) / dist

        # Firebreak trenches physically block conductive/surface radiative preheating.
        can_heat = (~self.firebreak_mask) & (self.fuel > 0.05) & (
            (self.state == self.STATE_UNBURNED) | (self.state == self.STATE_PREHEATING)
        )
        heat_gain = np.where(can_heat, flux * (195.0 / (0.6 + 4.0 * self.terrain.moisture)), 0.0)
        self.temp_k = np.where(can_heat, self.temp_k + heat_gain - 14.0, self.temp_k)
        self.temp_k = np.clip(self.temp_k, self.ambient_k, 1180.0)

        # State transitions: Unburned -> Preheating -> ActiveFlame -> Smoldering -> Charred.
        newly_preheat = (self.state == self.STATE_UNBURNED) & (self.temp_k > 345.0)
        self.state[newly_preheat] = self.STATE_PREHEATING

        newly_ignited = (
            ((self.state == self.STATE_UNBURNED) | (self.state == self.STATE_PREHEATING))
            & (self.temp_k >= self.ignition_k)
            & (~self.firebreak_mask)
        )
        self.state[newly_ignited] = self.STATE_ACTIVE
        self.temp_k[newly_ignited] = np.maximum(self.temp_k[newly_ignited], 920.0)
        self.burned_mask |= newly_ignited

        # Active burning consumes fuel and radiates peak temperature.
        still_active = self.state == self.STATE_ACTIVE
        burn_rate = np.where(still_active, 0.34 + 0.002 * wind_mph, 0.0)
        self.fuel = np.maximum(0.0, self.fuel - burn_rate)
        self.hrr_mw = np.where(still_active, burn_rate * 18.5, 0.0)
        self.temp_k = np.where(still_active & (self.fuel > 0.15), np.maximum(self.temp_k, 860.0 + 180.0 * (self.fuel / 2.8)), self.temp_k)

        to_smolder = still_active & (self.fuel <= 0.15)
        self.state[to_smolder] = self.STATE_SMOLDERING

        smoldering = self.state == self.STATE_SMOLDERING
        self.temp_k = np.where(smoldering, self.ambient_k + 0.72 * (self.temp_k - self.ambient_k), self.temp_k)
        to_char = smoldering & (self.temp_k < 390.0)
        self.state[to_char] = self.STATE_CHARRED

        self._advance_3d_particles(wind_mph, wr, wc)

        # Compute coarse 8x8 GOES thermal view + smoke occlusion + surprise proxy.
        prev_goes = self.last_goes_8x8.copy()
        blurred = gaussian_filter(np.clip((self.temp_k - 310.0) / 700.0, 0.0, 1.0), sigma=2.2)
        f = self.n // 8
        self.last_goes_8x8 = blurred.reshape(8, f, 8, f).mean(axis=(1, 3)).astype(np.float32)

        smoke_grid = np.zeros((self.n, self.n), dtype=bool)
        for sp in self.smoke_parcels:
            ri, ci = int(round(sp.r)), int(round(sp.c))
            if 0 <= ri < self.n and 0 <= ci < self.n:
                smoke_grid[ri, ci] = True
        smoke_grid = binary_dilation(smoke_grid, iterations=2)
        self.last_smoke_pct = float(smoke_grid.mean() * 100.0)

        # Surprise spikes sharply upon Santa Ana wind surge (t=45 min) & active spot ignitions.
        innov = float(np.mean(np.abs(self.last_goes_8x8 - prev_goes)) * 22.0)
        wind_shock = 1.15 if 45.0 <= self.step_idx * self.dt_min <= 60.0 else 0.0
        self.last_surprise_st = float(np.clip(0.35 + innov + wind_shock, 0.1, 4.5))

        self.step_idx += 1
        metrics = self.get_metrics(wind_mph)
        self.history.append(metrics)
        return metrics

    def get_metrics(self, wind_mph: Optional[float] = None) -> Dict[str, float]:
        if wind_mph is None:
            wind_mph, _, _ = self.wind_schedule(max(0, self.step_idx - 1))
        cell_area_km2 = (self.terrain.cell_size_m / 1000.0) ** 2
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
        }
