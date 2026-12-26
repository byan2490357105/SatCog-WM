"""Southern California WUI wildfire simulator with Santa Ana wind surge & spotting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import binary_dilation


def rasterize_polyline(
    shape: Tuple[int, int],
    points: List[Tuple[int, int]],
    width_cells: int = 1,
) -> np.ndarray:
    """Rasterize a polyline into a boolean firebreak mask with given width."""
    mask = np.zeros(shape, dtype=bool)
    for (r0, c0), (r1, c1) in zip(points[:-1], points[1:]):
        steps = max(abs(r1 - r0), abs(c1 - c0), 1) * 2
        rs = np.round(np.linspace(r0, r1, steps)).astype(int)
        cs = np.round(np.linspace(c0, c1, steps)).astype(int)
        rs = np.clip(rs, 0, shape[0] - 1)
        cs = np.clip(cs, 0, shape[1] - 1)
        mask[rs, cs] = True
    if width_cells > 1:
        # Approximate metric ribbon thickness using 8-connected dilation.
        mask = binary_dilation(mask, iterations=width_cells - 1)
    return mask


@dataclass
class FirebreakAction:
    """Spatial firebreak intervention with width, lead time, and cost."""

    name: str
    points: List[Tuple[int, int]]
    width_cells: int
    issued_step: int
    lead_time_steps: int
    rationale: str = ""
    _mask_cache: Optional[np.ndarray] = field(default=None, repr=False)

    def mask(self, shape: Tuple[int, int]) -> np.ndarray:
        if self._mask_cache is None or self._mask_cache.shape != shape:
            self._mask_cache = rasterize_polyline(shape, self.points, self.width_cells)
        return self._mask_cache

    @property
    def length_km(self) -> float:
        """Approximate Euclidean polyline length at 250 m/cell."""
        total_cells = 0.0
        for (r0, c0), (r1, c1) in zip(self.points[:-1], self.points[1:]):
            total_cells += float(np.hypot(r1 - r0, c1 - c0))
        return total_cells * 0.25

    @property
    def width_m(self) -> int:
        return self.width_cells * 50


@dataclass
class CaliforniaLandscape:
    """64x64 Southern California WUI landscape (250 m/cell -> 16 km x 16 km)."""

    size: int = 64
    cell_size_km: float = 0.25
    elevation: np.ndarray = field(init=False)
    slope_r: np.ndarray = field(init=False)
    slope_c: np.ndarray = field(init=False)
    fuel: np.ndarray = field(init=False)
    existing_road: np.ndarray = field(init=False)
    wui_value: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.size
        rr, cc = np.mgrid[0:n, 0:n]

        # Coastal Santa Monica-style ridges & canyons running NE -> SW.
        ridge1 = np.exp(-((rr - (0.65 * cc - 2)) ** 2) / 38.0)
        ridge2 = 0.7 * np.exp(-((rr - (0.55 * cc + 14)) ** 2) / 45.0)
        canyon = -0.35 * np.exp(-((rr - (0.8 * cc + 4)) ** 2) / 18.0)
        self.elevation = np.clip(0.35 + 0.55 * ridge1 + 0.35 * ridge2 + canyon, 0.05, 1.0)
        self.slope_r, self.slope_c = np.gradient(self.elevation)

        # Chaparral & coastal sage scrub fuel load; lower on coastal urban fringe.
        urban_zone = (rr >= 36) & (cc <= 30)
        self.fuel = np.where(urban_zone, 0.42, 0.88)
        # Dry canyon brush corridor feeds rapid NE->SW spread.
        corridor = np.exp(-((rr - (46 - 0.75 * cc)) ** 2) / 80.0)
        self.fuel = np.clip(self.fuel + 0.14 * corridor, 0.2, 1.0)

        # Existing coastal highway / ridge break in SW quadrant.
        self.existing_road = rasterize_polyline((n, n), [(26, 2), (48, 34)], width_cells=1)
        self.fuel[self.existing_road] = 0.12

        # High-value WUI neighborhoods concentrated in SW coastal foothills (Palisades-like).
        center_r, center_c = 47.0, 14.0
        dist2 = ((rr - center_r) ** 2) / 72.0 + ((cc - center_c) ** 2) / 88.0
        self.wui_value = np.exp(-dist2)
        self.wui_value[self.wui_value < 0.08] = 0.0
        self.wui_value = self.wui_value / (self.wui_value.sum() + 1e-8)


def santa_ana_wind_schedule(step: int) -> Tuple[float, float, float]:
    """Return (wind_mph, unit_dr, unit_dc) for 15-min steps.

    Steps 0..4: moderate 35 mph NE wind (dr=+0.65, dc=-0.76).
    Steps 5+: sudden hurricane-force Santa Ana surge 90 mph driving SW toward WUI.
    """
    if step < 5:
        mph = 35.0
        dr, dc = 0.65, -0.76
    else:
        mph = 88.0 + 4.0 * np.sin(0.6 * step)
        dr, dc = 0.72, -0.69
    norm = float(np.hypot(dr, dc))
    return float(mph), dr / norm, dc / norm


class CaliforniaWildfireEnv:
    """Ground-truth physical fire spread + spotting + lead-time firebreak simulator."""

    def __init__(self, landscape: CaliforniaLandscape, seed: int = 42) -> None:
        self.landscape = landscape
        self.rng = np.random.default_rng(seed)
        self.shape = (landscape.size, landscape.size)
        self.step_idx = 0

        self.burned = np.zeros(self.shape, dtype=bool)
        self.active_fire = np.zeros(self.shape, dtype=bool)
        self.intensity = np.zeros(self.shape, dtype=float)

        # Ignition in NE canyon brush (row 14, col 44) upwind of SW WUI.
        self.burned[13:17, 43:47] = True
        self.active_fire[13:17, 43:47] = True
        self.intensity[13:17, 43:47] = 0.98

        self.actions: List[FirebreakAction] = []
        self.constructed_mask = np.zeros(self.shape, dtype=bool)
        self.breached_mask = np.zeros(self.shape, dtype=bool)
        self.breach_events = 0
        self.history: List[Dict[str, float]] = []

    def add_action(self, action: FirebreakAction) -> None:
        self.actions.append(action)

    def _update_constructed_firebreaks(self) -> None:
        for act in self.actions:
            if self.step_idx >= act.issued_step + act.lead_time_steps:
                m = act.mask(self.shape)
                # Only unburned cells can successfully become active containment lines.
                valid = m & (~self.burned)
                self.constructed_mask |= valid

    def step(self) -> Dict[str, float]:
        self._update_constructed_firebreaks()
        mph, w_r, w_c = santa_ana_wind_schedule(self.step_idx)
        wind_factor = mph / 40.0

        n = self.shape[0]
        new_ignitions = np.zeros(self.shape, dtype=bool)
        new_intensity = np.zeros(self.shape, dtype=float)

        active_coords = np.argwhere(self.active_fire)
        for r, c in active_coords:
            src_int = self.intensity[r, c]
            # 1) Local 8-neighbor surface spread.
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < n and 0 <= nc < n):
                        continue
                    if self.burned[nr, nc]:
                        continue
                    if self.constructed_mask[nr, nc]:
                        # Surface spread is blocked by an active firebreak.
                        continue

                    dist = np.hypot(dr, dc)
                    u_r, u_c = dr / dist, dc / dist
                    align = max(0.0, u_r * w_r + u_c * w_c)
                    slope_boost = max(0.0, (self.landscape.elevation[nr, nc] - self.landscape.elevation[r, c]) * 2.5)
                    p_spread = (
                        0.48
                        * self.landscape.fuel[nr, nc]
                        * src_int
                        * (0.55 + 1.45 * wind_factor * align)
                        * (1.0 + slope_boost)
                    ) / dist
                    if self.rng.random() < min(0.98, p_spread):
                        new_ignitions[nr, nc] = True
                        new_intensity[nr, nc] = max(new_intensity[nr, nc], 0.78 + 0.22 * align)

            # 2) Extreme Santa Ana spotting (embers jumping 3..6 cells downwind).
            if mph >= 65.0 and src_int > 0.50:
                spot_prob = 0.24 * (mph / 85.0) * self.landscape.fuel[r, c]
                if self.rng.random() < spot_prob:
                    jump = self.rng.integers(3, 7)
                    sr = int(np.clip(round(r + jump * w_r + self.rng.normal(0, 0.7)), 0, n - 1))
                    sc = int(np.clip(round(c + jump * w_c + self.rng.normal(0, 0.7)), 0, n - 1))
                    if not self.burned[sr, sc]:
                        # A wide setback firebreak suppresses landing ember ignition,
                        # whereas landing beyond a narrow line causes a breach.
                        if self.constructed_mask[sr, sc]:
                            # Direct hit on reinforced line: attenuated unless very narrow.
                            if self.rng.random() < 0.12:
                                new_ignitions[sr, sc] = True
                                new_intensity[sr, sc] = 0.80
                                self.breached_mask[sr, sc] = True
                                self.breach_events += 1
                        else:
                            new_ignitions[sr, sc] = True
                            new_intensity[sr, sc] = 0.92
                            # Check if ember jumped *over* an active firebreak along path.
                            mid_r = int(round(0.5 * (r + sr)))
                            mid_c = int(round(0.5 * (c + sc)))
                            if self.constructed_mask[mid_r, mid_c]:
                                self.breached_mask[mid_r, mid_c] = True
                                self.breach_events += 1

        # Update fire state: old active cells cool down gradually; newly ignited cells burn hot.
        self.burned |= new_ignitions
        self.active_fire = new_ignitions | (self.active_fire & (self.rng.random(self.shape) < 0.72))
        self.intensity = np.where(new_ignitions, new_intensity, self.intensity * 0.82)
        self.intensity[~self.active_fire] = 0.0

        self.step_idx += 1
        metrics = self.get_metrics(mph)
        self.history.append(metrics)
        return metrics

    def get_metrics(self, wind_mph: Optional[float] = None) -> Dict[str, float]:
        if wind_mph is None:
            wind_mph, _, _ = santa_ana_wind_schedule(max(0, self.step_idx - 1))
        cell_area_km2 = self.landscape.cell_size_km ** 2
        burned_area_km2 = float(self.burned.sum() * cell_area_km2)
        wui_loss = float((self.burned * self.landscape.wui_value).sum())
        protected_wui = float(1.0 - wui_loss)
        total_fb_cells = int(self.constructed_mask.sum())
        held_ratio = (
            float((self.constructed_mask & (~self.breached_mask)).sum() / total_fb_cells)
            if total_fb_cells > 0
            else 1.0
        )
        return {
            "step": float(self.step_idx),
            "wind_mph": float(wind_mph),
            "burned_area_km2": burned_area_km2,
            "wui_loss_pct": wui_loss * 100.0,
            "protected_wui_pct": protected_wui * 100.0,
            "firebreak_held_ratio": held_ratio,
            "breach_events": float(self.breach_events),
        }
