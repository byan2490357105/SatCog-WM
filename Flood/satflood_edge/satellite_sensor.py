"""Hydrological satellite degradation operator (cloud-blind optical + speckle SAR + coarse GPM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class FloodSatelliteObservation:
    """Degraded multi-source satellite observation under thick DANA storm clouds."""

    step: int
    gpm_rain_coarse: np.ndarray      # 8x8 (~10 km GPM IMERG coarse rain rate mm/h)
    optical_cloud_cover_pct: float   # 82-96% cloud cover blinding optical sensors
    sar_water_obs: Optional[np.ndarray]  # 32x32 cloud-penetrating SAR water mask (with speckle)
    ground_gauge_m3s: Optional[float]    # None once ground CHJ gauge is destroyed
    raw_frame_bytes: int             # ~16 MB raw SAR/GPM/IR swath


class HydroSatelliteDegradationOperator:
    """Simulates thick DANA cloud cover, SAR speckle/layover, coarse GPM, and gauge outage."""

    def __init__(self, fine_size: int = 64, coarse_factor: int = 8, seed: int = 321) -> None:
        self.fine_size = fine_size
        self.coarse_factor = coarse_factor
        self.coarse_size = fine_size // coarse_factor
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        flood_depth: np.ndarray,
        channel_q: np.ndarray,
        upland_rain: float,
        urban_rain: float,
        gauge_alive: bool,
        step: int,
    ) -> FloodSatelliteObservation:
        c = self.coarse_size
        # 1) Coarse 8x8 GPM precipitation field (upland NW vs. dry SE urban plain).
        rain_fine = np.full((self.fine_size, self.fine_size), urban_rain, dtype=float)
        rr, cc = np.mgrid[0:self.fine_size, 0:self.fine_size]
        rain_fine[(rr + cc) < 42] = upland_rain
        rain_blur = gaussian_filter(rain_fine, sigma=3.5)
        f = self.coarse_factor
        gpm_coarse = rain_blur.reshape(c, f, c, f).mean(axis=(1, 3))
        # Satellite GPM slightly underestimates extreme convective peaks + sensor noise.
        gpm_coarse = np.clip(gpm_coarse * 0.92 + self.rng.normal(0.0, 4.5, size=(c, c)), 0.0, 260.0)

        # 2) Optical satellite is nearly blind (85-96% storm cloud cover).
        cloud_pct = float(np.clip(86.0 + 0.05 * upland_rain + self.rng.normal(0, 2.0), 78.0, 98.0))

        # 3) Cloud-penetrating LEO SAR (every 2 steps = 60 min commercial constellation revisit).
        sar_obs = None
        if step % 2 == 0:
            # Combine channel swelling signal + floodplain depth into 32x32 SAR backscatter proxy.
            water_signal = np.clip(flood_depth / 0.85, 0.0, 1.0)
            # Add midstream channel swelling proxy.
            swollen_ratio = np.clip((channel_q[3] - 300.0) / 1400.0, 0.0, 1.0)
            water_signal[18:44, 18:44] = np.maximum(water_signal[18:44, 18:44], swollen_ratio * 0.55)
            sar_32 = water_signal.reshape(32, 2, 32, 2).mean(axis=(1, 3))
            # Multiplicative speckle + urban layover false alarms.
            speckle = self.rng.gamma(shape=6.0, scale=1.0 / 6.0, size=(32, 32))
            sar_obs = np.clip(sar_32 * speckle + self.rng.normal(0.0, 0.03, size=(32, 32)), 0.0, 1.0)

        gauge_val = float(channel_q[4] * self.rng.normal(1.0, 0.03)) if gauge_alive else None
        raw_bytes = 18 * 1024 * 1024 if sar_obs is not None else 10 * 1024 * 1024
        return FloodSatelliteObservation(
            step=step,
            gpm_rain_coarse=gpm_coarse,
            optical_cloud_cover_pct=cloud_pct,
            sar_water_obs=sar_obs,
            ground_gauge_m3s=gauge_val,
            raw_frame_bytes=raw_bytes,
        )
