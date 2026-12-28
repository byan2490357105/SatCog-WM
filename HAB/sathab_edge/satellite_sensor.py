"""Satellite sensor degradation operator for Lake Taihu HAB monitoring.

Models:
1. Optical FAI (MODIS/Sentinel-3/Landsat): ONLY sees surface scum B_surf (blind to subsurface B_sub!) and is cloud-masked.
2. Cloud-penetrating SAR Wind Speed & Direction: captures wind-mixing -> calm-stratification phase shift.
3. Thermal Water Skin Temperature (WST): captures daytime surface warming & stratification potential.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class HABSatelliteObservation:
    step: int
    fai_surface: np.ndarray        # (64, 64), NaN where clouded; BLIND to B_sub!
    wst_c: np.ndarray              # (64, 64), NaN under thick cloud core
    optical_cloud_mask: np.ndarray
    sar_wind_speed_ms: float
    sar_wind_u: float
    sar_wind_v: float
    cloud_fraction: float
    raw_frame_bytes: int = 18 * 1024 * 1024  # 18 MB raw multi-band lake swath


class LakeSatelliteDegradationOperator:
    """Simulates surface-only optical FAI + cloud-penetrating SAR wind over Lake Taihu."""

    def __init__(self, seed: int = 101):
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        B_surf: np.ndarray,
        water_mask: np.ndarray,
        wind_speed_ms: float,
        wind_u: float,
        wind_v: float,
        water_temp_c: float,
        step: int,
    ) -> HABSatelliteObservation:
        h, w = B_surf.shape
        raw_noise = self.rng.normal(0.0, 1.0, size=(h, w))
        cloud_field = gaussian_filter(raw_noise, sigma=5.0)
        optical_cloud_mask = cloud_field > np.quantile(cloud_field, 0.72 if step % 2 == 0 else 0.65)
        thick_cloud = cloud_field > np.quantile(cloud_field, 0.88)

        # Optical FAI sees ONLY surface scum B_surf (subsurface B_sub is invisible!)
        fai_clean = np.where(water_mask, np.clip(B_surf + self.rng.normal(0.0, 0.02, size=(h, w)), 0.0, 1.5), 0.0)
        fai_surface = np.where(optical_cloud_mask, np.nan, fai_clean)

        wst_clean = water_temp_c + 0.6 * B_surf + self.rng.normal(0.0, 0.2, size=(h, w))
        wst_c = np.where(thick_cloud | (~water_mask), np.nan, wst_clean)

        return HABSatelliteObservation(
            step=step,
            fai_surface=fai_surface,
            wst_c=wst_c,
            optical_cloud_mask=optical_cloud_mask,
            sar_wind_speed_ms=float(max(0.5, wind_speed_ms + self.rng.normal(0.0, 0.25))),
            sar_wind_u=float(wind_u + self.rng.normal(0.0, 0.2)),
            sar_wind_v=float(wind_v + self.rng.normal(0.0, 0.2)),
            cloud_fraction=float(np.mean(optical_cloud_mask[water_mask])),
        )
