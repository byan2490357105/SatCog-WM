"""Satellite sensor degradation operator for ~40N temperate forest pest monitoring.

Models:
1. Optical RGB: completely blind to hidden Green-Attack (G_t), only observes Red-Attack (R_t) under cloud gaps.
2. Sentinel-2 Red-Edge (NDRE/RE3) + SWIR moisture stress: observes pre-visual G_t + R_t under cloud gaps.
3. Thermal Infrared LST canopy warming: observes transpiration-block warming (+3.2 G_t + 1.8 R_t) with partial thin-cloud penetration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class PestSatelliteObservation:
    step: int
    rgb_red_index: np.ndarray        # (64, 64), NaN where clouded; blind to G_t!
    ndre_stress: np.ndarray          # (64, 64), NaN where clouded; sees G_t & R_t
    lst_anomaly_c: np.ndarray        # (64, 64), NaN only under thick cloud core
    optical_cloud_mask: np.ndarray   # bool (64, 64), True = occluded
    lst_cloud_mask: np.ndarray       # bool (64, 64), True = thick-cloud occluded
    ambient_temp_c: float
    est_wind_u: float
    est_wind_v: float
    cloud_fraction: float
    raw_frame_bytes: int = 20 * 1024 * 1024  # 20 MB raw multispectral + thermal swath


class ForestSatelliteDegradationOperator:
    """Simulates multi-spectral & thermal swath degradation under 40N monsoon/maritime clouds."""

    def __init__(self, seed: int = 101):
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        G_map: np.ndarray,
        R_map: np.ndarray,
        ambient_temp_c: float,
        wind_u: float,
        wind_v: float,
        step: int,
    ) -> PestSatelliteObservation:
        h, w = G_map.shape

        # Monsoon / maritime cloud field (~28%-42% optical occlusion)
        raw_noise = self.rng.normal(0.0, 1.0, size=(h, w))
        cloud_field = gaussian_filter(raw_noise, sigma=5.5)
        thresh = np.quantile(cloud_field, 0.66 if step % 2 == 0 else 0.60)
        optical_cloud_mask = cloud_field > thresh
        # Thermal LST penetrates thin cloud edges (only thickest ~14% cloud core blocks LST)
        lst_cloud_mask = cloud_field > np.quantile(cloud_field, 0.86)

        # 1. Optical RGB Red-Attack index: strictly blind to Green-Attack!
        rgb_clean = np.clip(R_map + self.rng.normal(0.0, 0.018, size=(h, w)), 0.0, 1.0)
        rgb_red_index = np.where(optical_cloud_mask, np.nan, rgb_clean)

        # 2. Sentinel-2 Red-Edge (NDRE/RE3) + SWIR: captures pre-visual Green-Attack + Red-Attack
        ndre_clean = np.clip(0.88 * G_map + 1.0 * R_map + self.rng.normal(0.0, 0.025, size=(h, w)), 0.0, 1.2)
        ndre_stress = np.where(optical_cloud_mask, np.nan, ndre_clean)

        # 3. Thermal LST canopy warming anomaly (deg C): stomatal closure heats canopy early
        lst_clean = 3.4 * G_map + 1.9 * R_map + self.rng.normal(0.0, 0.16, size=(h, w))
        lst_anomaly_c = np.where(lst_cloud_mask, np.nan, lst_clean)

        return PestSatelliteObservation(
            step=step,
            rgb_red_index=rgb_red_index,
            ndre_stress=ndre_stress,
            lst_anomaly_c=lst_anomaly_c,
            optical_cloud_mask=optical_cloud_mask,
            lst_cloud_mask=lst_cloud_mask,
            ambient_temp_c=float(ambient_temp_c + self.rng.normal(0.0, 0.3)),
            est_wind_u=float(wind_u + self.rng.normal(0.0, 0.2)),
            est_wind_v=float(wind_v + self.rng.normal(0.0, 0.15)),
            cloud_fraction=float(np.mean(optical_cloud_mask)),
        )
