"""Geotechnical satellite degradation operator (InSAR creep noise + winter snow SAR decorrelation)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class GeoSatelliteObservation:
    """Degraded ALOS-2/L-band SAR & InSAR observation arriving at satellite edge compute."""

    step: int
    insar_creep_mm_hr: np.ndarray     # Noisy surface creep velocity for 4 monitored slopes
    raw_sar_coherence_drop: float     # Raw coherence loss (corrupted by winter snowfall!)
    pol_snow_filter_score: float      # Polarimetric discriminator (high => snow-induced decorrelation)
    sar_lake_area_km2: float          # Noisy SAR barrier-lake area estimate
    seismic_pga_g: float              # Real-time seismic trigger telemetry
    raw_frame_bytes: int              # ~22 MB raw SLC SAR + InSAR interferogram swath


class GeoSatelliteDegradationOperator:
    """Simulates InSAR phase noise, snow-induced false coherence drops, and SAR lake area noise."""

    def __init__(self, seed: int = 777) -> None:
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        slope_fs: np.ndarray,
        lake_level_m: float,
        pga_g: float,
        snowfall: float,
        step: int,
    ) -> GeoSatelliteObservation:
        # Saito's creep law proxy: surface creep accelerates nonlinearly as FS approaches 1.0.
        true_creep = 1.8 * np.exp(2.6 * np.clip(1.65 - slope_fs, 0.0, 1.1))
        noisy_creep = np.clip(true_creep + self.rng.normal(0.0, 0.9, size=4), 0.1, 80.0)

        # True tectonic/landslide decorrelation vs. winter snowfall false decorrelation.
        geo_decorr = float(np.clip(0.8 * pga_g + 0.04 * (true_creep.max() / 10.0), 0.0, 0.85))
        snow_decorr = float(np.clip(0.75 * snowfall, 0.0, 0.80))
        raw_coherence_drop = float(np.clip(max(geo_decorr, snow_decorr) + self.rng.normal(0.0, 0.04), 0.0, 0.98))

        # Polarimetric coherence discriminator (Ogushi & Matsuoka, ISRS 2026) separates snow from ground shift.
        pol_snow_score = float(np.clip(snowfall * 0.92 - pga_g * 0.8 + self.rng.normal(0.0, 0.05), 0.0, 1.0))

        # Barrier lake area grows nonlinearly with water depth.
        true_area_km2 = 0.35 * ((lake_level_m - 8.0) ** 1.35)
        noisy_area_km2 = float(max(0.1, true_area_km2 + self.rng.normal(0.0, 0.25)))

        return GeoSatelliteObservation(
            step=step,
            insar_creep_mm_hr=noisy_creep,
            raw_sar_coherence_drop=raw_coherence_drop,
            pol_snow_filter_score=pol_snow_score,
            sar_lake_area_km2=noisy_area_km2,
            seismic_pga_g=pga_g,
            raw_frame_bytes=22 * 1024 * 1024,
        )
