"""Multi-scale satellite observation degradation operator (GOES 2km + smoke + async VIIRS)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class SatelliteObservation:
    """Degraded multi-scale satellite observation arriving at on-board edge compute."""

    step: int
    goes_thermal_coarse: np.ndarray  # 8x8 (~2 km GOES ABI thermal anomaly)
    smoke_mask_coarse: np.ndarray    # 8x8 binary/soft smoke occlusion mask
    smoke_mask_fine: np.ndarray      # 64x64 underlying smoke plume mask
    viirs_fire_375m: Optional[np.ndarray]  # 32x32 asynchronous polar pass
    raw_frame_bytes: int             # Realistic raw multispectral + MWIR/TIR payload size


class SatelliteDegradationOperator:
    """Simulates GOES-16/17 ABI (~2 km) + downwind smoke occlusion + async VIIRS (375 m)."""

    def __init__(self, fine_size: int = 64, coarse_factor: int = 8, seed: int = 123) -> None:
        self.fine_size = fine_size
        self.coarse_factor = coarse_factor
        self.coarse_size = fine_size // coarse_factor
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        active_fire: np.ndarray,
        intensity: np.ndarray,
        wind_vec: Tuple[float, float],
        step: int,
    ) -> SatelliteObservation:
        w_r, w_c = wind_vec
        # 1) Downwind smoke plume physically advected from active fire cells.
        smoke_source = gaussian_filter(intensity.astype(float), sigma=1.4)
        shift_r = int(round(3.5 * w_r))
        shift_c = int(round(3.5 * w_c))
        smoke_advected = np.roll(smoke_source, shift=(shift_r, shift_c), axis=(0, 1))
        # Zero out wrap-around artifacts.
        if shift_r > 0:
            smoke_advected[:shift_r, :] = 0.0
        if shift_c < 0:
            smoke_advected[:, shift_c:] = 0.0
        smoke_fine = gaussian_filter(smoke_advected, sigma=2.8) > 0.055

        # 2) GOES ABI 2 km PSF blur + 8x8 block averaging + thermal noise + smoke attenuation.
        blurred = gaussian_filter(intensity.astype(float), sigma=1.8)
        attenuated = np.where(smoke_fine, blurred * 0.22, blurred)
        c = self.coarse_size
        f = self.coarse_factor
        goes_coarse = attenuated.reshape(c, f, c, f).mean(axis=(1, 3))
        goes_coarse = np.clip(goes_coarse + self.rng.normal(0.0, 0.015, size=(c, c)), 0.0, 1.0)
        smoke_coarse = smoke_fine.reshape(c, f, c, f).mean(axis=(1, 3)) > 0.45

        # 3) Asynchronous VIIRS 375 m pass every 6 steps (90 min).
        viirs = None
        if step % 6 == 0:
            v_factor = 2
            v_size = self.fine_size // v_factor
            viirs_clean = active_fire.astype(float).reshape(v_size, v_factor, v_size, v_factor).mean(axis=(1, 3))
            viirs = np.clip(viirs_clean + self.rng.normal(0.0, 0.02, size=(v_size, v_size)), 0.0, 1.0)

        # Typical cropped regional GOES + multispectral scene (~12 MB raw).
        raw_bytes = 12 * 1024 * 1024 if viirs is None else 18 * 1024 * 1024
        return SatelliteObservation(
            step=step,
            goes_thermal_coarse=goes_coarse,
            smoke_mask_coarse=smoke_coarse,
            smoke_mask_fine=smoke_fine,
            viirs_fire_375m=viirs,
            raw_frame_bytes=raw_bytes,
        )
