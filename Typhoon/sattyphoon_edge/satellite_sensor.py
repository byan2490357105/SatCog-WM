"""Typhoon satellite degradation operator (Himawari-9 IR Tb + rain-saturated scatterometer + SAR core)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class TyphoonSatelliteObservation:
    """Multi-source satellite telemetry arriving at edge compute every 2 hours."""

    step: int
    himawari_eyewall_tb_k: float          # IR eyewall brightness temp (cools sharply during RI)
    himawari_eye_rc: Tuple[float, float]  # Noisy IR eye center (row, col)
    scatterometer_vmax_kt: float          # Rain-attenuated scatterometer (saturates ~76-82 kt!)
    sar_core_vmax_kt: Optional[float]     # Unsaturated cross-pol SAR core wind every 3 steps
    raw_frame_bytes: int                  # ~20 MB raw Himawari + scatterometer/SAR swath


class TyphoonSatelliteDegradationOperator:
    """Simulates Himawari-9 IR noise, scatterometer high-wind saturation, and periodic SAR core passes."""

    def __init__(self, seed: int = 555) -> None:
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        eye_r: float,
        eye_c: float,
        vmax_kt: float,
        step: int,
    ) -> TyphoonSatelliteObservation:
        # Dvorak physical relation: stronger eyewall convection -> colder IR brightness temperature Tb.
        true_tb_k = 232.0 - 0.30 * vmax_kt
        noisy_tb_k = float(np.clip(true_tb_k + self.rng.normal(0.0, 1.4), 178.0, 235.0))

        eye_obs = (
            float(eye_r + self.rng.normal(0.0, 0.45)),
            float(eye_c + self.rng.normal(0.0, 0.45)),
        )

        # Scatterometer saturates under heavy rain & extreme winds above ~78 kt.
        scat_raw = 78.0 * np.tanh(vmax_kt / 72.0) + float(self.rng.normal(0.0, 2.2))
        scat_kt = float(np.clip(scat_raw, 25.0, 82.0))

        # Cross-polarized LEO SAR core wind pass every 3 steps (unsaturated!).
        sar_kt = None
        if step % 3 == 0:
            sar_kt = float(np.clip(vmax_kt + self.rng.normal(0.0, 3.5), 30.0, 170.0))

        raw_bytes = 24 * 1024 * 1024 if sar_kt is not None else 18 * 1024 * 1024
        return TyphoonSatelliteObservation(
            step=step,
            himawari_eyewall_tb_k=noisy_tb_k,
            himawari_eye_rc=eye_obs,
            scatterometer_vmax_kt=scat_kt,
            sar_core_vmax_kt=sar_kt,
            raw_frame_bytes=raw_bytes,
        )
