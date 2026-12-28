"""Satellite Edge SWaP (Size, Weight, Power) & Cognitive Downlink Compression Profiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SatelliteSWaPProfiler:
    """Tracks on-board compute, Jetson Orin NX power budget, and downlink compression."""

    sys1_params_m: float = 1.17
    sys1_vram_mb: float = 1.25
    sys1_idle_power_w: float = 8.5
    sys2_model_label: str = "1.5B-INT4"
    sys2_vram_gb: float = 1.85
    sys2_active_power_w: float = 24.0

    total_raw_bytes: int = 0
    total_downlink_bytes: int = 0
    total_frames: int = 0
    sys2_wakeups: int = 0
    sys1_latencies_ms: List[float] = field(default_factory=list)
    sys2_latencies_ms: List[float] = field(default_factory=list)

    def record_step(
        self,
        raw_bytes: int,
        downlink_bytes: int,
        sys1_ms: float,
        woke_sys2: bool,
        sys2_ms: float = 0.0,
    ) -> None:
        self.total_frames += 1
        self.total_raw_bytes += raw_bytes
        self.total_downlink_bytes += downlink_bytes
        self.sys1_latencies_ms.append(sys1_ms)
        if woke_sys2:
            self.sys2_wakeups += 1
            self.sys2_latencies_ms.append(sys2_ms)

    def summary(self) -> Dict[str, float]:
        duty_cycle = (self.sys2_wakeups / max(1, self.total_frames)) * 100.0
        raw_mb = self.total_raw_bytes / (1024.0 * 1024.0)
        downlink_kb = self.total_downlink_bytes / 1024.0
        compression_pct = (
            (1.0 - self.total_downlink_bytes / max(1, self.total_raw_bytes)) * 100.0
        )
        # Weighted average power draw over 15-min orbital duty cycle.
        frac_active = min(1.0, (self.sys2_wakeups * 4.0) / max(1.0, self.total_frames * 900.0))
        avg_power_w = self.sys1_idle_power_w + frac_active * (self.sys2_active_power_w - self.sys1_idle_power_w)
        avg_sys1_ms = sum(self.sys1_latencies_ms) / max(1, len(self.sys1_latencies_ms))
        avg_sys2_ms = sum(self.sys2_latencies_ms) / max(1, len(self.sys2_latencies_ms))
        return {
            "sys1_params_m": self.sys1_params_m,
            "sys1_vram_mb": self.sys1_vram_mb,
            "sys2_vram_gb": self.sys2_vram_gb,
            "sys2_wakeups": float(self.sys2_wakeups),
            "sys2_duty_cycle_pct": duty_cycle,
            "raw_stream_mb": raw_mb,
            "tactical_downlink_kb": downlink_kb,
            "downlink_compression_pct": compression_pct,
            "avg_power_w": avg_power_w,
            "avg_sys1_ms": avg_sys1_ms,
            "avg_sys2_ms": avg_sys2_ms,
        }
