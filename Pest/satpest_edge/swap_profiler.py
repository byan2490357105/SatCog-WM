"""On-board Satellite SWaP (Size, Weight, and Power) & Cognitive Downlink Profiler."""

from __future__ import annotations

from typing import Dict


class SatelliteSWaPProfiler:
    """Tracks Jetson Orin NX 16GB-class on-board compute, power, and downlink compression."""

    def __init__(self, sys2_model_label: str = "qwen2.5-1.5b-int4-sim", sys2_vram_gb: float = 1.45):
        self.sys1_vram_mb = 185.0
        self.sys2_vram_gb = sys2_vram_gb
        self.sys2_model_label = sys2_model_label

        self.total_frames = 0
        self.sys2_wakeups = 0
        self.total_raw_bytes = 0
        self.total_downlink_bytes = 0
        self.sys1_ms_list: list[float] = []
        self.sys2_ms_list: list[float] = []
        self.power_w_list: list[float] = []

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
        self.sys1_ms_list.append(sys1_ms)

        if woke_sys2:
            self.sys2_wakeups += 1
            self.sys2_ms_list.append(sys2_ms)
            self.power_w_list.append(18.5)
        else:
            self.power_w_list.append(6.5)

    def summary(self) -> Dict:
        raw_mb = self.total_raw_bytes / (1024.0 * 1024.0)
        dl_kb = self.total_downlink_bytes / 1024.0
        comp_pct = 100.0 * (1.0 - self.total_downlink_bytes / max(1, self.total_raw_bytes))
        duty = 100.0 * self.sys2_wakeups / max(1, self.total_frames)
        avg_s1 = sum(self.sys1_ms_list) / max(1, len(self.sys1_ms_list))
        avg_p = sum(self.power_w_list) / max(1, len(self.power_w_list))
        return {
            "sys1_vram_mb": self.sys1_vram_mb,
            "sys2_model": self.sys2_model_label,
            "sys2_vram_gb": self.sys2_vram_gb,
            "total_frames": self.total_frames,
            "sys2_wakeups": self.sys2_wakeups,
            "sys2_duty_cycle_pct": round(duty, 1),
            "avg_sys1_ms": round(avg_s1, 2),
            "avg_power_w": round(avg_p, 2),
            "raw_stream_mb": round(raw_mb, 2),
            "tactical_downlink_kb": round(dl_kb, 2),
            "downlink_compression_pct": round(comp_pct, 5),
        }
