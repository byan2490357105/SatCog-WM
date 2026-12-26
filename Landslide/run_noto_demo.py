"""End-to-end 2024 Noto Peninsula Post-Earthquake Cascade demo for SatSlide-WM Dual-Brain Edge Agent."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from satslide_edge import (
    EdgeGeoCascadeWorldModel,
    GeoInterventionAction,
    GeoSatelliteDegradationOperator,
    LocalEdgeSLMBackend,
    NotoCascadeEnv,
    NotoPeninsulaTerrain,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainGeoSatellite,
    SatelliteSWaPProfiler,
    noto_aftershock_weather_schedule,
)


def run_baseline_no_intervention(terrain: NotoPeninsulaTerrain, n_steps: int, seed: int) -> Dict:
    env = NotoCascadeEnv(terrain, seed=seed)
    history = [env.get_metrics(0.06, 7.0, 0.15)]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_ground_greedy_route249(terrain: NotoPeninsulaTerrain, n_steps: int, seed: int) -> Dict:
    """Delayed ground triage greedily sends crews to shortest Route 249, hitting aftershock collapse & breach."""
    env = NotoCascadeEnv(terrain, seed=seed)
    sensor = GeoSatelliteDegradationOperator(seed=seed + 10)
    history = [env.get_metrics(0.06, 7.0, 0.15)]
    total_raw_bytes = 0

    for t in range(n_steps):
        pga, rain, snow = noto_aftershock_weather_schedule(t)
        obs = sensor.observe(env.slope_fs, env.lake_level_m, pga, snow, step=t)
        total_raw_bytes += obs.raw_frame_bytes

        # Ground processing delay (3 steps = 9h), then greedily clears coastal Route 249 first.
        if t == 3:
            env.dispatch_action(
                GeoInterventionAction(
                    name="Ground_Greedy_Route249",
                    target_task="CLEAR_ROUTE249",
                    issued_step=3,
                    lead_time_steps=2,
                    rationale="Shortest coastal route without InSAR hidden FS_t check.",
                )
            )
        elif t == 8 and not env.spillway_completed and env.current_task is None:
            env.dispatch_action(
                GeoInterventionAction(
                    name="Late_Spillway_Attempt",
                    target_task="EXCAVATE_SPILLWAY",
                    issued_step=8,
                    lead_time_steps=3,
                    rationale="Too late after Route 249 secondary collapse.",
                )
            )
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
    }


def run_satslide_dual_brain(
    terrain: NotoPeninsulaTerrain,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = NotoCascadeEnv(terrain, seed=seed)
    sensor = GeoSatelliteDegradationOperator(seed=seed + 10)
    wm = EdgeGeoCascadeWorldModel(n_particles=16, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainGeoSatellite(wm, llm_backend=backend, surprise_threshold=1.40)
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics(0.06, 7.0, 0.15)]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        pga, rain, snow = noto_aftershock_weather_schedule(t)
        obs = sensor.observe(env.slope_fs, env.lake_level_m, pga, snow, step=t)

        t0 = time.perf_counter()
        edge_out = satellite.process_satellite_frame(obs, env.current_task, env.task_progress_steps)
        sys1_ms = (time.perf_counter() - t0) * 1000.0

        if edge_out["new_dispatch"] is not None and env.current_task is None:
            env.dispatch_action(edge_out["new_dispatch"])
        elif env.current_task is None and satellite.queued_second_action is not None:
            env.dispatch_action(satellite.queued_second_action)
            satellite.queued_second_action = None

        profiler.record_step(
            raw_bytes=edge_out["raw_frame_bytes"],
            downlink_bytes=edge_out["downlink_bytes"],
            sys1_ms=max(1.0, sys1_ms - edge_out["llm_total_ms"] * 0.001),
            woke_sys2=edge_out["woke_system2"],
            sys2_ms=edge_out["llm_total_ms"],
        )
        step_logs.append(
            {
                "step": t,
                "time_hr": t * 3,
                "pga_g": round(pga, 2),
                "snowfall": round(snow, 2),
                "raw_coherence_drop": round(edge_out["raw_coherence_drop"], 3),
                "snow_filtered_decorr": round(edge_out["snow_filtered_decorr"], 3),
                "est_fs_r249": round(edge_out["est_fs_r249"], 2),
                "est_lake_m": round(edge_out["est_lake_m"], 2),
                "surprise_score": round(edge_out["surprise_score"], 3),
                "woke_system2": edge_out["woke_system2"],
                "trigger_reason": edge_out["trigger_reason"],
                "downlink_bytes": edge_out["downlink_bytes"],
            }
        )
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "satellite": satellite,
        "profiler": profiler.summary(),
        "step_logs": step_logs,
        "packets": satellite.packets,
    }


def save_visualization(
    terrain: NotoPeninsulaTerrain,
    no_int: Dict,
    ground: Dict,
    satslide: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Noto Peninsula Terrain, Route 249 Trap vs. Safe Inland Detour, Barrier Lake
    ax = axes[0, 0]
    ax.imshow(terrain.elevation, cmap="terrain", alpha=0.85)
    ax.imshow(np.ma.masked_where(~terrain.barrier_lake_mask, terrain.barrier_lake_mask), cmap="Blues", alpha=0.75)
    ax.imshow(np.ma.masked_where(~terrain.downstream_mask, terrain.downstream_mask), cmap="Oranges", alpha=0.45)
    ax.imshow(np.ma.masked_where(~terrain.route249_mask, terrain.route249_mask), cmap="Reds", alpha=0.90)
    ax.imshow(np.ma.masked_where(~terrain.inland_detour_mask, terrain.inland_detour_mask), cmap="Greens", alpha=0.90)
    ax.set_title("Noto Peninsula Cascade Map\nRed=Route249 (Unstable Cliff) | Green=Safe Inland Detour | Blue=Barrier Lake", fontsize=9.5)
    ax.set_xlabel("West -> East (250m/cell)")
    ax.set_ylabel("North -> South (250m/cell)")

    # Panel 2: Barrier-Lake Water Level vs. 21.5m Catastrophic Breach Threshold
    ax = axes[0, 1]
    t_hrs = [h["time_hr"] for h in no_int["history"]]
    ax.plot(t_hrs, [h["lake_level_m"] for h in no_int["history"]], "--", color="#7f8c8d", label="No Intervention (Breached)")
    ax.plot(t_hrs, [h["lake_level_m"] for h in ground["history"]], "-.", color="#e67e22", label="Ground Greedy Route249 (Breached)")
    ax.plot(t_hrs, [h["lake_level_m"] for h in satslide["history"]], "-", color="#16a085", linewidth=2.4, label="SatSlide-WM (Spillway First)")
    ax.axhline(21.5, color="#c0392b", linestyle=":", linewidth=1.6, label="Catastrophic Breach Threshold (21.5m)")
    ax.set_title("Barrier-Lake Water Level & Breach Prevention", fontsize=10)
    ax.set_xlabel("Hours Post-Mainshock")
    ax.set_ylabel("Lake Level (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 3: Hidden Subsurface Slope Factor of Safety (FS_t)
    ax = axes[1, 0]
    ax.plot(t_hrs, [h["fs_r249"] for h in satslide["history"]], "-", color="#c0392b", linewidth=2.0, label="True Route249 Slope FS_t")
    ax.plot(t_hrs, [h["fs_detour"] for h in satslide["history"]], "-", color="#27ae60", linewidth=2.0, label="True Inland Detour FS_t")
    ax.axhline(1.0, color="#2c3e50", linestyle="--", linewidth=1.3, label="Collapse Critical Threshold (FS=1.0)")
    ax.axvspan(15.0, 18.0, color="#e74c3c", alpha=0.16, label="Mw 6.2 Aftershock (0.34g)")
    ax.set_title("Hidden Slope Stability FS_t & Secondary Collapse Trap", fontsize=10)
    ax.set_xlabel("Hours Post-Mainshock")
    ax.set_ylabel("Factor of Safety (FS_t)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 4: Snow-Filtered Cognitive Surprise & Event-Driven Wakeups
    ax = axes[1, 1]
    logs = satslide["step_logs"]
    t_l = [x["time_hr"] for x in logs]
    surprises = [x["surprise_score"] for x in logs]
    raw_coh = [x["raw_coherence_drop"] * 2.2 for x in logs]
    wakes = [x["time_hr"] for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(t_l, raw_coh, ":", color="#95a5a6", linewidth=1.5, label="Raw SAR Coherence Drop (Snow-Corrupted)")
    ax.plot(t_l, surprises, "-o", color="#2980b9", markersize=4, label="Snow-Filtered Surprise S_t")
    ax.axhline(1.40, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=1.40")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"Snow-Robust Surprise & Downlink Compression\n"
        f"Compression: {satslide['profiler']['downlink_compression_pct']:.4f}% "
        f"({satslide['profiler']['tactical_downlink_kb']:.2f} KB vs {satslide['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Hours Post-Mainshock")
    ax.set_ylabel("Surprise Score S_t / Scaled Decorr")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatSlide-WM Noto Peninsula On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 3-hour steps (default: 16 = 48h)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    terrain = NotoPeninsulaTerrain(size=64)

    no_int = run_baseline_no_intervention(terrain, args.steps, args.seed)
    ground = run_baseline_ground_greedy_route249(terrain, args.steps, args.seed)
    satslide = run_satslide_dual_brain(
        terrain, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = satslide["profiler"]
    print("\n=== SatSlide-WM: 2024 Noto Peninsula Post-Quake On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<32} | {'Protection':>10} | {'Dam Breach':>10} | {'Rescued':>8} | {'Traps':>5} | {'Downlink':>11}")
    print("-" * 92)
    for label, res, dl_str in [
        ("No Intervention", no_int, "0.00 MB"),
        ("Ground Greedy Route249", ground, f"{ground['downlink_mb']:.1f} MB"),
        ("SatSlide-WM Dual-Brain Edge", satslide, f"{p['tactical_downlink_kb']:.2f} KB"),
    ]:
        h = res["history"][-1]
        breach_str = "YES" if h["dam_breached"] > 0.5 else "NO"
        print(
            f"{label:<32} | {h['composite_protection_pct']:>9.1f}% | {breach_str:>10} | "
            f"{h['isolated_rescued_pct']:>7.0f}% | {int(h['crew_trapped_events']):>5} | {dl_str:>11}"
        )
    print("-" * 92)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "noto_onboard_demo.png")
    save_visualization(terrain, no_int, ground, satslide, plot_path)

    report = {
        "scenario": "2024 Noto Peninsula Mw 7.6 Earthquake Cascade (48h)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "ground_greedy_route249": {
                **ground["history"][-1],
                "downlink_mb": round(ground["downlink_mb"], 2),
            },
            "satslide_wm_dual_brain": {**satslide["history"][-1], **p},
        },
        "step_logs": satslide["step_logs"],
        "tactical_downlink_packets": satslide["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
