"""End-to-end 2024 Valencia DANA Flash-Flood demo for SatFlood-WM Dual-Brain Edge Agent."""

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

from satflood_edge import (
    EdgeHydroWorldModel,
    FloodGateAction,
    HydroSatelliteDegradationOperator,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainFloodSatellite,
    SatelliteSWaPProfiler,
    ValenciaFloodEnv,
    ValenciaWatershed,
    dana_rainfall_schedule,
)


def run_baseline_no_intervention(ws: ValenciaWatershed, n_steps: int, seed: int) -> Dict:
    env = ValenciaFloodEnv(ws, seed=seed)
    history = [env.get_metrics(48.0, 2.0)]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_ground_naive_dispatch(ws: ValenciaWatershed, n_steps: int, seed: int) -> Dict:
    """Delayed ground processing + panic reservoir dump during peak surge (peak-stacking!)."""
    env = ValenciaFloodEnv(ws, seed=seed)
    sensor = HydroSatelliteDegradationOperator(fine_size=ws.size, seed=seed + 10)
    history = [env.get_metrics(48.0, 2.0)]
    total_raw_bytes = 0

    for t in range(n_steps):
        up_r, urb_r = dana_rainfall_schedule(t)
        obs = sensor.observe(env.flood_depth, env.reach_q, up_r, urb_r, env.gauge_alive, step=t)
        total_raw_bytes += obs.raw_frame_bytes

        # Delayed reactive ground command at step 9 (16:30) dumps reservoir into rising tributary!
        if t == 9:
            env.schedule_action(
                FloodGateAction(
                    name="Ground_Delayed_Reservoir_Dump",
                    reservoir_release_ratio=0.95,
                    diversion_north=0.0,
                    diversion_south=0.0,
                    issued_step=9,
                    lead_time_steps=1,
                    rationale="Late ground-dispatched reservoir release causing peak-stacking.",
                )
            )
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
    }


def run_satflood_dual_brain(
    ws: ValenciaWatershed,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = ValenciaFloodEnv(ws, seed=seed)
    sensor = HydroSatelliteDegradationOperator(fine_size=ws.size, seed=seed + 10)
    wm = EdgeHydroWorldModel(ws, n_particles=16, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainFloodSatellite(wm, llm_backend=backend, surprise_threshold=1.35)
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics(48.0, 2.0)]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        up_r, urb_r = dana_rainfall_schedule(t)
        obs = sensor.observe(env.flood_depth, env.reach_q, up_r, urb_r, env.gauge_alive, step=t)

        t0 = time.perf_counter()
        edge_out = satellite.process_satellite_frame(obs)
        sys1_ms = (time.perf_counter() - t0) * 1000.0

        if edge_out["woke_system2"]:
            env.schedule_action(satellite.active_policy)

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
                "time_min": t * 30,
                "true_upland_rain_mmh": round(up_r, 1),
                "true_urban_rain_mmh": round(urb_r, 1),
                "cloud_cover_pct": round(edge_out["cloud_cover_pct"], 1),
                "surprise_score": round(edge_out["surprise_score"], 3),
                "est_q_m3s": round(edge_out["est_q_m3s"], 1),
                "gauge_alive": bool(edge_out["gauge_alive"] > 0.5),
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
    ws: ValenciaWatershed,
    no_int: Dict,
    ground: Dict,
    satflood: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Ground-Latency Naive Dispatch flood depth
    ax = axes[0, 0]
    g_env: ValenciaFloodEnv = ground["env"]
    ax.imshow(ws.urban_value, cmap="Greys", alpha=0.55)
    ax.contour(ws.elevation, levels=6, colors="gray", linewidths=0.5, alpha=0.4)
    im1 = ax.imshow(np.ma.masked_where(g_env.flood_depth < 0.08, g_env.flood_depth), cmap="Blues", vmin=0.0, vmax=2.5, alpha=0.85)
    ax.set_title(
        f"Ground-Latency Naive Dispatch (Peak-Stacking)\nProtected Urban: {ground['history'][-1]['protected_urban_pct']:.1f}% | "
        f"Peak Q: {ground['history'][-1]['peak_discharge_m3s']:.0f} m3/s",
        fontsize=10,
    )
    ax.set_xlabel("West -> East (250m/cell)")
    ax.set_ylabel("North -> South (250m/cell)")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")

    # Panel 2: SatFlood-WM Dual-Brain flood depth + retention basins
    ax = axes[0, 1]
    s_env: ValenciaFloodEnv = satflood["env"]
    ax.imshow(ws.urban_value, cmap="Greys", alpha=0.55)
    ax.contour(ws.elevation, levels=6, colors="gray", linewidths=0.5, alpha=0.4)
    ax.contour(ws.retention_north_mask.astype(float), levels=[0.5], colors="#27ae60", linewidths=1.5)
    ax.contour(ws.retention_south_mask.astype(float), levels=[0.5], colors="#27ae60", linewidths=1.5)
    im2 = ax.imshow(np.ma.masked_where(s_env.flood_depth < 0.08, s_env.flood_depth), cmap="Blues", vmin=0.0, vmax=2.5, alpha=0.85)
    ax.set_title(
        f"SatFlood-WM On-Board Dual-Brain\nProtected Urban: {satflood['history'][-1]['protected_urban_pct']:.1f}% | "
        f"Peak Q: {satflood['history'][-1]['peak_discharge_m3s']:.0f} m3/s",
        fontsize=10,
    )
    ax.set_xlabel("West -> East (250m/cell)")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")

    # Panel 3: Downstream Channel Hydrograph (m3/s vs. 800 m3/s safe capacity)
    ax = axes[1, 0]
    t_hrs = [h["step"] * 0.5 for h in no_int["history"]]
    ax.plot(t_hrs, [h["current_discharge_m3s"] for h in no_int["history"]], "--", color="#7f8c8d", label="No Intervention")
    ax.plot(t_hrs, [h["current_discharge_m3s"] for h in ground["history"]], "-.", color="#e67e22", label="Ground-Latency Naive Dump")
    ax.plot(t_hrs, [h["current_discharge_m3s"] for h in satflood["history"]], "-", color="#16a085", linewidth=2.4, label="SatFlood-WM (On-Board)")
    ax.axhline(800.0, color="#c0392b", linestyle=":", linewidth=1.4, label="Safe Channel Capacity (800 m3/s)")
    ax.axvspan(2.0, 3.0, color="#f1c40f", alpha=0.18, label="Deceptive Lull Window")
    ax.set_title("Barranco del Poyo Downstream Hydrograph (Valencia DANA)", fontsize=10)
    ax.set_xlabel("Elapsed Time (hours from 12:00)")
    ax.set_ylabel("Discharge Q (m3/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Predictive-Coding Surprise & Event-Driven Wakeups
    ax = axes[1, 1]
    logs = satflood["step_logs"]
    t_h = [x["step"] * 0.5 for x in logs]
    surprises = [x["surprise_score"] for x in logs]
    wakes = [x["step"] * 0.5 for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(t_h, surprises, "-o", color="#2980b9", markersize=4, label="Cognitive Surprise S_t")
    ax.axhline(1.35, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=1.35")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"Cloud-Blind Surprise & Downlink Compression\n"
        f"Compression: {satflood['profiler']['downlink_compression_pct']:.4f}% "
        f"({satflood['profiler']['tactical_downlink_kb']:.2f} KB vs {satflood['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Elapsed Time (hours from 12:00)")
    ax.set_ylabel("Surprise Score S_t")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatFlood-WM Valencia DANA On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 30-min steps (default: 16 = 8h)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    ws = ValenciaWatershed(size=64)

    no_int = run_baseline_no_intervention(ws, args.steps, args.seed)
    ground = run_baseline_ground_naive_dispatch(ws, args.steps, args.seed)
    satflood = run_satflood_dual_brain(
        ws, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = satflood["profiler"]
    print("\n=== SatFlood-WM: 2024 Valencia DANA On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<32} | {'Urban Prot.':>11} | {'Peak Q m3/s':>11} | {'Max Depth':>9} | {'Downlink':>12}")
    print("-" * 86)
    print(
        f"{'No Intervention':<32} | {no_int['history'][-1]['protected_urban_pct']:>10.1f}% | "
        f"{no_int['history'][-1]['peak_discharge_m3s']:>11.0f} | "
        f"{no_int['history'][-1]['max_urban_depth_m']:>8.2f}m | {'0.00 MB':>12}"
    )
    print(
        f"{'Ground-Latency Naive Dispatch':<32} | {ground['history'][-1]['protected_urban_pct']:>10.1f}% | "
        f"{ground['history'][-1]['peak_discharge_m3s']:>11.0f} | "
        f"{ground['history'][-1]['max_urban_depth_m']:>8.2f}m | {ground['downlink_mb']:>9.1f} MB"
    )
    print(
        f"{'SatFlood-WM Dual-Brain Edge':<32} | {satflood['history'][-1]['protected_urban_pct']:>10.1f}% | "
        f"{satflood['history'][-1]['peak_discharge_m3s']:>11.0f} | "
        f"{satflood['history'][-1]['max_urban_depth_m']:>8.2f}m | {p['tactical_downlink_kb']:>9.2f} KB"
    )
    print("-" * 86)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "valencia_onboard_demo.png")
    save_visualization(ws, no_int, ground, satflood, plot_path)

    report = {
        "scenario": "2024 Valencia DANA Flash Flood (Barranco del Poyo, 8h)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "ground_latency_naive_dispatch": {
                **ground["history"][-1],
                "downlink_mb": round(ground["downlink_mb"], 2),
            },
            "satflood_wm_dual_brain": {**satflood["history"][-1], **p},
        },
        "step_logs": satflood["step_logs"],
        "tactical_downlink_packets": satflood["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
