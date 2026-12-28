"""End-to-end Southern California Santa Ana wildfire demo for SatFire-WM Dual-Brain Edge Agent."""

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

from satfire_edge import (
    CaliforniaLandscape,
    CaliforniaWildfireEnv,
    EdgeLatentWorldModel,
    FirebreakAction,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainSatellite,
    SatelliteDegradationOperator,
    SatelliteSWaPProfiler,
)
from satfire_edge.california_sim import santa_ana_wind_schedule


def run_baseline_no_intervention(landscape: CaliforniaLandscape, n_steps: int, seed: int) -> Dict:
    env = CaliforniaWildfireEnv(landscape, seed=seed)
    history = [env.get_metrics(35.0)]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_ground_latency(
    landscape: CaliforniaLandscape,
    n_steps: int,
    seed: int,
    delay_steps: int = 6,
) -> Dict:
    """Traditional ground-loop: identical World Model & budget, but subject to EO downlink+processing latency."""
    env = CaliforniaWildfireEnv(landscape, seed=seed)
    sensor = SatelliteDegradationOperator(fine_size=landscape.size, seed=seed + 10)
    wm = EdgeLatentWorldModel(landscape, n_particles=16, seed=seed + 20)
    satellite = OnBoardDualBrainSatellite(
        wm,
        llm_backend=LocalEdgeSLMBackend(),
        surprise_threshold=1.35,
        max_total_length_km=18.0,
        max_actions=2,
    )
    history = [env.get_metrics(35.0)]
    total_raw_bytes = 0
    delayed_queue: List[tuple[int, FirebreakAction]] = []

    for t in range(n_steps):
        mph, wr, wc = santa_ana_wind_schedule(t)
        obs = sensor.observe(env.active_fire, env.intensity, (wr, wc), step=t)
        total_raw_bytes += obs.raw_frame_bytes
        satellite.process_satellite_frame(obs)

        for act in satellite.committed_actions:
            if all(a.name != act.name for _, a in delayed_queue) and all(a.name != act.name for a in env.actions):
                delayed_act = FirebreakAction(
                    name=act.name,
                    points=act.points,
                    width_cells=act.width_cells,
                    issued_step=t + delay_steps,
                    lead_time_steps=act.lead_time_steps,
                    rationale=f"Delayed ground-loop dispatch (+{delay_steps * 15} min).",
                )
                delayed_queue.append((t + delay_steps, delayed_act))

        for ready_t, d_act in delayed_queue:
            if t == ready_t and all(a.name != d_act.name for a in env.actions):
                env.add_action(d_act)
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
        "delay_min": delay_steps * 15,
    }


def run_satfire_dual_brain(
    landscape: CaliforniaLandscape,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = CaliforniaWildfireEnv(landscape, seed=seed)
    sensor = SatelliteDegradationOperator(fine_size=landscape.size, seed=seed + 10)
    wm = EdgeLatentWorldModel(landscape, n_particles=16, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainSatellite(
        wm,
        llm_backend=backend,
        surprise_threshold=1.35,
        max_total_length_km=18.0,
        max_actions=2,
    )
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics(35.0)]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        mph, wr, wc = santa_ana_wind_schedule(t)
        obs = sensor.observe(env.active_fire, env.intensity, (wr, wc), step=t)

        t0 = time.perf_counter()
        edge_out = satellite.process_satellite_frame(obs)
        sys1_ms = (time.perf_counter() - t0) * 1000.0

        # Apply any newly committed on-board firebreaks immediately (no 45-min ground loop).
        for act in satellite.committed_actions:
            if all(a.name != act.name for a in env.actions):
                env.add_action(act)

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
                "true_wind_mph": round(mph, 1),
                "est_wind_mph": round(edge_out["est_wind_mph"], 1),
                "surprise_score": round(edge_out["surprise_score"], 3),
                "smoke_occlusion_pct": round(edge_out["smoke_occlusion_pct"], 1),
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
    landscape: CaliforniaLandscape,
    no_int: Dict,
    ground: Dict,
    satfire: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Ground-Latency Heuristic spatial outcome
    ax = axes[0, 0]
    ax.imshow(landscape.wui_value, cmap="YlGnBu", alpha=0.85)
    ax.contour(landscape.elevation, levels=5, colors="gray", linewidths=0.5, alpha=0.5)
    g_env: CaliforniaWildfireEnv = ground["env"]
    ax.imshow(np.ma.masked_where(~g_env.burned, g_env.burned), cmap="autumn", alpha=0.65)
    ax.imshow(np.ma.masked_where(~g_env.constructed_mask, g_env.constructed_mask), cmap="Greens", alpha=0.9)
    ax.set_title(
        f"Ground-Loop Delayed ({ground.get('delay_min', 90)}m Delay)\nProtected WUI: {ground['history'][-1]['protected_wui_pct']:.1f}% | "
        f"Burned: {ground['history'][-1]['burned_area_km2']:.1f} km2",
        fontsize=10,
    )
    ax.set_xlabel("West -> East (250m/cell)")
    ax.set_ylabel("North -> South (250m/cell)")

    # Panel 2: SatFire-WM Dual-Brain spatial outcome
    ax = axes[0, 1]
    ax.imshow(landscape.wui_value, cmap="YlGnBu", alpha=0.85)
    ax.contour(landscape.elevation, levels=5, colors="gray", linewidths=0.5, alpha=0.5)
    s_env: CaliforniaWildfireEnv = satfire["env"]
    ax.imshow(np.ma.masked_where(~s_env.burned, s_env.burned), cmap="autumn", alpha=0.65)
    ax.imshow(np.ma.masked_where(~s_env.constructed_mask, s_env.constructed_mask), cmap="Greens", alpha=0.9)
    ax.set_title(
        f"SatFire-WM On-Board Dual-Brain\nProtected WUI: {satfire['history'][-1]['protected_wui_pct']:.1f}% | "
        f"Burned: {satfire['history'][-1]['burned_area_km2']:.1f} km2",
        fontsize=10,
    )
    ax.set_xlabel("West -> East (250m/cell)")

    # Panel 3: WUI Asset Protection Trajectory
    ax = axes[1, 0]
    steps = [h["step"] * 15 for h in no_int["history"]]
    ax.plot(steps, [h["protected_wui_pct"] for h in no_int["history"]], "--", color="#7f8c8d", label="No Intervention")
    ax.plot(steps, [h["protected_wui_pct"] for h in ground["history"]], "-.", color="#e67e22", label="Ground-Latency Heuristic")
    ax.plot(steps, [h["protected_wui_pct"] for h in satfire["history"]], "-", color="#16a085", linewidth=2.4, label="SatFire-WM (On-Board)")
    ax.axvline(5 * 15, color="#c0392b", linestyle=":", linewidth=1.4, label="Santa Ana 90mph Gust Surge")
    ax.set_title("Southern California WUI Protection Over Time", fontsize=10)
    ax.set_xlabel("Elapsed Time (minutes)")
    ax.set_ylabel("Protected WUI Asset Value (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # Panel 4: Predictive-Coding Surprise & Event-Driven Wakeups
    ax = axes[1, 1]
    logs = satfire["step_logs"]
    t_mins = [x["step"] * 15 for x in logs]
    surprises = [x["surprise_score"] for x in logs]
    wakes = [x["step"] * 15 for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(t_mins, surprises, "-o", color="#2980b9", markersize=4, label="Cognitive Surprise S_t")
    ax.axhline(1.35, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=1.35")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"Predictive-Coding Surprise & Downlink Compression\n"
        f"Compression: {satfire['profiler']['downlink_compression_pct']:.3f}% "
        f"({satfire['profiler']['tactical_downlink_kb']:.2f} KB vs {satfire['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Elapsed Time (minutes)")
    ax.set_ylabel("Surprise Score S_t")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatFire-WM California On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 15-min GOES steps (default: 16 = 4h)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ground-delay-steps", type=int, default=6, help="Ground-loop latency in 15-min steps (default: 6 = 90 min)")
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    landscape = CaliforniaLandscape(size=64)

    no_int = run_baseline_no_intervention(landscape, args.steps, args.seed)
    ground = run_baseline_ground_latency(landscape, args.steps, args.seed, delay_steps=args.ground_delay_steps)
    satfire = run_satfire_dual_brain(
        landscape, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = satfire["profiler"]
    print("\n=== SatFire-WM: 2025 California Santa Ana On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<30} | {'WUI Protected':>13} | {'Burned km2':>10} | {'Downlink':>14}")
    print("-" * 76)
    print(
        f"{'No Intervention':<30} | {no_int['history'][-1]['protected_wui_pct']:>12.1f}% | "
        f"{no_int['history'][-1]['burned_area_km2']:>10.2f} | {'0.00 MB':>14}"
    )
    print(
        f"{'Ground-Latency Heuristic':<30} | {ground['history'][-1]['protected_wui_pct']:>12.1f}% | "
        f"{ground['history'][-1]['burned_area_km2']:>10.2f} | {ground['downlink_mb']:>11.1f} MB"
    )
    print(
        f"{'SatFire-WM Dual-Brain Edge':<30} | {satfire['history'][-1]['protected_wui_pct']:>12.1f}% | "
        f"{satfire['history'][-1]['burned_area_km2']:>10.2f} | {p['tactical_downlink_kb']:>11.2f} KB"
    )
    print("-" * 76)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "california_onboard_demo.png")
    save_visualization(landscape, no_int, ground, satfire, plot_path)

    report = {
        "scenario": "2025 Southern California Santa Ana Wildfire Outbreak (16km x 16km, 4h)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "ground_latency_heuristic": {**ground["history"][-1], "downlink_mb": round(ground["downlink_mb"], 2)},
            "satfire_wm_dual_brain": {**satfire["history"][-1], **p},
        },
        "step_logs": satfire["step_logs"],
        "tactical_downlink_packets": satfire["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
