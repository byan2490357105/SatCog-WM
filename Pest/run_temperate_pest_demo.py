"""End-to-end ~40N Temperate Forest Pest (Hidden Green-Attack & PHENIPS Emergence) Demo for SatPest-WM."""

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

from satpest_edge import (
    EdgePestWorldModel,
    ForestSatelliteDegradationOperator,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainPestSatellite,
    PestInterventionAction,
    SatelliteSWaPProfiler,
    TemperateForestTerrain,
    TemperatePestEnv,
)


def run_baseline_no_intervention(terrain: TemperateForestTerrain, n_steps: int, seed: int) -> Dict:
    env = TemperatePestEnv(terrain, seed=seed)
    history = [env.get_metrics()]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_reactive_rgb(terrain: TemperateForestTerrain, n_steps: int, seed: int) -> Dict:
    """Traditional RGB-only monitoring: waits until visible Red-Attack crosses 18 ha, after adult emergence."""
    env = TemperatePestEnv(terrain, seed=seed)
    sensor = ForestSatelliteDegradationOperator(seed=seed + 10)
    history = [env.get_metrics()]
    total_raw_bytes = 0
    triggered = False

    for t in range(n_steps):
        obs = sensor.observe(env.G, env.R, env.ambient_temp_c, env.wind_u, env.wind_v, step=t)
        total_raw_bytes += obs.raw_frame_bytes
        if not triggered:
            vis_red_cells = int(np.nansum(obs.rgb_red_index > 0.09))
            if vis_red_cells >= 18:
                rgb_score = np.nan_to_num(obs.rgb_red_index, nan=0.0)
                top_idx = np.argsort(rgb_score.ravel())[-220:]
                mask = np.zeros_like(rgb_score, dtype=bool)
                mask.ravel()[top_idx] = True
                env.schedule_action(
                    PestInterventionAction(
                        name=f"Reactive_RGB_RedAttack_step{t}",
                        mode="reactive_red_attack",
                        target_mask=mask,
                        trap_line_col=None,
                        issued_step=t,
                        lead_time_steps=1,
                        rationale="Triggered only after RGB Red-Attack exceeded 18 ha.",
                    )
                )
                triggered = True
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
    }


def run_baseline_blind_clearcut(terrain: TemperateForestTerrain, n_steps: int, seed: int) -> Dict:
    """Indiscriminate wide corridor clear-cut at step 2: blocks spread partially but destroys healthy core."""
    env = TemperatePestEnv(terrain, seed=seed)
    history = [env.get_metrics()]
    env.schedule_action(
        PestInterventionAction(
            name="Blind_Wide_ClearCut",
            mode="blind_wide_clearcut",
            issued_step=2,
            lead_time_steps=1,
            rationale="Blanket clear-cut corridor without surgical Green-Attack localization.",
        )
    )
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_satpest_dual_brain(
    terrain: TemperateForestTerrain,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = TemperatePestEnv(terrain, seed=seed)
    sensor = ForestSatelliteDegradationOperator(seed=seed + 10)
    wm = EdgePestWorldModel(terrain, n_particles=12, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainPestSatellite(wm, llm_backend=backend, surprise_threshold=1.95)
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics()]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        obs = sensor.observe(env.G, env.R, env.ambient_temp_c, env.wind_u, env.wind_v, step=t)

        t0 = time.perf_counter()
        edge_out = satellite.process_satellite_frame(obs)
        sys1_ms = (time.perf_counter() - t0) * 1000.0

        if edge_out["new_action"] is not None:
            env.schedule_action(edge_out["new_action"])

        profiler.record_step(
            raw_bytes=edge_out["raw_frame_bytes"],
            downlink_bytes=edge_out["downlink_bytes"],
            sys1_ms=max(1.0, sys1_ms - edge_out["llm_total_ms"] * 0.001),
            woke_sys2=edge_out["woke_system2"],
            sys2_ms=edge_out["llm_total_ms"],
        )

        m = env.get_metrics()
        step_logs.append(
            {
                "step": t,
                "day": t * 2,
                "true_dd": m["degree_days"],
                "est_dd": round(edge_out["est_DD"], 1),
                "true_green_ha": m["hidden_green_attack_ha"],
                "est_green_ha": round(edge_out["est_green_attack_ha"], 1),
                "true_red_ha": m["visible_red_attack_ha"],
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
    terrain: TemperateForestTerrain,
    no_int: Dict,
    reactive: Dict,
    blind: Dict,
    satpest: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Final Pest Damage Comparison Spatial Map (SatPest-WM vs Core)
    ax = axes[0, 0]
    damage_map = satpest["env"].D_pest + satpest["env"].R + 0.85 * satpest["env"].G
    im = ax.imshow(damage_map, cmap="YlOrRd", vmin=0.0, vmax=0.85)
    ax.contour(terrain.forest_value, levels=[np.quantile(terrain.forest_value, 0.72)], colors="#27ae60", linewidths=1.5)
    if satpest["env"].trap_barrier_col is not None:
        ax.axvline(
            satpest["env"].trap_barrier_col,
            color="#2980b9",
            linestyle="--",
            linewidth=2.2,
            label=f"Pheromone Trap Line (col={satpest['env'].trap_barrier_col})",
        )
    ax.set_title("40N Conifer Belt: Final Pest Footprint Under SatPest-WM\n(Green Contour = Old-Growth Core, Blue = Trap Line)", fontsize=9.5)
    ax.set_xlabel("West (Upwind Outbreak) <-> East (Old-Growth Core)")
    ax.set_ylabel("North <-> South")
    ax.legend(fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pest Severity")

    # Panel 2: Hidden Green-Attack Detection BEFORE RGB Red-Attack & Emergence
    ax = axes[0, 1]
    logs = satpest["step_logs"]
    days = [x["day"] for x in logs]
    ax.plot(days, [x["true_green_ha"] for x in logs], "-", color="#16a085", linewidth=2.2, label="True Hidden Green-Attack (ha)")
    ax.plot(days, [x["est_green_ha"] for x in logs], "--o", color="#2980b9", markersize=4, label="System 1 Red-Edge+LST Est. (ha)")
    ax.plot(days, [x["true_red_ha"] for x in logs], "-.", color="#c0392b", linewidth=2.0, label="RGB Visible Red-Attack (ha)")
    ax.set_title("Pre-Visual Green-Attack Cognition vs. Lagging RGB", fontsize=10)
    ax.set_xlabel("Simulation Day (32-Day Emergence Window)")
    ax.set_ylabel("Affected Area (ha)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 3: Net Forest Protection % vs Pest Damage vs Healthy Felling Cost
    ax = axes[1, 0]
    labels = ["No\nIntervention", "Reactive RGB\n(Red-Attack)", "Blind Wide\nClear-Cut", "SatPest-WM\n(On-Board)"]
    res_list = [no_int, reactive, blind, satpest]
    net_vals = [r["history"][-1]["net_forest_protection_pct"] for r in res_list]
    dmg_vals = [r["history"][-1]["pest_damage_pct"] for r in res_list]
    cut_vals = [r["history"][-1]["felling_cost_pct"] for r in res_list]
    x = np.arange(len(labels))
    ax.bar(x - 0.22, net_vals, width=0.25, color="#16a085", label="Net Protection (%)")
    ax.bar(x + 0.03, dmg_vals, width=0.25, color="#e74c3c", label="Pest Damage (%)")
    ax.bar(x + 0.28, cut_vals, width=0.25, color="#f39c12", label="Healthy Clear-Cut Cost (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_title("Forest Preservation vs. Healthy-Tree Felling Cost", fontsize=10)
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Predictive-Coding Surprise & Event-Driven System 2 Wakeups
    ax = axes[1, 1]
    surprises = [x["surprise_score"] for x in logs]
    wakes = [x["day"] for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(days, surprises, "-o", color="#2980b9", markersize=4, label="Phenology + Green-Attack Surprise S_t")
    ax.axhline(1.95, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=1.95")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"On-Board Surprise & Downlink Compression\n"
        f"Compression: {satpest['profiler']['downlink_compression_pct']:.4f}% "
        f"({satpest['profiler']['tactical_downlink_kb']:.2f} KB vs {satpest['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Simulation Day (32-Day Emergence Window)")
    ax.set_ylabel("Surprise Score S_t")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatPest-WM 40N Temperate Forest Pest On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 2-day steps (default: 16 = 32 days)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    terrain = TemperateForestTerrain(size=64)

    no_int = run_baseline_no_intervention(terrain, args.steps, args.seed)
    reactive = run_baseline_reactive_rgb(terrain, args.steps, args.seed)
    blind = run_baseline_blind_clearcut(terrain, args.steps, args.seed)
    satpest = run_satpest_dual_brain(
        terrain, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = satpest["profiler"]
    print("\n=== SatPest-WM: ~40N Temperate Forest Pest On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<30} | {'Net Prot.':>9} | {'Pest Dmg':>9} | {'Cut Cost':>9} | {'Downlink':>11}")
    print("-" * 80)
    for label, res, dl_str in [
        ("No Intervention", no_int, "0.00 MB"),
        ("Reactive RGB (Red-Attack)", reactive, f"{reactive['downlink_mb']:.1f} MB"),
        ("Blind Wide Clear-Cut", blind, "0.00 MB"),
        ("SatPest-WM Dual-Brain", satpest, f"{p['tactical_downlink_kb']:.2f} KB"),
    ]:
        h = res["history"][-1]
        print(
            f"{label:<30} | {h['net_forest_protection_pct']:>8.1f}% | "
            f"{h['pest_damage_pct']:>8.1f}% | {h['felling_cost_pct']:>8.1f}% | {dl_str:>11}"
        )
    print("-" * 80)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "pest_40n_onboard_demo.png")
    save_visualization(terrain, no_int, reactive, blind, satpest, plot_path)

    report = {
        "scenario": "~40N Temperate Forest Pest (Hidden Green-Attack & PHENIPS Emergence, 32 Days)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "reactive_rgb_red_attack": {**reactive["history"][-1], "downlink_mb": round(reactive["downlink_mb"], 2)},
            "blind_wide_clearcut": blind["history"][-1],
            "satpest_wm_dual_brain": {**satpest["history"][-1], **p},
        },
        "step_logs": satpest["step_logs"],
        "tactical_downlink_packets": satpest["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
