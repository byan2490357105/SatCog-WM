"""End-to-end Lake Taihu Cyanobacterial Bloom (Subsurface B_sub Surfacing & Intake Defense) Demo."""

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

from sathab_edge import (
    EdgeHABWorldModel,
    HABInterventionAction,
    LakeSatelliteDegradationOperator,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainHABSatellite,
    SatelliteSWaPProfiler,
    TaihuBloomEnv,
    TaihuLakeBasin,
)


def run_baseline_no_intervention(basin: TaihuLakeBasin, n_steps: int, seed: int) -> Dict:
    env = TaihuBloomEnv(basin, seed=seed)
    history = [env.get_metrics()]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_reactive_fai(basin: TaihuLakeBasin, n_steps: int, seed: int) -> Dict:
    """Traditional optical FAI monitoring: blind to B_sub during wind mixing; acts only after large surface scum forms."""
    env = TaihuBloomEnv(basin, seed=seed)
    sensor = LakeSatelliteDegradationOperator(seed=seed + 10)
    history = [env.get_metrics()]
    total_raw_bytes = 0
    triggered = False

    for t in range(n_steps):
        obs = sensor.observe(
            env.B_surf, basin.water_mask, env.wind_speed_ms, env.wind_u, env.wind_v, env.water_temp_c, step=t
        )
        total_raw_bytes += obs.raw_frame_bytes
        if not triggered:
            vis_fai_km2 = float(np.nansum(obs.fai_surface > 0.22) * 0.04)
            if vis_fai_km2 >= 4.2:
                fai_score = np.nan_to_num(obs.fai_surface, nan=0.0)
                top_idx = np.argsort(fai_score.ravel())[-240:]
                mask = np.zeros_like(fai_score, dtype=bool)
                mask.ravel()[top_idx] = True
                env.schedule_action(
                    HABInterventionAction(
                        name=f"Reactive_FAI_Skimming_step{t}",
                        mode="reactive_fai_skimming",
                        target_mask=mask,
                        diversion_flushing=False,
                        issued_step=t,
                        lead_time_steps=1,
                        rationale="Triggered only after optical FAI exceeded 4.2 km2.",
                    )
                )
                triggered = True
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
    }


def run_baseline_blind_shutdown(basin: TaihuLakeBasin, n_steps: int, seed: int) -> Dict:
    """Blanket lakewide algicide & municipal water shutdown from step 2 -> heavy eco/economic cost."""
    env = TaihuBloomEnv(basin, seed=seed)
    history = [env.get_metrics()]
    env.schedule_action(
        HABInterventionAction(
            name="Blind_Lakewide_Algicide_Shutdown",
            mode="blind_lakewide_shutdown",
            issued_step=2,
            lead_time_steps=1,
            rationale="Blanket algicide and preventive municipal intake shutdown.",
        )
    )
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_sathab_dual_brain(
    basin: TaihuLakeBasin,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = TaihuBloomEnv(basin, seed=seed)
    sensor = LakeSatelliteDegradationOperator(seed=seed + 10)
    wm = EdgeHABWorldModel(basin, n_particles=12, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainHABSatellite(wm, llm_backend=backend, surprise_threshold=2.1)
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics()]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        obs = sensor.observe(
            env.B_surf, basin.water_mask, env.wind_speed_ms, env.wind_u, env.wind_v, env.water_temp_c, step=t
        )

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
                "hour": t * 6,
                "wind_speed_ms": m["wind_speed_ms"],
                "true_sub_km2": m["subsurface_bloom_km2"],
                "est_sub_km2": round(edge_out["est_sub_km2"], 2),
                "true_surf_km2": m["surface_scum_km2"],
                "est_surf_km2": round(edge_out["est_surf_km2"], 2),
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
    basin: TaihuLakeBasin,
    no_int: Dict,
    reactive: Dict,
    blind: Dict,
    sathab: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Final Surface Scum Footprint under SatHAB-WM vs Municipal Intakes
    ax = axes[0, 0]
    scum = np.where(basin.water_mask, sathab["env"].B_surf, np.nan)
    im = ax.imshow(scum, cmap="YlGn", vmin=0.0, vmax=0.8)
    for idx, (ir, ic) in enumerate(basin.intake_coords):
        ax.scatter([ic], [ir], color="#e74c3c", marker="*", s=180, zorder=6, label="Drinking-Water Intake" if idx == 0 else None)
    ax.set_title("Lake Taihu Final Surface Scum Under SatHAB-WM\n(Red Stars = Protected NE Drinking-Water Intakes)", fontsize=9.5)
    ax.set_xlabel("West <-> East")
    ax.set_ylabel("North <-> South")
    ax.legend(fontsize=8, loc="lower left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Surface Scum Biomass")

    # Panel 2: Hidden Subsurface Reservoir vs Optical Surface FAI & Wind Drop
    ax = axes[0, 1]
    logs = sathab["step_logs"]
    hrs = [x["hour"] for x in logs]
    ax.plot(hrs, [x["true_sub_km2"] for x in logs], "-", color="#2980b9", linewidth=2.2, label="True Subsurface B_sub (km2)")
    ax.plot(hrs, [x["est_sub_km2"] for x in logs], "--o", color="#16a085", markersize=4, label="System 1 Est. B_sub (km2)")
    ax.plot(hrs, [x["true_surf_km2"] for x in logs], "-.", color="#d35400", linewidth=2.0, label="Optical Surface FAI (km2)")
    ax.axvline(30, color="#7f8c8d", linestyle=":", linewidth=1.4, label="Wind Drop & Stratification (30h)")
    ax.set_title("Subsurface Microcystis Paradox vs. Optical Surface FAI", fontsize=10)
    ax.set_xlabel("Hours (96h Intake Defense Window)")
    ax.set_ylabel("Bloom Area (km2)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Net Intake Protection % vs Crisis Loss vs Eco/Shutdown Cost
    ax = axes[1, 0]
    labels = ["No\nIntervention", "Reactive FAI\n(Surface Only)", "Blind Lakewide\nShutdown", "SatHAB-WM\n(On-Board)"]
    res_list = [no_int, reactive, blind, sathab]
    net_vals = [r["history"][-1]["net_intake_protection_pct"] for r in res_list]
    loss_vals = [r["history"][-1]["intake_crisis_loss_pct"] for r in res_list]
    eco_vals = [r["history"][-1]["eco_shutdown_cost_pct"] for r in res_list]
    x = np.arange(len(labels))
    ax.bar(x - 0.22, net_vals, width=0.25, color="#16a085", label="Net Intake Protection (%)")
    ax.bar(x + 0.03, loss_vals, width=0.25, color="#e74c3c", label="Intake Crisis Loss (%)")
    ax.bar(x + 0.28, eco_vals, width=0.25, color="#f39c12", label="Eco / Shutdown Cost (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_title("Drinking-Water Intake Defense vs. Shutdown Cost", fontsize=10)
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: Predictive-Coding Surprise & Downlink Compression
    ax = axes[1, 1]
    surprises = [x["surprise_score"] for x in logs]
    wakes = [x["hour"] for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(hrs, surprises, "-o", color="#2980b9", markersize=4, label="Wind-Stratification Surprise S_t")
    ax.axhline(2.1, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=2.10")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"On-Board Surprise & Downlink Compression\n"
        f"Compression: {sathab['profiler']['downlink_compression_pct']:.4f}% "
        f"({sathab['profiler']['tactical_downlink_kb']:.2f} KB vs {sathab['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Hours (96h Intake Defense Window)")
    ax.set_ylabel("Surprise Score S_t")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatHAB-WM Lake Taihu Cyanobacterial Bloom On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 6-hour steps (default: 16 = 96 hours)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    basin = TaihuLakeBasin(size=64)

    no_int = run_baseline_no_intervention(basin, args.steps, args.seed)
    reactive = run_baseline_reactive_fai(basin, args.steps, args.seed)
    blind = run_baseline_blind_shutdown(basin, args.steps, args.seed)
    sathab = run_sathab_dual_brain(
        basin, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = sathab["profiler"]
    print("\n=== SatHAB-WM: Lake Taihu Cyanobacterial Bloom On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<30} | {'Net Prot.':>9} | {'Loss':>9} | {'Eco Cost':>9} | {'Downlink':>11}")
    print("-" * 80)
    for label, res, dl_str in [
        ("No Intervention", no_int, "0.00 MB"),
        ("Reactive FAI (Surface Only)", reactive, f"{reactive['downlink_mb']:.1f} MB"),
        ("Blind Lakewide Shutdown", blind, "0.00 MB"),
        ("SatHAB-WM Dual-Brain", sathab, f"{p['tactical_downlink_kb']:.2f} KB"),
    ]:
        h = res["history"][-1]
        print(
            f"{label:<30} | {h['net_intake_protection_pct']:>8.1f}% | "
            f"{h['intake_crisis_loss_pct']:>8.1f}% | {h['eco_shutdown_cost_pct']:>8.1f}% | {dl_str:>11}"
        )
    print("-" * 80)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "taihu_hab_onboard_demo.png")
    save_visualization(basin, no_int, reactive, blind, sathab, plot_path)

    report = {
        "scenario": "Lake Taihu Cyanobacterial Bloom (Subsurface B_sub Surfacing & Intake Defense, 96h)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "reactive_fai_surface": {**reactive["history"][-1], "downlink_mb": round(reactive["downlink_mb"], 2)},
            "blind_lakewide_shutdown": blind["history"][-1],
            "sathab_wm_dual_brain": {**sathab["history"][-1], **p},
        },
        "step_logs": sathab["step_logs"],
        "tactical_downlink_packets": sathab["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
