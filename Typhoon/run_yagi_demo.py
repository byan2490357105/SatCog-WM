"""End-to-end 2024 Super Typhoon Yagi Nearshore RI & Coastal Defense demo for SatTyphoon-WM."""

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

from sattyphoon_edge import (
    CoastalCorridor,
    CoastalDefenseAction,
    EdgeTyphoonWorldModel,
    LocalEdgeSLMBackend,
    OllamaEdgeLLMBackend,
    OnBoardDualBrainTyphoonSatellite,
    SatelliteSWaPProfiler,
    TyphoonSatelliteDegradationOperator,
    YagiTyphoonEnv,
    holland_asymmetric_wind_and_surge,
)


def run_baseline_no_intervention(corridor: CoastalCorridor, n_steps: int, seed: int) -> Dict:
    env = YagiTyphoonEnv(corridor, seed=seed)
    history = [env.get_metrics()]
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_baseline_stale_nwp(corridor: CoastalCorridor, n_steps: int, seed: int) -> Dict:
    """Ground NWP relies on 6-12h stale track aimed at Sector_S, missing RI & northward wobble."""
    env = YagiTyphoonEnv(corridor, seed=seed)
    sensor = TyphoonSatelliteDegradationOperator(seed=seed + 10)
    history = [env.get_metrics()]
    total_raw_bytes = 0

    for t in range(n_steps):
        obs = sensor.observe(env.eye_r, env.eye_c, env.vmax_kt, step=t)
        total_raw_bytes += obs.raw_frame_bytes
        if t == 2:
            env.schedule_action(
                CoastalDefenseAction(
                    name="Ground_StaleNWP_LockSouth",
                    sector_levels=(0, 0, 2),
                    issued_step=2,
                    lead_time_steps=2,
                    rationale="Stale NWP forecast aimed at Sector_S only.",
                )
            )
        history.append(env.step())

    return {
        "env": env,
        "history": history,
        "downlink_mb": total_raw_bytes / (1024.0 * 1024.0),
    }


def run_baseline_blind_full_lockdown(corridor: CoastalCorridor, n_steps: int, seed: int) -> Dict:
    """Shuts down all 3 coastal sectors from step 0 -> avoids infra loss but incurs heavy economic cost."""
    env = YagiTyphoonEnv(corridor, seed=seed)
    history = [env.get_metrics()]
    env.schedule_action(
        CoastalDefenseAction(
            name="Blind_Full_Coast_Lockdown",
            sector_levels=(2, 2, 2),
            issued_step=0,
            lead_time_steps=2,
            rationale="Blanket shutdown of N, C, S ports and grids.",
        )
    )
    for _ in range(n_steps):
        history.append(env.step())
    return {"env": env, "history": history}


def run_sattyphoon_dual_brain(
    corridor: CoastalCorridor,
    n_steps: int,
    seed: int,
    use_ollama: bool = False,
    ollama_model: str = "qwen2.5:1.5b",
) -> Dict:
    env = YagiTyphoonEnv(corridor, seed=seed)
    sensor = TyphoonSatelliteDegradationOperator(seed=seed + 10)
    wm = EdgeTyphoonWorldModel(corridor, n_particles=16, seed=seed + 20)
    backend = OllamaEdgeLLMBackend(model_name=ollama_model) if use_ollama else LocalEdgeSLMBackend()
    satellite = OnBoardDualBrainTyphoonSatellite(wm, llm_backend=backend, surprise_threshold=1.95)
    profiler = SatelliteSWaPProfiler(sys2_model_label=backend.model_name, sys2_vram_gb=backend.vram_gb)

    history = [env.get_metrics()]
    step_logs: List[Dict] = []

    for t in range(n_steps):
        obs = sensor.observe(env.eye_r, env.eye_c, env.vmax_kt, step=t)

        t0 = time.perf_counter()
        edge_out = satellite.process_satellite_frame(obs, env.active_levels)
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
        step_logs.append(
            {
                "step": t,
                "time_hr": t * 2,
                "true_vmax_kt": round(env.vmax_kt, 1),
                "scat_vmax_kt": round(edge_out["scat_vmax_kt"], 1),
                "est_vmax_kt": round(edge_out["est_vmax_kt"], 1),
                "tb_k": round(edge_out["tb_k"], 1),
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
    corridor: CoastalCorridor,
    no_int: Dict,
    stale: Dict,
    blind: Dict,
    sattyphoon: Dict,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Asymmetric Holland Wind Field at peak RI + Wobbling Track vs. Coastal Sectors
    ax = axes[0, 0]
    rr, cc = np.mgrid[0 : corridor.size, 0 : corridor.size]
    # Snapshot near landfall (step 11)
    tr_r, tr_c, tr_v, tr_p = sattyphoon["env"].track_history[11]
    wind_kt, _ = holland_asymmetric_wind_and_surge(tr_r, tr_c, tr_v, tr_p, -1.65, -2.45, rr, cc)
    im = ax.imshow(wind_kt, cmap="YlOrRd", vmin=20, vmax=155, alpha=0.88)
    ax.axvline(corridor.coast_col, color="#2c3e50", linewidth=2.0, label="Coastline")
    for idx, (r0, r1) in enumerate(corridor.sector_rows):
        ax.text(3.5, 0.5 * (r0 + r1), ["Sector N\n(Quang Ninh)", "Sector C\n(Hai Phong)", "Sector S\n(Red River)"][idx], fontsize=8, fontweight="bold", color="#1a252f")
    pts = sattyphoon["env"].track_history
    ax.plot([p[1] for p in pts], [p[0] for p in pts], "-o", color="#2980b9", markersize=3, linewidth=2.0, label="Actual Yagi Wobble Track")
    ax.plot([52, 16], [42, 44], "--", color="#7f8c8d", linewidth=1.6, label="Stale NWP Track (South)")
    ax.set_title("Super Typhoon Yagi Asymmetric Wind & Track Wobble\n(Dangerous Right-Front Semicircle Hits Sectors N & C)", fontsize=9.5)
    ax.set_xlabel("West (Land) <-> East (South China Sea)")
    ax.set_ylabel("North <-> South")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Wind (kt)")

    # Panel 2: Nearshore Rapid Intensification vs. Scatterometer Saturation
    ax = axes[0, 1]
    logs = sattyphoon["step_logs"]
    t_hrs = [x["time_hr"] for x in logs]
    ax.plot(t_hrs, [x["true_vmax_kt"] for x in logs], "-", color="#c0392b", linewidth=2.4, label="True Yagi Vmax (kt)")
    ax.plot(t_hrs, [x["est_vmax_kt"] for x in logs], "--o", color="#16a085", markersize=4, label="System 1 IR+SAR Latent Vmax")
    ax.plot(t_hrs, [x["scat_vmax_kt"] for x in logs], "-.", color="#7f8c8d", linewidth=1.8, label="Rain-Saturated Scatterometer (~78kt cap)")
    ax.set_title("Bypassing Scatterometer Saturation During Nearshore RI", fontsize=10)
    ax.set_xlabel("Hours (32h Approach & Landfall)")
    ax.set_ylabel("Max Sustained Wind (kt)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 3: Net Coastal Protection % Across Strategies
    ax = axes[1, 0]
    labels = ["No\nIntervention", "Stale NWP\n(South Only)", "Blind Full\nLockdown", "SatTyphoon-WM\n(On-Board)"]
    res_list = [no_int, stale, blind, sattyphoon]
    net_vals = [r["history"][-1]["net_coastal_protection_pct"] for r in res_list]
    dmg_vals = [r["history"][-1]["infra_damage_pct"] for r in res_list]
    lock_vals = [r["history"][-1]["lockdown_econ_loss_pct"] for r in res_list]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, net_vals, width=0.25, color="#16a085", label="Net Protection (%)")
    ax.bar(x + 0.05, dmg_vals, width=0.25, color="#e74c3c", label="Infra Damage (%)")
    ax.bar(x + 0.30, lock_vals, width=0.25, color="#f39c12", label="Lockdown Econ Cost (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_title("Sectorized Infrastructure Defense vs. Economic Cost", fontsize=10)
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 4: Predictive-Coding Surprise & Event-Driven Wakeups
    ax = axes[1, 1]
    surprises = [x["surprise_score"] for x in logs]
    wakes = [x["time_hr"] for x in logs if x["woke_system2"]]
    wake_vals = [x["surprise_score"] for x in logs if x["woke_system2"]]
    ax.plot(t_hrs, surprises, "-o", color="#2980b9", markersize=4, label="RI & Wobble Surprise S_t")
    ax.axhline(1.95, color="#c0392b", linestyle="--", linewidth=1.2, label="Wake Threshold delta=1.95")
    ax.scatter(wakes, wake_vals, color="#e74c3c", s=90, zorder=5, label="System 2 Edge LLM Wake-up")
    ax.set_title(
        f"On-Board Surprise & Downlink Compression\n"
        f"Compression: {sattyphoon['profiler']['downlink_compression_pct']:.4f}% "
        f"({sattyphoon['profiler']['tactical_downlink_kb']:.2f} KB vs {sattyphoon['profiler']['raw_stream_mb']:.0f} MB)",
        fontsize=10,
    )
    ax.set_xlabel("Hours (32h Approach & Landfall)")
    ax.set_ylabel("Surprise Score S_t")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SatTyphoon-WM Super Typhoon Yagi On-Board Dual-Brain Demo")
    parser.add_argument("--steps", type=int, default=16, help="Number of 2-hour steps (default: 16 = 32h)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-ollama", action="store_true", help="Use live local Ollama Edge LLM if running")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:1.5b")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    corridor = CoastalCorridor(size=64)

    no_int = run_baseline_no_intervention(corridor, args.steps, args.seed)
    stale = run_baseline_stale_nwp(corridor, args.steps, args.seed)
    blind = run_baseline_blind_full_lockdown(corridor, args.steps, args.seed)
    sattyphoon = run_sattyphoon_dual_brain(
        corridor, args.steps, args.seed, use_ollama=args.use_ollama, ollama_model=args.ollama_model
    )

    p = sattyphoon["profiler"]
    print("\n=== SatTyphoon-WM: 2024 Super Typhoon Yagi On-Board Dual-Brain Demo ===")
    print(f"{'Strategy':<30} | {'Net Prot.':>9} | {'Infra Dmg':>9} | {'Econ Cost':>9} | {'Max Surge':>9} | {'Downlink':>11}")
    print("-" * 92)
    for label, res, dl_str in [
        ("No Intervention", no_int, "0.00 MB"),
        ("Ground Stale NWP (South)", stale, f"{stale['downlink_mb']:.1f} MB"),
        ("Blind Full-Coast Lockdown", blind, "0.00 MB"),
        ("SatTyphoon-WM Dual-Brain", sattyphoon, f"{p['tactical_downlink_kb']:.2f} KB"),
    ]:
        h = res["history"][-1]
        print(
            f"{label:<30} | {h['net_coastal_protection_pct']:>8.1f}% | "
            f"{h['infra_damage_pct']:>8.1f}% | {h['lockdown_econ_loss_pct']:>8.1f}% | "
            f"{h['max_surge_m']:>8.2f}m | {dl_str:>11}"
        )
    print("-" * 92)
    print(
        f"SWaP Summary (Jetson Orin NX 16GB): Sys1={p['sys1_vram_mb']:.0f}MB ({p['avg_sys1_ms']:.1f}ms/frame) | "
        f"Sys2={p['sys2_vram_gb']:.2f}GB (Wake Duty Cycle={p['sys2_duty_cycle_pct']:.1f}%, {int(p['sys2_wakeups'])}/{args.steps} frames) | "
        f"Avg Power={p['avg_power_w']:.2f}W | Compression={p['downlink_compression_pct']:.4f}%"
    )

    plot_path = os.path.join("outputs", "yagi_onboard_demo.png")
    save_visualization(corridor, no_int, stale, blind, sattyphoon, plot_path)

    report = {
        "scenario": "2024 Super Typhoon Yagi Nearshore RI & Coastal Surge/Grid Defense (32h)",
        "strategies": {
            "no_intervention": no_int["history"][-1],
            "ground_stale_nwp": {**stale["history"][-1], "downlink_mb": round(stale["downlink_mb"], 2)},
            "blind_full_lockdown": blind["history"][-1],
            "sattyphoon_wm_dual_brain": {**sattyphoon["history"][-1], **p},
        },
        "step_logs": sattyphoon["step_logs"],
        "tactical_downlink_packets": sattyphoon["packets"],
    }
    report_path = os.path.join("outputs", "demo_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
