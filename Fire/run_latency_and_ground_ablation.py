"""Empirical proof: Space-to-Ground Latency Collapse & Ground-Sensor Outage Resilience."""

from __future__ import annotations

import json
import os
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
    GroundSensorNetwork,
    LocalEdgeSLMBackend,
    OnBoardDualBrainSatellite,
    SatelliteDegradationOperator,
)
from satfire_edge.california_sim import santa_ana_wind_schedule
from satfire_edge.edge_agents import WorldModelPlannerAgent


def run_delayed_satellite_dispatch(
    landscape: CaliforniaLandscape,
    delay_steps: int,
    n_steps: int,
    seed: int,
) -> Dict[str, float]:
    """Run SatFire-WM planner but impose space-to-ground downlink+processing delay (delay_steps x 15 min)."""
    env = CaliforniaWildfireEnv(landscape, seed=seed)
    sensor = SatelliteDegradationOperator(fine_size=landscape.size, seed=seed + 10)
    wm = EdgeLatentWorldModel(landscape, n_particles=16, seed=seed + 20)
    sat = OnBoardDualBrainSatellite(
        wm,
        llm_backend=LocalEdgeSLMBackend(),
        surprise_threshold=1.35,
        max_total_length_km=18.0,
        max_actions=2,
    )

    # Queue of (activation_step, FirebreakAction) simulating space-to-ground latency.
    delayed_queue: List[tuple[int, FirebreakAction]] = []

    for t in range(n_steps):
        mph, wr, wc = santa_ana_wind_schedule(t)
        obs = sensor.observe(env.active_fire, env.intensity, (wr, wc), step=t)
        sat.process_satellite_frame(obs)

        for act in sat.committed_actions:
            if all(a.name != act.name for _, a in delayed_queue) and all(a.name != act.name for a in env.actions):
                delayed_act = FirebreakAction(
                    name=act.name,
                    points=act.points,
                    width_cells=act.width_cells,
                    issued_step=t + delay_steps,
                    lead_time_steps=act.lead_time_steps,
                )
                delayed_queue.append((t + delay_steps, delayed_act))

        for ready_t, d_act in delayed_queue:
            if t == ready_t and all(a.name != d_act.name for a in env.actions):
                env.add_action(d_act)
        env.step()

    return env.get_metrics()


def run_ground_sensor_only(
    landscape: CaliforniaLandscape,
    outage_frac: float,
    n_steps: int,
    seed: int,
) -> Dict[str, float]:
    """Fair ground-sensor-only planner: identical EdgeLatentWorldModel & budget, degraded only by station outage."""
    env = CaliforniaWildfireEnv(landscape, seed=seed)
    net = GroundSensorNetwork(landscape, n_stations=24, outage_frac=outage_frac, seed=seed + 500)
    wm = EdgeLatentWorldModel(landscape, n_particles=16, seed=seed + 20)
    planner = WorldModelPlannerAgent(LocalEdgeSLMBackend())
    committed: List[FirebreakAction] = []
    max_total_km = 18.0
    max_actions = 2
    first_detected = False

    for t in range(n_steps):
        mph, wr, wc = santa_ana_wind_schedule(t)
        g_obs = net.observe(env.active_fire, mph, (wr, wc), step=t)
        if t > 0 and first_detected:
            wm.predict_prior_step(committed, t)
        diag = wm.assimilate_ground_sensors(g_obs)

        if g_obs.any_ignition_detected and (not first_detected or diag["surprise_score"] > 1.35):
            first_detected = True
            used_km = sum(a.length_km for a in committed)
            rem_km = max(0.0, max_total_km - used_km)
            if len(committed) < max_actions and rem_km > 0.5:
                plan_res = planner.plan(wm, committed, current_step=t, remaining_total_km=rem_km)
                chosen: FirebreakAction | None = plan_res["chosen_eval"].action
                if chosen is not None and all(a.name != chosen.name for a in committed):
                    committed.append(chosen)
                    env.add_action(chosen)
        env.step()

    return env.get_metrics()


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    landscape = CaliforniaLandscape(size=64)
    seeds = [42, 43, 44, 45, 46]
    n_steps = 16

    # Experiment A: Space-to-Ground Latency-Collapse Curve
    # Sweep delay up to 180 min (12 steps): once delay + construction lead time exceeds canyon arrival (~120-150 min),
    # the WUI perimeter shield cannot be completed before fire arrival, causing a sharp collapse.
    delay_steps_list = [0, 2, 4, 6, 8, 9, 10, 12]
    latency_results = []
    print("\n=== Experiment A: Space-to-Ground Latency-Collapse Curve (5 seeds) ===")
    for ds in delay_steps_list:
        prots, burned = [], []
        for s in seeds:
            m = run_delayed_satellite_dispatch(landscape, ds, n_steps, s)
            prots.append(m["protected_wui_pct"])
            burned.append(m["burned_area_km2"])
        rec = {
            "delay_min": ds * 15,
            "wui_prot_mean": float(np.mean(prots)),
            "wui_prot_std": float(np.std(prots)),
            "burned_mean": float(np.mean(burned)),
        }
        latency_results.append(rec)
        print(f"Delay={ds*15:>3} min | WUI Protected={rec['wui_prot_mean']:>5.1f} +/- {rec['wui_prot_std']:.1f}% | Burned={rec['burned_mean']:.2f} km2")

    # Experiment B: Ground-Sensor Outage vs. On-Board Satellite Resilience
    outage_fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    ground_results = []
    sat_baseline_prots = [run_delayed_satellite_dispatch(landscape, 0, n_steps, s)["protected_wui_pct"] for s in seeds]
    sat_mean = float(np.mean(sat_baseline_prots))
    sat_std = float(np.std(sat_baseline_prots))

    print("\n=== Experiment B: Ground-Sensor Outage vs. On-Board Satellite (5 seeds) ===")
    for of in outage_fracs:
        g_prots = [run_ground_sensor_only(landscape, of, n_steps, s)["protected_wui_pct"] for s in seeds]
        rec = {
            "outage_pct": int(of * 100),
            "ground_wui_mean": float(np.mean(g_prots)),
            "ground_wui_std": float(np.std(g_prots)),
            "sat_wui_mean": sat_mean,
            "sat_wui_std": sat_std,
        }
        ground_results.append(rec)
        print(
            f"Ground Outage={rec['outage_pct']:>3}% | Ground-Only={rec['ground_wui_mean']:>5.1f}% | "
            f"On-Board SatFire-WM={rec['sat_wui_mean']:>5.1f}%"
        )

    # Save 1x2 publication-quality plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    ax = axes[0]
    d_mins = [r["delay_min"] for r in latency_results]
    l_means = np.array([r["wui_prot_mean"] for r in latency_results])
    l_stds = np.array([r["wui_prot_std"] for r in latency_results])
    ax.plot(d_mins, l_means, "-o", color="#16a085", linewidth=2.4, label="SatFire-WM Planner + Latency")
    ax.fill_between(d_mins, l_means - l_stds, np.minimum(100.0, l_means + l_stds), color="#16a085", alpha=0.20)
    ax.axvspan(0, 10, color="#2ecc71", alpha=0.14, label="On-Board Edge (0 min Delay)")
    ax.axvspan(45, 120, color="#e74c3c", alpha=0.10, label="Typical Ground-LoopEO (45-120 min)")
    ax.set_title("Exp A: Space-to-Ground Latency Collapse Curve", fontsize=11)
    ax.set_xlabel("Downlink + Ground Processing Latency (minutes)")
    ax.set_ylabel("Protected WUI Asset Value (%)")
    ax.set_ylim(75, 101)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    ax = axes[1]
    o_pcts = [r["outage_pct"] for r in ground_results]
    g_means = np.array([r["ground_wui_mean"] for r in ground_results])
    g_stds = np.array([r["ground_wui_std"] for r in ground_results])
    s_means = np.array([r["sat_wui_mean"] for r in ground_results])
    s_stds = np.array([r["sat_wui_std"] for r in ground_results])
    ax.plot(o_pcts, s_means, "-s", color="#16a085", linewidth=2.4, label="On-Board SatFire-WM (Spaceborne)")
    ax.fill_between(o_pcts, s_means - s_stds, np.minimum(100.0, s_means + s_stds), color="#16a085", alpha=0.20)
    ax.plot(o_pcts, g_means, "--^", color="#e67e22", linewidth=2.2, label="Ground-Sensor-Only Planner")
    ax.fill_between(o_pcts, g_means - g_stds, np.minimum(100.0, g_means + g_stds), color="#e67e22", alpha=0.20)
    ax.set_title("Exp B: Ground Sensor Outage / Wildland Blindness", fontsize=11)
    ax.set_xlabel("Ground Sensor Outage / Wildland Blind Zone (%)")
    ax.set_ylabel("Protected WUI Asset Value (%)")
    ax.set_ylim(75, 101)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plot_path = os.path.join("outputs", "latency_and_ground_resilience.png")
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    report_path = os.path.join("outputs", "latency_ground_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"experiment_a_latency": latency_results, "experiment_b_ground_outage": ground_results}, f, indent=2)

    print(f"\nSaved figure: {plot_path}")
    print(f"Saved report: {report_path}\n")


if __name__ == "__main__":
    main()
