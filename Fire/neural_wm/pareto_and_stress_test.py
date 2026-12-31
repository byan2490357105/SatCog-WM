"""Upgrades #3 & #5: Surprise Threshold Pareto Frontier & Adversarial Sensor/Wind Stress Tests."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FIRE_DIR = SCRIPT_DIR.parent
PHYSICS_DIR = FIRE_DIR / "physics_sim"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PHYSICS_DIR) not in sys.path:
    sys.path.insert(0, str(PHYSICS_DIR))

from export_web_3d_scene import (
    ObservationOnlyLevelSetWM,
    OnnxDeployedWorldModel,
    build_palisades_sh7_terrain,
)
from rothermel_solver import BulldozerCrew, ContinuousWildfirePhysics, TerrainSpec


def _rotate_vec(dr: float, dc: float, deg: float) -> Tuple[float, float]:
    rad = np.deg2rad(deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))
    return dr * ca - dc * sa, dr * sa + dc * ca


def _rotate_pts_around(
    pts: List[Tuple[int, int]], center_rc: Tuple[int, int], deg: float, n: int
) -> List[Tuple[int, int]]:
    if abs(deg) < 1e-3:
        return pts
    cr, cc = center_rc
    out: List[Tuple[int, int]] = []
    for r, c in pts:
        dr, dc = _rotate_vec(float(r - cr), float(c - cc), deg)
        nr = int(np.clip(round(cr + dr), 2, n - 3))
        nc = int(np.clip(round(cc + dc), 2, n - 3))
        if not out or out[-1] != (nr, nc):
            out.append((nr, nc))
    if len(out) < 2:
        out.append((int(np.clip(out[0][0] + 2, 2, n - 3)), int(np.clip(out[0][1] + 2, 2, n - 3))))
    return out


def _run_episode(
    terrain: TerrainSpec,
    strategy: str,
    seed: int,
    onnx_model: str = "",
    delta: float = 1.35,
    smoke_blackout_prob: float = 0.0,
    wind_bias_mph: float = 0.0,
    wind_bias_deg: float = 0.0,
    wind_shift_deg: float = 0.0,
    crew_delay_steps: int = 0,
    enable_replan: bool = True,
    steps: int = 72,
    dt_min: float = 2.4,
    intra_op_threads: int = 0,
) -> Dict[str, Any]:
    n = terrain.size
    ign_rc = (int(0.18 * n), int(0.72 * n))
    if abs(wind_shift_deg) > 1e-3:
        u0_r, u0_c = _rotate_vec(0.71, -0.70, wind_shift_deg)
        c_wind: Optional[Tuple[float, float, float]] = (42.0, u0_r, u0_c)
        w_shift: Optional[Tuple[int, float, float, float]] = (14, 88.0, 0.71, -0.70)
    else:
        u0_r, u0_c = 0.64, -0.77
        c_wind = None
        w_shift = None

    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=dt_min,
        seed=seed,
        fuel_model=terrain.fuel_model,
        ignition_rc=ign_rc,
        ignition_radius_m=320.0,
        constant_wind=c_wind,
        enable_spotting=True,
        wind_shift=w_shift,
    )
    pts_a = _rotate_pts_around([(12, 28), (24, 40), (34, 48)], ign_rc, wind_shift_deg, n)
    pts_b = _rotate_pts_around([(20, 18), (28, 28), (38, 38)], ign_rc, wind_shift_deg, n)
    pts_c_stat = _rotate_pts_around([(18, 34), (30, 44), (40, 52)], ign_rc, wind_shift_deg, n)
    if strategy in ("closed_loop", "noreplan", "static_plan"):
        sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Alpha", pts_a, width_cells=1, speed_cells_per_step=2.5, start_step=1))
        sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Bravo", pts_b, width_cells=1, speed_cells_per_step=2.4, start_step=2))
        if strategy == "static_plan":
            sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Charlie_Static", pts_c_stat, width_cells=2, speed_cells_per_step=2.6, start_step=3 + crew_delay_steps))

    is_wm = strategy in ("closed_loop", "noreplan")
    use_onnx = bool(is_wm and onnx_model and Path(onnx_model).exists())
    wm: Any = (
        OnnxDeployedWorldModel(terrain, onnx_model, dt_min=dt_min, intra_op_threads=intra_op_threads)
        if use_onnx
        else ObservationOnlyLevelSetWM(terrain, dt_min=dt_min)
    )

    # Initialize onboard wind belief to pre-shift forecast (+ optional adversarial bias)
    base_rad = np.arctan2(u0_r, u0_c) + np.deg2rad(wind_bias_deg)
    wm.est_wind_mph = max(10.0, (42.0 if abs(wind_shift_deg) > 1e-3 else 35.0) + wind_bias_mph)
    wm.est_wr, wm.est_wc = float(np.sin(base_rad)), float(np.cos(base_rad))

    rng = np.random.default_rng(seed + 777)
    charlie_dispatched = False
    replan_dispatched = False
    alert_count = 0
    last_alert_step = -999
    rearmed = True
    m: Dict[str, float] = {}

    for step in range(steps):
        m = sim.step()
        if not is_wm:
            continue

        goes_in = sim.last_goes_8x8.copy()
        smoke_in = sim.last_smoke_8x8.copy()
        is_blacked_out = bool(smoke_blackout_prob > 0.0 and rng.random() < smoke_blackout_prob)
        if is_blacked_out:
            goes_in[:] = 0.0
            smoke_in[:] = 1.0

        if use_onnx:
            surp, sw_pos, _ = wm.assimilate_goes(goes_in, smoke_in, sim.firebreak_mask)
        else:
            surp, sw_pos = wm.assimilate_goes(goes_in, smoke_in)

        if delta <= 0.0:
            alert_count += 1
            if not charlie_dispatched and step >= 10:
                charlie_dispatched = True
                if use_onnx:
                    _, pts, width, _, _ = wm.select_reserve_line()
                else:
                    _, pts, width, _ = wm.select_reserve_line()
                c_charlie = BulldozerCrew("Bulldozer_Charlie", pts, width_cells=width, speed_cells_per_step=2.6, start_step=step + 1 + crew_delay_steps)
                sim.add_bulldozer_crew(c_charlie)
                wm.register_crew_mask(c_charlie)
        elif delta >= 50.0:
            pass
        else:
            if surp < max(0.5, delta - 0.10):
                rearmed = True
            if step == 0 and delta <= 2.0 and not is_blacked_out:
                alert_count += 1
                last_alert_step = step
                rearmed = False
                wm.sync_on_wakeup(goes_in, smoke_in)
            elif not is_blacked_out and not charlie_dispatched and surp > delta and (step >= 10 or sw_pos > 0.012):
                charlie_dispatched = True
                alert_count += 1
                last_alert_step = step
                rearmed = False
                if use_onnx:
                    _, pts, width, _, _ = wm.select_reserve_line()
                else:
                    _, pts, width, _ = wm.select_reserve_line()
                c_charlie = BulldozerCrew("Bulldozer_Charlie", pts, width_cells=width, speed_cells_per_step=2.6, start_step=step + 1 + crew_delay_steps)
                sim.add_bulldozer_crew(c_charlie)
                wm.register_crew_mask(c_charlie)
                wm.sync_on_wakeup(goes_in, smoke_in)
            elif (
                enable_replan
                and strategy == "closed_loop"
                and charlie_dispatched
                and not replan_dispatched
                and not is_blacked_out
                and 18 <= step <= 52
            ):
                wm_wui_loss = (
                    float((wm.last_burned_prob * terrain.wui_value).sum() * 100.0)
                    if use_onnx
                    else float(((wm.wm_phi <= 0.0) * terrain.wui_value).sum() * 100.0)
                )
                if surp > delta or wm_wui_loss > 1.5:
                    replan_dispatched = True
                    alert_count += 1
                    last_alert_step = step
                    if use_onnx:
                        _, rp_pts, rp_w = wm.plan_replan_line(None)
                    else:
                        rp_pts, rp_w = ([(34, 6), (44, 16), (52, 26), (58, 34)], 2)
                    c_delta = sim.redirect_crew(
                        "Bulldozer_Charlie",
                        rp_pts,
                        width_cells=rp_w,
                        speed_cells_per_step=2.8,
                        start_step=step + 1 + crew_delay_steps,
                    )
                    if c_delta is not None:
                        wm.register_crew_mask(c_delta)
                    wm.sync_on_wakeup(goes_in, smoke_in)
            elif not is_blacked_out and (step - last_alert_step) >= 5 and (surp > delta + 0.15 or (rearmed and surp > delta)):
                alert_count += 1
                last_alert_step = step
                rearmed = False
                wm.sync_on_wakeup(goes_in, smoke_in)

    return {
        "wui_protected_pct": float(m["wui_protected_pct"]),
        "burned_area_km2": float(m["burned_area_km2"]),
        "alert_count": int(alert_count),
        "duty_cycle_pct": float(100.0 * alert_count / max(1, steps)),
        "charlie_dispatched": bool(charlie_dispatched),
        "replan_dispatched": bool(replan_dispatched),
    }


def _episode_worker(cfg: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    res = _run_episode(
        terrain=cfg["terrain"],
        strategy=cfg["strategy"],
        seed=cfg["seed"],
        onnx_model=cfg.get("onnx_model", ""),
        delta=cfg.get("delta", 1.35),
        smoke_blackout_prob=cfg.get("smoke_blackout_prob", 0.0),
        wind_bias_mph=cfg.get("wind_bias_mph", 0.0),
        wind_bias_deg=cfg.get("wind_bias_deg", 0.0),
        wind_shift_deg=cfg.get("wind_shift_deg", 0.0),
        crew_delay_steps=cfg.get("crew_delay_steps", 0),
        enable_replan=cfg.get("enable_replan", True),
        intra_op_threads=cfg.get("intra_op_threads", 1),
    )
    return cfg["key"], res


def _run_parallel_configs(configs: List[Dict[str, Any]], workers: int) -> Dict[Any, List[Dict[str, Any]]]:
    n_workers = min(4, os.cpu_count() or 1) if workers <= 0 else workers
    if n_workers > 1 and len(configs) >= 4:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            items = list(ex.map(_episode_worker, configs))
    else:
        items = [_episode_worker(c) for c in configs]
    grouped: Dict[Any, List[Dict[str, Any]]] = {}
    for k, res in items:
        grouped.setdefault(k, []).append(res)
    return grouped


def run_delta_pareto_sweep(terrain: TerrainSpec, onnx_model: str, seeds: List[int], workers: int = 0) -> List[Dict[str, Any]]:
    deltas = [0.0, 0.90, 1.15, 1.35, 1.65, 2.20, 2.80, 99.0]
    threads = 1 if (min(4, os.cpu_count() or 1) if workers <= 0 else workers) > 1 else 0
    configs = [
        {"key": d, "terrain": terrain, "strategy": "closed_loop", "seed": s, "onnx_model": onnx_model, "delta": d, "intra_op_threads": threads}
        for d in deltas
        for s in seeds
    ]
    grouped = _run_parallel_configs(configs, workers)
    rows: List[Dict[str, Any]] = []
    for d in deltas:
        runs = grouped[d]
        alerts = float(np.mean([r["alert_count"] for r in runs]))
        duty = float(np.mean([r["duty_cycle_pct"] for r in runs]))
        rows.append({
            "delta": d,
            "label": "Always-On (δ=0)" if d == 0.0 else ("Never-Wake (δ=∞)" if d >= 50.0 else f"δ={d:.2f}"),
            "duty_cycle_pct": round(duty, 1),
            "mean_alerts": round(alerts, 1),
            "downlink_kb": round(alerts * 0.34, 2),
            "system2_energy_j": round(alerts * 105.0, 1),
            "wui_mean_pct": round(float(np.mean([r["wui_protected_pct"] for r in runs])), 2),
            "wui_std_pct": round(float(np.std([r["wui_protected_pct"] for r in runs])), 2),
            "burned_mean_km2": round(float(np.mean([r["burned_area_km2"] for r in runs])), 2),
        })
    return rows


def run_stress_tests(terrain: TerrainSpec, onnx_model: str, seeds: List[int], workers: int = 0) -> Dict[str, List[Dict[str, Any]]]:
    threads = 1 if (min(4, os.cpu_count() or 1) if workers <= 0 else workers) > 1 else 0
    configs: List[Dict[str, Any]] = []

    wind_shifts = [0.0, 30.0, 45.0, 60.0, 75.0]
    for w_deg in wind_shifts:
        for strat, rep in (("closed_loop", True), ("noreplan", False), ("static_plan", False), ("baseline", False)):
            for s in seeds:
                configs.append({
                    "key": ("shift", w_deg, strat),
                    "terrain": terrain,
                    "strategy": strat,
                    "seed": s,
                    "onnx_model": onnx_model if strat in ("closed_loop", "noreplan") else "",
                    "wind_shift_deg": w_deg,
                    "enable_replan": rep,
                    "intra_op_threads": threads,
                })

    blackouts = [0.0, 0.35, 0.60, 0.80, 0.95]
    for p_blk in blackouts:
        for strat in ("closed_loop", "static_plan", "baseline"):
            for s in seeds:
                configs.append({
                    "key": ("smoke", p_blk, strat),
                    "terrain": terrain,
                    "strategy": strat,
                    "seed": s,
                    "onnx_model": onnx_model if strat == "closed_loop" else "",
                    "smoke_blackout_prob": p_blk,
                    "wind_shift_deg": 60.0,
                    "intra_op_threads": threads,
                })

    delays = [0, 6, 12, 18]
    for d_steps in delays:
        for strat in ("closed_loop", "static_plan"):
            for s in seeds:
                configs.append({
                    "key": ("delay", d_steps, strat),
                    "terrain": terrain,
                    "strategy": strat,
                    "seed": s,
                    "onnx_model": onnx_model if strat == "closed_loop" else "",
                    "wind_shift_deg": 60.0,
                    "crew_delay_steps": d_steps,
                    "intra_op_threads": threads,
                })

    grouped = _run_parallel_configs(configs, workers)

    shift_rows: List[Dict[str, Any]] = []
    for w_deg in wind_shifts:
        sat = grouped[("shift", w_deg, "closed_loop")]
        norep = grouped[("shift", w_deg, "noreplan")]
        stat = grouped[("shift", w_deg, "static_plan")]
        base = grouped[("shift", w_deg, "baseline")]
        shift_rows.append({
            "wind_shift_deg": int(round(w_deg)),
            "satfire_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in sat])), 2),
            "noreplan_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in norep])), 2),
            "static_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in stat])), 2),
            "baseline_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in base])), 2),
            "satfire_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in sat])), 2),
            "static_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in stat])), 2),
        })

    smoke_rows: List[Dict[str, Any]] = []
    for p_blk in blackouts:
        sat = grouped[("smoke", p_blk, "closed_loop")]
        stat = grouped[("smoke", p_blk, "static_plan")]
        base = grouped[("smoke", p_blk, "baseline")]
        smoke_rows.append({
            "blackout_pct": int(round(p_blk * 100)),
            "satfire_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in sat])), 2),
            "static_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in stat])), 2),
            "baseline_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in base])), 2),
            "satfire_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in sat])), 2),
            "static_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in stat])), 2),
        })

    delay_rows: List[Dict[str, Any]] = []
    for d_steps in delays:
        sat = grouped[("delay", d_steps, "closed_loop")]
        stat = grouped[("delay", d_steps, "static_plan")]
        delay_rows.append({
            "delay_min": round(d_steps * 2.4, 1),
            "satfire_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in sat])), 2),
            "static_wui_pct": round(float(np.mean([r["wui_protected_pct"] for r in stat])), 2),
            "satfire_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in sat])), 2),
            "static_burned_km2": round(float(np.mean([r["burned_area_km2"] for r in stat])), 2),
        })

    return {"wind_shift": shift_rows, "smoke_blackout": smoke_rows, "crew_delay": delay_rows}


def plot_pareto_and_stress(pareto: List[Dict[str, Any]], stress: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=200)

    # Panel A: Pareto Frontier (Duty Cycle / System-2 Energy vs WUI Protected)
    duties = [p["duty_cycle_pct"] for p in pareto]
    wuis = [p["wui_mean_pct"] for p in pareto]
    axes[0].plot(duties, wuis, "-o", color="#0D7377", lw=2.0, markersize=7)
    for p in pareto:
        off_y = -1.6 if p["delta"] in (0.90, 1.35) else 0.9
        axes[0].annotate(p["label"], (p["duty_cycle_pct"], p["wui_mean_pct"] + off_y), fontsize=7.0, ha="center")
    knee = max(
        [p for p in pareto if 0.90 <= p["delta"] <= 1.65] or pareto,
        key=lambda p: (p["wui_mean_pct"], -p["duty_cycle_pct"]),
    )
    axes[0].scatter([knee["duty_cycle_pct"]], [knee["wui_mean_pct"]], s=140, color="#EF4444", zorder=5, label=f"Operating Point ({knee['label']})")
    axes[0].set_xlabel("System-2 Duty Cycle (%)")
    axes[0].set_ylabel("WUI Assets Protected (%)")
    axes[0].set_title("(a) Event-Driven Pareto Frontier")
    axes[0].set_xlim(-6, 108)
    axes[0].set_ylim(min(wuis) - 4.0, 103)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(True, ls=":", alpha=0.45)

    # Panel B: Mid-Episode Flanking Wind Shift (0° -> 75°)
    ws = stress["wind_shift"]
    x_ws = [r["wind_shift_deg"] for r in ws]
    axes[1].plot(x_ws, [r["satfire_wui_pct"] for r in ws], "-s", color="#0D7377", lw=2.0, label="SatFire-WM (Replan)")
    axes[1].plot(x_ws, [r["noreplan_wui_pct"] for r in ws], "-d", color="#F59E0B", lw=1.8, label="SatFire (No Replan)")
    axes[1].plot(x_ws, [r["static_wui_pct"] for r in ws], "--^", color="#3B82F6", lw=1.8, label="Static 3-Crew")
    axes[1].plot(x_ws, [r["baseline_wui_pct"] for r in ws], ":o", color="#94A3B8", lw=1.8, label="No Intervention")
    axes[1].set_xlabel("Flanking Wind Shift Angle (°)")
    axes[1].set_ylabel("WUI Assets Protected (%)")
    axes[1].set_title("(b) Flanking Wind-Shift Robustness")
    axes[1].set_ylim(40, 104)
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[1].grid(True, ls=":", alpha=0.45)

    # Panel C: Extreme Smoke Blackout under 60° Flanking Wind Shift
    sm = stress["smoke_blackout"]
    x = [r["blackout_pct"] for r in sm]
    axes[2].plot(x, [r["satfire_wui_pct"] for r in sm], "-s", color="#0D7377", lw=2.0, label="SatFire-WM (60° Shift)")
    axes[2].plot(x, [r["static_wui_pct"] for r in sm], "--^", color="#3B82F6", lw=1.8, label="Static 3-Crew")
    axes[2].plot(x, [r["baseline_wui_pct"] for r in sm], ":o", color="#94A3B8", lw=1.8, label="No Intervention")
    axes[2].set_xlabel("GOES Total Sensor Blackout Rate (%)")
    axes[2].set_ylabel("WUI Assets Protected (%)")
    axes[2].set_title("(c) Blackout Stress (60° Flanking Shift)")
    axes[2].set_ylim(40, 104)
    axes[2].legend(frameon=False, fontsize=7.5)
    axes[2].grid(True, ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Surprise Threshold Pareto & Adversarial Stress Tests")
    p.add_argument("--onnx-model", type=str, default="")
    p.add_argument("--seeds", type=str, default="42,123,2025")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="./outputs_pareto_stress")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    terrain = build_palisades_sh7_terrain(size=64)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    pareto = run_delta_pareto_sweep(terrain, args.onnx_model, seeds, workers=args.workers)
    stress = run_stress_tests(terrain, args.onnx_model, seeds, workers=args.workers)

    report = {"seeds": seeds, "onnx_model": args.onnx_model, "pareto_sweep": pareto, "stress_tests": stress}
    (out_dir / "pareto_and_stress_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Event-Driven Surprise Threshold Pareto & Adversarial Stress Tests",
        "",
        f"- Seeds: `{seeds}` | Engine: `{Path(args.onnx_model).name if args.onnx_model else 'ObservationOnlyLevelSetWM'}`",
        "",
        "## 1. Surprise Threshold (δ) Pareto Sweep",
        "| Threshold | Duty Cycle | Mean Alerts | Downlink (KB) | System-2 Energy (J) | WUI Protected | Burned Area |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pareto:
        md.append(
            f"| {r['label']} | {r['duty_cycle_pct']}% | {r['mean_alerts']} | {r['downlink_kb']} KB | "
            f"{r['system2_energy_j']} J | {r['wui_mean_pct']}±{r['wui_std_pct']}% | {r['burned_mean_km2']} km² |"
        )

    md.extend([
        "",
        "## 2. Mid-Episode Flanking Wind Shift (0° → 75°)",
        "| Wind Shift | SatFire-WM (Replan) | SatFire (No Replan) | Static 3-Crew | No Intervention | SatFire Burned |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in stress["wind_shift"]:
        md.append(
            f"| {r['wind_shift_deg']:+d}° | **{r['satfire_wui_pct']}%** | {r['noreplan_wui_pct']}% | "
            f"{r['static_wui_pct']}% | {r['baseline_wui_pct']}% | {r['satfire_burned_km2']} km² |"
        )

    md.extend([
        "",
        "## 3. Adversarial Smoke Blackout Stress Test (60° Flanking Shift)",
        "| Sensor Blackout | SatFire-WM WUI | Static 3-Crew WUI | No-Intervention WUI | SatFire Burned | Static Burned |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in stress["smoke_blackout"]:
        md.append(
            f"| {r['blackout_pct']}% | {r['satfire_wui_pct']}% | {r['static_wui_pct']}% | "
            f"{r['baseline_wui_pct']}% | {r['satfire_burned_km2']} km² | {r['static_burned_km2']} km² |"
        )

    md.extend([
        "",
        "## 4. Equal-Delay Ground Dispatch Latency Test (60° Flanking Shift)",
        "| Dispatch Delay | SatFire-WM WUI | Static 3-Crew WUI | SatFire Burned | Static Burned |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in stress["crew_delay"]:
        md.append(f"| {r['delay_min']} min | {r['satfire_wui_pct']}% | {r['static_wui_pct']}% | {r['satfire_burned_km2']} km² | {r['static_burned_km2']} km² |")

    md_text = "\n".join(md)
    (out_dir / "pareto_and_stress_summary.md").write_text(md_text, encoding="utf-8")
    plot_pareto_and_stress(pareto, stress, out_dir / "pareto_and_stress_curves.png")
    print(md_text)


if __name__ == "__main__":
    main()
