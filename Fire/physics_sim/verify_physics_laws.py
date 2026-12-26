"""Automated physical-law verification suite for dimensional Rothermel (1972) + Level-Set + Albini solver."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rothermel_solver import (
    ContinuousWildfirePhysics,
    KG_M2_PER_LB_FT2,
    MPH_TO_MS,
    TerrainSpec,
    USFS_FUEL_MODELS,
    alexander_1985_lw_ratio,
    rothermel_1972_point,
)


def make_uniform_terrain(
    size: int = 96,
    cell_size_m: float = 20.0,
    fuel_code: str = "FM4",
    moisture: float = 0.06,
    slope_deg: float = 0.0,
) -> TerrainSpec:
    """Create a controlled uniform terrain (flat or constant-slope inclined plane)."""
    fm = USFS_FUEL_MODELS[fuel_code]
    rr, _ = np.mgrid[0:size, 0:size]
    tan_s = float(np.tan(np.deg2rad(slope_deg)))
    # Higher elevation toward row 0 (North = upslope)
    elev_m = ((size - 1 - rr) * cell_size_m * tan_s + 50.0).astype(np.float32)
    grad_r, grad_c = np.gradient(elev_m, cell_size_m)
    fuel_kg_m2 = np.full((size, size), fm.w0_lb_ft2 * KG_M2_PER_LB_FT2, dtype=np.float32)
    moist_arr = np.full((size, size), moisture, dtype=np.float32)
    wui_val = np.zeros((size, size), dtype=np.float32)
    wui_val[0, 0] = 1.0
    return TerrainSpec(
        size=size,
        cell_size_m=cell_size_m,
        elevation_m=elev_m,
        slope_r=grad_r.astype(np.float32),
        slope_c=grad_c.astype(np.float32),
        fuel_kg_m2=fuel_kg_m2,
        moisture=moist_arr,
        wui_value=wui_val,
        wui_mask=np.zeros((size, size), dtype=bool),
        fuel_model=fm,
    )


def _ray_radii_from_phi(phi: np.ndarray, center_rc: Tuple[int, int], dx: float, n_angles: int = 36) -> np.ndarray:
    """Extract sub-cell phi=0 contour radius along n_angles azimuths using bilinear sampling."""
    n = phi.shape[0]
    cr, cc = center_rc
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    radii = []
    max_r = (min(cr, cc, n - 1 - cr, n - 1 - cc) - 1) * dx
    s_grid = np.linspace(0.0, max_r, 400)
    for th in thetas:
        rr_f = cr + (s_grid * np.sin(th)) / dx
        cc_f = cc + (s_grid * np.cos(th)) / dx
        r0 = np.clip(np.floor(rr_f).astype(int), 0, n - 2)
        c0 = np.clip(np.floor(cc_f).astype(int), 0, n - 2)
        dr = rr_f - r0
        dc = cc_f - c0
        vals = (
            (1 - dr) * (1 - dc) * phi[r0, c0]
            + (1 - dr) * dc * phi[r0, c0 + 1]
            + dr * (1 - dc) * phi[r0 + 1, c0]
            + dr * dc * phi[r0 + 1, c0 + 1]
        )
        cross = np.where(vals > 0.0)[0]
        if len(cross) > 0 and cross[0] > 0:
            idx = cross[0]
            v0, v1 = vals[idx - 1], vals[idx]
            frac = -v0 / max(1e-8, v1 - v0)
            radii.append(float(s_grid[idx - 1] + frac * (s_grid[idx] - s_grid[idx - 1])))
        else:
            radii.append(float(s_grid[-1]))
    return np.array(radii, dtype=np.float32)


def test_law1_zero_wind_circle() -> Dict[str, object]:
    """Law 1: Zero-wind flat terrain produces isotropic circle matching analytical R0."""
    fm = USFS_FUEL_MODELS["FM4"]
    pt = rothermel_1972_point(fm, moisture=0.06, wind_midflame_ms=0.0, slope_tan=0.0)
    r0_theory = pt["r0_m_min"]

    dx = 10.0
    dt_min = 2.0
    steps = 20
    r_init = 60.0
    terrain = make_uniform_terrain(size=128, cell_size_m=dx, fuel_code="FM4", moisture=0.06, slope_deg=0.0)
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=dt_min,
        seed=42,
        ignition_rc=(64, 64),
        ignition_radius_m=r_init,
        constant_wind=(0.0, 0.0, 1.0),
        enable_spotting=False,
    )
    for _ in range(steps):
        sim.step()

    radii = _ray_radii_from_phi(sim.phi, (64, 64), dx, n_angles=36)
    r_mean = float(radii.mean())
    radial_cv = float(radii.std() / max(1e-6, r_mean))
    ros_sim = (r_mean - r_init) / (steps * dt_min)
    rel_err_pct = float(abs(ros_sim - r0_theory) / max(1e-6, r0_theory) * 100.0)
    passed = (radial_cv < 0.04) and (rel_err_pct < 10.0) and (r0_theory > 0.1)

    return {
        "name": "Law 1: Zero-Wind Isotropic Circle & Analytical R0",
        "passed": bool(passed),
        "r0_theory_m_min": round(r0_theory, 4),
        "ros_sim_m_min": round(ros_sim, 4),
        "ros_rel_err_pct": round(rel_err_pct, 2),
        "radial_cv": round(radial_cv, 4),
        "r_mean_m": round(r_mean, 2),
        "r_theory_m": round(r_init + r0_theory * steps * dt_min, 2),
        "radii": radii.tolist(),
    }


def test_law2_wind_ellipse_alexander() -> Dict[str, object]:
    """Law 2: Wind-driven elliptical L/W ratio matches Alexander (1985)."""
    fm = USFS_FUEL_MODELS["FM4"]
    u_mid_list = [0.0, 2.0, 4.0, 6.0, 8.0]
    lw_theory: List[float] = []
    lw_sim: List[float] = []

    dx = 25.0
    dt_min = 0.25
    steps = 10
    r_init = 30.0
    terrain = make_uniform_terrain(size=128, cell_size_m=dx, fuel_code="FM4", moisture=0.06, slope_deg=0.0)
    for u_mid in u_mid_list:
        w20_mph = u_mid / (fm.waf * MPH_TO_MS)
        sim = ContinuousWildfirePhysics(
            terrain,
            dt_min=dt_min,
            seed=42,
            ignition_rc=(64, 14),
            ignition_radius_m=r_init,
            constant_wind=(w20_mph, 0.0, 1.0),
            enable_spotting=False,
        )
        for _ in range(steps):
            sim.step()
        rows, cols = np.where(sim.phi <= 0.0)
        length_m = max(dx, float((cols.max() - cols.min() + 1) * dx - 2.0 * r_init))
        width_m = max(dx, float((rows.max() - rows.min() + 1) * dx - 2.0 * r_init))
        lw_sim.append(length_m / width_m)
        lw_theory.append(alexander_1985_lw_ratio(u_mid))

    rel_errs = [abs(s - t) / t * 100.0 for s, t in zip(lw_sim, lw_theory)]
    mean_err = float(np.mean(rel_errs))
    monotonic = all(lw_sim[i] <= lw_sim[i + 1] + 0.1 for i in range(len(lw_sim) - 1))
    passed = monotonic and (mean_err < 18.0)

    return {
        "name": "Law 2: Wind Elliptical L/W vs Alexander (1985)",
        "passed": bool(passed),
        "u_mid_ms": u_mid_list,
        "lw_theory": [round(x, 3) for x in lw_theory],
        "lw_sim": [round(x, 3) for x in lw_sim],
        "mean_rel_err_pct": round(mean_err, 2),
    }


def test_law3_upslope_asymmetry() -> Dict[str, object]:
    """Law 3: Upslope spread accelerates nonlinearly with tan^2(slope) vs downslope backing."""
    slopes = [0.0, 15.0, 25.0, 35.0]
    upslope_dist: List[float] = []
    downslope_dist: List[float] = []

    dx = 20.0
    dt_min = 1.0
    steps = 16
    r_init = 35.0
    ir, ic = 66, 48
    for deg in slopes:
        terrain = make_uniform_terrain(size=96, cell_size_m=dx, fuel_code="FM4", moisture=0.06, slope_deg=deg)
        sim = ContinuousWildfirePhysics(
            terrain,
            dt_min=dt_min,
            seed=42,
            ignition_rc=(ir, ic),
            ignition_radius_m=r_init,
            constant_wind=(0.0, 0.0, 1.0),
            enable_spotting=False,
        )
        for _ in range(steps):
            sim.step()
        rows, _ = np.where(sim.phi <= 0.0)
        up_m = max(0.0, float((ir - rows.min()) * dx - r_init))
        down_m = max(0.0, float((rows.max() - ir) * dx - r_init))
        upslope_dist.append(up_m)
        downslope_dist.append(down_m)

    ratio_35 = upslope_dist[-1] / max(1.0, downslope_dist[-1])
    monotonic = all(upslope_dist[i] < upslope_dist[i + 1] for i in range(len(slopes) - 1))
    passed = monotonic and (ratio_35 > 2.5)

    return {
        "name": "Law 3: Upslope vs Downslope Asymmetry (Rothermel phi_s)",
        "passed": bool(passed),
        "slope_deg": slopes,
        "upslope_spread_m": [round(x, 1) for x in upslope_dist],
        "downslope_spread_m": [round(x, 1) for x in downslope_dist],
        "upslope_downslope_ratio_35deg": round(ratio_35, 2),
    }


def test_law4_extinction_and_firebreak() -> Dict[str, object]:
    """Law 4: Moisture of extinction halts spread; firebreak blocks surface flame but spotting bypasses under 85 mph wind."""
    fm = USFS_FUEL_MODELS["FM4"]
    pt_wet = rothermel_1972_point(fm, moisture=fm.mx_extinction, wind_midflame_ms=5.0, slope_tan=0.3)

    terrain_wet = make_uniform_terrain(size=64, cell_size_m=20.0, fuel_code="FM4", moisture=fm.mx_extinction)
    sim_wet = ContinuousWildfirePhysics(
        terrain_wet,
        dt_min=2.0,
        seed=42,
        ignition_rc=(32, 32),
        ignition_radius_m=30.0,
        constant_wind=(50.0, 0.0, 1.0),
        enable_spotting=True,
    )
    init_cells = int(sim_wet.burned_mask.sum())
    for _ in range(15):
        sim_wet.step()
    wet_growth_cells = int(sim_wet.burned_mask.sum()) - init_cells

    # Firebreak barrier test: vertical trench at col 40..43 in 128x128 domain
    def run_barrier_case(spotting: bool) -> int:
        terrain = make_uniform_terrain(size=128, cell_size_m=25.0, fuel_code="FM4", moisture=0.06)
        sim = ContinuousWildfirePhysics(
            terrain,
            dt_min=2.0,
            seed=42,
            ignition_rc=(64, 24),
            ignition_radius_m=35.0,
            constant_wind=(85.0, 0.0, 1.0),
            enable_spotting=spotting,
        )
        sim.firebreak_mask[:, 40:43] = True
        sim.fuel[:, 40:43] = 0.0
        sim.state[:, 40:43] = sim.STATE_FIREBREAK
        for _ in range(18):
            sim.step()
        return int(sim.burned_mask[:, 43:].sum())

    downwind_no_spot = run_barrier_case(spotting=False)
    downwind_with_spot = run_barrier_case(spotting=True)

    # Also compute analytical eta_m curve for plotting
    m_vals = np.linspace(0.02, fm.mx_extinction + 0.03, 30)
    eta_vals = [rothermel_1972_point(fm, float(m), 0.0, 0.0)["eta_m"] for m in m_vals]

    passed = (
        pt_wet["eta_m"] == 0.0
        and pt_wet["r0_m_min"] == 0.0
        and wet_growth_cells == 0
        and downwind_no_spot == 0
        and downwind_with_spot > 0
    )
    return {
        "name": "Law 4: Moisture Extinction & Firebreak vs Albini Spotting",
        "passed": bool(passed),
        "wet_eta_m": pt_wet["eta_m"],
        "wet_growth_cells": wet_growth_cells,
        "downwind_burned_without_spotting": downwind_no_spot,
        "downwind_burned_with_85mph_spotting": downwind_with_spot,
        "m_curve": m_vals.tolist(),
        "eta_curve": eta_vals,
    }


def save_verification_figure(l1: Dict, l2: Dict, l3: Dict, l4: Dict, out_png: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), dpi=150)
    fig.suptitle("SatFire-WM Dimensional Physics Verification (Rothermel 1972 + Level-Set + Albini)", fontsize=13, fontweight="bold")

    # (a) Law 1 Polar / Circle
    ax = fig.add_subplot(2, 2, 1, projection="polar")
    axes[0, 0].remove()
    thetas = np.linspace(0.0, 2.0 * np.pi, len(l1["radii"]), endpoint=False)
    th_closed = np.append(thetas, thetas[0])
    r_sim = np.append(l1["radii"], l1["radii"][0])
    r_th = np.full_like(th_closed, l1["r_theory_m"])
    ax.plot(th_closed, r_sim, "o-", lw=2, markersize=3, color="#2563eb", label=f"Level-Set Sim (CV={l1['radial_cv']:.3f})")
    ax.plot(th_closed, r_th, "--", lw=2, color="#dc2626", label=f"Rothermel R0 Theory ({l1['r_theory_m']:.0f} m)")
    ax.set_title(f"(a) Zero-Wind Circle (ROS err={l1['ros_rel_err_pct']:.1f}%)", fontsize=10.5, pad=10)
    ax.legend(loc="lower left", fontsize=8)

    # (b) Law 2 Alexander L/W
    ax2 = axes[0, 1]
    ax2.plot(l2["u_mid_ms"], l2["lw_theory"], "s--", color="#dc2626", lw=2, label="Alexander (1985) Theory")
    ax2.plot(l2["u_mid_ms"], l2["lw_sim"], "o-", color="#2563eb", lw=2, label="Level-Set Elliptical Sim")
    ax2.set_title(f"(b) Wind Elliptical L/W (Mean Err={l2['mean_rel_err_pct']:.1f}%)", fontsize=10.5)
    ax2.set_xlabel("Midflame Wind Speed (m/s)")
    ax2.set_ylabel("Fire Length-to-Width Ratio (L/W)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    # (c) Law 3 Upslope vs Downslope
    ax3 = axes[1, 0]
    x = np.arange(len(l3["slope_deg"]))
    w = 0.34
    ax3.bar(x - w / 2, l3["upslope_spread_m"], width=w, color="#ea580c", label="Upslope Head Spread (m)")
    ax3.bar(x + w / 2, l3["downslope_spread_m"], width=w, color="#475569", label="Downslope Backing (m)")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{d:.0f} deg" for d in l3["slope_deg"]])
    ax3.set_title(f"(c) Slope Asymmetry (35 deg Ratio={l3['upslope_downslope_ratio_35deg']:.1f}x)", fontsize=10.5)
    ax3.set_ylabel("Spread Distance (m)")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8.5)

    # (d) Law 4 Moisture Extinction + Barrier Spotting inset
    ax4 = axes[1, 1]
    ax4.plot(np.array(l4["m_curve"]) * 100.0, l4["eta_curve"], lw=2.5, color="#059669", label=r"Rothermel $\eta_M(M_f/M_x)$")
    ax4.axvline(USFS_FUEL_MODELS["FM4"].mx_extinction * 100.0, color="#dc2626", ls="--", label="FM4 Extinction Mx = 20%")
    ax4.set_title(
        f"(d) Extinction & Barrier (No-Spot={l4['downwind_burned_without_spotting']}, Spot85={l4['downwind_burned_with_85mph_spotting']} cells)",
        fontsize=10.0,
    )
    ax4.set_xlabel("Fuel Moisture Content (%)")
    ax4.set_ylabel("Moisture Damping Coefficient eta_M")
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    l1 = test_law1_zero_wind_circle()
    l2 = test_law2_wind_ellipse_alexander()
    l3 = test_law3_upslope_asymmetry()
    l4 = test_law4_extinction_and_firebreak()

    all_laws = [l1, l2, l3, l4]
    for law in all_laws:
        status = "PASS" if law["passed"] else "FAIL"
        print(f"[{status}] {law['name']}")
        for k, v in law.items():
            if k not in ("name", "passed", "radii", "m_curve", "eta_curve"):
                print(f"   - {k}: {v}")

    out_png = str(out_dir / "physics_laws_verification.png")
    save_verification_figure(l1, l2, l3, l4, out_png)

    report = {
        "all_passed": all(law["passed"] for law in all_laws),
        "laws": [
            {k: v for k, v in law.items() if k not in ("radii", "m_curve", "eta_curve")}
            for law in all_laws
        ],
    }
    out_json = str(out_dir / "physics_laws_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {out_png}")
    print(f"Saved report: {out_json}")
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
