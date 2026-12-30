"""Automated 4-law physical verification suite for ContinuousHABPhysics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydro_buoyancy_solver import (
    ContinuousHABPhysics,
    DiversionGate,
    HABInterventionSpec,
    SkimmerFleet,
    build_taihu_north_basin,
    build_uniform_open_basin,
)


def test_law1_wind_mixing_conservation() -> Dict[str, object]:
    """Law 1: Strong wind mixing submerges >85% of B_surf while conserving total biomass (<1% error)."""
    lake = build_uniform_open_basin(size=64, depth_m=2.0, closed_walls=True)
    init_surf = np.where(lake.water_mask, lake.chronic_bloom_prior, 0.0)
    init_sub = np.zeros_like(init_surf)
    sim = ContinuousHABPhysics(
        lake,
        seed=1,
        initial_surf=init_surf,
        initial_sub=init_sub,
        constant_wind=(7.5, 0.0),
        constant_temp_c=25.0,
        enable_vertical_exchange=True,
        enable_growth=False,
        enable_diffusion=True,
    )
    m0 = sim.total_biomass()
    s0 = sim.surface_biomass()
    surf_hist, sub_hist, tot_hist = [s0 / m0], [0.0], [1.0]
    for _ in range(24):
        sim.step()
        surf_hist.append(sim.surface_biomass() / m0)
        sub_hist.append(sim.subsurface_biomass() / m0)
        tot_hist.append(sim.total_biomass() / m0)

    surf_depletion_pct = float((1.0 - sim.surface_biomass() / max(1e-8, s0)) * 100.0)
    mass_rel_err_pct = float(abs(sim.total_biomass() - m0) / max(1e-8, m0) * 100.0)
    passed = (surf_depletion_pct > 85.0) and (mass_rel_err_pct < 1.0)
    return {
        "name": "Law 1: Wind-Mixing Mass Conservation & Optical Blindness",
        "passed": bool(passed),
        "surface_depletion_pct": round(surf_depletion_pct, 2),
        "mass_rel_err_pct": round(mass_rel_err_pct, 5),
        "surf_frac_trace": [round(x, 4) for x in surf_hist],
        "sub_frac_trace": [round(x, 4) for x in sub_hist],
        "tot_frac_trace": [round(x, 6) for x in tot_hist],
    }


def test_law2_buoyancy_surfacing_kinetics() -> Dict[str, object]:
    """Law 2: Calm surfacing matches exact two-compartment exponential and Q10 30C > 1.5x faster than 20C."""
    lake = build_uniform_open_basin(size=64, depth_m=2.0, closed_walls=True)
    init_sub = np.where(lake.water_mask, lake.chronic_bloom_prior, 0.0)
    init_surf = np.zeros_like(init_sub)

    traces: Dict[int, list] = {}
    analytical: Dict[int, list] = {}
    for temp_c in (20, 30):
        sim = ContinuousHABPhysics(
            lake,
            seed=2,
            initial_surf=init_surf,
            initial_sub=init_sub,
            constant_wind=(1.5, 0.0),
            constant_temp_c=float(temp_c),
            enable_vertical_exchange=True,
            enable_growth=False,
            enable_diffusion=False,
        )
        k_mix, k_buoy = sim.vertical_rates(1.5, float(temp_c))
        km = float(k_mix[32, 32])
        kb = float(k_buoy[32, 32])
        kt = km + kb
        feq = kb / (kt + 1e-12)
        m0 = sim.total_biomass()

        obs_t = [0.0]
        ana_t = [0.0]
        for h in range(1, 25):
            sim.step()
            obs_t.append(sim.surface_biomass() / m0)
            ana_t.append(feq * (1.0 - float(np.exp(-kt * h))))
        traces[temp_c] = obs_t
        analytical[temp_c] = ana_t

    rmse_20 = float(np.sqrt(np.mean((np.array(traces[20]) - np.array(analytical[20])) ** 2)) * 100.0)
    rmse_30 = float(np.sqrt(np.mean((np.array(traces[30]) - np.array(analytical[30])) ** 2)) * 100.0)
    max_rmse_pct = max(rmse_20, rmse_30)

    def _t_half(trace: list) -> float:
        for i in range(1, len(trace)):
            if trace[i] >= 0.5:
                y0, y1 = trace[i - 1], trace[i]
                return (i - 1) + (0.5 - y0) / max(1e-8, y1 - y0)
        return float(len(trace))

    t50_20 = _t_half(traces[20])
    t50_30 = _t_half(traces[30])
    accel_ratio = t50_20 / max(1e-6, t50_30)
    passed = (max_rmse_pct < 5.0) and (accel_ratio > 1.5)
    return {
        "name": "Law 2: Calm Buoyancy Surfacing Kinetics & Q10 Thermal Acceleration",
        "passed": bool(passed),
        "rmse_20c_pct": round(rmse_20, 4),
        "rmse_30c_pct": round(rmse_30, 4),
        "t50_20c_hr": round(t50_20, 3),
        "t50_30c_hr": round(t50_30, 3),
        "q10_accel_ratio": round(accel_ratio, 3),
        "trace_20c": [round(x, 4) for x in traces[20]],
        "trace_30c": [round(x, 4) for x in traces[30]],
        "ana_30c": [round(x, 4) for x in analytical[30]],
    }


def test_law3_wind_drift_and_shear_lag() -> Dict[str, object]:
    """Law 3: Surface scum drifts at ~2.5% of W10 (err <8%) while subsurface lags at ~0.32x."""
    lake = build_uniform_open_basin(size=80, depth_m=2.0, cell_size_m=250.0, closed_walls=False)
    rr, cc = np.mgrid[0:80, 0:80]
    blob = np.exp(-0.5 * (((rr - 40.0) / 5.0) ** 2 + ((cc - 24.0) / 5.0) ** 2)).astype(np.float64)
    w_east = 3.0  # m/s eastward
    hours = 36
    sim = ContinuousHABPhysics(
        lake,
        seed=3,
        initial_surf=blob.copy(),
        initial_sub=blob.copy(),
        constant_wind=(w_east, 0.0),
        constant_temp_c=25.0,
        enable_vertical_exchange=False,
        enable_growth=False,
        enable_diffusion=False,
    )
    r0_s, c0_s = sim.centroid_rc("surf")
    r0_b, c0_b = sim.centroid_rc("sub")
    cs_trace, cb_trace = [0.0], [0.0]
    for _ in range(hours):
        sim.step()
        cs_trace.append((sim.centroid_rc("surf")[1] - c0_s) * lake.cell_size_m / 1000.0)
        cb_trace.append((sim.centroid_rc("sub")[1] - c0_b) * lake.cell_size_m / 1000.0)

    dx_surf_m = (sim.centroid_rc("surf")[1] - c0_s) * lake.cell_size_m
    dx_sub_m = (sim.centroid_rc("sub")[1] - c0_b) * lake.cell_size_m
    u_surf_obs = dx_surf_m / (hours * 3600.0)
    u_sub_obs = dx_sub_m / (hours * 3600.0)
    drift_ratio_surf = u_surf_obs / w_east
    target_ratio = sim.params.alpha_surf_wind
    rel_err_pct = float(abs(drift_ratio_surf - target_ratio) / target_ratio * 100.0)
    shear_lag = u_sub_obs / max(1e-8, u_surf_obs)
    passed = (rel_err_pct < 8.0) and (0.22 <= shear_lag <= 0.42)
    return {
        "name": "Law 3: Wind-Driven Drift Ratio (2.5% W10) & Vertical Shear Lag",
        "passed": bool(passed),
        "drift_ratio_pct_of_w10": round(drift_ratio_surf * 100.0, 3),
        "target_ratio_pct_of_w10": round(target_ratio * 100.0, 3),
        "rel_err_pct": round(rel_err_pct, 3),
        "subsurface_lag_ratio": round(shear_lag, 3),
        "surf_km_trace": [round(x, 3) for x in cs_trace],
        "sub_km_trace": [round(x, 3) for x in cb_trace],
    }


def test_law4_intervention_monotonicity() -> Dict[str, object]:
    """Law 4: On Taihu crisis scenario, Skimmer+Boom+Diversion strictly cuts intake exposure & biomass."""
    lake = build_taihu_north_basin(size=64)
    total_hours = 96

    ctrl = ContinuousHABPhysics(lake, seed=42, wind_drop_hour=30, wind_dir_deg_east_ccw=42.0)
    ctrl_exp = [0.0]
    for _ in range(total_hours):
        ctrl.step()
        ctrl_exp.append(ctrl.cumulative_intake_exposure)

    trt = ContinuousHABPhysics(lake, seed=42, wind_drop_hour=30, wind_dir_deg_east_ccw=42.0)
    skimmer = SkimmerFleet(
        name="Taihu_PreSurfacing_Fleet",
        waypoints=[(33, 31), (26, 39), (20, 44), (24, 50), (17, 46)],
        radius_cells=3.2,
        speed_cells_per_hr=1.5,
        surf_removal_frac_hr=0.72,
        sub_removal_frac_hr=0.45,
        start_hour=28,
    )
    rr, cc = np.mgrid[0:64, 0:64]
    boom_line = (np.abs((rr + cc) - 66) <= 1.2) & (rr >= 12) & (rr <= 32) & (cc >= 36) & (cc <= 54)
    diversion = DiversionGate(
        name="Yangtze_Taihu_Flushing",
        origin_rc=lake.diversion_origin_rc,
        dir_en=lake.diversion_dir_en,
        peak_speed_ms=0.22,
        plume_radius_cells=9.5,
        dilution_rate_hr=0.045,
        start_hour=28,
    )
    trt.schedule_intervention(
        HABInterventionSpec(
            name="Skimmer_Boom_Diversion",
            mode="targeted_pre_surfacing",
            skimmer=skimmer,
            boom_mask=boom_line.astype(np.float32),
            diversion=diversion,
            issued_hour=26,
            lead_time_hours=2,
        )
    )
    trt_exp = [0.0]
    for _ in range(total_hours):
        trt.step()
        trt_exp.append(trt.cumulative_intake_exposure)

    m_ctrl = ctrl.get_metrics()
    m_trt = trt.get_metrics()
    non_negative = bool(np.min(trt.B_surf) >= 0.0 and np.min(trt.B_sub) >= 0.0)
    peak_reduced = m_trt["peak_intake_scum"] < m_ctrl["peak_intake_scum"]
    cum_reduced = m_trt["cumulative_intake_exposure"] < m_ctrl["cumulative_intake_exposure"]
    bio_reduced = m_trt["total_biomass"] < m_ctrl["total_biomass"]
    net_improved = m_trt["net_intake_protection_pct"] > m_ctrl["net_intake_protection_pct"]
    passed = non_negative and peak_reduced and cum_reduced and bio_reduced and net_improved
    reduction_pct = (
        (m_ctrl["cumulative_intake_exposure"] - m_trt["cumulative_intake_exposure"])
        / max(1e-8, m_ctrl["cumulative_intake_exposure"])
        * 100.0
    )
    return {
        "name": "Law 4: Intervention Monotonicity & Mass Non-Creation (Taihu 96h)",
        "passed": bool(passed),
        "non_negative": non_negative,
        "ctrl_peak_intake": m_ctrl["peak_intake_scum"],
        "trt_peak_intake": m_trt["peak_intake_scum"],
        "ctrl_cum_intake": m_ctrl["cumulative_intake_exposure"],
        "trt_cum_intake": m_trt["cumulative_intake_exposure"],
        "intake_exposure_reduction_pct": round(reduction_pct, 2),
        "ctrl_net_prot_pct": m_ctrl["net_intake_protection_pct"],
        "trt_net_prot_pct": m_trt["net_intake_protection_pct"],
        "ctrl_exp_trace": [round(x, 4) for x in ctrl_exp],
        "trt_exp_trace": [round(x, 4) for x in trt_exp],
    }


def save_plot(results: Dict[str, Dict[str, object]], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=150)

    # Panel 1: Law 1
    r1 = results["law1"]
    ax = axes[0, 0]
    hrs = np.arange(len(r1["surf_frac_trace"]))
    ax.plot(hrs, r1["surf_frac_trace"], label="B_surf / M0 (Optical FAI)", color="#e67e22", linewidth=2.2)
    ax.plot(hrs, r1["sub_frac_trace"], label="B_sub / M0 (Hidden Column)", color="#2980b9", linewidth=2.2)
    ax.plot(hrs, r1["tot_frac_trace"], "--", label="Total (B_surf+B_sub) / M0", color="#16a085", linewidth=2.0)
    ax.set_title(f"Law 1: Wind Mixing (Err={r1['mass_rel_err_pct']:.4f}%, Depl={r1['surface_depletion_pct']:.1f}%)")
    ax.set_xlabel("Hours (W10 = 7.5 m/s)")
    ax.set_ylabel("Biomass Fraction")
    ax.set_ylim(-0.04, 1.12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Law 2
    r2 = results["law2"]
    ax = axes[0, 1]
    hrs2 = np.arange(len(r2["trace_30c"]))
    ax.plot(hrs2, r2["trace_30c"], "o-", markersize=3, color="#c0392b", label=f"PDE 30C (t50={r2['t50_30c_hr']:.1f}h)")
    ax.plot(hrs2, r2["ana_30c"], "--", color="#2c3e50", linewidth=1.6, label="Analytical 30C")
    ax.plot(hrs2, r2["trace_20c"], "s-", markersize=3, color="#3498db", label=f"PDE 20C (t50={r2['t50_20c_hr']:.1f}h)")
    ax.set_title(f"Law 2: Q10 Surfacing (Accel={r2['q10_accel_ratio']:.2f}x, RMSE={max(r2['rmse_20c_pct'], r2['rmse_30c_pct']):.3f}%)")
    ax.set_xlabel("Hours (Calm W10 = 1.5 m/s)")
    ax.set_ylabel("Surface Biomass Fraction")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Law 3
    r3 = results["law3"]
    ax = axes[1, 0]
    hrs3 = np.arange(len(r3["surf_km_trace"]))
    ax.plot(hrs3, r3["surf_km_trace"], color="#27ae60", linewidth=2.2, label=f"Surface ({r3['drift_ratio_pct_of_w10']:.2f}% W10)")
    ax.plot(hrs3, r3["sub_km_trace"], color="#8e44ad", linewidth=2.2, label=f"Subsurface ({r3['subsurface_lag_ratio']:.2f}x surf)")
    ax.set_title(f"Law 3: Drift Ratio & Shear Lag (Err={r3['rel_err_pct']:.2f}%)")
    ax.set_xlabel("Hours (Steady W10 = 3.0 m/s)")
    ax.set_ylabel("Centroid Displacement (km)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Law 4
    r4 = results["law4"]
    ax = axes[1, 1]
    hrs4 = np.arange(len(r4["ctrl_exp_trace"]))
    ax.plot(hrs4, r4["ctrl_exp_trace"], color="#e74c3c", linewidth=2.2, label=f"No Intervention (Net={r4['ctrl_net_prot_pct']:.1f}%)")
    ax.plot(hrs4, r4["trt_exp_trace"], color="#16a085", linewidth=2.2, label=f"Skimmer+Boom+Flush (Net={r4['trt_net_prot_pct']:.1f}%)")
    ax.axvline(30, color="#7f8c8d", linestyle=":", label="Wind Drop (30h)")
    ax.set_title(f"Law 4: Intake Exposure Reduction ({r4['intake_exposure_reduction_pct']:.1f}%)")
    ax.set_xlabel("Hours (Taihu 96h Crisis)")
    ax.set_ylabel("Cumulative Intake Exposure")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    os.makedirs(out_dir, exist_ok=True)

    results = {
        "law1": test_law1_wind_mixing_conservation(),
        "law2": test_law2_buoyancy_surfacing_kinetics(),
        "law3": test_law3_wind_drift_and_shear_lag(),
        "law4": test_law4_intervention_monotonicity(),
    }
    n_pass = sum(1 for v in results.values() if v["passed"])
    all_passed = n_pass == 4

    report = {
        "suite": "SatHAB-WM Continuous Two-Layer Hydro-Buoyancy PDE Verification",
        "passed_count": n_pass,
        "total_laws": 4,
        "all_passed": all_passed,
        "laws": {
            k: {mk: mv for mk, mv in v.items() if not mk.endswith("_trace") and not mk.startswith("trace_") and not mk.startswith("ana_")}
            for k, v in results.items()
        },
    }
    report_path = out_dir / "hab_physics_laws_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    png_path = out_dir / "hab_physics_laws_verification.png"
    save_plot(results, png_path)

    print(f"\n=== SatHAB-WM Physics Laws Verification: {n_pass}/4 PASSED ===")
    for k, v in results.items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  [{status}] {v['name']}")
    print(f"Report: {report_path}")
    print(f"Plot:   {png_path}\n")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
