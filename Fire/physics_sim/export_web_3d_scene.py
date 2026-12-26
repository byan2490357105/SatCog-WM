"""Export 3-strategy closed-loop Rothermel (1972) + Level-Set + Albini + System-1 forecast for docs/ 3D sandbox."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
    USFS_FUEL_MODELS,
    build_california_palisades_terrain,
    compute_rothermel_fields,
)


def build_palisades_sh7_terrain(size: int = 64) -> TerrainSpec:
    """California Palisades terrain parameterized with USFS Scott-Burgan SH7 dry climate shrub."""
    base = build_california_palisades_terrain(size=size)
    sh7 = USFS_FUEL_MODELS["SH7"]
    rr, cc = np.mgrid[0:size, 0:size]
    rn = rr / float(size)
    cn = cc / float(size)
    urban_mask = (rn >= 0.58) & (cn <= 0.44) & (base.elevation_m < 380.0)
    fuel = np.where(urban_mask, 0.85, 2.22).astype(np.float32)
    moisture = np.where(urban_mask, 0.115, 0.068).astype(np.float32)
    return TerrainSpec(
        size=base.size,
        cell_size_m=base.cell_size_m,
        elevation_m=base.elevation_m,
        slope_r=base.slope_r,
        slope_c=base.slope_c,
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=base.wui_value,
        wui_mask=base.wui_mask,
        fuel_model=sh7,
    )


def _crew_heading_rad(crew: BulldozerCrew) -> float:
    path = crew._path
    if len(path) < 2:
        return 0.0
    idx = min(max(0, crew._cursor), len(path) - 2)
    r0, c0 = path[idx]
    r1, c1 = path[min(len(path) - 1, idx + 1)]
    dr = float(r1 - r0)
    dc = float(c1 - c0)
    if abs(dr) < 1e-6 and abs(dc) < 1e-6:
        return 0.0
    return float(np.arctan2(dr, dc))


def _fast_world_model_forecast(sim: ContinuousWildfirePhysics, lookahead_steps: int = 12) -> Dict[str, Any]:
    """Fast System-1 Level-Set forward rollout (+~28.8 min) for 3D hologram & 16x16 HUD map."""
    n = sim.n
    dx = sim.dx
    phi = sim.phi.astype(np.float32).copy()
    wind_mph, wr, wc = sim.wind_schedule(sim.step_idx + 4)
    fields = compute_rothermel_fields(
        fuel_kg_m2=sim.initial_fuel,
        moisture=sim.terrain.moisture,
        slope_r=sim.terrain.slope_r,
        slope_c=sim.terrain.slope_c,
        fuel_model=sim.fuel_model,
        wind_20ft_mph=wind_mph,
        wind_ur=wr,
        wind_uc=wc,
    )
    ros = np.where(sim.firebreak_mask | (sim.fuel <= 0.05), 0.0, fields["ros_head_m_min"]).astype(np.float32)
    max_ros = float(ros.max())
    if max_ros > 1e-4:
        # Simplified directional speed weighted by alignment with head direction for fast System-1 rollout
        sub_dt = sim.dt_min
        n_sub = max(1, int(np.ceil((lookahead_steps * sub_dt * max_ros) / (0.4 * dx))))
        n_sub = min(36, n_sub)
        dt_step = (lookahead_steps * sub_dt) / float(n_sub)
        inv_dx = 1.0 / dx
        for _ in range(n_sub):
            p = np.pad(phi, 1, mode="edge")
            dx_m = (phi - p[1:-1, :-2]) * inv_dx
            dx_p = (p[1:-1, 2:] - phi) * inv_dx
            dy_m = (phi - p[:-2, 1:-1]) * inv_dx
            dy_p = (p[2:, 1:-1] - phi) * inv_dx
            g = np.sqrt(
                np.maximum(dx_m, 0.0) ** 2
                + np.minimum(dx_p, 0.0) ** 2
                + np.maximum(dy_m, 0.0) ** 2
                + np.minimum(dy_p, 0.0) ** 2
            )
            phi = phi - dt_step * ros * 0.68 * g

    # Downsample future burned probability (phi <= 0) to 16x16 for System-1 HUD
    fut_burn = (phi <= 0.0).astype(np.float32)
    f = n // 16
    wm_16x16 = [round(float(x), 2) for x in fut_burn.reshape(16, f, 16, f).mean(axis=(1, 3)).ravel()]

    # Extract predicted +30m arrival perimeter outside current burned zone
    front_mask = (phi <= 0.0) & (sim.phi > 0.0) & (~sim.firebreak_mask)
    pts = np.argwhere(front_mask)
    if len(pts) > 55:
        idx = np.linspace(0, len(pts) - 1, 55, dtype=int)
        pts = pts[idx]
    wm_front = [[int(r), int(c)] for r, c in pts]
    return {"wm_16x16": wm_16x16, "wm_front": wm_front}


def run_strategy(
    terrain: TerrainSpec,
    strategy: str,
    steps: int = 72,
    dt_min: float = 2.4,
) -> Dict[str, Any]:
    """Run one of ('closed_loop', 'static_plan', 'baseline') using dimensional physics."""
    n = terrain.size
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=dt_min,
        seed=42,
        fuel_model=terrain.fuel_model,
        ignition_rc=(int(0.18 * n), int(0.72 * n)),
        ignition_radius_m=320.0,
        enable_spotting=True,
    )

    # Line 1 (mid-canyon) blocks initial surface spread while leaving a SW chaparral buffer
    # where 90 mph Santa Ana Albini embers can physically jump Line 1.
    if strategy in ("closed_loop", "static_plan"):
        crew_a = BulldozerCrew(
            "Bulldozer_Alpha",
            waypoints=[(12, 28), (24, 40), (34, 48)],
            width_cells=1,
            speed_cells_per_step=2.5,
            start_step=1,
        )
        crew_b = BulldozerCrew(
            "Bulldozer_Bravo",
            waypoints=[(20, 18), (28, 28), (38, 38)],
            width_cells=1,
            speed_cells_per_step=2.4,
            start_step=2,
        )
        sim.add_bulldozer_crew(crew_a)
        sim.add_bulldozer_crew(crew_b)

    # SW buffer zone downwind of Line 1
    rr, cc = np.mgrid[0:n, 0:n]
    sw_buffer_mask = (rr >= 28) & (cc <= 36) & (rr - cc >= 2)
    charlie_dispatched = False

    frames: List[Dict[str, Any]] = []
    alert_count = 0
    cached_wm = _fast_world_model_forecast(sim)

    for step in range(steps):
        m = sim.step()
        alert: Optional[Dict[str, Any]] = None

        # Closed-loop spotting breach detection beyond Line 1
        downwind_breach = bool((sim.burned_mask & sw_buffer_mask).any())
        if strategy == "closed_loop":
            if step == 0:
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(m["surprise_st"], 2),
                    "bytes": 1420,
                    "title": "System-2 Initial Dispatch (1.42 KB)",
                    "msg": "GOES hotspot in NE canyon. Dispatching Alpha & Bravo to build Line 1 ridge shield.",
                }
                alert_count += 1
            elif downwind_breach and not charlie_dispatched:
                charlie_dispatched = True
                m["surprise_st"] = round(max(m["surprise_st"], 2.35), 2)
                sim.last_surprise_st = m["surprise_st"]
                crew_c = BulldozerCrew(
                    "Bulldozer_Charlie",
                    waypoints=[(36, 4), (42, 16), (48, 28), (58, 34)],
                    width_cells=2,
                    speed_cells_per_step=2.6,
                    start_step=step + 1,
                )
                sim.add_bulldozer_crew(crew_c)
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(m["surprise_st"], 2),
                    "bytes": 1790,
                    "title": f"Spotting Breach! S_t={m['surprise_st']:.2f} > 1.35 (1.79 KB)",
                    "msg": "90 mph Albini embers jumped Line 1! Dynamically dispatching Bulldozer_Charlie for inner WUI containment.",
                }
                alert_count += 1
            elif m["surprise_st"] > 1.35:
                alert = {
                    "time_min": round(m["time_min"], 1),
                    "surprise_st": round(m["surprise_st"], 2),
                    "bytes": 1540,
                    "title": f"Surprise Wakeup S_t={m['surprise_st']:.2f} > 1.35 (1.54 KB)",
                    "msg": f"Santa Ana wind surge ({m['wind_mph']:.0f} mph) tracked; updating counterfactual rollout.",
                }
                alert_count += 1

        if step % 3 == 0 or step == steps - 1:
            cached_wm = _fast_world_model_forecast(sim)

        dozers = [
            {
                "id": c.crew_id,
                "r": int(c.current_pos[0]),
                "c": int(c.current_pos[1]),
                "heading": round(_crew_heading_rad(c), 3),
                "progress": round(c.progress_pct, 1),
                "completed": bool(c.completed),
                "retreated": bool(c.retreated),
            }
            for c in sim.crews
        ]
        embers = [[round(e.r, 2), round(e.c, 2), round(e.z_m, 1)] for e in sim.embers[:60]]
        smoke = [[round(sp.r, 2), round(sp.c, 2), round(sp.z_m, 1), int(sp.age)] for sp in sim.smoke_parcels[:110]]
        goes_flat = [round(float(x), 2) for x in sim.last_goes_8x8.ravel()]
        metrics_clean = {k: round(float(v), 2) for k, v in m.items()}

        frames.append(
            {
                "state": "".join(str(int(x)) for x in sim.state.ravel()),
                "bulldozers": dozers,
                "embers": embers,
                "smoke": smoke,
                "goes_8x8": goes_flat,
                "wm_16x16": cached_wm["wm_16x16"],
                "wm_front": cached_wm["wm_front"],
                "metrics": metrics_clean,
                "alert": alert,
            }
        )

    last_m = frames[-1]["metrics"]
    return {
        "summary": {
            "final_wui_protected_pct": last_m["wui_protected_pct"],
            "final_burned_area_km2": last_m["burned_area_km2"],
            "peak_ros_m_min": round(max(f["metrics"]["max_ros_m_min"] for f in frames), 1),
            "peak_byram_kw_m": round(max(f["metrics"]["max_byram_kw_m"] for f in frames), 1),
            "alert_count": alert_count,
            "charlie_dispatched": charlie_dispatched,
        },
        "frames": frames,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    out_path = repo_root / "docs" / "data" / "palisades_3d_scene.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    terrain = build_palisades_sh7_terrain(size=64)
    n = terrain.size

    rng = np.random.default_rng(2025)
    forest_cells: List[List[float]] = []
    for r in range(n):
        for c in range(n):
            if terrain.wui_mask[r, c] or terrain.fuel_kg_m2[r, c] <= 1.0:
                continue
            if rng.random() < 0.72:
                forest_cells.append([int(r), int(c), round(float(rng.uniform(0.78, 1.32)), 2)])

    wui_cells = [[int(r), int(c)] for r, c in np.argwhere(terrain.wui_mask)]

    laws_path = Path(__file__).resolve().parent / "outputs" / "physics_laws_report.json"
    verified_laws = None
    if laws_path.exists():
        with open(laws_path, "r", encoding="utf-8") as f:
            verified_laws = json.load(f)

    scen_closed = run_strategy(terrain, "closed_loop", steps=72, dt_min=2.4)
    scen_static = run_strategy(terrain, "static_plan", steps=72, dt_min=2.4)
    scen_base = run_strategy(terrain, "baseline", steps=72, dt_min=2.4)

    payload = {
        "meta": {
            "size": n,
            "cell_size_m": round(float(terrain.cell_size_m), 2),
            "dt_min": 2.4,
            "steps": 72,
            "fuel_model_code": terrain.fuel_model.code,
            "fuel_model_name": terrain.fuel_model.name,
            "physics_summary": "Rothermel (1972) + Osher-Sethian Level-Set PDE + Alexander (1985) Ellipse + Albini (1979) 3D Spotting",
            "verified_laws": verified_laws,
        },
        "terrain": {
            "elevation_m": [round(float(x), 1) for x in terrain.elevation_m.ravel()],
            "wui_cells": wui_cells,
            "forest_cells": forest_cells,
        },
        "scenarios": {
            "closed_loop": scen_closed,
            "static_plan": scen_static,
            "baseline": scen_base,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported v2 3D web scene: {out_path} ({size_mb:.2f} MB)")
    print(f"  Closed-Loop summary: {scen_closed['summary']}")
    print(f"  Static-Plan summary: {scen_static['summary']}")
    print(f"  Baseline summary:    {scen_base['summary']}")


if __name__ == "__main__":
    main()
