"""Export dimensional Rothermel (1972) + Level-Set + Albini counterfactual trajectories for docs/ 3D sandbox."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
    USFS_FUEL_MODELS,
    build_california_palisades_terrain,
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


def _build_tactical_alert(step: int, metrics: Dict[str, float], enable_intervention: bool) -> Optional[Dict[str, Any]]:
    st = metrics["surprise_st"]
    if not enable_intervention:
        return None
    if step == 1:
        return {
            "time_min": round(metrics["time_min"], 1),
            "surprise_st": round(st, 2),
            "bytes": 1420,
            "title": "System-2 Initial Dispatch (1.42 KB)",
            "msg": "GOES thermal anomaly detected NE canyon. Deploying Bulldozer_Alpha (WUI ridge) & Bravo (upper flank) ahead of Santa Ana corridor.",
        }
    if st > 1.35:
        return {
            "time_min": round(metrics["time_min"], 1),
            "surprise_st": round(st, 2),
            "bytes": 1680,
            "title": f"Surprise Wakeup S_t={st:.2f} > 1.35 (1.68 KB)",
            "msg": f"Santa Ana surge ({metrics['wind_mph']:.0f} mph) & Albini spotting detected. Holding WUI mineral-soil shield; downwind spotting watch active.",
        }
    return None


def run_scenario(
    terrain: TerrainSpec,
    enable_intervention: bool,
    steps: int = 72,
    dt_min: float = 0.8,
) -> Dict[str, Any]:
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
    if enable_intervention:
        crew_a = BulldozerCrew(
            "Bulldozer_Alpha",
            waypoints=[
                (int(0.42 * n), int(0.05 * n)),
                (int(0.58 * n), int(0.30 * n)),
                (int(0.84 * n), int(0.45 * n)),
            ],
            width_cells=2,
            speed_cells_per_step=2.4,
            start_step=1,
        )
        crew_b = BulldozerCrew(
            "Bulldozer_Bravo",
            waypoints=[
                (int(0.30 * n), int(0.28 * n)),
                (int(0.50 * n), int(0.50 * n)),
            ],
            width_cells=2,
            speed_cells_per_step=2.2,
            start_step=2,
        )
        sim.add_bulldozer_crew(crew_a)
        sim.add_bulldozer_crew(crew_b)

    frames: List[Dict[str, Any]] = []
    alert_count = 0
    for step in range(steps):
        m = sim.step()
        alert = _build_tactical_alert(step + 1, m, enable_intervention)
        if alert is not None:
            alert_count += 1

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
        },
        "frames": frames,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    out_path = repo_root / "docs" / "data" / "palisades_3d_scene.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    terrain = build_palisades_sh7_terrain(size=64)
    n = terrain.size

    # Deterministic forest tree placement outside WUI neighborhoods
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

    scen_int = run_scenario(terrain, enable_intervention=True, steps=72, dt_min=2.4)
    scen_base = run_scenario(terrain, enable_intervention=False, steps=72, dt_min=2.4)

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
            "intervention": scen_int,
            "baseline": scen_base,
        },
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported 3D web scene: {out_path} ({size_mb:.2f} MB)")
    print(f"  Forest trees: {len(forest_cells)} | WUI homes: {len(wui_cells)}")
    print(f"  Intervention summary: {scen_int['summary']}")
    print(f"  Baseline summary:     {scen_base['summary']}")


if __name__ == "__main__":
    main()
