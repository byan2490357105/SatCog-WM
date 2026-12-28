"""Cloud RViz-style 3D Visualizer powered by Rerun (rerun-sdk) for ContinuousWildfirePhysics."""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Tuple
import numpy as np

from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
)
from export_web_3d_scene import build_palisades_sh7_terrain


def compute_terrain_vertex_colors(sim: ContinuousWildfirePhysics) -> np.ndarray:
    """Map continuous temperature/state/WUI/firebreak fields to RGB uint8 vertex colors."""
    n = sim.n
    rgb = np.zeros((n, n, 3), dtype=np.float32)

    # Base terrain: chaparral green modulated by elevation.
    elev_norm = (sim.terrain.elevation_m - sim.terrain.elevation_m.min()) / (
        sim.terrain.elevation_m.max() - sim.terrain.elevation_m.min() + 1e-6
    )
    rgb[:, :, 0] = 0.24 + 0.16 * elev_norm
    rgb[:, :, 1] = 0.42 + 0.18 * elev_norm
    rgb[:, :, 2] = 0.20 + 0.10 * elev_norm

    # WUI neighborhoods in cool slate-blue.
    wui = sim.terrain.wui_mask
    rgb[wui] = np.array([0.45, 0.58, 0.72], dtype=np.float32)

    # Preheating glow (warm amber).
    pre = sim.state == sim.STATE_PREHEATING
    rgb[pre] = np.array([0.85, 0.52, 0.12], dtype=np.float32)

    # Active flame (orange -> bright yellow core by temperature).
    act = sim.state == sim.STATE_ACTIVE
    heat = np.clip((sim.temp_k - 600.0) / 550.0, 0.0, 1.0)
    rgb[act, 0] = 1.0
    rgb[act, 1] = 0.25 + 0.70 * heat[act]
    rgb[act, 2] = 0.05 + 0.25 * heat[act]

    # Smoldering & charred scar.
    smol = sim.state == sim.STATE_SMOLDERING
    rgb[smol] = np.array([0.38, 0.14, 0.08], dtype=np.float32)
    char = sim.state == sim.STATE_CHARRED
    rgb[char] = np.array([0.14, 0.13, 0.13], dtype=np.float32)

    # Excavated mineral-soil firebreak trench (crisp light tan).
    fb = sim.state == sim.STATE_FIREBREAK
    rgb[fb] = np.array([0.88, 0.80, 0.56], dtype=np.float32)

    return np.clip(rgb.reshape(-1, 3) * 255.0, 0, 255).astype(np.uint8)


def build_grid_mesh(elev_m: np.ndarray, cell_size_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build triangulated 3D terrain mesh vertices (N*N, 3) and triangle indices."""
    n = elev_m.shape[0]
    rr, cc = np.mgrid[0:n, 0:n]
    verts = np.stack(
        [
            cc.ravel() * cell_size_m,
            (n - 1 - rr.ravel()) * cell_size_m,
            elev_m.ravel() * 2.2,  # Vertical exaggeration for clear 3D relief
        ],
        axis=1,
    ).astype(np.float32)

    idx_grid = np.arange(n * n).reshape(n, n)
    v00 = idx_grid[:-1, :-1].ravel()
    v01 = idx_grid[:-1, 1:].ravel()
    v10 = idx_grid[1:, :-1].ravel()
    v11 = idx_grid[1:, 1:].ravel()
    t1 = np.stack([v00, v10, v01], axis=1)
    t2 = np.stack([v01, v10, v11], axis=1)
    tris = np.concatenate([t1, t2], axis=0).astype(np.uint32)
    return verts, tris


def _set_sim_time(rr: Any, seconds: float) -> None:
    """Version-safe Rerun timeline helper (0.19-0.24+ compatible)."""
    if hasattr(rr, "set_time"):
        rr.set_time("sim_time", duration=seconds)
    else:
        rr.set_time_seconds("sim_time", seconds)


def _log_scalar(rr: Any, path: str, value: float) -> None:
    """Version-safe Rerun scalar helper (rr.Scalars in newer SDKs, rr.Scalar in older)."""
    if hasattr(rr, "Scalars"):
        rr.log(path, rr.Scalars(value))
    else:
        rr.log(path, rr.Scalar(value))


def run_rerun_simulation(
    mode: str = "save",
    out: str = "outputs/palisades_3d.rrd",
    steps: int = 72,
    size: int = 64,
    dt_min: float = 2.4,
    seed: int = 42,
    enable_bulldozers: bool = True,
    log_stride: int = 2,
    width: int = 1000,
    height: int = 680,
) -> Dict[str, Any]:
    """Run ContinuousWildfirePhysics (SH7) and stream 3D scene + telemetry to Rerun (serve, save, or notebook)."""
    import rerun as rr

    if mode not in ("serve", "save", "notebook"):
        raise ValueError(f"Unsupported mode: {mode}")

    rr.init("SatFire_WM_3D_Physics", spawn=(mode == "serve"))
    if mode == "save":
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        rr.save(out)

    terrain = build_palisades_sh7_terrain(size=size)
    n = terrain.size
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=dt_min,
        seed=seed,
        fuel_model=terrain.fuel_model,
        ignition_rc=(int(0.18 * n), int(0.72 * n)),
        ignition_radius_m=320.0,
        enable_spotting=True,
    )

    if enable_bulldozers:
        scale = n / 64.0
        sim.add_bulldozer_crew(
            BulldozerCrew(
                "Bulldozer_Alpha",
                waypoints=[(int(12 * scale), int(28 * scale)), (int(24 * scale), int(40 * scale)), (int(34 * scale), int(48 * scale))],
                width_cells=1,
                speed_cells_per_step=2.5 * scale,
                start_step=1,
            )
        )
        sim.add_bulldozer_crew(
            BulldozerCrew(
                "Bulldozer_Bravo",
                waypoints=[(int(20 * scale), int(18 * scale)), (int(28 * scale), int(28 * scale)), (int(38 * scale), int(38 * scale))],
                width_cells=1,
                speed_cells_per_step=2.4 * scale,
                start_step=2,
            )
        )
        sim.add_bulldozer_crew(
            BulldozerCrew(
                "Bulldozer_Charlie",
                waypoints=[(int(26 * scale), int(12 * scale)), (int(34 * scale), int(24 * scale)), (int(44 * scale), int(34 * scale))],
                width_cells=2,
                speed_cells_per_step=2.6 * scale,
                start_step=14,
            )
        )

    verts, tris = build_grid_mesh(terrain.elevation_m, terrain.cell_size_m)
    cs = terrain.cell_size_m
    stride = max(1, log_stride) if mode == "notebook" else 1
    use_partial_colors = hasattr(rr.Mesh3D, "from_fields")

    if use_partial_colors:
        rr.log("world/terrain", rr.Mesh3D(vertex_positions=verts, triangle_indices=tris), static=True)

    metrics: Dict[str, Any] = {}
    for step_idx in range(steps):
        metrics = sim.step()
        if step_idx % stride != 0 and step_idx != steps - 1:
            continue

        _set_sim_time(rr, metrics["time_min"] * 60.0)
        colors = compute_terrain_vertex_colors(sim)
        if use_partial_colors:
            rr.log("world/terrain", rr.Mesh3D.from_fields(vertex_colors=colors))
        else:
            rr.log("world/terrain", rr.Mesh3D(vertex_positions=verts, triangle_indices=tris, vertex_colors=colors))

        # Log bulldozers
        dozer_pts = []
        for c in sim.crews:
            dr, dc = c.current_pos
            dz = float(terrain.elevation_m[dr, dc]) * 2.2 + 80.0
            dozer_pts.append([dc * cs, (n - 1 - dr) * cs, dz])
        if dozer_pts:
            rr.log("world/bulldozers", rr.Points3D(dozer_pts, radii=220.0, colors=[[0, 230, 255]]))

        # Log 3D spotting embers
        if sim.embers:
            e_pts = [[e.c * cs, (n - 1 - e.r) * cs, e.z_m * 2.2] for e in sim.embers[:80]]
            rr.log("world/spotting_embers", rr.Points3D(e_pts, radii=110.0, colors=[[255, 220, 40]]))

        # Log 3D smoke plume
        if sim.smoke_parcels:
            s_pts = [[p.c * cs, (n - 1 - p.r) * cs, p.z_m * 2.2] for p in sim.smoke_parcels[:120]]
            rr.log("world/smoke_plume", rr.Points3D(s_pts, radii=260.0, colors=[[180, 185, 195]]))

        # Log coarse GOES 2 km thermal observation + telemetry scalars
        goes_u8 = np.clip(sim.last_goes_8x8 * 255.0, 0, 255).astype(np.uint8)
        rr.log("sensors/goes_2km_thermal", rr.Image(goes_u8))
        _log_scalar(rr, "telemetry/wui_protected_pct", float(metrics["wui_protected_pct"]))
        _log_scalar(rr, "telemetry/wind_mph", float(metrics["wind_mph"]))
        _log_scalar(rr, "telemetry/firebreak_progress_pct", float(metrics["firebreak_progress_pct"]))
        _log_scalar(rr, "telemetry/surprise_St", float(metrics["surprise_st"]))

    if mode == "notebook":
        rr.notebook_show(width=width, height=height)

    print(f"Rerun 3D stream finished ({steps} steps, stride={stride}, mode={mode}).")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerun 3D Cloud RViz Visualizer for SatFire-WM")
    parser.add_argument("--mode", choices=["serve", "save", "notebook"], default="save")
    parser.add_argument("--out", type=str, default="outputs/palisades_3d.rrd")
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--no-bulldozers", action="store_true", help="Disable dynamic bulldozer firebreak crews")
    args = parser.parse_args()

    run_rerun_simulation(
        mode=args.mode,
        out=args.out,
        steps=args.steps,
        size=args.size,
        enable_bulldozers=not args.no_bulldozers,
    )


if __name__ == "__main__":
    main()
