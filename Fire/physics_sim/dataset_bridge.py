"""Bridge between real WildfireSpreadTS terrain, ContinuousWildfirePhysics, and neural_wm .npz."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.ndimage import zoom

from export_web_3d_scene import build_palisades_sh7_terrain
from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
)


def load_wildfirespreadts_terrain(path: str, target_size: int = 96) -> TerrainSpec:
    """Load real 375m DEM, slope & vegetation/fuel from a WildfireSpreadTS .tif/.h5/.npz file."""
    p = Path(path)
    if p.suffix == ".tif":
        import rasterio

        with rasterio.open(p) as src:
            frame0 = np.nan_to_num(src.read().astype(np.float32), nan=0.0)
    elif p.suffix == ".npz":
        arr = np.load(p)["data"]  # (T, 23, H, W)
        frame0 = np.nan_to_num(arr[0], nan=0.0).astype(np.float32)
    else:
        import h5py

        with h5py.File(p, "r") as f:
            key = list(f.keys())[0]
            arr = f[key][:]
        frame0 = np.nan_to_num(arr[0], nan=0.0).astype(np.float32)

    h, w = frame0.shape[-2:]
    scale_h = target_size / float(h)
    scale_w = target_size / float(w)

    # Official WildfireSpreadTS 23-channel indices: ch3=NDVI, ch14=Elevation.
    ch_ndvi = 3 if frame0.shape[0] > 3 else 0
    ch_elev = 14 if frame0.shape[0] > 14 else min(12, frame0.shape[0] - 1)
    ndvi_raw = zoom(frame0[ch_ndvi], (scale_h, scale_w), order=1)
    if ndvi_raw.max() > 2.0:
        ndvi_raw = ndvi_raw / 10000.0
    elev_raw = zoom(frame0[ch_elev], (scale_h, scale_w), order=1)
    elev_m = np.clip((elev_raw - elev_raw.min()) / (elev_raw.max() - elev_raw.min() + 1e-6) * 800.0 + 40.0, 20.0, 900.0)

    cell_size_m = (h * 375.0) / float(target_size)
    grad_r, grad_c = np.gradient(elev_m, cell_size_m)
    fuel = np.clip(0.8 + 1.8 * np.clip(ndvi_raw, 0.0, 1.0), 0.35, 3.0).astype(np.float32)
    moisture = np.full((target_size, target_size), 0.08, dtype=np.float32)

    # Proxy WUI value concentrated in lower-elevation flat margins.
    wui_raw = np.clip(1.0 - elev_m / 600.0, 0.0, 1.0) ** 2
    wui_val = (wui_raw / (wui_raw.sum() + 1e-8)).astype(np.float32)
    return TerrainSpec(
        size=target_size,
        cell_size_m=cell_size_m,
        elevation_m=elev_m.astype(np.float32),
        slope_r=grad_r.astype(np.float32),
        slope_c=grad_c.astype(np.float32),
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=wui_val,
        wui_mask=wui_raw > 0.45,
    )


def terrain_to_static_ctx(terrain: TerrainSpec) -> np.ndarray:
    """Convert a 64x64 TerrainSpec into normalized (5, 64, 64) static_ctx for SatFireJEPAWorldModel."""
    fuel = (terrain.fuel_kg_m2 / 3.0).astype(np.float32)
    elev = (terrain.elevation_m / 1000.0).astype(np.float32)
    sr = np.clip(terrain.slope_r, -1.0, 1.0).astype(np.float32)
    sc = np.clip(terrain.slope_c, -1.0, 1.0).astype(np.float32)
    wui = (terrain.wui_value / (float(terrain.wui_value.max()) + 1e-8)).astype(np.float32)
    return np.stack([fuel, elev, sr, sc, wui], axis=0)


def _run_sim_episode(
    terrain: TerrainSpec,
    seq_len: int,
    steps_per_frame: int,
    seed: int,
    ignition_rc: tuple[int, int],
    crews: list[BulldozerCrew],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=2.4,
        seed=seed,
        fuel_model=terrain.fuel_model,
        ignition_rc=ignition_rc,
        ignition_radius_m=320.0,
        enable_spotting=True,
    )
    for crew in crews:
        sim.add_bulldozer_crew(crew)

    goes_ep = np.zeros((seq_len, 1, 8, 8), dtype=np.float32)
    smoke_ep = np.zeros((seq_len, 1, 8, 8), dtype=np.float32)
    action_ep = np.zeros((seq_len, 2, 64, 64), dtype=np.float32)
    wind_ep = np.zeros((seq_len, 3), dtype=np.float32)
    active_ep = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)
    burned_ep = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)

    for t in range(seq_len):
        for _ in range(steps_per_frame):
            sim.step()
        wind_mph, wr, wc = sim.wind_schedule(sim.step_idx)
        goes_ep[t, 0] = sim.last_goes_8x8
        smoke_ep[t, 0] = sim.last_smoke_8x8
        action_ep[t, 0] = sim.firebreak_mask.astype(np.float32)
        action_ep[t, 1] = sim.firebreak_mask.astype(np.float32) * 0.5
        wind_ep[t] = np.array([wind_mph / 100.0, wr, wc], dtype=np.float32)
        active_ep[t, 0] = (sim.state == sim.STATE_ACTIVE).astype(np.float32)
        burned_ep[t, 0] = sim.burned_mask.astype(np.float32)
    return goes_ep, smoke_ep, action_ep, wind_ep, active_ep, burned_ep


def export_neural_wm_dataset(
    out_path: str,
    num_episodes: int = 8,
    seq_len: int = 12,
    steps_per_frame: int = 5,
    seed: int = 42,
    real_terrain_path: Optional[str] = None,
    paired: bool = False,
) -> None:
    """Export continuous Rothermel (SH7) + bulldozer episodes as neural_wm-compatible .npz tensors.

    When paired=True, generates num_episodes counterfactual pairs (2 * num_episodes total):
    even indices (2*i) are no-intervention controls and odd indices (2*i+1) apply randomized
    1-2 crew downwind firebreak lines under identical ignition, wind, and seed.
    """
    rng = np.random.default_rng(seed)
    terrain = (
        load_wildfirespreadts_terrain(real_terrain_path, target_size=64)
        if real_terrain_path
        else build_palisades_sh7_terrain(size=64)
    )
    static_single = terrain_to_static_ctx(terrain)
    wui_single = terrain.wui_value.astype(np.float32)

    total_eps = num_episodes * 2 if paired else num_episodes
    static_all = np.repeat(static_single[None, ...], total_eps, axis=0)
    wui_all = np.repeat(wui_single[None, ...], total_eps, axis=0)
    goes_all = np.zeros((total_eps, seq_len, 1, 8, 8), dtype=np.float32)
    smoke_all = np.zeros((total_eps, seq_len, 1, 8, 8), dtype=np.float32)
    action_all = np.zeros((total_eps, seq_len, 2, 64, 64), dtype=np.float32)
    wind_all = np.zeros((total_eps, seq_len, 3), dtype=np.float32)
    active_all = np.zeros((total_eps, seq_len, 1, 64, 64), dtype=np.float32)
    burned_all = np.zeros((total_eps, seq_len, 1, 64, 64), dtype=np.float32)

    for i in range(num_episodes):
        ign = (int(rng.integers(9, 17)), int(rng.integers(42, 52)))
        crew_main = BulldozerCrew(
            f"CrewA_{i}",
            waypoints=[(int(rng.integers(11, 16)), int(rng.integers(25, 31))), (int(rng.integers(22, 27)), int(rng.integers(37, 43))), (int(rng.integers(32, 37)), int(rng.integers(46, 51)))],
            width_cells=int(rng.choice([1, 2])),
            speed_cells_per_step=2.5,
            start_step=1,
        )
        crew_mid = BulldozerCrew(
            f"CrewB_{i}",
            waypoints=[(int(rng.integers(19, 24)), int(rng.integers(15, 21))), (int(rng.integers(27, 32)), int(rng.integers(25, 31))), (int(rng.integers(36, 41)), int(rng.integers(35, 41)))],
            width_cells=int(rng.choice([1, 2])),
            speed_cells_per_step=2.5,
            start_step=2,
        )
        crew_reserve = BulldozerCrew(
            f"CrewC_{i}",
            waypoints=[(int(rng.integers(24, 30)), int(rng.integers(10, 16))), (int(rng.integers(33, 38)), int(rng.integers(22, 28))), (int(rng.integers(42, 47)), int(rng.integers(32, 38)))],
            width_cells=2,
            speed_cells_per_step=2.6,
            start_step=int(rng.integers(4, 14)),
        )
        if paired:
            crews_trt = [crew_main, crew_mid] if rng.random() < 0.45 else [crew_main, crew_mid, crew_reserve]
            g0, s0, a0, w0, act0, b0 = _run_sim_episode(terrain, seq_len, steps_per_frame, seed + i, ign, [])
            g1, s1, a1, w1, act1, b1 = _run_sim_episode(terrain, seq_len, steps_per_frame, seed + i, ign, crews_trt)
            goes_all[2 * i], smoke_all[2 * i], action_all[2 * i], wind_all[2 * i], active_all[2 * i], burned_all[2 * i] = g0, s0, a0, w0, act0, b0
            goes_all[2 * i + 1], smoke_all[2 * i + 1], action_all[2 * i + 1], wind_all[2 * i + 1], active_all[2 * i + 1], burned_all[2 * i + 1] = g1, s1, a1, w1, act1, b1
        else:
            crews = [crew_main, crew_mid] if rng.random() > 0.25 else []
            g, s, a, w, act, b = _run_sim_episode(terrain, seq_len, steps_per_frame, seed + i, ign, crews)
            goes_all[i], smoke_all[i], action_all[i], wind_all[i], active_all[i], burned_all[i] = g, s, a, w, act, b

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        static_ctx=static_all,
        wui_value=wui_all,
        goes=goes_all,
        smoke=smoke_all,
        action=action_all,
        wind=wind_all,
        active=active_all,
        burned=burned_all,
        is_paired=np.array([paired], dtype=bool),
    )
    tag = "paired counterfactual " if paired else ""
    print(f"Exported {total_eps} {tag}continuous-physics episodes to {out_path} (shape={burned_all.shape})")


def main() -> None:
    p = argparse.ArgumentParser(description="Dataset Bridge for ContinuousWildfirePhysics -> neural_wm")
    p.add_argument("--export-sample", type=str, default="outputs/simcf_physics_sample.npz")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--wildfirespreadts-file", type=str, default="")
    p.add_argument("--paired", action="store_true", help="Export paired control/intervention episodes")
    args = p.parse_args()

    export_neural_wm_dataset(
        out_path=args.export_sample,
        num_episodes=args.episodes,
        real_terrain_path=args.wildfirespreadts_file or None,
        paired=args.paired,
    )


if __name__ == "__main__":
    main()
