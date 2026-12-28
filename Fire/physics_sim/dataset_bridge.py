"""Bridge between real WildfireSpreadTS terrain, ContinuousWildfirePhysics, and neural_wm .npz."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.ndimage import zoom

from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
    build_california_palisades_terrain,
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


def export_neural_wm_dataset(
    out_path: str,
    num_episodes: int = 8,
    seq_len: int = 12,
    steps_per_frame: int = 5,
    seed: int = 42,
    real_terrain_path: Optional[str] = None,
) -> None:
    """Export continuous Rothermel + bulldozer episodes as neural_wm-compatible .npz tensors."""
    rng = np.random.default_rng(seed)
    terrain = (
        load_wildfirespreadts_terrain(real_terrain_path, target_size=64)
        if real_terrain_path
        else build_california_palisades_terrain(size=64)
    )

    goes_all = np.zeros((num_episodes, seq_len, 1, 8, 8), dtype=np.float32)
    smoke_all = np.zeros((num_episodes, seq_len, 1, 8, 8), dtype=np.float32)
    action_all = np.zeros((num_episodes, seq_len, 2, 64, 64), dtype=np.float32)
    wind_all = np.zeros((num_episodes, seq_len, 3), dtype=np.float32)
    active_all = np.zeros((num_episodes, seq_len, 1, 64, 64), dtype=np.float32)
    burned_all = np.zeros((num_episodes, seq_len, 1, 64, 64), dtype=np.float32)

    for i in range(num_episodes):
        sim = ContinuousWildfirePhysics(terrain, dt_min=3.0, seed=seed + i)
        if rng.random() > 0.25:
            r0 = int(rng.integers(20, 42))
            c0 = int(rng.integers(6, 26))
            r1 = int(np.clip(r0 + rng.integers(10, 20), 0, 63))
            c1 = int(np.clip(c0 + rng.integers(12, 26), 0, 63))
            sim.add_bulldozer_crew(
                BulldozerCrew(
                    f"Crew_{i}",
                    waypoints=[(r0, c0), (r1, c1)],
                    width_cells=int(rng.choice([1, 2])),
                    speed_cells_per_step=2.2,
                    start_step=int(rng.integers(1, 6)),
                )
            )

        for t in range(seq_len):
            for _ in range(steps_per_frame):
                m = sim.step()
            wind_mph, wr, wc = sim.wind_schedule(sim.step_idx)
            goes_all[i, t, 0] = sim.last_goes_8x8
            smoke_all[i, t, 0] = sim.last_smoke_8x8
            action_all[i, t, 0] = sim.firebreak_mask.astype(np.float32)
            action_all[i, t, 1] = sim.firebreak_mask.astype(np.float32) * 0.5
            wind_all[i, t] = np.array([wind_mph / 100.0, wr, wc], dtype=np.float32)
            active_all[i, t, 0] = (sim.state == sim.STATE_ACTIVE).astype(np.float32)
            burned_all[i, t, 0] = sim.burned_mask.astype(np.float32)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        goes=goes_all,
        smoke=smoke_all,
        action=action_all,
        wind=wind_all,
        active=active_all,
        burned=burned_all,
    )
    print(f"Exported {num_episodes} continuous-physics episodes to {out_path} (shape={burned_all.shape})")


def main() -> None:
    p = argparse.ArgumentParser(description="Dataset Bridge for ContinuousWildfirePhysics -> neural_wm")
    p.add_argument("--export-sample", type=str, default="outputs/simcf_physics_sample.npz")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--wildfirespreadts-file", type=str, default="")
    args = p.parse_args()

    export_neural_wm_dataset(
        out_path=args.export_sample,
        num_episodes=args.episodes,
        real_terrain_path=args.wildfirespreadts_file or None,
    )


if __name__ == "__main__":
    main()
