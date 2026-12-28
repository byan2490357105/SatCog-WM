"""Bridge between real WildfireSpreadTS terrain, ContinuousWildfirePhysics, and neural_wm .npz."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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
    USFS_FUEL_MODELS,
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
    constant_wind: Optional[tuple[float, float, float]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sim = ContinuousWildfirePhysics(
        terrain,
        dt_min=2.4,
        seed=seed,
        fuel_model=terrain.fuel_model,
        ignition_rc=ignition_rc,
        ignition_radius_m=320.0,
        constant_wind=constant_wind,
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


def build_randomized_domain_terrain(
    rng: np.random.Generator,
    size: int = 64,
) -> tuple[TerrainSpec, tuple[int, int], tuple[float, float, float]]:
    """Build randomized multi-fuel, multi-wind-angle terrain for causal world-model generalization."""
    fuel_code = str(rng.choice(["SH7", "TU5", "FM1"]))
    fmodel = USFS_FUEL_MODELS[fuel_code]
    cell_m = 16_000.0 / size
    rr, cc = np.mgrid[0:size, 0:size]
    rn, cn = rr / float(size), cc / float(size)

    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    wr, wc = float(np.sin(angle)), float(np.cos(angle))
    wind_mph = float(rng.uniform(42.0, 86.0))

    # Randomized mountain ridge + slope
    r_c, c_c = float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.3, 0.7))
    elev_m = np.clip(
        220.0 + 360.0 * np.exp(-(((rn - r_c) ** 2 + (cn - c_c) ** 2) / 0.08)) + 160.0 * (1.0 - 0.5 * rn),
        30.0,
        900.0,
    ).astype(np.float32)
    gr, gc = np.gradient(elev_m, cell_m)
    fuel_base = {"FM1": 0.65, "TU5": 2.25, "SH7": 2.22}[fuel_code]
    fuel = np.full((size, size), fuel_base, dtype=np.float32)
    moisture = np.full((size, size), float(rng.uniform(0.055, 0.085)), dtype=np.float32)

    ign_r = int(np.clip(round((0.5 - 0.28 * wr) * size), 8, size - 9))
    ign_c = int(np.clip(round((0.5 - 0.28 * wc) * size), 8, size - 9))
    wui_r = float(np.clip(0.5 + 0.26 * wr, 0.15, 0.85))
    wui_c = float(np.clip(0.5 + 0.26 * wc, 0.15, 0.85))
    wui_raw = np.exp(-(((rn - wui_r) ** 2 + (cn - wui_c) ** 2) / 0.024))
    wui_raw[wui_raw < 0.10] = 0.0
    wui_val = (wui_raw / (wui_raw.sum() + 1e-8)).astype(np.float32)

    terrain = TerrainSpec(
        size=size,
        cell_size_m=cell_m,
        elevation_m=elev_m,
        slope_r=gr.astype(np.float32),
        slope_c=gc.astype(np.float32),
        fuel_kg_m2=fuel,
        moisture=moisture,
        wui_value=wui_val,
        wui_mask=wui_raw > 0.12,
        fuel_model=fmodel,
    )
    return terrain, (ign_r, ign_c), (wind_mph, wr, wc)


def _aligned_crews(
    n: int,
    ign: tuple[int, int],
    wr: float,
    wc: float,
    rng: np.random.Generator,
    idx: int,
) -> list[BulldozerCrew]:
    pr, pc = -wc, wr
    crews: list[BulldozerCrew] = []
    for k, (dist, span, st) in enumerate([(0.16 * n, 0.22 * n, 1), (0.26 * n, 0.30 * n, 2), (0.36 * n, 0.34 * n, int(rng.integers(3, 10)))]):
        cr, cc = ign[0] + dist * wr, ign[1] + dist * wc
        pts = [
            (int(np.clip(round(cr + s * span * pr), 2, n - 3)), int(np.clip(round(cc + s * span * pc), 2, n - 3)))
            for s in (-1.0, 0.0, 1.0)
        ]
        crews.append(BulldozerCrew(f"MD_{idx}_{k}", waypoints=pts, width_cells=int(rng.choice([1, 2])), speed_cells_per_step=2.6, start_step=st))
    return crews


def _generate_episode_worker(task_args: tuple) -> tuple:
    """Top-level picklable worker for parallel continuous-physics episode generation."""
    i, base_terrain, base_static, base_wui, seq_len, steps_per_frame, seed, paired, multi_domain = task_args
    rng = np.random.default_rng(seed + i * 997)
    use_md = multi_domain and (i % 2 == 1)
    if use_md:
        terrain_i, ign, c_wind = build_randomized_domain_terrain(rng, size=64)
        st_i = terrain_to_static_ctx(terrain_i)
        wu_i = terrain_i.wui_value.astype(np.float32)
        md_crews = _aligned_crews(64, ign, c_wind[1], c_wind[2], rng, i)
        crews_trt = md_crews[:2] if rng.random() < 0.45 else md_crews
    else:
        terrain_i = base_terrain
        c_wind = None
        st_i, wu_i = base_static, base_wui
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
        crews_trt = [crew_main, crew_mid] if rng.random() < 0.45 else [crew_main, crew_mid, crew_reserve]

    if paired:
        ep0 = _run_sim_episode(terrain_i, seq_len, steps_per_frame, seed + i, ign, [], constant_wind=c_wind)
        ep1 = _run_sim_episode(terrain_i, seq_len, steps_per_frame, seed + i, ign, crews_trt, constant_wind=c_wind)
        return i, st_i, wu_i, ep0, ep1
    crews = crews_trt if rng.random() > 0.25 else []
    ep = _run_sim_episode(terrain_i, seq_len, steps_per_frame, seed + i, ign, crews, constant_wind=c_wind)
    return i, st_i, wu_i, ep, None


def export_neural_wm_dataset(
    out_path: str,
    num_episodes: int = 8,
    seq_len: int = 12,
    steps_per_frame: int = 5,
    seed: int = 42,
    real_terrain_path: Optional[str] = None,
    paired: bool = False,
    multi_domain: bool = False,
    workers: int = 0,
) -> None:
    """Export continuous Rothermel + bulldozer episodes as neural_wm-compatible .npz tensors."""
    base_terrain = (
        load_wildfirespreadts_terrain(real_terrain_path, target_size=64)
        if real_terrain_path
        else build_palisades_sh7_terrain(size=64)
    )
    base_static = terrain_to_static_ctx(base_terrain)
    base_wui = base_terrain.wui_value.astype(np.float32)

    total_eps = num_episodes * 2 if paired else num_episodes
    static_all = np.repeat(base_static[None, ...], total_eps, axis=0)
    wui_all = np.repeat(base_wui[None, ...], total_eps, axis=0)
    goes_all = np.zeros((total_eps, seq_len, 1, 8, 8), dtype=np.float32)
    smoke_all = np.zeros((total_eps, seq_len, 1, 8, 8), dtype=np.float32)
    action_all = np.zeros((total_eps, seq_len, 2, 64, 64), dtype=np.float32)
    wind_all = np.zeros((total_eps, seq_len, 3), dtype=np.float32)
    active_all = np.zeros((total_eps, seq_len, 1, 64, 64), dtype=np.float32)
    burned_all = np.zeros((total_eps, seq_len, 1, 64, 64), dtype=np.float32)

    n_workers = min(4, os.cpu_count() or 1) if workers <= 0 else workers
    tasks = [
        (i, base_terrain, base_static, base_wui, seq_len, steps_per_frame, seed, paired, multi_domain)
        for i in range(num_episodes)
    ]
    if n_workers > 1 and num_episodes >= 4:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_generate_episode_worker, tasks))
    else:
        results = [_generate_episode_worker(t) for t in tasks]

    for i, st_i, wu_i, ep0, ep1 in results:
        g0, s0, a0, w0, act0, b0 = ep0
        if paired and ep1 is not None:
            g1, s1, a1, w1, act1, b1 = ep1
            static_all[2 * i], static_all[2 * i + 1] = st_i, st_i
            wui_all[2 * i], wui_all[2 * i + 1] = wu_i, wu_i
            goes_all[2 * i], smoke_all[2 * i], action_all[2 * i], wind_all[2 * i], active_all[2 * i], burned_all[2 * i] = g0, s0, a0, w0, act0, b0
            goes_all[2 * i + 1], smoke_all[2 * i + 1], action_all[2 * i + 1], wind_all[2 * i + 1], active_all[2 * i + 1], burned_all[2 * i + 1] = g1, s1, a1, w1, act1, b1
        else:
            static_all[i], wui_all[i] = st_i, wu_i
            goes_all[i], smoke_all[i], action_all[i], wind_all[i], active_all[i], burned_all[i] = g0, s0, a0, w0, act0, b0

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
    p.add_argument("--multi-domain", action="store_true", help="Mix randomized multi-fuel/wind domains")
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()

    export_neural_wm_dataset(
        out_path=args.export_sample,
        num_episodes=args.episodes,
        real_terrain_path=args.wildfirespreadts_file or None,
        paired=args.paired,
        multi_domain=args.multi_domain,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
