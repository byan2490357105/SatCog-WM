"""Paired counterfactual episode generator bridging ContinuousHABPhysics to HAB/neural_wm."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from hydro_buoyancy_solver import (
    ContinuousHABPhysics,
    DiversionGate,
    HABInterventionSpec,
    LakeSpec,
    SkimmerFleet,
    build_chaohu_west_basin,
    build_erie_west_basin,
    build_taihu_north_basin,
    lake_to_static_ctx,
)

BASIN_BUILDERS = [
    (0, build_taihu_north_basin),
    (1, build_chaohu_west_basin),
    (2, build_erie_west_basin),
]


def _make_interception_intervention(lake: LakeSpec, wind_drop_hour: int, rng: np.random.Generator) -> HABInterventionSpec:
    """Place skimmer corridor + floating boom between chronic bloom center and municipal intakes."""
    ir, ic = lake.intake_coords[0]
    pr, pc = np.unravel_index(int(np.argmax(lake.chronic_bloom_prior)), lake.chronic_bloom_prior.shape)
    mr, mc = int(round(0.55 * pr + 0.45 * ir)), int(round(0.55 * pc + 0.45 * ic))
    dr, dc = ir - pr, ic - pc
    norm = max(1.0, float(np.hypot(dr, dc)))
    perp_r, perp_c = -dc / norm, dr / norm
    half_span = float(rng.uniform(6.0, 10.0))

    p0 = (int(np.clip(round(mr - perp_r * half_span), 2, lake.size - 3)), int(np.clip(round(mc - perp_c * half_span), 2, lake.size - 3)))
    p1 = (int(np.clip(round(mr), 2, lake.size - 3)), int(np.clip(round(mc), 2, lake.size - 3)))
    p2 = (int(np.clip(round(mr + perp_r * half_span), 2, lake.size - 3)), int(np.clip(round(mc + perp_c * half_span), 2, lake.size - 3)))

    skimmer = SkimmerFleet(
        name="Mobile_Skimmer_Fleet",
        waypoints=[p0, p1, p2, (int(round(0.8 * ir + 0.2 * mr)), int(round(0.8 * ic + 0.2 * mc)))],
        radius_cells=float(rng.uniform(2.6, 3.6)),
        speed_cells_per_hr=1.5,
        surf_removal_frac_hr=0.70,
        sub_removal_frac_hr=0.42,
        start_hour=max(2, wind_drop_hour - 2),
    )

    # Boom arc across intake approach corridor
    rr, cc = np.mgrid[0:lake.size, 0:lake.size]
    proj_n = (rr - mr) * (dr / norm) + (cc - mc) * (dc / norm)
    proj_t = (rr - mr) * perp_r + (cc - mc) * perp_c
    boom = ((np.abs(proj_n) <= 1.1) & (np.abs(proj_t) <= half_span) & lake.water_mask).astype(np.float32)

    diversion = DiversionGate(
        name="Corridor_Flushing_Gate",
        origin_rc=lake.diversion_origin_rc,
        dir_en=lake.diversion_dir_en,
        peak_speed_ms=0.22,
        plume_radius_cells=9.0,
        dilution_rate_hr=0.045,
        start_hour=max(2, wind_drop_hour - 2),
    )
    return HABInterventionSpec(
        name="Counterfactual_Skimmer_Boom_Diversion",
        mode="targeted_pre_surfacing",
        skimmer=skimmer,
        boom_mask=boom,
        diversion=diversion,
        issued_hour=max(0, wind_drop_hour - 4),
        lead_time_hours=2,
    )


def _simulate_single_pair(task: Tuple[int, int, int, int]) -> Dict[str, np.ndarray]:
    pair_idx, seq_len, hours_per_frame, base_seed = task
    rng = np.random.default_rng(base_seed + pair_idx * 97)
    basin_id, builder = BASIN_BUILDERS[int(rng.integers(0, len(BASIN_BUILDERS)))]
    lake = builder(size=64)

    # Shift bloom seed bank slightly across open water for spatial diversity
    wm = lake.water_mask
    rr, cc = np.mgrid[0:64, 0:64]
    valid_rc = np.argwhere(wm & (lake.shore_dist_m > 1000.0))
    if len(valid_rc) > 0:
        cr, cc0 = valid_rc[int(rng.integers(0, len(valid_rc)))]
        sr, sc = float(rng.uniform(5.5, 9.0)), float(rng.uniform(5.5, 9.5))
        amp = float(rng.uniform(0.65, 1.05))
        seed_bank = np.where(wm, amp * np.exp(-0.5 * (((rr - cr) / sr) ** 2 + ((cc - cc0) / sc) ** 2)), 0.0)
    else:
        seed_bank = lake.chronic_bloom_prior.copy()

    init_sub_frac = float(rng.uniform(0.75, 0.94))
    wind_drop_frame = int(rng.integers(2, max(3, seq_len - 2)))
    wind_drop_hour = wind_drop_frame * hours_per_frame
    wind_dir_deg = float(rng.uniform(0.0, 360.0))
    cloud_q = float(rng.uniform(0.45, 0.80))
    intervention = _make_interception_intervention(lake, wind_drop_hour, rng)

    static_ctx = lake_to_static_ctx(lake)
    intake_val = lake.intake_sensitivity.astype(np.float32)

    out_items = []
    for is_trt in (0, 1):
        sim = ContinuousHABPhysics(
            lake=lake,
            seed=base_seed + pair_idx * 100 + 7,  # identical weather & cloud realization per pair!
            initial_sub=(init_sub_frac * seed_bank).astype(np.float64),
            initial_surf=((1.0 - init_sub_frac) * seed_bank).astype(np.float64),
            init_sub_fraction=init_sub_frac,
            wind_drop_hour=wind_drop_hour,
            wind_dir_deg_east_ccw=wind_dir_deg,
        )
        if is_trt == 1:
            sim.schedule_intervention(intervention)

        obs_fai = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)
        obs_wst = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)
        cloud_m = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)
        met_vec = np.zeros((seq_len, 7), dtype=np.float32)
        action = np.zeros((seq_len, 3, 64, 64), dtype=np.float32)
        surf_gt = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)
        sub_gt = np.zeros((seq_len, 1, 64, 64), dtype=np.float32)

        for t in range(seq_len):
            for _ in range(hours_per_frame):
                sim.step()
            frame = sim.observe_satellite(cloud_quantile=cloud_q)
            obs_fai[t, 0] = np.nan_to_num(frame.fai_obs, nan=0.0)
            wst_norm = np.clip((np.nan_to_num(frame.wst_obs, nan=25.0) - 10.0) / 25.0, 0.0, 1.5)
            obs_wst[t, 0] = wst_norm
            cloud_m[t, 0] = frame.cloud_mask
            met_vec[t] = sim.get_met_vec(frame)
            action[t] = sim.last_action_tensor
            surf_gt[t, 0] = np.clip(sim.B_surf.astype(np.float32), 0.0, 1.5)
            sub_gt[t, 0] = np.clip(sim.B_sub.astype(np.float32), 0.0, 1.5)

        out_items.append(
            {
                "static_ctx": static_ctx,
                "intake_value": intake_val,
                "obs_fai": obs_fai,
                "obs_wst": obs_wst,
                "cloud_mask": cloud_m,
                "met_vec": met_vec,
                "action": action,
                "surf_gt": surf_gt,
                "sub_gt": sub_gt,
                "basin_id": np.int64(basin_id),
                "is_wind_drop": np.int64(1),
            }
        )

    merged: Dict[str, np.ndarray] = {}
    for k in out_items[0]:
        merged[k] = np.stack([out_items[0][k], out_items[1][k]], axis=0)
    return merged


def export_hab_paired_dataset(
    num_pairs: int,
    seq_len: int,
    hours_per_frame: int,
    out_path: str,
    seed: int = 2026,
    workers: int = 0,
) -> Path:
    tasks = [(i, seq_len, hours_per_frame, seed) for i in range(num_pairs)]
    if workers and workers > 1 and num_pairs >= 4:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_simulate_single_pair, tasks))
    else:
        results = [_simulate_single_pair(t) for t in tasks]

    arrays: Dict[str, np.ndarray] = {}
    for k in results[0]:
        arrays[k] = np.concatenate([r[k] for r in results], axis=0)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, **arrays)
    return out_file


def main() -> None:
    p = argparse.ArgumentParser(description="Export paired multi-basin SatHAB counterfactual dataset (.npz)")
    p.add_argument("--num-pairs", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--hours-per-frame", type=int, default=6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--out", type=str, default="outputs/sathab_paired_physics.npz")
    args = p.parse_args()

    out_file = export_hab_paired_dataset(
        num_pairs=args.num_pairs,
        seq_len=args.seq_len,
        hours_per_frame=args.hours_per_frame,
        out_path=args.out,
        seed=args.seed,
        workers=args.workers,
    )
    data = np.load(out_file)
    print(f"Exported {out_file} ({out_file.stat().st_size / 1e6:.2f} MB):")
    for k in sorted(data.files):
        arr = data[k]
        print(f"  {k:<14}: shape={str(arr.shape):<22} dtype={arr.dtype} finite={np.all(np.isfinite(arr))}")


if __name__ == "__main__":
    main()
