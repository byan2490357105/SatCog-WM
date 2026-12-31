"""Experiment 3: Paired Counterfactual Training + Active-Sensing Closed-Loop + Placebo + Pareto/Biofouling Stress."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
HAB_DIR = SCRIPT_DIR.parent
PHYSICS_DIR = HAB_DIR / "physics_sim"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PHYSICS_DIR) not in sys.path:
    sys.path.insert(0, str(PHYSICS_DIR))

from dataset_bridge import export_hab_paired_dataset
from datasets import SatHABPairedPhysicsDataset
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
from model import OnnxHABStepWrapper, SatHABJEPALoss, SatHABJEPAWorldModel, select_top_k_probes


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def rollout_open_loop_train(
    model: SatHABJEPAWorldModel,
    ctx: torch.Tensor,
    fai_seq: torch.Tensor,
    wst_seq: torch.Tensor,
    cloud_seq: torch.Tensor,
    act_seq: torch.Tensor,
    met_seq: torch.Tensor,
    prefix_steps: int = 2,
) -> torch.Tensor:
    s32, s16 = model.encoder.encode_static(ctx)
    b, t_len = act_seq.shape[:2]
    h = model.init_hidden(b, ctx.device, spatial_size=ctx.shape[-1] // 4)
    z = torch.zeros(b, model.latent_ch, ctx.shape[-1] // 4, ctx.shape[-1] // 4, device=ctx.device)
    prev_mu_p = None
    p_steps = min(prefix_steps, t_len - 1)
    for t in range(p_steps):
        mu_q, lv_q, surf_vis, sub_vis = model.encoder.encode_obs(
            h, s16, fai_seq[:, t], wst_seq[:, t], cloud_seq[:, t], met_seq[:, t]
        )
        if prev_mu_p is None:
            z = mu_q
        else:
            kg = model._dual_kalman_gain(h, surf_vis, sub_vis)
            z = kg * mu_q + (1.0 - kg) * prev_mu_p
        h, prev_mu_p, _ = model.transition(h, z, s16, act_seq[:, t], met_seq[:, t])

    conc_preds = []
    for t in range(p_steps, t_len):
        z = prev_mu_p if prev_mu_p is not None else z
        _, sc_log, _, _ = model.probe(h, z, ctx, s32, obs_fai=None, cloud_mask=None)
        conc_preds.append(torch.sigmoid(sc_log))
        if t < t_len - 1:
            h, prev_mu_p, _ = model.transition(h, z, s16, act_seq[:, t], met_seq[:, t])
    return torch.stack(conc_preds, dim=1)


def train_paired_causal_wm(
    paired_npz: Path,
    epochs: int,
    batch_size: int,
    out_dir: Path,
    device: torch.device,
    resume: bool,
) -> Tuple[SatHABJEPAWorldModel, Dict[str, float]]:
    ckpt_pt = out_dir / "causal_hab_wm.pt"
    train_rep = out_dir / "causal_train_metrics.json"
    model = SatHABJEPAWorldModel(use_dual_gate=True).to(device)

    data = np.load(paired_npz, allow_pickle=False)
    n_pairs = data["static_ctx"].shape[0] // 2
    n_train = max(2, int(0.8 * n_pairs))
    tr_idx = np.arange(0, n_train)
    va_idx = np.arange(n_train, n_pairs) if n_pairs > n_train else np.arange(0, n_train)

    pin_mem = (device.type == "cuda")
    tr_ds = SatHABPairedPhysicsDataset(str(paired_npz), pair_indices=tr_idx)
    va_ds = SatHABPairedPhysicsDataset(str(paired_npz), pair_indices=va_idx)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_mem)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)

    if resume and ckpt_pt.exists() and train_rep.exists():
        model.load_state_dict(torch.load(ckpt_pt, map_location=device, weights_only=True))
        return model, json.loads(train_rep.read_text(encoding="utf-8"))

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loss_fn = SatHABJEPALoss()
    best_score = 1e9
    best_stats: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            sc = batch["static_ctx"].to(device)
            iv = batch["intake_value"].to(device)
            has_sub = batch["has_sub_gt"].to(device)
            fai_c = batch["obs_fai_ctrl"].to(device)
            wst_c = batch["obs_wst_ctrl"].to(device)
            cld_c = batch["cloud_ctrl"].to(device)
            act_c = batch["action_ctrl"].to(device)
            met_c = batch["met_ctrl"].to(device)
            surf_c = batch["surf_ctrl"].to(device)
            sub_c = batch["sub_ctrl"].to(device)
            fai_t = batch["obs_fai_trt"].to(device)
            wst_t = batch["obs_wst_trt"].to(device)
            cld_t = batch["cloud_trt"].to(device)
            act_t = batch["action_trt"].to(device)
            met_t = batch["met_trt"].to(device)
            surf_t = batch["surf_trt"].to(device)

            # Vectorized SparsePointToFieldAssimilator sampling on 50% of batches + 10% biofouling spikes
            b_sz, t_sz, _, h_sz, w_sz = surf_c.shape
            wm_b = sc[:, 0:1] > 0.5
            col_gt = torch.clamp(0.55 * surf_c + 0.65 * sub_c, 0.0, 1.0)
            cand_scores = torch.rand((b_sz, 1, h_sz, w_sz), device=device) * wm_b.float() - (~wm_b).float() * 2.0
            top_v, top_i = torch.topk(cand_scores.flatten(2), k=3, dim=-1)  # (B, 1, 3)
            k_b = torch.randint(1, 4, (b_sz, 1, 1), device=device)
            ranks = torch.arange(3, device=device).view(1, 1, 3)
            active_b = torch.rand((b_sz, 1, 1), device=device) < 0.50
            sel = ((ranks < k_b) & (top_v > 0.0) & active_b).float()
            pm_2d = torch.zeros((b_sz, 1, h_sz * w_sz), device=device, dtype=surf_c.dtype)
            pm_2d.scatter_(2, top_i, sel)
            p_mask = pm_2d.view(b_sz, 1, 1, h_sz, w_sz).expand(-1, t_sz, -1, -1, -1)
            spike = (torch.rand((b_sz, t_sz, 1, h_sz, w_sz), device=device) < 0.10).float() * 0.45
            p_vals = torch.clamp(col_gt + spike, 0.0, 1.5) * p_mask

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out_c = model.forward_sequence(
                    sc, fai_c, wst_c, cld_c, act_c, met_c, probe_vals_seq=p_vals, probe_mask_seq=p_mask
                )
                pred_c_ol = rollout_open_loop_train(model, sc, fai_c, wst_c, cld_c, act_c, met_c)
                pred_t_ol = rollout_open_loop_train(model, sc, fai_t, wst_t, cld_t, act_t, met_t)

            loss_c, _ = loss_fn(out_c, surf_c, sub_c, cld_c, sc[:, 0:1], has_sub, met_seq=met_c)
            pred_c_ol_f = pred_c_ol.float()
            pred_t_ol_f = pred_t_ol.float()
            gt_c_ol = surf_c[:, 2:].float()
            gt_t_ol = surf_t[:, 2:].float()
            wm_ol = sc[:, 0:1].unsqueeze(1).expand_as(gt_c_ol).float()
            iv_norm = (iv.float() / (iv.float().amax(dim=(-2, -1), keepdim=True) + 1e-8)).unsqueeze(1).unsqueeze(1)
            w_corr = wm_ol * (1.0 + 12.0 * iv_norm)
            w_corr_den = w_corr.sum() + 1e-6

            ol_recon = (
                (F.smooth_l1_loss(pred_c_ol_f, gt_c_ol, reduction="none") * w_corr).sum()
                + (F.smooth_l1_loss(pred_t_ol_f, gt_t_ol, reduction="none") * w_corr).sum()
            ) / (2.0 * w_corr_den)
            gt_ite = gt_c_ol - gt_t_ol
            ite_loss = (F.smooth_l1_loss(pred_c_ol_f - pred_t_ol_f, gt_ite, reduction="none") * w_corr).sum() / w_corr_den
            mono_loss = loss_fn.counterfactual_monotonicity_loss(pred_c_ol_f, pred_t_ol_f, iv_norm)

            total = loss_c + 2.0 * ol_recon + 2.5 * ite_loss + 1.0 * mono_loss
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        # Validation open-loop recon, intake-weighted ITE, & monotonicity
        model.eval()
        recon_errs, intake_ite_errs, ite_errs, viols = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                sc = batch["static_ctx"].to(device)
                iv_v = batch["intake_value"].to(device).float()
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pc = rollout_open_loop_train(
                        model, sc, batch["obs_fai_ctrl"].to(device), batch["obs_wst_ctrl"].to(device),
                        batch["cloud_ctrl"].to(device), batch["action_ctrl"].to(device), batch["met_ctrl"].to(device),
                    )
                    pt = rollout_open_loop_train(
                        model, sc, batch["obs_fai_trt"].to(device), batch["obs_wst_trt"].to(device),
                        batch["cloud_trt"].to(device), batch["action_trt"].to(device), batch["met_trt"].to(device),
                    )
                pc_f, pt_f = pc.float(), pt.float()
                gc = batch["surf_ctrl"][:, 2:].to(device).float()
                gt = batch["surf_trt"][:, 2:].to(device).float()
                wm_v = sc[:, 0:1].unsqueeze(1).expand_as(gc).float()
                iv_v_norm = (iv_v / (iv_v.amax(dim=(-2, -1), keepdim=True) + 1e-8)).unsqueeze(1).unsqueeze(1)
                w_v = wm_v * iv_v_norm
                gt_ite = gc - gt
                pred_ite = pc_f - pt_f
                recon_v = 0.5 * (
                    (torch.abs(pc_f - gc) * wm_v).sum() + (torch.abs(pt_f - gt) * wm_v).sum()
                ) / (wm_v.sum() + 1e-6)
                intake_ite_v = (torch.abs(pred_ite - gt_ite) * w_v).sum() / (w_v.sum() + 1e-6)
                recon_errs.append(float(recon_v.item()))
                intake_ite_errs.append(float(intake_ite_v.item()))
                ite_errs.append(float(F.l1_loss(pred_ite, gt_ite).item()))
                viols.append(float((F.relu(pt_f - pc_f) > 0.02).float().mean().item() * 100.0))
        val_recon = float(np.mean(recon_errs))
        val_intake_ite = float(np.mean(intake_ite_errs))
        val_ite = float(np.mean(ite_errs))
        val_viol = float(np.mean(viols))
        val_score = val_recon + 2.5 * val_intake_ite + 0.01 * val_viol
        if val_score <= best_score:
            best_score = val_score
            best_stats = {
                "val_recon_mae": round(val_recon, 5),
                "val_intake_ite_mae": round(val_intake_ite, 5),
                "val_ite_mae": round(val_ite, 5),
                "monotonicity_violation_pct": round(val_viol, 3),
            }
            _atomic_torch_save(model.state_dict(), ckpt_pt)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [causal ep={ep}/{epochs}] val_recon={val_recon:.5f}, "
                f"val_intake_ITE={val_intake_ite:.5f}, val_ITE={val_ite:.5f}, mono_viol={val_viol:.2f}%"
            )

    model.load_state_dict(torch.load(ckpt_pt, map_location=device, weights_only=True))
    _atomic_json_save(best_stats, train_rep)
    return model, best_stats


def run_placebo_falsification(model: SatHABJEPAWorldModel, device: torch.device) -> Dict[str, float]:
    """Placebo checks: (1) far off-corridor action vs do(0) must yield ~0 difference; (2) near-corridor must protect intakes."""
    model.eval()
    lake = build_taihu_north_basin(64)
    sc = torch.from_numpy(lake_to_static_ctx(lake)).unsqueeze(0).to(device)
    iv = torch.from_numpy(lake.intake_sensitivity).unsqueeze(0).to(device)
    s32, s16 = model.encoder.encode_static(sc)
    h = model.init_hidden(1, device, 16)
    z = torch.zeros(1, model.latent_ch, 16, 16, device=device)

    # Encode 2 genuine offshore bloom prefix frames into (h, z) instead of starting from zero latent
    sim = ContinuousHABPhysics(lake, seed=2026, wind_drop_hour=6, wind_dir_deg_east_ccw=50.2)
    prev_mu_p = None
    zero_step_act = torch.zeros(1, 3, 64, 64, device=device)
    with torch.no_grad():
        for _ in range(2):
            for _ in range(3):
                sim.step()
            fr = sim.observe_satellite(cloud_quantile=0.95)
            fai_t = torch.from_numpy(np.nan_to_num(fr.fai_obs, nan=0.0)).view(1, 1, 64, 64).to(device)
            wst_t = torch.from_numpy(np.clip((np.nan_to_num(fr.wst_obs, nan=25.0) - 10.0) / 25.0, 0.0, 1.5)).view(1, 1, 64, 64).to(device)
            cld_t = torch.from_numpy(fr.cloud_mask).view(1, 1, 64, 64).to(device)
            met_t = torch.from_numpy(sim.get_met_vec(fr)).view(1, 7).to(device)
            mu_q, _, surf_vis, sub_vis = model.encoder.encode_obs(h, s16, fai_t, wst_t, cld_t, met_t)
            if prev_mu_p is None:
                z = mu_q
            else:
                kg = model._dual_kalman_gain(h, surf_vis, sub_vis)
                z = kg * mu_q + (1.0 - kg) * prev_mu_p
            h, prev_mu_p, _ = model.transition(h, z, s16, zero_step_act, met_t)
        if prev_mu_p is not None:
            z = prev_mu_p

    met = torch.tensor([0.22, 0.16, 0.14, 0.72, 0.65, 0.55, 0.20], device=device).view(1, 1, 7).repeat(1, 8, 1)

    act_zero = torch.zeros(1, 8, 3, 64, 64, device=device)
    # Out-of-corridor placebo at SW corner (far away from NE intakes)
    act_far = torch.zeros(1, 8, 3, 64, 64, device=device)
    act_far[:, :, 0, 50:58, 4:12] = 1.0

    # Real corridor intervention near NE intakes
    act_near = torch.zeros(1, 8, 3, 64, 64, device=device)
    act_near[:, :, 0, 14:26, 40:54] = 1.0
    act_near[:, :, 1, 16:28, 42:54] = 1.0
    act_near[:, :, 2, 14:26, 44:56] = 1.0

    res = model.evaluate_counterfactual_policy(
        h, z, sc, iv,
        {"zero": (act_zero, 0.0), "far_placebo": (act_far, 1.4), "near_corridor": (act_near, 2.6)},
        met, n_samples=8, wind_speed_std=0.0,
    )
    return {
        "zero_loss_pct": res["zero"]["expected_intake_loss_pct"],
        "far_placebo_loss_pct": res["far_placebo"]["expected_intake_loss_pct"],
        "near_corridor_loss_pct": res["near_corridor"]["expected_intake_loss_pct"],
        "zero_vs_far_placebo_diff_pct": round(abs(res["far_placebo"]["expected_intake_loss_pct"] - res["zero"]["expected_intake_loss_pct"]), 4),
        "near_minus_far_protection_gain_pct": round(res["far_placebo"]["expected_intake_loss_pct"] - res["near_corridor"]["expected_intake_loss_pct"], 2),
    }


def _build_intervention_tensor(spec: HABInterventionSpec, horizon: int = 8) -> torch.Tensor:
    arr = np.zeros((1, horizon, 3, 64, 64), dtype=np.float32)
    wm = np.ones((64, 64), dtype=bool)
    if spec.skimmer is not None:
        m = spec.skimmer.full_corridor_mask((64, 64), wm).astype(np.float32)
        arr[:, :, 0] = m[None, None, :, :]
    if spec.boom_mask is not None:
        arr[:, :, 1] = spec.boom_mask[None, None, :, :]
    if spec.diversion is not None:
        rr, cc = np.mgrid[0:64, 0:64]
        gr, gc = spec.diversion.origin_rc
        dil = np.exp(-0.5 * (((rr - gr) ** 2 + (cc - gc) ** 2) / (spec.diversion.plume_radius_cells ** 2))).astype(np.float32)
        arr[:, :, 2] = dil[None, None, :, :]
    return torch.from_numpy(arr)


def _make_sector_intervention(lake: LakeSpec, sector: str, wind_drop_hour: int) -> HABInterventionSpec:
    """Build Sector A (primary intake corridor) or Sector B (secondary/flank corridor) interception plan."""
    coords = lake.intake_coords
    ir, ic = coords[0] if (sector == "sector_a" or len(coords) < 2) else coords[1]
    pr, pc = np.unravel_index(int(np.argmax(lake.chronic_bloom_prior)), lake.chronic_bloom_prior.shape)
    if sector == "sector_b":
        # Shift interception toward secondary intake / eastern or northern flank
        pr = int(np.clip(round(0.65 * pr + 0.35 * ir), 4, lake.size - 5))
        pc = int(np.clip(round(0.65 * pc + 0.35 * ic), 4, lake.size - 5))
    mr, mc = int(round(0.55 * pr + 0.45 * ir)), int(round(0.55 * pc + 0.45 * ic))
    dr, dc = ir - pr, ic - pc
    norm = max(1.0, float(np.hypot(dr, dc)))
    perp_r, perp_c = -dc / norm, dr / norm
    half_span = 8.0

    p0 = (int(np.clip(round(mr - perp_r * half_span), 2, lake.size - 3)), int(np.clip(round(mc - perp_c * half_span), 2, lake.size - 3)))
    p1 = (int(np.clip(round(mr), 2, lake.size - 3)), int(np.clip(round(mc), 2, lake.size - 3)))
    p2 = (int(np.clip(round(mr + perp_r * half_span), 2, lake.size - 3)), int(np.clip(round(mc + perp_c * half_span), 2, lake.size - 3)))

    skimmer = SkimmerFleet(
        name=f"Skimmer_{sector}",
        waypoints=[p0, p1, p2, (int(round(0.8 * ir + 0.2 * mr)), int(round(0.8 * ic + 0.2 * mc)))],
        radius_cells=3.1,
        speed_cells_per_hr=1.5,
        surf_removal_frac_hr=0.70,
        sub_removal_frac_hr=0.42,
        start_hour=max(2, wind_drop_hour - 2),
    )
    rr, cc = np.mgrid[0:lake.size, 0:lake.size]
    proj_n = (rr - mr) * (dr / norm) + (cc - mc) * (dc / norm)
    proj_t = (rr - mr) * perp_r + (cc - mc) * perp_c
    boom = ((np.abs(proj_n) <= 1.1) & (np.abs(proj_t) <= half_span) & lake.water_mask).astype(np.float32)

    diversion = DiversionGate(
        name=f"Flushing_{sector}",
        origin_rc=lake.diversion_origin_rc,
        dir_en=lake.diversion_dir_en,
        peak_speed_ms=0.22,
        plume_radius_cells=9.0,
        dilution_rate_hr=0.045,
        start_hour=max(2, wind_drop_hour - 2),
    )
    return HABInterventionSpec(
        name=f"Targeted_{sector}",
        mode="targeted_pre_surfacing",
        skimmer=skimmer,
        boom_mask=boom,
        diversion=diversion,
        issued_hour=max(0, wind_drop_hour - 4),
        lead_time_hours=2,
    )


def _clone_intervention_at(
    spec: HABInterventionSpec,
    name: str,
    issued_hour: int,
    lead_time_hours: int = 2,
    include_diversion: bool = True,
) -> HABInterventionSpec:
    """Create a fresh SkimmerFleet/DiversionGate instance calibrated to issued_hour + lead_time_hours."""
    start_h = issued_hour + lead_time_hours
    sk = None
    if spec.skimmer is not None:
        sk = SkimmerFleet(
            name=spec.skimmer.name,
            waypoints=list(spec.skimmer.waypoints),
            radius_cells=spec.skimmer.radius_cells,
            speed_cells_per_hr=spec.skimmer.speed_cells_per_hr,
            surf_removal_frac_hr=spec.skimmer.surf_removal_frac_hr,
            sub_removal_frac_hr=spec.skimmer.sub_removal_frac_hr,
            start_hour=start_h,
            max_budget_cells=spec.skimmer.max_budget_cells,
        )
    div = None
    if include_diversion and spec.diversion is not None:
        div = DiversionGate(
            name=spec.diversion.name,
            origin_rc=spec.diversion.origin_rc,
            dir_en=spec.diversion.dir_en,
            peak_speed_ms=spec.diversion.peak_speed_ms,
            plume_radius_cells=spec.diversion.plume_radius_cells,
            dilution_rate_hr=spec.diversion.dilution_rate_hr,
            start_hour=start_h,
        )
    boom = spec.boom_mask.copy() if spec.boom_mask is not None else None
    return HABInterventionSpec(
        name=name,
        mode="targeted_pre_surfacing",
        skimmer=sk,
        boom_mask=boom,
        diversion=div,
        issued_hour=issued_hour,
        lead_time_hours=lead_time_hours,
    )


def _scenario_init(lake: LakeSpec, regime: str, seed: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate (initial_sub, initial_surf, onshore_wind_dir_deg) for true_crisis, false_alarm, or off_axis."""
    base = lake.chronic_bloom_prior.astype(np.float64)
    pr0, pc0 = np.unravel_index(int(np.argmax(base)), base.shape)
    ir0, ic0 = lake.intake_coords[0]
    onshore_deg = float(np.rad2deg(np.arctan2(pr0 - ir0, ic0 - pc0)))

    if regime == "false_alarm":
        # Strong wind drops identically, but actual offshore B_sub seed bank is minimal!
        return 0.025 * base, 0.005 * base, onshore_deg
    if regime == "off_axis":
        # Shift bloom core toward secondary flank and rotate wind toward Sector B
        rr, cc = np.mgrid[0:lake.size, 0:lake.size]
        coords = lake.intake_coords
        ir, ic = coords[1] if len(coords) > 1 else coords[0]
        pr = int(np.clip(round(0.55 * lake.size), 8, lake.size - 8))
        pc = int(np.clip(round(0.52 * ic + 0.48 * (lake.size * 0.45)), 8, lake.size - 8))
        shifted = np.where(lake.water_mask, 0.92 * np.exp(-0.5 * (((rr - pr) / 7.5) ** 2 + ((cc - pc) / 7.5) ** 2)), 0.0)
        angle = float(np.rad2deg(np.arctan2(pr - ir, ic - pc)))
        return 0.86 * shifted, 0.14 * shifted, angle
    # true_crisis
    return 0.86 * base, 0.14 * base, onshore_deg


def evaluate_7_strategies(
    model: SatHABJEPAWorldModel,
    device: torch.device,
    surprise_thresh: float = 0.35,
    cloud_q: float = 0.72,
    sar_noise_ms: float = 0.22,
    biofouling_bias: float = 0.0,
    only_strategies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run 7 non-strawman strategies across 3 basins x 3 regimes (true_crisis, false_alarm, off_axis) x 2 seeds."""
    model.eval()
    builders = [build_taihu_north_basin, build_chaohu_west_basin, build_erie_west_basin]
    regimes = ("true_crisis", "false_alarm", "off_axis")
    strat_names = [
        "No-Intervention",
        "Reactive-FAI (Optimized)",
        "Static-Corridor-Defense",
        "Blind-Lakewide-Shutdown",
        "Passive-SatHAB-WM (K=0)",
        "MaxVar-Active-SatHAB (K=2)",
        "Decision-Aware-VoI-SatHAB (Ours)",
    ]
    if only_strategies is not None:
        strat_names = [s for s in strat_names if s in only_strategies]
    accum: Dict[str, List[Dict[str, Any]]] = {s: [] for s in strat_names}
    probe_cost_pct = 0.55

    for b_fn in builders:
        lake = b_fn(64)
        sc_t = torch.from_numpy(lake_to_static_ctx(lake)).unsqueeze(0).to(device)
        iv_t = torch.from_numpy(lake.intake_sensitivity).unsqueeze(0).to(device)
        spec_a = _make_sector_intervention(lake, "sector_a", wind_drop_hour=30)
        spec_b = _make_sector_intervention(lake, "sector_b", wind_drop_hour=30)
        act_a = _build_intervention_tensor(spec_a, horizon=8).to(device)
        act_b = _build_intervention_tensor(spec_b, horizon=8).to(device)
        zero_act = torch.zeros_like(act_a)
        cand_actions = {"none": (zero_act, 0.0), "sector_a": (act_a, 2.6), "sector_b": (act_b, 2.6)}

        for regime in regimes:
            init_sub, init_surf, wind_deg = _scenario_init(lake, regime, seed=0)
            for sd in (42, 123):
                for strat in strat_names:
                    sim = ContinuousHABPhysics(
                        lake, seed=sd, initial_sub=init_sub.copy(), initial_surf=init_surf.copy(),
                        wind_drop_hour=30, wind_dir_deg_east_ccw=wind_deg,
                    )
                    if strat == "Static-Corridor-Defense":
                        sim.schedule_intervention(_clone_intervention_at(spec_a, "Static_Always_On", issued_hour=0, lead_time_hours=2))
                        sim.eco_shutdown_cost_pct += 10.5  # 96h continuous standby/flushing operating cost
                    elif strat == "Blind-Lakewide-Shutdown":
                        sim.schedule_intervention(
                            HABInterventionSpec(name="Blind_Shutdown", mode="blind_lakewide_shutdown", issued_hour=12, lead_time_hours=2)
                        )

                    h = model.init_hidden(1, device, 16)
                    s32, s16 = model.encoder.encode_static(sc_t)
                    prev_mu_p, prev_lv_p = None, None
                    corr_64_cur: Optional[torch.Tensor] = None
                    deployed = False
                    wakeups = 0
                    probe_rounds = 0
                    probes_used = 0
                    bio_alerts = 0
                    false_dispatch = 0
                    raw_bytes_tot = 0
                    dl_bytes_tot = 0
                    reactive_done = False

                    for _frame_idx in range(16):
                        for _ in range(6):
                            sim.step()
                        obs = sim.observe_satellite(cloud_quantile=cloud_q, sar_wind_noise_ms=sar_noise_ms)
                        raw_bytes_tot += 18 * 1024 * 1024

                        if strat == "Reactive-FAI (Optimized)" and not reactive_done:
                            vis_fai_area = float(np.nansum(obs.fai_obs > 0.16) * ((lake.cell_size_m / 1000.0) ** 2))
                            if vis_fai_area >= 2.2:
                                sim.schedule_intervention(
                                    _clone_intervention_at(spec_a, "Reactive_Optimized", issued_hour=sim.hour_idx, lead_time_hours=2, include_diversion=False)
                                )
                                reactive_done = True
                                if regime == "false_alarm":
                                    false_dispatch = 1

                        if strat in ("Passive-SatHAB-WM (K=0)", "MaxVar-Active-SatHAB (K=2)", "Decision-Aware-VoI-SatHAB (Ours)"):
                            fai_t = torch.from_numpy(np.nan_to_num(obs.fai_obs, nan=0.0)).view(1, 1, 64, 64).to(device)
                            wst_n = np.clip((np.nan_to_num(obs.wst_obs, nan=25.0) - 10.0) / 25.0, 0.0, 1.5).astype(np.float32)
                            wst_t = torch.from_numpy(wst_n).view(1, 1, 64, 64).to(device)
                            cl_t = torch.from_numpy(obs.cloud_mask).view(1, 1, 64, 64).to(device)
                            met_t = torch.from_numpy(sim.get_met_vec(obs)).view(1, 7).to(device)
                            act_cur = torch.from_numpy(sim.last_action_tensor).view(1, 3, 64, 64).to(device)

                            with torch.no_grad():
                                mu_q, lv_q, surf_vis, sub_vis = model.encoder.encode_obs(h, s16, fai_t, wst_t, cl_t, met_t)
                                if prev_mu_p is None:
                                    z_t = mu_q
                                    lv_t = lv_q
                                    surp = 0.0
                                else:
                                    kg = model._dual_kalman_gain(h, surf_vis, sub_vis)
                                    z_t = kg * mu_q + (1.0 - kg) * prev_mu_p
                                    lv_t = kg * lv_q + (1.0 - kg) * prev_lv_p
                                    surp = float(model.compute_surprise(mu_q, lv_q, prev_mu_p, prev_lv_p, obs_vis=surf_vis).item())

                                sar_drop = float(met_t[0, 5].item()) > 0.28 and sim.wind_speed_ms <= 4.2
                                pre_alert = (sim.hour_idx >= 24) and (not deployed)
                                if not deployed and (surp >= surprise_thresh or sar_drop or pre_alert):
                                    wakeups += 1
                                    dl_bytes_tot += 1640
                                    ws_now = max(1e-4, float(met_t[0, 0].item()))
                                    wu_dir = float(met_t[0, 1].item()) / ws_now
                                    wv_dir = float(met_t[0, 2].item()) / ws_now
                                    fc_vec = torch.tensor(
                                        [0.20, 0.20 * wu_dir, 0.20 * wv_dir, 0.72, 0.60, 0.55, float(met_t[0, 6].item())],
                                        device=device,
                                        dtype=met_t.dtype,
                                    )
                                    met_roll = fc_vec.view(1, 1, 7).repeat(1, 8, 1)

                                    if strat == "MaxVar-Active-SatHAB (K=2)" and probe_rounds < 2:
                                        probe_rounds += 1
                                        _, std_m = model.compute_decision_aware_voi_map(z_t, lv_t, sc_t, iv_t, met_t, h, s32)
                                        p_mask, _ = select_top_k_probes(std_m, sc_t[:, 0:1], k=2, min_sep_cells=6)
                                        probes_used += 2
                                        sim.eco_shutdown_cost_pct += 2.0 * probe_cost_pct
                                        true_col = np.clip(0.55 * sim.B_surf + 0.65 * sim.B_sub + biofouling_bias, 0.0, 1.5).astype(np.float32)
                                        p_vals = torch.from_numpy(true_col).view(1, 1, 64, 64).to(device) * p_mask
                                        _, sc_p, bc_p, _ = model.probe(h, z_t, sc_t, s32, obs_fai=None, cloud_mask=None)
                                        p_col = torch.clamp(0.55 * torch.sigmoid(sc_p) + 0.65 * torch.sigmoid(bc_p), 0.0, 1.0)
                                        p_std = torch.clamp(model.compute_uncertainty_map(lv_t, size=(64, 64)), 0.05, 0.40)
                                        z_t, lv_t, b_score, corr_64_cur = model.point_assimilator(
                                            z_t, lv_t, sc_t, s16, p_vals, p_mask, p_col, p_std, return_corr=True
                                        )
                                        if float(b_score.max().item()) > 2.5:
                                            bio_alerts += 1
                                    elif strat == "Decision-Aware-VoI-SatHAB (Ours)" and probe_rounds < 2:
                                        ranked_evsi, _, _ = model.compute_counterfactual_evsi(
                                            h, z_t, lv_t, sc_t, iv_t, cand_actions, met_roll, top_m=5, n_samples=4
                                        )
                                        # Dispatch USV probe if EVSI > 0.20 or probe flips optimal policy
                                        chosen_rcs = [d["rc"] for d in ranked_evsi[:2] if d["evsi"] > 0.20 or d["flips_decision"]]
                                        if chosen_rcs:
                                            probe_rounds += 1
                                            p_mask = torch.zeros(1, 1, 64, 64, device=device)
                                            for pr_r, pr_c in chosen_rcs:
                                                p_mask[0, 0, pr_r, pr_c] = 1.0
                                            probes_used += len(chosen_rcs)
                                            sim.eco_shutdown_cost_pct += len(chosen_rcs) * probe_cost_pct
                                            true_col = np.clip(0.55 * sim.B_surf + 0.65 * sim.B_sub + biofouling_bias, 0.0, 1.5).astype(np.float32)
                                            p_vals = torch.from_numpy(true_col).view(1, 1, 64, 64).to(device) * p_mask
                                            _, sc_p, bc_p, _ = model.probe(h, z_t, sc_t, s32, obs_fai=None, cloud_mask=None)
                                            p_col = torch.clamp(0.55 * torch.sigmoid(sc_p) + 0.65 * torch.sigmoid(bc_p), 0.0, 1.0)
                                            p_std = torch.clamp(model.compute_uncertainty_map(lv_t, size=(64, 64)), 0.05, 0.40)
                                            z_t, lv_t, b_score, corr_64_cur = model.point_assimilator(
                                                z_t, lv_t, sc_t, s16, p_vals, p_mask, p_col, p_std, return_corr=True
                                            )
                                            if float(b_score.max().item()) > 2.5:
                                                bio_alerts += 1

                                    pols = model.evaluate_counterfactual_policy(
                                        h, z_t, sc_t, iv_t, cand_actions, met_roll, n_samples=8, init_corr_64=corr_64_cur
                                    )
                                    best_act = min(pols.items(), key=lambda kv: kv[1]["score"])[0]
                                    if best_act in ("sector_a", "sector_b"):
                                        chosen_spec = spec_a if best_act == "sector_a" else spec_b
                                        sim.schedule_intervention(
                                            _clone_intervention_at(chosen_spec, f"{strat}_{best_act}", issued_hour=sim.hour_idx, lead_time_hours=2)
                                        )
                                        deployed = True
                                        if regime == "false_alarm":
                                            false_dispatch = 1
                                else:
                                    dl_bytes_tot += 64
                                h, prev_mu_p, prev_lv_p = model.transition(h, z_t, s16, act_cur, met_t)

                    if strat in ("Static-Corridor-Defense", "Blind-Lakewide-Shutdown") and regime == "false_alarm":
                        false_dispatch = 1

                    m = sim.get_metrics()
                    accum[strat].append(
                        {
                            "regime": regime,
                            "net_prot": float(m["net_intake_protection_pct"]),
                            "loss": float(m["intake_crisis_loss_pct"]),
                            "eco": float(m["eco_shutdown_cost_pct"]),
                            "wake_pct": round(wakeups / 16.0 * 100.0, 2),
                            "dl_kb": round(dl_bytes_tot / 1024.0, 2),
                            "probes_used": probes_used,
                            "false_dispatch": false_dispatch,
                            "bio_alerts": bio_alerts,
                        }
                    )

    summary: Dict[str, Any] = {}
    for s, rows in accum.items():
        fa_rows = [r for r in rows if r["regime"] == "false_alarm"]
        tc_rows = [r for r in rows if r["regime"] == "true_crisis"]
        oa_rows = [r for r in rows if r["regime"] == "off_axis"]
        summary[s] = {
            "net_protection_mean": round(float(np.mean([r["net_prot"] for r in rows])), 2),
            "net_protection_std": round(float(np.std([r["net_prot"] for r in rows])), 2),
            "true_crisis_net_prot": round(float(np.mean([r["net_prot"] for r in tc_rows])), 2),
            "false_alarm_net_prot": round(float(np.mean([r["net_prot"] for r in fa_rows])), 2),
            "off_axis_net_prot": round(float(np.mean([r["net_prot"] for r in oa_rows])), 2),
            "intake_loss_mean": round(float(np.mean([r["loss"] for r in rows])), 2),
            "eco_cost_mean": round(float(np.mean([r["eco"] for r in rows])), 2),
            "mean_probes_used": round(float(np.mean([r["probes_used"] for r in rows])), 2),
            "false_dispatch_rate_pct": round(float(np.mean([r["false_dispatch"] for r in fa_rows])) * 100.0, 1),
            "biofouling_alerts_caught": int(sum(r["bio_alerts"] for r in rows)),
            "wake_duty_pct": round(float(np.mean([r["wake_pct"] for r in rows])), 2),
            "downlink_kb": round(float(np.mean([r["dl_kb"] for r in rows])), 2),
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="SatHAB-WM Active Causal Closed-Loop + Placebo + Stress Tests")
    p.add_argument("--data-dir", type=str, default="./sathab_realts_v1")
    p.add_argument("--paired-npz", type=str, default="./outputs_active_causal/sathab_paired_physics.npz")
    p.add_argument("--num-pairs", type=int, default=120)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--out-dir", type=str, default="./outputs_active_causal")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paired_path = Path(args.paired_npz)
    if not paired_path.exists():
        print(f"Generating {args.num_pairs} paired multi-basin counterfactual episodes -> {paired_path}")
        export_hab_paired_dataset(args.num_pairs, seq_len=8, hours_per_frame=6, out_path=str(paired_path), workers=min(4, os.cpu_count() or 1))

    model, train_stats = train_paired_causal_wm(paired_path, args.epochs, args.batch_size, out_dir, device, args.resume)
    placebo = run_placebo_falsification(model, device)
    print("Placebo falsification:", placebo)

    strategies = evaluate_7_strategies(model, device)
    ours_only = ["Decision-Aware-VoI-SatHAB (Ours)"]
    pareto_sweep = []
    for delta in (0.15, 0.35, 0.70, 1.50):
        if abs(delta - 0.35) < 1e-6 and "Decision-Aware-VoI-SatHAB (Ours)" in strategies:
            ours = strategies["Decision-Aware-VoI-SatHAB (Ours)"]
        else:
            st = evaluate_7_strategies(model, device, surprise_thresh=delta, only_strategies=ours_only)
            ours = st["Decision-Aware-VoI-SatHAB (Ours)"]
        pareto_sweep.append({"delta": delta, **ours})

    stress = {
        # cloud_bool = (cloud_field > quantile(q_cl)) | ~wm -> cloud fraction ~= 1 - q_cl, so 0.15 gives ~85% cloud cover
        "extreme_cloud_85pct": evaluate_7_strategies(model, device, cloud_q=0.15, only_strategies=ours_only)["Decision-Aware-VoI-SatHAB (Ours)"],
        "high_sar_noise_2ms": evaluate_7_strategies(model, device, sar_noise_ms=2.0, only_strategies=ours_only)["Decision-Aware-VoI-SatHAB (Ours)"],
        "buoy_biofouling_bias": evaluate_7_strategies(model, device, biofouling_bias=0.65, only_strategies=ours_only)["Decision-Aware-VoI-SatHAB (Ours)"],
    }

    report = {
        "train_stats": train_stats,
        "placebo_falsification": placebo,
        "strategies_7": strategies,
        "pareto_sweep": pareto_sweep,
        "stress_tests": stress,
    }
    _atomic_json_save(report, out_dir / "active_causal_report.json")

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    names = list(strategies.keys())
    vals = [strategies[k]["net_protection_mean"] for k in names]
    ax.barh(np.arange(len(names)), vals, color=["#7f8c8d", "#e67e22", "#3498db", "#e74c3c", "#1abc9c", "#9b59b6", "#16a085"])
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Net Intake Protection (%)")
    ax.set_title("7-Strategy Closed-Loop Active-Sensing & Counterfactual Intervention")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "active_causal_summary.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir / 'active_causal_report.json'}")


if __name__ == "__main__":
    main()
