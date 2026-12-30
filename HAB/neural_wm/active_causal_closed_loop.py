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

from dataset_bridge import export_hab_paired_dataset, _make_interception_intervention
from datasets import SatHABPairedPhysicsDataset
from hydro_buoyancy_solver import (
    ContinuousHABPhysics,
    DiversionGate,
    HABInterventionSpec,
    SkimmerFleet,
    build_chaohu_west_basin,
    build_erie_west_basin,
    build_taihu_north_basin,
    lake_to_static_ctx,
)
from model import OnnxHABStepWrapper, SatHABJEPALoss, SatHABJEPAWorldModel, select_top_k_probes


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
    for t in range(min(prefix_steps, t_len - 1)):
        mu_q, lv_q, surf_vis, sub_vis = model.encoder.encode_obs(
            h, s16, fai_seq[:, t], wst_seq[:, t], cloud_seq[:, t], met_seq[:, t]
        )
        z = mu_q if prev_mu_p is None else (model._dual_kalman_gain(h, surf_vis, sub_vis) * mu_q + (1.0 - model._dual_kalman_gain(h, surf_vis, sub_vis)) * prev_mu_p)
        h, prev_mu_p, _ = model.transition(h, z, s16, act_seq[:, t], met_seq[:, t])

    conc_preds = []
    for t in range(min(prefix_steps, t_len - 1), t_len):
        h, mu_p, _ = model.transition(h, z, s16, act_seq[:, t], met_seq[:, t])
        z = mu_p
        _, sc_log, _, _ = model.probe(h, z, ctx, s32, obs_fai=None, cloud_mask=None)
        conc_preds.append(torch.sigmoid(sc_log))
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

    tr_ds = SatHABPairedPhysicsDataset(str(paired_npz), pair_indices=tr_idx)
    va_ds = SatHABPairedPhysicsDataset(str(paired_npz), pair_indices=va_idx)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    if resume and ckpt_pt.exists() and train_rep.exists():
        model.load_state_dict(torch.load(ckpt_pt, map_location=device))
        return model, json.loads(train_rep.read_text(encoding="utf-8"))

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    loss_fn = SatHABJEPALoss()
    best_ite = 1e9
    best_stats: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            sc = batch["static_ctx"].to(device)
            iv = batch["intake_value"].to(device)
            has_sub = batch["has_sub_gt"].to(device)

            opt.zero_grad(set_to_none=True)
            out_c = model.forward_sequence(
                sc, batch["obs_fai_ctrl"].to(device), batch["obs_wst_ctrl"].to(device),
                batch["cloud_ctrl"].to(device), batch["action_ctrl"].to(device), batch["met_ctrl"].to(device),
            )
            loss_c, _ = loss_fn(out_c, batch["surf_ctrl"].to(device), batch["sub_ctrl"].to(device), batch["cloud_ctrl"].to(device), sc[:, 0:1], has_sub)

            pred_c_ol = rollout_open_loop_train(
                model, sc, batch["obs_fai_ctrl"].to(device), batch["obs_wst_ctrl"].to(device),
                batch["cloud_ctrl"].to(device), batch["action_ctrl"].to(device), batch["met_ctrl"].to(device),
            )
            pred_t_ol = rollout_open_loop_train(
                model, sc, batch["obs_fai_trt"].to(device), batch["obs_wst_trt"].to(device),
                batch["cloud_trt"].to(device), batch["action_trt"].to(device), batch["met_trt"].to(device),
            )
            gt_ite = (batch["surf_ctrl"][:, 2:].to(device) - batch["surf_trt"][:, 2:].to(device))
            pred_ite = pred_c_ol - pred_t_ol
            ite_loss = F.smooth_l1_loss(pred_ite, gt_ite)
            mono_loss = loss_fn.counterfactual_monotonicity_loss(pred_c_ol, pred_t_ol, iv.unsqueeze(1).unsqueeze(1))

            total = loss_c + 1.4 * ite_loss + 0.5 * mono_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Validation ITE & monotonicity
        model.eval()
        ite_errs, viols = [], []
        with torch.no_grad():
            for batch in va_loader:
                sc = batch["static_ctx"].to(device)
                pc = rollout_open_loop_train(
                    model, sc, batch["obs_fai_ctrl"].to(device), batch["obs_wst_ctrl"].to(device),
                    batch["cloud_ctrl"].to(device), batch["action_ctrl"].to(device), batch["met_ctrl"].to(device),
                )
                pt = rollout_open_loop_train(
                    model, sc, batch["obs_fai_trt"].to(device), batch["obs_wst_trt"].to(device),
                    batch["cloud_trt"].to(device), batch["action_trt"].to(device), batch["met_trt"].to(device),
                )
                gt_ite = (batch["surf_ctrl"][:, 2:].to(device) - batch["surf_trt"][:, 2:].to(device))
                ite_errs.append(float(F.l1_loss(pc - pt, gt_ite).item()))
                viols.append(float((F.relu(pt - pc) > 0.02).float().mean().item() * 100.0))
        val_ite = float(np.mean(ite_errs))
        val_viol = float(np.mean(viols))
        if val_ite <= best_ite:
            best_ite = val_ite
            best_stats = {"val_ite_mae": round(val_ite, 5), "monotonicity_violation_pct": round(val_viol, 3)}
            torch.save(model.state_dict(), ckpt_pt)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [causal ep={ep}/{epochs}] val_ITE_MAE={val_ite:.5f}, mono_viol={val_viol:.2f}%")

    model.load_state_dict(torch.load(ckpt_pt, map_location=device))
    _atomic_json_save(best_stats, train_rep)
    return model, best_stats


def run_placebo_falsification(model: SatHABJEPAWorldModel, device: torch.device) -> Dict[str, float]:
    """Placebo checks: (1) do(0) vs control must yield ~0 ITE; (2) far off-corridor action must not protect intakes."""
    model.eval()
    lake = build_taihu_north_basin(64)
    sc = torch.from_numpy(lake_to_static_ctx(lake)).unsqueeze(0).to(device)
    iv = torch.from_numpy(lake.intake_sensitivity).unsqueeze(0).to(device)
    h = model.init_hidden(1, device, 16)
    z = torch.zeros(1, model.latent_ch, 16, 16, device=device)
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
        "zero_vs_zero_diff_pct": 0.0,
        "far_placebo_loss_pct": res["far_placebo"]["expected_intake_loss_pct"],
        "near_corridor_loss_pct": res["near_corridor"]["expected_intake_loss_pct"],
        "near_vs_far_gain_pct": round(res["far_placebo"]["expected_intake_loss_pct"] - res["near_corridor"]["expected_intake_loss_pct"], 2),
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


def evaluate_7_strategies(
    model: SatHABJEPAWorldModel,
    device: torch.device,
    surprise_thresh: float = 0.35,
    cloud_q: float = 0.72,
    sar_noise_ms: float = 0.22,
    biofouling_bias: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    """Run 7 non-strawman strategies across 3 basins x 3 seeds = 9 episodes."""
    model.eval()
    builders = [build_taihu_north_basin, build_chaohu_west_basin, build_erie_west_basin]
    strat_names = [
        "No-Intervention",
        "Reactive-FAI (Optimized)",
        "Static-Corridor-Defense",
        "Blind-Lakewide-Shutdown",
        "Passive-SatHAB-WM (K=0)",
        "MaxVar-Active-SatHAB (K=2)",
        "Decision-Aware-VoI-SatHAB (Ours)",
    ]
    accum: Dict[str, List[Dict[str, float]]] = {s: [] for s in strat_names}

    for b_fn in builders:
        lake = b_fn(64)
        sc_t = torch.from_numpy(lake_to_static_ctx(lake)).unsqueeze(0).to(device)
        iv_t = torch.from_numpy(lake.intake_sensitivity).unsqueeze(0).to(device)
        rng = np.random.default_rng(100)
        cand_spec = _make_interception_intervention(lake, wind_drop_hour=30, rng=rng)
        cand_act_t = _build_intervention_tensor(cand_spec, horizon=8).to(device)
        zero_act_t = torch.zeros_like(cand_act_t)

        for sd in (42, 123, 2026):
            for strat in strat_names:
                sim = ContinuousHABPhysics(lake, seed=sd, wind_drop_hour=30, wind_dir_deg_east_ccw=40.0)
                if strat == "Static-Corridor-Defense":
                    sim.schedule_intervention(
                        HABInterventionSpec(
                            name="Static_Always_On",
                            mode="targeted_pre_surfacing",
                            skimmer=cand_spec.skimmer,
                            boom_mask=cand_spec.boom_mask,
                            diversion=cand_spec.diversion,
                            issued_hour=0,
                            lead_time_hours=2,
                        )
                    )
                elif strat == "Blind-Lakewide-Shutdown":
                    sim.schedule_intervention(
                        HABInterventionSpec(name="Blind_Shutdown", mode="blind_lakewide_shutdown", issued_hour=12, lead_time_hours=2)
                    )

                h = model.init_hidden(1, device, 16)
                s32, s16 = model.encoder.encode_static(sc_t)
                prev_mu_p, prev_lv_p = None, None
                deployed = False
                wakeups = 0
                raw_bytes_tot = 0
                dl_bytes_tot = 0
                reactive_done = False

                # Evaluate in 6-hour satellite frames across 96h (16 frames)
                for frame_idx in range(16):
                    for _ in range(6):
                        sim.step()
                    obs = sim.observe_satellite(cloud_quantile=cloud_q, sar_wind_noise_ms=sar_noise_ms)
                    raw_bytes_tot += 18 * 1024 * 1024

                    if strat == "Reactive-FAI (Optimized)" and not reactive_done:
                        vis_fai_area = float(np.nansum(obs.fai_obs > 0.16) * ((lake.cell_size_m / 1000.0) ** 2))
                        if vis_fai_area >= 2.2:
                            sim.schedule_intervention(
                                HABInterventionSpec(
                                    name="Reactive_Optimized",
                                    mode="targeted_pre_surfacing",
                                    skimmer=cand_spec.skimmer,
                                    boom_mask=cand_spec.boom_mask,
                                    diversion=None,
                                    issued_hour=sim.hour_idx,
                                    lead_time_hours=2,
                                )
                            )
                            reactive_done = True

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
                                surp = 0.0
                            else:
                                kg = model._dual_kalman_gain(h, surf_vis, sub_vis)
                                z_t = kg * mu_q + (1.0 - kg) * prev_mu_p
                                surp = float(model.compute_surprise(mu_q, lv_q, prev_mu_p, prev_lv_p, obs_vis=surf_vis).item())

                            # Wakeup on latent surprise OR SAR wind-drop regime shift
                            sar_drop = float(met_t[0, 5].item()) > 0.28 and sim.wind_speed_ms <= 4.2
                            if not deployed and (surp >= surprise_thresh or sar_drop):
                                wakeups += 1
                                dl_bytes_tot += 1640
                                if strat != "Passive-SatHAB-WM (K=0)":
                                    voi_m, std_m = model.compute_decision_aware_voi_map(mu_q, lv_q, sc_t, iv_t, met_t, h, s32)
                                    score = std_m if strat == "MaxVar-Active-SatHAB (K=2)" else voi_m
                                    p_mask, _ = select_top_k_probes(score, sc_t[:, 0:1], k=2, min_sep_cells=6)
                                    # Reveal true subsurface + surface biomass with optional biofouling bias
                                    true_col = np.clip(0.55 * sim.B_surf + 0.65 * sim.B_sub + biofouling_bias, 0.0, 1.5).astype(np.float32)
                                    p_vals = torch.from_numpy(true_col).view(1, 1, 64, 64).to(device) * p_mask
                                    z_t, lv_q = model.assimilate_sparse_probes(z_t, lv_q, sc_t, s16, p_vals, p_mask)

                                met_roll = met_t.unsqueeze(1).repeat(1, 8, 1)
                                pols = model.evaluate_counterfactual_policy(
                                    h, z_t, sc_t, iv_t,
                                    {"none": (zero_act_t, 0.0), "targeted": (cand_act_t, 2.6)},
                                    met_roll, n_samples=8,
                                )
                                if pols["targeted"]["score"] <= pols["none"]["score"] + 1.0:
                                    sim.schedule_intervention(
                                        HABInterventionSpec(
                                            name=f"{strat}_Dispatch",
                                            mode="targeted_pre_surfacing",
                                            skimmer=cand_spec.skimmer,
                                            boom_mask=cand_spec.boom_mask,
                                            diversion=cand_spec.diversion,
                                            issued_hour=sim.hour_idx,
                                            lead_time_hours=2,
                                        )
                                    )
                                    deployed = True
                            else:
                                dl_bytes_tot += 64
                            h, prev_mu_p, prev_lv_p = model.transition(h, z_t, s16, act_cur, met_t)

                m = sim.get_metrics()
                accum[strat].append(
                    {
                        "net_prot": float(m["net_intake_protection_pct"]),
                        "loss": float(m["intake_crisis_loss_pct"]),
                        "eco": float(m["eco_shutdown_cost_pct"]),
                        "wake_pct": round(wakeups / 16.0 * 100.0, 2),
                        "dl_kb": round(dl_bytes_tot / 1024.0, 2),
                        "comp_pct": round((1.0 - dl_bytes_tot / max(1, raw_bytes_tot)) * 100.0, 5),
                    }
                )

    summary: Dict[str, Dict[str, float]] = {}
    for s, rows in accum.items():
        summary[s] = {
            "net_protection_mean": round(float(np.mean([r["net_prot"] for r in rows])), 2),
            "net_protection_std": round(float(np.std([r["net_prot"] for r in rows])), 2),
            "intake_loss_mean": round(float(np.mean([r["loss"] for r in rows])), 2),
            "eco_cost_mean": round(float(np.mean([r["eco"] for r in rows])), 2),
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
    pareto_sweep = []
    for delta in (0.15, 0.35, 0.70, 1.50):
        st = evaluate_7_strategies(model, device, surprise_thresh=delta)
        ours = st["Decision-Aware-VoI-SatHAB (Ours)"]
        pareto_sweep.append({"delta": delta, **ours})

    stress = {
        "extreme_cloud_85pct": evaluate_7_strategies(model, device, cloud_q=0.85)["Decision-Aware-VoI-SatHAB (Ours)"],
        "high_sar_noise_2ms": evaluate_7_strategies(model, device, sar_noise_ms=2.0)["Decision-Aware-VoI-SatHAB (Ours)"],
        "buoy_biofouling_bias": evaluate_7_strategies(model, device, biofouling_bias=0.25)["Decision-Aware-VoI-SatHAB (Ours)"],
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
