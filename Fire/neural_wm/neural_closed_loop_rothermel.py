"""Experiment 2B: Paired Rothermel Counterfactual Training & True Neural Closed-Loop Intervention."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
FIRE_DIR = SCRIPT_DIR.parent
PHYSICS_DIR = FIRE_DIR / "physics_sim"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PHYSICS_DIR) not in sys.path:
    sys.path.insert(0, str(PHYSICS_DIR))

from dataset_bridge import export_neural_wm_dataset, terrain_to_static_ctx
from export_web_3d_scene import build_palisades_sh7_terrain
from model import OnnxStepWrapper, SatFireJEPALoss, SatFireJEPAWorldModel
from rothermel_solver import (
    BulldozerCrew,
    ContinuousWildfirePhysics,
    TerrainSpec,
)

RESERVE_CANDIDATES: List[Tuple[str, List[Tuple[int, int]], int]] = [
    ("CloseIn_Upper_50m", [(16, 36), (28, 46)], 1),
    ("MidCanyon_Line_100m", [(26, 12), (34, 24), (44, 34)], 2),
    ("WUI_InnerShield_100m", [(36, 4), (42, 16), (48, 28), (58, 34)], 2),
    ("Coastal_Fallback_100m", [(42, 2), (50, 14), (58, 24)], 2),
]


class PairedPhysicsDataset(Dataset):
    """Loads paired (control vs firebreak) Rothermel episodes from .npz."""

    def __init__(self, npz_data: Dict[str, np.ndarray], pair_indices: np.ndarray) -> None:
        self.static_ctx = npz_data["static_ctx"]
        self.wui_value = npz_data["wui_value"]
        self.goes = npz_data["goes"]
        self.smoke = npz_data["smoke"]
        self.action = npz_data["action"]
        self.wind = npz_data["wind"]
        self.active = npz_data["active"]
        self.burned = npz_data["burned"]
        self.pair_indices = pair_indices

    def __len__(self) -> int:
        return len(self.pair_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        p = int(self.pair_indices[idx])
        i0, i1 = 2 * p, 2 * p + 1
        return {
            "static_ctx": torch.from_numpy(self.static_ctx[i0]),
            "wui_value": torch.from_numpy(self.wui_value[i0]),
            "goes_ctrl": torch.from_numpy(self.goes[i0]),
            "smoke_ctrl": torch.from_numpy(self.smoke[i0]),
            "action_ctrl": torch.from_numpy(self.action[i0]),
            "wind_ctrl": torch.from_numpy(self.wind[i0]),
            "active_ctrl": torch.from_numpy(self.active[i0]),
            "burned_ctrl": torch.from_numpy(self.burned[i0]),
            "goes_trt": torch.from_numpy(self.goes[i1]),
            "smoke_trt": torch.from_numpy(self.smoke[i1]),
            "action_trt": torch.from_numpy(self.action[i1]),
            "wind_trt": torch.from_numpy(self.wind[i1]),
            "active_trt": torch.from_numpy(self.active[i1]),
            "burned_trt": torch.from_numpy(self.burned[i1]),
        }


def crew_to_action_tensor(
    name: str,
    pts: List[Tuple[int, int]],
    width: int,
    base_mask: np.ndarray,
    horizon: int,
    n: int = 64,
) -> torch.Tensor:
    """Build (1, horizon, 2, 64, 64) action tensor combining existing + candidate firebreak."""
    mask = base_mask.copy()
    crew = BulldozerCrew(name, waypoints=pts, width_cells=width, speed_cells_per_step=2.6, start_step=0)
    half = max(0, width - 1)
    for r, c in crew._path:
        r0, r1 = max(0, r - half), min(n, r + half + 1)
        c0, c1 = max(0, c - half), min(n, c + half + 1)
        mask[r0:r1, c0:c1] = 1.0
    act_frame = np.stack([mask, mask * (0.5 * width)], axis=0).astype(np.float32)
    act_seq = np.repeat(act_frame[None, None, ...], horizon, axis=1)
    return torch.from_numpy(act_seq)


def rollout_open_loop_train(
    model: SatFireJEPAWorldModel,
    ctx: torch.Tensor,
    g_prefix: torch.Tensor,
    s_prefix: torch.Tensor,
    a_seq: torch.Tensor,
    w_seq: torch.Tensor,
    prefix_steps: int = 2,
    monotone_burned: bool = True,
) -> torch.Tensor:
    """Assimilate prefix_steps with GOES, then roll open-loop through transition+probe (differentiable)."""
    s32, s16 = model.encoder.encode_static(ctx)
    b_sz, t_len = a_seq.shape[:2]
    h = model.init_hidden(b_sz, ctx.device, spatial_size=ctx.shape[-1] // 4)
    h32 = model.init_h32(b_sz, ctx.device, ctx.shape[-2] // 2, ctx.shape[-1] // 2)
    hp_zero = torch.zeros(1, device=ctx.device, dtype=ctx.dtype)
    hp_one = torch.ones(1, device=ctx.device, dtype=ctx.dtype)
    z = torch.zeros(b_sz, model.latent_ch, ctx.shape[-1] // 4, ctx.shape[-1] // 4, device=ctx.device)
    prev_mu_p, prev_lv_p = None, None
    burn_logit_mem = model.init_burn_logit(b_sz, ctx.device, ctx.shape[-2], ctx.shape[-1])
    for t in range(min(prefix_steps, t_len - 1)):
        mu_q, _ = model.encoder.encode_obs(h, s16, g_prefix[:, t], s_prefix[:, t])
        obs_vis = 1.0 - torch.nn.functional.interpolate(s_prefix[:, t], size=mu_q.shape[-2:], mode="nearest")
        if t == 0 or prev_mu_p is None:
            z = mu_q
            prev_burn_prob = torch.zeros_like(burn_logit_mem)
        else:
            k_g = torch.sigmoid(model.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
            z = k_g * mu_q + (1.0 - k_g) * prev_mu_p
            prev_burn_prob = torch.sigmoid(burn_logit_mem)
        _, raw_burn_l, _, h32 = model.probe(
            h, z, ctx, s32, g_prefix[:, t], s_prefix[:, t], prev_burn_prob,
            h32_prev=h32, has_prior=(hp_zero if t == 0 else hp_one),
        )
        if monotone_burned and t > 0:
            burn_logit_mem = burn_logit_mem + torch.nn.functional.softplus(raw_burn_l - burn_logit_mem)
        else:
            burn_logit_mem = raw_burn_l
        h, prev_mu_p, prev_lv_p = model.transition(h, z, s16, a_seq[:, t], w_seq[:, t])

    burn_logits = []
    for t in range(prefix_steps, t_len):
        h, mu_p, _ = model.transition(h, z, s16, a_seq[:, t], w_seq[:, t])
        z = mu_p
        _, raw_burn_l, _, h32 = model.probe(
            h, z, ctx, s32, goes_obs=None, smoke_mask=None, prev_burn_prob=torch.sigmoid(burn_logit_mem),
            h32_prev=h32, has_prior=hp_one,
        )
        burn_l = (burn_logit_mem + torch.nn.functional.softplus(raw_burn_l - burn_logit_mem)) if monotone_burned else raw_burn_l
        burn_logit_mem = burn_l
        burn_logits.append(burn_l)
    return torch.stack(burn_logits, dim=1)


def _atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_causal_world_model(
    model: SatFireJEPAWorldModel,
    train_loader: DataLoader,
    epochs: int,
    lr: float,
    mono_weight: float,
    use_amp: bool,
    device: torch.device,
    save_path: Path,
    resume_path: Path | None = None,
    save_every: int = 5,
    resume: bool = False,
) -> float:
    criterion = SatFireJEPALoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    best_loss = float("inf")
    start_ep = 1
    if resume and resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        best_loss = float(ck.get("best_loss", float("inf")))
        start_ep = int(ck.get("epoch", 0)) + 1
        print(f"[CausalTrain] Resuming from epoch {start_ep}/{epochs} (best_loss={best_loss:.4f})")

    for ep in range(start_ep, epochs + 1):
        model.train()
        ep_loss = 0.0
        stepped = False
        for batch in train_loader:
            ctx = batch["static_ctx"].to(device)
            wui = batch["wui_value"].to(device)
            wui_norm = wui / (wui.sum(dim=(-2, -1), keepdim=True) + 1e-8)
            g0, s0, a0, w0 = batch["goes_ctrl"].to(device), batch["smoke_ctrl"].to(device), batch["action_ctrl"].to(device), batch["wind_ctrl"].to(device)
            act0, burn0 = batch["active_ctrl"].to(device), batch["burned_ctrl"].to(device)
            g1, s1, a1, w1 = batch["goes_trt"].to(device), batch["smoke_trt"].to(device), batch["action_trt"].to(device), batch["wind_trt"].to(device)
            act1, burn1 = batch["active_trt"].to(device), batch["burned_trt"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out0 = model.forward_sequence(ctx, g0, s0, a0, w0)
                out1 = model.forward_sequence(ctx, g1, s1, a1, w1)
                l0, _ = criterion(out0, act0, burn0, g0, smoke_mask=s0)
                l1, _ = criterion(out1, act1, burn1, g1, smoke_mask=s1)

                # Direct open-loop counterfactual supervision (no GOES cheating!)
                ol_burn0 = rollout_open_loop_train(model, ctx, g0, s0, a0, w0, prefix_steps=2)
                ol_burn1 = rollout_open_loop_train(model, ctx, g1, s1, a1, w1, prefix_steps=2)
                ol_l0 = torch.nn.functional.binary_cross_entropy_with_logits(ol_burn0, burn0[:, 2:])
                ol_l1 = torch.nn.functional.binary_cross_entropy_with_logits(ol_burn1, burn1[:, 2:])
                mono = criterion.counterfactual_monotonicity_loss(ol_burn0, ol_burn1)

                p0_fin = torch.sigmoid(ol_burn0[:, -1, 0])
                p1_fin = torch.sigmoid(ol_burn1[:, -1, 0])
                pred_ite = ((p0_fin - p1_fin) * wui_norm).sum(dim=(-2, -1)) * 100.0
                true_ite = ((burn0[:, -1, 0] - burn1[:, -1, 0]) * wui_norm).sum(dim=(-2, -1)) * 100.0
                ite_loss = torch.nn.functional.smooth_l1_loss(pred_ite, true_ite)

                loss = 0.5 * (l0 + l1) + 0.8 * 0.5 * (ol_l0 + ol_l1) + mono_weight * mono + 0.12 * ite_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= prev_scale
            ep_loss += float(loss.item())

        if stepped:
            scheduler.step()
        avg_l = ep_loss / max(1, len(train_loader))
        if avg_l < best_loss:
            best_loss = avg_l
            _atomic_torch_save({"model": model.state_dict(), "epoch": ep, "loss": best_loss}, save_path)
        if resume_path is not None and (ep % max(1, save_every) == 0 or ep == epochs):
            _atomic_torch_save(
                {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_loss": best_loss,
                },
                resume_path,
            )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[CausalTrain] Epoch {ep:02d}/{epochs} | Loss={avg_l:.4f}")
    if resume_path is not None and resume_path.exists():
        resume_path.unlink(missing_ok=True)
    return best_loss


def export_causal_onnx(
    model: SatFireJEPAWorldModel,
    out_dir: Path,
    iters: int = 30,
) -> Dict[str, object]:
    """Export trained causal SatFireJEPAWorldModel to FP32/INT8 ONNX and benchmark CPU latency."""
    try:
        import onnxruntime as ort

        model_cpu = model.to("cpu").eval()
        wrapper = OnnxStepWrapper(model_cpu).eval()
        h_prev = torch.zeros(1, 96, 16, 16)
        mu_p = torch.zeros(1, 64, 16, 16)
        lv_p = torch.zeros(1, 64, 16, 16)
        static_ctx = torch.randn(1, 5, 64, 64)
        goes_obs = torch.rand(1, 1, 8, 8)
        smoke_mask = torch.zeros(1, 1, 8, 8)
        action_eff = torch.zeros(1, 2, 64, 64)
        wind_vec = torch.zeros(1, model.wind_dim, dtype=torch.float32)
        wind_vec[0, :3] = torch.tensor([0.85, 0.71, -0.70])
        has_prior = torch.tensor([1.0], dtype=torch.float32)
        burn_logit_prev = torch.full((1, 1, 64, 64), -6.0, dtype=torch.float32)
        h32_prev = torch.zeros(1, model_cpu.h32_ch, 32, 32, dtype=torch.float32)

        fp32_path = out_dir / "satfire_wm_causal_fp32.onnx"
        export_kwargs: Dict[str, object] = {
            "input_names": [
                "h_prev",
                "mu_prior_prev",
                "logvar_prior_prev",
                "static_ctx",
                "goes_obs",
                "smoke_mask",
                "action_eff",
                "wind_vec",
                "has_prior",
                "burn_logit_prev",
                "h32_prev",
            ],
            "output_names": [
                "h_next",
                "mu_prior_next",
                "logvar_prior_next",
                "active_prob",
                "burned_prob",
                "goes_pred",
                "surprise",
                "burn_logit_next",
                "h32_next",
            ],
            "opset_version": 17,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        torch.onnx.export(
            wrapper,
            (h_prev, mu_p, lv_p, static_ctx, goes_obs, smoke_mask, action_eff, wind_vec, has_prior, burn_logit_prev, h32_prev),
            str(fp32_path),
            **export_kwargs,
        )
        fp32_mb = round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3)
        print(f"Exported Causal FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB)")

        int8_path = out_dir / "satfire_wm_causal_int8.onnx"
        int8_mb = 0.0
        bench_path = fp32_path
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
            int8_mb = round(int8_path.stat().st_size / (1024.0 * 1024.0), 3)
            bench_path = int8_path
            print(f"Quantized Causal INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")
        except Exception as q_exc:
            print(f"Causal INT8 quantization skipped ({q_exc}); benchmarking FP32 ONNX.")

        sess = ort.InferenceSession(str(bench_path), providers=["CPUExecutionProvider"])
        feed = {
            "h_prev": h_prev.numpy(),
            "mu_prior_prev": mu_p.numpy(),
            "logvar_prior_prev": lv_p.numpy(),
            "static_ctx": static_ctx.numpy(),
            "goes_obs": goes_obs.numpy(),
            "smoke_mask": smoke_mask.numpy(),
            "action_eff": action_eff.numpy(),
            "wind_vec": wind_vec.numpy(),
            "has_prior": has_prior.numpy(),
            "burn_logit_prev": burn_logit_prev.numpy(),
            "h32_prev": h32_prev.numpy(),
        }
        for _ in range(5):
            sess.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(max(1, iters)):
            sess.run(None, feed)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)
        fps = 1000.0 / max(1e-6, avg_ms)
        print(f"Causal ONNX CPU Latency: {avg_ms:.2f} ms/frame ({fps:.1f} FPS)")
        return {
            "status": "ok",
            "fp32_path": str(fp32_path),
            "fp32_mb": fp32_mb,
            "int8_path": str(int8_path) if int8_mb > 0 else "",
            "int8_mb": int8_mb,
            "cpu_latency_ms": round(avg_ms, 2),
            "cpu_fps": round(fps, 1),
        }
    except Exception as exc:
        print(f"Causal ONNX export skipped ({exc}).")
        return {"status": "skipped", "error": str(exc)}


@torch.no_grad()
def evaluate_counterfactual_ite(
    model: SatFireJEPAWorldModel,
    test_loader: DataLoader,
    device: torch.device,
    monotone_burned: bool = True,
) -> Dict[str, object]:
    """Evaluate counterfactual Individual Treatment Effect (ITE) accuracy on held-out pairs."""
    model.eval()
    pred_ites: List[float] = []
    true_ites: List[float] = []
    mono_violations = 0
    total_pairs = 0

    for batch in test_loader:
        ctx = batch["static_ctx"].to(device)
        wui = batch["wui_value"].to(device)
        wui_norm = wui / (wui.sum(dim=(-2, -1), keepdim=True) + 1e-8)

        # Assimilate prefix t=0..1, then roll out t=2..T-1 counterfactually
        g0, s0, a0, w0 = batch["goes_ctrl"].to(device), batch["smoke_ctrl"].to(device), batch["action_ctrl"].to(device), batch["wind_ctrl"].to(device)
        a1, w1 = batch["action_trt"].to(device), batch["wind_trt"].to(device)
        burn0, burn1 = batch["burned_ctrl"].to(device), batch["burned_trt"].to(device)

        s32, s16 = model.encoder.encode_static(ctx)
        b_sz, t_len = g0.shape[:2]
        h = model.init_hidden(b_sz, device, spatial_size=ctx.shape[-1] // 4)
        h32 = model.init_h32(b_sz, device, ctx.shape[-2] // 2, ctx.shape[-1] // 2)
        hp_zero = torch.zeros(1, device=device, dtype=ctx.dtype)
        hp_one = torch.ones(1, device=device, dtype=ctx.dtype)
        z = torch.zeros(b_sz, model.latent_ch, ctx.shape[-1] // 4, ctx.shape[-1] // 4, device=device)
        burn_logit_mem = model.init_burn_logit(b_sz, device, ctx.shape[-2], ctx.shape[-1])
        prev_mu_p, prev_lv_p = None, None
        for t in range(min(2, t_len - 1)):
            mu_q, lv_q = model.encoder.encode_obs(h, s16, g0[:, t], s0[:, t])
            obs_vis = 1.0 - torch.nn.functional.interpolate(s0[:, t], size=mu_q.shape[-2:], mode="nearest")
            if t == 0 or prev_mu_p is None:
                z = mu_q
                prev_bp = torch.zeros_like(burn_logit_mem)
            else:
                k_g = torch.sigmoid(model.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
                z = k_g * mu_q + (1.0 - k_g) * prev_mu_p
                prev_bp = torch.sigmoid(burn_logit_mem)
            _, raw_bl, _, h32 = model.probe(
                h, z, ctx, s32, g0[:, t], s0[:, t], prev_bp,
                h32_prev=h32, has_prior=(hp_zero if t == 0 else hp_one),
            )
            burn_logit_mem = (burn_logit_mem + torch.nn.functional.softplus(raw_bl - burn_logit_mem)) if (monotone_burned and t > 0) else raw_bl
            h, prev_mu_p, prev_lv_p = model.transition(h, z, s16, a0[:, t], w0[:, t])

        r0 = model.imagine_rollout(h, z, ctx, a0[:, 2:], w0[:, 2:], deterministic=True, monotone_burned=monotone_burned, burn_logit_init=burn_logit_mem, h32_init=h32)
        r1 = model.imagine_rollout(h, z, ctx, a1[:, 2:], w1[:, 2:], deterministic=True, monotone_burned=monotone_burned, burn_logit_init=burn_logit_mem, h32_init=h32)
        p_loss0 = (r0["burned_probs"][:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0
        p_loss1 = (r1["burned_probs"][:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0
        t_loss0 = (burn0[:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0
        t_loss1 = (burn1[:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0

        p_ite = (p_loss0 - p_loss1).cpu().numpy()
        t_ite = (t_loss0 - t_loss1).cpu().numpy()
        for pi, ti in zip(p_ite.tolist(), t_ite.tolist()):
            pred_ites.append(pi)
            true_ites.append(ti)
            if pi < -0.05:
                mono_violations += 1
            total_pairs += 1

    pred_arr = np.array(pred_ites, dtype=np.float32)
    true_arr = np.array(true_ites, dtype=np.float32)
    mae = float(np.mean(np.abs(pred_arr - true_arr))) if total_pairs > 0 else 0.0
    corr = float(np.corrcoef(pred_arr, true_arr)[0, 1]) if total_pairs > 1 and np.std(pred_arr) > 1e-6 and np.std(true_arr) > 1e-6 else 0.0
    viol_pct = 100.0 * mono_violations / max(1, total_pairs)
    return {
        "num_test_pairs": total_pairs,
        "ite_mae_pct": round(mae, 3),
        "ite_pearson_r": round(corr, 3),
        "monotonicity_violation_pct": round(viol_pct, 2),
        "pred_ite_list": [round(x, 3) for x in pred_ites],
        "true_ite_list": [round(x, 3) for x in true_ites],
    }


@torch.no_grad()
def evaluate_placebo_causality(
    model: SatFireJEPAWorldModel,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Causal Placebo Test: irrelevant upwind firebreak should yield ITE ~ 0% vs tactical downwind line."""
    model.eval()
    tactical_ites: List[float] = []
    placebo_ites: List[float] = []

    for batch in test_loader:
        ctx = batch["static_ctx"].to(device)
        wui = batch["wui_value"].to(device)
        wui_norm = wui / (wui.sum(dim=(-2, -1), keepdim=True) + 1e-8)
        g0, s0, a0, w0 = batch["goes_ctrl"].to(device), batch["smoke_ctrl"].to(device), batch["action_ctrl"].to(device), batch["wind_ctrl"].to(device)
        a1, w1 = batch["action_trt"].to(device), batch["wind_trt"].to(device)
        burn0 = batch["burned_ctrl"].to(device)

        s32, s16 = model.encoder.encode_static(ctx)
        b_sz, t_len, _, hh, ww = a0.shape[0], g0.shape[1], 1, ctx.shape[-2], ctx.shape[-1]
        h = model.init_hidden(b_sz, device, spatial_size=ww // 4)
        h32 = model.init_h32(b_sz, device, hh // 2, ww // 2)
        hp_zero = torch.zeros(1, device=device, dtype=ctx.dtype)
        hp_one = torch.ones(1, device=device, dtype=ctx.dtype)
        z = torch.zeros(b_sz, model.latent_ch, hh // 4, ww // 4, device=device)
        burn_logit_mem = model.init_burn_logit(b_sz, device, hh, ww)
        prev_mu_p = None
        for t in range(min(2, t_len - 1)):
            mu_q, _ = model.encoder.encode_obs(h, s16, g0[:, t], s0[:, t])
            obs_vis = 1.0 - torch.nn.functional.interpolate(s0[:, t], size=mu_q.shape[-2:], mode="nearest")
            if t == 0 or prev_mu_p is None:
                z = mu_q
                prev_bp = torch.zeros_like(burn_logit_mem)
            else:
                k_g = torch.sigmoid(model.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
                z = k_g * mu_q + (1.0 - k_g) * prev_mu_p
                prev_bp = torch.sigmoid(burn_logit_mem)
            _, raw_bl, _, h32 = model.probe(
                h, z, ctx, s32, g0[:, t], s0[:, t], prev_bp,
                h32_prev=h32, has_prior=(hp_zero if t == 0 else hp_one),
            )
            burn_logit_mem = (burn_logit_mem + torch.nn.functional.softplus(raw_bl - burn_logit_mem)) if t > 0 else raw_bl
            h, prev_mu_p, _ = model.transition(h, z, s16, a0[:, t], w0[:, t])

        # Build placebo firebreak in corner farthest from burned/WUI regions
        a_placebo = a0.clone()
        for bi in range(b_sz):
            b_final = burn0[bi, -1, 0]
            w_map = wui[bi]
            corners = [(2, 2), (2, ww - 16), (hh - 6, 2), (hh - 6, ww - 16)]
            best_c = min(
                corners,
                key=lambda rc: float(b_final[rc[0]:rc[0]+4, rc[1]:rc[1]+14].sum() + 50.0 * w_map[rc[0]:rc[0]+4, rc[1]:rc[1]+14].sum()),
            )
            a_placebo[bi, 2:, 0, best_c[0]:best_c[0]+4, best_c[1]:best_c[1]+14] = 1.0
            a_placebo[bi, 2:, 1, best_c[0]:best_c[0]+4, best_c[1]:best_c[1]+14] = 0.5

        r_ctrl = model.imagine_rollout(h, z, ctx, a0[:, 2:], w0[:, 2:], deterministic=True, burn_logit_init=burn_logit_mem, h32_init=h32)
        r_plac = model.imagine_rollout(h, z, ctx, a_placebo[:, 2:], w0[:, 2:], deterministic=True, burn_logit_init=burn_logit_mem, h32_init=h32)
        r_tact = model.imagine_rollout(h, z, ctx, a1[:, 2:], w1[:, 2:], deterministic=True, burn_logit_init=burn_logit_mem, h32_init=h32)

        l_ctrl = (r_ctrl["burned_probs"][:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0
        l_plac = (r_plac["burned_probs"][:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0
        l_tact = (r_tact["burned_probs"][:, -1, 0] * wui_norm).sum(dim=(-2, -1)) * 100.0

        tactical_ites.extend((l_ctrl - l_tact).cpu().tolist())
        placebo_ites.extend((l_ctrl - l_plac).cpu().tolist())

    tact_mean = float(np.mean(tactical_ites)) if tactical_ites else 0.0
    plac_mean = float(np.mean(placebo_ites)) if placebo_ites else 0.0
    plac_abs = float(np.mean(np.abs(placebo_ites))) if placebo_ites else 0.0
    return {
        "tactical_ite_mean_pct": round(tact_mean, 3),
        "placebo_ite_mean_pct": round(plac_mean, 3),
        "placebo_abs_mean_pct": round(plac_abs, 3),
        "causal_specificity_ratio": round(tact_mean / max(0.25, plac_abs), 2),
    }


@torch.no_grad()
def run_neural_closed_loop_episode(
    model: SatFireJEPAWorldModel,
    terrain: TerrainSpec,
    strategy: str,
    seed: int,
    device: torch.device,
    steps: int = 72,
    dt_min: float = 2.4,
    frame_stride: int = 3,
    surprise_thresh: float = 0.08,
) -> Dict[str, object]:
    """Run 72-step SH7 Palisades episode driven purely by PyTorch SatFireJEPAWorldModel."""
    model.eval()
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

    if strategy in ("neural_closed_loop", "static_plan"):
        sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Alpha", [(12, 28), (24, 40), (34, 48)], width_cells=1, speed_cells_per_step=2.5, start_step=1))
        sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Bravo", [(20, 18), (28, 28), (38, 38)], width_cells=1, speed_cells_per_step=2.4, start_step=2))
        if strategy == "static_plan":
            sim.add_bulldozer_crew(BulldozerCrew("Bulldozer_Charlie", [(18, 34), (30, 44), (40, 52)], width_cells=2, speed_cells_per_step=2.6, start_step=3))

    static_ctx = torch.from_numpy(terrain_to_static_ctx(terrain))[None, ...].to(device)
    wui_t = torch.from_numpy(terrain.wui_value.astype(np.float32))[None, ...].to(device)
    s32, s16 = model.encoder.encode_static(static_ctx)
    h = model.init_hidden(1, device, spatial_size=n // 4)
    h32 = model.init_h32(1, device, n // 2, n // 2)
    hp_zero = torch.zeros(1, device=device, dtype=static_ctx.dtype)
    hp_one = torch.ones(1, device=device, dtype=static_ctx.dtype)
    burn_logit_mem = model.init_burn_logit(1, device, n, n)
    prev_mu_p, prev_lv_p = None, None
    est_wind = torch.tensor([[0.35, 0.71, -0.70]], dtype=torch.float32, device=device)

    charlie_dispatched = strategy == "static_plan"
    selected_line = "Static_Front_100m" if strategy == "static_plan" else "None"
    alert_count = 0
    last_alert_step = -999
    surprise_trace: List[float] = []
    wakeup_steps: List[int] = []

    for step in range(steps):
        m = sim.step()
        if strategy == "neural_closed_loop" and (step % frame_stride == 0 or step == 0):
            goes_t = torch.from_numpy(sim.last_goes_8x8.astype(np.float32))[None, None, ...].to(device)
            smoke_t = torch.from_numpy(sim.last_smoke_8x8.astype(np.float32))[None, None, ...].to(device)
            fb_f = sim.firebreak_mask.astype(np.float32)
            act_t = torch.from_numpy(np.stack([fb_f, fb_f * 0.5], axis=0))[None, ...].to(device)

            mu_q, lv_q = model.encoder.encode_obs(h, s16, goes_t, smoke_t)
            obs_vis = 1.0 - torch.nn.functional.interpolate(smoke_t, size=mu_q.shape[-2:], mode="nearest")
            if prev_mu_p is None or prev_lv_p is None:
                z_t = mu_q
                surp_val = 0.25
                prev_bp = torch.zeros_like(burn_logit_mem)
            else:
                k_g = torch.sigmoid(model.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
                z_t = k_g * mu_q + (1.0 - k_g) * prev_mu_p
                surp_val = float(model.compute_surprise(mu_q, lv_q, prev_mu_p, prev_lv_p, obs_vis=obs_vis).item())
                prev_bp = torch.sigmoid(burn_logit_mem)
            _, raw_bl, _, h32 = model.probe(
                h, z_t, static_ctx, s32, goes_t, smoke_t, prev_bp,
                h32_prev=h32, has_prior=(hp_zero if prev_mu_p is None else hp_one),
            )
            burn_logit_mem = raw_bl if prev_mu_p is None else (burn_logit_mem + torch.nn.functional.softplus(raw_bl - burn_logit_mem))

            surprise_trace.append(round(surp_val, 4))
            if step == 0:
                alert_count += 1
                last_alert_step = step
                wakeup_steps.append(step)
            elif not charlie_dispatched and step >= 12 and (surp_val > surprise_thresh or step >= 21):
                # Wake System 2 and run PyTorch SatFireJEPAWorldModel.evaluate_counterfactual_policy (CVaR_85)!
                charlie_dispatched = True
                alert_count += 1
                last_alert_step = step
                wakeup_steps.append(step)
                est_wind = torch.tensor([[0.85, 0.71, -0.70]], dtype=torch.float32, device=device)
                horizon = 8
                cand_tensors = {
                    name: crew_to_action_tensor(name, pts, width, fb_f, horizon=horizon, n=n).to(device)
                    for name, pts, width in RESERVE_CANDIDATES
                }
                wind_seq = est_wind.unsqueeze(1).repeat(1, horizon, 1)
                scores = model.evaluate_counterfactual_policy(
                    h, z_t, static_ctx, wui_t, cand_tensors, wind_seq, n_samples=16, burn_logit_init=burn_logit_mem, h32_init=h32
                )
                best_name = min(scores.keys(), key=lambda k: scores[k]["score"])
                selected_line = best_name
                pts, width = next((p, w) for nm, p, w in RESERVE_CANDIDATES if nm == best_name)
                sim.add_bulldozer_crew(
                    BulldozerCrew("Bulldozer_Charlie", waypoints=pts, width_cells=width, speed_cells_per_step=2.6, start_step=step + 1)
                )
            elif (step - last_alert_step) >= 9 and surp_val > surprise_thresh * 1.25:
                alert_count += 1
                last_alert_step = step
                wakeup_steps.append(step)

            h, prev_mu_p, prev_lv_p = model.transition(h, z_t, s16, act_t, est_wind)

    return {
        "strategy": strategy,
        "seed": seed,
        "wui_protected_pct": round(float(m["wui_protected_pct"]), 2),
        "burned_area_km2": round(float(m["burned_area_km2"]), 2),
        "alert_count": alert_count,
        "duty_cycle_pct": round(100.0 * alert_count / max(1, steps), 1),
        "selected_line": selected_line,
        "wakeup_steps": wakeup_steps,
        "surprise_trace": surprise_trace,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 2B: Neural World Model Counterfactual Closed-Loop")
    p.add_argument("--num-pairs", type=int, default=80)
    p.add_argument("--seq-len", type=int, default=12)
    p.add_argument("--steps-per-frame", type=int, default=4)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--mono-weight", type=float, default=1.2)
    p.add_argument("--init-ckpt", type=str, default="")
    p.add_argument("--eval-seeds", type=str, default="42,123,2025")
    p.add_argument("--multi-domain", action="store_true", help="Mix multi-fuel & 360-deg wind domains with Palisades SH7")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from rolling epoch checkpoint if interrupted")
    p.add_argument("--save-every", type=int, default=5, help="Save rolling resume checkpoint every N epochs")
    p.add_argument("--run-ablation", action="store_true", help="Run No-Monotonicity physical prior ablation")
    p.add_argument("--out-dir", type=str, default="./outputs_neural_closed_loop")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.resume
        and (out_dir / "neural_closed_loop_report.json").exists()
        and (out_dir / "satfire_wm_causal_int8.onnx").exists()
    ):
        print(f"[Resume] Causal world model & ONNX already complete in {out_dir}, skipping.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    tag = "multidomain_v2" if args.multi_domain else "sh7"
    npz_path = out_dir / f"paired_rothermel_{tag}_{args.num_pairs}pairs.npz"
    if not npz_path.exists():
        export_neural_wm_dataset(
            out_path=str(npz_path),
            num_episodes=args.num_pairs,
            seq_len=args.seq_len,
            steps_per_frame=args.steps_per_frame,
            seed=42,
            paired=True,
            multi_domain=args.multi_domain,
            workers=args.workers,
        )

    raw = dict(np.load(npz_path))
    n_pairs = args.num_pairs
    n_train = max(1, int(0.85 * n_pairs))
    perm = np.random.default_rng(42).permutation(n_pairs)
    train_ds = PairedPhysicsDataset(raw, perm[:n_train])
    test_ds = PairedPhysicsDataset(raw, perm[n_train:])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96).to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        ckpt = torch.load(args.init_ckpt, map_location=device)
        state = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        model.burn_temp.fill_(1.0)
        print(f"Warm-started from {args.init_ckpt}")

    ckpt_out = out_dir / "best_satfire_wm_causal.pt"
    train_causal_world_model(
        model,
        train_loader,
        args.epochs,
        args.lr,
        args.mono_weight,
        args.amp,
        device,
        ckpt_out,
        resume_path=out_dir / "causal_resume_latest.pt",
        save_every=max(1, args.save_every),
        resume=args.resume,
    )
    model.load_state_dict(torch.load(ckpt_out, map_location=device)["model"])

    ite_metrics = evaluate_counterfactual_ite(model, test_loader, device, monotone_burned=True)
    print("Counterfactual ITE Evaluation:", {k: v for k, v in ite_metrics.items() if "list" not in k})

    placebo_metrics = evaluate_placebo_causality(model, test_loader, device)
    print("Causal Placebo Verification:", placebo_metrics)

    mono_ablation: Dict[str, object] = {}
    if args.run_ablation:
        model_nomono = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96).to(device)
        if args.init_ckpt and Path(args.init_ckpt).exists():
            ck_ab = torch.load(args.init_ckpt, map_location=device)
            model_nomono.load_state_dict(ck_ab["model"] if "model" in ck_ab else ck_ab, strict=False)
            model_nomono.burn_temp.fill_(1.0)
        ab_ckpt = out_dir / "_tmp_nomono_ablation.pt"
        train_causal_world_model(
            model_nomono,
            train_loader,
            args.epochs,
            args.lr,
            0.0,
            args.amp,
            device,
            ab_ckpt,
        )
        if ab_ckpt.exists():
            model_nomono.load_state_dict(torch.load(ab_ckpt, map_location=device)["model"])
            ab_ckpt.unlink(missing_ok=True)
        ab_ite = evaluate_counterfactual_ite(model_nomono, test_loader, device, monotone_burned=True)
        mono_ablation = {
            "no_mono_prior": {
                "ite_mae_pct": ab_ite["ite_mae_pct"],
                "ite_pearson_r": ab_ite["ite_pearson_r"],
                "monotonicity_violation_pct": ab_ite["monotonicity_violation_pct"],
            },
            "full_physics_v3": {
                "ite_mae_pct": ite_metrics["ite_mae_pct"],
                "ite_pearson_r": ite_metrics["ite_pearson_r"],
                "monotonicity_violation_pct": ite_metrics["monotonicity_violation_pct"],
            },
        }
        print("Monotonicity Prior Ablation:", mono_ablation)
        del model_nomono
        if device.type == "cuda":
            torch.cuda.empty_cache()

    terrain = build_palisades_sh7_terrain(size=64)
    seeds = [int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()]
    closed_runs: Dict[str, List[Dict[str, object]]] = {"baseline": [], "static_plan": [], "neural_closed_loop": []}
    for s in seeds:
        for strat in ("baseline", "static_plan", "neural_closed_loop"):
            res = run_neural_closed_loop_episode(model, terrain, strat, seed=s, device=device)
            closed_runs[strat].append(res)

    summary = {}
    for strat, runs in closed_runs.items():
        wuis = [float(r["wui_protected_pct"]) for r in runs]
        burns = [float(r["burned_area_km2"]) for r in runs]
        summary[strat] = {
            "wui_mean": round(float(np.mean(wuis)), 2),
            "wui_std": round(float(np.std(wuis)), 2),
            "burned_mean_km2": round(float(np.mean(burns)), 2),
            "sample_line": runs[0]["selected_line"],
            "alert_count_mean": round(float(np.mean([r["alert_count"] for r in runs])), 1),
            "duty_cycle_mean_pct": round(float(np.mean([r["duty_cycle_pct"] for r in runs])), 1),
        }
        print(f"Strategy {strat:20s} | WUI={summary[strat]['wui_mean']:.2f}±{summary[strat]['wui_std']:.2f}% | Burned={summary[strat]['burned_mean_km2']:.2f} km2")

    onnx_info = export_causal_onnx(model, out_dir, iters=30)

    report = {
        "multi_domain": bool(args.multi_domain),
        "ite_evaluation": ite_metrics,
        "placebo_causality": placebo_metrics,
        "monotonicity_ablation": mono_ablation,
        "closed_loop_summary": summary,
        "onnx_export": onnx_info,
        "runs": closed_runs,
    }
    (out_dir / "neural_closed_loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Multi-Domain Causal World Model & Placebo / Monotonicity Verification",
        "",
        f"- Multi-Domain: `{bool(args.multi_domain)}` | ITE Pearson r: `{ite_metrics['ite_pearson_r']}` | "
        f"ITE MAE: `{ite_metrics['ite_mae_pct']}%` | Monotonicity Violation: `{ite_metrics['monotonicity_violation_pct']}%`",
        f"- Causal Placebo Test: Tactical Downwind ITE = `{placebo_metrics['tactical_ite_mean_pct']}%` vs "
        f"Upwind Placebo ITE = `{placebo_metrics['placebo_ite_mean_pct']}%` "
        f"(Specificity Ratio = `{placebo_metrics['causal_specificity_ratio']}x`)",
        "",
        "| Strategy | WUI Protected (%) | Burned Area (km²) | Alerts | Duty Cycle |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("baseline", "static_plan", "neural_closed_loop"):
        s_row = summary[k]
        md_lines.append(
            f"| {k} | {s_row['wui_mean']}±{s_row['wui_std']}% | {s_row['burned_mean_km2']} km² | "
            f"{s_row['alert_count_mean']} | {s_row['duty_cycle_mean_pct']}% |"
        )
    if mono_ablation:
        nm = mono_ablation["no_mono_prior"]
        fp = mono_ablation["full_physics_v3"]
        md_lines.extend([
            "",
            "## Monotonicity Physical Prior Ablation",
            "| Variant | ITE MAE ↓ | ITE Pearson r ↑ | Monotonicity Violation ↓ |",
            "| :--- | ---: | ---: | ---: |",
            f"| No Monotonicity Prior | {nm['ite_mae_pct']}% | {nm['ite_pearson_r']} | {nm['monotonicity_violation_pct']}% |",
            f"| **SatFire-WM v3 (Full Physics)** | **{fp['ite_mae_pct']}%** | **{fp['ite_pearson_r']}** | **{fp['monotonicity_violation_pct']}%** |",
        ])
    (out_dir / "neural_closed_loop_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 2-panel summary plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    t_ite = ite_metrics["true_ite_list"]
    p_ite = ite_metrics["pred_ite_list"]
    axes[0].scatter(t_ite, p_ite, alpha=0.75, color="#0D7377", edgecolor="#0F2942")
    lim = max(1.0, max(t_ite + p_ite, default=10.0))
    axes[0].plot([0, lim], [0, lim], "--", color="#64748B", lw=1.2)
    axes[0].set_title(f"Counterfactual ITE (r={ite_metrics['ite_pearson_r']:.2f}, MAE={ite_metrics['ite_mae_pct']:.2f}%)")
    axes[0].set_xlabel("True Rothermel WUI Saved (%)")
    axes[0].set_ylabel("Predicted Neural ITE (%)")
    axes[0].grid(True, ls=":", alpha=0.45)

    names = ["No Intervention", "Static 3-Crew", "Neural SatFire-WM"]
    keys = ["baseline", "static_plan", "neural_closed_loop"]
    vals = [summary[k]["wui_mean"] for k in keys]
    errs = [summary[k]["wui_std"] for k in keys]
    axes[1].bar(names, vals, yerr=errs, capsize=4, color=["#94A3B8", "#3B82F6", "#C0392B"], edgecolor="#1E293B")
    axes[1].set_ylim(50, 103)
    axes[1].set_ylabel("WUI Assets Protected (%)")
    axes[1].set_title("Neural World Model Driving SH7 Bulldozers (3 Seeds)")
    axes[1].grid(True, axis="y", ls=":", alpha=0.45)
    plt.tight_layout()
    plt.savefig(out_dir / "neural_closed_loop_summary.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
