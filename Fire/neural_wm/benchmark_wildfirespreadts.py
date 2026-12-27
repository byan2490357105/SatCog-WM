"""Real-world WildfireSpreadTS (2018-2021) Benchmark: SatFire-WM vs UNet-2D vs ConvLSTM vs Ablations."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import WildfireSpreadTSDataset
from model import ConvBlock, SatFireJEPALoss, SatFireJEPAWorldModel


class UNet2DBaseline(nn.Module):
    """Standard 2D U-Net baseline taking [static(5), goes_up(1), smoke_up(1), wind(3)] -> [active, burned]."""

    def __init__(self, in_ch: int = 10, base: int = 32) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(ConvBlock(in_ch, base), ConvBlock(base, base))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base, base * 2), ConvBlock(base * 2, base * 2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base * 2, base * 4), ConvBlock(base * 4, base * 4))
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(ConvBlock(base * 6, base * 2), ConvBlock(base * 2, base * 2))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(ConvBlock(base * 3, base), ConvBlock(base, base))
        self.head = nn.Conv2d(base, 2, kernel_size=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,
        goes_seq: torch.Tensor,
        smoke_seq: torch.Tensor,
        wind_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = goes_seq.shape[0], goes_seq.shape[1], 1, static_ctx.shape[-2], static_ctx.shape[-1]
        act_list, burn_list = [], []
        for step in range(t):
            g_up = F.interpolate(goes_seq[:, step], size=(h, w), mode="bilinear", align_corners=False)
            s_up = F.interpolate(smoke_seq[:, step], size=(h, w), mode="nearest")
            w_map = wind_seq[:, step].view(b, 3, 1, 1).expand(-1, -1, h, w)
            x = torch.cat([static_ctx, g_up, s_up, w_map], dim=1)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            logits = self.head(d1)
            act_list.append(logits[:, :1])
            burn_list.append(logits[:, 1:2])
        return {"active_logits": torch.stack(act_list, dim=1), "burned_logits": torch.stack(burn_list, dim=1)}


class ConvLSTMBaseline(nn.Module):
    """Standard 2-layer spatial ConvLSTM baseline without occlusion-gated FiLM or spotting bypass."""

    def __init__(self, in_ch: int = 10, hid: int = 96) -> None:
        super().__init__()
        self.hid = hid
        self.stem = nn.Sequential(ConvBlock(in_ch, 48, stride=2), ConvBlock(48, 64, stride=2))
        self.gates = nn.Conv2d(64 + hid, 4 * hid, kernel_size=3, padding=1)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(hid, 48),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(48, 32),
            nn.Conv2d(32, 2, kernel_size=1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,
        goes_seq: torch.Tensor,
        smoke_seq: torch.Tensor,
        wind_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = goes_seq.shape[0], goes_seq.shape[1], 1, static_ctx.shape[-2], static_ctx.shape[-1]
        hh, ww = h // 4, w // 4
        h_state = torch.zeros(b, self.hid, hh, ww, device=static_ctx.device, dtype=static_ctx.dtype)
        c_state = torch.zeros_like(h_state)
        act_list, burn_list = [], []
        for step in range(t):
            g_up = F.interpolate(goes_seq[:, step], size=(h, w), mode="bilinear", align_corners=False)
            s_up = F.interpolate(smoke_seq[:, step], size=(h, w), mode="nearest")
            w_map = wind_seq[:, step].view(b, 3, 1, 1).expand(-1, -1, h, w)
            feat = self.stem(torch.cat([static_ctx, g_up, s_up, w_map], dim=1))
            i_g, f_g, o_g, g_g = torch.chunk(self.gates(torch.cat([feat, h_state], dim=1)), 4, dim=1)
            c_state = torch.sigmoid(f_g) * c_state + torch.sigmoid(i_g) * torch.tanh(g_g)
            h_state = torch.sigmoid(o_g) * torch.tanh(c_state)
            logits = self.up(h_state)
            act_list.append(logits[:, :1])
            burn_list.append(logits[:, 1:2])
        return {"active_logits": torch.stack(act_list, dim=1), "burned_logits": torch.stack(burn_list, dim=1)}


def seg_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) + 1e-6
    dice = 1.0 - (2.0 * inter / denom).mean()
    return bce + 0.5 * dice


def apply_blind_gap_aug(
    goes_seq: torch.Tensor, smoke_seq: torch.Tensor, prob: float = 0.30
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fairly blind the last 1-2 timesteps on 30% of training samples across all models."""
    goes_aug = goes_seq.clone()
    smoke_aug = smoke_seq.clone()
    b, t = goes_aug.shape[:2]
    if t < 3:
        return goes_aug, smoke_aug
    for i in range(b):
        if torch.rand(1).item() < prob:
            k = 1 if torch.rand(1).item() < 0.5 else 2
            goes_aug[i, -k:] = 0.0
            smoke_aug[i, -k:] = 1.0
    return goes_aug, smoke_aug


def train_baseline(model: nn.Module, loader: DataLoader, epochs: int, device: torch.device, use_amp: bool) -> None:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in loader:
            static_ctx = batch["static_ctx"].to(device)
            goes_seq, smoke_seq = apply_blind_gap_aug(batch["goes_seq"].to(device), batch["smoke_seq"].to(device))
            wind_seq = batch["wind_seq"].to(device)
            active_gt = batch["active_gt"].to(device)
            burned_gt = batch["burned_gt"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, wind_seq)
                loss = seg_bce_dice_loss(out["active_logits"], active_gt) + 1.5 * seg_bce_dice_loss(out["burned_logits"], burned_gt)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer=opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
        sched.step()
        if ep == 1 or ep == epochs or ep % 4 == 0:
            print(f"  [{model.__class__.__name__}] Epoch {ep:02d}/{epochs} | Loss={tot / max(1, len(loader)):.4f}")


def train_satfire(model: SatFireJEPAWorldModel, loader: DataLoader, epochs: int, device: torch.device, use_amp: bool, zero_smoke: bool = False) -> None:
    model.to(device)
    crit = SatFireJEPALoss()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in loader:
            static_ctx = batch["static_ctx"].to(device)
            goes_seq, smoke_aug = apply_blind_gap_aug(batch["goes_seq"].to(device), batch["smoke_seq"].to(device))
            smoke_seq = torch.zeros_like(smoke_aug) if zero_smoke else smoke_aug
            loss_smoke = None if zero_smoke else smoke_seq
            action_seq = batch["action_seq"].to(device)
            wind_seq = batch["wind_seq"].to(device)
            active_gt = batch["active_gt"].to(device)
            burned_gt = batch["burned_gt"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq)
                loss, _ = crit(out, active_gt, burned_gt, goes_seq, smoke_mask=loss_smoke)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer=opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
        sched.step()
        if ep == 1 or ep == epochs or ep % 4 == 0:
            tag = "SatFire-NoGate" if zero_smoke else "SatFire-WM"
            print(f"  [{tag}] Epoch {ep:02d}/{epochs} | Loss={tot / max(1, len(loader)):.4f}")


def apply_smoke_mask_eval(
    goes_seq: torch.Tensor,
    smoke_seq: torch.Tensor,
    smoke_rate: float,
    seed_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically apply 4x4 heavy-smoke occlusion in RAM so test GeoTIFFs are read once."""
    if smoke_rate <= 0.0:
        return goes_seq, smoke_seq
    goes_out = goes_seq.clone()
    smoke_out = smoke_seq.clone()
    gen = torch.Generator(device="cpu").manual_seed(12345 + seed_offset)
    b, t = goes_out.shape[:2]
    for i in range(b):
        for step in range(t):
            if float(torch.rand(1, generator=gen).item()) < smoke_rate:
                r0 = int(torch.randint(0, 5, (1,), generator=gen).item())
                c0 = int(torch.randint(0, 5, (1,), generator=gen).item())
                smoke_out[i, step, 0, r0 : r0 + 4, c0 : c0 + 4] = 1.0
                goes_out[i, step, 0, r0 : r0 + 4, c0 : c0 + 4] = 0.0
    return goes_out, smoke_out


@torch.no_grad()
def evaluate_model(
    name: str,
    model: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    is_satfire: bool = False,
    zero_smoke: bool = False,
    eval_smoke_rate: float = 0.0,
    blind_last_k: int = 0,
) -> Tuple[Dict[str, float], List[np.ndarray]]:
    if model is not None:
        model.eval()

    act_tp = act_fp = act_fn = 0.0
    burn_tp = burn_fp = burn_fn = 0.0
    prob_list, gt_list = [], []
    sample_preds: List[np.ndarray] = []
    t_start = time.perf_counter()
    n_frames = 0

    for b_idx, batch in enumerate(loader):
        static_ctx = batch["static_ctx"].to(device)
        goes_raw, smoke_raw = apply_smoke_mask_eval(
            batch["goes_seq"], batch["smoke_seq"], eval_smoke_rate, seed_offset=b_idx * 97
        )
        goes_seq = goes_raw.to(device)
        smoke_seq = torch.zeros_like(smoke_raw).to(device) if zero_smoke else smoke_raw.to(device)
        if blind_last_k > 0 and goes_seq.shape[1] > blind_last_k:
            goes_seq[:, -blind_last_k:] = 0.0
            if not zero_smoke:
                smoke_seq[:, -blind_last_k:] = 1.0

        action_seq = batch["action_seq"].to(device)
        wind_seq = batch["wind_seq"].to(device)
        active_gt = batch["active_gt"].to(device)
        burned_gt = batch["burned_gt"].to(device)

        if model is None:
            b, t = goes_seq.shape[:2]
            g_up = F.interpolate(goes_seq.view(b * t, 1, 8, 8), size=(64, 64), mode="bilinear", align_corners=False)
            act_prob = torch.clamp(g_up.view(b, t, 1, 64, 64) * 1.8, 0.0, 1.0)
            burn_prob = torch.cummax(act_prob, dim=1)[0]
        elif is_satfire:
            out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq, deterministic=True)
            act_prob = torch.sigmoid(out["active_logits"])
            burn_prob = torch.sigmoid(out["burned_logits"])
        else:
            out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, wind_seq)
            act_prob = torch.sigmoid(out["active_logits"])
            burn_prob = torch.sigmoid(out["burned_logits"])

        n_frames += goes_seq.shape[0] * goes_seq.shape[1]
        if b_idx == 0:
            sample_preds = [burn_prob[i, -1, 0].cpu().numpy() for i in range(min(3, burn_prob.shape[0]))]

        # Score blind future window when blind_last_k > 0, else full sequence
        s_slice = slice(-blind_last_k, None) if blind_last_k > 0 else slice(None)
        act_p_eval = act_prob[:, s_slice]
        burn_p_eval = burn_prob[:, s_slice]
        act_g_eval = active_gt[:, s_slice]
        burn_g_eval = burned_gt[:, s_slice]

        act_pred = (act_p_eval > 0.45).float()
        burn_pred = (burn_p_eval > 0.50).float()

        act_tp += float((act_pred * act_g_eval).sum().item())
        act_fp += float((act_pred * (1.0 - act_g_eval)).sum().item())
        act_fn += float(((1.0 - act_pred) * act_g_eval).sum().item())

        burn_tp += float((burn_pred * burn_g_eval).sum().item())
        burn_fp += float((burn_pred * (1.0 - burn_g_eval)).sum().item())
        burn_fn += float(((1.0 - burn_pred) * burn_g_eval).sum().item())

        prob_list.append(burn_p_eval[:, -1].cpu().numpy().ravel())
        gt_list.append(burn_g_eval[:, -1].cpu().numpy().ravel())

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, n_frames)
    act_f1 = (2.0 * act_tp) / max(1e-6, 2.0 * act_tp + act_fp + act_fn)
    act_iou = act_tp / max(1e-6, act_tp + act_fp + act_fn)
    burn_iou = burn_tp / max(1e-6, burn_tp + burn_fp + burn_fn)
    burn_dice = (2.0 * burn_tp) / max(1e-6, 2.0 * burn_tp + burn_fp + burn_fn)

    y_true = np.concatenate(gt_list)
    y_score = np.concatenate(prob_list)
    auprc = float(average_precision_score(y_true > 0.5, y_score)) if (y_true > 0.5).any() else 0.0
    params = model.count_parameters() if model is not None else 0

    return (
        {
            "model": name,
            "params": int(params),
            "active_f1": round(act_f1, 4),
            "active_iou": round(act_iou, 4),
            "burned_iou": round(burn_iou, 4),
            "burned_dice": round(burn_dice, 4),
            "auprc": round(auprc, 4),
            "latency_ms_per_frame": round(elapsed_ms, 3),
        },
        sample_preds,
    )


def save_outputs(
    out_dir: Path,
    clear_rows: List[Dict],
    smoke_rows: List[Dict],
    blind_rows: List[Dict],
    qual_batch: Dict[str, torch.Tensor],
    qual_preds: Dict[str, List[np.ndarray]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "clear_sky_2021": clear_rows,
        "heavy_smoke_35pct_2021": smoke_rows,
        "blind_orbital_gap_2day_2021": blind_rows,
    }
    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# WildfireSpreadTS (Held-Out 2021 US Wildfires) Benchmark",
        "",
        "| Model | Params | Clear Burned IoU | Heavy-Smoke Burned IoU | Heavy-Smoke Active F1 | 2-Day Blind Burned IoU | 2-Day Blind AUPRC | Latency (ms/frame) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rc, rs, rb in zip(clear_rows, smoke_rows, blind_rows):
        lines.append(
            f"| {rc['model']} | {rc['params']:,} | {rc['burned_iou']:.4f} | "
            f"**{rs['burned_iou']:.4f}** | {rs['active_f1']:.4f} | **{rb['burned_iou']:.4f}** | {rb['auprc']:.4f} | {rs['latency_ms_per_frame']:.2f} |"
        )
    (out_dir / "benchmark_table.md").write_text("\n".join(lines), encoding="utf-8")

    # 3-panel comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)
    names = [r["model"] for r in clear_rows]
    x = np.arange(len(names))
    w = 0.26

    for ax, metric, title in zip(
        axes,
        ["burned_iou", "active_f1", "auprc"],
        ["(a) Burned Area IoU", "(b) Active Fire F1", "(c) AUPRC (Precision-Recall)"],
    ):
        ax.bar(x - w, [r[metric] for r in clear_rows], width=w, color="#3b82f6", label="Clear Sky (0%)")
        ax.bar(x, [r[metric] for r in smoke_rows], width=w, color="#f97316", label="Heavy Smoke (35%)")
        ax.bar(x + w, [r[metric] for r in blind_rows], width=w, color="#8b5cf6", label="2-Day Blind Gap")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "benchmark_comparison.png", dpi=150)
    plt.close(fig)

    # Qualitative 2021 visualization
    n_ex = min(3, qual_batch["static_ctx"].shape[0])
    cols = ["GOES 8x8 (Occluded)", "NDVI Fuel", "VIIRS 375m GT", "UNet-2D", "ConvLSTM", "SatFire-WM (Ours)"]
    fig, axes = plt.subplots(n_ex, len(cols), figsize=(14.5, 2.7 * n_ex), dpi=150)
    if n_ex == 1:
        axes = np.expand_dims(axes, axis=0)
    for i in range(n_ex):
        panels = [
            qual_batch["goes_seq"][i, -1, 0].numpy(),
            qual_batch["static_ctx"][i, 0].numpy(),
            qual_batch["burned_gt"][i, -1, 0].numpy(),
            qual_preds["UNet-2D"][i],
            qual_preds["ConvLSTM"][i],
            qual_preds["SatFire-WM (Full)"][i],
        ]
        cmaps = ["inferno", "YlGn", "hot", "hot", "hot", "hot"]
        for j, (arr, cm) in enumerate(zip(panels, cmaps)):
            axes[i, j].imshow(arr, cmap=cm, vmin=0.0, vmax=1.0 if j != 1 else None)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "qualitative_2021_wildfires.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark SatFire-WM vs SOTA Baselines on WildfireSpreadTS")
    p.add_argument("--data-dir", type=str, default="/kaggle/input/datasets/ehteshamashraf/wildfirespreadts/WildfireSpreadTS")
    p.add_argument("--train-years", type=str, default="2018,2019,2020")
    p.add_argument("--test-years", type=str, default="2021")
    p.add_argument("--seq-len", type=int, default=5)
    p.add_argument("--max-train", type=int, default=900)
    p.add_argument("--max-test", type=int, default=250)
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--smoke-rate", type=float, default=0.35)
    p.add_argument("--no-preload-ram", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out-dir", type=str, default="./outputs_wildfirespreadts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preload = not args.no_preload_ram
    print(f"Running WildfireSpreadTS Benchmark on {device} | data_dir={args.data_dir}")

    train_years = [y.strip() for y in args.train_years.split(",") if y.strip()]
    test_years = [y.strip() for y in args.test_years.split(",") if y.strip()]

    train_ds = WildfireSpreadTSDataset(
        args.data_dir, years=train_years, seq_len=args.seq_len, smoke_occlusion_rate=0.25, max_samples=args.max_train, preload_ram=preload
    )
    test_clear_ds = WildfireSpreadTSDataset(
        args.data_dir, years=test_years, seq_len=args.seq_len, smoke_occlusion_rate=0.0, max_samples=args.max_test, preload_ram=preload
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0 if preload else 2, pin_memory=True)
    clear_loader = DataLoader(test_clear_ds, batch_size=args.batch_size, shuffle=False, num_workers=0 if preload else 2)

    print(f"Train windows: {len(train_ds)} ({train_years}) | Test windows: {len(test_clear_ds)} ({test_years})")

    unet = UNet2DBaseline()
    convlstm = ConvLSTMBaseline()
    satfire_nogate = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96)
    satfire_full = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96)

    train_baseline(unet, train_loader, args.epochs, device, args.amp)
    train_baseline(convlstm, train_loader, args.epochs, device, args.amp)
    train_satfire(satfire_nogate, train_loader, args.epochs, device, args.amp, zero_smoke=True)
    train_satfire(satfire_full, train_loader, args.epochs, device, args.amp, zero_smoke=False)

    models_spec = [
        ("Persistence", None, False, False),
        ("UNet-2D", unet, False, False),
        ("ConvLSTM", convlstm, False, False),
        ("SatFire-WM (No-Gate)", satfire_nogate, True, True),
        ("SatFire-WM (Full)", satfire_full, True, False),
    ]

    clear_rows, smoke_rows, blind_rows = [], [], []
    qual_preds: Dict[str, List[np.ndarray]] = {}
    for name, mdl, is_sf, z_sm in models_spec:
        rc, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=0.0)
        rs, preds = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=args.smoke_rate)
        rb, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=0.0, blind_last_k=2)
        clear_rows.append(rc)
        smoke_rows.append(rs)
        blind_rows.append(rb)
        qual_preds[name] = preds

    qual_batch = dict(next(iter(clear_loader)))
    qual_goes, qual_smoke = apply_smoke_mask_eval(qual_batch["goes_seq"], qual_batch["smoke_seq"], args.smoke_rate, seed_offset=0)
    qual_batch["goes_seq"] = qual_goes
    qual_batch["smoke_seq"] = qual_smoke

    out_dir = Path(args.out_dir)
    save_outputs(out_dir, clear_rows, smoke_rows, blind_rows, qual_batch, qual_preds)
    torch.save({"model": satfire_full.state_dict(), "args": vars(args)}, out_dir / "best_satfire_wm_2021.pt")
    print("\n" + (out_dir / "benchmark_table.md").read_text(encoding="utf-8"))
    print(f"\nSaved all benchmark results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
