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
            goes_seq = batch["goes_seq"].to(device)
            smoke_seq = batch["smoke_seq"].to(device)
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
            goes_seq = batch["goes_seq"].to(device)
            smoke_seq = torch.zeros_like(batch["smoke_seq"]).to(device) if zero_smoke else batch["smoke_seq"].to(device)
            action_seq = batch["action_seq"].to(device)
            wind_seq = batch["wind_seq"].to(device)
            active_gt = batch["active_gt"].to(device)
            burned_gt = batch["burned_gt"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq)
                loss, _ = crit(out, active_gt, burned_gt, goes_seq)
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


@torch.no_grad()
def evaluate_model(
    name: str,
    model: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    is_satfire: bool = False,
    zero_smoke: bool = False,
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
        goes_seq = batch["goes_seq"].to(device)
        smoke_seq = torch.zeros_like(batch["smoke_seq"]).to(device) if zero_smoke else batch["smoke_seq"].to(device)
        action_seq = batch["action_seq"].to(device)
        wind_seq = batch["wind_seq"].to(device)
        active_gt = batch["active_gt"].to(device)
        burned_gt = batch["burned_gt"].to(device)

        if model is None:
            # Persistence: upsample GOES 8x8 -> 64x64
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

        act_pred = (act_prob > 0.45).float()
        burn_pred = (burn_prob > 0.50).float()

        act_tp += float((act_pred * active_gt).sum().item())
        act_fp += float((act_pred * (1.0 - active_gt)).sum().item())
        act_fn += float(((1.0 - act_pred) * active_gt).sum().item())

        burn_tp += float((burn_pred * burned_gt).sum().item())
        burn_fp += float((burn_pred * (1.0 - burned_gt)).sum().item())
        burn_fn += float(((1.0 - burn_pred) * burned_gt).sum().item())

        prob_list.append(burn_prob[:, -1].cpu().numpy().ravel())
        gt_list.append(burned_gt[:, -1].cpu().numpy().ravel())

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
    qual_batch: Dict[str, torch.Tensor],
    qual_preds: Dict[str, List[np.ndarray]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"clear_sky_2021": clear_rows, "heavy_smoke_35pct_2021": smoke_rows}
    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines = [
        "# WildfireSpreadTS (Held-Out 2021 US Wildfires) Benchmark",
        "",
        "| Model | Params | Clear Burned IoU | Clear AUPRC | Heavy-Smoke Burned IoU | Heavy-Smoke Active F1 | Heavy-Smoke AUPRC | Latency (ms/frame) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rc, rs in zip(clear_rows, smoke_rows):
        lines.append(
            f"| {rc['model']} | {rc['params']:,} | {rc['burned_iou']:.4f} | {rc['auprc']:.4f} | "
            f"**{rs['burned_iou']:.4f}** | {rs['active_f1']:.4f} | {rs['auprc']:.4f} | {rs['latency_ms_per_frame']:.2f} |"
        )
    (out_dir / "benchmark_table.md").write_text("\n".join(lines), encoding="utf-8")

    # Bar comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    names = [r["model"] for r in clear_rows]
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, [r["burned_iou"] for r in clear_rows], width=w, color="#3b82f6", label="Clear Sky (0% Occlusion)")
    axes[0].bar(x + w / 2, [r["burned_iou"] for r in smoke_rows], width=w, color="#f97316", label="Heavy Smoke (35% Occlusion)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Burned Area IoU (Higher Better)")
    axes[0].set_title("(a) Held-Out 2021 US Wildfires: Burned IoU")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].bar(x - w / 2, [r["auprc"] for r in clear_rows], width=w, color="#10b981", label="Clear Sky AUPRC")
    axes[1].bar(x + w / 2, [r["auprc"] for r in smoke_rows], width=w, color="#a855f7", label="Heavy Smoke AUPRC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("AUPRC (Higher Better)")
    axes[1].set_title("(b) Held-Out 2021 US Wildfires: AUPRC")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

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
    p.add_argument("--max-train", type=int, default=600)
    p.add_argument("--max-test", type=int, default=200)
    p.add_argument("--epochs", type=int, default=12)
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
    test_smoke_ds = WildfireSpreadTSDataset(
        args.data_dir, years=test_years, seq_len=args.seq_len, smoke_occlusion_rate=args.smoke_rate, max_samples=args.max_test, preload_ram=preload
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0 if preload else 2, pin_memory=True)
    clear_loader = DataLoader(test_clear_ds, batch_size=args.batch_size, shuffle=False, num_workers=0 if preload else 2)
    smoke_loader = DataLoader(test_smoke_ds, batch_size=args.batch_size, shuffle=False, num_workers=0 if preload else 2)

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

    clear_rows, smoke_rows = [], []
    qual_preds: Dict[str, List[np.ndarray]] = {}
    for name, mdl, is_sf, z_sm in models_spec:
        rc, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm)
        rs, preds = evaluate_model(name, mdl, smoke_loader, device, is_satfire=is_sf, zero_smoke=z_sm)
        clear_rows.append(rc)
        smoke_rows.append(rs)
        qual_preds[name] = preds

    qual_batch = next(iter(smoke_loader))
    out_dir = Path(args.out_dir)
    save_outputs(out_dir, clear_rows, smoke_rows, qual_batch, qual_preds)
    print("\n" + (out_dir / "benchmark_table.md").read_text(encoding="utf-8"))
    print(f"\nSaved all benchmark results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
