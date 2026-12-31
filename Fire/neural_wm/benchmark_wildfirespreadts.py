"""Real-world WildfireSpreadTS (2018-2021) 7-Model Multi-Seed Benchmark & INT8 ONNX Retention."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from datasets import WildfireSpreadTSDataset
from model import ConvBlock, OnnxStepWrapper, SatFireJEPALoss, SatFireJEPAWorldModel


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class ListDataset(Dataset):
    """Lightweight in-memory dataset wrapper for cached .pt sequences."""

    def __init__(self, items: List[Dict[str, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.items[idx]


class UNet2DBaseline(nn.Module):
    """Standard 2D U-Net baseline taking [static(5), goes_up(1), smoke_up(1), weather(wind_dim)] -> [active, burned]."""

    def __init__(self, in_ch: int = 14, base: int = 32) -> None:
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
            w_map = wind_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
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
    """Standard spatial ConvLSTM baseline without occlusion-gated FiLM or Kalman fusion."""

    def __init__(self, in_ch: int = 14, hid: int = 96) -> None:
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
            w_map = wind_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            feat = self.stem(torch.cat([static_ctx, g_up, s_up, w_map], dim=1))
            i_g, f_g, o_g, g_g = torch.chunk(self.gates(torch.cat([feat, h_state], dim=1)), 4, dim=1)
            c_state = torch.sigmoid(f_g) * c_state + torch.sigmoid(i_g) * torch.tanh(g_g)
            h_state = torch.sigmoid(o_g) * torch.tanh(c_state)
            logits = self.up(h_state)
            act_list.append(logits[:, :1])
            burn_list.append(logits[:, 1:2])
        return {"active_logits": torch.stack(act_list, dim=1), "burned_logits": torch.stack(burn_list, dim=1)}


class UTAEBaseline(nn.Module):
    """UTAE (Garnot & Landrieu, ICCV 2021) with causal L-TAE temporal attention & multi-scale skips."""

    def __init__(self, in_ch: int = 14, n_heads: int = 4, base_ch: int = 32) -> None:
        super().__init__()
        self.n_heads = n_heads
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.enc1 = nn.Sequential(ConvBlock(in_ch, c1), ConvBlock(c1, c1))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(c1, c2), ConvBlock(c2, c2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), ConvBlock(c2, c3), ConvBlock(c3, c3))

        self.c3 = c3
        self.head_dim = c3 // n_heads
        self.q_proj = nn.Linear(c3, c3)
        self.k_proj = nn.Linear(c3, c3)
        self.v_proj = nn.Linear(c3, c3)
        self.out_proj = nn.Conv2d(c3, c3, kernel_size=1)
        self.t_pos = nn.Parameter(torch.randn(1, 16, c3) * 0.02)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = nn.Sequential(ConvBlock(c3 + c2, c2), ConvBlock(c2, c2))
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = nn.Sequential(ConvBlock(c2 + c1, c1), ConvBlock(c1, c1))
        self.head = nn.Conv2d(c1, 2, kernel_size=1)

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
        e1_seq, e2_seq, e3_seq = [], [], []
        for step in range(t):
            g_up = F.interpolate(goes_seq[:, step], size=(h, w), mode="bilinear", align_corners=False)
            s_up = F.interpolate(smoke_seq[:, step], size=(h, w), mode="nearest")
            w_map = wind_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            x = torch.cat([static_ctx, g_up, s_up, w_map], dim=1)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e1_seq.append(e1)
            e2_seq.append(e2)
            e3_seq.append(e3)

        e1_st = torch.stack(e1_seq, dim=1)  # (B, T, 32, H, W)
        e2_st = torch.stack(e2_seq, dim=1)  # (B, T, 64, H/2, W/2)
        e3_st = torch.stack(e3_seq, dim=1)  # (B, T, 96, H/4, W/4)
        hh, ww = e3_st.shape[-2:]

        # Causal L-TAE temporal attention across (B*hh*ww, T, c3)
        tok = e3_st.permute(0, 3, 4, 1, 2).reshape(b * hh * ww, t, self.c3) + self.t_pos[:, :t, :]
        q = self.q_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones(t, t, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)
        attn = torch.softmax(scores, dim=-1)  # (N, H, T, T)

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, hh, ww, t, self.c3).permute(0, 3, 4, 1, 2)
        # Mean head attention weights (B, T, T, hh, ww) for multi-scale skip weighting
        w_t = attn.mean(dim=1).view(b, hh, ww, t, t).permute(0, 3, 4, 1, 2)  # (B, T_q, T_k, hh, ww)

        act_list, burn_list = [], []
        for step in range(t):
            f3 = self.out_proj(ctx[:, step])
            wt_16 = w_t[:, step, : step + 1].unsqueeze(2)  # (B, k, 1, hh, ww)
            wt_32 = F.interpolate(wt_16.reshape(b * (step + 1), 1, hh, ww), size=(h // 2, w // 2), mode="bilinear", align_corners=False).view(b, step + 1, 1, h // 2, w // 2)
            wt_64 = F.interpolate(wt_16.reshape(b * (step + 1), 1, hh, ww), size=(h, w), mode="bilinear", align_corners=False).view(b, step + 1, 1, h, w)
            f2 = (e2_st[:, : step + 1] * wt_32).sum(dim=1)
            f1 = (e1_st[:, : step + 1] * wt_64).sum(dim=1)
            d2 = self.dec2(torch.cat([self.up2(f3), f2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))
            logits = self.head(d1)
            act_list.append(logits[:, :1])
            burn_list.append(logits[:, 1:2])
        return {"active_logits": torch.stack(act_list, dim=1), "burned_logits": torch.stack(burn_list, dim=1)}


class CausalGSTABlock(nn.Module):
    """Causal Gated Spatio-Temporal Attention block (SimVP / CVPR 2022 + TPAMI 2025)."""

    def __init__(self, ch: int = 96) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=1),
        )
        # Causal 1D temporal mixing over kernel=3 (past 2 + current)
        self.temp_conv = nn.Conv3d(ch, ch * 2, kernel_size=(3, 1, 1), padding=(0, 0, 0))
        self.norm = nn.GroupNorm(8, ch)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, C, H, W)
        b, t, c, h, w = x_seq.shape
        sp = self.spatial(x_seq.reshape(b * t, c, h, w)).view(b, t, c, h, w)
        x_pad = F.pad(sp.permute(0, 2, 1, 3, 4), (0, 0, 0, 0, 2, 0))  # causal left pad 2
        t_mix, gate = torch.chunk(self.temp_conv(x_pad), 2, dim=1)
        out = (t_mix * torch.sigmoid(gate)).permute(0, 2, 1, 3, 4)
        out_n = self.norm(out.reshape(b * t, c, h, w)).view(b, t, c, h, w)
        return F.silu(x_seq + out_n)


class SimVPBaseline(nn.Module):
    """SimVP (Gao et al., CVPR 2022 / TPAMI 2025) causal spatio-temporal translator baseline."""

    def __init__(self, in_ch: int = 14, hid: int = 96) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_ch, 48, stride=2)
        self.enc2 = ConvBlock(48, hid, stride=2)
        self.translator = nn.Sequential(
            CausalGSTABlock(hid),
            CausalGSTABlock(hid),
            CausalGSTABlock(hid),
            CausalGSTABlock(hid),
        )
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(hid, 48))
        self.dec1 = ConvBlock(96, 48)
        self.up0 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(48, 32))
        self.head = nn.Conv2d(32, 2, kernel_size=1)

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
        e1_seq, e2_seq = [], []
        for step in range(t):
            g_up = F.interpolate(goes_seq[:, step], size=(h, w), mode="bilinear", align_corners=False)
            s_up = F.interpolate(smoke_seq[:, step], size=(h, w), mode="nearest")
            w_map = wind_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            e1 = self.enc1(torch.cat([static_ctx, g_up, s_up, w_map], dim=1))
            e2 = self.enc2(e1)
            e1_seq.append(e1)
            e2_seq.append(e2)

        trans = self.translator(torch.stack(e2_seq, dim=1))
        act_list, burn_list = [], []
        for step in range(t):
            d1 = self.dec1(torch.cat([self.up1(trans[:, step]), e1_seq[step]], dim=1))
            logits = self.head(self.up0(d1))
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


def compute_brier_and_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    """Compute Brier Score and Expected Calibration Error (ECE) for probabilistic world-model outputs."""
    yt = y_true.astype(np.float64).ravel()
    yp = np.clip(y_prob.astype(np.float64).ravel(), 0.0, 1.0)
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = max(1, len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n_tot) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return round(brier, 5), round(float(ece), 5)


def compute_wilcoxon_p(scores_a: List[float], scores_b: List[float]) -> float:
    """Paired two-sided Wilcoxon signed-rank p-value."""
    try:
        from scipy.stats import wilcoxon

        a = np.asarray(scores_a, dtype=np.float64)
        b = np.asarray(scores_b, dtype=np.float64)
        if len(a) < 5 or np.allclose(a, b):
            return 1.0
        _, p_val = wilcoxon(a, b, zero_method="wilcox")
        return float(p_val)
    except Exception:
        return 1.0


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


def _warmup_cosine_scheduler(opt: torch.optim.Optimizer, epochs: int, warmup: int = 2) -> torch.optim.lr_scheduler.LambdaLR:
    def _lr_fn(ep_idx: int) -> float:
        if ep_idx < warmup:
            return float(ep_idx + 1) / float(max(1, warmup))
        progress = float(ep_idx - warmup) / float(max(1, epochs - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)


def train_baseline(model: nn.Module, loader: DataLoader, epochs: int, device: torch.device, use_amp: bool, lr: float = 7e-4) -> None:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = _warmup_cosine_scheduler(opt, epochs, warmup=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in loader:
            static_ctx = batch["static_ctx"].to(device, non_blocking=True)
            goes_seq, smoke_seq = apply_blind_gap_aug(
                batch["goes_seq"].to(device, non_blocking=True), batch["smoke_seq"].to(device, non_blocking=True)
            )
            wind_seq = batch["wind_seq"].to(device, non_blocking=True)
            active_gt = batch["active_gt"].to(device, non_blocking=True)
            burned_gt = batch["burned_gt"].to(device, non_blocking=True)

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
        if ep == 1 or ep == epochs or ep % 5 == 0:
            print(f"  [{model.__class__.__name__}] Epoch {ep:02d}/{epochs} | Loss={tot / max(1, len(loader)):.4f}")


def train_satfire(model: SatFireJEPAWorldModel, loader: DataLoader, epochs: int, device: torch.device, use_amp: bool, zero_smoke: bool = False, lr: float = 7e-4) -> None:
    model.to(device)
    crit = SatFireJEPALoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = _warmup_cosine_scheduler(opt, epochs, warmup=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        aux_scale = min(1.0, ep / 5.0)
        for batch in loader:
            static_ctx = batch["static_ctx"].to(device, non_blocking=True)
            goes_seq, smoke_aug = apply_blind_gap_aug(
                batch["goes_seq"].to(device, non_blocking=True), batch["smoke_seq"].to(device, non_blocking=True)
            )
            smoke_seq = torch.zeros_like(smoke_aug) if zero_smoke else smoke_aug
            loss_smoke = None if zero_smoke else smoke_seq
            action_seq = batch["action_seq"].to(device, non_blocking=True)
            wind_seq = batch["wind_seq"].to(device, non_blocking=True)
            active_gt = batch["active_gt"].to(device, non_blocking=True)
            burned_gt = batch["burned_gt"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, action_seq, wind_seq)
                loss, _ = crit(out, active_gt, burned_gt, goes_seq, smoke_mask=loss_smoke, aux_scale=aux_scale)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer=opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
        sched.step()
        if ep == 1 or ep == epochs or ep % 5 == 0:
            tag = "SatFire-NoGate" if zero_smoke else "SatFire-WM"
            print(f"  [{tag}] Epoch {ep:02d}/{epochs} | Loss={tot / max(1, len(loader)):.4f}")


@torch.no_grad()
def fit_temperature_scaling(
    model: SatFireJEPAWorldModel,
    cal_loader: Optional[DataLoader],
    device: torch.device,
    zero_smoke: bool = False,
    smoke_rate: float = 0.35,
) -> float:
    """Fit 1-parameter post-hoc temperature T on held-out training calibration split (zero test leakage)."""
    if cal_loader is None or len(cal_loader.dataset) == 0:
        return 1.0
    model.eval()
    logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    for b_idx, batch in enumerate(cal_loader):
        static_ctx = batch["static_ctx"].to(device)
        goes_raw, smoke_raw = apply_smoke_mask_eval(
            batch["goes_seq"], batch["smoke_seq"], smoke_rate, seed_offset=5000 + b_idx * 97
        )
        action_seq = batch["action_seq"].to(device)
        wind_seq = batch["wind_seq"].to(device)
        burned_gt = batch["burned_gt"]

        # Pass 1: Heavy-smoke occlusion
        g_sm = goes_raw.to(device)
        s_sm = torch.zeros_like(smoke_raw).to(device) if zero_smoke else smoke_raw.to(device)
        out_sm = model.forward_sequence(static_ctx, g_sm, s_sm, action_seq, wind_seq, deterministic=True)
        logits_list.append(out_sm["burned_logits"][:, -1].float().cpu())
        targets_list.append(burned_gt[:, -1].float().cpu())

        # Pass 2: 2-day blind gap
        if g_sm.shape[1] > 2:
            g_bl = batch["goes_seq"].to(device).clone()
            s_bl = torch.zeros_like(batch["smoke_seq"]).to(device) if zero_smoke else batch["smoke_seq"].to(device).clone()
            g_bl[:, -2:] = 0.0
            if not zero_smoke:
                s_bl[:, -2:] = 1.0
            out_bl = model.forward_sequence(static_ctx, g_bl, s_bl, action_seq, wind_seq, deterministic=True)
            logits_list.append(out_bl["burned_logits"][:, -2:].float().cpu())
            targets_list.append(burned_gt[:, -2:].float().cpu())

    all_logits = torch.cat([x.reshape(-1) for x in logits_list], dim=0)
    all_targets = torch.cat([x.reshape(-1) for x in targets_list], dim=0)
    best_t = 1.0
    best_nll = float("inf")
    for t_val in np.linspace(0.50, 2.50, 81):
        nll = float(F.binary_cross_entropy_with_logits(all_logits / float(t_val), all_targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_val)
    for t_val in np.linspace(max(0.45, best_t - 0.05), min(2.55, best_t + 0.05), 21):
        nll = float(F.binary_cross_entropy_with_logits(all_logits / float(t_val), all_targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_val)
    model.burn_temp.fill_(best_t)
    tag = "SatFire-NoGate" if zero_smoke else "SatFire-WM"
    print(f"  [{tag}] Calibrated Temperature T={best_t:.3f} on train-val split (NLL={best_nll:.4f})")
    return best_t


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
    seq_ious: List[float] = []
    seq_biomes: List[int] = []
    seq_gt_areas: List[float] = []
    horizon_tp: List[float] = [0.0] * max(0, blind_last_k)
    horizon_fp: List[float] = [0.0] * max(0, blind_last_k)
    horizon_fn: List[float] = [0.0] * max(0, blind_last_k)
    calm_surprises: List[float] = []
    growth_surprises: List[float] = []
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
            burn_prob = torch.sigmoid(out["burned_logits"] / model.burn_temp)
            if "surprises" in out and active_gt.shape[1] > 1:
                surp_np = out["surprises"][:, 1:].cpu().numpy()
                area_prev = active_gt[:, :-1].sum(dim=(2, 3, 4)).cpu().numpy() + 1.0
                area_curr = active_gt[:, 1:].sum(dim=(2, 3, 4)).cpu().numpy() + 1.0
                rel_growth = (area_curr - area_prev) / area_prev
                growth_mask = rel_growth > 0.25
                if growth_mask.any():
                    growth_surprises.extend(surp_np[growth_mask].tolist())
                if (~growth_mask).any():
                    calm_surprises.extend(surp_np[~growth_mask].tolist())
        else:
            out = model.forward_sequence(static_ctx, goes_seq, smoke_seq, wind_seq)
            act_prob = torch.sigmoid(out["active_logits"])
            burn_prob = torch.sigmoid(out["burned_logits"])

        n_frames += goes_seq.shape[0] * goes_seq.shape[1]
        if b_idx == 0:
            sample_preds = [burn_prob[i, -1, 0].cpu().numpy() for i in range(min(3, burn_prob.shape[0]))]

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

        # Per-sequence IoU for paired Wilcoxon significance testing
        bp_seq = burn_pred[:, -1]
        bg_seq = burn_g_eval[:, -1]
        tp_s = (bp_seq * bg_seq).sum(dim=(1, 2, 3))
        fp_s = (bp_seq * (1.0 - bg_seq)).sum(dim=(1, 2, 3))
        fn_s = ((1.0 - bp_seq) * bg_seq).sum(dim=(1, 2, 3))
        seq_ious.extend((tp_s / torch.clamp(tp_s + fp_s + fn_s, min=1e-6)).cpu().tolist())
        b_ids = batch.get("biome_id")
        if b_ids is not None:
            seq_biomes.extend(b_ids.cpu().tolist())
        else:
            seq_biomes.extend([1] * int(bp_seq.shape[0]))
        seq_gt_areas.extend(bg_seq.sum(dim=(1, 2, 3)).cpu().tolist())

        if blind_last_k > 0:
            for hk in range(min(blind_last_k, burn_pred.shape[1])):
                hp = burn_pred[:, hk]
                hg = burn_g_eval[:, hk]
                horizon_tp[hk] += float((hp * hg).sum().item())
                horizon_fp[hk] += float((hp * (1.0 - hg)).sum().item())
                horizon_fn[hk] += float(((1.0 - hp) * hg).sum().item())

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, n_frames)
    act_f1 = (2.0 * act_tp) / max(1e-6, 2.0 * act_tp + act_fp + act_fn)
    act_iou = act_tp / max(1e-6, act_tp + act_fp + act_fn)
    burn_iou = burn_tp / max(1e-6, burn_tp + burn_fp + burn_fn)
    burn_dice = (2.0 * burn_tp) / max(1e-6, 2.0 * burn_tp + burn_fp + burn_fn)

    y_true = np.concatenate(gt_list)
    y_score = np.concatenate(prob_list)
    auprc = float(average_precision_score(y_true > 0.5, y_score)) if (y_true > 0.5).any() else 0.0
    brier, ece = compute_brier_and_ece(y_true > 0.5, y_score)
    params = model.count_parameters() if model is not None else 0

    res_dict: Dict[str, Any] = {
        "model": name,
        "params": int(params),
        "active_f1": round(act_f1, 4),
        "active_iou": round(act_iou, 4),
        "burned_iou": round(burn_iou, 4),
        "burned_dice": round(burn_dice, 4),
        "auprc": round(auprc, 4),
        "brier_score": brier,
        "ece": ece,
        "latency_ms_per_frame": round(elapsed_ms, 3),
        "per_seq_iou": seq_ious,
        "per_seq_biome": seq_biomes,
        "per_seq_gt_area": seq_gt_areas,
    }
    if blind_last_k > 0:
        res_dict["horizon_ious"] = {
            f"day{hk + 1}_iou": round(horizon_tp[hk] / max(1e-6, horizon_tp[hk] + horizon_fp[hk] + horizon_fn[hk]), 4)
            for hk in range(len(horizon_tp))
        }
    if calm_surprises or growth_surprises:
        res_dict["surprise_calm_mean"] = round(float(np.mean(calm_surprises)), 4) if calm_surprises else 0.0
        res_dict["surprise_growth_mean"] = round(float(np.mean(growth_surprises)), 4) if growth_surprises else 0.0
    return (res_dict, sample_preds)


def benchmark_onnx_retention(
    model: SatFireJEPAWorldModel,
    test_ds: Dataset,
    smoke_rate: float,
    out_dir: Path,
    max_eval_seq: int = 80,
) -> Optional[Dict[str, Any]]:
    """Export FP32 & dynamic INT8 ONNX and measure real 2021 wildfire accuracy retention on CPU."""
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except Exception as exc:
        print(f"[ONNX Retention] Skipped ({exc}).")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    wm_cpu = SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96, wind_dim=model.wind_dim, h32_ch=model.h32_ch).cpu().eval()
    wm_cpu.load_state_dict(model.state_dict())
    wrapper = OnnxStepWrapper(wm_cpu).eval()

    h_d = torch.zeros(1, 96, 16, 16)
    mu_d = torch.zeros(1, 64, 16, 16)
    lv_d = torch.zeros(1, 64, 16, 16)
    st_d = torch.randn(1, 5, 64, 64)
    g_d = torch.rand(1, 1, 8, 8)
    sm_d = torch.zeros(1, 1, 8, 8)
    ac_d = torch.zeros(1, 2, 64, 64)
    wd_d = torch.zeros(1, model.wind_dim, dtype=torch.float32)
    wd_d[0, :3] = torch.tensor([0.45, 0.7, -0.7])
    hp_d = torch.tensor([1.0], dtype=torch.float32)
    bl_d = torch.full((1, 1, 64, 64), -6.0, dtype=torch.float32)
    h32_d = torch.zeros(1, model.h32_ch, 32, 32)

    fp32_path = str(out_dir / "satfire_wm_fp32.onnx")
    export_kwargs: Dict[str, Any] = {
        "input_names": ["h_prev", "mu_prior_prev", "logvar_prior_prev", "static_ctx", "goes_obs", "smoke_mask", "action_eff", "wind_vec", "has_prior", "burn_logit_prev", "h32_prev"],
        "output_names": ["h_next", "mu_prior_next", "logvar_prior_next", "active_prob", "burned_prob", "goes_pred", "surprise", "burn_logit_next", "h32_next"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(wrapper, (h_d, mu_d, lv_d, st_d, g_d, sm_d, ac_d, wd_d, hp_d, bl_d, h32_d), fp32_path, **export_kwargs)

    int8_path = str(out_dir / "satfire_wm_int8.onnx")
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

    n_eval = min(max_eval_seq, len(test_ds))
    eval_loader = DataLoader(ListDataset([test_ds[i] for i in range(n_eval)]), batch_size=1, shuffle=False)

    def _eval_ort(onnx_path: str) -> Dict[str, float]:
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        tp = fp = fn = 0.0
        probs, gts = [], []
        t0 = time.perf_counter()
        n_frames = 0
        for b_idx, batch in enumerate(eval_loader):
            goes_m, smoke_m = apply_smoke_mask_eval(batch["goes_seq"], batch["smoke_seq"], smoke_rate, seed_offset=b_idx * 97)
            h_p = np.zeros((1, 96, 16, 16), dtype=np.float32)
            mu_p = np.zeros((1, 64, 16, 16), dtype=np.float32)
            lv_p = np.zeros((1, 64, 16, 16), dtype=np.float32)
            bl_p = np.full((1, 1, 64, 64), -6.0, dtype=np.float32)
            h32_p = np.zeros((1, model.h32_ch, 32, 32), dtype=np.float32)
            st_np = batch["static_ctx"].numpy()
            t_len = goes_m.shape[1]
            last_burn = None
            for step in range(t_len):
                feed = {
                    "h_prev": h_p,
                    "mu_prior_prev": mu_p,
                    "logvar_prior_prev": lv_p,
                    "static_ctx": st_np,
                    "goes_obs": goes_m[:, step].numpy(),
                    "smoke_mask": smoke_m[:, step].numpy(),
                    "action_eff": batch["action_seq"][:, step].numpy(),
                    "wind_vec": batch["wind_seq"][:, step].numpy(),
                    "has_prior": np.array([0.0 if step == 0 else 1.0], dtype=np.float32),
                    "burn_logit_prev": bl_p,
                    "h32_prev": h32_p,
                }
                h_p, mu_p, lv_p, _, burn_p, _, _, bl_p, h32_p = sess.run(None, feed)
                n_frames += 1
                pred = (burn_p > 0.5).astype(np.float32)
                gt = batch["burned_gt"][:, step].numpy()
                tp += float((pred * gt).sum())
                fp += float((pred * (1.0 - gt)).sum())
                fn += float(((1.0 - pred) * gt).sum())
                last_burn = burn_p
            probs.append(last_burn.ravel())
            gts.append(batch["burned_gt"][:, -1].numpy().ravel())

        ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_frames)
        iou = tp / max(1e-6, tp + fp + fn)
        y_t = np.concatenate(gts)
        y_s = np.concatenate(probs)
        auprc = float(average_precision_score(y_t > 0.5, y_s)) if (y_t > 0.5).any() else 0.0
        mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)
        return {"size_mb": round(mb, 2), "cpu_ms": round(ms, 2), "cpu_fps": round(1000.0 / max(0.01, ms), 1), "heavy_smoke_iou": round(iou, 4), "heavy_smoke_auprc": round(auprc, 4)}

    fp32_res = _eval_ort(fp32_path)
    int8_res = _eval_ort(int8_path)
    report = {
        "n_eval_sequences": n_eval,
        "fp32": fp32_res,
        "int8": int8_res,
        "delta_iou": round(int8_res["heavy_smoke_iou"] - fp32_res["heavy_smoke_iou"], 4),
        "delta_auprc": round(int8_res["heavy_smoke_auprc"] - fp32_res["heavy_smoke_auprc"], 4),
    }
    with open(out_dir / "onnx_quantization_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def aggregate_seed_runs(runs: List[List[Dict[str, float]]]) -> List[Dict[str, Any]]:
    """Aggregate list-of-seed model metric dicts into mean & std per model."""
    n_models = len(runs[0])
    keys = ["active_f1", "active_iou", "burned_iou", "burned_dice", "auprc", "brier_score", "ece", "latency_ms_per_frame"]
    agg: List[Dict[str, Any]] = []
    for m_idx in range(n_models):
        base = {"model": runs[0][m_idx]["model"], "params": runs[0][m_idx]["params"]}
        for k in keys:
            vals = [r[m_idx][k] for r in runs]
            base[k] = round(float(np.mean(vals)), 4)
            base[f"{k}_std"] = round(float(np.std(vals)), 4)
        agg.append(base)
    return agg


def compute_stratified_generalization(
    smoke_seed0: List[Dict[str, Any]],
    blind_seed0: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute Cross-Biome (Forest/Shrub/Grass) & Top-20% Extreme Megafire stratified IoUs."""
    biomes = np.asarray(smoke_seed0[-1].get("per_seq_biome", []), dtype=np.int64)
    areas = np.asarray(smoke_seed0[-1].get("per_seq_gt_area", []), dtype=np.float64)
    if len(biomes) == 0 or len(areas) == 0:
        return []
    mega_thr = float(np.percentile(areas, 80.0))
    mega_mask = areas >= mega_thr
    mod_mask = ~mega_mask
    rows: List[Dict[str, Any]] = []
    for rs, rb in zip(smoke_seed0, blind_seed0):
        s_ious = np.asarray(rs["per_seq_iou"], dtype=np.float64)
        b_ious = np.asarray(rb["per_seq_iou"], dtype=np.float64)
        def _m(arr: np.ndarray, mask: np.ndarray) -> float:
            return round(float(arr[mask].mean()), 4) if np.any(mask) else 0.0
        rows.append({
            "model": rs["model"],
            "forest_smoke_iou": _m(s_ious, biomes == 0),
            "shrub_smoke_iou": _m(s_ious, biomes == 1),
            "grass_smoke_iou": _m(s_ious, biomes == 2),
            "moderate_smoke_iou": _m(s_ious, mod_mask),
            "megafire_smoke_iou": _m(s_ious, mega_mask),
            "megafire_2day_blind_iou": _m(b_ious, mega_mask),
        })
    return rows


def save_outputs(
    out_dir: Path,
    seeds: List[int],
    clear_runs: List[List[Dict]],
    smoke_runs: List[List[Dict]],
    blind_runs: List[List[Dict]],
    blind3_runs: List[List[Dict]],
    wilcoxon_report: Dict[str, Dict[str, float]],
    qual_batch: Dict[str, torch.Tensor],
    qual_preds: Dict[str, List[np.ndarray]],
    onnx_report: Optional[Dict[str, Any]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_agg = aggregate_seed_runs(clear_runs)
    smoke_agg = aggregate_seed_runs(smoke_runs)
    blind_agg = aggregate_seed_runs(blind_runs)
    blind3_agg = aggregate_seed_runs(blind3_runs)
    stratified = compute_stratified_generalization(smoke_runs[0], blind_runs[0])

    # Strip per-sequence arrays before JSON serialization to keep files compact
    strip_keys = {"per_seq_iou", "per_seq_biome", "per_seq_gt_area"}
    def _strip(runs_list: List[List[Dict]]) -> List[List[Dict]]:
        return [[{k: v for k, v in row.items() if k not in strip_keys} for row in seed_rows] for seed_rows in runs_list]

    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": seeds,
                "clear_sky_2021": clear_agg,
                "heavy_smoke_35pct_2021": smoke_agg,
                "blind_orbital_gap_2day_2021": blind_agg,
                "blind_orbital_gap_3day_2021": blind3_agg,
                "wilcoxon_vs_satfire_full": wilcoxon_report,
                "stratified_generalization_2021": stratified,
            },
            f,
            indent=2,
        )
    with open(out_dir / "benchmark_results_multiseed.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": seeds,
                "clear_runs": _strip(clear_runs),
                "smoke_runs": _strip(smoke_runs),
                "blind_runs": _strip(blind_runs),
                "blind3_runs": _strip(blind3_runs),
            },
            f,
            indent=2,
        )

    def _fmt(row: Dict[str, Any], k: str) -> str:
        return f"{row[k]:.4f}±{row[f'{k}_std']:.4f}" if len(seeds) > 1 else f"{row[k]:.4f}"

    lines = [
        f"# WildfireSpreadTS (Held-Out 2021 US Wildfires, {len(seeds)}-Seed Mean±Std) Benchmark",
        "",
        "| Model | Params | Clear Burned IoU | Heavy-Smoke Burned IoU | Heavy-Smoke Active F1 | 2-Day Blind Burned IoU | 2-Day Blind AUPRC | Latency (ms/f) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rc, rs, rb in zip(clear_agg, smoke_agg, blind_agg):
        lines.append(
            f"| {rc['model']} | {rc['params']:,} | {_fmt(rc, 'burned_iou')} | "
            f"**{_fmt(rs, 'burned_iou')}** | {_fmt(rs, 'active_f1')} | **{_fmt(rb, 'burned_iou')}** | "
            f"{_fmt(rb, 'auprc')} | {rs['latency_ms_per_frame']:.2f} |"
        )

    lines.extend([
        "",
        "## Probabilistic Calibration & 3-Day Blind Rollout + Wilcoxon Significance (Seed 0)",
        "",
        "| Model | Smoke Brier ↓ | Smoke ECE ↓ | 3-Day Blind IoU | Wilcoxon p (Smoke vs Full) | Wilcoxon p (Blind vs Full) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rs, rb3 in zip(smoke_agg, blind3_agg):
        mname = rs["model"]
        wp = wilcoxon_report.get(mname, {})
        lines.append(
            f"| {mname} | {rs['brier_score']:.4f} | {rs['ece']:.4f} | {_fmt(rb3, 'burned_iou')} | "
            f"{wp.get('smoke_p', 1.0):.2e} | {wp.get('blind_p', 1.0):.2e} |"
        )

    if stratified:
        lines.extend([
            "",
            "## Cross-Biome & Extreme Megafire Stratified Generalization (2021 Held-Out)",
            "",
            "| Model | Forest Smoke IoU | Shrub Smoke IoU | Grass Smoke IoU | Moderate Smoke IoU | Top-20% Megafire Smoke IoU | Megafire 2-Day Blind IoU |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for sr in stratified:
            lines.append(
                f"| {sr['model']} | {sr['forest_smoke_iou']:.4f} | {sr['shrub_smoke_iou']:.4f} | {sr['grass_smoke_iou']:.4f} | "
                f"{sr['moderate_smoke_iou']:.4f} | **{sr['megafire_smoke_iou']:.4f}** | **{sr['megafire_2day_blind_iou']:.4f}** |"
            )

    if onnx_report is not None:
        fp32, int8 = onnx_report["fp32"], onnx_report["int8"]
        lines.extend(
            [
                "",
                f"## Edge ONNX FP32 vs INT8 Retention ({onnx_report['n_eval_sequences']} Real 2021 Sequences, CPU)",
                "",
                "| Precision | Model Size | CPU Latency | Heavy-Smoke Burned IoU | Heavy-Smoke AUPRC |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| FP32 ONNX | {fp32['size_mb']:.2f} MB | {fp32['cpu_ms']:.2f} ms ({fp32['cpu_fps']:.1f} FPS) | {fp32['heavy_smoke_iou']:.4f} | {fp32['heavy_smoke_auprc']:.4f} |",
                f"| INT8 ONNX | **{int8['size_mb']:.2f} MB** | **{int8['cpu_ms']:.2f} ms ({int8['cpu_fps']:.1f} FPS)** | **{int8['heavy_smoke_iou']:.4f}** (Δ={onnx_report['delta_iou']:+.4f}) | **{int8['heavy_smoke_auprc']:.4f}** (Δ={onnx_report['delta_auprc']:+.4f}) |",
            ]
        )

    (out_dir / "benchmark_table.md").write_text("\n".join(lines), encoding="utf-8")

    # 3-panel comparison figure with error bars
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)
    names = [r["model"] for r in clear_agg]
    x = np.arange(len(names))
    w = 0.26

    for ax, metric, title in zip(
        axes,
        ["burned_iou", "active_f1", "auprc"],
        ["(a) Burned Area IoU", "(b) Active Fire F1", "(c) AUPRC (Precision-Recall)"],
    ):
        ax.bar(x - w, [r[metric] for r in clear_agg], yerr=[r[f"{metric}_std"] for r in clear_agg], capsize=2, width=w, color="#3b82f6", label="Clear Sky (0%)")
        ax.bar(x, [r[metric] for r in smoke_agg], yerr=[r[f"{metric}_std"] for r in smoke_agg], capsize=2, width=w, color="#f97316", label="Heavy Smoke (35%)")
        ax.bar(x + w, [r[metric] for r in blind_agg], yerr=[r[f"{metric}_std"] for r in blind_agg], capsize=2, width=w, color="#8b5cf6", label="2-Day Blind Gap")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=24, ha="right", fontsize=8.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "benchmark_comparison.png", dpi=150)
    plt.close(fig)

    # Qualitative 2021 visualization across modern SOTA models
    n_ex = min(3, qual_batch["static_ctx"].shape[0])
    cols = ["GOES 8x8", "NDVI", "VIIRS GT", "UNet-2D", "UTAE", "SimVP", "ConvLSTM", "SatFire-WM"]
    fig, axes = plt.subplots(n_ex, len(cols), figsize=(17.5, 2.5 * n_ex), dpi=150)
    if n_ex == 1:
        axes = np.expand_dims(axes, axis=0)
    for i in range(n_ex):
        panels = [
            qual_batch["goes_seq"][i, -1, 0].numpy(),
            qual_batch["static_ctx"][i, 0].numpy(),
            qual_batch["burned_gt"][i, -1, 0].numpy(),
            qual_preds["UNet-2D"][i],
            qual_preds["UTAE (ICCV 21)"][i],
            qual_preds["SimVP (CVPR 22)"][i],
            qual_preds["ConvLSTM"][i],
            qual_preds["SatFire-WM (Full)"][i],
        ]
        cmaps = ["inferno", "YlGn", "hot", "hot", "hot", "hot", "hot", "hot"]
        for j, (arr, cm) in enumerate(zip(panels, cmaps)):
            axes[i, j].imshow(arr, cmap=cm, vmin=0.0, vmax=1.0 if j != 1 else None)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=9.0, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "qualitative_2021_wildfires.png", dpi=150)
    plt.close(fig)


def load_or_build_datasets(args: argparse.Namespace) -> Tuple[Dataset, Dataset]:
    cache_path = Path(args.cache_file) if args.cache_file else None
    if cache_path and cache_path.exists():
        print(f"Loading cached WildfireSpreadTS tensors from {cache_path} ...")
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return ListDataset(blob["train"]), ListDataset(blob["test"])

    train_years = [y.strip() for y in args.train_years.split(",") if y.strip()]
    test_years = [y.strip() for y in args.test_years.split(",") if y.strip()]
    preload = not args.no_preload_ram
    train_ds = WildfireSpreadTSDataset(
        args.data_dir, years=train_years, seq_len=args.seq_len, smoke_occlusion_rate=0.25, max_samples=args.max_train, preload_ram=preload, preload_workers=args.preload_workers
    )
    test_ds = WildfireSpreadTSDataset(
        args.data_dir, years=test_years, seq_len=args.seq_len, smoke_occlusion_rate=0.0, max_samples=args.max_test, preload_ram=preload, preload_workers=args.preload_workers
    )
    if cache_path and preload:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": [train_ds[i] for i in range(len(train_ds))], "test": [test_ds[i] for i in range(len(test_ds))]}, cache_path)
        print(f"Saved dataset tensor cache to {cache_path}")
    return train_ds, test_ds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="7-Model Multi-Seed Benchmark on WildfireSpreadTS")
    p.add_argument("--data-dir", type=str, default="/kaggle/input/datasets/ehteshamashraf/wildfirespreadts/WildfireSpreadTS")
    p.add_argument("--train-years", type=str, default="2018,2019,2020")
    p.add_argument("--test-years", type=str, default="2021")
    p.add_argument("--seq-len", type=int, default=5)
    p.add_argument("--max-train", type=int, default=900)
    p.add_argument("--max-test", type=int, default=250)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--smoke-rate", type=float, default=0.35)
    p.add_argument("--seeds", type=str, default="42,123,2025")
    p.add_argument("--cache-file", type=str, default="")
    p.add_argument("--only-cache", action="store_true", help="Build and save --cache-file then exit immediately")
    p.add_argument("--no-preload-ram", action="store_true")
    p.add_argument("--preload-workers", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--matched-params", action="store_true", help="Widen ConvLSTM/UTAE/SimVP baselines to ~1.1M params")
    p.add_argument("--resume", action="store_true", help="Resume from per-model checkpoints in out_dir/checkpoints")
    p.add_argument("--out-dir", type=str, default="./outputs_wildfirespreadts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    dl_workers = args.num_workers if (device.type == "cuda" and os.name != "nt") else 0
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"Running 7-Model WildfireSpreadTS Benchmark on {device} | seeds={seeds} | bs={args.batch_size} | lr={args.lr}")

    train_ds, test_clear_ds = load_or_build_datasets(args)
    if args.only_cache:
        print(f"Cache-only build finished ({len(train_ds)} train / {len(test_clear_ds)} test).")
        return
    wind_dim = int(train_ds[0]["wind_seq"].shape[-1])
    in_ch = 7 + wind_dim
    clear_loader = DataLoader(
        test_clear_ds, batch_size=args.batch_size, shuffle=False, num_workers=dl_workers, pin_memory=(device.type == "cuda"), persistent_workers=(dl_workers > 0)
    )
    if len(train_ds) >= 64:
        rng_cal = np.random.default_rng(2024)
        perm_cal = rng_cal.permutation(len(train_ds))
        n_cal = max(16, int(0.08 * len(train_ds)))
        cal_ds = ListDataset([train_ds[int(i)] for i in perm_cal[:n_cal]])
        fit_ds = ListDataset([train_ds[int(i)] for i in perm_cal[n_cal:]])
        cal_loader: Optional[DataLoader] = DataLoader(
            cal_ds, batch_size=args.batch_size, shuffle=False, num_workers=dl_workers, pin_memory=(device.type == "cuda"), persistent_workers=(dl_workers > 0)
        )
    else:
        fit_ds = train_ds
        cal_loader = None
    print(f"Train windows: {len(fit_ds)} (+{len(cal_ds) if cal_loader is not None else 0} train-cal) | Test windows (2021): {len(test_clear_ds)} | in_ch={in_ch}")

    clear_runs, smoke_runs, blind_runs, blind3_runs = [], [], [], []
    qual_preds: Dict[str, List[np.ndarray]] = {}
    onnx_report: Optional[Dict[str, Any]] = None
    wilcoxon_report: Dict[str, Dict[str, float]] = {}
    out_dir = Path(args.out_dir)
    if (
        args.resume
        and (out_dir / "benchmark_results.json").exists()
        and (out_dir / "benchmark_table.md").exists()
        and (out_dir / "best_satfire_wm_2021.pt").exists()
    ):
        print(f"[Resume] Benchmark already complete in {out_dir}, skipping.")
        return

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_entries = [
        ("Persistence", "persistence", None, False, False),
        ("UNet-2D", "unet2d", lambda: UNet2DBaseline(in_ch=in_ch), False, False),
        (
            "ConvLSTM",
            "convlstm",
            lambda: ConvLSTMBaseline(in_ch=in_ch, hid=128) if args.matched_params else ConvLSTMBaseline(in_ch=in_ch),
            False,
            False,
        ),
        (
            "UTAE (ICCV 21)",
            "utae",
            lambda: UTAEBaseline(in_ch=in_ch, base_ch=56) if args.matched_params else UTAEBaseline(in_ch=in_ch),
            False,
            False,
        ),
        (
            "SimVP (CVPR 22)",
            "simvp",
            lambda: SimVPBaseline(in_ch=in_ch, hid=160) if args.matched_params else SimVPBaseline(in_ch=in_ch),
            False,
            False,
        ),
        (
            "SatFire-WM (No-Gate)",
            "satfire_nogate",
            lambda: SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96, wind_dim=wind_dim),
            True,
            True,
        ),
        (
            "SatFire-WM (Full)",
            "satfire_full",
            lambda: SatFireJEPAWorldModel(static_ch=5, latent_ch=64, hidden_ch=96, wind_dim=wind_dim),
            True,
            False,
        ),
    ]

    for s_idx, seed in enumerate(seeds):
        print(f"\n=== Seed {seed} ({s_idx + 1}/{len(seeds)}) ===")
        set_all_seeds(seed)
        train_loader = DataLoader(
            fit_ds, batch_size=args.batch_size, shuffle=True, num_workers=dl_workers, pin_memory=(device.type == "cuda"), persistent_workers=(dl_workers > 0)
        )

        c_rows, s_rows, b_rows, b3_rows = [], [], [], []
        for m_idx, (name, slug, builder, is_sf, z_sm) in enumerate(model_entries):
            ckpt_file = ckpt_dir / f"seed{seed}_{slug}_v4.pt"
            mdl = None
            if args.resume and ckpt_file.exists():
                blob = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                rc, rs, rb, rb3 = blob["rc"], blob["rs"], blob["rb"], blob["rb3"]
                if s_idx == 0 and blob.get("qual_preds") is not None:
                    qual_preds[name] = blob["qual_preds"]
                print(f"  [Resume] Loaded completed model checkpoint: {ckpt_file.name}")
            else:
                set_all_seeds(seed + m_idx * 17)
                mdl = builder() if builder is not None else None
                if mdl is not None:
                    if is_sf:
                        train_satfire(mdl, train_loader, args.epochs, device, args.amp, zero_smoke=z_sm, lr=args.lr)
                        fit_temperature_scaling(mdl, cal_loader, device, zero_smoke=z_sm, smoke_rate=args.smoke_rate)
                    else:
                        train_baseline(mdl, train_loader, args.epochs, device, args.amp, lr=args.lr)
                rc, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=0.0)
                rs, preds = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=args.smoke_rate)
                rb, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=0.0, blind_last_k=2)
                rb3, _ = evaluate_model(name, mdl, clear_loader, device, is_satfire=is_sf, zero_smoke=z_sm, eval_smoke_rate=0.0, blind_last_k=3)
                if s_idx == 0:
                    qual_preds[name] = preds
                _atomic_torch_save(
                    {"name": name, "rc": rc, "rs": rs, "rb": rb, "rb3": rb3, "qual_preds": preds if s_idx == 0 else None},
                    ckpt_file,
                )

            c_rows.append(rc)
            s_rows.append(rs)
            b_rows.append(rb)
            b3_rows.append(rb3)

            if s_idx == 0 and slug == "satfire_full":
                best_ckpt_path = out_dir / "best_satfire_wm_2021.pt"
                if mdl is not None:
                    _atomic_torch_save({"model": mdl.state_dict(), "args": vars(args)}, best_ckpt_path)
                onnx_rep_path = out_dir / "onnx_quantization_report.json"
                if args.resume and onnx_rep_path.exists() and (out_dir / "satfire_wm_int8.onnx").exists():
                    onnx_report = json.loads(onnx_rep_path.read_text(encoding="utf-8"))
                else:
                    if mdl is None:
                        mdl = builder()
                        ckpt_blob = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                        mdl.load_state_dict(ckpt_blob["model"])
                    onnx_report = benchmark_onnx_retention(mdl, test_clear_ds, args.smoke_rate, out_dir)

            if mdl is not None:
                del mdl
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        clear_runs.append(c_rows)
        smoke_runs.append(s_rows)
        blind_runs.append(b_rows)
        blind3_runs.append(b3_rows)

        if s_idx == 0:
            sf_smoke_seq = s_rows[-1]["per_seq_iou"]
            sf_blind_seq = b_rows[-1]["per_seq_iou"]
            for s_row, b_row in zip(s_rows, b_rows):
                wilcoxon_report[s_row["model"]] = {
                    "smoke_p": compute_wilcoxon_p(sf_smoke_seq, s_row["per_seq_iou"]),
                    "blind_p": compute_wilcoxon_p(sf_blind_seq, b_row["per_seq_iou"]),
                }

    qual_batch = dict(next(iter(clear_loader)))
    qual_goes, qual_smoke = apply_smoke_mask_eval(qual_batch["goes_seq"], qual_batch["smoke_seq"], args.smoke_rate, seed_offset=0)
    qual_batch["goes_seq"] = qual_goes
    qual_batch["smoke_seq"] = qual_smoke

    save_outputs(out_dir, seeds, clear_runs, smoke_runs, blind_runs, blind3_runs, wilcoxon_report, qual_batch, qual_preds, onnx_report)
    print("\n" + (out_dir / "benchmark_table.md").read_text(encoding="utf-8"))
    print(f"\nSaved all Stage 2 results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
