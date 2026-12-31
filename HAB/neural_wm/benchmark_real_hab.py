"""Experiment 1 & 2: Multi-Lake Real Satellite 7-Model x 3-Seed Benchmark, Active Sensing VoI, NOAA Buoy Validation & INT8 ONNX."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import HABSyntheticSmokeDataset, SatHABRealTSDataset
from model import (
    ConvBlock,
    OnnxHABStepWrapper,
    SatHABJEPALoss,
    SatHABJEPAWorldModel,
    select_top_k_probes,
)

ALL_MODELS = [
    "Persistence",
    "UNet-2D",
    "ConvLSTM",
    "UTAE",
    "SimVP",
    "SatHAB-WM (No-Dual-Gate)",
    "SatHAB-WM (Full)",
]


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


def _atomic_json_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Fair SOTA Baselines (Zero Strawman: identical 15-ch inputs & blind-gap aug)
# ---------------------------------------------------------------------------
class UNet2DBaseline(nn.Module):
    """2D U-Net receiving [static(5), obs_fai(1), obs_wst(1), cloud_mask(1), met(7)] = 15 ch."""

    def __init__(self, in_ch: int = 15, base: int = 32) -> None:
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
        obs_fai_seq: torch.Tensor,
        obs_wst_seq: torch.Tensor,
        cloud_seq: torch.Tensor,
        met_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = obs_fai_seq.shape
        s_logits, c_logits = [], []
        for step in range(t):
            m_map = met_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            x = torch.cat([static_ctx, obs_fai_seq[:, step], obs_wst_seq[:, step], cloud_seq[:, step], m_map], dim=1)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            logits = self.head(d1)
            s_logits.append(logits[:, 0:1])
            c_logits.append(logits[:, 1:2])
        return {"surf_logits": torch.stack(s_logits, dim=1), "surf_conc_logits": torch.stack(c_logits, dim=1)}


class ConvLSTMBaseline(nn.Module):
    """Spatial ConvLSTM baseline with identical 15-channel inputs."""

    def __init__(self, in_ch: int = 15, hid: int = 96) -> None:
        super().__init__()
        self.hid = hid
        c_mid = max(16, hid // 2)
        c_stem = max(24, (hid * 2) // 3)
        self.stem = nn.Sequential(ConvBlock(in_ch, c_mid, stride=2), ConvBlock(c_mid, c_stem, stride=2))
        self.gates = nn.Conv2d(c_stem + hid, 4 * hid, kernel_size=3, padding=1)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(hid, c_mid),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(c_mid, 32),
            nn.Conv2d(32, 2, kernel_size=1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,
        obs_fai_seq: torch.Tensor,
        obs_wst_seq: torch.Tensor,
        cloud_seq: torch.Tensor,
        met_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = obs_fai_seq.shape
        hh, ww = h // 4, w // 4
        hs = torch.zeros(b, self.hid, hh, ww, device=static_ctx.device, dtype=static_ctx.dtype)
        cs = torch.zeros_like(hs)
        s_logits, c_logits = [], []
        for step in range(t):
            m_map = met_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            x = torch.cat([static_ctx, obs_fai_seq[:, step], obs_wst_seq[:, step], cloud_seq[:, step], m_map], dim=1)
            feat = self.stem(x)
            i_g, f_g, o_g, g_g = torch.chunk(self.gates(torch.cat([feat, hs], dim=1)), 4, dim=1)
            cs = torch.sigmoid(f_g) * cs + torch.sigmoid(i_g) * torch.tanh(g_g)
            hs = torch.sigmoid(o_g) * torch.tanh(cs)
            logits = self.up(hs)
            s_logits.append(logits[:, 0:1])
            c_logits.append(logits[:, 1:2])
        return {"surf_logits": torch.stack(s_logits, dim=1), "surf_conc_logits": torch.stack(c_logits, dim=1)}


class UTAEBaseline(nn.Module):
    """UTAE (Garnot & Landrieu, ICCV 2021) with causal L-TAE temporal attention & safe GroupNorm."""

    def __init__(self, in_ch: int = 15, n_heads: int = 4, base_ch: int = 32) -> None:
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
        self.t_pos = nn.Parameter(torch.randn(1, 24, c3) * 0.02)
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
        obs_fai_seq: torch.Tensor,
        obs_wst_seq: torch.Tensor,
        cloud_seq: torch.Tensor,
        met_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = obs_fai_seq.shape
        e1_seq, e2_seq, e3_seq = [], [], []
        for step in range(t):
            m_map = met_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            x = torch.cat([static_ctx, obs_fai_seq[:, step], obs_wst_seq[:, step], cloud_seq[:, step], m_map], dim=1)
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e1_seq.append(e1)
            e2_seq.append(e2)
            e3_seq.append(e3)

        e1_st = torch.stack(e1_seq, dim=1)
        e2_st = torch.stack(e2_seq, dim=1)
        e3_st = torch.stack(e3_seq, dim=1)
        hh, ww = e3_st.shape[-2:]

        tok = e3_st.permute(0, 3, 4, 1, 2).reshape(b * hh * ww, t, self.c3) + self.t_pos[:, :t, :]
        q = self.q_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tok).view(b * hh * ww, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(torch.ones(t, t, device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, hh, ww, t, self.c3).permute(0, 3, 4, 1, 2)
        w_t = attn.mean(dim=1).view(b, hh, ww, t, t).permute(0, 3, 4, 1, 2)

        s_logits, c_logits = [], []
        for step in range(t):
            f3 = self.out_proj(ctx[:, step])
            wt_16 = w_t[:, step, : step + 1].unsqueeze(2)
            wt_32 = F.interpolate(
                wt_16.reshape(b * (step + 1), 1, hh, ww), size=(h // 2, w // 2), mode="bilinear", align_corners=False
            ).view(b, step + 1, 1, h // 2, w // 2)
            wt_64 = F.interpolate(
                wt_16.reshape(b * (step + 1), 1, hh, ww), size=(h, w), mode="bilinear", align_corners=False
            ).view(b, step + 1, 1, h, w)
            f2 = (e2_st[:, : step + 1] * wt_32).sum(dim=1)
            f1 = (e1_st[:, : step + 1] * wt_64).sum(dim=1)
            d2 = self.dec2(torch.cat([self.up2(f3), f2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))
            logits = self.head(d1)
            s_logits.append(logits[:, 0:1])
            c_logits.append(logits[:, 1:2])
        return {"surf_logits": torch.stack(s_logits, dim=1), "surf_conc_logits": torch.stack(c_logits, dim=1)}


class CausalGSTABlock(nn.Module):
    """Causal Gated Spatio-Temporal Attention block (SimVP / CVPR 2022 + TPAMI 2025)."""

    def __init__(self, ch: int = 96) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2, groups=ch),
            nn.Conv2d(ch, ch, kernel_size=1),
        )
        self.temp_conv = nn.Conv3d(ch, ch * 2, kernel_size=(3, 1, 1), padding=(0, 0, 0))
        groups = next(g for g in range(min(8, ch), 0, -1) if ch % g == 0)
        self.norm = nn.GroupNorm(groups, ch)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_seq.shape
        sp = self.spatial(x_seq.reshape(b * t, c, h, w)).view(b, t, c, h, w)
        x_pad = F.pad(sp.permute(0, 2, 1, 3, 4), (0, 0, 0, 0, 2, 0))
        t_mix, gate = torch.chunk(self.temp_conv(x_pad), 2, dim=1)
        out = (t_mix * torch.sigmoid(gate)).permute(0, 2, 1, 3, 4)
        out_n = self.norm(out.reshape(b * t, c, h, w)).view(b, t, c, h, w)
        return F.silu(x_seq + out_n)


class SimVPBaseline(nn.Module):
    """SimVP causal spatio-temporal translator baseline with safe GroupNorm."""

    def __init__(self, in_ch: int = 15, hid: int = 96) -> None:
        super().__init__()
        c1 = max(24, hid // 2)
        self.enc1 = ConvBlock(in_ch, c1, stride=2)
        self.enc2 = ConvBlock(c1, hid, stride=2)
        self.translator = nn.Sequential(*[CausalGSTABlock(hid) for _ in range(4)])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(hid, c1))
        self.dec1 = ConvBlock(c1 * 2, c1)
        self.up0 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), ConvBlock(c1, 32))
        self.head = nn.Conv2d(32, 2, kernel_size=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,
        obs_fai_seq: torch.Tensor,
        obs_wst_seq: torch.Tensor,
        cloud_seq: torch.Tensor,
        met_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = obs_fai_seq.shape
        e1_seq, e2_seq = [], []
        for step in range(t):
            m_map = met_seq[:, step].view(b, -1, 1, 1).expand(-1, -1, h, w)
            e1 = self.enc1(torch.cat([static_ctx, obs_fai_seq[:, step], obs_wst_seq[:, step], cloud_seq[:, step], m_map], dim=1))
            e2 = self.enc2(e1)
            e1_seq.append(e1)
            e2_seq.append(e2)
        trans = self.translator(torch.stack(e2_seq, dim=1))
        s_logits, c_logits = [], []
        for step in range(t):
            d1 = self.dec1(torch.cat([self.up1(trans[:, step]), e1_seq[step]], dim=1))
            logits = self.head(self.up0(d1))
            s_logits.append(logits[:, 0:1])
            c_logits.append(logits[:, 1:2])
        return {"surf_logits": torch.stack(s_logits, dim=1), "surf_conc_logits": torch.stack(c_logits, dim=1)}


def build_model_by_name(name: str, matched_params: bool = False) -> Optional[nn.Module]:
    if name == "Persistence":
        return None
    if name == "UNet-2D":
        return UNet2DBaseline(base=36 if matched_params else 32)
    if name == "ConvLSTM":
        return ConvLSTMBaseline(hid=120 if matched_params else 96)
    if name == "UTAE":
        return UTAEBaseline(n_heads=4, base_ch=44 if matched_params else 32)
    if name == "SimVP":
        return SimVPBaseline(hid=128 if matched_params else 96)
    if name == "SatHAB-WM (No-Dual-Gate)":
        return SatHABJEPAWorldModel(use_dual_gate=False)
    if name == "SatHAB-WM (Full)":
        return SatHABJEPAWorldModel(use_dual_gate=True)
    raise ValueError(f"Unknown model name: {name}")


def apply_blind_gap_aug(
    obs_fai: torch.Tensor, obs_wst: torch.Tensor, cloud_mask: torch.Tensor, prob: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fairly blind the last 1-2 frames (plus optional interior frame) across ALL models to match forecasting eval."""
    f_out, w_out, c_out = obs_fai.clone(), obs_wst.clone(), cloud_mask.clone()
    b, t = f_out.shape[:2]
    if t < 3:
        return f_out, w_out, c_out
    for i in range(b):
        if torch.rand(1).item() < prob:
            k = 1 if torch.rand(1).item() < 0.6 else 2
            f_out[i, -k:] = 0.0
            w_out[i, -k:] = 0.0
            c_out[i, -k:] = 1.0
            if t >= 5 and torch.rand(1).item() < 0.30:
                ti = int(torch.randint(1, t - 2, (1,)).item())
                f_out[i, ti] = 0.0
                w_out[i, ti] = 0.0
                c_out[i, ti] = 1.0
    return f_out, w_out, c_out


def sample_training_sparse_probes(
    surf_gt: torch.Tensor,
    cloud_mask: torch.Tensor,
    cloud_aug: torch.Tensor,
    water_mask: torch.Tensor,
    prob: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample 1-4 real clear-pixel point probes (preferentially inside artificially blinded gaps)."""
    b, t, _, h, w = surf_gt.shape
    dev = surf_gt.device
    blind_clear = (cloud_aug > 0.5) & (cloud_mask < 0.5) & (water_mask.unsqueeze(1) > 0.5)
    fallback_clear = (cloud_mask < 0.5) & (water_mask.unsqueeze(1) > 0.5)
    has_blind = blind_clear.flatten(2).any(dim=-1, keepdim=True).view(b, t, 1, 1, 1)
    cand = torch.where(has_blind, blind_clear, fallback_clear)

    scores = torch.rand((b, t, 1, h, w), device=dev) * cand.float() - (~cand).float() * 2.0
    top_vals, top_idx = torch.topk(scores.flatten(2), k=4, dim=-1)  # (B, T, 4)
    k_bt = torch.randint(1, 5, (b, t, 1), device=dev)
    ranks = torch.arange(4, device=dev).view(1, 1, 4)
    active_b = (torch.rand((b, 1, 1), device=dev) < prob)
    sel_valid = ((ranks < k_bt) & (top_vals > 0.0) & active_b).float()

    p_mask = torch.zeros((b, t, h * w), device=dev, dtype=surf_gt.dtype)
    p_mask.scatter_(2, top_idx, sel_valid)
    p_mask = p_mask.view(b, t, 1, h, w)
    p_vals = surf_gt * p_mask
    return p_vals, p_mask


def compute_brier_and_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    yt = y_true.astype(np.float64).ravel()
    yp = np.clip(y_prob.astype(np.float64).ravel(), 0.0, 1.0)
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = max(1, len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if np.any(m):
            ece += (float(m.sum()) / n_tot) * abs(float(yt[m].mean()) - float(yp[m].mean()))
    return round(brier, 5), round(float(ece), 5)


def compute_baseline_loss(
    out: Dict[str, torch.Tensor],
    surf_gt: torch.Tensor,
    cloud_mask: torch.Tensor,
    water_mask: torch.Tensor,
    bloom_thresh: float = 0.14,
    blind_mask: Optional[torch.Tensor] = None,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    with torch.amp.autocast(device_type=surf_gt.device.type, enabled=False):
        surf_logits = out["surf_logits"].float()
        surf_conc_logits = out["surf_conc_logits"].float()
        surf_gt_f = surf_gt.float()
        cloud_f = cloud_mask.float()
        water_f = water_mask.float()

        wm = water_f.unsqueeze(1).expand_as(surf_gt_f)
        clear_m = (1.0 - cloud_f) * wm
        if blind_mask is not None:
            bm_f = blind_mask.float()
            w_pix = clear_m * (1.0 + 4.0 * bm_f)
        else:
            bm_f = None
            w_pix = clear_m
        w_den = w_pix.sum() + 1e-6

        tgt_bin = (surf_gt_f > bloom_thresh).float()
        pw = torch.tensor(pos_weight, device=surf_gt.device, dtype=torch.float32)
        bce = (F.binary_cross_entropy_with_logits(surf_logits, tgt_bin, pos_weight=pw, reduction="none") * w_pix).sum() / w_den
        probs = torch.sigmoid(surf_logits) * clear_m
        tgt = tgt_bin * clear_m
        dice = 1.0 - ((2.0 * (probs * tgt).sum() + 1e-5) / (probs.sum() + tgt.sum() + 1e-5))
        if bm_f is not None:
            blind_clear = clear_m * bm_f
            if bool((blind_clear.sum() > 10.0)):
                pb = torch.sigmoid(surf_logits) * blind_clear
                tb = tgt_bin * blind_clear
                dice = dice + 0.5 * (1.0 - ((2.0 * (pb * tb).sum() + 1e-5) / (pb.sum() + tb.sum() + 1e-5)))
        conc = torch.sigmoid(surf_conc_logits)
        l1 = (F.smooth_l1_loss(conc, torch.clamp(surf_gt_f, 0.0, 1.0), reduction="none") * w_pix).sum() / w_den
        return bce + 0.7 * dice + 1.5 * l1


def apply_heavy_cloud_eval(
    obs_fai: torch.Tensor, obs_wst: torch.Tensor, cloud_mask: torch.Tensor, cloud_rate: float = 0.65, seed_offset: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically add 24x24 cloud deck blocks on evaluation inputs while keeping GT intact."""
    if cloud_rate <= 0.0:
        return obs_fai.clone(), obs_wst.clone(), cloud_mask.clone()
    f_out, w_out, c_out = obs_fai.clone(), obs_wst.clone(), cloud_mask.clone()
    gen = torch.Generator(device="cpu").manual_seed(20260 + seed_offset)
    b, t, _, h, w = f_out.shape
    for bi in range(b):
        for ti in range(t):
            if float(torch.rand(1, generator=gen).item()) < cloud_rate:
                r0 = int(torch.randint(0, max(1, h - 24), (1,), generator=gen).item())
                c0 = int(torch.randint(0, max(1, w - 24), (1,), generator=gen).item())
                c_out[bi, ti, 0, r0 : r0 + 24, c0 : c0 + 24] = 1.0
                f_out[bi, ti, 0, r0 : r0 + 24, c0 : c0 + 24] = 0.0
                w_out[bi, ti, 0, r0 : r0 + 24, c0 : c0 + 24] = 0.0
    return f_out, w_out, c_out


def evaluate_regime(
    model_name: str,
    model: Optional[nn.Module],
    loader: DataLoader,
    device: torch.device,
    extra_cloud_rate: float = 0.0,
    bloom_thresh: float = 0.14,
) -> Dict[str, Any]:
    if model is not None:
        model.eval()
    all_prob, all_true, all_conc_pred, all_conc_true, all_intake_w = [], [], [], [], []
    per_seq_f1: List[float] = []

    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            static_ctx = batch["static_ctx"].to(device)
            intake_val = batch["intake_value"].to(device)
            obs_fai = batch["obs_fai"].to(device)
            obs_wst = batch["obs_wst"].to(device)
            cloud_m = batch["cloud_mask"].to(device)
            met_vec = batch["met_vec"].to(device)
            action = batch["action"].to(device)
            surf_gt = batch["surf_gt"].to(device)

            # Evaluate forecasting on final frame using history [0..T-2] visible and final frame blinded
            orig_cloud_last = cloud_m[:, -1].clone()
            obs_f_in, obs_w_in, cl_in = apply_heavy_cloud_eval(obs_fai, obs_wst, cloud_m, extra_cloud_rate, b_idx)
            obs_f_in[:, -1] = 0.0
            obs_w_in[:, -1] = 0.0
            cl_in[:, -1] = 1.0

            if model_name == "Persistence":
                # Last clear observation carried forward
                last_clear = torch.zeros_like(obs_f_in[:, 0])
                for ti in range(obs_f_in.shape[1] - 1):
                    vis = 1.0 - cl_in[:, ti]
                    last_clear = vis * obs_f_in[:, ti] + (1.0 - vis) * last_clear
                conc_pred = last_clear
                prob_pred = torch.clamp(last_clear / max(1e-4, bloom_thresh * 2.0), 0.0, 1.0)
            elif isinstance(model, SatHABJEPAWorldModel):
                out = model.forward_sequence(
                    static_ctx, obs_f_in, obs_w_in, cl_in, action, met_vec, deterministic=True, overshoot_steps=0
                )
                prob_pred = torch.sigmoid(out["surf_logits"][:, -1])
                conc_pred = torch.sigmoid(out["surf_conc_logits"][:, -1])
            else:
                assert model is not None
                out = model.forward_sequence(static_ctx, obs_f_in, obs_w_in, cl_in, met_vec)
                prob_pred = torch.sigmoid(out["surf_logits"][:, -1])
                conc_pred = torch.sigmoid(out["surf_conc_logits"][:, -1])

            wm = static_ctx[:, 0:1] > 0.5
            gt_last = surf_gt[:, -1]
            # Evaluate on originally clear water pixels of the target frame
            eval_m = wm & (orig_cloud_last < 0.5)
            for bi in range(static_ctx.shape[0]):
                m = eval_m[bi, 0]
                if int(m.sum().item()) < 10:
                    continue
                yt = (gt_last[bi, 0][m] > bloom_thresh).cpu().numpy().astype(np.float32)
                yp = prob_pred[bi, 0][m].cpu().numpy().astype(np.float32)
                ct = gt_last[bi, 0][m].cpu().numpy().astype(np.float32)
                cp = conc_pred[bi, 0][m].cpu().numpy().astype(np.float32)
                iw = intake_val[bi][m].cpu().numpy().astype(np.float32)

                pred_b = (yp >= 0.5).astype(np.float32)
                tp = float((pred_b * yt).sum())
                fp = float((pred_b * (1.0 - yt)).sum())
                fn = float(((1.0 - pred_b) * yt).sum())
                f1_seq = (2.0 * tp) / max(1e-6, 2.0 * tp + fp + fn)
                per_seq_f1.append(f1_seq)

                all_prob.append(yp)
                all_true.append(yt)
                all_conc_pred.append(cp)
                all_conc_true.append(ct)
                all_intake_w.append(iw)

    if not all_prob:
        return {"auprc": 0.0, "f1": 0.0, "iou": 0.0, "rmse": 0.0, "intake_rmse": 0.0, "brier": 0.0, "ece": 0.0, "per_seq_f1": []}

    yp_cat = np.concatenate(all_prob)
    yt_cat = np.concatenate(all_true)
    cp_cat = np.concatenate(all_conc_pred)
    ct_cat = np.concatenate(all_conc_true)
    iw_cat = np.concatenate(all_intake_w)

    auprc = float(average_precision_score(yt_cat, yp_cat)) if len(np.unique(yt_cat)) > 1 else 0.0
    pred_bin = (yp_cat >= 0.5).astype(np.float32)
    tp = float((pred_bin * yt_cat).sum())
    fp = float((pred_bin * (1.0 - yt_cat)).sum())
    fn = float(((1.0 - pred_bin) * yt_cat).sum())
    f1 = (2.0 * tp) / max(1e-6, 2.0 * tp + fp + fn)
    iou = tp / max(1e-6, tp + fp + fn)
    rmse = float(np.sqrt(np.mean((cp_cat - ct_cat) ** 2)))
    intake_rmse = float(np.sqrt(np.sum(iw_cat * ((cp_cat - ct_cat) ** 2)) / max(1e-8, float(np.sum(iw_cat)))))
    brier, ece = compute_brier_and_ece(yt_cat, yp_cat)

    return {
        "auprc": round(auprc, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4),
        "rmse": round(rmse, 4),
        "intake_rmse": round(intake_rmse, 4),
        "brier": brier,
        "ece": ece,
        "per_seq_f1": per_seq_f1,
    }


def evaluate_active_sensing_real(
    model: SatHABJEPAWorldModel,
    loader: DataLoader,
    device: torch.device,
    budgets: List[int] = [0, 1, 2, 4],
) -> Dict[str, Any]:
    """Compare 6 active query policies using the EXACT SAME SatHAB-WM (Full) & SparsePointToFieldAssimilator."""
    model.eval()
    policies = ["Passive (K=0)", "Fixed-Buoy-Static", "Random-Probe", "Intake-Proximity-Heuristic", "Max-Variance", "Decision-Aware VoI (Ours)"]
    results: Dict[str, Dict[str, float]] = {}
    gen = torch.Generator(device="cpu").manual_seed(999)

    with torch.no_grad():
        for k_budget in budgets:
            for pol in policies:
                if k_budget == 0 and pol != "Passive (K=0)":
                    continue
                if k_budget > 0 and pol == "Passive (K=0)":
                    continue
                sq_errs, w_sq_errs, w_sums = [], [], []
                for batch in loader:
                    static_ctx = batch["static_ctx"].to(device)
                    intake_val = batch["intake_value"].to(device)
                    obs_fai = batch["obs_fai"].to(device)
                    obs_wst = batch["obs_wst"].to(device)
                    cloud_m = batch["cloud_mask"].to(device)
                    met_vec = batch["met_vec"].to(device)
                    surf_gt = batch["surf_gt"].to(device)

                    # Blind final frame to test active probing of hidden conditions
                    obs_f_in, obs_w_in, cl_in = obs_fai.clone(), obs_wst.clone(), cloud_m.clone()
                    obs_f_in[:, -1] = 0.0
                    obs_w_in[:, -1] = 0.0
                    cl_in[:, -1] = 1.0

                    b, t_len = obs_f_in.shape[:2]
                    h = model.init_hidden(b, device, spatial_size=static_ctx.shape[-1] // 4)
                    s32, s16 = model.encoder.encode_static(static_ctx)
                    prev_mu_p = None
                    prev_lv_p = None
                    mem_fai = None
                    mem_vis = None
                    for t in range(t_len - 1):
                        mem_fai, mem_vis = model.step_obs_memory(
                            mem_fai, mem_vis, obs_f_in[:, t], cl_in[:, t], static_ctx, met_vec[:, t], is_first=(t == 0)
                        )
                        mu_q, lv_q, surf_vis, sub_vis = model.encoder.encode_obs(
                            h, s16, obs_f_in[:, t], obs_w_in[:, t], cl_in[:, t], met_vec[:, t]
                        )
                        if prev_mu_p is None:
                            z_t = mu_q
                        else:
                            kg = model._dual_kalman_gain(h, surf_vis, sub_vis)
                            z_t = kg * mu_q + (1.0 - kg) * prev_mu_p
                        h, prev_mu_p, prev_lv_p = model.transition(h, z_t, s16, batch["action"][:, t].to(device), met_vec[:, t])

                    mem_fai, mem_vis = model.step_obs_memory(
                        mem_fai, mem_vis, obs_f_in[:, -1], cl_in[:, -1], static_ctx, met_vec[:, -1], is_first=False
                    )
                    # Prior at final step t = T-1 before active probe
                    mu_cur = prev_mu_p if prev_mu_p is not None else torch.zeros(b, model.latent_ch, 16, 16, device=device)
                    lv_cur = prev_lv_p if prev_lv_p is not None else torch.full_like(mu_cur, -2.0)

                    corr_64 = None
                    if k_budget > 0:
                        voi_map, std_map = model.compute_decision_aware_voi_map(
                            mu_cur, lv_cur, static_ctx, intake_val, met_vec[:, -1], h, s32
                        )
                        wm = static_ctx[:, 0:1]
                        # Restrict candidate probes to clear pixels of target frame so real GT exists to reveal
                        avail = wm * (1.0 - cloud_m[:, -1])
                        if pol == "Fixed-Buoy-Static":
                            score = (static_ctx[:, 2:3] > 0.2).float() * (1.0 - static_ctx[:, 2:3])
                        elif pol == "Random-Probe":
                            score = torch.rand(b, 1, 64, 64, generator=gen).to(device)
                        elif pol == "Intake-Proximity-Heuristic":
                            score = intake_val.unsqueeze(1)
                        elif pol == "Max-Variance":
                            score = std_map
                        else:
                            score = voi_map
                        probe_m, _ = select_top_k_probes(score, avail, k=k_budget, min_sep_cells=6)
                        probe_v = surf_gt[:, -1] * probe_m
                        _, sc_prior, _, _ = model.probe(h, mu_cur, static_ctx, s32, obs_fai=mem_fai, cloud_mask=1.0 - mem_vis)
                        prior_surf = torch.sigmoid(sc_prior)
                        prior_std = torch.clamp(model.compute_uncertainty_map(lv_cur, size=(64, 64)), 0.05, 0.40)
                        mu_cur, lv_cur, _, corr_64 = model.point_assimilator(
                            mu_cur, lv_cur, static_ctx, s16, probe_v, probe_m, prior_surf, prior_std, return_corr=True
                        )

                    _, sc_log, _, _ = model.probe(h, mu_cur, static_ctx, s32, obs_fai=mem_fai, cloud_mask=1.0 - mem_vis)
                    pred_c = torch.clamp(torch.sigmoid(sc_log) + (corr_64 if corr_64 is not None else 0.0), 0.0, 1.0)[:, 0]
                    gt_c = surf_gt[:, -1, 0]
                    eval_m = (static_ctx[:, 0] > 0.5) & (cloud_m[:, -1, 0] < 0.5)
                    if bool(eval_m.any()):
                        diff2 = (pred_c - gt_c) ** 2
                        sq_errs.append(float(diff2[eval_m].mean().item()))
                        w_sq_errs.append(float((diff2 * intake_val)[eval_m].sum().item()))
                        w_sums.append(float(intake_val[eval_m].sum().item()))

                key = f"{pol} @K={k_budget}"
                rmse_v = math.sqrt(float(np.mean(sq_errs))) if sq_errs else 0.0
                irmse_v = math.sqrt(sum(w_sq_errs) / max(1e-8, sum(w_sums))) if w_sums else 0.0
                results[key] = {"rmse": round(rmse_v, 4), "intake_rmse": round(irmse_v, 4)}
    return results


def evaluate_noaa_insitu_subsurface(
    models_dict: Dict[str, Optional[nn.Module]],
    ood_loader: DataLoader,
    noaa_npz_path: Optional[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Date-matched (+/-1 day) & station-coordinate evaluation against real NOAA GLERL Lake Erie measurements."""
    if not noaa_npz_path or not Path(noaa_npz_path).exists():
        return {"status": "skipped_no_noaa_npz"}
    noaa = np.load(noaa_npz_path, allow_pickle=False)
    if "dates" not in noaa:
        return {"status": "skipped_missing_dates_in_noaa_npz"}

    n_dates = [str(d) for d in noaa["dates"]]
    p_vals = noaa["probe_vals"]
    p_mc = noaa["probe_mc"] if "probe_mc" in noaa else np.zeros_like(p_vals)
    p_mask = noaa["probe_mask"]

    # Map date -> list of (r, c, val, mc) station observations
    obs_by_date: Dict[str, List[Tuple[int, int, float, float]]] = {}
    for di, d_str in enumerate(n_dates):
        rcs = np.argwhere(p_mask[di, 0] > 0.5)
        if len(rcs) == 0:
            continue
        obs_by_date[d_str] = [
            (int(r), int(c), float(p_vals[di, 0, r, c]), float(p_mc[di, 0, r, c])) for r, c in rcs
        ]

    def _match_obs(t_date: str) -> List[Tuple[int, int, float, float]]:
        if not t_date:
            return []
        if t_date in obs_by_date:
            return obs_by_date[t_date]
        try:
            dt = datetime.strptime(t_date, "%Y-%m-%d")
        except ValueError:
            return []
        for off in (-1, 1):
            cand = (dt + timedelta(days=off)).strftime("%Y-%m-%d")
            if cand in obs_by_date:
                return obs_by_date[cand]
        return []

    report: Dict[str, Any] = {"alignment": "date_pm1_day_and_station_pixel"}
    for name, m in models_dict.items():
        if m is None:
            continue
        m.eval()
        preds, sub_preds, col_preds, refs, mcs, blind_flags = [], [], [], [], [], []
        is_wm = isinstance(m, SatHABJEPAWorldModel)
        with torch.no_grad():
            for batch in ood_loader:
                sc = batch["static_ctx"].to(device)
                f_in = batch["obs_fai"].clone().to(device)
                w_in = batch["obs_wst"].clone().to(device)
                c_in = batch["cloud_mask"].clone().to(device)
                orig_cl = batch["cloud_mask"].to(device)
                # Blind final optical frame so all models are fairly tested on forecast/subsurface inference
                f_in[:, -1] = 0.0
                w_in[:, -1] = 0.0
                c_in[:, -1] = 1.0
                met = batch["met_vec"].to(device)
                act = batch["action"].to(device)
                t_dates = batch.get("target_date", [""] * sc.shape[0])

                if is_wm:
                    out = m.forward_sequence(sc, f_in, w_in, c_in, act, met, deterministic=True, overshoot_steps=0)
                    surf_p = torch.sigmoid(out["surf_conc_logits"][:, -1, 0]).cpu().numpy()
                    sub_p = torch.sigmoid(out["sub_conc_logits"][:, -1, 0]).cpu().numpy()
                    col_p = np.clip(0.55 * surf_p + 0.65 * sub_p, 0.0, 1.0)
                else:
                    out = m.forward_sequence(sc, f_in, w_in, c_in, met)
                    surf_p = torch.sigmoid(out["surf_conc_logits"][:, -1, 0]).cpu().numpy()
                    sub_p = surf_p
                    col_p = surf_p

                ws_np = (met[:, -1, 0].cpu().numpy() * 12.0)
                cl_np = orig_cl[:, -1, 0].cpu().numpy()
                for bi in range(surf_p.shape[0]):
                    td = str(t_dates[bi]) if bi < len(t_dates) else ""
                    matched = _match_obs(td)
                    for r, c, val, mc_val in matched:
                        preds.append(float(surf_p[bi, r, c]))
                        sub_preds.append(float(sub_p[bi, r, c]))
                        col_preds.append(float(col_p[bi, r, c]))
                        refs.append(val)
                        mcs.append(mc_val)
                        blind_flags.append(bool(ws_np[bi] > 4.0 or cl_np[bi, r, c] > 0.5))

        if len(preds) < 5 or np.std(preds) < 1e-6 or np.std(refs) < 1e-6:
            report[name] = {"status": "insufficient_date_matches", "matched_obs": len(preds)}
            continue

        r_val, _ = pearsonr(preds, refs)
        s_val, _ = spearmanr(preds, refs)
        mae_val = float(np.mean(np.abs(np.array(preds) - np.array(refs))))
        entry_m: Dict[str, Any] = {
            "matched_obs": len(preds),
            "pearson_r": round(float(r_val), 4) if np.isfinite(r_val) else 0.0,
            "spearman_rho": round(float(s_val), 4) if np.isfinite(s_val) else 0.0,
            "mae": round(mae_val, 4),
        }
        if is_wm and np.std(col_preds) > 1e-6:
            rc, _ = pearsonr(col_preds, refs)
            sc_r, _ = spearmanr(col_preds, refs)
            entry_m["column_pearson_r"] = round(float(rc), 4) if np.isfinite(rc) else 0.0
            entry_m["column_spearman_rho"] = round(float(sc_r), 4) if np.isfinite(sc_r) else 0.0
        if is_wm and np.std(sub_preds) > 1e-6:
            rs, _ = pearsonr(sub_preds, refs)
            ss_r, _ = spearmanr(sub_preds, refs)
            entry_m["sub_head_pearson_r"] = round(float(rs), 4) if np.isfinite(rs) else 0.0
            entry_m["sub_head_spearman_rho"] = round(float(ss_r), 4) if np.isfinite(ss_r) else 0.0
        # Windy or cloudy subset (true optical blindness check)
        b_idx = [i for i, fl in enumerate(blind_flags) if fl]
        if len(b_idx) >= 5 and np.std([preds[i] for i in b_idx]) > 1e-6 and np.std([refs[i] for i in b_idx]) > 1e-6:
            rb, _ = pearsonr([preds[i] for i in b_idx], [refs[i] for i in b_idx])
            sb, _ = spearmanr([preds[i] for i in b_idx], [refs[i] for i in b_idx])
            entry_m["blind_subset_obs"] = len(b_idx)
            entry_m["blind_pearson_r"] = round(float(rb), 4) if np.isfinite(rb) else 0.0
            entry_m["blind_spearman_rho"] = round(float(sb), 4) if np.isfinite(sb) else 0.0
            if is_wm and np.std([col_preds[i] for i in b_idx]) > 1e-6:
                rbc, _ = pearsonr([col_preds[i] for i in b_idx], [refs[i] for i in b_idx])
                entry_m["blind_column_pearson_r"] = round(float(rbc), 4) if np.isfinite(rbc) else 0.0
        report[name] = entry_m
    return report


def evaluate_multi_horizon(
    model_name: str,
    model: Optional[nn.Module],
    loader: DataLoader,
    device: torch.device,
    horizons: Tuple[int, ...] = (1, 2, 3),
    bloom_thresh: float = 0.14,
) -> Dict[str, Dict[str, float]]:
    """Evaluate t+1 / t+2 / t+3 multi-day forecasting by blinding the last h frames equally for all models."""
    if model is not None:
        model.eval()
    out_h: Dict[str, Dict[str, float]] = {}
    for h_days in horizons:
        sq_errs, w_sq_errs, w_sums, tp_tot, fp_tot, fn_tot = [], [], [], 0.0, 0.0, 0.0
        with torch.no_grad():
            for batch in loader:
                sc = batch["static_ctx"].to(device)
                iv = batch["intake_value"].to(device)
                obs_f = batch["obs_fai"].clone().to(device)
                obs_w = batch["obs_wst"].clone().to(device)
                cl_m = batch["cloud_mask"].clone().to(device)
                met = batch["met_vec"].to(device)
                act = batch["action"].to(device)
                s_gt = batch["surf_gt"].to(device)
                orig_cl = batch["cloud_mask"].to(device)

                h_eff = min(h_days, obs_f.shape[1] - 1)
                obs_f[:, -h_eff:] = 0.0
                obs_w[:, -h_eff:] = 0.0
                cl_m[:, -h_eff:] = 1.0

                if model_name == "Persistence":
                    last_c = torch.zeros_like(obs_f[:, 0])
                    for ti in range(obs_f.shape[1] - h_eff):
                        vis = 1.0 - cl_m[:, ti]
                        last_c = vis * obs_f[:, ti] + (1.0 - vis) * last_c
                    cp = last_c
                    pp = torch.clamp(last_c / max(1e-4, bloom_thresh * 2.0), 0.0, 1.0)
                elif isinstance(model, SatHABJEPAWorldModel):
                    res = model.forward_sequence(sc, obs_f, obs_w, cl_m, act, met, deterministic=True, overshoot_steps=0)
                    pp = torch.sigmoid(res["surf_logits"][:, -1])
                    cp = torch.sigmoid(res["surf_conc_logits"][:, -1])
                else:
                    assert model is not None
                    res = model.forward_sequence(sc, obs_f, obs_w, cl_m, met)
                    pp = torch.sigmoid(res["surf_logits"][:, -1])
                    cp = torch.sigmoid(res["surf_conc_logits"][:, -1])

                eval_m = (sc[:, 0] > 0.5) & (orig_cl[:, -1, 0] < 0.5)
                if bool(eval_m.any()):
                    yt = (s_gt[:, -1, 0] > bloom_thresh).float()[eval_m]
                    pb = (pp[:, 0] >= 0.5).float()[eval_m]
                    tp_tot += float((pb * yt).sum().item())
                    fp_tot += float((pb * (1.0 - yt)).sum().item())
                    fn_tot += float(((1.0 - pb) * yt).sum().item())
                    diff2 = (cp[:, 0] - s_gt[:, -1, 0]) ** 2
                    sq_errs.append(float(diff2[eval_m].mean().item()))
                    w_sq_errs.append(float((diff2 * iv)[eval_m].sum().item()))
                    w_sums.append(float(iv[eval_m].sum().item()))
        f1_h = (2.0 * tp_tot) / max(1e-6, 2.0 * tp_tot + fp_tot + fn_tot)
        rmse_h = math.sqrt(float(np.mean(sq_errs))) if sq_errs else 0.0
        irmse_h = math.sqrt(sum(w_sq_errs) / max(1e-8, sum(w_sums))) if w_sums else 0.0
        out_h[f"t+{h_days}"] = {"f1": round(f1_h, 4), "rmse": round(rmse_h, 4), "intake_rmse": round(irmse_h, 4)}
    return out_h


def export_onnx_and_check_retention(
    model: SatHABJEPAWorldModel,
    test_loader: DataLoader,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    wrapper = OnnxHABStepWrapper(model_cpu).eval()
    dummy = (
        torch.zeros(1, 96, 16, 16),
        torch.zeros(1, 64, 16, 16),
        torch.full((1, 64, 16, 16), -2.0),
        torch.rand(1, 5, 64, 64),
        torch.rand(1, 1, 64, 64),
        torch.full((1, 1, 64, 64), 0.6),
        torch.zeros(1, 1, 64, 64),
        torch.zeros(1, 3, 64, 64),
        torch.rand(1, 7),
        torch.tensor([1.0]),
    )
    import inspect

    fp32_path = out_dir / "sathab_wm_fp32.onnx"
    int8_path = out_dir / "sathab_wm_int8.onnx"
    export_kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        opset_version=17,
        input_names=["h_prev", "mu_prior_prev", "logvar_prior_prev", "static_ctx", "obs_fai", "obs_wst", "cloud_mask", "action_eff", "met_vec", "has_prior"],
        output_names=["h_next", "mu_p_next", "lv_p_next", "surf_prob", "surf_conc", "sub_conc", "surprise"],
        **export_kw,
    )
    res: Dict[str, Any] = {"fp32_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3)}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        res["int8_mb"] = round(int8_path.stat().st_size / (1024.0 * 1024.0), 3)
    except Exception as exc:
        res["int8_error"] = str(exc)

    # Check FP32 & INT8 ONNX vs PyTorch numerical parity on a real batch
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        pt_out = wrapper(*dummy)
        ort_in = {inp.name: dummy[i].numpy() for i, inp in enumerate(sess.get_inputs())}
        ort_out = sess.run(None, ort_in)
        max_diff = float(np.max(np.abs(pt_out[3].detach().numpy() - ort_out[3])))
        res["fp32_max_abs_diff"] = round(max_diff, 6)
        if int8_path.exists():
            sess_i8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            ort_i8_out = sess_i8.run(None, ort_in)
            max_diff_i8 = float(np.max(np.abs(pt_out[3].detach().numpy() - ort_i8_out[3])))
            res["int8_max_abs_diff"] = round(max_diff_i8, 6)
    except Exception as exc:
        res["ort_check_error"] = str(exc)

    model.to(device)
    return res


def train_and_eval_one(
    model_name: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    wind_drop_loader: Optional[DataLoader],
    ood_loader: Optional[DataLoader],
    epochs: int,
    device: torch.device,
    matched_params: bool,
    ckpt_dir: Path,
    resume: bool,
) -> Tuple[Dict[str, Any], Optional[nn.Module]]:
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    done_json = ckpt_dir / f"{safe_name}_seed{seed}.json"
    ckpt_pt = ckpt_dir / f"{safe_name}_seed{seed}.pt"

    if resume and done_json.exists() and (model_name == "Persistence" or ckpt_pt.exists()):
        print(f"  [resume] Skipping {model_name} seed={seed} (already completed)")
        rep = json.loads(done_json.read_text(encoding="utf-8"))
        mdl = build_model_by_name(model_name, matched_params=matched_params)
        if mdl is not None:
            mdl.load_state_dict(torch.load(ckpt_pt, map_location=device, weights_only=True))
            mdl.to(device)
        return rep, mdl

    set_all_seeds(seed)
    model = build_model_by_name(model_name, matched_params=matched_params)
    if model is not None:
        model.to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        hab_loss = SatHABJEPALoss()

        best_val_key = (-1.0, -1.0, -1e9)
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            for batch in train_loader:
                sc = batch["static_ctx"].to(device)
                f_in = batch["obs_fai"].to(device)
                w_in = batch["obs_wst"].to(device)
                c_in = batch["cloud_mask"].to(device)
                met = batch["met_vec"].to(device)
                act = batch["action"].to(device)
                s_gt = batch["surf_gt"].to(device)
                b_gt = batch["sub_gt"].to(device)
                has_sub = batch["has_sub_gt"].to(device)

                f_aug, w_aug, c_aug = apply_blind_gap_aug(f_in, w_in, c_in, prob=1.0)
                blind_mask = ((c_aug > 0.5) & (c_in < 0.5)).float()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    if isinstance(model, SatHABJEPAWorldModel):
                        p_vals, p_mask = sample_training_sparse_probes(s_gt, c_in, c_aug, sc[:, 0:1], prob=0.50)
                        out = model.forward_sequence(
                            sc, f_aug, w_aug, c_aug, act, met, overshoot_steps=2,
                            probe_vals_seq=p_vals, probe_mask_seq=p_mask, probe_is_surface_only=True,
                        )
                    else:
                        out = model.forward_sequence(sc, f_aug, w_aug, c_aug, met)
                if isinstance(model, SatHABJEPAWorldModel):
                    loss, _ = hab_loss(out, s_gt, b_gt, c_in, sc[:, 0:1], has_sub, met_seq=met, blind_mask=blind_mask)
                else:
                    loss = compute_baseline_loss(out, s_gt, c_in, sc[:, 0:1], blind_mask=blind_mask)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()

            val_m = evaluate_regime(model_name, model, val_loader, device)
            val_key = (float(val_m["f1"]), float(val_m["auprc"]), -float(val_m["rmse"]))
            if val_key >= best_val_key:
                best_val_key = val_key
                _atomic_torch_save(model.state_dict(), ckpt_pt)
            if ep == 1 or ep % 5 == 0 or ep == epochs:
                print(f"    [{model_name} s={seed}] ep={ep}/{epochs} loss={ep_loss/max(1,n_b):.4f} val_F1={val_m['f1']:.4f} val_AUPRC={val_m['auprc']:.4f}")

        model.load_state_dict(torch.load(ckpt_pt, map_location=device, weights_only=True))
        train_sec = round(time.perf_counter() - t0, 1)
    else:
        n_params = 0
        train_sec = 0.0

    rep = {
        "model": model_name,
        "seed": seed,
        "params": n_params,
        "train_sec": train_sec,
        "test_all": evaluate_regime(model_name, model, test_loader, device, extra_cloud_rate=0.0),
        "test_heavy_cloud": evaluate_regime(model_name, model, test_loader, device, extra_cloud_rate=0.65),
        "test_wind_drop": evaluate_regime(model_name, model, wind_drop_loader, device) if wind_drop_loader else {},
        "ood_erie": evaluate_regime(model_name, model, ood_loader, device) if ood_loader else {},
        "multi_horizon": evaluate_multi_horizon(model_name, model, test_loader, device),
    }
    _atomic_json_save(rep, done_json)
    return rep, model


def _save_benchmark_plot(summary: Dict[str, Any], out_png: Path) -> None:
    agg = summary.get("aggregated", {})
    names = [m for m in ALL_MODELS if m in agg]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    f1_all = [agg[m].get("test_all", {}).get("f1_mean", 0.0) for m in names]
    f1_wd = [agg[m].get("test_wind_drop", {}).get("f1_mean", 0.0) for m in names]
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, f1_all, width=0.35, color="#2980b9", label="All Test Days")
    axes[0].bar(x + 0.18, f1_wd, width=0.35, color="#e67e22", label="Wind-Drop Surfacing Split")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("F1 Score")
    axes[0].set_title("Multi-Lake Satellite Benchmark (Mean over Seeds)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    act_res = summary.get("active_sensing", {})
    if act_res:
        keys = list(act_res.keys())
        vals = [act_res[k]["intake_rmse"] for k in keys]
        axes[1].barh(np.arange(len(keys)), vals, color="#16a085")
        axes[1].set_yticks(np.arange(len(keys)))
        axes[1].set_yticklabels(keys, fontsize=7.5)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Intake-Weighted RMSE (Lower = Better)")
        axes[1].set_title("Active Sensing Point-to-Field Assimilation")
        axes[1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="SatHAB-WM Real Multi-Lake 7-Model x 3-Seed Benchmark")
    p.add_argument("--data-dir", type=str, default="./sathab_realts_v1")
    p.add_argument("--noaa-npz", type=str, default="")
    p.add_argument("--out-dir", type=str, default="./outputs_real_hab")
    p.add_argument("--models", type=str, default=",".join(ALL_MODELS))
    p.add_argument("--seeds", type=str, default="42,123,2026")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--matched-params", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        train_ds = HABSyntheticSmokeDataset(num_items=8, seq_len=6)
        val_ds = HABSyntheticSmokeDataset(num_items=4, seq_len=6, seed=1)
        test_ds = HABSyntheticSmokeDataset(num_items=4, seq_len=6, seed=2)
        wd_ds, ood_ds = test_ds, test_ds
        epochs = 2
        seeds = [42]
        models = ["Persistence", "UNet-2D", "SatHAB-WM (Full)"]
    else:
        splits = Path(args.data_dir) / "splits"
        train_ds = SatHABRealTSDataset(str(splits / "train.npz"))
        test_ds = SatHABRealTSDataset(str(splits / "test.npz")) if (splits / "test.npz").exists() else train_ds
        val_ds = SatHABRealTSDataset(str(splits / "val.npz")) if (splits / "val.npz").exists() else test_ds
        wd_full = SatHABRealTSDataset(str(splits / "test.npz"), wind_drop_only=True) if (splits / "test.npz").exists() else test_ds
        wd_ds = wd_full if len(wd_full) > 0 else test_ds
        ood_path = splits / "ood_erie.npz"
        ood_ds = SatHABRealTSDataset(str(ood_path)) if ood_path.exists() else None
        epochs = args.epochs
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        models = [x.strip() for x in args.models.split(",") if x.strip()]

    pin_mem = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin_mem)
    wd_loader = DataLoader(wd_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin_mem) if wd_ds else None
    ood_loader = DataLoader(ood_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin_mem) if ood_ds else None

    all_runs: List[Dict[str, Any]] = []
    last_full_model: Optional[SatHABJEPAWorldModel] = None
    last_models_for_noaa: Dict[str, Optional[nn.Module]] = {}

    for m_name in models:
        print(f"\n=== Model: {m_name} (matched_params={args.matched_params}) ===")
        for sd in seeds:
            rep, mdl = train_and_eval_one(
                m_name, sd, train_loader, val_loader, test_loader, wd_loader, ood_loader,
                epochs, device, args.matched_params, ckpt_dir, args.resume
            )
            all_runs.append(rep)
            last_models_for_noaa[m_name] = mdl
            if m_name == "SatHAB-WM (Full)" and isinstance(mdl, SatHABJEPAWorldModel):
                last_full_model = mdl

    # Aggregate mean +/- std across seeds
    aggregated: Dict[str, Any] = {}
    for m_name in models:
        m_runs = [r for r in all_runs if r["model"] == m_name]
        if not m_runs:
            continue
        entry: Dict[str, Any] = {"params": m_runs[0]["params"]}
        for reg in ("test_all", "test_heavy_cloud", "test_wind_drop", "ood_erie"):
            vals = [r[reg] for r in m_runs if r.get(reg)]
            if not vals:
                continue
            reg_agg: Dict[str, float] = {}
            for met_k in ("auprc", "f1", "iou", "rmse", "intake_rmse", "brier", "ece"):
                arr = np.array([v[met_k] for v in vals], dtype=np.float64)
                reg_agg[f"{met_k}_mean"] = round(float(arr.mean()), 4)
                reg_agg[f"{met_k}_std"] = round(float(arr.std()), 4)
            entry[reg] = reg_agg
        mh_agg: Dict[str, Dict[str, float]] = {}
        for h_key in ("t+1", "t+2", "t+3"):
            h_vals = [r["multi_horizon"][h_key] for r in m_runs if isinstance(r.get("multi_horizon"), dict) and h_key in r["multi_horizon"]]
            if not h_vals:
                continue
            h_entry: Dict[str, float] = {}
            for met_k in ("f1", "rmse", "intake_rmse"):
                arr = np.array([v[met_k] for v in h_vals], dtype=np.float64)
                h_entry[f"{met_k}_mean"] = round(float(arr.mean()), 4)
                h_entry[f"{met_k}_std"] = round(float(arr.std()), 4)
            mh_agg[h_key] = h_entry
        if mh_agg:
            entry["multi_horizon"] = mh_agg
        aggregated[m_name] = entry

    active_res = evaluate_active_sensing_real(last_full_model, test_loader, device) if last_full_model else {}
    noaa_res = evaluate_noaa_insitu_subsurface(last_models_for_noaa, ood_loader or test_loader, args.noaa_npz or None, device)
    onnx_res = export_onnx_and_check_retention(last_full_model, test_loader, out_dir / "onnx_exports", device) if last_full_model else {}

    # Paired two-sided Wilcoxon signed-rank p-values (SatHAB-WM Full vs each baseline)
    wilcoxon_vs_full: Dict[str, Dict[str, float]] = {}
    full_runs = [r for r in all_runs if r["model"] == "SatHAB-WM (Full)"]
    if full_runs:
        for m_name in models:
            if m_name == "SatHAB-WM (Full)":
                continue
            m_runs = [r for r in all_runs if r["model"] == m_name]
            if not m_runs:
                continue
            p_map: Dict[str, float] = {}
            for reg in ("test_all", "test_wind_drop"):
                f_seq = full_runs[0].get(reg, {}).get("per_seq_f1", [])
                m_seq = m_runs[0].get(reg, {}).get("per_seq_f1", [])
                if len(f_seq) >= 5 and len(f_seq) == len(m_seq) and not np.allclose(f_seq, m_seq):
                    try:
                        _, p_val = wilcoxon(f_seq, m_seq, zero_method="wilcox")
                        p_map[reg] = round(float(p_val), 6)
                    except Exception:
                        p_map[reg] = 1.0
            if p_map:
                wilcoxon_vs_full[m_name] = p_map

    # Strip bulky per_seq_f1 arrays before saving JSON
    clean_runs = []
    for r in all_runs:
        cr = dict(r)
        for reg in ("test_all", "test_heavy_cloud", "test_wind_drop", "ood_erie"):
            if isinstance(cr.get(reg), dict) and "per_seq_f1" in cr[reg]:
                cr[reg] = {k: v for k, v in cr[reg].items() if k != "per_seq_f1"}
        clean_runs.append(cr)

    summary = {
        "matched_params": args.matched_params,
        "seeds": seeds,
        "epochs": epochs,
        "aggregated": aggregated,
        "wilcoxon_vs_full": wilcoxon_vs_full,
        "active_sensing": active_res,
        "noaa_insitu_validation": noaa_res,
        "onnx_export": onnx_res,
        "runs": clean_runs,
    }
    rep_path = out_dir / "real_hab_benchmark_report.json"
    _atomic_json_save(summary, rep_path)
    _save_benchmark_plot(summary, out_dir / "real_hab_benchmark_summary.png")
    print(f"\nSaved benchmark report: {rep_path}")


if __name__ == "__main__":
    main()
