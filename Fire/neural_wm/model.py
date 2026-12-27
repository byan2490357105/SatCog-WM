"""Lightweight PyTorch JEPA/RSSM World Model for Satellite Wildfire Intervention (<10M params)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleAssimilationEncoder(nn.Module):
    """Assimilates 64x64 static context + 8x8 smoke-occluded GOES obs into 16x16 latent state."""

    def __init__(self, static_ch: int = 5, latent_ch: int = 64, hidden_ch: int = 96) -> None:
        super().__init__()
        # Multi-scale 64x64 -> 32x32 -> 16x16 static geophysical context encoder.
        self.static_32 = ConvBlock(static_ch, 32, stride=2)
        self.static_16 = ConvBlock(32, 64, stride=2)
        # Encode coarse 8x8 GOES thermal obs upsampled to 16x16.
        self.goes_enc = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 48),
        )
        # Occlusion-gated FiLM modulation suppresses smoke-blinded observation updates.
        self.film_net = nn.Conv2d(1, 96, kernel_size=3, padding=1)
        self.post_net = nn.Sequential(
            ConvBlock(hidden_ch + 64 + 48, 128),
            ConvBlock(128, 128),
        )
        self.stats = nn.Conv2d(128, latent_ch * 2, kernel_size=1)

    def encode_static(self, static_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s32 = self.static_32(static_ctx)
        s16 = self.static_16(s32)
        return s32, s16

    def forward(
        self,
        h_prev: torch.Tensor,
        static_ctx: torch.Tensor,
        goes_obs: torch.Tensor,
        smoke_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s32, s16 = self.encode_static(static_ctx)  # (B, 32, 32, 32), (B, 64, 16, 16)
        goes_up = F.interpolate(goes_obs, size=h_prev.shape[-2:], mode="bilinear", align_corners=False)
        smoke_up = F.interpolate(smoke_mask, size=h_prev.shape[-2:], mode="nearest")

        g_feat = self.goes_enc(goes_up)
        obs_vis = 1.0 - smoke_up
        gamma_beta = self.film_net(obs_vis)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        g_mod = (g_feat * (1.0 + torch.tanh(gamma)) + beta) * (0.15 + 0.85 * obs_vis)

        fused = self.post_net(torch.cat([h_prev, s16, g_mod], dim=1))
        mu, logvar = torch.chunk(self.stats(fused), 2, dim=1)
        logvar = torch.clamp(logvar, min=-6.0, max=-1.0)
        return mu, logvar, s16, s32


class SpottingAwareCounterfactualTransition(nn.Module):
    """Action-conditioned ConvGRU with Surface-Barrier Gating + Wind-Driven Spotting Bypass."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, action_ch: int = 2) -> None:
        super().__init__()
        self.hidden_ch = hidden_ch
        self.action_down = nn.Sequential(
            ConvBlock(action_ch, 16, stride=2),
            ConvBlock(16, 16, stride=2),
        )
        self.wind_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
        )
        # Pathway 1: Local surface spread gated by firebreak mask.
        self.surface_conv = ConvBlock(latent_ch + 64 + 16, hidden_ch)
        # Pathway 2: Multi-dilation wind-driven spotting jump-over pathway.
        self.spot_conv = nn.Sequential(
            ConvBlock(latent_ch + 32, 48, dilation=2),
            ConvBlock(48, hidden_ch, dilation=3),
        )
        # ConvLSTM additive long-term cell-state highway (split 96ch -> 48ch h_fast + 48ch c_mem).
        self.mem_ch = hidden_ch // 2
        self.lstm_gates = nn.Conv2d(self.mem_ch + hidden_ch, 4 * self.mem_ch, kernel_size=3, padding=1)
        self.prior_stats = nn.Conv2d(hidden_ch, latent_ch * 2, kernel_size=1)

    def forward(
        self,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        static_feat: torch.Tensor,
        action_eff: torch.Tensor,
        wind_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, hh, ww = h_prev.shape
        a_feat = self.action_down(action_eff)  # (B, 16, 16, 16)
        barrier_gate = F.avg_pool2d(action_eff[:, :1], kernel_size=4, stride=4)  # (B, 1, 16, 16)

        surf_in = torch.cat([z_prev, static_feat, a_feat], dim=1)
        surf_drive = self.surface_conv(surf_in) * (1.0 - 0.85 * barrier_gate)

        w_emb = self.wind_mlp(wind_vec).view(b, 32, 1, 1).expand(-1, -1, hh, ww)
        spot_drive = self.spot_conv(torch.cat([z_prev, w_emb], dim=1))
        drive = surf_drive + 0.5 * spot_drive

        h_fast, c_mem = torch.chunk(h_prev, 2, dim=1)
        i_g, f_g, o_g, g_g = torch.chunk(self.lstm_gates(torch.cat([h_fast, drive], dim=1)), 4, dim=1)
        c_next = torch.sigmoid(f_g + 1.0) * c_mem + torch.sigmoid(i_g) * torch.tanh(g_g)
        h_fast_next = torch.sigmoid(o_g) * torch.tanh(c_next)
        h_next = torch.cat([h_fast_next, c_next], dim=1)

        mu_prior, logvar_prior = torch.chunk(self.prior_stats(h_next), 2, dim=1)
        logvar_prior = torch.clamp(logvar_prior, min=-6.0, max=-1.0)
        return h_next, mu_prior, logvar_prior


class PhysicalProbeHead(nn.Module):
    """Decodes 16x16 latent state + 32x32/64x64 static skips to 64x64 active/burned probs & 8x8 GOES."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, static_ch: int = 5) -> None:
        super().__init__()
        self.up32 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(latent_ch + hidden_ch, 64),
        )
        self.fuse32 = ConvBlock(64 + 32, 64)
        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
        )
        self.static_skip = ConvBlock(static_ch, 16)
        self.refine = ConvBlock(32 + 16, 32)
        self.fire_head = nn.Conv2d(32, 2, kernel_size=1)  # [active_fire_logit, burned_logit]
        self.goes_head = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            ConvBlock(latent_ch, 32),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        static_ctx: Optional[torch.Tensor] = None,
        s32: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.up32(torch.cat([h, z], dim=1))
        if s32 is not None:
            feat = self.fuse32(torch.cat([feat, s32], dim=1))
        feat = self.up64(feat)
        if static_ctx is not None:
            feat = self.refine(torch.cat([feat, self.static_skip(static_ctx)], dim=1))
        logits = self.fire_head(feat)
        active_logit = logits[:, 0:1]
        burned_logit = logits[:, 1:2]
        goes_pred = torch.sigmoid(self.goes_head(z))
        return active_logit, burned_logit, goes_pred


class SatFireJEPAWorldModel(nn.Module):
    """Complete <10M-param Satellite Wildfire JEPA/RSSM World Model for Edge Deployment."""

    def __init__(self, static_ch: int = 5, latent_ch: int = 64, hidden_ch: int = 96) -> None:
        super().__init__()
        self.latent_ch = latent_ch
        self.hidden_ch = hidden_ch
        self.encoder = MultiScaleAssimilationEncoder(static_ch, latent_ch, hidden_ch)
        self.transition = SpottingAwareCounterfactualTransition(latent_ch, hidden_ch, action_ch=2)
        self.kalman_gate = nn.Conv2d(1 + hidden_ch, latent_ch, kernel_size=3, padding=1)
        self.probe = PhysicalProbeHead(latent_ch, hidden_ch, static_ch)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    @staticmethod
    def compute_surprise(
        mu_post: torch.Tensor,
        logvar_post: torch.Tensor,
        mu_prior: torch.Tensor,
        logvar_prior: torch.Tensor,
    ) -> torch.Tensor:
        """Analytical KL divergence D_KL(q_post || p_prior) averaged per sample as surprise S_t."""
        var_post = torch.exp(logvar_post)
        var_prior = torch.exp(logvar_prior)
        kl = 0.5 * (
            (logvar_prior - logvar_post)
            + (var_post + (mu_post - mu_prior) ** 2) / (var_prior + 1e-6)
            - 1.0
        )
        return kl.mean(dim=(1, 2, 3))

    def init_hidden(self, batch_size: int, device: torch.device, spatial_size: int = 16) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_ch, spatial_size, spatial_size, device=device)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,     # (B, 5, 64, 64)
        goes_seq: torch.Tensor,       # (B, T, 1, 8, 8)
        smoke_seq: torch.Tensor,      # (B, T, 1, 8, 8)
        action_seq: torch.Tensor,     # (B, T, 2, 64, 64)
        wind_seq: torch.Tensor,       # (B, T, 3)
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        b, t_len = goes_seq.shape[:2]
        h = self.init_hidden(b, static_ctx.device, spatial_size=static_ctx.shape[-1] // 4)

        mu_posts, logvar_posts = [], []
        mu_priors, logvar_priors = [], []
        z_posts, active_logits, burned_logits, goes_preds, surprises = [], [], [], [], []

        for t in range(t_len):
            mu_post, logvar_post, s16, s32 = self.encoder(h, static_ctx, goes_seq[:, t], smoke_seq[:, t])
            z_post = self.reparameterize(mu_post, logvar_post, deterministic=deterministic)

            if t == 0:
                z_t = z_post
            else:
                z_prior = self.reparameterize(prev_mu_prior, prev_lv_prior, deterministic=True)
                obs_vis = 1.0 - F.interpolate(smoke_seq[:, t], size=mu_post.shape[-2:], mode="nearest")
                k_gain = torch.sigmoid(self.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
                z_t = k_gain * z_post + (1.0 - k_gain) * z_prior

            h_next, mu_prior, logvar_prior = self.transition(
                h, z_t, s16, action_seq[:, t], wind_seq[:, t]
            )
            act_l, burn_l, g_pred = self.probe(h_next, z_t, static_ctx, s32)

            if t == 0:
                mu_p0 = torch.zeros_like(mu_post)
                lv_p0 = torch.zeros_like(logvar_post)
                surp = self.compute_surprise(mu_post, logvar_post, mu_p0, lv_p0)
                mu_priors.append(mu_p0)
                logvar_priors.append(lv_p0)
            else:
                surp = self.compute_surprise(mu_post, logvar_post, prev_mu_prior, prev_lv_prior)
                mu_priors.append(prev_mu_prior)
                logvar_priors.append(prev_lv_prior)

            prev_mu_prior, prev_lv_prior = mu_prior, logvar_prior
            h = h_next

            mu_posts.append(mu_post)
            logvar_posts.append(logvar_post)
            z_posts.append(z_t)
            active_logits.append(act_l)
            burned_logits.append(burn_l)
            goes_preds.append(g_pred)
            surprises.append(surp)

        return {
            "mu_post": torch.stack(mu_posts, dim=1),
            "logvar_post": torch.stack(logvar_posts, dim=1),
            "mu_prior": torch.stack(mu_priors, dim=1),
            "logvar_prior": torch.stack(logvar_priors, dim=1),
            "z_post": torch.stack(z_posts, dim=1),
            "active_logits": torch.stack(active_logits, dim=1),
            "burned_logits": torch.stack(burned_logits, dim=1),
            "goes_preds": torch.stack(goes_preds, dim=1),
            "surprises": torch.stack(surprises, dim=1),
        }

    @torch.no_grad()
    def imagine_rollout(
        self,
        h_init: torch.Tensor,
        z_init: torch.Tensor,
        static_ctx: torch.Tensor,
        action_seq: torch.Tensor,
        wind_seq: torch.Tensor,
        deterministic: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Pure latent imagination rollout for fast on-board CEM/MPC firebreak planning."""
        s32, s16 = self.encoder.encode_static(static_ctx)
        h, z = h_init, z_init
        burned_probs = []
        for t in range(action_seq.shape[1]):
            h, mu_p, lv_p = self.transition(h, z, s16, action_seq[:, t], wind_seq[:, t])
            z = self.reparameterize(mu_p, lv_p, deterministic=deterministic)
            _, burn_l, _ = self.probe(h, z, static_ctx, s32)
            burned_probs.append(torch.sigmoid(burn_l))
        return {"burned_probs": torch.stack(burned_probs, dim=1)}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SatFireJEPALoss(nn.Module):
    """Combined KL + Physical Probe (BCE+Dice) + GOES Consistency + Counterfactual Sensitivity Loss."""

    def __init__(self, kl_weight: float = 0.01, free_bits: float = 0.1) -> None:
        super().__init__()
        self.kl_weight = kl_weight
        self.free_bits = free_bits

    @staticmethod
    def _dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(-2, -1)) + 1e-5
        den = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1e-5
        return (1.0 - num / den).mean()

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        active_gt: torch.Tensor,
        burned_gt: torch.Tensor,
        goes_obs: torch.Tensor,
        smoke_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        bce_act = F.binary_cross_entropy_with_logits(out["active_logits"], active_gt)
        dice_act = self._dice_loss(out["active_logits"], active_gt)
        bce_burn = F.binary_cross_entropy_with_logits(out["burned_logits"], burned_gt)
        dice_burn = self._dice_loss(out["burned_logits"], burned_gt)

        if smoke_mask is not None:
            valid = 1.0 - smoke_mask
            goes_mse = (((out["goes_preds"] - goes_obs) ** 2) * valid).sum() / (valid.sum() + 1e-6)
        else:
            goes_mse = F.mse_loss(out["goes_preds"], goes_obs)

        var_post = torch.exp(out["logvar_post"])
        var_prior = torch.exp(out["logvar_prior"])
        kl_elem = 0.5 * (
            (out["logvar_prior"] - out["logvar_post"])
            + (var_post + (out["mu_post"] - out["mu_prior"]) ** 2) / (var_prior + 1e-6)
            - 1.0
        )
        kl_loss = torch.clamp(kl_elem.mean(dim=(2, 3, 4)), min=self.free_bits).mean()

        total = (bce_act + 0.5 * dice_act) + 1.5 * (bce_burn + 0.5 * dice_burn) + 0.2 * goes_mse + self.kl_weight * kl_loss
        logs = {
            "loss_total": float(total.item()),
            "loss_burn": float((bce_burn + 0.5 * dice_burn).item()),
            "loss_goes": float(goes_mse.item()),
            "loss_kl": float(kl_loss.item()),
        }
        return total, logs


class OnnxStepWrapper(nn.Module):
    """Stateless single-step ONNX export wrapper for Jetson Orin NX / TensorRT / ORT."""

    def __init__(self, wm: SatFireJEPAWorldModel) -> None:
        super().__init__()
        self.wm = wm

    def forward(
        self,
        h_prev: torch.Tensor,
        mu_prior_prev: torch.Tensor,
        logvar_prior_prev: torch.Tensor,
        static_ctx: torch.Tensor,
        goes_obs: torch.Tensor,
        smoke_mask: torch.Tensor,
        action_eff: torch.Tensor,
        wind_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_post, logvar_post, s16, s32 = self.wm.encoder(h_prev, static_ctx, goes_obs, smoke_mask)
        obs_vis = 1.0 - F.interpolate(smoke_mask, size=mu_post.shape[-2:], mode="nearest")
        k_gain = torch.sigmoid(self.wm.kalman_gate(torch.cat([obs_vis, h_prev], dim=1))) * obs_vis
        z_t = k_gain * mu_post + (1.0 - k_gain) * mu_prior_prev
        h_next, mu_prior_next, logvar_prior_next = self.wm.transition(
            h_prev, z_t, s16, action_eff, wind_vec
        )
        act_l, burn_l, goes_pred = self.wm.probe(h_next, z_t, static_ctx, s32)
        surprise = self.wm.compute_surprise(mu_post, logvar_post, mu_prior_prev, logvar_prior_prev)
        return (
            h_next,
            mu_prior_next,
            logvar_prior_next,
            torch.sigmoid(act_l),
            torch.sigmoid(burn_l),
            goes_pred,
            surprise,
        )
