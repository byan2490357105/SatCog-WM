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
        groups = next(g for g in range(min(8, out_ch), 0, -1) if out_ch % g == 0)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False),
            nn.GroupNorm(num_groups=groups, num_channels=out_ch),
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
        g_mod = (g_feat * (1.0 + torch.tanh(gamma)) + beta) * obs_vis

        fused = self.post_net(torch.cat([h_prev, s16, g_mod], dim=1))
        mu, logvar = torch.chunk(self.stats(fused), 2, dim=1)
        logvar = torch.clamp(logvar, min=-6.0, max=-1.0)
        return mu, logvar, s16, s32

    def encode_obs(
        self,
        h_prev: torch.Tensor,
        s16: torch.Tensor,
        goes_obs: torch.Tensor,
        smoke_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode observation using precomputed 16x16 static features."""
        goes_up = F.interpolate(goes_obs, size=h_prev.shape[-2:], mode="bilinear", align_corners=False)
        smoke_up = F.interpolate(smoke_mask, size=h_prev.shape[-2:], mode="nearest")

        g_feat = self.goes_enc(goes_up)
        obs_vis = 1.0 - smoke_up
        gamma_beta = self.film_net(obs_vis)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        g_mod = (g_feat * (1.0 + torch.tanh(gamma)) + beta) * obs_vis

        fused = self.post_net(torch.cat([h_prev, s16, g_mod], dim=1))
        mu, logvar = torch.chunk(self.stats(fused), 2, dim=1)
        logvar = torch.clamp(logvar, min=-6.0, max=-1.0)
        return mu, logvar


class SpottingAwareCounterfactualTransition(nn.Module):
    """Action-conditioned ConvGRU with Surface-Barrier Gating + Wind-Driven Spotting Bypass."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, action_ch: int = 2, wind_dim: int = 7) -> None:
        super().__init__()
        self.hidden_ch = hidden_ch
        self.wind_dim = wind_dim
        self.action_down = nn.Sequential(
            ConvBlock(action_ch, 16, stride=2),
            ConvBlock(16, 16, stride=2),
        )
        self.wind_mlp = nn.Sequential(
            nn.Linear(wind_dim, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
        )
        # Pathway 1: Differentiable Physics-Informed Advection Warp + Surface-Barrier Gating.
        self.wind_adv_mat = nn.Linear(2, 2, bias=False)
        nn.init.eye_(self.wind_adv_mat.weight)
        self.wind_adv_mat.weight.data.mul_(0.12)
        self.vel_head = nn.Sequential(ConvBlock(64 + 32, 32), nn.Conv2d(32, 2, kernel_size=1))
        xs = torch.linspace(-1.0, 1.0, 16)
        ys = torch.linspace(-1.0, 1.0, 16)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("_grid_16", torch.stack([gx, gy], dim=-1).unsqueeze(0), persistent=False)
        self.barrier_gate_conv = nn.Conv2d(3, 1, kernel_size=1)
        self.surface_conv = ConvBlock(latent_ch + 64 + 16, hidden_ch)
        # Pathway 2: Multi-dilation wind-driven spotting jump-over pathway (conditioned on fuel & barrier width).
        self.spot_conv = nn.Sequential(
            ConvBlock(latent_ch + 32 + 64 + 16, 48, dilation=2),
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
        a_max = F.max_pool2d(action_eff[:, :1], kernel_size=4, stride=4)  # (B, 1, 16, 16)
        a_avg = F.avg_pool2d(action_eff[:, :1], kernel_size=4, stride=4)
        w_max = F.max_pool2d(action_eff[:, 1:2], kernel_size=4, stride=4)
        barrier_gate = torch.sigmoid(self.barrier_gate_conv(torch.cat([a_max, a_avg, w_max], dim=1))) * a_max

        if wind_vec.shape[-1] < self.wind_dim:
            pad_vals = torch.tensor([0.65, 0.25, 0.0, 0.70], device=wind_vec.device, dtype=wind_vec.dtype)
            need = self.wind_dim - wind_vec.shape[-1]
            pad_t = pad_vals[:need].view(1, need).expand(b, need)
            wind_in = torch.cat([wind_vec, pad_t], dim=-1)
        elif wind_vec.shape[-1] > self.wind_dim:
            wind_in = wind_vec[:, : self.wind_dim]
        else:
            wind_in = wind_vec

        w_emb = self.wind_mlp(wind_in).view(b, 32, 1, 1).expand(-1, -1, hh, ww)
        v_phys = self.wind_adv_mat(wind_in[:, 0:1] * torch.stack([wind_in[:, 2], wind_in[:, 1]], dim=-1))
        v_phys_map = v_phys.view(b, 2, 1, 1)
        vel = 0.25 * torch.tanh(v_phys_map + self.vel_head(torch.cat([static_feat, w_emb], dim=1))) * (1.0 - barrier_gate)
        if hh == 16 and ww == 16:
            base_grid = self._grid_16.to(dtype=z_prev.dtype)
        else:
            xs = torch.linspace(-1.0, 1.0, ww, device=z_prev.device, dtype=z_prev.dtype)
            ys = torch.linspace(-1.0, 1.0, hh, device=z_prev.device, dtype=z_prev.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        sample_grid = base_grid - vel.permute(0, 2, 3, 1)
        z_adv = F.grid_sample(z_prev, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
        z_eff = 0.5 * z_prev + 0.5 * z_adv

        surf_in = torch.cat([z_eff, static_feat, a_feat], dim=1)
        surf_drive = self.surface_conv(surf_in) * (1.0 - barrier_gate)
        spot_drive = self.spot_conv(torch.cat([z_prev, w_emb, static_feat, a_feat], dim=1))
        drive = surf_drive + 0.5 * spot_drive

        h_fast, c_mem = torch.chunk(h_prev, 2, dim=1)
        c_adv = F.grid_sample(c_mem, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
        c_eff = 0.5 * c_mem + 0.5 * c_adv
        i_g, f_g, o_g, g_g = torch.chunk(self.lstm_gates(torch.cat([h_fast, drive], dim=1)), 4, dim=1)
        c_next = torch.sigmoid(f_g + 1.0) * c_eff + torch.sigmoid(i_g) * torch.tanh(g_g)
        h_fast_next = torch.sigmoid(o_g) * torch.tanh(c_next)
        h_next = torch.cat([h_fast_next, c_next], dim=1)

        mu_prior, logvar_prior = torch.chunk(self.prior_stats(h_next), 2, dim=1)
        logvar_prior = torch.clamp(logvar_prior, min=-6.0, max=-1.0)
        return h_next, mu_prior, logvar_prior


class PhysicalProbeHead(nn.Module):
    """Decodes 16x16 latent state + 32x32 gated dynamic memory + static skips to 64x64 probs."""

    def __init__(self, latent_ch: int = 64, hidden_ch: int = 96, static_ch: int = 5, h32_ch: int = 24) -> None:
        super().__init__()
        self.h32_ch = h32_ch
        self.up32 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(latent_ch + hidden_ch, 64),
        )
        self.obs_mem_32 = ConvBlock(3, 16)
        self.h32_in = ConvBlock(64 + 32 + 16, h32_ch, kernel_size=1)
        self.h32_gates = nn.Conv2d(h32_ch * 2, h32_ch * 2, kernel_size=3, padding=1)
        self.fuse32 = nn.Sequential(ConvBlock(64 + 32 + 16 + h32_ch, 64), ConvBlock(64, 64))
        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
        )
        self.static_skip = ConvBlock(static_ch, 16)
        self.obs_mem_64 = ConvBlock(3, 12)
        self.refine = nn.Sequential(ConvBlock(32 + 16 + 12, 32), ConvBlock(32, 32))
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
        goes_obs: Optional[torch.Tensor] = None,
        smoke_mask: Optional[torch.Tensor] = None,
        prev_burn_prob: Optional[torch.Tensor] = None,
        h32_prev: Optional[torch.Tensor] = None,
        has_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = h.shape[0]
        h_full = static_ctx.shape[-2] if static_ctx is not None else h.shape[-2] * 4
        w_full = static_ctx.shape[-1] if static_ctx is not None else h.shape[-1] * 4
        if goes_obs is None or smoke_mask is None:
            g_64 = torch.zeros(b, 1, h_full, w_full, device=h.device, dtype=h.dtype)
            vis_64 = torch.zeros(b, 1, h_full, w_full, device=h.device, dtype=h.dtype)
        else:
            vis_raw = 1.0 - smoke_mask
            g_64 = F.interpolate(goes_obs, size=(h_full, w_full), mode="bilinear", align_corners=False)
            vis_64 = F.interpolate(vis_raw, size=(h_full, w_full), mode="nearest")
            g_64 = g_64 * vis_64
        pb_64 = (
            prev_burn_prob
            if prev_burn_prob is not None
            else torch.zeros(b, 1, h_full, w_full, device=h.device, dtype=h.dtype)
        )
        dyn_64 = torch.cat([g_64, vis_64, pb_64], dim=1)
        dyn_32 = F.avg_pool2d(dyn_64, kernel_size=2, stride=2)

        feat = self.up32(torch.cat([h, z], dim=1))
        if s32 is not None:
            obs32 = self.obs_mem_32(dyn_32)
            in32 = self.h32_in(torch.cat([feat, s32, obs32], dim=1))
            if h32_prev is None:
                h32_prev = torch.zeros_like(in32)
            ug, cand = torch.chunk(self.h32_gates(torch.cat([h32_prev, in32], dim=1)), 2, dim=1)
            u_gate = torch.sigmoid(ug - 0.5)
            cand_act = torch.tanh(cand)
            h32_upd = (1.0 - u_gate) * h32_prev + u_gate * cand_act
            if has_prior is not None:
                hp32 = has_prior.view(1, 1, 1, 1)
                h32_next = hp32 * h32_upd + (1.0 - hp32) * cand_act
            else:
                h32_next = h32_upd
            feat = self.fuse32(torch.cat([feat, s32, obs32, h32_next], dim=1))
        else:
            h32_next = (
                h32_prev
                if h32_prev is not None
                else torch.zeros(b, self.h32_ch, h_full // 2, w_full // 2, device=h.device, dtype=h.dtype)
            )
        feat = self.up64(feat)
        if static_ctx is not None:
            feat = self.refine(torch.cat([feat, self.static_skip(static_ctx), self.obs_mem_64(dyn_64)], dim=1))
        logits = self.fire_head(feat)
        active_logit = logits[:, 0:1]
        burned_logit = logits[:, 1:2]
        goes_pred = torch.sigmoid(self.goes_head(z))
        return active_logit, burned_logit, goes_pred, h32_next


class SatFireJEPAWorldModel(nn.Module):
    """Complete <10M-param Satellite Wildfire JEPA/RSSM World Model for Edge Deployment."""

    def __init__(self, static_ch: int = 5, latent_ch: int = 64, hidden_ch: int = 96, wind_dim: int = 7, h32_ch: int = 24) -> None:
        super().__init__()
        self.latent_ch = latent_ch
        self.hidden_ch = hidden_ch
        self.wind_dim = wind_dim
        self.h32_ch = h32_ch
        self.encoder = MultiScaleAssimilationEncoder(static_ch, latent_ch, hidden_ch)
        self.transition = SpottingAwareCounterfactualTransition(latent_ch, hidden_ch, action_ch=2, wind_dim=wind_dim)
        self.kalman_gate = nn.Conv2d(1 + hidden_ch, latent_ch, kernel_size=3, padding=1)
        self.probe = PhysicalProbeHead(latent_ch, hidden_ch, static_ch, h32_ch=h32_ch)
        self.register_buffer("burn_temp", torch.tensor(1.0, dtype=torch.float32))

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
        obs_vis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Analytical KL divergence D_KL(q_post || p_prior) masked by visibility as surprise S_t."""
        var_post = torch.exp(logvar_post)
        var_prior = torch.exp(logvar_prior)
        kl = 0.5 * (
            (logvar_prior - logvar_post)
            + (var_post + (mu_post - mu_prior) ** 2) / (var_prior + 1e-6)
            - 1.0
        )
        if obs_vis is not None:
            vis_sum = obs_vis.sum(dim=(1, 2, 3))
            weighted = (kl * obs_vis).sum(dim=(1, 2, 3)) / (vis_sum * kl.shape[1] + 1e-6)
            return torch.where(vis_sum > 1e-3, weighted, torch.zeros_like(weighted))
        return kl.mean(dim=(1, 2, 3))

    @staticmethod
    def compute_uncertainty_map(logvar: torch.Tensor, size: Tuple[int, int] = (64, 64)) -> torch.Tensor:
        """Upsample 16x16 latent epistemic std map to tactical spatial resolution."""
        std_16 = torch.exp(0.5 * logvar).mean(dim=1, keepdim=True)
        return F.interpolate(std_16, size=size, mode="bilinear", align_corners=False)

    def init_hidden(self, batch_size: int, device: torch.device, spatial_size: int = 16) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_ch, spatial_size, spatial_size, device=device)

    def init_h32(self, batch_size: int, device: torch.device, h: int = 32, w: int = 32) -> torch.Tensor:
        return torch.zeros(batch_size, self.h32_ch, h, w, device=device)

    def init_burn_logit(self, batch_size: int, device: torch.device, h: int = 64, w: int = 64) -> torch.Tensor:
        return torch.full((batch_size, 1, h, w), -6.0, device=device)

    def forward_sequence(
        self,
        static_ctx: torch.Tensor,     # (B, 5, 64, 64)
        goes_seq: torch.Tensor,       # (B, T, 1, 8, 8)
        smoke_seq: torch.Tensor,      # (B, T, 1, 8, 8)
        action_seq: torch.Tensor,     # (B, T, 2, 64, 64)
        wind_seq: torch.Tensor,       # (B, T, 7 or 3)
        deterministic: bool = False,
        overshoot_steps: int = 2,
    ) -> Dict[str, torch.Tensor]:
        b, t_len = goes_seq.shape[:2]
        h = self.init_hidden(b, static_ctx.device, spatial_size=static_ctx.shape[-1] // 4)
        h32 = self.init_h32(b, static_ctx.device, static_ctx.shape[-2] // 2, static_ctx.shape[-1] // 2)
        burn_logit_mem = self.init_burn_logit(b, static_ctx.device, static_ctx.shape[-2], static_ctx.shape[-1])
        s32, s16 = self.encoder.encode_static(static_ctx)
        hp_zero = torch.zeros(1, device=static_ctx.device, dtype=static_ctx.dtype)
        hp_one = torch.ones(1, device=static_ctx.device, dtype=static_ctx.dtype)

        mu_posts, logvar_posts = [], []
        mu_priors, logvar_priors = [], []
        z_posts, active_logits, burned_logits, goes_preds, surprises, obs_vis_list = [], [], [], [], [], []
        h0_state = h
        z0_state: Optional[torch.Tensor] = None
        prev_mu_prior: Optional[torch.Tensor] = None
        prev_lv_prior: Optional[torch.Tensor] = None

        for t in range(t_len):
            mu_post, logvar_post = self.encoder.encode_obs(h, s16, goes_seq[:, t], smoke_seq[:, t])
            obs_vis = 1.0 - F.interpolate(smoke_seq[:, t], size=mu_post.shape[-2:], mode="nearest")
            z_post = self.reparameterize(mu_post, logvar_post, deterministic=deterministic)

            if t == 0 or prev_mu_prior is None or prev_lv_prior is None:
                z_t = z_post
                mu_p_cur = torch.zeros_like(mu_post)
                lv_p_cur = torch.zeros_like(logvar_post)
                surp = torch.zeros(b, device=static_ctx.device, dtype=mu_post.dtype)
                z0_state = z_t
            else:
                z_prior = prev_mu_prior
                k_gain = torch.sigmoid(self.kalman_gate(torch.cat([obs_vis, h], dim=1))) * obs_vis
                z_t = k_gain * z_post + (1.0 - k_gain) * z_prior
                mu_p_cur = prev_mu_prior
                lv_p_cur = prev_lv_prior
                surp = self.compute_surprise(mu_post, logvar_post, mu_p_cur, lv_p_cur, obs_vis=obs_vis)

            # Standard causal RSSM alignment: decode step t from (h_t, z_t), then transition t -> t+1.
            prev_burn_prob = torch.zeros_like(burn_logit_mem) if t == 0 else torch.sigmoid(burn_logit_mem)
            act_l, raw_burn_l, g_pred, h32 = self.probe(
                h, z_t, static_ctx, s32, goes_seq[:, t], smoke_seq[:, t], prev_burn_prob,
                h32_prev=h32, has_prior=(hp_zero if t == 0 else hp_one),
            )
            burn_l = raw_burn_l if t == 0 else (burn_logit_mem + F.softplus(raw_burn_l - burn_logit_mem))
            burn_logit_mem = burn_l
            h_next, mu_prior_next, lv_prior_next = self.transition(
                h, z_t, s16, action_seq[:, t], wind_seq[:, t]
            )

            prev_mu_prior, prev_lv_prior = mu_prior_next, lv_prior_next
            h = h_next

            mu_posts.append(mu_post)
            logvar_posts.append(logvar_post)
            mu_priors.append(mu_p_cur)
            logvar_priors.append(lv_p_cur)
            z_posts.append(z_t)
            active_logits.append(act_l)
            burned_logits.append(burn_l)
            goes_preds.append(g_pred)
            surprises.append(surp)
            obs_vis_list.append(obs_vis)

        out: Dict[str, torch.Tensor] = {
            "mu_post": torch.stack(mu_posts, dim=1),
            "logvar_post": torch.stack(logvar_posts, dim=1),
            "mu_prior": torch.stack(mu_priors, dim=1),
            "logvar_prior": torch.stack(logvar_priors, dim=1),
            "z_post": torch.stack(z_posts, dim=1),
            "active_logits": torch.stack(active_logits, dim=1),
            "burned_logits": torch.stack(burned_logits, dim=1),
            "goes_preds": torch.stack(goes_preds, dim=1),
            "surprises": torch.stack(surprises, dim=1),
            "obs_vis": torch.stack(obs_vis_list, dim=1),
        }

        k_roll = min(overshoot_steps, t_len - 1)
        if self.training and k_roll >= 1 and z0_state is not None:
            h_ov, z_ov = h0_state, z0_state.detach()
            ov_preds = []
            for k in range(k_roll):
                h_ov, mu_ov, _ = self.transition(h_ov, z_ov, s16, action_seq[:, k], wind_seq[:, k])
                z_ov = mu_ov
                ov_preds.append(mu_ov)
            out["overshoot_pred"] = torch.stack(ov_preds, dim=1)
            out["overshoot_target"] = out["mu_post"][:, 1 : 1 + k_roll].detach()
            out["overshoot_vis"] = out["obs_vis"][:, 1 : 1 + k_roll]

        return out

    @torch.no_grad()
    def imagine_rollout(
        self,
        h_init: torch.Tensor,
        z_init: torch.Tensor,
        static_ctx: torch.Tensor,
        action_seq: torch.Tensor,
        wind_seq: torch.Tensor,
        deterministic: bool = True,
        monotone_burned: bool = True,
        burn_logit_init: Optional[torch.Tensor] = None,
        h32_init: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Pure latent imagination rollout for fast on-board CEM/MPC firebreak planning."""
        s32, s16 = self.encoder.encode_static(static_ctx)
        h, z = h_init, z_init
        h32 = (
            h32_init
            if h32_init is not None
            else self.init_h32(h_init.shape[0], h_init.device, static_ctx.shape[-2] // 2, static_ctx.shape[-1] // 2)
        )
        hp_one = torch.ones(1, device=h_init.device, dtype=h_init.dtype)
        burn_logit_mem = (
            burn_logit_init
            if burn_logit_init is not None
            else self.init_burn_logit(h_init.shape[0], h_init.device, static_ctx.shape[-2], static_ctx.shape[-1])
        )
        active_probs, burned_probs, z_list = [], [], []
        for t in range(action_seq.shape[1]):
            h, mu_p, lv_p = self.transition(h, z, s16, action_seq[:, t], wind_seq[:, t])
            z = self.reparameterize(mu_p, lv_p, deterministic=deterministic)
            act_l, raw_burn_l, _, h32 = self.probe(
                h, z, static_ctx, s32, goes_obs=None, smoke_mask=None,
                prev_burn_prob=torch.sigmoid(burn_logit_mem), h32_prev=h32, has_prior=hp_one,
            )
            burn_l = (burn_logit_mem + F.softplus(raw_burn_l - burn_logit_mem)) if monotone_burned else raw_burn_l
            burn_logit_mem = burn_l
            active_probs.append(torch.sigmoid(act_l))
            burned_probs.append(torch.sigmoid(burn_l / self.burn_temp))
            z_list.append(z)
        burned_stack = torch.stack(burned_probs, dim=1)
        if monotone_burned:
            burned_stack = torch.cummax(burned_stack, dim=1)[0]
        return {
            "active_probs": torch.stack(active_probs, dim=1),
            "burned_probs": burned_stack,
            "z_rollout": torch.stack(z_list, dim=1),
        }

    @torch.no_grad()
    def evaluate_counterfactual_policy(
        self,
        h_init: torch.Tensor,
        z_init: torch.Tensor,
        static_ctx: torch.Tensor,
        wui_value: torch.Tensor,
        candidate_actions: Dict[str, torch.Tensor],
        wind_seq: torch.Tensor,
        n_samples: int = 16,
        wind_speed_std: float = 0.08,
        burn_logit_init: Optional[torch.Tensor] = None,
        h32_init: Optional[torch.Tensor] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate candidate firebreak policies with CVaR_85 tail risk (Eq. 7) via stochastic rollouts."""
        h_rep = h_init.repeat(n_samples, 1, 1, 1)
        z_rep = z_init.repeat(n_samples, 1, 1, 1)
        ctx_rep = static_ctx.repeat(n_samples, 1, 1, 1)
        burn_rep = burn_logit_init.repeat(n_samples, 1, 1, 1) if burn_logit_init is not None else None
        h32_rep = h32_init.repeat(n_samples, 1, 1, 1) if h32_init is not None else None
        wui_norm = wui_value / (wui_value.sum() + 1e-8)

        wind_rep = wind_seq.repeat(n_samples, 1, 1)
        if wind_speed_std > 0.0:
            noise = torch.randn_like(wind_rep[:, :, :1]) * wind_speed_std
            wind_rep[:, :, :1] = torch.clamp(wind_rep[:, :, :1] + noise, 0.05, 1.5)

        results: Dict[str, Dict[str, float]] = {}
        for name, act_seq in candidate_actions.items():
            act_rep = act_seq.repeat(n_samples, 1, 1, 1, 1)
            roll = self.imagine_rollout(
                h_rep, z_rep, ctx_rep, act_rep, wind_rep, deterministic=False, burn_logit_init=burn_rep, h32_init=h32_rep
            )
            final_burn = roll["burned_probs"][:, -1, 0]  # (n_samples, H, W)
            losses = (final_burn * wui_norm.unsqueeze(0)).sum(dim=(-2, -1)) * 100.0
            sorted_losses, _ = torch.sort(losses, descending=True)
            k_tail = max(1, int(round(0.15 * n_samples)))
            cvar85 = float(sorted_losses[:k_tail].mean().item())
            exp_loss = float(losses.mean().item())

            barrier_final = act_seq[0, -1, 0]
            breach_prob = float((roll["active_probs"][:, :, 0].mean(dim=0).max(dim=0)[0] * barrier_final).max().item() * 100.0)
            length_proxy = float(barrier_final.sum().item() / 64.0)
            score = exp_loss + 0.35 * cvar85 + 0.08 * breach_prob + 0.15 * length_proxy
            results[name] = {
                "expected_wui_loss_pct": exp_loss,
                "cvar85_wui_loss_pct": cvar85,
                "breach_risk_pct": breach_prob,
                "score": score,
            }
        return results

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SatFireJEPALoss(nn.Module):
    """Combined KL + Physical Probe (BCE+Dice) + GOES Consistency + Counterfactual Sensitivity Loss."""

    def __init__(self, kl_weight: float = 0.005, free_bits: float = 0.1) -> None:
        super().__init__()
        self.kl_weight = kl_weight
        self.free_bits = free_bits

    @staticmethod
    def _dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(-2, -1)) + 1e-5
        den = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1)) + 1e-5
        return (1.0 - num / den).mean()

    @staticmethod
    def _kl_diag(mu_q: torch.Tensor, lv_q: torch.Tensor, mu_p: torch.Tensor, lv_p: torch.Tensor) -> torch.Tensor:
        var_q = torch.exp(lv_q)
        var_p = torch.exp(lv_p)
        return 0.5 * ((lv_p - lv_q) + (var_q + (mu_q - mu_p) ** 2) / (var_p + 1e-6) - 1.0)

    @staticmethod
    def counterfactual_monotonicity_loss(
        burned_logits_no_act: torch.Tensor,
        burned_logits_with_act: torch.Tensor,
        protected_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Penalize unphysical cases where adding a firebreak increases burned probability."""
        p_no = torch.sigmoid(burned_logits_no_act)
        p_act = torch.sigmoid(burned_logits_with_act)
        violation = F.relu(p_act - p_no)
        if protected_mask is not None:
            violation = violation * protected_mask
        return violation.mean()

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        active_gt: torch.Tensor,
        burned_gt: torch.Tensor,
        goes_obs: torch.Tensor,
        smoke_mask: Optional[torch.Tensor] = None,
        aux_scale: float = 1.0,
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

        # DreamerV3-style KL balancing over t >= 1, masked by observation visibility.
        if out["mu_post"].shape[1] > 1:
            mu_q, lv_q = out["mu_post"][:, 1:], out["logvar_post"][:, 1:]
            mu_p, lv_p = out["mu_prior"][:, 1:], out["logvar_prior"][:, 1:]
            kl_dyn = self._kl_diag(mu_q.detach(), lv_q.detach(), mu_p, lv_p)
            kl_rep = self._kl_diag(mu_q, lv_q, mu_p.detach(), lv_p.detach())
            kl_bal = 0.8 * kl_dyn + 0.2 * kl_rep
            if "obs_vis" in out:
                vis = out["obs_vis"][:, 1:]
                kl_frame = (kl_bal * vis).sum(dim=(2, 3, 4)) / (vis.sum(dim=(2, 3, 4)) * kl_bal.shape[2] + 1e-6)
            else:
                kl_frame = kl_bal.mean(dim=(2, 3, 4))
            kl_loss = torch.clamp(kl_frame, min=self.free_bits).mean()
        else:
            kl_loss = torch.zeros((), device=active_gt.device, dtype=active_gt.dtype)

        ov_loss = torch.zeros((), device=active_gt.device, dtype=active_gt.dtype)
        if "overshoot_pred" in out:
            ov_vis = out["overshoot_vis"]
            ov_err = F.smooth_l1_loss(out["overshoot_pred"], out["overshoot_target"], reduction="none")
            ov_loss = (ov_err * ov_vis).sum() / (ov_vis.sum() * ov_err.shape[2] + 1e-6)

        total = (
            (bce_act + 0.35 * dice_act)
            + 1.6 * (bce_burn + 0.25 * dice_burn)
            + aux_scale * (0.2 * goes_mse + self.kl_weight * kl_loss + 0.15 * ov_loss)
        )
        logs = {
            "loss_total": float(total.item()),
            "loss_burn": float((bce_burn + 0.5 * dice_burn).item()),
            "loss_goes": float(goes_mse.item()),
            "loss_kl": float(kl_loss.item()),
            "loss_overshoot": float(ov_loss.item()),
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
        has_prior: torch.Tensor,
        burn_logit_prev: torch.Tensor,
        h32_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_post, logvar_post, s16, s32 = self.wm.encoder(h_prev, static_ctx, goes_obs, smoke_mask)
        obs_vis = 1.0 - F.interpolate(smoke_mask, size=mu_post.shape[-2:], mode="nearest")
        k_gain = torch.sigmoid(self.wm.kalman_gate(torch.cat([obs_vis, h_prev], dim=1))) * obs_vis
        hp = has_prior.view(1, 1, 1, 1)
        k_eff = hp * k_gain + (1.0 - hp)
        z_t = k_eff * mu_post + (1.0 - k_eff) * mu_prior_prev

        prev_burn_prob = torch.sigmoid(burn_logit_prev) * hp
        act_l, raw_burn_l, goes_pred, h32_next = self.wm.probe(
            h_prev, z_t, static_ctx, s32, goes_obs, smoke_mask, prev_burn_prob,
            h32_prev=h32_prev, has_prior=has_prior,
        )
        burn_l = hp * (burn_logit_prev + F.softplus(raw_burn_l - burn_logit_prev)) + (1.0 - hp) * raw_burn_l
        surprise = self.wm.compute_surprise(
            mu_post, logvar_post, mu_prior_prev, logvar_prior_prev, obs_vis=obs_vis
        ) * has_prior.view(1)
        h_next, mu_prior_next, logvar_prior_next = self.wm.transition(
            h_prev, z_t, s16, action_eff, wind_vec
        )
        return (
            h_next,
            mu_prior_next,
            logvar_prior_next,
            torch.sigmoid(act_l),
            torch.sigmoid(burn_l / self.wm.burn_temp),
            goes_pred,
            surprise,
            burn_l,
            h32_next,
        )
